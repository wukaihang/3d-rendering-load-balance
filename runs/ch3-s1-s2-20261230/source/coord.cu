// Chapter 3: reuse the existing camera, rasterization, certificate and wire formats.
#define SERVICE
#define REGIS_CULL
#include "whole.cu"

#include "incremental.cuh"
#include "revision.cuh"
#include "major_sorted.cuh"
#include "ppll.cuh"
#include "major_top.cuh"
#include "major_compact.cuh"
#include "major_direct.cuh"
#include "affected.cuh"
#include "cag_audit.cuh"
#ifdef ARCH_CONTRAST
#include "major_bands.cuh"
#endif
struct Events {
    cudaEvent_t a, b;
    void init() {
        CU(cudaEventCreate(&a));
        CU(cudaEventCreate(&b));
    }
    void begin(cudaStream_t s) { CU(cudaEventRecord(a, s)); }
    void end(cudaStream_t s) { CU(cudaEventRecord(b, s)); }
    float ms() const {
        float t;
        CU(cudaEventElapsedTime(&t, a, b));
        return t;
    }
};
struct Stages {
    Events encode, outbound, inbound, decode;
    uint2 *sizes;
    void init(int g) {
        selectGpu(g);
        sizes = (uint2 *)allocatePinned(sizeof(uint2));
        encode.init();
        outbound.init();
        selectGpu(0);
        inbound.init();
        decode.init();
    }
};
struct Plan {
    string name;
    bool linked;
    bool fast, id, sparse, inc, cert, skip, delta;
    bool orderedList() const { return name == "sorted" || name == "sortedH"; }
    bool isList() const { return linked || name == "list" || name == "listH" || orderedList(); }
    bool hasMinimum() const {
        return name == "PPLL-H" || name == "top4H" || name == "top4HC" || name == "sortedH" || name == "listH";
    }
    bool compact() const { return name == "top4C" || name == "top4HC" || name == "finalC"; }
    bool isTop() const { return name == "top2" || name == "top4" || name == "top4C" ||
                                name == "top4H" || name == "top4HC"; }
    int depth() const { return name == "top2" ? 2 : 4; }
    explicit Plan(string n)
        : name(n), linked(n=="PPLL" || n=="PPLL-H"), fast(isTop() || isList() || n == "finalC" || n == "K11" || n == "tiles" || n == "copyID" || n == "final" || n == "fullID"),
          id((fast && n != "K11") || n == "joint" || n == "idDU"),
          sparse(n == "direct" || n == "K11" || n == "matched" || n == "dense" || id || n == "sparse" || n == "sDU"),
          inc(n == "finalC" || n == "direct" || n == "K11" || n == "tiles" || n == "matched" || n == "dense" || n == "copyID" || n == "final" ||
              n == "joint" || n == "inc" || n == "incV" || n == "sparse"),
          cert(!sparse && !inc && n != "V" && n != "DU" && n != "safeFull"), skip(n != "00" && n != "01"),
          delta(n != "direct" && n != "incV" && n != "00" && n != "10") {
        require(!cert || n == "00" || n == "01" || n == "10" || n == "11" || n == "costV3", "unknown arm");
    }
};
struct Stats {
    string phase = "wait";
    double build = 0, query = 0;
    int tiles = 0, gate = 0;
    bool moved = false, use = false, fallback = false;
    // -1 means unavailable, never silently report zero on unchecked paths.
    int local[4]{-1,-1,-1,-1}, remote[4]{-1,-1,-1,-1};
    double previousB = 0, previousT = 0;
    long long payload = 0, index = 0, control = 0;
    Key clusters = 0, fragments = 0;
    float seedMs = 0, raster = 0, pack = 0, out = 0, in = 0, unpack = 0, resolveMs = 0;
};
__global__ void auditTiles(Image truth, Image anchor, const unsigned char *mask, unsigned *errors) {
    int t = blockIdx.x;
    bool changed = false;
    for (int q = threadIdx.x; q < B * B; q += blockDim.x) {
        int x = t % NX * B + q % B, y = t / NX * B + q / B;
        if (x < W && y < H && truth.keys[y * W + x] != anchor.keys[y * W + x])
            changed = true;
    }
    bool any = __syncthreads_or(changed);
    if (!threadIdx.x && any == bool(mask[t]))
        atomicAdd(errors, 1u);
}
struct Bench : Test {
    bool parallelLists = getenv("PARALLEL_LISTS") != nullptr;
    int cards, maxCards, previousCards = 0;
    string previousMethod;
    unsigned long long layoutEpoch = 0, previousEpoch = 0;
    void invalidateLayout() { ++layoutEpoch; }
    bool forceFull = false;
    PixelAudit *auditErrors[4]{};
    Lists lists[4];
    Chains chains[4];
    cudaEvent_t markedAt[4];
    Prefix prefixes[4];
    unsigned *lowerBound[4]{};
    int *selectedClusters[4]{};
    ofstream prefixesLog;
    Key *history[4], *extra;
    PackedView packed[4]{};
    unsigned *counts[4], *marked[4];
    unsigned char *changes[4];
    Events snapshotCopy;
    bool copied = false;
    ofstream details;
    ofstream queries, boundedQueries, linearQueries, listProfile;
    unsigned *queryCounts[4]{};
    cudaEvent_t filled[4], sortedAt[4], ordered[4], prefixBuilt[4], prefixRead[4];
    bool listBuild = false;
    Stages s[4];
    Events merge, seed[4];
    unsigned *occupied[4], *directory, *localErrors[4];
    Image localRef[4];
    int copies = 1;
    unsigned char *hostMask;
    bool profile = false, audit = false;
    Camera previousCam{};
    int age = 0;
    Stats row;
    // With an isolated arm, allocate only its rendering buffers. The resource
    // probe has no validation image, certificate table or alternative methods.
    template<class Cells>
    explicit Bench(Cells &data, int n, const Plan *only = nullptr)
        : Test(data, only ? (only->sparse ? 7 : 5) : -1, n), cards(n), maxCards(n) {
        if (only) {
            require(only->name=="V" || (only->id && only->fast && only->name!="copyID"),"isolated arm");
            if (only->sparse) {
                snapshot = imageAt(allocateGpu(12ull*N),0,N);
                directory = (unsigned*)allocateGpu(N/32*4);
            }
            for (int g=1;g<n;g++) {
                selectGpu(g);
                s[g].sizes = (uint2*)allocatePinned(sizeof(uint2));
                if (only->sparse) occupied[g] = (unsigned*)allocateGpu(N/32*4);
            }
            selectGpu(0);
            return;
        }
        if (getenv("PREFIX_DIAG")) {
            prefixesLog.open(getenv("PREFIX_DIAG"));
            require(prefixesLog.good(), "prefix diagnostic");
            prefixesLog << "trace,method,frame,gpu,F,active,retained,overflow,missing,recovered,hit,errors,bytes\n";
        }
        if (getenv("LIST_DIAG")) {
            string stem = getenv("LIST_DIAG");
            queries.open(stem + ".queries.csv");
            boundedQueries.open(stem + ".bounded.csv");
            linearQueries.open(stem + ".linear.csv");
            listProfile.open(stem + ".profile.csv");
            require(queries.good() && boundedQueries.good() && linearQueries.good() && listProfile.good(),
                    "list diagnostics");
            linearQueries << "trace,frame,gpu,F,active,Q,exhausted,max_depth,eligible,admitted,errors,pruned,saved,bytes\n";
            boundedQueries << "trace,frame,gpu,F,active,Q,exhausted,max_depth,eligible,admitted,errors,pruned,saved,bytes\n";
            queries << "trace,frame,gpu,F,active,Q,exhausted,max_depth,eligible,admitted,errors,bytes\n";
            listProfile << "trace,method,frame,gpu,fill_ms,sort_ms,build_ms,query_ms\n";
        }
        if (getenv("DETAILS")) {
            details.open(getenv("DETAILS"));
            details << "trace,method,frame,gpu,live,groups,changed,lost,new_winners,directory,dirty,clusters,"
                       "fragments,raster,csr_bytes,changed_tiles,new_clusters,overlap\n";
        }
        for (int g = 1; g < cards; ++g)
            s[g].init(g);
        selectGpu(0);
        // The extra snapshot buffer is idle in the direct control. Its first
        // 6*M/32 words hold three masks and three offsets. No persistent keys.
        merge.init();
        snapshotCopy.init();
        extra = (Key *)allocateGpu(8ull * N);
        for(int g=1;g<cards;g++) {
            auto ptr=reinterpret_cast<unsigned *>(extra)+(g-1)*N/32;
            packed[g]={reinterpret_cast<const Key *>(gpu[g].link.to),ptr,ptr+3*N/32};
        }
        directory = (unsigned *)allocateGpu(N / 32 * 4);
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            seed[g].init();
            CU(cudaEventCreate(&markedAt[g]));
            queryCounts[g] = (unsigned *)allocateGpu(10 * sizeof(unsigned));
            CU(cudaEventCreate(&filled[g]));
            CU(cudaEventCreate(&ordered[g]));
            CU(cudaEventCreate(&sortedAt[g]));
            CU(cudaEventCreate(&prefixBuilt[g]));
            CU(cudaEventCreate(&prefixRead[g]));
            auditErrors[g] = (PixelAudit*)allocateGpu(sizeof(PixelAudit));
            history[g] = (Key *)allocateGpu(8ull * N);
            counts[g] = (unsigned *)allocateGpu(36);
            marked[g] = (unsigned *)allocateGpu(4 * NT);
            changes[g] = (unsigned char *)allocateGpu(N);
            if (g)
                occupied[g] = (unsigned *)allocateGpu(N / 32 * 4);
            localRef[g] = imageAt(allocateGpu(12ull * N), 0, N);
            localErrors[g] = (unsigned *)allocateGpu(4);
        }
        selectGpu(0);
        hostMask = (unsigned char *)allocatePinned(NT);
        result = gpu[0].image;
    }
    Image frame(Camera cam, const Plan &requested, bool reset, bool force) {
        checkCamera(cam);
        if ((cards!=1 && cards!=2 && cards!=4) || cards>maxCards)
            throw runtime_error("partition count outside allocated devices");
        static const Plan safe("safeFull");
        const Plan &plan = (forceFull || !useBoxes) ? safe : requested;
        reset = reset || previousCards!=cards || previousMethod!=plan.name || previousEpoch!=layoutEpoch;
        previousCards = cards;
        previousMethod = plan.name;
        previousEpoch = layoutEpoch;
        row = {};
        row.fallback = plan.name == "safeFull";
        result = plan.sparse ? snapshot : gpu[0].image;
        auto start = Clock::now();
        bool moved = reset || force || !sameViewCert(cam, previousCam);
        row.moved = moved;
        if (moved) {
            valid = false;
            age = 0;
        } else
            ++age;
        bool identical = !moved && cam.d == previousCam.d &&
                         equal(begin(cam.hidden), end(cam.hidden), begin(previousCam.hidden));
        Camera prior = previousCam;
        previousCam = cam;
        if (reset) lastCost = previous = 0;
        row.previousB = lastCost;
        row.previousT = previous;
        row.gate = plan.name == "costV3" ? costGate(lastCost, previous) : 8;
        if (identical) {
            row.phase = "same";
            return result;
        }
        bool use = row.use = plan.cert && (valid || age >= row.gate);
        bool build = use && !valid;
        bool reuse = use && !build;
        bool prune = reuse && plan.skip;
        bool update = plan.inc && !moved;
        const bool direct = plan.name == "direct";
        require(!direct || cards==4,"direct control is four-card only");
        bool delta = !direct && plan.name != "matched" &&
                     (plan.sparse || (plan.inc && plan.delta) || plan.name == "DU" || (use && plan.delta));
        bool cold = (delta && (reset || build)) || plan.name == "matched";
        row.phase = update ? "update" : build ? "build" : reuse ? "reuse" : delta ? "delta" : "wait";
        if (reuse) {
            selectGpu(0);
            directCheck<true><<<NT, 160>>>(raw, cam, gpu[0].reuse);
            CU(cudaMemcpy(hostMask, gpu[0].reuse, NT, cudaMemcpyDeviceToHost));
        }
        row.query = elapsed(start);
        listBuild = moved && plan.isList();
#ifdef ARCH_CONTRAST
        if (useViewList && moved) {
            prepareBins(gpu, count, cards, cam, nullptr);
            hostControl += cards * sizeof(int);
        }
#endif
        bool prepare = parallelLists && moved && plan.isList() && !plan.linked;
        if (prepare)
            for (int g = 0; g < cards; g++) {
                selectGpu(g);
                auto &d = gpu[g];
                int first = int(1LL * g * count / cards), last = int(1LL * (g + 1) * count / cards);
                int blocks = (last + CLUSTER - 1) / CLUSTER - first / CLUSTER;
                CU(cudaEventRecord(d.begin, d.stream));
                lists[g].countFragments(cam, d.cells, d.boxes, d.image, first, last, blocks, d.stream);
            }
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            auto &d = gpu[g];
            auto stream = d.stream;
            int first = int(1LL * g * count / cards), last = int(1LL * (g + 1) * count / cards);
            int blocks = (last + CLUSTER - 1) / CLUSTER - first / CLUSTER;
            if (audit && reset)
                CU(cudaMemsetAsync(history[g], 255, 8ull * N, stream));
            if (update) {
                if (profile)
                    seed[g].begin(stream);
                const Key *old = (g || plan.sparse) ? d.image.keys : snapshot.keys;
                if (plan.name == "tiles") {
                    CU(cudaMemsetAsync(marked[g], 0, NT * 4, stream));
                    affected<<<(blocks + 255) / 256, 256, 0, stream>>>(d.boxes, first / CLUSTER, blocks, cam,
                                                                       prior, marked[g], nullptr);
                    if (profile) CU(cudaEventRecord(markedAt[g], stream));
                    clearAffected<<<NT, 256, 0, stream>>>(marked[g], d.reuse, d.image.keys);
                } else
                    keepWinners<<<NT, 256, 0, stream>>>(d.cells, old, d.image.keys, cam, prior.d, d.reuse);
                if (profile)
                    seed[g].end(stream);
            } else
                CU(cudaMemsetAsync(d.image.keys, 255, 8ull * N, stream));
            if (reuse && g) {
                CU(cudaMemcpyAsync(d.reuse, hostMask, NT, cudaMemcpyHostToDevice, stream));
                row.control += NT;
            }
            if (audit)
                CU(cudaMemsetAsync(d.work, 0, 16, stream));
            if (!prepare)
                CU(cudaEventRecord(d.begin, stream));
#define RASTER(P, A)                                                                                         \
    cellsKernel<false, P, A>                                                                                 \
        <<<blocks, CLUSTER, 0, stream>>>(d.cells, first, last, cam, d.image, {}, d.boxes, d.reuse, d.work)
#ifdef ARCH_CONTRAST
            if (useViewList)
                drawBin(g, d, first, last, cam, prior, d.image, update, audit);
            else
#endif
            if (plan.linked) {
                auto &chain = chains[g];
                if (moved) {
                    if (plan.hasMinimum())
                        chain.build<true>(d,cam,first,last,blocks,lowerBound[g]);
                    else
                        chain.build<false>(d,cam,first,last,blocks,nullptr);
                    if (audit) chain.check(d,cam,first,last,blocks,lists[g],localErrors[g]);
                }
                if (profile) CU(cudaEventRecord(ordered[g],stream));
                if (plan.hasMinimum()) chain.query<true>(d,cam,audit,queryCounts[g]);
                else chain.query<false>(d,cam,audit,queryCounts[g]);
            } else if (plan.isList()) {
                auto &list = lists[g];
                if (moved)
                    list.build(cam, d.cells, d.boxes, d.image, first, last, blocks, stream, prepare);
                if (profile) CU(cudaEventRecord(filled[g],stream));
                if (moved && plan.orderedList())
                    orderLists<<<N/256,256,0,stream>>>(list.offset,list.pool);
                if (profile) CU(cudaEventRecord(sortedAt[g],stream));
                // This is an extra build pass. Its time is included in ordered[g].
                if (moved && plan.hasMinimum()) {
                    if (!lowerBound[g])
                        lowerBound[g] = (unsigned *)allocateGpu(4ull*N);
                    listMinimum<<<N/256,256,0,stream>>>(list.offset,list.pool,lowerBound[g]);
                }
                if (profile) CU(cudaEventRecord(ordered[g],stream));
                if (plan.name == "listH") {
                    if (audit) {
                        CU(cudaMemsetAsync(queryCounts[g], 0, 10 * sizeof(unsigned), stream));
                        firstEligible<true, true, false><<<N/256, 256, 0, stream>>>(
                            cam, list.offset, list.pool, d.image.keys, queryCounts[g], lowerBound[g]);
                        checkOrder<<<N/256, 256, 0, stream>>>(cam, prior, moved, list.offset, list.pool,
                                                             d.image.keys, queryCounts[g], lowerBound[g], false);
                    } else
                        firstEligible<false, true, false><<<N/256, 256, 0, stream>>>(
                            cam, list.offset, list.pool, d.image.keys, nullptr, lowerBound[g]);
                } else if (plan.orderedList()) {
                    if (audit) {
                        CU(cudaMemsetAsync(queryCounts[g],0,10*sizeof(unsigned),stream));
                        if (plan.hasMinimum())
                            firstEligible<true,true><<<N/256,256,0,stream>>>(cam,list.offset,list.pool,d.image.keys,queryCounts[g],lowerBound[g]);
                        else
                            firstEligible<true><<<N/256,256,0,stream>>>(cam,list.offset,list.pool,d.image.keys,queryCounts[g]);
                        checkOrder<<<N/256,256,0,stream>>>(cam,prior,moved,list.offset,list.pool,d.image.keys,queryCounts[g],
                                                           plan.hasMinimum() ? lowerBound[g] : nullptr);
                    } else if (plan.hasMinimum())
                        firstEligible<false,true><<<N/256,256,0,stream>>>(cam,list.offset,list.pool,d.image.keys,nullptr,lowerBound[g]);
                    else
                        firstEligible<false><<<N/256,256,0,stream>>>(cam,list.offset,list.pool,d.image.keys,nullptr);
                } else
                    filterList<<<N/256,256,0,stream>>>(cam,list.offset,list.pool,d.image.keys);
            } else if (plan.isTop()) {
                auto &t = prefixes[g];
                if (plan.hasMinimum() && !lowerBound[g])
                    lowerBound[g] = (unsigned *)allocateGpu(4ull*N);
                t.minimum = plan.hasMinimum() ? lowerBound[g] : nullptr;
                if (moved) {
                    if (plan.depth() == 2) buildPrefix<2>(t, d, cam, first, last, blocks);
                    else buildPrefix<4>(t, d, cam, first, last, blocks);
                }
                if (profile) CU(cudaEventRecord(prefixBuilt[g],stream));
                if (plan.depth() == 2)
                    prefixQuery<2><<<NT, 256, 0, stream>>>(t, cam, d.image.keys, d.reuse);
                else
                    prefixQuery<4><<<NT, 256, 0, stream>>>(t, cam, d.image.keys, d.reuse);
                if (profile) CU(cudaEventRecord(prefixRead[g],stream));
                if (plan.compact())
                    drawCompact<false>(selectedClusters[g], d, first, last, blocks, cam, prior, audit);
                else if (audit)
                    RASTER(true, true);
                else
                    RASTER(true, false);
            } else if (row.fallback) {
                // No bounds, history, selective update, or reconstructed IDs.
                cellsKernel<false><<<blocks,CLUSTER,0,stream>>>(d.cells,first,last,cam,d.image,{},nullptr);
            } else if (update && plan.name=="finalC") {
                drawCompact<true>(selectedClusters[g], d, first, last, blocks, cam, prior, audit);
            } else if (update && plan.name == "tiles") {
                if (audit)
                    RASTER(true, true);
                else
                    RASTER(true, false);
            } else if (update) {
#define UPDATE(A)                                                                                            \
    cellsKernel<false, false, A, true><<<blocks, CLUSTER, 0, stream>>>(d.cells, first, last, cam, d.image,   \
                                                                       {}, d.boxes, d.reuse, d.work, prior)
                if (audit)
                    UPDATE(true);
                else
                    UPDATE(false);
#undef UPDATE
            } else if (audit) {
                if (prune)
                    RASTER(true, true);
                else
                    RASTER(false, true);
            } else {
                if (prune)
                    RASTER(true, false);
                else
                    RASTER(false, false);
            }
#undef RASTER
            CU(cudaEventRecord(d.end, stream));
            if (audit && plan.isTop()) {
                auto &list = lists[g];
                if (moved) list.build(cam, d.cells, nullptr, d.image, first, last, blocks, stream);
                CU(cudaMemsetAsync(queryCounts[g], 0, 8*sizeof(unsigned), stream));
                if (plan.depth() == 2)
                    verifyPrefix<2><<<N/256, 256, 0, stream>>>(prefixes[g], cam, list.offset, list.pool,
                                                              d.image.keys, d.reuse, queryCounts[g]);
                else
                    verifyPrefix<4><<<N/256, 256, 0, stream>>>(prefixes[g], cam, list.offset, list.pool,
                                                              d.image.keys, d.reuse, queryCounts[g]);
            }
            if (audit && !prune) {
                // Validate all local winners, including globally occluded pixels.
                auto ref = localRef[g];
                CU(cudaMemsetAsync(ref.keys, 255, 8ull * N, stream));
                CU(cudaMemsetAsync(localErrors[g], 0, 4, stream));
                cellsKernel<false>
                    <<<blocks, CLUSTER, 0, stream>>>(d.cells, first, last, cam, ref, {}, nullptr);
                row.local[g]=verifyImage<false>(ref,d.image,auditErrors[g],"local",g,stream).keys;
                unsigned wrong;
                if (plan.isTop()) {
                    CU(cudaMemcpy(&wrong, queryCounts[g]+7, 4, cudaMemcpyDeviceToHost));
                    require(!wrong, "prefix or recovery mismatch");
                }
            }
            if (!g) {
                if (direct) {
                    CU(cudaMemsetAsync(packed[1].mask,0,3*N/32*4,stream));
                    CU(cudaMemsetAsync(packed[1].base,255,3*N/32*4,stream));
                }
                if (plan.sparse && cold)
                    CU(cudaMemsetAsync(directory, 0, N / 32 * 4, stream));
                copied = plan.name == "copyID" || (plan.inc && !plan.sparse);
                if (copied && profile)
                    snapshotCopy.begin(stream);
                if (plan.name == "copyID")
                    CU(cudaMemcpyAsync(extra, d.image.keys, 8ull * N, cudaMemcpyDeviceToDevice, stream));
                if (plan.inc && !plan.sparse)
                    CU(cudaMemcpyAsync(snapshot.keys, d.image.keys, 8ull * N, cudaMemcpyDeviceToDevice,
                                       stream));
                if (copied && profile)
                    snapshotCopy.end(stream);
                if (cold)
                    for (int j = 1; j < cards; j++)
                        CU(cudaMemsetAsync(gpu[j].r.cache, 255, 8ull * N, stream));
                continue;
            }
            auto &r = d.r;
            if (profile)
                s[g].encode.begin(stream);
            if (cold && delta)
                CU(cudaMemsetAsync(r.last, 255, 8ull * N, stream));
            CU(cudaMemsetAsync(r.counter, 0, 8, stream));
#define PACK(D, U)                                                                                           \
    encode<true, D, U><<<N / 256, 256, 0, stream>>>(d.image, d.reuse, r.counter, r.index, r.pixels, r.last)
            if (plan.fast) {
                if (cold)
                    CU(cudaMemsetAsync(occupied[g], 0, N / 32 * 4, stream));
                // The occupancy directory accelerates either payload width.
                if (plan.id)
                    encode<true, true, true, true, true><<<N / 256, 256, 0, stream>>>(
                        d.image, d.reuse, r.counter, r.index, r.pixels, r.last, occupied[g]);
                else
                    encode<true, true, true, false, true><<<N / 256, 256, 0, stream>>>(
                        d.image, d.reuse, r.counter, r.index, r.pixels, r.last, occupied[g]);
            } else if (plan.id)
                encode<true, true, true, true>
                    <<<N / 256, 256, 0, stream>>>(d.image, d.reuse, r.counter, r.index, r.pixels, r.last);
            else if (delta) {
                if (reuse)
                    PACK(true, false);
                else
                    PACK(true, true);
            } else {
                if (reuse)
                    PACK(false, false);
                else
                    PACK(false, true);
            }
#undef PACK
            if (profile)
                s[g].encode.end(stream);
            CU(cudaMemcpyAsync(s[g].sizes, r.counter, 8, cudaMemcpyDeviceToHost, stream));
            row.control += 8;
        }
        // Keep index and key copies on one stream per hop so events bracket actual DMA.
        // Each remote can start copying before the root finishes rasterization.
        for (int g = 1; g < cards; g++) {
            auto &d = gpu[g];
            auto &r = d.r;
            selectGpu(g);
            CU(cudaStreamSynchronize(d.stream));
            r.sizes = *s[g].sizes;
            if (!r.sizes.x)
                continue;
            row.payload += (plan.id ? 4ull * r.sizes.x : r.bytes(true));
            row.index += r.indexBytes();
            if (profile)
                s[g].outbound.begin(d.stream);
            for (int j = 0; j < copies; j++) {
                CU(cudaMemcpyAsync(r.scan.stage, r.index, r.indexBytes(), cudaMemcpyDeviceToHost, d.stream));
                CU(cudaMemcpyAsync(d.link.stage, r.pixels, (plan.id ? 4ull * r.sizes.x : r.bytes(true)),
                                   cudaMemcpyDeviceToHost, d.stream));
            }
            if (profile)
                s[g].outbound.end(d.stream);
        }
        for (int g = 1; g < cards; g++) {
            auto &d = gpu[g];
            auto &r = d.r;
            if (!r.sizes.x)
                continue;
            selectGpu(g);
            CU(cudaStreamSynchronize(d.stream));
            selectGpu(0);
            auto stream = d.link.receive;
            if (profile)
                s[g].inbound.begin(stream);
            for (int j = 0; j < copies; j++) {
                CU(cudaMemcpyAsync(r.scan.to, r.scan.stage, r.indexBytes(), cudaMemcpyHostToDevice, stream));
                CU(cudaMemcpyAsync(d.link.to, d.link.stage, (plan.id ? 4ull * r.sizes.x : r.bytes(true)),
                                   cudaMemcpyHostToDevice, stream));
            }
            if (profile)
                s[g].inbound.end(stream);
        }
        selectGpu(0);
        auto stream = gpu[0].stream;
        for (int g = 1; g < cards; g++) {
            auto &d = gpu[g];
            auto &r = d.r;
            if (!r.sizes.x)
                continue;
            CU(cudaStreamSynchronize(d.link.receive));
            if (profile)
                s[g].decode.begin(stream);
#define UNPACK(D)                                                                                            \
    decode<true, D><<<(r.sizes.y + 7) / 8, 256, 0, stream>>>(result, r.sizes.y, (uint2 *)r.scan.to,          \
                                                             (unsigned *)d.link.to, r.cache)
            if (direct)
                indexCurrent<<<(r.sizes.y+255)/256,256,0,stream>>>((uint2 *)r.scan.to,r.sizes.y,packed[g]);
            else if (plan.id)
                applyRuns<true><<<(r.sizes.y + 7) / 8, 256, 0, stream>>>(r.sizes.y, (uint2 *)r.scan.to,
                                                                         (Key *)d.link.to, r.cache, directory,
                                                                         1u << (g - 1), gpu[0].cells, cam);
            else if (plan.name == "dense")
                UNPACK(true);
            else if (plan.sparse)
                applyRuns<false><<<(r.sizes.y + 7) / 8, 256, 0, stream>>>(
                    r.sizes.y, (uint2 *)r.scan.to, (Key *)d.link.to, r.cache, directory, 1u << (g - 1),
                    gpu[0].cells, cam);
            else if (delta)
                UNPACK(true);
            else
                UNPACK(false);
#undef UNPACK
            if (profile)
                s[g].decode.end(stream);
        }
        if (profile)
            merge.begin(stream);
#define MERGE(U)                                                                                             \
    resolve<U><<<N / 256, 256, 0, stream>>>(result, gpu[0].cells, delta ? cache(1, cards) : nullptr,         \
                                            cache(2, cards), cache(3, cards), gpu[0].reuse, snapshot.keys)
        if (direct)
            mergeCurrent<<<N/256,256,0,stream>>>(result,gpu[0].cells,gpu[0].image.keys,
                                                packed[1],packed[2],packed[3]);
        else if (plan.sparse)
            composeActive<<<N / 256, 256, 0, stream>>>(result, gpu[0].image.keys, gpu[0].cells,
                                                       cache(1, cards), cache(2, cards), cache(3, cards),
                                                       plan.name == "dense" ? nullptr : directory);
        else if (reuse)
            MERGE(false);
        else
            MERGE(true);
#undef MERGE
        if (profile)
            merge.end(stream);
        CU(cudaStreamSynchronize(stream));
        // All device streams have completed the count readback at this point.
        if (moved && plan.linked)
            for (int g=0; g<cards; ++g) chains[g].checkSize();
        if (audit && details.is_open()) {
            for (int g = 0; g < cards; g++) {
                selectGpu(g);
                CU(cudaMemset(counts[g], 0, 36));
                if (update && (plan.name == "tiles" || plan.name == "final")) {
                    compareTiles<<<NT, 256>>>(history[g], gpu[g].image.keys, counts[g] + 6, changes[g]);
                    if (plan.name == "final") {
                        int first = int(1LL * g * count / cards), last = int(1LL * (g + 1) * count / cards);
                        int blocks = (last + CLUSTER - 1) / CLUSTER - first / CLUSTER;
                        affected<<<(blocks + 255) / 256, 256>>>(gpu[g].boxes, first / CLUSTER, blocks, cam,
                                                                prior, (unsigned *)gpu[g].reuse,
                                                                counts[g] + 7);
                    }
                }
                coverage<<<N / 256, 256>>>(gpu[g].cells, history[g], gpu[g].image.keys, cam, prior, update,
                                           counts[g],
                                           !g && plan.sparse && !direct && plan.name != "dense" ? directory : nullptr);
                // The warm-up has no readout. Its default-stream coverage writes
                // history, which a nonblocking draw stream may clear at reset.
                // Order the audit before returning, including one-card runs.
                CU(cudaStreamSynchronize(nullptr));
            }
            selectGpu(0);
        }
        if (audit && (plan.sparse || (delta && !reuse))) {
            // Include occluded keys and removals, even on routes without any traffic.
            for (int g = 1; g < cards; g++) {
                auto &d = gpu[g];
                selectGpu(g);
                CU(cudaMemcpy(d.link.stage, d.image.keys, N * 8ull, cudaMemcpyDeviceToHost));
                selectGpu(0);
                CU(cudaMemcpy(localRef[0].keys, d.link.stage, N * 8ull, cudaMemcpyHostToDevice));
                CU(cudaMemset(localErrors[0], 0, 4));
                if (direct) {
                    auditCurrent<<<N/256,256>>>(localRef[0].keys,packed[g],localErrors[0]);
                    unsigned wrong;
                    CU(cudaMemcpy(&wrong,localErrors[0],4,cudaMemcpyDeviceToHost));
                    row.remote[g]=wrong;
                    require(!wrong,"direct payload mismatch");
                } else {
                    Image actual{d.r.cache,nullptr,0,N};
                    row.remote[g]=verifyImage<false>(localRef[0],actual,auditErrors[0],"remote",g).keys;
                }
            }
        }
        if (build) {
            auto at = Clock::now();
            construct(cam, true);
            lastCost = row.build = elapsed(at);
        }
        return result;
    }
    Image timedFrame(Camera cam, const Plan &plan, bool reset, bool force, double &ms,
                     const FeedbackSample *injected=nullptr) {
        auto start = Clock::now();
        Image image = frame(cam,plan,reset,force);
        ms = elapsed(start);
        if (row.phase != "same") {
            previous = injected ? injected->frame : ms;
            if (injected && row.phase=="build") lastCost = injected->build;
        }
        return image;
    }
    Image continuousFrame(Camera cam, const Plan &plan, bool reset, bool force,
                          const FeedbackSample *injected=nullptr) {
        double ms;
        if (plan.name=="costV3")
            return timedFrame(cam,plan,reset,force,ms,injected);
        return frame(cam,plan,reset,force);
    }
    void readout(string const &name, Plan const &plan, int i) {
        if (row.phase == "same")
            return;
        if (row.phase == "reuse")
            row.tiles = count_if(hostMask, hostMask + NT, [](unsigned char v) { return v != 0; });
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            auto &d = gpu[g];
            float t;
            CU(cudaEventElapsedTime(&t, d.begin, d.end));
            row.raster = max(row.raster, t);
            if (profile && plan.isList() && listProfile.is_open()) {
                float fill=0,sort=0,build=0,query=0;
                if (listBuild) {
                    CU(cudaEventElapsedTime(&fill,d.begin,filled[g]));
                    if (plan.orderedList()) CU(cudaEventElapsedTime(&sort,filled[g],sortedAt[g]));
                    CU(cudaEventElapsedTime(&build,d.begin,ordered[g]));
                }
                CU(cudaEventElapsedTime(&query,ordered[g],d.end));
                listProfile<<name<<","<<plan.name<<","<<i<<","<<g<<","<<fill<<","<<sort<<","<<build<<","<<query<<"\n";
            }
            if (audit && plan.isTop() && prefixesLog.is_open()) {
                unsigned v[8];
                CU(cudaMemcpy(v, queryCounts[g], sizeof(v), cudaMemcpyDeviceToHost));
                require(v[0]==*lists[g].sizeHost && v[5]<=v[4] && v[4]<=v[3] && !v[7], "prefix diagnostics");
                prefixesLog << name << "," << plan.name << "," << i << "," << g;
                for(auto value : v) prefixesLog << "," << value;
                prefixesLog << "," << Prefix::bytes(plan.depth()) + (plan.hasMinimum() ? 4ull*N : 0ull) << "\n";
            }
            if (audit && (plan.orderedList() || plan.name == "listH")) {
                unsigned v[10];
                CU(cudaMemcpy(v,queryCounts[g],sizeof(v),cudaMemcpyDeviceToHost));
                require(!v[7] && v[2]<=v[0] && v[8]<=v[3] && v[1]-v[8]<=v[2] &&
                        v[9]<=v[0]-v[2] && v[0]==*lists[g].sizeHost,"ordered list audit");
                if (plan.name == "listH")
                    require(v[2] == v[0] - v[9], "linear height query count");
                auto &file = plan.name == "listH" ? linearQueries : plan.hasMinimum() ? boundedQueries : queries;
                if (file.is_open()) {
                    file<<name<<","<<i<<","<<g;
                    for (int j=0;j<(plan.hasMinimum()?10:8);j++) file<<","<<v[j];
                    file<<","<<lists[g].bytes() + (plan.hasMinimum()?4ull*N:0)<<"\n";
                }
            }
            if (audit) {
                Key a[2];
                CU(cudaMemcpy(a, d.work, 16, cudaMemcpyDeviceToHost));
                if (details.is_open()) {
                    unsigned v[9];
                    CU(cudaMemcpy(v, counts[g], 36, cudaMemcpyDeviceToHost));
                    if (i == 0)
                        require(v[0] == v[2], "audit reset: changes must equal nonempty keys");
                    int dirty = 0;
                    if (row.phase == "update" || plan.isTop()) {
                        CU(cudaMemcpy(hostMask, d.reuse, NT, cudaMemcpyDeviceToHost));
                        dirty = std::count(hostMask, hostMask + NT, 0);
                    }
                    if (getenv("MAPS") && name == "map" && i == 20 && !g &&
                        (plan.name == "tiles" || plan.name == "final")) {
                        string path = string(getenv("MAPS")) + "/" + plan.name;
                        ofstream(path + ".mask", ios::binary).write((char *)hostMask, NT);
                        vector<unsigned char> map(N);
                        CU(cudaMemcpy(map.data(), changes[g], N, cudaMemcpyDeviceToHost));
                        ofstream(path + ".pixels", ios::binary).write((char *)map.data(), N);
                    }
                    details << name << "," << plan.name << "," << i << "," << g;
                    for (int j = 0; j < 6; j++)
                        details << "," << v[j];
                    details << "," << dirty << "," << a[0] << "," << a[1] << "," << t << ","
                            << (plan.isList() ? lists[g].bytes() + (plan.hasMinimum()?4ull*N:0) : 0) << "," << v[6] << "," << v[7]
                            << "," << v[8] << "\n";
                }
                row.clusters += a[0];
                row.fragments += a[1];
            }
            if (profile && row.phase == "update")
                row.seedMs = max(row.seedMs, seed[g].ms());
            if (!profile || !g)
                continue;
            row.pack = max(row.pack, s[g].encode.ms());
            if (!d.r.sizes.x)
                continue;
            row.out = max(row.out, s[g].outbound.ms());
            selectGpu(0);
            row.in = max(row.in, s[g].inbound.ms());
            row.unpack += s[g].decode.ms();
        }
        selectGpu(0);
        if (profile && copied && getenv("SNAPSHOT"))
            ofstream(getenv("SNAPSHOT"), ios::app)
                << name << "," << plan.name << "," << i << "," << snapshotCopy.ms() << "\n";
        if (profile)
            row.resolveMs = merge.ms();
    }
};
#ifdef STABLE_LAYOUT
#include "major_layout.cuh"
#endif
#ifndef COORD_LIBRARY
int main(int argc, char **argv) {
    try {
        require(argc >= 7, "bench cells trace cases rounds copies arms...");
        vector<int> groups;
        auto data=loadCells(argv[1],groups);
        int cards = getenv("CARDS") ? stoi(getenv("CARDS")) : 4;
        require(cards == 1 || cards == 2 || cards == 4, "cards");
#ifdef STABLE_LAYOUT
        StableLayout layout(data, cards, getenv("LAYERS")!=nullptr);
#else
        if (getenv("LAYERS"))
            stable_sort(data.begin(), data.end(),
                        [](Cell x, Cell y) { return x.loc / (DX * DY) < y.loc / (DX * DY); });
#endif
        Bench b(data, cards);
        int rounds = stoi(argv[4]);
        b.copies = stoi(argv[5]);
        require(rounds > 0 && b.copies > 0, "invalid rounds or copies");
        vector<Plan> plans;
        for (int i = 6; i < argc; i++)
            plans.emplace_back(argv[i]);
        constexpr int maxFrames = N > 1920*1080 ? 180 : 600;
        Key *gold = (Key *)allocateGpu(12ull * maxFrames * N);
        unsigned *err = (unsigned *)allocateGpu(8);
        ifstream in(argv[3]);
        string name;
        int zoom, len = 0;
        cout << "trace,round,method,frame,phase,ms,query,build,raster,pack,d2h,h2d,decode,merge,payload,"
                "index,control,tiles,clusters,fragments,wrong,mask_errors,seed_ms\n"
             << fixed << setprecision(6);
        while (in >> name >> zoom >> len) {
            require(len > 0 && len <= maxFrames, "length");
            auto frames = trace(argv[2], name, "W6", len);
            vector<Camera> cams;
            for (auto &a : frames)
                cams.push_back(camera(a, zoom, groups));
            cerr << name << " reference\n";
#ifdef STABLE_LAYOUT
            layout.reference(b.gpu[0].cells, true);
#endif
            b.useBoxes = false;
            for (int i = 0; i < len; i++) {
                auto img = b.draw(cams[i], 1, 0, true, true);
                if (getenv("DUMP") && (i == 0 || i == 10 || i == 20)) {
                    vector<unsigned> colors(N);
                    CU(cudaMemcpy(colors.data(), img.color, N * 4, cudaMemcpyDeviceToHost));
                    ofstream(string(getenv("DUMP")) + "/" + name + to_string(i) + ".rgba", ios::binary)
                        .write((char *)colors.data(), N * 4);
                }
                CU(cudaMemcpy(gold + 3ull * N * i / 2, img.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
            CU(cudaDeviceSynchronize());
            b.useBoxes = true;
#ifdef STABLE_LAYOUT
            layout.reference(b.gpu[0].cells, false);
#endif
            for (int rep = -1; rep <= rounds; rep++) {
                b.profile = rep == -1;
                b.audit = rep == 0;
                for (size_t j = 0; j < plans.size(); j++) {
                    auto &p = plans[(j + rep + 1) % plans.size()];
                    cerr << name << " " << rep << " " << p.name << "\n";
                    for (int i = 0; i < 8; i++)
                        b.frame(cams[0], p, !i, !i);
                    for (int i = 0; i < len; i++) {
                        bool force = !i || frames[i].action == "anchor" || frames[i].action == "new_view";
                        double ms;
                        Image img = b.timedFrame(cams[i], p, !i, force, ms);
                        b.readout(name, p, i);
                        auto &r = b.row;
                        Image ref = imageAt(gold + 3ull * N * i / 2, 0, N);
                        CU(cudaMemset(err, 0, 8));
                        comparePixels<<<N / 256, 256>>>(ref, img, err);
                        if (r.phase == "reuse")
                            auditTiles<<<NT, 256>>>(ref, b.snapshot, b.gpu[0].reuse, err + 1);
                        unsigned e[2];
                        CU(cudaMemcpy(e, err, 8, cudaMemcpyDeviceToHost));
                        require(!e[0] && !e[1], "pixel or certificate mismatch");
                        cout << name << "," << rep << "," << p.name << "," << i << "," << r.phase << "," << ms
                             << "," << r.query << "," << r.build << "," << r.raster << "," << r.pack << ","
                             << r.out << "," << r.in << "," << r.unpack << "," << r.resolveMs << ","
                             << r.payload << "," << r.index << "," << r.control << "," << r.tiles << ","
                             << r.clusters << "," << r.fragments << "," << e[0] << "," << e[1] << ","
                             << r.seedMs << "\n";
                    }
                    cout.flush();
                    if (rep > 0 && getenv("CONTINUOUS")) {
                        auto start = Clock::now();
                        for (int i = 0; i < len; i++)
                            b.continuousFrame(cams[i], p, !i,
                                    !i || frames[i].action == "anchor" || frames[i].action == "new_view");
                        double wall = elapsed(start);
                        verifyImage<true>(imageAt(gold+3ull*N*(len-1)/2,0,N),b.result,b.auditErrors[0],"wall",0);
                        ofstream(getenv("CONTINUOUS"), ios::app)
                            << name << "," << rep << "," << p.name << "," << wall << "\n";
                    }
                }
            }
        }
        require(in.eof() && len > 0, "invalid cases");
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 1;
    }
}

#endif
