// Fixed-view screen-space controls. All counts, rebinding and initial list
// construction are timed. Per-frame comparisons follow each formal timer.
// Diagnostics run in round zero. The continuous replay omits checks.
#define ARCH_CONTRAST
#define COORD_LIBRARY
#include "coord.cu"

static Cuts equalBands() {
    Cuts cut{0, 0, 0, 0, H};
    for (int j = 1; j < 4; j++)
        cut[j] = B * ((SY * j + 2) / 4);
    return cut;
}

// Count each cluster that passed first-frame culling once per tile row it
// touches. GPU 0 has a complete copy. The histogram cannot see a future frame.
__global__ void firstLoad(const Bounds *boxes, int n, Camera c, unsigned *out) {
    __shared__ unsigned hist[SY];
    if (threadIdx.x < SY)
        hist[threadIdx.x] = 0;
    __syncthreads();
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n) {
        Bounds b = boxes[idx];
        if (!discard(b, c)) {
            float y = H * .5f + dot3(c.u, b.center), ry = 1.f + projectedExtent(c.u, b.radius);
            int i = max(0, int((y - ry) / B)), j = min(SY - 1, int((y + ry) / B));
            for (int k = i; k <= j; k++)
                atomicAdd(hist + k, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < SY && hist[threadIdx.x])
        atomicAdd(out + threadIdx.x, hist[threadIdx.x]);
}

// Disjoint rows are final pixels. There is no depth reduction or replica
// directory on the receiving GPU, and its own strip remains locally valid.
template <bool ids>
__global__ void placeRuns(Key *dst, int begin, unsigned runs, const uint2 *index, const unsigned *payload,
                          const Cell *cells, Camera c) {
    unsigned lane = threadIdx.x % 32, i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= runs)
        return;
    uint2 u = index[i];
    if (lane > (u.x & 31))
        return;
    unsigned p = begin + (u.x >> 5) + lane;
    Key k = ~Key(0);
    if constexpr (ids) {
        unsigned id = payload[u.y + lane];
        if (id != ~0u) {
            V pos = samplePoint(cells, id, p, c);
            k = (Key(__float_as_uint(2.f - dot3(c.eye, pos))) << 32) | id;
        }
    } else
        k = ((const Key *)payload)[u.y + lane];
    dst[p] = k;
}

struct Screen {
    Bench &b;
    unsigned *hist = nullptr, *work = nullptr;
    Cuts rows = equalBands(), next = equalBands();
    bool migrate = false;
    Camera prior{};
    explicit Screen(Bench &bench) : b(bench) {
        selectGpu(0);
        hist = (unsigned *)allocateGpu(SY * sizeof(unsigned));
        work = (unsigned *)allocatePinned(SY * sizeof(unsigned));
    }
    void balance() {
        long long prefix[SY + 1]{};
        for (int i = 0; i < SY; i++)
            prefix[i + 1] = prefix[i] + work[i];
        if (!prefix[SY])
            return;
        for (int j = 1; j < 4; j++) {
            int best = next[j - 1] / B + 1;
            for (int i = best + 1; i <= SY - (4 - j); i++)
                if (abs(4 * prefix[i] - j * prefix[SY]) < abs(4 * prefix[best] - j * prefix[SY]))
                    best = i;
            next[j] = best * B;
        }
    }
    Image frame(Camera c, const string &arm, bool reset, bool force) {
        bool moved = reset || force || !sameViewCert(c, prior);
        bool adaptive = arm == "sfHist", ids = arm != "sfV";
        bool incremental = arm == "sfUniform" || adaptive;
        if (moved)
            rows = next = equalBands();
        migrate = rows != next;
        rows = next;
        auto &r = b.row;
        r = {};
        auto &root = b.gpu[0];
        if (!moved && !migrate && c.d == prior.d &&
            equal(begin(c.hidden), end(c.hidden), begin(prior.hidden))) {
            r.phase = "same";
            return root.image;
        }
        const bool cold = moved || migrate;
        const bool update = incremental && !cold;
        r.phase = migrate ? "migrate" : update ? "update" : "full";
        if (cold) {
            prepareBins(b.gpu, b.count, 4, c, &rows);
            hostControl += 4 * sizeof(int);
        }
        for (int g = 0; g < 4; g++) {
            selectGpu(g);
            auto &d = b.gpu[g];
            auto stream = d.stream;
            const int start = rows[g] * W, n = (rows[g + 1] - rows[g]) * W;
            Image band{d.image.keys + start, d.image.color + start, rows[g], n};
            if (cold && incremental)
                CU(cudaMemsetAsync(d.reuse, 1, NT, stream)); // tiles outside this strip stay valid
            if (update) {
                int firstTile = rows[g] / B * NX;
                int tiles = ((rows[g + 1] + B - 1) / B) * NX - firstTile;
                keepWinners<<<tiles, 256, 0, stream>>>(d.cells, d.image.keys, d.image.keys, c, prior.d,
                                                       d.reuse, firstTile);
            } else {
                // In the non-delta protocol the receiving framebuffer starts empty every frame.
                int clear = (!g && (cold || !ids)) ? N : n;
                CU(cudaMemsetAsync(band.keys, 255, 8ull * clear, stream));
            }
            if (b.audit)
                CU(cudaMemsetAsync(d.work, 0, 16, stream));
            drawBin(g, d, 0, b.count, c, prior, band, update, b.audit);
            if (!g) {
                if (adaptive && moved) {
                    int blocks = (b.count + CLUSTER - 1) / CLUSTER;
                    CU(cudaMemsetAsync(hist, 0, SY * 4, stream));
                    firstLoad<<<(blocks + 255) / 256, 256, 0, stream>>>(d.boxes, blocks, c, hist);
                    CU(cudaMemcpyAsync(work, hist, SY * 4, cudaMemcpyDeviceToHost, stream));
                    hostControl += SY * 4;
                }
                continue;
            }
            auto &runs = d.r;
            CU(cudaMemsetAsync(runs.counter, 0, 8, stream));
            if (ids) {
                if (cold) {
                    CU(cudaMemsetAsync(runs.last, 255, 8ull * n, stream));
                    CU(cudaMemsetAsync(b.occupied[g], 0, n / 32 * 4, stream));
                }
                encode<true, true, true, true, true><<<n / 256, 256, 0, stream>>>(
                    band, nullptr, runs.counter, runs.index, runs.pixels, runs.last, b.occupied[g]);
            } else
                encode<true, false, true><<<n / 256, 256, 0, stream>>>(band, nullptr, runs.counter,
                                                                       runs.index, runs.pixels, nullptr);
            CU(cudaMemcpyAsync(b.s[g].sizes, runs.counter, 8, cudaMemcpyDeviceToHost, stream));
            r.control += 8;
        }
        for (int g = 1; g < 4; g++) {
            selectGpu(g);
            auto &d = b.gpu[g];
            auto &runs = d.r;
            CU(cudaStreamSynchronize(d.stream));
            runs.sizes = *b.s[g].sizes;
            if (!runs.sizes.x)
                continue;
            size_t bytes = (ids ? 4ull : 8ull) * runs.sizes.x;
            r.payload += bytes;
            r.index += runs.indexBytes();
            CU(cudaMemcpyAsync(runs.scan.stage, runs.index, runs.indexBytes(), cudaMemcpyDeviceToHost,
                               d.stream));
            CU(cudaMemcpyAsync(d.link.stage, runs.pixels, bytes, cudaMemcpyDeviceToHost, d.stream));
        }
        for (int g = 1; g < 4; g++) {
            auto &d = b.gpu[g];
            auto &runs = d.r;
            if (!runs.sizes.x)
                continue;
            selectGpu(g);
            CU(cudaStreamSynchronize(d.stream));
            selectGpu(0);
            auto stream = d.link.receive;
            CU(cudaMemcpyAsync(runs.scan.to, runs.scan.stage, runs.indexBytes(), cudaMemcpyHostToDevice,
                               stream));
            CU(cudaMemcpyAsync(d.link.to, d.link.stage, (ids ? 4ull : 8ull) * runs.sizes.x,
                               cudaMemcpyHostToDevice, stream));
        }
        selectGpu(0);
        for (int g = 1; g < 4; g++) {
            auto &d = b.gpu[g];
            auto &runs = d.r;
            if (!runs.sizes.x)
                continue;
            CU(cudaStreamSynchronize(d.link.receive));
#define PLACE(I)                                                                                             \
    placeRuns<I><<<(runs.sizes.y + 7) / 8, 256, 0, root.stream>>>(                                           \
        root.image.keys, rows[g] * W, runs.sizes.y, (const uint2 *)runs.scan.to,                             \
        (const unsigned *)d.link.to, root.cells, c)
            if (ids)
                PLACE(true);
            else
                PLACE(false);
#undef PLACE
        }
        cellColors<<<N / 256, 256, 0, root.stream>>>(root.cells, root.image);
        CU(cudaStreamSynchronize(root.stream));
        if (adaptive && moved)
            balance();
        prior = c;
        return root.image;
    }

    // The local truth of a disjoint band is exactly the uncropped reference in
    // that band. Check it before relying on final image equality alone.
    void check(Image ref, unsigned *err) {
        for (int g = 0; g < 4; g++) {
            auto &d = b.gpu[g];
            int start = rows[g] * W, n = (rows[g + 1] - rows[g]) * W;
            Key *current = d.image.keys + start;
            if (g) {
                selectGpu(g);
                CU(cudaMemcpy(d.link.stage, current, 8ull * n, cudaMemcpyDeviceToHost));
                selectGpu(0);
                current = b.extra;
                CU(cudaMemcpy(current, d.link.stage, 8ull * n, cudaMemcpyHostToDevice));
            }
            CU(cudaMemset(err, 0, 4));
            checkLocal<<<n / 256, 256>>>(ref.keys + start, current, err);
            if (g)
                checkLocal<<<n / 256, 256>>>(b.gpu[0].image.keys + start, current, err);
            unsigned bad;
            CU(cudaMemcpy(&bad, err, 4, cudaMemcpyDeviceToHost));
            require(!bad, "local screen strip or received image mismatch");
        }
    }
};

struct Arm {
    string name;
    bool screen, single, compact;
    Plan plan;
    explicit Arm(string tag)
        : name(tag), screen(tag.rfind("sf", 0) == 0), single(tag == "single" || tag == "oneView"),
          compact(tag == "slView" || tag == "oneView"), plan(tag == "V" || tag == "fullID" ? tag : "final") {
        require(single || compact || tag == "V" || tag == "fullID" || tag == "final" || tag == "sfV" ||
                    tag == "sfFull" || tag == "sfUniform" || tag == "sfHist",
                "arm");
    }
};

struct Work {
    unsigned long long cells[4]{}, clusters[4]{}, fragments[4]{}, repeatedCells = 0, repeatedClusters = 0;
    int list[4]{};
    void read(Bench &b, const Arm &a, const string &phase) {
        if (phase == "same")
            return;
        int n = (b.count + CLUSTER - 1) / CLUSTER;
        vector<unsigned char> seen(n, 0), selected(n);
        for (int g = 0; g < b.cards; g++) {
            selectGpu(g);
            Key measured[2]{};
            CU(cudaMemcpy(measured, b.gpu[g].work, 16, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(selected.data(), bins[g].marks, n, cudaMemcpyDeviceToHost));
            int first = a.screen ? 0 : int(1LL * g * b.count / b.cards),
                end = a.screen ? b.count : int(1LL * (g + 1) * b.count / b.cards);
            list[g] =
                (a.screen || a.compact) ? bins[g].count : (end + CLUSTER - 1) / CLUSTER - first / CLUSTER;
            for (int j = 0; j < n; j++)
                if (selected[j]) {
                    int count = min((j + 1) * CLUSTER, end) - max(j * CLUSTER, first);
                    require(count > 0, "empty cluster");
                    cells[g] += count;
                    clusters[g]++;
                    if (seen[j]++) {
                        repeatedClusters++;
                        if (a.screen)
                            repeatedCells += count; // split SL clusters are disjoint at cell granularity
                    }
                }
            require(clusters[g] == measured[0] && clusters[g] <= unsigned(list[g]),
                    "selected work inconsistent");
            fragments[g] = measured[1];
        }
        selectGpu(0);
    }
};

// Probe exclusively the algorithm buffers in a clean process. The packet
// reserve is the full screen per sender for any legal adaptive ownership.
// References, common test harness over-allocation, and host memory are excluded.
static void probe(int n, const Arm &a) {
    int cards = a.single ? 1 : 4;
    int blocks = (n + CLUSTER - 1) / CLUSTER;
    bool ids = a.name != "sfV" && a.name != "V";
    size_t initial[4], total, finalFree;
    size_t requested[4]{};
    for (int g = 0; g < cards; g++) {
        selectGpu(g);
        CU(cudaFree(nullptr));
        CU(cudaMemGetInfo(initial + g, &total));
    }
    auto reserve = [&](int g, size_t bytes) {
        selectGpu(g);
        allocateGpu(bytes);
        requested[g] += bytes;
    };
    for (int g = 0; g < cards; g++) {
        reserve(g, sizeof(Cell) * size_t(n));
        reserve(g, sizeof(Bounds) * blocks);
        reserve(g, 12ull * N);
        if (a.name != "V" && a.name != "sfV" && a.name != "sfFull" && a.name != "fullID")
            reserve(g, NT);
        if (a.screen || a.compact) {
            reserve(g, blocks * sizeof(int));
            reserve(g, 4);
        }
        if (!g) {
            if (ids && !a.screen) {
                reserve(g, 12ull * N);
                reserve(g, N / 32 * 4);
            }
            if (a.name == "sfHist")
                reserve(g, SY * 4);
            continue;
        }
        reserve(g, 8);
        for (int dest : {g, 0}) {
            reserve(dest, N * 4ull);
            reserve(dest, N * (ids ? 4ull : 8ull));
        }
        if (ids) {
            reserve(g, 8ull * N);
            reserve(g, N / 32 * 4);
            if (!a.screen)
                reserve(0, 8ull * N);
        }
    }
    for (int g = 0; g < cards; g++) {
        selectGpu(g);
        CU(cudaDeviceSynchronize());
        CU(cudaMemGetInfo(&finalFree, &total));
        cout << a.name << "," << g << "," << requested[g] << "," << initial[g] - finalFree << "\n";
    }
}

int main(int argc, char **argv) {
    try {
        require(argc == 4 || argc >= 8,
                "arch cells --memory arm | cells trace cases rounds wall prefix arms...");
        ifstream f(argv[1], ios::ate | ios::binary);
        auto bytes = long(f.tellg());
        require(bytes > 0 && bytes % sizeof(Cell) == 0 && bytes / sizeof(Cell) < 1000000000, "file size");
        if (string(argv[2]) == "--memory") {
            probe(int(bytes / sizeof(Cell)), Arm(argv[3]));
            return 0;
        }
        require(argc >= 8, "arms");
        vector<Cell> data(bytes / sizeof(Cell));
        f.seekg(0);
        f.read((char *)data.data(), bytes);
        require(bool(f), "data");
        vector<int> groups, hist(133);
        for (auto c : data)
            hist.at(1 + c.loc / (DX * DY))++;
        for (int i = 1; i <= 132; i++)
            if (hist[i] >= 100000)
                groups.push_back(i);
        Bench four(data, 4), one(data, 1);
        int blocks = (four.count + CLUSTER - 1) / CLUSTER;
        for (int g = 0; g < 4; g++)
            bins[g].init(g, blocks);
        Screen screen(four);
        selectGpu(0);
        constexpr int maxFrames = 180;
        Key *gold = (Key *)allocateGpu(12ull * maxFrames * N);
        unsigned *err = (unsigned *)allocateGpu(4);
        ifstream cases(argv[3]);
        int rounds = stoi(argv[4]);
        ofstream wall(argv[5]);
        ofstream detail(argv[6]);
        require(wall.good() && detail.good() && rounds > 0, "outputs or repeats");
        vector<Arm> arms;
        for (int i = 7; i < argc; i++)
            arms.emplace_back(argv[i]);
        string name;
        int zoom = 0, length = 0;
        cout << "trace,round,method,frame,phase,ms,payload,index,control,host_control,wrong,cut1,cut2,cut3\n"
             << fixed << setprecision(6);
        detail << "trace,method,frame,gpu,tasks,clusters,cells,fragments,duplicate_cells_frame,duplicate_"
                  "clusters_frame\n";
        wall << fixed << setprecision(6);
        while (cases >> name >> zoom >> length) {
            require(length > 0 && length <= maxFrames, "trace length");
            auto frames = trace(argv[2], name, "W6", length);
            vector<Camera> cams;
            for (auto &x : frames)
                cams.push_back(camera(x, zoom, groups));
            cerr << name << " reference\n";
            four.useBoxes = false;
            for (int i = 0; i < length; i++) {
                auto img = four.draw(cams[i], 1, 0, true, true);
                CU(cudaMemcpy(gold + 3ull * N * i / 2, img.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
            CU(cudaDeviceSynchronize());
            four.useBoxes = true;
            for (int rep = 0; rep <= rounds; rep++)
                for (size_t j = 0; j < arms.size(); j++) {
                    auto &a = arms[(j + rep) % arms.size()];
                    Bench &b = a.single ? one : four;
                    useViewList = a.compact;
                    b.audit = false;
                    cerr << name << " " << rep << " " << a.name << "\n";
                    auto run = [&](int i, bool reset, bool force) {
                        hostControl = 0;
                        return a.screen ? screen.frame(cams[i], a.name, reset, force)
                                        : b.frame(cams[i], a.plan, reset, force);
                    };
                    for (int k = 0; k < 8; k++)
                        run(0, !k, !k);
                    b.audit = rep == 0;
                    for (int i = 0; i < length; i++) {
                        if (b.audit)
                            for (int g = 0; g < b.cards; g++) {
                                selectGpu(g);
                                CU(cudaMemsetAsync(bins[g].marks, 0, blocks, b.gpu[g].stream));
                            }
                        selectGpu(0);
                        bool force = !i || frames[i].action == "anchor" || frames[i].action == "new_view";
                        auto t = Clock::now();
                        Image image = run(i, !i, force);
                        double ms = elapsed(t);
                        selectGpu(0);
                        auto ref = imageAt(gold + 3ull * N * i / 2, 0, N);
                        CU(cudaMemset(err, 0, 4));
                        comparePixels<<<N / 256, 256>>>(ref, image, err);
                        unsigned bad;
                        CU(cudaMemcpy(&bad, err, 4, cudaMemcpyDeviceToHost));
                        require(!bad, "architecture mismatch");
                        auto &s = b.row;
                        if (b.audit) {
                            if (a.screen)
                                screen.check(ref, err);
                            Work work;
                            work.read(b, a, s.phase);
                            for (int g = 0; g < b.cards; g++) {
                                detail << name << "," << a.name << "," << i << "," << g << "," << work.list[g]
                                       << "," << work.clusters[g] << "," << work.cells[g] << ","
                                       << work.fragments[g] << "," << work.repeatedCells << ","
                                       << work.repeatedClusters << "\n";
                            }
                        }
                        cout << name << "," << rep << "," << a.name << "," << i << "," << s.phase << "," << ms
                             << "," << s.payload << "," << s.index << "," << s.control << "," << hostControl
                             << "," << bad;
                        for (int k = 1; k <= 3; k++)
                            cout << "," << (a.screen ? screen.rows[k] : 0);
                        cout << "\n";
                    }
                    cout.flush();
                    detail.flush();
                    if (rep > 0) {
                        auto t = Clock::now();
                        for (int i = 0; i < length; i++)
                            run(i, !i, !i || frames[i].action == "anchor" || frames[i].action == "new_view");
                        double ms = elapsed(t);
                        wall << name << "," << rep << "," << a.name << "," << ms << endl;
                    }
                }
        }
        require(cases.eof() && length, "cases");
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 1;
    }
}
