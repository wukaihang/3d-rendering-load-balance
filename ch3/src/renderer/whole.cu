// REGIS II top surfaces at their original 100 m spacing. Single and multi-GPU
// arms share the same packed cells, projection, stable IDs, and CUDA rasterizer.
// Based on the 7016cf8 review probe, including the Kendall adaptation in whole.cuh.
#include "transfer.cuh"
#include <cfenv>
#include <iomanip>
#include "certificate.hpp"
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return chrono::duration<double, milli>(Clock::now() - start).count();
}
static Image imageAt(void *raw, int pos, int n) {
    Key *ptr = static_cast<Key *>(raw);
    return {ptr, reinterpret_cast<unsigned *>(ptr + n), pos, n};
}
#ifndef SCREEN_W
#define SCREEN_W 1920
#define SCREEN_H 1080
#endif
#ifndef TILE_SIDE
#define TILE_SIDE 32
#endif
#ifndef CLUSTER
#define CLUSTER 128
#endif
constexpr int W = SCREEN_W, H = SCREEN_H, B = TILE_SIDE, N = W * H, NX = (W + B - 1) / B,
              NT = NX * ((H + B - 1) / B);
#include "pack.cuh"

struct Cell {
    unsigned loc;
    float a, b, c, d;
};
static_assert(sizeof(Cell) == 20);
#ifdef TERRAIN
constexpr int DX = 3600, DY = 3600;
#else
constexpr int DX = 2800, DY = 3250;
#endif
constexpr float Scale = 220000.f;
static int checkedCellCount(size_t count) {
    // File ordinal i produces 2i and 2i+1. Keep both the sentinel and
    // signed CUDA launch arithmetic out of the set of attainable values.
    require(count && count <= size_t(INT_MAX - CLUSTER) && 2ull*count <= UINT_MAX,
            "cell count exceeds stable ID or launch range");
    return int(count);
}
static inline void checkCell(const Cell &q) {
    if (q.loc/(DX*DY) >= 132 || q.loc%DX >= DX-1 || (q.loc/DX)%DY >= DY-1)
        throw runtime_error("invalid layer or grid cell location");
    // Bound all vertices away from the eye plane in every orientation.
    // A per-sample guard in the rasterizer also checks the interpolated value.
    for (float z: {q.a,q.b,q.c,q.d})
        if (!(fabsf(z) <= Scale)) throw runtime_error("nonfinite or out-of-domain elevation");
}
static void checkCamera(const Camera &c) {
    auto finiteAxis = [](V v) { return isfinite(dot3(v,v)) && dot3(v,v)>0; };
    if (c.w!=W || c.h!=H || !isfinite(c.d) || !finiteAxis(c.n) ||
        !finiteAxis(c.eye) || !finiteAxis(c.u) || !finiteAxis(c.r) ||
        fabsf(dot3(c.n,c.n)-1.f)>2.e-6f || fabsf(dot3(c.eye,c.eye)-1.f)>2.e-6f ||
        max(dot3(c.r,c.r),dot3(c.u,c.u)) > 1.e16f)
        throw runtime_error("invalid viewport, projection, normal or threshold");
    for (int g:c.hidden)
        if (g<0 || g>132) throw runtime_error("invalid hidden group");
}
static vector<Cell> loadCells(const string &path, vector<int> &groups) {
    ifstream file(path, ios::ate | ios::binary);
    auto bytes = long(file.tellg());
    require(bytes>0 && bytes%sizeof(Cell)==0, "invalid grid: "+path);
    vector<Cell> data(checkedCellCount(bytes/sizeof(Cell)));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()),bytes);
    require(bool(file),"incomplete grid: "+path);
    vector<unsigned> counts(133);
    for (const auto &q:data) {
        checkCell(q);
        ++counts[1+q.loc/(DX*DY)];
    }
    groups.clear();
    for (int g=1;g<=132;++g) if (counts[g]>=100000) groups.push_back(g);
    return data;
}

// A partition experiment may physically reorder cells. Keep the original file
// index as the visibility key, and use the inverse map for all key lookups.
#ifdef STABLE_LAYOUT
__device__ __constant__ const unsigned *physicalToFile;
__device__ __constant__ const unsigned *fileToPhysical;
#endif
__device__ inline unsigned cellOfKey(unsigned id) {
#ifdef STABLE_LAYOUT
    if (fileToPhysical) return fileToPhysical[id / 2];
#endif
    return id / 2;
}

// Optional stronger control for all GPU counts. Each fixed-size block has a
// conservative object-space bounding box. Keep borderline boxes. Check the
// culled results against full single-card rasterization for every camera.
struct Bounds {
    V center, radius;
    int group;
};
#ifdef REGIS_CULL
static vector<Bounds> makeBoxes(const vector<Cell> &cells) {
    vector<Bounds> out;
    for (size_t start = 0; start < cells.size(); start += CLUSTER) {
        V lo{2, 2, 2}, hi{-2, -2, -2};
        int group = 1 + cells[start].loc / (DX * DY);
        for (size_t i = start; i < min(start + CLUSTER, cells.size()); i++) {
            Cell q = cells[i];
            checkCell(q);
            if (int(1 + q.loc / (DX * DY)) != group)
                group = -1;
            int x = int(q.loc % DX) - DX / 2, y = int((q.loc / DX) % DY) - DY / 2;
            lo.x = min(lo.x, x * 100.f / Scale);
            hi.x = max(hi.x, (x + 1) * 100.f / Scale);
            lo.y = min(lo.y, y * 100.f / Scale);
            hi.y = max(hi.y, (y + 1) * 100.f / Scale);
            lo.z = min(lo.z, min({q.a, q.b, q.c, q.d}) / Scale);
            hi.z = max(hi.z, max({q.a, q.b, q.c, q.d}) / Scale);
        }
        out.push_back(
            {{(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2}, scaled(minus3(hi, lo), .5f), group});
    }
    return out;
}
__device__ inline float projectedExtent(V axis, V radius) {
    return dot3({fabsf(axis.x), fabsf(axis.y), fabsf(axis.z)}, radius);
}
__device__ inline bool discard(const Bounds &box, Camera cam) {
    for (int g : cam.hidden)
        if (g == box.group)
            return true;
    return dot3(cam.n, box.center) - projectedExtent(cam.n, box.radius) > cam.d + 1.e-5f ||
           fabsf(dot3(cam.r, box.center)) > cam.w * .5f + projectedExtent(cam.r, box.radius) + 1.f ||
           fabsf(dot3(cam.u, box.center)) > cam.h * .5f + projectedExtent(cam.u, box.radius) + 1.f;
}
#endif

// Query projected cluster bounds against the complement of the validity mask.
// Expand by a pixel to retain borderline samples at FP32 roundoff.
__device__ bool dirty(Bounds box, Camera c, const unsigned char *reuse) {
    float x = W * .5f + dot3(box.center, c.r), y = H * .5f + dot3(box.center, c.u);
    float dx = 1 + projectedExtent(c.r, box.radius), dy = 1 + projectedExtent(c.u, box.radius);
    for (int j = max(0, int((y - dy) / B)); j <= min(NT / NX - 1, int((y + dy) / B)); j++)
        for (int i = max(0, int((x - dx) / B)); i <= min(NX - 1, int((x + dx) / B)); i++)
            if (!reuse[j * NX + i])
                return true;
    return false;
}
__device__ inline bool enterUpdate(Bounds b, Camera cam, Camera prior, const unsigned char *reuse) {
    bool reveal = b.group < 0 || hidesCert(prior, b.group);
    bool advance = cam.d > prior.d &&
                   dot3(cam.n, b.center) + projectedExtent(cam.n, b.radius) >= prior.d - 1.e-5f;
    return reveal || advance || dirty(b, cam, reuse);
}
#ifdef ARCH_CONTRAST
// Only the separate architecture experiment binds this pointer in its audit pass.
__device__ unsigned char *architectureMarks;
#endif
template <bool cert, bool skip = false, bool audit = false, bool incremental = false,
          class Sink = std::nullptr_t, int indexing = 0>
__global__ void cellsKernel(const Cell *cells, int first, int end, Camera cam, Image image, CertRaw raw,
                            const Bounds *boxes, const unsigned char *reuse = nullptr, Key *work = nullptr, Camera prior = {}, Sink sink = nullptr,
                            const int *workset = nullptr) {
#ifdef REGIS_CULL
    // 0 = physical order, 1 = fixed viewport list, 2 = count followed by live indices.
    static_assert(indexing >= 0 && indexing <= 2);
    if constexpr (indexing == 2)
        if (blockIdx.x >= unsigned(workset[0])) return;
    int block = indexing ? workset[blockIdx.x + (indexing == 2)] : first / CLUSTER + blockIdx.x;
    // Even hidden and clipped geometry can become visible in a future query.
    // Only the viewport is invariant over the lifetime of a certificate.
    if (cert && boxes) {
        Bounds b = boxes[block];
        if (fabsf(dot3(cam.r, b.center)) > W * .5f + projectedExtent(cam.r, b.radius) + 1.f ||
            fabsf(dot3(cam.u, b.center)) > H * .5f + projectedExtent(cam.u, b.radius) + 1.f)
            return;
    }
    if (!cert && boxes && discard(boxes[block], cam))
        return;
    if constexpr (incremental) {
        // Only newly admitted fragments can beat a surviving previous minimum.
        // On mixed-group clusters conservatively keep all possible reveals.
        if (!enterUpdate(boxes[block], cam, prior, reuse))
            return;
    }
    if constexpr (skip)
        if (!dirty(boxes[block], cam, reuse))
            return;
    if constexpr (audit)
        if (!threadIdx.x) {
            atomicAdd(work, 1ull);
#ifdef ARCH_CONTRAST
            if (architectureMarks) architectureMarks[block] = 1;
#endif
        }
    int i = block * CLUSTER + threadIdx.x;
    if (i < first)
        return;
#else
    int i = first + blockIdx.x * blockDim.x + threadIdx.x;
#endif
    if (i >= end)
        return;
    const auto q = cells[i];
    int group = 1 + q.loc / (DX * DY);
    if constexpr (!cert) {
        for (int g : cam.hidden)
            if (g == group)
                return;
    }
    int x = int(q.loc % DX) - DX / 2, y = int((q.loc / DX) % DY) - DY / 2;
    float l = (100.f * x) / Scale, r = (100.f * (x + 1)) / Scale, s = (100.f * y) / Scale,
          t = (100.f * (y + 1)) / Scale;
    V a{l, s, q.a / Scale}, b{r, s, q.b / Scale}, c{r, t, q.c / Scale}, d{l, t, q.d / Scale};
    unsigned original = unsigned(i);
#ifdef STABLE_LAYOUT
    if (physicalToFile) original = physicalToFile[i];
#endif
    raster<cert>(Tri{{a, b, c}, group}, 2u * original, cam, image, raw, audit ? work + 1 : nullptr, sink);
    raster<cert>(Tri{{a, c, d}, group}, 2u * original + 1, cam, image, raw, audit ? work + 1 : nullptr, sink);
}

__global__ void cellColors(const Cell *cells, Image img) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) {
        Key k = img.keys[i];
        img.color[i] = k == ~Key(0) ? 0xff261e17u : rgba(1 + cells[cellOfKey(unsigned(k))].loc / (DX * DY));
    }
}

#include "whole.cuh"
struct Device {
    int compactBlocks = 0;
    Key *work;
    cudaEvent_t begin, end;
    Runs r;
    Cell *cells;
    Bounds *boxes;
    Image image;
    cudaStream_t stream;
    Packet *payload;
    unsigned char *reuse;
    int *counter, number;
    Link link;
};

struct Test {
    double buildMs = 0, queryMs = 0, lastCost = 0, previous = 0;
    int stable = 0;
    Camera last{};
    bool check = false;
    FullTable full;
    int checked = 0, hit = 0;
    Device gpu[4]{};
    Image snapshot, result;
    CertRaw raw{};
    CertRecord *rec = nullptr;
    vector<CertRecord> cpu = vector<CertRecord>(NT);
    vector<unsigned char> mask = vector<unsigned char>(NT);
    Camera base{};
    int count;
    bool valid = false;
    long long remote = 0;
    bool rebuild = false;
    bool useBoxes = true;
    // Timed comparisons share the original workspace. A fresh process with
    // arm >= 0 allocates only the buffers used by that algorithm.
    template<class Cells>
    explicit Test(Cells &data, int arm = -1, int cards = 4) : count(checkedCellCount(data.size())) {
        require(cards==1 || cards==2 || cards==4, "unsupported partition count");
        require(fegetround()==FE_TONEAREST, "expected round-to-nearest");
        bool runs = arm < 0 || arm >= 3, delta = arm < 0 || arm >= 7;
        bool cert = arm < 0 || arm == 2 || arm == 8 || arm == 9 || arm >= 11;
        bool key = arm >= 5;
#ifdef REGIS_CULL
        const auto &boxes = makeBoxes(data);
#endif
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            auto &d = gpu[g];
            CU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
            CU(cudaEventCreate(&d.begin));
            CU(cudaEventCreate(&d.end));
            if (arm < 0)
                d.work = (Key *)allocateGpu(16);
            size_t bytes = data.size() * sizeof(Cell);
            d.cells = (Cell *)allocateGpu(bytes);
            CU(cudaMemcpy(d.cells, data.data(), bytes, cudaMemcpyHostToDevice));
#ifdef REGIS_CULL
            size_t boxBytes = boxes.size() * sizeof(Bounds);
            d.boxes = (Bounds *)allocateGpu(boxBytes);
            CU(cudaMemcpy(d.boxes, boxes.data(), boxBytes, cudaMemcpyHostToDevice));
#endif
            d.image = imageAt(allocateGpu(12ull * N), 0, N);
            if (arm != 0 && arm != 10)
                d.reuse = (unsigned char *)allocateGpu(NT);
            if (g) {
                size_t capacity = arm >= 0 && runs ? (key ? 8ull : 12ull) * N : NT * sizeof(Packet);
                d.payload = (Packet *)allocateGpu(capacity);
                if (arm < 0 || !runs)
                    d.counter = (int *)allocateGpu(4);
                d.link.init(g, d.payload, capacity, true);
                if (runs)
                    d.r.init(g, d.payload, delta);
            }
        }
        selectGpu(0);
        result = !key && cards > 1 ? imageAt(allocateGpu(12ull * N), 0, N) : gpu[0].image;
        snapshot = result;
        if (!cert)
            return;
        snapshot = imageAt(allocateGpu(12ull * N), 0, N);
        raw = {snapshot.keys,
               (unsigned *)allocateGpu(NT * 4),
               (unsigned *)allocateGpu(NT * 64 * 4),
               (unsigned *)allocateGpu(NT * 2048 * 4),
               B,
               NX};
        if (arm != 9 && arm != 15)
            rec = (CertRecord *)allocateGpu(NT * sizeof(CertRecord));
    }
    void construct(Camera cam, bool direct) {
        CU(cudaMemcpy(snapshot.keys, result.keys, 12ull * N, cudaMemcpyDeviceToDevice));
        CU(cudaMemset(raw.low, 0, NT * 4));
        CU(cudaMemset(raw.wins, 0, NT * 64 * 4));
        CU(cudaMemset(raw.tau, 255, NT * 2048 * 4));
        cellsKernel<true><<<(count + CLUSTER - 1) / CLUSTER, CLUSTER>>>(
            gpu[0].cells, 0, count, cam, snapshot, raw, nullptr);
        CU(cudaGetLastError());
        if (direct) {
            CU(cudaDeviceSynchronize());
            valid = true;
            base = cam;
            return;
        }
        reduceKernel<<<(NT + 127) / 128, 128>>>(raw, NT, rec);
        CU(cudaGetLastError());
        CU(cudaMemcpy(cpu.data(), rec, NT * sizeof(CertRecord), cudaMemcpyDeviceToHost));
        valid = true;
        base = cam;
    }
    Key *cache(int i, int cards) { return i < cards ? gpu[i].r.cache : nullptr; }
    Image draw(Camera cam, int cards, int m, bool force, bool cold = false) {
        auto queryStart = Clock::now();
        buildMs = 0;
        bool costSwitch = m == 12 || m == 15 || m == 16;
        bool skip = m == 12 || m == 15;
        if (cold) {
            stable = 0;
            lastCost = 0;
            previous = 0;
        }
        stable = !cold && !force && sameViewCert(cam, last) ? stable + 1 : 0;
        last = cam;
        // Simple switch waits four stable frames. Cost switch charges the last
        // rebuild against a conservative 20% saving per future stable frame.
        if (m >= 11) {
            int wait = costSwitch ? max(4, min(120, int(lastCost / max(.01, .2 * previous)))) : 4;
            // Feedback control: wait for four stable frames, delay building
            // when the previous submission exceeded the 1 ms local budget.
            if (m == 14 && previous > 1.)
                wait = 120;
            if (!stable)
                valid = false;
            m = (valid || stable >= wait) ? (m == 15 ? 9 : 8) : 10;
        }
        bool cert = m == 2 || m == 4 || m == 6 || m == 8 || m == 9, direct = m == 9, runs = m >= 3,
             key = m >= 5, delta = m >= 7;
        checked = hit = 0;
        remote = 0;
        rebuild = cert && (!valid || force || !sameViewCert(cam, base) || cam.hidden[2]);
        if (direct && !rebuild) {
            selectGpu(0);
            directCheck<false><<<NT, 160>>>(raw, cam, gpu[0].reuse);
            CU(cudaMemcpy(mask.data(), gpu[0].reuse, NT, cudaMemcpyDeviceToHost));
        } else if (cert) {
            for (int t = 0; t < NT; t++)
                mask[t] = !rebuild && validCert(cpu[t], cam);
        }
        queryMs = elapsed(queryStart);
        if (check && cert && !rebuild) {
            for (int t = 0; t < NT; t++) {
                bool v = full.reusable(cam, t);
                require(v == bool(mask[t]), "certificate query mismatch");
                checked++;
                hit += int(v);
            }
        }
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            auto &d = gpu[g];
            int first = int(static_cast<long long>(g) * count / cards);
            int end = int(static_cast<long long>(g + 1) * count / cards);
            CU(cudaMemsetAsync(d.image.keys, 255, 8ull * N, d.stream));
#ifdef REGIS_CULL
            int blocks = (end + CLUSTER - 1) / CLUSTER - first / CLUSTER;
#else
            int blocks = (end - first + 127) / 128;
#endif
            if (check)
                CU(cudaMemsetAsync(d.work, 0, 16, d.stream));
            bool prune = skip && cert && !rebuild;
            if (prune) {
                CU(cudaMemcpyAsync(d.reuse, mask.data(), NT, cudaMemcpyHostToDevice, d.stream));
                if (g)
                    remote += NT;
            }
            CU(cudaEventRecord(d.begin, d.stream));
#define DRAW(S, A)                                                                                           \
    cellsKernel<false, S, A><<<blocks, CLUSTER, 0, d.stream>>>(                                              \
        d.cells, first, end, cam, d.image, {}, useBoxes ? d.boxes : nullptr, d.reuse, d.work)
            if (check) {
                if (prune)
                    DRAW(true, true);
                else
                    DRAW(false, true);
            } else {
                if (prune)
                    DRAW(true, false);
                else
                    DRAW(false, false);
            }
#undef DRAW
            CU(cudaEventRecord(d.end, d.stream));
            CU(cudaGetLastError());
            if (!key)
                cellColors<<<(N + 255) / 256, 256, 0, d.stream>>>(d.cells, d.image);
            CU(cudaGetLastError());
        }
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            CU(cudaStreamSynchronize(gpu[g].stream));
        }
        if (cards == 1 && !key)
            return gpu[0].image;
        // For key-only methods the root output can overwrite the local image.
        // Keep the separately allocated result for H1/C1/K.
        static Image original = result;
        result = key ? gpu[0].image : original;
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            auto &d = gpu[g];
            if (skip && cert && !rebuild) { /* already on device */
            } else if (cert) {
                CU(cudaMemcpy(d.reuse, mask.data(), NT, cudaMemcpyHostToDevice));
                if (g)
                    remote += NT;
            } else if (m != 10)
                CU(cudaMemset(d.reuse, 0, NT));
            if (g && runs) {
                Runs &r = d.r;
                if (delta && cold)
                    CU(cudaMemset(r.last, 255, 8ull * N));
                CU(cudaMemset(r.counter, 0, 8));
#define ENCODE(K, D) encode<K, D><<<N / 256, 256>>>(d.image, d.reuse, r.counter, r.index, r.pixels, r.last)
                if (m == 10)
                    encode<true, true, true>
                        <<<N / 256, 256>>>(d.image, nullptr, r.counter, r.index, r.pixels, r.last);
                else if (delta)
                    ENCODE(true, true);
                else if (key)
                    ENCODE(true, false);
                else
                    ENCODE(false, false);
#undef ENCODE
            } else if (g) {
                CU(cudaMemset(d.counter, 0, 4));
                packKernel<<<NT, 256>>>(d.image, W, NX, d.reuse, d.payload, d.counter);
            } else if (key) {
                if (delta && cold)
                    for (int j = 1; j < cards; j++)
                        CU(cudaMemset(gpu[j].r.cache, 255, 8ull * N));

            } else
                initializeKernel<<<(N + 255) / 256, 256>>>(result, d.image, snapshot, d.reuse, W, NX);
            CU(cudaGetLastError());
        }
        for (int g = 1; g < cards; g++) {
            auto &d = gpu[g];
            selectGpu(g);
            if (runs) {
                auto &r = d.r;
                CU(cudaMemcpy(&r.sizes, r.counter, 8, cudaMemcpyDeviceToHost));
                remote += 8 + r.indexBytes() + r.bytes(key);
                if (r.sizes.x) {
                    r.scan.queue(r.indexBytes());
                    d.link.queue(r.bytes(key));
                }
                continue;
            }
            CU(cudaMemcpy(&d.number, d.counter, 4, cudaMemcpyDeviceToHost));
            remote += 4 + d.number * sizeof(Packet);
            if (d.number)
                d.link.queue(d.number * sizeof(Packet));
        }
        for (int g = 1; g < cards; g++) {
            auto &d = gpu[g];
            if (runs) {
                auto &r = d.r;
                if (r.sizes.x) {
                    r.scan.stageToRoot(r.indexBytes());
                    d.link.stageToRoot(r.bytes(key));
                }
                continue;
            }
            if (d.number)
                d.link.stageToRoot(d.number * sizeof(Packet));
        }
        for (int g = 1; g < cards; g++) {
            auto &d = gpu[g];
            if (runs) {
                auto &r = d.r;
                if (r.sizes.x) {
                    r.scan.wait();
                    d.link.wait();
                    selectGpu(0);
#define DECODE(K, D)                                                                                         \
    decode<K, D><<<(r.sizes.y + 7) / 8, 256>>>(result, r.sizes.y, (uint2 *)r.scan.to, (unsigned *)d.link.to, \
                                               r.cache)
                    if (delta)
                        DECODE(true, true);
                    else if (key)
                        DECODE(true, false);
                    else
                        DECODE(false, false);
#undef DECODE
                    CU(cudaGetLastError());
                }
                continue;
            }
            if (d.number) {
                d.link.wait();
                selectGpu(0);
                unpackKernel<<<d.number, 256>>>(result, (Packet *)d.link.to, W, NX);
                CU(cudaGetLastError());
            }
        }
        selectGpu(0);
        if (m == 10)
            resolve<true><<<N / 256, 256>>>(result, gpu[0].cells, cache(1, cards), cache(2, cards),
                                            cache(3, cards), nullptr, nullptr);
        else if (key)
            resolve<false><<<N / 256, 256>>>(result, gpu[0].cells, delta ? cache(1, cards) : nullptr,
                                             cache(2, cards), cache(3, cards), gpu[0].reuse, snapshot.keys);
        CU(cudaDeviceSynchronize());
        if (rebuild) {
            auto start = Clock::now();
            construct(cam, direct);
            lastCost = buildMs = elapsed(start);
            if (check)
                full.read(raw);
        }
        return result;
    }
};

static Camera camera(const Frame &f, int zoom, const vector<int> &groups) {
    validateNormal(f.n);
    require(zoom>0 && zoom<=INT_MAX/H && isfinite(f.az) && isfinite(f.el) &&
            (f.direct || (f.frac>=0 && f.frac<=1)), "invalid camera input");
    double a = f.az * 3.141592653589793 / 180, b = f.el * 3.141592653589793 / 180;
    V r{float(-sin(a)), float(cos(a)), 0}, u{float(-cos(a) * sin(b)), float(-sin(a) * sin(b)), float(cos(b))};
    V eye{float(cos(a) * cos(b)), float(sin(a) * cos(b)), float(sin(b))};
    V n = scaled(f.n, 1.f / sqrtf(dot3(f.n, f.n)));
    const float extent = (fabsf(n.x) * 140000.f + fabsf(n.y) * 162500.f + fabsf(n.z) * 1300.f) / Scale;
    float sc = zoom * H / 2.1f;
    Camera c{scaled(u, -sc),
             scaled(r, sc),
             n,
             eye,
             f.direct ? f.threshold : f.frac >= 1 ? 2.f : float((2 * f.frac - 1) * extent),
             W,
             H,
             {}};
    // Preserve the hide/set pattern. Substitute REGIS groups for Swiss IDs.
    for (int k = 0; k < 3; k++) {
        int id = f.hidden[k];
        if (!id) continue;
        int slot;
        switch (id) {
            case 2001: case 1747: slot=0; break;
            case 1030: case 1936: case 1387: slot=1; break;
            case 1038: slot=2; break;
            // Preserve the historical aliases in the development traces.
            case 1: case 1015: case 1021: case 1070: case 1087: case 1118:
            case 1140: case 1899: case 1923: case 1935: slot=3; break;
            default: throw runtime_error("unmapped layer label: "+to_string(id));
        }
        require(size_t(slot)<groups.size() && groups[slot]>0 && groups[slot]<=132,
                "missing or invalid layer mapping");
        c.hidden[k] = groups[slot];
    }
    checkCamera(c);
    return c;
}

__global__ void comparePixels(Image a, Image b, unsigned *err) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (a.keys[i] != b.keys[i] || a.color[i] != b.color[i])
        atomicAdd(err, 1u);
}
#ifndef SERVICE
int main(int argc, char **argv) {
    try {
        require(argc == 3, "usage: regis cells.bin trace.csv");
        ifstream file(argv[1], ios::binary | ios::ate);
        long long bytes = file.tellg();
        require(bytes > 0 && bytes % sizeof(Cell) == 0 && bytes / sizeof(Cell) < 1000000000, "invalid cells");
        vector<Cell> data(bytes / sizeof(Cell));
        file.seekg(0);
        file.read((char *)data.data(), bytes);
        require(bool(file), "invalid read");
        vector<int> counts(133), groups;
        for (auto &cell : data)
            counts.at(1 + cell.loc / (DX * DY))++;
        for (int i = 1; i <= 132; i++)
            if (counts[i] >= 100000)
                groups.push_back(i);
        cerr << "cells " << data.size() << " triangles " << 2 * data.size() << " bytes " << bytes
             << " hidden groups";
        for (int i = 0; i < 4; i++)
            cerr << " " << groups.at(i);
        cerr << "\n";
        vector<string> names = {
            "single", "H1",      "C1",         "K",     "KC",     "V",        "VC",     "D",        "DC",
            "DF",     "DU",      "simple",     "skip",  "dual",   "previous", "skipDF", "costOnly"};
        Test test(data);
        size_t peak = 0;
        for (int g = 0; g < 4; g++) {
            selectGpu(g);
            size_t free, total;
            CU(cudaMemGetInfo(&free, &total));
            peak = max(peak, total - free);
        }
        selectGpu(0);
        // Keep the entire reference on GPU 0 outside the measured workspace.
        Key *truth = (Key *)allocateGpu(600ull * N * 12);
        unsigned *errors = (unsigned *)allocateGpu(4);
        cout << "trace,zoom,round,method,frame,ms,remote_B,rebuild,wrong_pixels,checked_tiles,reused_tiles,"
                "clusters,fragments,raster_ms,query_ms,build_ms,peak_B"
                "\n"
             << fixed << setprecision(6);
        constexpr int rotation = 4;
#ifdef TERRAIN
#ifdef EXTRA
        for (string segment : {"W5", "W6"})
#else
        for (string segment : {"holdout"})
#endif
            for (int zoom : {1}) {
#else
        for (string segment : {"W6", "W5"})
            for (int zoom : {1, 2}) {
#endif
            auto frames = trace(argv[2], "R2", segment == "holdout" ? "W6" : segment, 600);
            int length = 600;
            vector<Camera> cams;
            for (auto &f : frames) {
                if (segment == "holdout") {
                    f.az = 19 + 13 * (f.id / 75);
                    f.el = 49;
                    f.frac = .55 + .4 * sin(f.id * .068);
                }
                cams.push_back(camera(f, zoom, groups));
            }
            int rounds = 3;
            for (int rep = 0; rep <= rounds; rep++) {
                test.check = !rep;
#ifdef CONTROLS
                const int arms[] = {0, 12, 14, 15, 16};
#else
                const int arms[] = {0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13};
#endif
                constexpr int methods = sizeof(arms) / sizeof(arms[0]);
                for (int pos = rep ? 0 : -1; pos < methods; pos++) {
                    int arm = arms[(max(0, pos) + rep * rotation) % methods];
                    bool gold = pos < 0;
                    test.useBoxes = !gold;
                    int cards = arm == 13 ? 2 : arm ? 4 : 1, m = arm == 13 ? 1 : arm;
                    string label = gold ? "reference" : names[arm];
                    cerr << segment << " " << zoom << " " << rep << " " << label << "\n";
                    for (int warm = 0; warm < 8; warm++)
                        test.draw(cams[0], cards, m, warm == 0, warm == 0);
                    test.valid = false;
                    for (int i = 0; i < length; i++) {
                        bool force = i == 0 || frames[i].action == "anchor" || frames[i].action == "new_view";
                        auto start = Clock::now();
                        Image img = test.draw(cams[i], cards, m, force, i == 0);
                        double ms = test.previous = elapsed(start);
                        unsigned err = 0;
                        Key work[2] = {};
                        float raster = 0;
                        for (int g = 0; g < cards; g++) {
                            selectGpu(g);
                            auto &d = test.gpu[g];
                            float duration;
                            CU(cudaEventElapsedTime(&duration, d.begin, d.end));
                            raster = max(raster, duration);
                            if (!rep) {
                                Key w[2];
                                CU(cudaMemcpy(w, d.work, 16, cudaMemcpyDeviceToHost));
                                work[0] += w[0];
                                work[1] += w[1];
                            }
                        }
                        selectGpu(0);
                        Image ref = imageAt(truth + i * 12ull * N / 8, 0, N);
                        if (gold) {
                            CU(cudaMemcpy(ref.keys, img.keys, 12ull * N, cudaMemcpyDeviceToDevice));
                            CU(cudaStreamSynchronize(nullptr));
                        } else {
                            CU(cudaMemset(errors, 0, 4));
                            comparePixels<<<N / 256, 256>>>(ref, img, errors);
                            CU(cudaMemcpy(&err, errors, 4, cudaMemcpyDeviceToHost));
                        }
                        cout << segment << "," << zoom << "," << rep << "," << label << "," << i << "," << ms
                             << "," << test.remote << "," << test.rebuild << "," << err << "," << test.checked
                             << "," << test.hit << "," << (rep ? "NA" : to_string(work[0])) << ","
                             << (rep ? "NA" : to_string(work[1])) << "," << raster << "," << test.queryMs
                             << "," << test.buildMs << "," << peak
                             << "\n";
                        require(!err, "different pixels detected");
                    }
                    cout.flush();
                }
            }
        }
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 1;
    }
}
#endif
