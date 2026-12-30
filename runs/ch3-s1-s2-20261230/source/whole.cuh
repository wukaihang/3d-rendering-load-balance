// CUDA adaptation of the empty-space RLE in Kendall et al. (2010), section 3.1.
// Two buffers: run index and active samples. Restart at 32 columns so a warp
// can encode a segment, and use an explicit start instead of an empty count.
// V stores the visibility key, D compares against the last sent local image.
static_assert(W > 0 && H > 0 && W % 32 == 0 && N % 256 == 0 && 1ull*W*H <= (1ull<<27),
              "run starts need 27 bits, complete warps and 256-thread grids");
BOTH constexpr bool validRun(unsigned start, unsigned length, unsigned pixels) {
    return start < (1u<<27) && length >= 1 && length <= 32 &&
           (start & 31) + length <= 32 && start + length <= pixels;
}
__device__ inline void checkRun(uint2 run) {
    unsigned length = (run.x & 31) + 1;
    if (!validRun(run.x >> 5, length, N) || run.y > N-length)
        asm("trap;");
}
using U64 = unsigned long long;
struct Runs {
    U64 *counter;
    uint2 *index;
    unsigned *pixels;
    Key *last, *cache;
    Link scan;
    uint2 sizes{};
    size_t indexBytes() const { return sizes.y * sizeof(uint2); }
    size_t bytes(bool key) const { return sizes.x * (key ? 8ull : 12ull); }
    void init(int g, Packet *data, bool delta) {
        selectGpu(g);
        pixels = (unsigned *)data;
        counter = (U64 *)allocateGpu(8);
        if (delta)
            last = (Key *)allocateGpu(8ull * N);
        index = (uint2 *)allocateGpu(8ull * N / 2);
        scan.init(g, index, 8ull * N / 2, true);
        selectGpu(0);
        if (delta)
            cache = (Key *)allocateGpu(8ull * N);
    }
};
template <bool onlyKey, bool delta, bool bare = false, bool idOnly = false, bool directory = false>
__global__ void encode(Image img, const unsigned char *mask, U64 *count, uint2 *idx, unsigned *pix,
                       Key *last, unsigned *occupied = nullptr) {
    constexpr int stride = idOnly ? 1 : onlyKey ? 2 : 3;
    int p = blockIdx.x * blockDim.x + threadIdx.x, l = p & 31;
    Key k = img.keys[p];
    if constexpr (directory) {
        static_assert(bare && delta);
        // Only lane zero updates the flag. Broadcast its old value before writing.
        unsigned old = l == 0 ? occupied[p / 32] : 0;
        old = __shfl_sync(0xffffffff, old, 0);
        unsigned now = __ballot_sync(0xffffffff, k != ~Key(0));
        if (!l && bool(now) != bool(old))
            occupied[p / 32] = bool(now);
        if (!old && !now)
            return;
    }
    bool good = bare || !mask[(p / W / B) * NX + p % W / B];
    bool send = good && (delta ? k != last[p] : k != ~Key(0));
    if (delta && send)
        last[p] = k;
    unsigned live = __ballot_sync(0xffffffff, send);
    if (!live)
        return;
    unsigned starts = live & ~(live << 1);
    U64 offset = 0;
    if (!l)
        offset = atomicAdd(count, (U64(__popc(starts)) << 32) + __popc(live));
    offset = __shfl_sync(0xffffffff, offset, 0);
    if (!send)
        return;
    unsigned prior = (1u << l) - 1;
    unsigned dst = unsigned(offset) + __popc(live & prior);
    if ((starts >> l) & 1) {
        unsigned n = __clz(__brev(~(live >> l)));
        if (!validRun(p,n,N) || dst>N-n) asm("trap;");
        idx[unsigned(offset >> 32) + __popc(starts & prior)] = make_uint2((unsigned(p) << 5) | (n - 1), dst);
    }
    pix[dst * stride] = unsigned(k);
    if constexpr (!idOnly) pix[dst * stride + 1] = unsigned(k >> 32);
    if (!onlyKey)
        pix[dst * stride + 2] = img.color[p];
}
template <bool onlyKey, bool delta>
__global__ void decode(Image out, unsigned count, const uint2 *idx, const unsigned *pix, Key *cache) {
    constexpr int stride = onlyKey ? 2 : 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (unsigned(i / 32) >= count)
        return;
    uint2 info = idx[i / 32];
    checkRun(info);
    int l = i % 32;
    if (unsigned(l) > (info.x & 31))
        return;
    int p = (info.x >> 5) + l, at = (info.y + l) * stride;
    Key k = Key(pix[at]) | (Key(pix[at + 1]) << 32);
    if (delta)
        cache[p] = k;
    else if (k < out.keys[p]) {
        out.keys[p] = k;
        if (!onlyKey)
            out.color[p] = pix[at + 2];
    }
}
template <bool bare = false>
__global__ void resolve(Image out, const Cell *cells, const Key *a, const Key *b, const Key *c,
                        const unsigned char *mask, const Key *anchor) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    Key k = !bare && mask[(p / W / B) * NX + p % W / B] ? anchor[p] : out.keys[p];
    if (a && (bare || !mask[(p / W / B) * NX + p % W / B])) {
        k = min(k, a[p]);
        if (b)
            k = min(k, min(b[p], c[p]));
        out.keys[p] = k;
    }
    out.keys[p] = k;
    out.color[p] = k == ~Key(0) ? 0xff261e17u : rgba(1 + cells[cellOfKey(unsigned(k))].loc / (DX * DY));
}
// Independent query over the full per-group input to the top-three reduction.
// Only for correctness passes, never read the whole table in a timed pass.
struct FullTable {
    vector<unsigned> low, wins, tau;
    void read(CertRaw raw) {
        auto get = [](vector<unsigned> &a, unsigned *p, int n) {
            a.resize(n);
            CU(cudaMemcpy(a.data(), p, n * 4ull, cudaMemcpyDeviceToHost));
        };
        get(low, raw.low, NT);
        get(wins, raw.wins, NT * 64);
        get(tau, raw.tau, NT * 2048);
    }
    bool reusable(Camera cam, int tile) const {
        unsigned q = orderedHeight(cam.d);
        if (q < low[tile])
            return false;
        for (int g : cam.hidden)
            if (g && (wins[tile * 64 + g / 32] >> (g % 32) & 1))
                return false;
        for (int g = 1; g < 2048; g++)
            if (tau[tile * 2048 + g] <= q && !hidesCert(cam, g))
                return false;
        return true;
    }
};

// All 132 group IDs of REGIS. Read every candidate in parallel. No top-k.
template <bool three> __global__ void directCheck(CertRaw r, Camera cam, unsigned char *mask) {
    int g = threadIdx.x + 1, tile = blockIdx.x;
    unsigned q = orderedHeight(cam.d);
    bool hidden = g == cam.hidden[0] || g == cam.hidden[1] || (three && g == cam.hidden[2]);
    bool bad = g <= 132 &&
               (hidden ? (r.wins[64 * tile + g / 32] & (1u << (g % 32))) != 0 : r.tau[2048 * tile + g] <= q);
    bool fail = __syncthreads_or(bad);
    if (g == 1)
        mask[tile] = !fail && (three || !cam.hidden[2]) && q >= r.low[tile];
}
