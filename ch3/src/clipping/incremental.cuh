// Fixed view: the previous local minimum remains a valid upper bound if it
// survives. Recompute the very same sample as geometry.hpp::raster, using
// identical triangle order and --fmad=false (not an interpolated depth proxy).
__device__ V samplePoint(const Cell *cells, unsigned key, int p, Camera c) {
    Cell q = cells[cellOfKey(unsigned(key))];

    int x = int(q.loc % DX) - DX / 2, y = int((q.loc / DX) % DY) - DY / 2;
    float l = x * 100.f / Scale, r = (x + 1) * 100.f / Scale, s = y * 100.f / Scale,
          t = (y + 1) * 100.f / Scale;
    V v{l, s, q.a / Scale}, v1{r, s, q.b / Scale}, v2{r, t, q.c / Scale}, v3{l, t, q.d / Scale};
    V a = minus3(key & 1 ? v2 : v1, v), b = minus3(key & 1 ? v3 : v2, v);
    float ax = dot3(a, c.r), ay = dot3(a, c.u), bx = dot3(b, c.r), by = dot3(b, c.u);
    float dx = p % W + .5f - (dot3(v, c.r) + .5f * W), dy = p / W + .5f - (dot3(v, c.u) + .5f * H);
    float det = ax * by - ay * bx, u = (dx * by - dy * bx) / det, w = (ax * dy - ay * dx) / det;
    V pos{v.x + u * a.x + w * b.x, v.y + u * a.y + w * b.y, v.z + u * a.z + w * b.z};
    return pos;
}
__device__ bool survives(const Cell *cells, Key key, int p, Camera c, float oldD) {
    Cell q = cells[cellOfKey(unsigned(key))];
    if (hidesCert(c, 1 + q.loc / (DX * DY)))
        return false;
    return c.d >= oldD || dot3(c.n, samplePoint(cells, unsigned(key), p, c)) <= c.d;
}
__global__ void keepWinners(const Cell *cells, const Key *old, Key *dst, Camera cam, float oldD,
                            unsigned char *intact, int firstTile = 0) {
    int tile = firstTile + blockIdx.x;
    bool lost = false;
    for (int q = threadIdx.x; q < B * B; q += blockDim.x) {
        int x = tile % NX * B + q % B, y = tile / NX * B + q / B;
        if (x >= W || y >= H)
            continue;
        int p = y * W + x;
        Key k = old[p];
        if (k != ~Key(0) && !survives(cells, k, p, cam, oldD)) {
            k = ~Key(0);
            lost = true;
        }
        dst[p] = k;
    }
    bool any = __syncthreads_or(lost);
    if (!threadIdx.x)
        intact[tile] = !any;
}

// A zero directory bit proves all 32 cached keys are background. False
// positives after erasure are harmless. No additional cross-device bytes.
template <bool idOnly>
__global__ void applyRuns(unsigned count, const uint2 *index, const Key *keys, Key *cache,
                          unsigned *directory, unsigned bit, const Cell *cells, Camera cam) {
    int lane = threadIdx.x % 32;
    unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= count)
        return;
    uint2 u = index[i];
    checkRun(u);
    int p = u.x >> 5;
    if (!lane)
        atomicOr(directory + p / 32, bit);
    if (lane > (u.x & 31))
        return;
    if constexpr (idOnly) {
        unsigned id = ((const unsigned *)keys)[u.y + lane];
        Key k = ~Key(0);
        if (id != ~0u) {
            V pos = samplePoint(cells, id, p + lane, cam);
            float depth = 2.f - dot3(cam.eye, pos);
            if (!(isfinite(depth) && depth>0.f)) asm("trap;");
            k = (Key(__float_as_uint(depth)) << 32) | id;
        }
        cache[p + lane] = k;
    } else
        cache[p + lane] = keys[u.y + lane];
}
__global__ void composeActive(Image out, const Key *local, const Cell *cells, const Key *a, const Key *b,
                              const Key *c, const unsigned *directory) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned mask = directory ? directory[p / 32] : unsigned(a!=nullptr) | (unsigned(b!=nullptr)<<1) |
                                                    (unsigned(c!=nullptr)<<2);
    Key k = local[p];
    if (mask & 1)
        k = min(k, a[p]);
    if (mask & 2)
        k = min(k, b[p]);
    if (mask & 4)
        k = min(k, c[p]);
    out.keys[p] = k;
    out.color[p] = k == ~Key(0) ? 0xff261e17u : rgba(1 + cells[cellOfKey(unsigned(k))].loc / (DX * DY));
}
__global__ void checkLocal(const Key *a, const Key *b, unsigned *errors) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (a[p] != b[p])
        atomicAdd(errors, 1u);
}
