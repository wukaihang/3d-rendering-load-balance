#pragma once
// Exactly the first K keys of the unclipped view per pixel. A key displaced
// from one slot continues to the next. Slots only decrease, even when many
// triangles arrive concurrently. Overflow is a bit per pixel.
struct Prefix {
    Key *keys = nullptr;
    unsigned *overflow = nullptr;
    unsigned *minimum = nullptr; // optional exact minimum of all unclipped heights
    float *height = nullptr;
    unsigned char *group = nullptr;
    int capacity = 0;
    void reserve(int k) {
        if (capacity >= k)
            return;
        if (capacity) {
            CU(cudaFree(keys));
            CU(cudaFree(height));
            CU(cudaFree(group));
        } else
            overflow = (unsigned *)allocateGpu(N / 32 * 4);
        keys = (Key *)allocateGpu(8ull * k * N);
        height = (float *)allocateGpu(4ull * k * N);
        group = (unsigned char *)allocateGpu(1ull * k * N);
        capacity = k;
    }
    static size_t bytes(int k) { return 13ull * k * N + N / 32 * 4; }
};
template <int K> struct InsertKey {
    Prefix store;
    __device__ void operator()(int p, Key candidate, float h, int) const {
        if (store.minimum)
            atomicMin(store.minimum + p, orderedHeight(h));
#pragma unroll
        for (int j = 0; j < K; j++) {
            Key previous = atomicMin(store.keys + j * N + p, candidate);
            if (previous == ~Key(0))
                return;
            candidate = max(candidate, previous);
        }
        atomicOr(store.overflow + p / 32, 1u << (p % 32));
    }
};
// Fill attributes only after atomic insertion has finished. The ID and
// attributes cannot be torn by a concurrent swap.
template <int K> __global__ void prefixAttributes(Prefix t, const Cell *cells, Camera c) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        int i = j * N + p;
        Key k = t.keys[i];
        if (k == ~Key(0))
            break;
        unsigned id = unsigned(k);
        t.height[i] = dot3(c.n, samplePoint(cells, id, p, c));
        t.group[i] = 1 + cells[cellOfKey(id)].loc / (DX * DY);
    }
}

template <int K> __global__ void prefixQuery(Prefix t, Camera c, Key *out, unsigned char *intact) {
    int tile = blockIdx.x;
    bool need = false;
    for (int i = threadIdx.x; i < B * B; i += blockDim.x) {
        int x = (tile % NX) * B + i % B, y = (tile / NX) * B + i / B;
        if (y >= H || x >= W)
            continue;
        int p = y * W + x;
        Key best = ~Key(0);
#pragma unroll
        for (int j = 0; j < K; ++j) {
            int at = j * N + p;
            Key k = t.keys[at];
            if (k == ~Key(0))
                break;
            if (t.height[at] <= c.d && !hidesCert(c, t.group[at])) {
                best = k;
                break;
            }
        }
        if (best == ~Key(0) && (t.overflow[p / 32] & (1u << (p % 32))) &&
            (!t.minimum || t.minimum[p] <= orderedHeight(c.d)))
            need = true;
        out[p] = best;
    }
    bool recover = __syncthreads_or(need);
    if (!threadIdx.x)
        intact[tile] = !recover;
}

// Only the audit pass uses a complete reference list, built without a viewport
// cull. Build a prefix by serial insertion and compare every slot, height,
// group, overflow bit and query fallback. Full local raster is checked separately.
template <int K>
__global__ void verifyPrefix(Prefix t, Camera c, const unsigned *offset, const Fragment *pool,
                             const Key *output, const unsigned char *intact, unsigned *counts) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned first = offset[p], size = offset[p + 1] - first;
    unsigned low = ~0u;
    Fragment top[K];
    for (int j = 0; j < K; j++)
        top[j] = {~Key(0), 0.f, 0};
    for (unsigned i = 0; i < size; i++) {
        Fragment candidate = pool[first + i];
        low = min(low, orderedHeight(candidate.h));
        for (int j = 0; j < K; j++)
            if (candidate.key < top[j].key) {
                Fragment displaced = top[j];
                top[j] = candidate;
                candidate = displaced;
            }
    }
    bool overflow = (t.overflow[p / 32] >> (p % 32)) & 1u;
    bool error = overflow != (size > K);
    Key winner = ~Key(0);
    for (int j = 0; j < K; j++) {
        int at = j * N + p;
        Fragment f = top[j];
        error |= t.keys[at] != f.key;
        if (f.key == ~Key(0))
            continue;
        error |= t.group[at] != f.group || __float_as_uint(t.height[at]) != __float_as_uint(f.h);
        if (f.h <= c.d && !hidesCert(c, f.group))
            winner = min(winner, f.key);
    }
    if (t.minimum)
        error |= t.minimum[p] != low;
    bool missing = winner == ~Key(0) && overflow && (!t.minimum || low <= orderedHeight(c.d));
    error |= missing ? bool(intact[(p / W / B) * NX + p % W / B]) : winner != output[p];
    unsigned v[] = {size,
                    unsigned(size > 0),
                    min(size, unsigned(K)),
                    unsigned(overflow),
                    unsigned(missing),
                    unsigned(missing && output[p] != ~Key(0)),
                    unsigned(winner != ~Key(0)),
                    unsigned(error)};
    for (int j = 0; j < 8; j++) {
        unsigned sum = __reduce_add_sync(~0u, v[j]);
        if (!(threadIdx.x & 31) && sum)
            atomicAdd(counts + j, sum);
    }
}
template <int K> static void buildPrefix(Prefix &t, Device &d, Camera cam, int first, int last, int blocks) {
    t.reserve(K);
    if (t.minimum)
        CU(cudaMemsetAsync(t.minimum, 255, 4ull * N, d.stream));
    CU(cudaMemsetAsync(t.keys, 255, 8ull * K * N, d.stream));
    CU(cudaMemsetAsync(t.overflow, 0, N / 32 * 4, d.stream));
    cellsKernel<true><<<blocks, CLUSTER, 0, d.stream>>>(d.cells, first, last, cam, d.image, {}, d.boxes,
                                                        nullptr, nullptr, {}, InsertKey<K>{t});
    prefixAttributes<K><<<N / 256, 256, 0, d.stream>>>(t, d.cells, cam);
}
