#include <cub/device/device_scan.cuh>

// Two passes over unclipped geometry, with the same viewport cull as certificates.
struct Fragment {
    Key key;
    float h;
    int group;
};
static_assert(sizeof(Fragment) == 16);
template <bool fill> struct Collect {
    unsigned *cursor;
    Fragment *pool;
    __device__ void operator()(int p, Key k, float h, int group) const {
        unsigned i = atomicAdd(cursor + p, 1u);
        if constexpr (fill)
            pool[i] = {k, h, group};
    }
};
__global__ void filterList(Camera c, unsigned *offset, Fragment *pool, Key *out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    Key best = ~Key(0);
    for (unsigned i = offset[p]; i < offset[p + 1]; ++i) {
        auto f = pool[i];
        if (f.h <= c.d && !hidesCert(c, f.group))
            best = min(best, f.key);
    }
    out[p] = best;
}
struct Lists {
    unsigned *offset = nullptr, *cursor = nullptr;
    Fragment *pool = nullptr;
    void *temp = nullptr;
    size_t scratch = 0, capacity = 0;
    size_t bytes() const { return offset ? 8ull * (N + 1) + scratch + capacity * 16 : 0; }
    unsigned *sizeHost = nullptr;
    void countFragments(Camera c, Cell *cells, Bounds *boxes, Image img, int first, int last, int blocks,
                        cudaStream_t st) {
        if (!offset) {
            sizeHost = (unsigned *)allocatePinned(4);
            offset = (unsigned *)allocateGpu(4ull * (N + 1));
            cursor = (unsigned *)allocateGpu(4ull * (N + 1));
            CU(cub::DeviceScan::ExclusiveSum(nullptr, scratch, cursor, offset, N + 1, st));
            temp = allocateGpu(scratch);
        }
        CU(cudaMemsetAsync(cursor, 0, 4ull * (N + 1), st));
        cellsKernel<true><<<blocks, CLUSTER, 0, st>>>(cells, first, last, c, img, {}, boxes, nullptr, nullptr,
                                                      {}, Collect<false>{cursor, nullptr});
        CU(cub::DeviceScan::ExclusiveSum(temp, scratch, cursor, offset, N + 1, st));
        CU(cudaMemcpyAsync(sizeHost, offset + N, 4, cudaMemcpyDeviceToHost, st));
    }
    void build(Camera c, Cell *cells, Bounds *boxes, Image img, int first, int last, int blocks,
               cudaStream_t st, bool counted = false) {
        if (!counted)
            countFragments(c, cells, boxes, img, first, last, blocks, st);
        CU(cudaStreamSynchronize(st));
        unsigned total = *sizeHost;
        if (total > capacity) {
            if (pool)
                CU(cudaFree(pool));
            capacity = total;
            pool = (Fragment *)allocateGpu(16ull * capacity);
        }
        CU(cudaMemcpyAsync(cursor, offset, 4ull * N, cudaMemcpyDeviceToDevice, st));
        cellsKernel<true><<<blocks, CLUSTER, 0, st>>>(cells, first, last, c, img, {}, boxes, nullptr, nullptr,
                                                      {}, Collect<true>{cursor, pool});
    }
};

__global__ void coverage(const Cell *cells, Key *history, const Key *keys, Camera c, Camera prior,
                         bool update, unsigned *counts, const unsigned *directory) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    Key k = keys[p], old = history[p];
    bool live = k != ~Key(0);
    bool lost = update && old != ~Key(0) && !survives(cells, old, p, c, prior.d);
    bool admitted = update && live && !survives(cells, k, p, prior, c.d);
    unsigned mask = __ballot_sync(~0u, live), change = __ballot_sync(~0u, k != old);
    unsigned a = __ballot_sync(~0u, lost), b = __ballot_sync(~0u, admitted);
    if (!(p % 32)) {
        atomicAdd(counts, __popc(mask));
        atomicAdd(counts + 1, unsigned(mask != 0));
        atomicAdd(counts + 2, __popc(change));
        atomicAdd(counts + 3, __popc(a));
        atomicAdd(counts + 4, __popc(b));
        if (directory)
            atomicAdd(counts + 5, __popc(directory[p / 32]));
    }
    history[p] = k;
}
