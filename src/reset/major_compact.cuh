#pragma once
// One thread tests one bounding box. Keep these tests identical to the
// in-raster version. Reserve one interval per warp, forwarding only cluster IDs.
// The raster kernel reads the device count, without a host synchronization.
template <bool incremental>
__global__ void selectClusters(const Bounds *boxes, int offset, int n, Camera c, Camera prior,
                               const unsigned char *intact, int *out) {
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    bool use = false;
    if (j < n) {
        Bounds b = boxes[offset + j];
        if (!discard(b, c)) {
            if constexpr (incremental)
                use = enterUpdate(b, c, prior, intact);
            else
                use = dirty(b, c, intact);
        }
    }
    unsigned live = __ballot_sync(~0u, use);
    if (!live)
        return;
    int base = lane == 0 ? atomicAdd(out, __popc(live)) : 0;
    base = __shfl_sync(~0u, base, 0);
    if (use)
        out[1 + base + __popc(live & ((1u << lane) - 1))] = offset + j;
}
template <bool incremental>
static void drawCompact(int *&buffer, Device &d, int first, int last, int blocks, Camera c, Camera prior,
                        bool audit) {
    auto st = d.stream;
    if (!buffer || d.compactBlocks < blocks) {
        if (buffer) CU(cudaFree(buffer));
        buffer = (int *)allocateGpu((blocks + 1) * sizeof(int));
        d.compactBlocks = blocks;
    }
    CU(cudaMemsetAsync(buffer, 0, 4, st));
    selectClusters<incremental>
        <<<(blocks + 255) / 256, 256, 0, st>>>(d.boxes, first / CLUSTER, blocks, c, prior, d.reuse, buffer);
#define COMPACT(A)                                                                                           \
    cellsKernel<false, false, A, false, std::nullptr_t, 2><<<blocks, CLUSTER, 0, st>>>(                      \
        d.cells, first, last, c, d.image, {}, nullptr, nullptr, d.work, {}, nullptr, buffer)
    if (audit)
        COMPACT(true);
    else
        COMPACT(false);
#undef COMPACT
}
