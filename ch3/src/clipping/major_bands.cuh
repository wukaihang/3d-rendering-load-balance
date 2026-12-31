#pragma once
// The view list is independent of visibility, clipping and the hidden set.
// It is rebuilt inside the timed interval when a view or row owner changes.
constexpr int SY = (H + B - 1) / B;
using Cuts = array<int, 5>; // row indices, half-open intervals
static_assert(W % 256 == 0 || (W * B % 256 == 0 && N % 256 == 0));

struct ViewBin {
    int *ids = nullptr, *size = nullptr, *host = nullptr;
    unsigned char *marks = nullptr;
    int count = 0;
    void init(int g, int n) {
        selectGpu(g);
        ids = (int *)allocateGpu(n * sizeof(int));
        size = (int *)allocateGpu(sizeof(int));
        host = (int *)allocatePinned(sizeof(int));
        marks = (unsigned char *)allocateGpu(n);
        CU(cudaMemcpyToSymbol(architectureMarks, &marks, sizeof(marks)));
    }
};
static ViewBin bins[4];
static bool useViewList = false;
static long long hostControl = 0;

__global__ void selectBin(const Bounds *boxes, int begin, int end, Camera c, int lo, int hi, int *out,
                          int *size) {
    int i = blockDim.x * blockIdx.x + threadIdx.x + begin;
    bool use = false;
    if (i < end) {
        Bounds b = boxes[i];
        float y = .5f * H + dot3(c.u, b.center), ry = 1.f + projectedExtent(c.u, b.radius);
        use = fabsf(dot3(c.r, b.center)) <= .5f * W + 1.f + projectedExtent(c.r, b.radius) && y + ry >= lo &&
              y - ry <= hi;
    }
    int lane = threadIdx.x & 31;
    unsigned mask = __ballot_sync(0xffffffff, use);
    if (!mask)
        return;
    int at = lane == 0 ? atomicAdd(size, __popc(mask)) : 0;
    at = __shfl_sync(0xffffffff, at, 0);
    if (use)
        out[at + __popc(mask & ((1u << lane) - 1))] = i;
}

// With no row cuts, use the same compacted viewport list on the sort-last
// partitions. Maintain exact first and last cell indices for split clusters.
static void prepareBins(Device *gpu, int n, int cards, Camera c, const Cuts *cuts) {
    for (int g = 0; g < cards; g++) {
        selectGpu(g);
        auto &d = gpu[g];
        auto &b = bins[g];
        int begin = cuts ? 0 : int(1LL * n * g / cards) / CLUSTER;
        int end = ((cuts ? n : int(1LL * n * (g + 1) / cards)) + CLUSTER - 1) / CLUSTER;
        int lo = cuts ? (*cuts)[g] : 0, hi = cuts ? (*cuts)[g + 1] : H;
        CU(cudaMemsetAsync(b.size, 0, sizeof(int), d.stream));
        selectBin<<<(end - begin + 255) / 256, 256, 0, d.stream>>>(d.boxes, begin, end, c, lo, hi, b.ids,
                                                                   b.size);
        CU(cudaMemcpyAsync(b.host, b.size, sizeof(int), cudaMemcpyDeviceToHost, d.stream));
    }
    for (int g = 0; g < cards; g++) {
        selectGpu(g);
        CU(cudaStreamSynchronize(gpu[g].stream));
        bins[g].count = *bins[g].host;
    }
}

static void drawBin(int g, Device &d, int first, int end, Camera c, Camera prior, Image view, bool update,
                    bool audit) {
    auto &list = bins[g];
    if (!list.count)
        return;
#define BIN_DRAW(A, U)                                                                                       \
    cellsKernel<false, false, A, U, std::nullptr_t, true><<<list.count, CLUSTER, 0, d.stream>>>(             \
        d.cells, first, end, c, view, {}, d.boxes, d.reuse, d.work, prior, nullptr, list.ids)
    if (update) {
        if (audit)
            BIN_DRAW(true, true);
        else
            BIN_DRAW(false, true);
    } else {
        if (audit)
            BIN_DRAW(true, false);
        else
            BIN_DRAW(false, false);
    }
#undef BIN_DRAW
}
