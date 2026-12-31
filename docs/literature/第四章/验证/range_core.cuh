#pragma once
// Shared interval kernels and builders for the two four-card checks.
// Reuse the frozen Chapter 3 renderer, ordering and complete redraw oracle.
#define COORD_LIBRARY
#include "coord.cu"
#include "cag_replay.cuh"

namespace {
constexpr int bins = 64;
struct Edges {
    float x[bins + 1];

    // On equality a start enters this bin, an end leaves before it.
    template<bool end>
    BOTH int bin(float h) const {
        int lo = 0, hi = bins;
        while (lo + 1 < hi) {
            int m = (lo + hi) / 2;
            if (end ? x[m] < h : x[m] <= h) lo = m;
            else hi = m;
        }
        return lo + int(end);
    }
};
Edges grid(Camera c) {
    float extent = (fabsf(c.n.x) * 140000.f + fabsf(c.n.y) * 162500.f
                    + fabsf(c.n.z) * 1300.f) / Scale;
    Edges e;
    for (int j = 0; j <= bins; ++j) e.x[j] = (2.f * j / bins - 1.f) * extent;
    e.x[0] = -INFINITY;
    e.x[bins] = INFINITY;
    return e;
}

// Prefix minima of distinct layers, in increasing height. A layer outside
// these four cannot exclude an incoming fragment earlier than h[3].
struct Four {
    float h[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    int g[4] = {};
    __device__ float visit(Fragment f) {
        float stop = h[3];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (g[j] == f.group) stop = h[j];
        if (f.h >= stop) return stop;
        int layer = f.group;
        float start = f.h;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bool old = g[j] == f.group;
            if (old || start < h[j]) {
                float prev = h[j];
                int id = g[j];
                h[j] = start;
                g[j] = layer;
                start = prev;
                layer = id;
            }
            if (old) break;
        }
        return stop;
    }
};

struct Hist {
    unsigned starts[bins + 1], ends[bins + 1];
};

__device__ void vote(unsigned *counter, int bin) {
    unsigned members = __match_any_sync(__activemask(), bin);
    if ((threadIdx.x & 31) == __ffs(members) - 1) atomicAdd(counter + bin, __popc(members));
}
// 0: exact interval counts. 1: count a concrete table. 2: write entries.
// The offsets use the exact count, without a fixed per-pixel capacity.
template<int stage>
__global__ void selectRange(const unsigned *offset, const Fragment *pool, Edges edges,
                            int left, int right, Hist *hist, unsigned *counts,
                            const unsigned *base, Fragment *out, unsigned *minimum) {
    __shared__ Hist local;
    int lane = threadIdx.x;
    if constexpr (stage == 0) {
        if (lane <= bins) local.starts[lane] = local.ends[lane] = 0;
        __syncthreads();
    }
    unsigned p = blockIdx.x * blockDim.x + lane;
    unsigned n = 0, low = ~0u;
    Four prefix;
    for (unsigned i = offset[p]; i < offset[p + 1]; ++i) {
        Fragment f = pool[i];
        if (f.h >= edges.x[right]) continue;
        float stop = prefix.visit(f);
        if (f.h >= stop || stop <= edges.x[left]) continue;
        if constexpr (stage == 0) {
            vote(local.starts, edges.bin<false>(f.h));
            vote(local.ends, edges.bin<true>(stop));
        } else if constexpr (stage == 2) {
            if (n >= base[p + 1] - base[p]) asm("trap;");
            out[base[p] + n] = f;
            low = min(low, orderedHeight(f.h));
        }
        ++n;
    }
    if constexpr (stage == 0) {
        __syncthreads();
        if (lane <= bins) {
            if (local.starts[lane]) atomicAdd(&hist->starts[lane], local.starts[lane]);
            if (local.ends[lane]) atomicAdd(&hist->ends[lane], local.ends[lane]);
        }
    }
    if constexpr (stage == 1) counts[p] = n;
    if constexpr (stage == 2) {
        if (n != base[p + 1] - base[p]) asm("trap;");
        minimum[p] = low;
    }
}

// Strong baseline: by key, keep the first four different layers already below
// the left edge, plus every fragment in the swept band. Counted outside timing.
__global__ void countBand(const unsigned *offset, const Fragment *pool, Edges edges, Hist *hist) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    Four prefix;
    for (unsigned i = offset[p]; i < offset[p + 1]; ++i) {
        Fragment f = pool[i];
        vote(hist->starts, edges.bin<false>(f.h));
        prefix.visit(f);
    }
    // Count min(4, distinct layers strictly below the cut). Layer order
    // affects which records to retain, not the number of records.
    for (int j = 0; j < 4; ++j)
        if (prefix.g[j]) vote(hist->ends, edges.bin<false>(prefix.h[j]));
}

struct Costs {
    unsigned born[bins + 1]{}, gone[bins + 1]{};
    explicit Costs(const Hist &h) {
        for (int i = 1; i <= bins; ++i) {
            born[i] = born[i - 1] + h.starts[i - 1];
            gone[i] = gone[i - 1] + h.ends[i];
        }
        require(born[bins] == gone[bins], "unbalanced events");
    }
    unsigned at(int l, int r) const {
        require(0 <= l && l < r && r <= bins && born[r] >= gone[l], "invalid range");
        return born[r] - gone[l];
    }
    int cut() const {
        int best = 1;
        auto peak = [&](int j) { return max(at(0, j), at(j, bins)); };
        for (int j = 2; j < bins; ++j)
            if (peak(j) < peak(best)) best = j;
        return best;
    }
};

struct Table {
    const unsigned *offset;
    const Fragment *pool;
    const unsigned *low;
};

void query(Camera c, Table t, Image out, const Cell *cells) {
    firstEligible<false, true><<<N/256, 256>>>(c, t.offset, t.pool, out.keys, nullptr, t.low);
    cellColors<<<N/256, 256>>>(cells, out);
}

double finish(Clock::time_point t) {
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    return elapsed(t);
}

struct Builder {
    Hist *hist = static_cast<Hist *>(allocateGpu(sizeof(Hist)));
    unsigned *low = static_cast<unsigned *>(allocateGpu(4ull * N));
    // Reuse temporary space between builds. Only offset, pool, low persist.
    Lists scratch;

    Hist profile(const Lists &src, Edges e) {
        Hist h;
        CU(cudaMemset(hist, 0, sizeof(Hist)));
        selectRange<0><<<N/256, 256>>>(src.offset, src.pool, e, 0, bins, hist, nullptr,
                                        nullptr, nullptr, nullptr);
        CU(cudaGetLastError());
        CU(cudaMemcpy(&h, hist, sizeof(Hist), cudaMemcpyDeviceToHost));
        return h;
    }

    Table build(const Lists &src, Edges e, int left, int right, unsigned n) {
        auto &s = scratch;
        require(s.capacity >= n, "insufficient output capacity");
        CU(cudaMemset(s.cursor + N, 0, sizeof(unsigned)));
        selectRange<1><<<N/256, 256>>>(src.offset, src.pool, e, left, right, nullptr,
                                        s.cursor, nullptr, nullptr, nullptr);
        CU(cub::DeviceScan::ExclusiveSum(s.temp, s.scratch, s.cursor, s.offset, N + 1));
        unsigned actual = 0;
        CU(cudaMemcpy(&actual, s.offset + N, sizeof(actual), cudaMemcpyDeviceToHost));
        require(actual == n, "event count differs from scan");
        selectRange<2><<<N/256, 256>>>(src.offset, src.pool, e, left, right, nullptr,
                                        nullptr, s.offset, s.pool, low);
        return {s.offset, s.pool, low};
    }
};

}  // namespace
