#pragma once
#include "chain.hpp"

constexpr unsigned supplementSlots = 1u << 24;

template<bool bounded> struct LinkFragment {
    ChainView view;
    Key *total;
    unsigned capacity;

    __device__ void operator()(int p, Key key, float h, int group) const {
        // Reserve once per active group of lanes, including divergent raster loops.
        unsigned mask = __activemask();
        int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
        Key base = 0;
        if (lane == leader) base = atomicAdd(total, Key(__popc(mask)));
        base = __shfl_sync(mask, base, leader);
        Key slot = base + __popc(mask & ((1u << lane) - 1u));
        if (slot >= capacity) return;  // 64-bit total still counts every attempted insert.
        unsigned j = unsigned(slot);
        view.pool[j] = {key, h, group};
        view.next[j] = atomicExch(view.head + p, j);
        if constexpr (bounded) atomicMin(view.minimum + p, orderedHeight(h));
        // No thread follows links until this entire kernel has finished.
    }
};

template<bool bounded, bool audit>
__global__ void queryChain(ChainView view, Camera c, Key *out, unsigned *counts) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned visits = 0;
    out[p] = view.query<bounded, audit>(p, c, visits);
    if constexpr (audit) {
        unsigned sum = __reduce_add_sync(~0u, visits);
        if (!(threadIdx.x & 31) && sum) atomicAdd(counts + 2, sum);
    }
}

__global__ void checkChains(ChainView view, unsigned used, const unsigned *offset,
                            const Fragment *ref, unsigned *errors) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (!view.matches(p, used, ref, offset[p], offset[p+1])) atomicAdd(errors, 1u);
}

struct Chains {
    ChainView data{};
    Key *total = nullptr, *host = nullptr;
    void reserve() {
        data.head = (unsigned*)allocateGpu(4ull*N);
        data.next = (unsigned*)allocateGpu(4ull*supplementSlots);
        data.pool = (Fragment*)allocateGpu(sizeof(Fragment)*supplementSlots);
        total = (Key*)allocateGpu(sizeof(Key));
        host = (Key*)allocatePinned(sizeof(Key));
        *host = 0;
    }
    static size_t bytes() { return 4ull*N + sizeof(Key) + 20ull*supplementSlots; }
    void checkSize() const {
        if (*host > supplementSlots)
            throw runtime_error("PPLL exhausted: " + to_string(*host) + " > " + to_string(supplementSlots));
    }
    template<bool bounded>
    void build(Device &d, Camera cam, int first, int last, int blocks, unsigned *low) {
        data.minimum = bounded ? low : nullptr;
        auto st = d.stream;
        CU(cudaMemsetAsync(data.head, 255, 4ull*N, st));
        CU(cudaMemsetAsync(total, 0, sizeof(Key), st));
        if constexpr (bounded) CU(cudaMemsetAsync(low, 255, 4ull*N, st));
        cellsKernel<true><<<blocks,CLUSTER,0,st>>>(d.cells, first, last, cam, d.image, {},
            d.boxes, nullptr, nullptr, {}, LinkFragment<bounded>{data, total, supplementSlots});
        CU(cudaMemcpyAsync(host, total, sizeof(Key), cudaMemcpyDeviceToHost, st));
    }
    // Audit only. Reconstruct the unfiltered multiset without viewport culling.
    void check(Device &d, Camera cam, int first, int last, int blocks, Lists &ref, unsigned *errors) {
        auto st = d.stream;
        CU(cudaStreamSynchronize(st));
        checkSize();
        ref.build(cam, d.cells, nullptr, d.image, first, last, blocks, st);
        require(*ref.sizeHost == *host, "PPLL and reference sizes differ");
        orderLists<<<N/256,256,0,st>>>(ref.offset, ref.pool);
        CU(cudaMemsetAsync(errors, 0, sizeof(unsigned), st));
        checkChains<<<N/256,256,0,st>>>(data, unsigned(*host), ref.offset, ref.pool, errors);
        unsigned wrong = 0;
        CU(cudaMemcpyAsync(&wrong, errors, sizeof(wrong), cudaMemcpyDeviceToHost, st));
        CU(cudaStreamSynchronize(st));
        require(!wrong, "PPLL membership or minimum mismatch");
    }
    template<bool bounded>
    void query(Device &d, Camera cam, bool audit, unsigned *counts) const {
        if (audit) {
            CU(cudaMemsetAsync(counts, 0, 10*sizeof(unsigned), d.stream));
            queryChain<bounded,true><<<N/256,256,0,d.stream>>>(data, cam, d.image.keys, counts);
        } else
            queryChain<bounded,false><<<N/256,256,0,d.stream>>>(data, cam, d.image.keys, nullptr);
    }
};

// Verify that every changed tile was marked and count the unchanged marked tiles.
// Reuse the pre-update history before coverage() advances it to the current frame.
__global__ void checkMarked(const Key *old, const Key *now, const unsigned char *reuse, unsigned *counts) {
    int t = blockIdx.x;
    bool changed = false;
    for (int q = threadIdx.x; q < B*B; q += blockDim.x) {
        int x = t % NX * B + q % B, y = t / NX * B + q / B;
        if (x < W && y < H && old[y*W+x] != now[y*W+x]) changed = true;
    }
    bool any = __syncthreads_or(changed);
    if (!threadIdx.x) {
        if (any && reuse[t]) atomicAdd(counts, 1u);
        if (!any && !reuse[t]) atomicAdd(counts+1, 1u);
    }
}
