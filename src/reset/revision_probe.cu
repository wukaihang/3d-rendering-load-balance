// Separate process per method. No reference images, timing instrumentation or
// audit buffers.
#define SERVICE
#define REGIS_CULL
#include "whole.cu"
#include "incremental.cuh"
#include "revision.cuh"

struct Admissions {
    Camera before;
    Key *totals;
    __device__ void operator()(int, Key, float h, int group) const {
        atomicAdd(totals, 1ull);
        if (h > before.d || hidesCert(before, group))
            atomicAdd(totals + 1, 1ull);
    }
};
// The custom sink receives unclipped heights, so filter current eligibility
// explicitly.
struct Eligible {
    Camera now;
    Admissions accept;
    __device__ void operator()(int p, Key k, float h, int group) const {
        if (h <= now.d)
            accept(p, k, h, group);
    }
};

int main(int argc, char **argv) {
    require(argc == 6, "probe cells method cards trace cases");
    ifstream f(argv[1], ios::binary | ios::ate);
    require(f.tellg() > 0, "cells");
    vector<Cell> data(size_t(f.tellg()) / sizeof(Cell));
    f.seekg(0);
    f.read((char *)data.data(), data.size() * sizeof(Cell));
    require(bool(f), "data");
    vector<int> groups, hist(133);
    for (auto c : data)
        hist.at(1 + c.loc / (DX * DY))++;
    for (int i = 1; i <= 132; i++)
        if (hist[i] >= 100000)
            groups.push_back(i);
    string method = argv[2];
    int cards = stoi(argv[3]);
    bool delta = method == "list" || method == "final";
    size_t initial[4], total;
    for (int g = 0; g < cards; g++) {
        selectGpu(g);
        CU(cudaFree(nullptr));
        CU(cudaMemGetInfo(initial + g, &total));
    }
    Test t(data, delta ? 7 : 5, cards);
    Lists lists[4];
    if (delta || method == "incV")
        allocateGpu(N * (delta ? 12ull : 8ull));
    if (delta)
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            allocateGpu(N / 32 * 4);
        }
    ifstream cases(argv[5]);
    string name;
    int zoom, len;
    Key *counts = nullptr;
    if (method == "admissions")
        counts = (Key *)allocateGpu(16);
    while ((method == "list" || counts) && cases >> name >> zoom >> len) {
        auto frames = trace(argv[4], name, "W6", len);
        Camera prior{};
        for (int i = 0; i < len; i++) {
            Camera c = camera(frames[i], zoom, groups);
            bool moved = !i || !sameViewCert(c, prior);
            if (counts && !moved) {
                auto &d = t.gpu[0];
                CU(cudaMemset(counts, 0, 16));
                cellsKernel<false><<<(t.count + CLUSTER - 1) / CLUSTER, CLUSTER>>>(
                    d.cells, 0, t.count, c, d.image, {}, d.boxes, nullptr, nullptr, {},
                    Eligible{c, {prior, counts}});
                Key values[2];
                CU(cudaMemcpy(values, counts, 16, cudaMemcpyDeviceToHost));
                cout << name << "," << i << "," << values[0] << "," << values[1] << "\n";
            }
            if (method == "list" && moved)
                for (int g = 0; g < cards; g++) {
                    selectGpu(g);
                    auto &d = t.gpu[g];
                    int first = g * t.count / cards, last = (g + 1) * t.count / cards;
                    lists[g].build(c, d.cells, d.boxes, d.image, first, last,
                                   (last + CLUSTER - 1) / CLUSTER - first / CLUSTER, d.stream);
                }
            prior = c;
        }
    }
    if (!counts)
        for (int g = 0; g < cards; g++) {
            selectGpu(g);
            CU(cudaDeviceSynchronize());
            size_t free;
            CU(cudaMemGetInfo(&free, &total));
            cout << method << "," << cards << "," << g << "," << initial[g] - free << "," << lists[g].bytes()
                 << "\n";
        }
}
