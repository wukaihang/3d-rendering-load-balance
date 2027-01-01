#pragma once

// Reuse the measured Controller, Replica::render and the Chapter 3 renderer
// verbatim. The archived driver has a standalone main and no library switch.
#define main archivedRollingEntry
#include "../model-library-31/rolling.cu"
#undef main

#include <map>

namespace study {

static_assert(frames == 180 && period == 15 && N % 256 == 0);

// Bench owns a session's render state. The original constructor allocates the
// cells and boxes too. Replace just those two pointers with the immutable copy
// already validated on this device. The owner lives for the whole worker.
inline unique_ptr<Bench> privateState(Cell *cells, Bounds *boxes, int count) {
    vector<Cell> sample(1, Cell{});
    auto engine = make_unique<Bench>(sample, 1, &methods[0]);
    auto &device = engine->gpu[0];
    CU(cudaFree(device.cells));
    CU(cudaFree(device.boxes));
    device.cells = cells;
    device.boxes = boxes;
    engine->count = checkedCellCount(count);
    return engine;
}

inline vector<Camera> cameras(const vector<Frame> &edits, const vector<int> &groups, bool single) {
    require(single ? groups.size() == 1 : groups.size() >= 4, "unexpected model layers");
    vector<Camera> result;
    for (int view = 0; view < 2; ++view) {
        for (auto edit : edits) {
            edit.az = edits[view * period].az;
            if (single) fill(begin(edit.hidden), end(edit.hidden), 0);
            auto cam = camera(edit, 1, groups);
            if (edit.id > 0) require(sameViewCert(result.back(), cam), "unexpected projection");
            result.push_back(cam);
        }
    }
    require(!sameViewCert(result.front(), result.back()), "identical views");
    return result;
}

inline size_t memoryUsed() {
    size_t free, capacity;
    CU(cudaMemGetInfo(&free, &capacity));
    return capacity - free;
}

__global__ void foreground(Image img, unsigned *count) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned mask = __ballot_sync(~0u, img.keys[p] != ~Key(0));
    if (threadIdx.x % 32 == 0) atomicAdd(count, __popc(mask));
}

// The varying lifetime can put either projection at any editing position.
// Check both cold paths and both update paths against an unculled redraw.
// A single-key to table switch resets the method, even inside a view.
struct Audit {
    Image gold = imageAt(allocateGpu(12ull * N), 0, N);
    unsigned *bad = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
    unsigned *live = static_cast<unsigned *>(allocateGpu(2 * frames * sizeof(unsigned)));
    int empty = 0;
    size_t pixels = 0;

    void compare(Image image) {
        comparePixels<<<N / 256, 256>>>(gold, image, bad);
        CU(cudaGetLastError());
        CU(cudaDeviceSynchronize());
    }

    void checkReplica(Replica &r) {
        CU(cudaMemset(bad, 0, sizeof(unsigned)));
        CU(cudaMemset(live, 0, 2 * frames * sizeof(unsigned)));
        for (int k = 0; k < 2 * frames; ++k) {
            const int prior = k % frames == 0 ? k + frames - 1 : k - 1;
            r.engine->useBoxes = false;
            Image ref = r.engine->draw(r.inputs[k], 1, 0, true, true);
            CU(cudaDeviceSynchronize());
            CU(cudaMemcpy(gold.keys, ref.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            foreground<<<N / 256, 256>>>(gold, live + k);
            CU(cudaGetLastError());
            r.engine->useBoxes = true;
            compare(r.render(k, false, true));
            r.render(prior, false, true);
            compare(r.render(k, false, false));
            compare(r.render(k, true, false));
            require(r.engine->row.moved, "switch did not rebuild the table");
            r.render(prior, true, true);
            compare(r.render(k, true, false));
        }
        unsigned errors;
        CU(cudaMemcpy(&errors, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
        require(errors == 0, "pixel mismatch: " + r.name + " user " + to_string(r.user));
        vector<unsigned> counts(2 * frames);
        CU(cudaMemcpy(counts.data(), live, counts.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        empty = count(counts.begin(), counts.end(), 0u);
        pixels = accumulate(counts.begin(), counts.end(), size_t(0));
    }

    void release() {
        CU(cudaFree(gold.keys));
        CU(cudaFree(bad));
        CU(cudaFree(live));
    }
};

inline vector<Frame> q1(const string &path) {
    auto edits = trace(path, "newQ1d15", "W6", frames);
    for (int d : {5, 15, 30, 90}) {
        auto compare = trace(path, "newQ1d" + to_string(d), "W6", frames);
        for (int k = 0; k < frames; ++k) {
            auto &a = compare[k];
            auto &b = edits[k];
            require(a.az == edits[k / d % 2 * period].az && a.el == b.el && a.frac == b.frac &&
                    !a.direct && a.n.x == b.n.x && a.n.y == b.n.y && a.n.z == b.n.z &&
                    equal(begin(a.hidden), end(a.hidden), begin(b.hidden)), "Q1 edits differ");
        }
    }
    return edits;
}

}  // namespace study
