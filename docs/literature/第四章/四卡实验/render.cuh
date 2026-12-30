// Full geometry per GPU. Only the sorted, unfiltered table survives a detour.
#pragma once
#define SERVICE
#define REGIS_CULL
#include "whole.cu"
#include "incremental.cuh"
#include "revision.cuh"
#include "major_sorted.cuh"
#include "major_compact.cuh"
#include "cag_audit.cuh"

#include <atomic>
#include <deque>
#include <future>
#include <map>
#include <random>
#include <sched.h>
#include <thread>

constexpr int cards = 4;
constexpr size_t pixelsBytes = 12ull * N;
constexpr size_t directoryBytes = (2ull * N + 1) * sizeof(unsigned);
// Keep the first Fragment aligned. Only send initialized data during a copy.
constexpr size_t poolStart = (directoryBytes + 15) / 16 * 16;
constexpr size_t capacity[] = {6000000, 48000000};

static int binFor(int zoom) {
    require(zoom == 1 || zoom == 4, "unsupported projection scale");
    return zoom == 4;
}

static bool sameView(const Camera &a, const Camera &b) {
    static_assert(sizeof(V) == 3 * sizeof(float));
    return sameViewCert(a, b) && !memcmp(&a.r, &b.r, sizeof(V)) && !memcmp(&a.u, &b.u, sizeof(V)) &&
           !memcmp(&a.eye, &b.eye, sizeof(V)) && !memcmp(&a.n, &b.n, sizeof(V));
}

struct Request {
    int user, frame, epoch, zoom;
    Camera cam;
    double arrival = 0, deadline = 0;
};

struct Version {
    int user = -1, epoch = 0, frame = -1;
    unsigned long long ticket = 0;
    bool matches(const Version &other) const {
        return user == other.user && epoch == other.epoch && frame == other.frame && ticket == other.ticket;
    }
};

struct Slot {
    int gpu, bin;
    unsigned char *data;
    size_t count = 0;

    static size_t bytes(int bin) {
        return bin == 2 ? N * sizeof(Key) : poolStart + sizeof(Fragment) * capacity[bin];
    }
    unsigned *offset() const { return reinterpret_cast<unsigned *>(data); }
    unsigned *minimum() const { return offset() + N + 1; }
    Fragment *pool() const { return reinterpret_cast<Fragment *>(data + poolStart); }
    Key *winners() const { return reinterpret_cast<Key *>(data); }
    size_t useful() const { return bin == 2 ? bytes(2) : directoryBytes + sizeof(Fragment) * count; }
};

struct Sample {
    double ms = 0, gpuMs = 0, fill = 0, sort = 0, lower = 0, query = 0, color = 0;
    double download = 0, upload = 0;
};

enum class Op { Build, Hot, Direct, LightStart, LightEdit };

struct Renderer {
    int id, count, blocks;
    Device d{};
    Lists work;
    int *clusters = nullptr;
    Image truth{};
    PixelAudit *errors;
    unsigned *edges;
    cudaEvent_t e[6];
    size_t initialFree, workspaceFree, reserved = 0;
    deque<Slot> slots;

    void init(int g, const vector<Cell> &cells, const vector<Bounds> &boxes) {
        id = g;
        selectGpu(id);
        count = checkedCellCount(cells.size());
        blocks = int(boxes.size());
        size_t total;
        CU(cudaMemGetInfo(&initialFree, &total));
        CU(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
        for (auto &mark : e)
            CU(cudaEventCreate(&mark));
        d.cells = static_cast<Cell *>(allocateGpu(count * sizeof(Cell)));
        d.boxes = static_cast<Bounds *>(allocateGpu(blocks * sizeof(Bounds)));
        CU(cudaMemcpy(d.cells, cells.data(), count * sizeof(Cell), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d.boxes, boxes.data(), blocks * sizeof(Bounds), cudaMemcpyHostToDevice));
        d.image = imageAt(allocateGpu(pixelsBytes), 0, N);
        truth = imageAt(allocateGpu(pixelsBytes), 0, N);
        errors = static_cast<PixelAudit *>(allocateGpu(sizeof(PixelAudit)));
        edges = static_cast<unsigned *>(allocateGpu(2 * sizeof(unsigned)));
        d.reuse = static_cast<unsigned char *>(allocateGpu(NT));
        d.compactBlocks = blocks;
        clusters = static_cast<int *>(allocateGpu((blocks + 1) * sizeof(int)));
        work.reserve(d.stream);
        CU(cudaMemGetInfo(&workspaceFree, &total));
    }

    Slot *addSlot(int bin) {
        const size_t bytes = Slot::bytes(bin);
        require(reserved + bytes + (1ull << 30) <= workspaceFree, "insufficient table memory");
        reserved += bytes;
        slots.push_back({id, bin, static_cast<unsigned char *>(allocateGpu(bytes))});
        return &slots.back();
    }

    // One workspace per queue. Bind the read-only outputs to the reserved session slot.
    void build(Slot &dst, Camera c, bool profile) {
        auto list = work;
        auto stream = d.stream;
        list.offset = dst.offset();
        list.pool = dst.pool();
        list.capacity = capacity[dst.bin];
        list.countFragments(c, d.cells, d.boxes, d.image, 0, count, blocks, stream);
        CU(cudaStreamSynchronize(stream));
        dst.count = checkedPoolSize(*list.sizeHost);
        require(dst.count <= list.capacity, "view exceeds reserved fragment capacity");
        list.build(c, d.cells, d.boxes, d.image, 0, count, blocks, stream, true);
        if (profile)
            CU(cudaEventRecord(e[1], stream));
        orderLists<<<N / 256, 256, 0, stream>>>(dst.offset(), dst.pool());
        if (profile)
            CU(cudaEventRecord(e[2], stream));
        listMinimum<<<N / 256, 256, 0, stream>>>(dst.offset(), dst.pool(), dst.minimum());
        if (profile)
            CU(cudaEventRecord(e[3], stream));
    }

    void full(Camera cam, Image output, bool cull) {
        CU(cudaMemsetAsync(output.keys, 255, N * sizeof(Key), d.stream));
        cellsKernel<false>
            <<<blocks, CLUSTER, 0, d.stream>>>(d.cells, 0, count, cam, output, {}, cull ? d.boxes : nullptr);
    }

    void audit(Camera c, Image output) {
        full(c, truth, false);
        cellColors<<<N / 256, 256, 0, d.stream>>>(d.cells, truth);
        verifyImage<true>(truth, output, errors, "full reference", id, d.stream);
    }

    double span(int start, int end) const {
        float value;
        CU(cudaEventElapsedTime(&value, e[start], e[end]));
        return value;
    }

    Sample draw(Op op, Camera c, Slot *slot, bool check, Camera prior = {}, bool profile = false) {
        require(op == Op::Direct || (slot && slot->gpu == id), "invalid execution device");
        bool light = op == Op::LightStart || op == Op::LightEdit;
        require(op == Op::Direct || light == (slot->bin == 2), "invalid cache type");
        auto stream = d.stream;
        Image output = d.image;
        auto start = Clock::now();
        CU(cudaEventRecord(e[0], stream));
        if (op == Op::Build || op == Op::Hot) {
            if (op == Op::Build)
                build(*slot, c, profile);
            firstEligible<false, true><<<N / 256, 256, 0, stream>>>(c, slot->offset(), slot->pool(),
                                                                    output.keys, nullptr, slot->minimum());
        } else {
            if (light)
                output.keys = slot->winners();
            if (op == Op::LightEdit) {
                keepWinners<<<NT, 256, 0, stream>>>(d.cells, output.keys, output.keys, c, prior.d, d.reuse);
                Image saved = d.image;
                d.image = output;
                drawCompact<true>(clusters, d, 0, count, blocks, c, prior, false);
                d.image = saved;
            } else {
                full(c, output, true);
            }
        }
        if (profile)
            CU(cudaEventRecord(e[4], stream));
        cellColors<<<N / 256, 256, 0, stream>>>(d.cells, output);
        CU(cudaEventRecord(e[5], stream));
        CU(cudaEventSynchronize(e[5]));
        Sample s;
        s.ms = elapsed(start);
        s.gpuMs = span(0, 5);
        if (profile) {
            if (op == Op::Build) {
                s.fill = span(0, 1);
                s.sort = span(1, 2);
                s.lower = span(2, 3);
            }
            s.query = span(op == Op::Build ? 3 : 0, 4);
            s.color = span(4, 5);
        }
        if (check)
            audit(c, output);
        return s;
    }

    unsigned checkEdges(const Slot &table) {
        unsigned stats[2]{};
        CU(cudaMemsetAsync(edges, 0, sizeof(stats), d.stream));
        thresholdEdges<true>
            <<<N / 256, 256, 0, d.stream>>>(table.offset(), table.pool(), table.minimum(), edges);
        CU(cudaMemcpyAsync(stats, edges, sizeof(stats), cudaMemcpyDeviceToHost, d.stream));
        CU(cudaStreamSynchronize(d.stream));
        require(stats[0] > 0 && !stats[1], "threshold neighbour mismatch");
        return stats[0];
    }
};

static int cpuFor(int lane) {
    static const auto allowed = [] {
        cpu_set_t set;
        require(!sched_getaffinity(0, sizeof(set), &set), "cannot read CPU affinity");
        vector<int> cpus;
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &set))
                cpus.push_back(i);
        return cpus;
    }();
    return allowed.at(lane % allowed.size());
}

static void bindCpu(int lane) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpuFor(lane), &set);
    require(!sched_setaffinity(0, sizeof(set), &set), "cannot set CPU affinity");
}

template <class Function> static void parallel(Function fn) {
    array<future<void>, cards> work;
    for (int g = 0; g < cards; ++g)
        work[g] = async(launch::async, [&, g] {
            bindCpu(g);
            selectGpu(g);
            fn(g);
        });
    for (auto &item : work)
        item.get();
}

using Farm = array<Renderer, cards>;

static void prepare(Farm &farm, const string &path) {
    int devices;
    CU(cudaGetDeviceCount(&devices));
    require(devices == cards, "expose exactly four GPUs");
    require(fegetround() == FE_TONEAREST, "expected round-to-nearest");
    vector<int> groups;
    auto cells = loadCells(path, groups);
    auto boxes = makeBoxes(cells);
    parallel([&](int g) { farm[g].init(g, cells, boxes); });
    cerr << "4 GPUs, " << cells.size() << " cells, " << boxes.size() << " clusters\n";
}
