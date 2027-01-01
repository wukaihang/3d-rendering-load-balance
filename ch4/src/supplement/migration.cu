// Measure a real copy of shared REGIS geometry and a natural-boundary handoff.
#include "session.cuh"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace study {

constexpr int arrival = 30;
constexpr size_t chunk = 64ull << 20;
constexpr int sourceGpu = 0, targetGpu = 2;

struct Coordination {
    // Shared in the same machine via MAP_SHARED. The target announces one
    // future tick, then the source acknowledges its last completed frame.
    int switchAt, drained;
};
static_assert(__atomic_always_lock_free(sizeof(int), nullptr));

struct Geometry {
    vector<Replica *> clients;
    Cell *cells = nullptr;
    Bounds *boxes = nullptr;
    char *host = nullptr;
    size_t cellBytes = 0, boxBytes = 0;
    Image gold{};
    unsigned *bad = nullptr;

    size_t bytes() const { return cellBytes + boxBytes; }

    void init(vector<Replica> &local) {
        for (auto &r : local)
            if (r.name == "REGIS") clients.push_back(&r);
        require(!clients.empty(), "missing REGIS geometry");
        auto &r = *clients.front();
        auto &dev = r.engine->gpu[0];
        cells = dev.cells;
        boxes = dev.boxes;
        int n = r.engine->count;
        cellBytes = sizeof(Cell) * size_t(n);
        boxBytes = sizeof(Bounds) * size_t((n + CLUSTER - 1) / CLUSTER);
        host = static_cast<char *>(allocatePinned(bytes()));
        CU(cudaMemcpy(host, cells, cellBytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(host + cellBytes, boxes, boxBytes, cudaMemcpyDeviceToHost));
        gold = imageAt(allocateGpu(12ull * N), 0, N);
        bad = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
        r.engine->useBoxes = false;
        Image ref = r.engine->draw(r.inputs[0], 1, 0, true, true);
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(gold.keys, ref.keys, 12ull * N, cudaMemcpyDeviceToDevice));
        r.engine->useBoxes = true;
    }

    void bind() {
        for (auto r : clients) {
            r->engine->gpu[0].cells = cells;
            r->engine->gpu[0].boxes = boxes;
        }
    }

    void reserve() {
        require(!cells && !boxes, "duplicate allocation");
        cells = static_cast<Cell *>(allocateGpu(cellBytes));
        boxes = static_cast<Bounds *>(allocateGpu(boxBytes));
        bind();
    }

    void upload(size_t begin, size_t end) {
        require(begin < end && end <= bytes() && cells && boxes, "bad transfer interval");
        if (begin < cellBytes)
            CU(cudaMemcpy(reinterpret_cast<char *>(cells) + begin, host + begin,
                          min(cellBytes, end) - begin, cudaMemcpyHostToDevice));
        if (end > cellBytes) {
            size_t first = max(begin, cellBytes);
            CU(cudaMemcpy(reinterpret_cast<char *>(boxes) + (first - cellBytes), host + first,
                          end - first, cudaMemcpyHostToDevice));
        }
        CU(cudaDeviceSynchronize());
    }

    void validate() {
        Image image = clients.front()->render(0, false, true);
        CU(cudaMemset(bad, 0, sizeof(unsigned)));
        comparePixels<<<N / 256, 256>>>(gold, image, bad);
        CU(cudaGetLastError());
        unsigned mismatches;
        CU(cudaMemcpy(&mismatches, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
        require(mismatches == 0, "REGIS failed publication check");
    }

    void release() {
        if (!cells) return;
        CU(cudaDeviceSynchronize());
        CU(cudaFree(cells));
        CU(cudaFree(boxes));
        cells = nullptr;
        boxes = nullptr;
        bind();
    }

    void install() {
        if (!cells) {
            reserve();
            upload(0, bytes());
            validate();
        }
    }

    void probe(const string &prefix) {
        ofstream log(prefix + ".probe.csv");
        log << "trial,bytes,allocate_ms,upload_ms,check_ms,ready_ms\n" << fixed << setprecision(6);
        for (int i = 0; i < 6; ++i) {
            release();
            auto start = Clock::now();
            reserve();
            auto allocated = Clock::now();
            upload(0, bytes());
            auto copied = Clock::now();
            validate();
            auto done = Clock::now();
            auto ms = [](auto a, auto b) { return chrono::duration<double, milli>(b - a).count(); };
            log << i << ',' << bytes() << ',' << ms(start, allocated) << ',' << ms(allocated, copied)
                << ',' << ms(copied, done) << ',' << ms(start, done) << '\n';
        }
        log.close();
        require(log.good(), "incomplete idle transfer measurements");
        release();
    }
};

struct Event {
    int tick;
    string name;
    double begin, end;
    size_t bytes;
    int handoff;
    size_t memory;
};

struct Move {
    int gpu, stop;
    string mode;
    Geometry &geometry;
    Coordination *page;
    vector<Event> events;
    size_t copied = 0;

    void prepare() {
        require(mode == "static" || mode == "ready" || mode == "bulk" || mode == "paced",
                "unknown transfer policy");
        if (gpu != sourceGpu && gpu != targetGpu) return;
        if ((gpu == targetGpu) == (mode == "ready")) geometry.install();
        else geometry.release();
        events.reserve(48);
        events.push_back({-1, "initial", 0, 0, geometry.cells ? geometry.bytes() : 0,
                          mode == "ready" ? arrival : -1, memoryUsed()});
    }

    template<class Operation>
    void measure(int t, Clock::time_point epoch, const string &name, size_t bytes, Operation op) {
        double begin = elapsed(epoch);
        op();
        double end = elapsed(epoch);
        events.push_back({t, name, begin, end, bytes, -1, memoryUsed()});
    }

    void transfer(int t, Clock::time_point epoch) {
        if (copied == geometry.bytes()) return;
        if (!copied) measure(t, epoch, "reserve", geometry.bytes(), [&] { geometry.reserve(); });
        auto last = mode == "bulk" ? geometry.bytes() : min(geometry.bytes(), copied + chunk);
        measure(t, epoch, "upload", last - copied, [&] { geometry.upload(copied, last); });
        copied = last;
        if (copied != geometry.bytes()) return;
        measure(t, epoch, "validate", 0, [&] { geometry.validate(); });
        // Allow one full tick for the announcement. The source might be
        // rendering an earlier frame, so the target must also wait for drain.
        const double now = elapsed(epoch);
        int next = arrival + period * (1 + int((now / deadline + 1 - arrival) / period));
        __atomic_store_n(&page->switchAt, next, __ATOMIC_RELEASE);
        events.push_back({t, "publish", now, elapsed(epoch), 0, next, memoryUsed()});
    }

    void onRelease(int t, Clock::time_point epoch, vector<Visit> &visits) {
        if (gpu != sourceGpu && gpu != targetGpu) return;
        bool destination = gpu == targetGpu;
        if (t == 0 && destination != (mode == "ready"))
            for (auto &v : visits)
                if (v.start == arrival) v.start = stop;
        if (mode == "ready" || mode == "static" || t < arrival) return;
        if (destination && t < stop) transfer(t, epoch);
        int handoff = __atomic_load_n(&page->switchAt, __ATOMIC_ACQUIRE);
        if (t == stop && destination && (handoff == 0 || handoff >= stop))
            measure(t, epoch, "discard", copied, [&] { geometry.release(); });
        if (t >= stop || handoff != t) return;
        if (!destination) {
            for (auto &v : visits)
                if (v.start == arrival) v.stop = t;
            // Each render returns only after device completion.
            double done = elapsed(epoch);
            __atomic_store_n(&page->drained, 1, __ATOMIC_RELEASE);
            events.push_back({t, "drain", done, elapsed(epoch), 0, t, memoryUsed()});
            measure(t, epoch, "release", geometry.bytes(), [&] { geometry.release(); });
            return;
        }
        measure(t, epoch, "acquire", 0, [&] {
            while (!__atomic_load_n(&page->drained, __ATOMIC_ACQUIRE)) {
                require(elapsed(epoch) - t * deadline < 30000, "source failed to drain");
                this_thread::sleep_for(chrono::microseconds(20));
            }
            for (auto &v : visits)
                if (v.start == stop) {
                    v.start = t;
                    v.shift = (t - arrival) % frames;
                }
        });
    }

    void saveEvents(const string &prefix) const {
        ofstream file(prefix + ".events.csv");
        file << "tick,event,begin_ms,end_ms,bytes,handoff,memory\n" << fixed << setprecision(6);
        for (const auto &e : events)
            file << e.tick << ',' << e.name << ',' << e.begin << ',' << e.end << ',' << e.bytes
                 << ',' << e.handoff << ',' << e.memory << '\n';
        file.close();
        require(file.good(), "incomplete migration log");
    }
};

}  // namespace study

int main(int argc, char **argv) {
    try {
        require(argc == 4 && getenv("CUDA_VISIBLE_DEVICES"), "usage: migration prefix trace clockFile");
        string prefix = argv[1];
        int gpu = stoi(getenv("CUDA_VISIBLE_DEVICES"));
        int fd = open(argv[3], O_RDWR);
        require(fd >= 0, "missing handoff page");
        void *mapping = mmap(nullptr, sizeof(study::Coordination), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        require(mapping != MAP_FAILED, "handoff page mapping failed");
        auto *page = static_cast<study::Coordination *>(mapping);
        selectGpu(0);
        CU(cudaFree(nullptr));
        int count;
        require(bool(cin >> count) && count > 0, "missing session count");
        vector<Replica> local(count);
        study::load(local, prefix, study::q1(argv[2]));
        study::Geometry geometry;
        if (gpu == study::sourceGpu || gpu == study::targetGpu) geometry.init(local);
        cout << "loaded" << endl;
        int probe;
        require(bool(cin >> probe) && probe == -2, "missing idle barrier");
        if (gpu == study::targetGpu) geometry.probe(prefix);
        cout << "probed" << endl;
        int block;
        while (cin >> block && block >= 0) {
            string mode;
            int stop;
            require(bool(cin >> mode >> stop) && stop > study::arrival, "invalid hotspot");
            study::Move move{gpu, stop, mode, geometry, page};
            move.prepare();
            study::replay(local, prefix, block, [&](int t, Clock::time_point epoch, auto &visits) {
                move.onRelease(t, epoch, visits);
            });
            move.saveEvents(prefix);
            cout << "done " << block << ' ' << study::memoryUsed() << endl;
        }
        require(cin && block == -1, "unexpected worker exit");
        munmap(mapping, sizeof(study::Coordination));
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
