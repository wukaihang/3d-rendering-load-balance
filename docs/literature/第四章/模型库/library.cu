// Static two-replica feasibility and timing pilot. One CUDA device per process.
#define COORD_LIBRARY
#include "coord.cu"
#include <memory>
#include <thread>

namespace {
constexpr int T = 180, period = 15;
const Plan plans[] = {Plan("final"), Plan("sortedH")};
static_assert(sizeof(Cell) == 20 && sizeof(Bounds) == 28 && CLUSTER == 128);
struct Replica {
    string name;
    int id, offset = 0, choice = 0;
    unique_ptr<Bench> b;
    vector<Camera> dev, test;
    static vector<Camera> cameras(const vector<Frame> &frames, const vector<int> &groups, bool single) {
        vector<Camera> out;
        for (auto f : frames) {
            if (single) fill(begin(f.hidden), end(f.hidden), 0);
            auto cam = camera(f, 1, groups);
            require(out.empty() || (f.id % period == 0) == !sameViewCert(cam, out.back()),
                    "wrong view schedule");
            out.push_back(cam);
        }
        require(out.size() == T, "wrong trace length");
        return out;
    }
    void load(const string &path, int n, bool single, const vector<Frame> &p, const vector<Frame> &q) {
        vector<int> groups;
        auto data = loadCells(path, groups);
        require(data.size() == size_t(n) && (single ? groups.size() == 1 : groups.size() >= 4),
                "input descriptor mismatch");
        b = make_unique<Bench>(data, 1, &plans[0]);
        dev = cameras(p, groups, single);
        test = cameras(q, groups, single);
        require(b->parallelLists, "PARALLEL_LISTS is required");
    }
    Image frame(const vector<Camera> &sequence, int i, int method, bool reset) {
        Image img = b->frame(sequence[i], plans[method], reset, i % period == 0);
        require(!b->row.fallback && b->row.moved == (i % period == 0), "unexpected path");
        return img;
    }
    // Two views, start + update, per implementation. Keep only a short reference segment.
    void check(Image *gold, unsigned *errors) {
        for (int first : {0, period}) {
            b->useBoxes = false;
            for (int t = 0; t < 3; ++t) {
                Image ref = b->draw(test[first + t], 1, 0, true, true);
                CU(cudaMemcpy(gold[t].keys, ref.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
            b->useBoxes = true;
            for (int method : {0, 1}) {
                CU(cudaMemset(errors, 0, sizeof(unsigned)));
                for (int t = 0; t < 3; ++t) {
                    Image img = frame(test, first + t, method, t == 0);
                    comparePixels<<<N/256, 256>>>(gold[t], img, errors);
                    CU(cudaGetLastError());
                    CU(cudaDeviceSynchronize());
                }
                unsigned bad;
                CU(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
                require(!bad, "reference mismatch in " + name);
            }
        }
    }
    void calibrate(ofstream &log) {
        for (int order = 0; order < 2; ++order) {
            int method = (id + order) % 2;
            for (int i = 0; i <= period; ++i) frame(dev, i, method, i == 0);
            double costs[T];
            for (int i = 0; i < T; ++i) {
                auto start = Clock::now();
                frame(dev, i, method, i == 0);
                CU(cudaDeviceSynchronize());
                costs[i] = elapsed(start);
            }
            for (int i = 0; i < T; ++i)
                log << name << ',' << plans[method].name << ',' << i << ',' << costs[i] << '\n';
        }
    }
};

size_t remaining() {
    size_t free, capacity;
    CU(cudaMemGetInfo(&free, &capacity));
    return free;
}

struct Record {
    int t, input, slot, model, method;
    double start, end;
};
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 3, "expected output prefix and camera sequence file");
        const string prefix = argv[1];
        const auto p = trace(argv[2], "newP1d15", "W6", T);
        const auto q = trace(argv[2], "newQ1d15", "W6", T);
        selectGpu(0);
        CU(cudaFree(nullptr));
        size_t free, capacity;
        CU(cudaMemGetInfo(&free, &capacity));
        ofstream inventory(prefix + ".inventory.csv"), dev(prefix + ".calibration.csv"),
                 log(prefix + ".frames.csv"), samples(prefix + ".memory.csv");
        inventory << "model,total_bytes,context_used,loaded_used,ready_used,slots,checked_frames\n";
        dev << "model,method,frame,ms\n" << fixed << setprecision(6);
        log << "block,tick,input,slot,user,method,start_ms,end_ms\n" << fixed << setprecision(6);
        samples << "block,total_bytes,used_bytes\n";
        int models, local;
        require(bool(cin >> models >> local) && local > 0 && local <= models, "invalid manifest");
        vector<Replica> store(models);
        Image gold[3];
        for (auto &img : gold) img = imageAt(allocateGpu(12ull * N), 0, N);
        auto *errors = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
        for (int k = 0; k < local; ++k) {
            int id, n, single;
            string name, path;
            require(bool(cin >> id >> name >> n >> single >> quoted(path)), "missing model");
            auto &r = store.at(id);
            require(!r.b, "duplicate copy");
            require(remaining() > n * 21ull + 1100000000ull, "insufficient device headroom for " + name);
            r.name = name;
            r.id = id;
            r.load(path, n, single, p, q);
            size_t loaded = capacity - remaining();
            r.check(gold, errors);
            inventory << name << ',' << capacity << ',' << capacity - free << ',' << loaded << ','
                      << capacity - remaining() << ',' << r.b->lists[0].capacity << ",12" << endl;
        }
        for (auto &img : gold) CU(cudaFree(img.keys));
        CU(cudaFree(errors));
        cout << "loaded" << endl;
        string token;
        require(bool(cin >> token) && token == "calibrate", "no calibration start");
        for (auto &r : store)
            if (r.b) r.calibrate(dev);
        dev.flush();
        require(dev.good() && inventory.good(), "incomplete calibration");
        samples << -1 << ',' << capacity << ',' << capacity - remaining() << endl;
        cout << "calibrated" << endl;

        int block;
        while (cin >> block && block >= 0) {
            int count, rotation;
            require(bool(cin >> count >> rotation) && count > 0 && count <= local, "schedule size");
            vector<Replica *> active;
            for (int k = 0; k < count; ++k) {
                int id, method, shift;
                require(bool(cin >> id >> method >> shift) && method >= 0 && method < 2 &&
                        shift >= 0 && shift < period, "invalid schedule");
                auto &r = store.at(id);
                require(r.b && find(active.begin(), active.end(), &r) == active.end(), "missing replica");
                r.offset = shift;
                r.choice = method;
                active.push_back(&r);
                for (int i = 0; i <= shift; ++i) r.frame(r.test, i, method, i == 0);
                // The first measured input is shift. Replay its actual history from the previous view.
                for (int i = T - period; i < T; ++i) r.frame(r.test, i, method, i == T - period);
                for (int i = 0; i < shift; ++i) r.frame(r.test, i, method, i == 0);
            }
            vector<Record> result;
            result.reserve(count * T);
            cout << "ready " << block << endl;
            long long stamp;
            require(bool(cin >> stamp), "barrier");
            const auto t0 = Clock::time_point(chrono::nanoseconds(stamp));
            require(Clock::now() < t0, "barrier missed");
            for (int t = 0; t < T; ++t) {
                auto release = t0 + chrono::nanoseconds(t * 1000000000LL / 60);
                this_thread::sleep_until(release);
                for (int j = 0; j < count; ++j) {
                    auto &r = *active[(j + t + rotation) % count];
                    const int i = (t + r.offset) % T;
                    const double begin = elapsed(release);
                    r.frame(r.test, i, r.choice, i == 0);
                    CU(cudaDeviceSynchronize());
                    result.push_back({t, i, j, r.id, r.choice, begin, elapsed(release)});
                }
            }
            for (const auto &v : result)
                log << block << ',' << v.t << ',' << v.input << ',' << v.slot << ',' << v.model << ','
                    << plans[v.method].name << ',' << v.start << ',' << v.end << '\n';
            log.flush();
            samples << block << ',' << capacity << ',' << capacity - remaining() << endl;
            require(log.good() && samples.good(), "missing measurements");
            cout << "done " << block << endl;
        }
        require(cin && block == -1, "unexpected stop");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
