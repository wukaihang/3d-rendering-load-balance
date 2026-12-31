// Four independent workers, one visible GPU per process. Use chapter 3 unchanged.
#define COORD_LIBRARY
#include "coord.cu"
#include "cag_replay.cuh"
#include <array>
#include <memory>
#include <thread>

namespace {
constexpr int users = 3, frames = 180, trials = 4;
const char *name[] = {"REGIS", "DGM", "G0"};
const int cells[] = {83769368, 34869844, 63621082};
const int phase[] = {0, 4, 8, 12};
const Plan fullTable("sortedH"), singleKey("final");
struct Session {
    unique_ptr<Bench> engine;
    unique_ptr<Sequence> seq;
};

size_t deviceUsed() {
    size_t avail, total;
    CU(cudaMemGetInfo(&avail, &total));
    return total - avail;
}

// No reference buffer or host transfer in the timed loop.
void audit(Session &s, Key *ref, unsigned *errors) {
    auto &b = *s.engine;
    auto &q = *s.seq;
    q.prepare(b, ref);
    for (auto *method : {&fullTable, &singleKey}) {
        for (int i = 0; i < frames; ++i) {
            Image img = b.frame(q.cams[i], *method, i == 0, q.force[i]);
            require(!b.row.fallback && b.row.phase != "same", "invalid frame path");
            comparePixels<<<N / 256, 256>>>(q.reference(i), img, errors);
            CU(cudaGetLastError());
            CU(cudaDeviceSynchronize());
        }
    }
    q.gold = nullptr;
}

// Time only retransmission of immutable arrays into existing device storage.
void measureCopy(Bench &b, int m, ofstream &log) {
    auto &d = b.gpu[0];
    const size_t a = sizeof(Cell) * b.count;
    const size_t c = sizeof(Bounds) * ((b.count + CLUSTER - 1) / CLUSTER);
    char *buf = nullptr;
    CU(cudaMallocHost(&buf, a + c));
    CU(cudaMemcpy(buf, d.cells, a, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(buf + a, d.boxes, c, cudaMemcpyDeviceToHost));
    for (int rep = -1; rep < 7; ++rep) {
        auto start = Clock::now();
        CU(cudaMemcpyAsync(d.cells, buf, a, cudaMemcpyHostToDevice, d.stream));
        CU(cudaMemcpyAsync(d.boxes, buf + a, c, cudaMemcpyHostToDevice, d.stream));
        CU(cudaStreamSynchronize(d.stream));
        double ms = elapsed(start);
        if (rep >= 0) log << name[m] << ',' << rep << ',' << a << ',' << c << ',' << ms << '\n';
    }
    CU(cudaFreeHost(buf));
}

struct Observation {
    int tick, model, input, start, offset, position;
    double begin, end;
};

Clock::time_point barrier(int step) {
    cout << step << endl;
    long long t;
    require(bool(cin >> t), "missing start");
    return Clock::time_point(chrono::nanoseconds(t));
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 7, "expected rank output_prefix REGIS DGM G0 trace");
        int rank = stoi(argv[1]), devices;
        CU(cudaGetDeviceCount(&devices));
        require(devices == 1 && rank >= 0 && rank < 4, "one device per worker");
        selectGpu(0);
        CU(cudaFree(nullptr));
        const string prefix = argv[2];
        ofstream mem(prefix + ".memory.csv"), log(prefix + ".frames.csv");
        mem << "gpu,phase,used_bytes,total_bytes,checked_frames,mismatched_pixels\n";
        log << "gpu,round,layout,method,tick,model,input,start,offset,position,begin_ms,end_ms\n"
            << fixed << setprecision(6);
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        require(free > 12ull * 1024 * 1024 * 1024, "insufficient headroom for validation");
        auto sample = [&](const string &phaseName, int checked = 0) {
            CU(cudaDeviceSynchronize());
            mem << rank << ',' << phaseName << ',' << deviceUsed() << ',' << total << ','
                << checked << ",0" << endl;
        };
        sample("context");
        array<Session, users> sessions;
        for (int m = 0; m < users; ++m) {
            vector<int> groups;
            auto data = loadCells(argv[3 + m], groups);
            require(data.size() == size_t(cells[m]) && groups.size() >= 4, "incorrect geometry");
            auto &s = sessions[m];
            s.seq = make_unique<Sequence>(argv[6], "newP4d15", 4, groups);
            s.engine = make_unique<Bench>(data, 1, &fullTable);
            require(s.engine->parallelLists && s.seq->cams.size() == frames, "trace or environment");
            sample(string("loaded_") + name[m]);
        }
        barrier(-2);
        if (rank == 0) {
            ofstream copies(prefix + ".copy.csv");
            copies << "model,round,cells_bytes,boxes_bytes,copy_ms\n" << fixed << setprecision(6);
            for (int m = 0; m < users; ++m) measureCopy(*sessions[m].engine, m, copies);
            copies.flush();
            require(copies.good(), "upload output");
        }
        barrier(-1);
        auto *gold = static_cast<Key *>(allocateGpu(12ull * N * frames));
        auto *errors = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
        for (auto &s : sessions) {
            CU(cudaMemset(errors, 0, sizeof(unsigned)));
            audit(s, gold, errors);
            unsigned bad;
            CU(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
            require(!bad, "reference mismatch");
        }
        CU(cudaFree(errors));
        CU(cudaFree(gold));
        sample("warm", 2 * frames * users);
        for (int step = 0; step < trials * 4; ++step) {
            const int rep = step / 4;
            const int variant = (step + rep) % 4;
            const bool spread = variant % 2;
            const Plan &plan = variant < 2 ? fullTable : singleKey;
            int offset[users];
            for (int m = 0; m < users; ++m) {
                auto &s = sessions[m];
                offset[m] = phase[(rank + (spread ? m : 0)) % 4];
                // Enter the same periodic stream at the assigned phase, including prehistory.
                for (int t = -15; t < offset[m]; ++t) {
                    const int i = (t + frames) % frames;
                    s.engine->frame(s.seq->cams[i], plan, i == 0 || t == -15, s.seq->force[i]);
                }
            }
            vector<Observation> rows;
            rows.reserve(users * frames);
            const auto t0 = barrier(step);
            require(Clock::now() < t0, "barrier late");
            for (int t = 0; t < frames; ++t) {
                const auto release = t0 + chrono::nanoseconds(t * 1000000000LL / 60);
                this_thread::sleep_until(release);
                for (int j = 0; j < users; ++j) {
                    const int m = (j + t / 15 + rep) % users;
                    auto &s = sessions[m];
                    const int i = (t + offset[m]) % frames;
                    const double begin = elapsed(release);
                    s.engine->frame(s.seq->cams[i], plan, i == 0, s.seq->force[i]);
                    CU(cudaDeviceSynchronize());
                    const double end = elapsed(release);
                    require(!s.engine->row.fallback && s.engine->row.moved == bool(s.seq->force[i]),
                            "unexpected rebuild");
                    rows.push_back({t, m, i, s.seq->force[i], offset[m], j, begin, end});
                }
            }
            sample("block_" + to_string(step));
            for (auto &x : rows) {
                log << rank << ',' << rep << ',' << (spread ? "spread" : "aligned") << ','
                    << plan.name << ',' << x.tick << ',' << name[x.model] << ',' << x.input << ','
                    << x.start << ',' << x.offset << ',' << x.position << ','
                    << x.begin << ',' << x.end << '\n';
            }
            log.flush();
            require(log.good() && mem.good(), "output failure");
        }
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
