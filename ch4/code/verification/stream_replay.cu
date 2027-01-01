// Matched streams for preallocated REGIS tables and on-demand device copies.
#define FOCAL_ONLINE_LIBRARY
#include "focal_online.cu"

namespace {
constexpr int arrivals = 360, lifetime = 35, ticks = arrivals / 2 + lifetime - 1;
constexpr size_t budget[] = {12000000000ull, 12000000000ull, 12000000000ull, 11500000000ull};
constexpr size_t guard = 256ull << 20;
enum Mode { Warm, Pool17, Warm16, Pool16 };
using Tables = Packed[4][5];

struct Trial {
    int block, seed, mode;
    array<int, arrivals> views;
    bool pooled() const { return mode == Pool17 || mode == Pool16; }
    bool matched() const { return mode == Warm16 || mode == Pool16; }
    void read(int b) {
        require(bool(cin >> block >> seed >> mode) && block == b && mode >= Warm &&
                mode <= Pool16, "stream");
        for (auto &v : views) require(bool(cin >> v) && v >= 0 && v < 4, "view");
    }
};

struct Logs {
    ofstream audit, memory, decisions, timing, frames;
    Logs(const string &dir)
        : audit(dir + "/audit.csv"), memory(dir + "/memory.csv"),
          decisions(dir + "/decisions.csv"), timing(dir + "/ticks.csv"),
          frames(dir + "/frames.csv") {
        audit << "gpu,models,background,view,bytes,checks,errors\n";
        memory << "block,gpu,free_before,base_bytes,peak_bytes,limit\n";
        decisions << "block,user,view,reason,slot\n";
        timing << "block,tick,active,entry_ms,ready_ms\n" << fixed << setprecision(6);
        frames << "block,tick,user,camera,gpu,position,start_ms,end_ms\n"
               << fixed << setprecision(6);
        flush();
    }
    void flush() {
        for (auto *file : {&audit, &memory, &decisions, &timing, &frames}) {
            file->flush();
            require(file->good(), "log write");
        }
    }
};

// Independently redraw the original cameras and compare both the uploaded
// full table and its device copy on each of the two allowed cards per view.
vector<vector<Key>> reference(const vector<Cell> &data, const vector<Sequence> &seqs) {
    const Plan plan("sortedH");
    Bench engine(data, 1, &plan);
    engine.useBoxes = false;
    vector<vector<Key>> gold;
    for (const auto &seq : seqs) {
        for (int i = 0; i < segmentFrames; ++i) {
            auto c = seq.cams[i];
            require(sameViewCert(c, seq.cams[0]), "view change");
            auto image = engine.draw(c, 1, 0, true, true);
            gold.emplace_back(12ull * N / sizeof(Key));
            CU(cudaMemcpy(gold.back().data(), image.keys, 12ull * N, cudaMemcpyDeviceToHost));
        }
    }
    return gold;
}

void checkTables(const Background &bg, const vector<Sequence> &seqs, const Tables &tables,
                 const vector<vector<Key>> &gold, Logs &log) {
    for (int g = 0; g < width; ++g) {
        selectGpu(g);
        auto out = imageAt(allocateGpu(12ull * N), 0, N);
        auto ref = imageAt(allocateGpu(12ull * N), 0, N);
        auto *bad = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
        for (int v = 0; v < 4; ++v) {
            if (!(pairMask[v] & (1 << g))) continue;
            Resident source, copy;
            source.load(tables[v][0], nullptr);
            copy.load(tables[v][0], &source);
            int checks = 0;
            for (int t = 0; t < segmentFrames; ++t) {
                CU(cudaMemcpy(ref.keys, gold[v * segmentFrames + t].data(), 12ull * N,
                              cudaMemcpyHostToDevice));
                CU(cudaMemset(bad, 0, sizeof(unsigned)));
                for (auto *p : {&source, &copy}) {
                    query(seqs[v].cams[t], p->table, out, bg.regis[g]);
                    comparePixels<<<N / 256, 256>>>(ref, out, bad);
                    CU(cudaGetLastError());
                    ++checks;
                }
                unsigned errors;
                CU(cudaMemcpy(&errors, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
                require(errors == 0, "pixel mismatch");
            }
            log.audit << g << ',' << bg.models << ',' << bg.bytes[g] << ',' << v << ','
                      << source.bytes << ',' << checks << ",0\n";
            CU(cudaFree(source.base));
            CU(cudaFree(copy.base));
        }
        CU(cudaFree(bad));
        CU(cudaFree(ref.keys));
        CU(cudaFree(out.keys));
    }
    log.flush();
}

struct Timings {
    int active;
    double entry, ready;
    vector<Work> jobs;
};

int reason(const Trial &trial, int v, const vector<int> &active, const Tables &tables,
           const vector<Slot> &slots, const array<int, 4> &counts) {
    if (active.size() >= 68) return 1;
    if (trial.matched() && counts[v] >= 16) return 3;
    for (auto &s : slots) {
        if (!s.covers(v)) continue;
        if (trial.pooled()) {
            if (!s.hasFreeSlot(v)) return 3;
        } else if (s.used + tables[v][0].bytes() > budget[s.rank]) return 2;
    }
    return 0;
}

void stream(const Trial &trial, const Tables &tables, vector<Slot> &slots, Batch &batch,
            Logs &log, array<size_t, width> &peak) {
    vector<Timings> timing(ticks);
    for (auto &t : timing) t.jobs.reserve(68);
    vector<int> active;
    active.reserve(68);
    array<int, 4> counts{};
    array<int, arrivals> reasons{}, assigned;
    assigned.fill(-1);
    auto epoch = Clock::now() + chrono::milliseconds(80);
    for (int tick = 0; tick < ticks; ++tick) {
        auto &t = timing[tick];
        batch.release = epoch + chrono::nanoseconds(tick * 1000000000LL / 60);
        this_thread::sleep_until(batch.release);
        t.entry = elapsed(batch.release);
        while (!active.empty() && active.front() / 2 + lifetime == tick) {
            int u = active.front();
            for (auto &s : slots) s.release(u);
            --counts[trial.views[u]];
            active.erase(active.begin());
        }
        for (int u = 2 * tick; u < min(arrivals, 2 * tick + 2); ++u) {
            int v = trial.views[u];
            reasons[u] = reason(trial, v, active, tables, slots, counts);
            if (reasons[u]) continue;
            for (auto &s : slots) {
                if (!s.covers(v)) continue;
                if (trial.pooled()) {
                    s.admitPooled(u, v);
                    require(assigned[u] == -1 || assigned[u] == s.slotOf[u], "unpaired slot");
                    assigned[u] = s.slotOf[u];
                } else s.admit(u, v, tables);
                peak[s.rank] = max(peak[s.rank], s.used);
                require(s.used <= budget[s.rank], "pool exceeded card budget");
            }
            active.push_back(u);
            ++counts[v];
        }
        t.active = int(active.size());
        t.ready = elapsed(batch.release);
        if (active.empty()) continue;
        batch.count.fill(0);
        for (int j = 0; j < t.active; ++j) {
            int u = active[(tick + j) % t.active], v = trial.views[u];
            int best = -1, available = 0;
            for (int k = 0; k < width; ++k) {
                int g = (j + k) % width;
                if (!slots[g].covers(v) || !slots[g].hasTable(u)) continue;
                ++available;
                if (best < 0 || batch.count[g] < batch.count[best]) best = g;
            }
            require(available == 2, "replica count");
            int pos = batch.count[best]++;
            batch.items[u] = {u, tick % segmentFrames, v, best, pos, available, 0, 0};
            batch.ids[best][pos] = u;
        }
        batch.submit();
        for (int u : active) t.jobs.push_back(batch.items[u]);
    }
    for (int u : active)
        for (auto &s : slots) s.release(u);
    for (int u = 0; u < arrivals; ++u)
        log.decisions << trial.block << ',' << u << ',' << trial.views[u] << ','
                      << reasons[u] << ',' << assigned[u] << '\n';
    for (int tick = 0; tick < ticks; ++tick) {
        const auto &t = timing[tick];
        log.timing << trial.block << ',' << tick << ',' << t.active << ',' << t.entry
                   << ',' << t.ready << '\n';
        for (auto &w : t.jobs)
            log.frames << trial.block << ',' << tick << ',' << w.user << ',' << w.frame
                       << ',' << w.rank << ',' << w.pos << ',' << w.start << ',' << w.end << '\n';
    }
}
void runTrial(const Trial &trial, const Background &bg, const vector<Sequence> &seqs,
              const Tables &tables, Logs &log) {
    vector<Slot> slots(width);
    array<size_t, width> before, base, peak;
    for (int g = 0; g < width; ++g) {
        auto &s = slots[g];
        s.init(g, bg.regis[g]);
        size_t capacity;
        CU(cudaMemGetInfo(&before[g], &capacity));
        require(before[g] >= budget[g] + guard, "insufficient card headroom");
        if (trial.mode != Pool17) s.warmup(tables);
        if (trial.pooled()) s.initPool(tables, trial.matched() ? 16 : 17);
        require(s.used <= budget[g], "base memory");
        base[g] = peak[g] = s.used;
    }
    vector<thread> threads;
    Batch batch;
    batch.seqs = &seqs;
    auto join = [&] {
        batch.close();
        for (auto &t : threads) t.join();
    };
    try {
        for (int g = 0; g < width; ++g)
            threads.emplace_back([&batch, &slots, g] { batch.worker(slots[g]); });
        stream(trial, tables, slots, batch, log, peak);
        join();
    } catch (...) {
        join();
        throw;
    }
    for (int g = 0; g < width; ++g) {
        auto &s = slots[g];
        require(s.used == base[g], "unreleased sessions");
        selectGpu(g);
        log.memory << trial.block << ',' << g << ',' << before[g] << ',' << base[g] << ','
                   << peak[g] << ',' << budget[g] << '\n';
        for (int v = 0; v < 4; ++v) {
            if (!s.covers(v)) continue;
            if (s.warm[v].base) CU(cudaFree(s.warm[v].base));
            for (int i = 0; i < s.poolSlots; ++i) {
                require(s.poolFree[v][i], "unreleased pool slot");
                CU(cudaFree(s.pool[v][i].base));
            }
        }
        CU(cudaFree(s.out.keys));
    }
    log.flush();
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: stream_replay regis trace placement library output_dir");
        int count, n;
        CU(cudaGetDeviceCount(&count));
        require(count == width && bool(cin >> n) && n > 0, "devices or trials");
        selectGpu(0);
        vector<Trial> trials(n);
        for (int b = 0; b < n; ++b) trials[b].read(b);
        Logs log(argv[5]);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        vector<Sequence> seqs;
        for (string view : {"P1", "P4", "Q1", "Q4"})
            seqs.emplace_back(argv[2], "new" + view + "d90", view[1] - '0', groups);
        Tables tables;
        buildMaps(data, argv[2], groups, tables);
        auto gold = reference(data, seqs);
        CU(cudaDeviceReset());
        auto bg = loadBackground(argv[3], argv[4], argv[1]);
        require(bg.models == 31, "incomplete background");
        checkTables(bg, seqs, tables, gold, log);
        gold.clear();
        for (const auto &trial : trials) {
            runTrial(trial, bg, seqs, tables, log);
            cout << "completed " << trial.block << " seed " << trial.seed << " mode "
                 << trial.mode << endl;
        }
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
