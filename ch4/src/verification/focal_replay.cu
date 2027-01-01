// Time-axis replay of per-user tables for four views of one focal model.
// Four GPU workers share the model geometry; each user owns a private table
// on the cards selected by the layout and pair binding.
#include "range_core.cuh"
#include <array>
#include <condition_variable>
#include <mutex>
#include <sstream>
#include <thread>

namespace {
constexpr int maxUsers = 80;
constexpr int width = 4;
int replaySteps = 60;
int replayRounds = 2;
int replayPhases = 2;
constexpr int segmentFrames = 90;
constexpr int pairs[] = {3, 5, 9, 6, 10, 12};
constexpr size_t fixedBytes = 8ull * N + 4;
const char *layoutName[] = {"pair", "split", "restricted", "expanded", "full"};
enum Layout { Pair, Split, Restricted, Expanded, Full };

int pair_mask(int user, int mode) {
    if (mode == 1) {
        int view = user % 4;
        return view == 0 || view == 3 ? 3 : 12;
    }
    return pairs[user % 6];
}

struct Packed {
    vector<Fragment> entries;
    vector<unsigned> offsets, low;
    int left = 0, right = 0;

    size_t bytes() const { return fixedBytes + entries.size() * sizeof(Fragment); }
    void capture(Builder &b, const Lists &src, Edges e, const Costs &costs, int l, int r) {
        left = l;
        right = r;
        auto n = costs.at(l, r);
        Table t = b.build(src, e, l, r, n);
        entries.resize(n);
        offsets.resize(N + 1);
        low.resize(N);
        if (n) CU(cudaMemcpy(entries.data(), t.pool, 16ull * n, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(offsets.data(), t.offset, 4ull * (N + 1), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(low.data(), t.low, 4ull * N, cudaMemcpyDeviceToHost));
    }
    Table upload(void *ptr) const {
        auto *pool = static_cast<Fragment *>(ptr);
        auto *prefix = reinterpret_cast<unsigned *>(pool + entries.size());
        auto *minimum = prefix + N + 1;
        if (!entries.empty())
            CU(cudaMemcpy(pool, entries.data(), 16ull * entries.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(prefix, offsets.data(), 4ull * offsets.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(minimum, low.data(), 4ull * low.size(), cudaMemcpyHostToDevice));
        return {prefix, pool, minimum};
    }
};

struct Resident {
    void *base = nullptr;
    Table table{};
    size_t bytes = 0;
    int left = 0, right = 0;
    void load(const Packed &h, const Resident *same) {
        bytes = h.bytes();
        left = h.left;
        right = h.right;
        base = allocateGpu(bytes);
        if (!same) {
            table = h.upload(base);
            return;
        }
        require(same->bytes == bytes, "layout mismatch");
        CU(cudaMemcpy(base, same->base, bytes, cudaMemcpyDeviceToDevice));
        auto *pool = static_cast<Fragment *>(base);
        auto *prefix = reinterpret_cast<unsigned *>(pool + h.entries.size());
        table = {prefix, pool, prefix + N + 1};
    }
};

struct Slot {
    Resident cache[maxUsers];
    Image out{};
    Cell *cells = nullptr;
    int rank = 0, users = 0;
    size_t table_bytes = 0;

    void init(int id, const vector<Cell> &data, int n) {
        rank = id;
        users = n;
        selectGpu(id);
        cells = static_cast<Cell *>(allocateGpu(20ull * data.size()));
        CU(cudaMemcpy(cells, data.data(), 20ull * data.size(), cudaMemcpyHostToDevice));
        out = imageAt(allocateGpu(12ull * N), 0, N);
    }
    void initFrom(int id, Cell *data, int n) {
        rank = id;
        users = n;
        selectGpu(id);
        cells = data;
        out = imageAt(allocateGpu(12ull * N), 0, N);
    }
    void install(Layout layout, const Packed (&maps)[4][5], int mode) {
        selectGpu(rank);
        const Resident *source[4][5]{};
        table_bytes = 0;
        for (int u = 0; u < users; ++u) {
            int view = u % 4;
            bool first = pair_mask(u, mode) & (1 << rank);
            auto &dst = cache[u];
            if (dst.base) CU(cudaFree(dst.base));
            dst = {};
            if (layout == Pair && !first) continue;
            int k = layout == Pair || layout == Full ? 0 : (layout == Split ? 1 : 3) + !first;
            dst.load(maps[view][k], source[view][k]);
            source[view][k] = &dst;
            table_bytes += dst.bytes;
        }
    }
    void clear() {
        selectGpu(rank);
        for (int u = 0; u < users; ++u) {
            if (cache[u].base) CU(cudaFree(cache[u].base));
            cache[u] = {};
        }
        table_bytes = 0;
    }
};

size_t expected_bytes(int users, Layout layout, int rank, const Packed (&maps)[4][5],
                      int mode) {
    size_t total = 0;
    for (int u = 0; u < users; ++u) {
        bool first = pair_mask(u, mode) & (1 << rank);
        if (layout == Pair && !first) continue;
        int k = layout == Pair || layout == Full ? 0 : (layout == Split ? 1 : 3) + !first;
        total += maps[u % 4][k].bytes();
    }
    return total;
}

struct Background {
    vector<Cell *> regis = vector<Cell *>(width, nullptr);
    array<size_t, width> bytes{};
    int models = 0;
};

Background loadBackground(const string &placement, const string &library,
                          const string &regisPath) {
    ifstream in(placement);
    require(in.good(), "placement open");
    string line;
    getline(in, line);
    Background bg;
    while (getline(in, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        string user, model, first, second;
        getline(ss, user, ',');
        getline(ss, model, ',');
        getline(ss, first, ',');
        getline(ss, second, ',');
        require(!model.empty() && !first.empty() && !second.empty(), "placement row");
        string path = model == "REGIS" ? regisPath
                     : model == "DGM" ? string("/tmp/ch3/dgm/cells.bin")
                                      : library + "/" + model + ".bin";
        vector<int> groups;
        auto data = loadCells(path, groups);
        vector<int> cards = model == "REGIS" ? vector<int>{0, 1, 2, 3}
                                             : vector<int>{stoi(first), stoi(second)};
        for (int card : cards) {
            selectGpu(card);
            auto *ptr = static_cast<Cell *>(allocateGpu(20ull * data.size()));
            CU(cudaMemcpy(ptr, data.data(), 20ull * data.size(), cudaMemcpyHostToDevice));
            bg.bytes[card] += 20ull * data.size();
            if (model == "REGIS") bg.regis[card] = ptr;
        }
        ++bg.models;
    }
    for (int card = 0; card < width; ++card)
        require(bg.regis[card] != nullptr, "REGIS background missing");
    return bg;
}

struct Work {
    int user, frame, view, rank, pos, choices;
    double start, end;
};

struct Batch {
    mutex lock;
    condition_variable wake, done;
    int pending = 0, sequence = 0, users = 0;
    bool stop = false;
    array<Work, maxUsers> items;
    array<array<int, maxUsers>, width> ids;
    array<int, width> count;
    Clock::time_point release;
    const vector<Sequence> *seqs = nullptr;

    void worker(Slot &s) {
        selectGpu(s.rank);
        int last = 0;
        while (true) {
            unique_lock<mutex> guard(lock);
            wake.wait(guard, [&] { return stop || last != sequence; });
            if (stop) return;
            last = sequence;
            guard.unlock();
            for (int j = 0; j < count[s.rank]; ++j) {
                auto &job = items[ids[s.rank][j]];
                auto &seq = (*seqs)[job.view];
                job.start = elapsed(release);
                query(seq.cams[job.frame], s.cache[job.user].table, s.out, s.cells);
                CU(cudaGetLastError());
                CU(cudaDeviceSynchronize());
                job.end = elapsed(release);
            }
            guard.lock();
            if (!--pending) done.notify_one();
        }
    }
    void submit() {
        unique_lock<mutex> guard(lock);
        pending = width;
        ++sequence;
        wake.notify_all();
        done.wait(guard, [&] { return pending == 0; });
    }
    void close() {
        lock_guard<mutex> guard(lock);
        stop = true;
        wake.notify_all();
    }
};

void assignWork(Batch &batch, Slot *slots, const vector<Sequence> &seqs,
                const vector<Edges> &edges, const vector<int> &cuts, Layout layout,
                int mode, bool staggered, int tick) {
    batch.count.fill(0);
    for (int j = 0; j < batch.users; ++j) {
        int u = (tick + j) % batch.users;
        int view = u % 4;
        int frame = (tick + (staggered ? u * replaySteps / batch.users : 0)) % replaySteps;
        int camera = frame % segmentFrames;
        int idx = edges[view].bin<false>(seqs[view].cams[camera].d);
        int best = -1, available = 0;
        for (int k = 0; k < width; ++k) {
            int g = (tick + j + k) % width;
            const auto &s = slots[g].cache[u];
            if (!s.base || idx < s.left || idx >= s.right) continue;
            if (layout == Restricted && bool(pair_mask(u, mode) & (1 << g)) != (idx < cuts[view]))
                continue;
            ++available;
            if (best < 0 || batch.count[g] < batch.count[best]) best = g;
        }
        require(available == 2 || available == 4, "incomplete assignment");
        int pos = batch.count[best]++;
        batch.items[u] = {u, camera, view, best, pos, available, 0, 0};
        batch.ids[best][pos] = u;
    }
}

void play(Batch &batch, Slot *slots, const vector<Sequence> &seqs, const vector<Edges> &edges,
          const vector<int> &cuts, Layout layout, int mode, bool staggered, int rep,
          ofstream &log, ofstream &frames) {
    auto base = Clock::now();
    for (int tick = 0; tick < replaySteps; ++tick) {
        auto release = base + chrono::nanoseconds(tick * 1000000000LL / 60);
        this_thread::sleep_until(release);
        batch.release = release;
        assignWork(batch, slots, seqs, edges, cuts, layout, mode, staggered, tick);
        batch.submit();
        double latest = 0, sum = 0, service = 0;
        int all = 0, late = 0;
        for (int u = 0; u < batch.users; ++u) {
            auto &job = batch.items[u];
            latest = max(latest, job.end);
            sum += job.end;
            service += job.end - job.start;
            late += job.end > 1000.0 / 60;
            all += job.choices == 4;
            frames << rep << ',' << layoutName[layout] << ',' << staggered << ',' << tick << ','
                   << u << ',' << job.view << ',' << job.frame << ',' << job.start << ','
                   << job.end << ',' << (job.end > 1000.0 / 60) << '\n';
        }
        log << rep << ',' << layoutName[layout] << ',' << staggered << ',' << tick;
        for (int g = 0; g < width; ++g) log << ',' << batch.count[g];
        log << ',' << all << ',' << latest << ',' << sum << ',' << service << ',' << late << '\n';
    }
}

void experiment(const vector<Cell> &data, vector<Sequence> &seqs, int users, ofstream &log,
                ofstream &mem, ofstream &frames, const string &placement, const string &library,
                const string &regisPath, ofstream &bglog) {
    const Plan plan("sortedH");
    Bench engine(data, 1, &plan);
    Builder builder;
    Packed maps[4][5];
    for (int v = 0; v < 4; ++v) {
        auto c = seqs[v].cams[0];
        auto e = grid(c);
        engine.frame(c, plan, true, true);
        require(!engine.row.fallback && engine.row.moved, "source table");
        auto &list = engine.lists[0];
        auto counts = Costs(builder.profile(list, e));
        int cut = counts.cut();
        auto cap = (115 * (fixedBytes + 16ull * max(counts.at(0, cut), counts.at(cut, bins))) + 99) / 100;
        int a = cut, b = cut;
        while (a < bins && fixedBytes + 16ull * counts.at(0, a + 1) <= cap) ++a;
        while (b > 0 && fixedBytes + 16ull * counts.at(b - 1, bins) <= cap) --b;
        builder.scratch.reserve(nullptr, counts.at(0, bins));
        maps[v][0].capture(builder, list, e, counts, 0, bins);
        maps[v][1].capture(builder, list, e, counts, 0, cut);
        maps[v][2].capture(builder, list, e, counts, cut, bins);
        maps[v][3].capture(builder, list, e, counts, 0, a);
        maps[v][4].capture(builder, list, e, counts, b, bins);
        CU(cudaFree(list.pool));
        list.pool = nullptr;
        list.capacity = 0;
    }
    CU(cudaFree(builder.scratch.pool));
    builder.scratch.pool = nullptr;
    builder.scratch.capacity = 0;
    CU(cudaFree(engine.gpu[0].cells));
    engine.gpu[0].cells = nullptr;
    if (engine.gpu[0].image.keys) {
        CU(cudaFree(engine.gpu[0].image.keys));
        engine.gpu[0].image = {};
    }
    if (engine.snapshot.keys) {
        CU(cudaFree(engine.snapshot.keys));
        engine.snapshot = {};
    }
    vector<Edges> edges(4);
    vector<int> cuts(4);
    for (int v = 0; v < 4; ++v) {
        edges[v] = grid(seqs[v].cams[0]);
        cuts[v] = maps[v][1].right;
    }
    Slot slots[width];
    Background bg;
    if (!placement.empty()) bg = loadBackground(placement, library, regisPath);
    bglog << "card,background_bytes,models\n";
    for (int i = 0; i < width; ++i) bglog << i << ',' << bg.bytes[i] << ',' << bg.models << '\n';
    for (int i = 0; i < width; ++i) {
        if (bg.models) slots[i].initFrom(i, bg.regis[i], users);
        else slots[i].init(i, data, users);
    }
    Batch batch;
    batch.users = users;
    batch.seqs = &seqs;
    vector<thread> threads;
    auto join = [&] {
        batch.close();
        for (auto &t : threads) t.join();
    };
    try {
        for (auto &s : slots) threads.emplace_back([&batch, &s] { batch.worker(s); });
        log << "round,layout,staggered,tick,n0,n1,n2,n3,choices4,last_ms,sum_ms,service_ms,late\n"
            << fixed << setprecision(6);
        mem << "round,layout,users,skip,bytes0,bytes1,bytes2,bytes3\n";
        for (int rep = 0; rep < replayRounds; ++rep) {
            for (int j = 0; j < 5; ++j) {
                if (getenv("FOCAL_ONLY_PAIR") && j != Pair) continue;
                auto layout = Layout(j);
                for (auto &slot : slots) slot.clear();
                bool skip = false;
                size_t reserve = 256ull << 20;
                if (getenv("FOCAL_GUARD_RESERVE"))
                    reserve = stoull(getenv("FOCAL_GUARD_RESERVE"));
                for (int i = 0; i < width; ++i) {
                    selectGpu(i);
                    size_t free_bytes = 0, total_bytes = 0;
                    CU(cudaMemGetInfo(&free_bytes, &total_bytes));
                    auto expected = expected_bytes(users, layout, i, maps, 1);
                    if (getenv("FOCAL_GUARD_DEBUG"))
                        cerr << "guard users=" << users << " layout=" << layoutName[layout]
                             << " rank=" << i << " expected=" << expected
                             << " free=" << free_bytes << " total=" << total_bytes << '\n';
                    if (expected + reserve > free_bytes)
                        skip = true;
                }
                selectGpu(0);
                mem << rep << ',' << layoutName[layout] << ',' << users << ',' << (skip ? 1 : 0);
                if (skip) {
                    mem << ",0,0,0,0\n";
                    mem.flush();
                    continue;
                }
                for (auto &slot : slots) slot.install(layout, maps, 1);
                for (auto &slot : slots) mem << ',' << slot.table_bytes;
                mem << '\n';
                for (int k = 0; k < replayPhases; ++k) {
                    bool staggered = (rep + j + k) % 2;
                    play(batch, slots, seqs, edges, cuts, layout, 1, staggered, rep, log, frames);
                }
                log.flush();
                mem.flush();
                frames.flush();
                require(log.good() && mem.good() && frames.good(), "output failure");
            }
        }
        join();
    } catch (...) {
        join();
        throw;
    }
}
}  // namespace

#ifndef FOCAL_REPLAY_LIBRARY
int main(int argc, char **argv) {
    try {
        require(argc == 5 || argc == 7,
                "usage: focal_replay cells.bin trace.csv users out.csv [placement library]");
        int users = stoi(argv[3]);
        require(users >= 4 && users <= maxUsers, "user count");
        if (getenv("FOCAL_STEPS")) replaySteps = stoi(getenv("FOCAL_STEPS"));
        if (getenv("FOCAL_ROUNDS")) replayRounds = stoi(getenv("FOCAL_ROUNDS"));
        if (getenv("FOCAL_PHASES")) replayPhases = stoi(getenv("FOCAL_PHASES"));
        require(replaySteps > 0 && replayRounds > 0 && replayPhases > 0, "replay settings");
        string placement = argc == 7 ? argv[5] : "";
        string library = argc == 7 ? argv[6] : "";
        int count;
        CU(cudaGetDeviceCount(&count));
        require(count == width, "expected four devices");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require(data.size() == 83769368 && groups.size() >= 4, "expected REGIS geometry");
        vector<Sequence> seqs;
        seqs.reserve(4);
        const char *views[] = {"P1", "P4", "Q1", "Q4"};
        for (auto view : views)
            seqs.emplace_back(argv[2], string("new") + view + "d90", view[1] - '0', groups);
        ofstream log(argv[4]), mem(string(argv[4]) + ".memory"), frames(string(argv[4]) + ".frames"),
            bglog(string(argv[4]) + ".background");
        experiment(data, seqs, users, log, mem, frames, placement, library, argv[1], bglog);
        cout << "users " << users << " checked replay completed" << endl;
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
#endif
