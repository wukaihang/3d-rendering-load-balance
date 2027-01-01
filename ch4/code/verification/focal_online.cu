// Online arrival/departure replay for the focal model with per-card quotas.
// Pair layout only: each active session owns one full-view table on two cards.
// The 31-model background is loaded and sessions render through the same
// per-card tables used by focal_replay.cu.
#include "range_core.cuh"
#include <array>
#include <condition_variable>
#include <mutex>
#include <sstream>
#include <thread>

namespace {
constexpr int maxUsers = 8000;
constexpr int maxPool = 32;
constexpr int width = 4;
int runTicks = 100;
int runArrivalTicks = 60;
int runLifetime = 40;
int runArrivals = 2;
bool randomViews = false;
int activeCap = 0;
bool poolMode = false;
bool writeFrames = true;
constexpr int segmentFrames = 90;
constexpr size_t fixedBytes = 8ull * N + 4;
constexpr int pairMask[] = {3, 12, 12, 3};  // view: P1/P4/Q1/Q4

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
        CU(cudaMemcpy(entries.data(), t.pool, 16ull * n, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(offsets.data(), t.offset, 4ull * (N + 1), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(low.data(), t.low, 4ull * N, cudaMemcpyDeviceToHost));
    }
    Table upload(void *ptr) const {
        auto *pool = static_cast<Fragment *>(ptr);
        auto *prefix = reinterpret_cast<unsigned *>(pool + entries.size());
        auto *minimum = prefix + N + 1;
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
    void load(const Packed &h, const Resident *same) {
        bytes = h.bytes();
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

struct Slot {
    Resident cache[maxUsers];
    Resident warm[4];
    Resident pool[4][maxPool];
    bool poolFree[4][maxPool]{};
    int slotOf[maxUsers];
    int poolSlots = 0;
    bool pooled = false;
    int viewOf[maxUsers];
    Image out{};
    Cell *cells = nullptr;
    int rank = 0;
    size_t used = 0, limit = 0;

    void init(int id, Cell *data) {
        rank = id;
        selectGpu(id);
        cells = data;
        out = imageAt(allocateGpu(12ull * N), 0, N);
        for (int u = 0; u < maxUsers; ++u) {
            viewOf[u] = -1;
            slotOf[u] = -1;
        }
        used = 0;
    }
    bool covers(int view) const { return pairMask[view] & (1 << rank); }
    void warmup(const Packed (&maps)[4][5]) {
        for (int view = 0; view < 4; ++view) {
            if (!covers(view)) continue;
            selectGpu(rank);
            warm[view].load(maps[view][0], nullptr);
            used += warm[view].bytes;
        }
    }
    void initPool(const Packed (&maps)[4][5], int perView) {
        pooled = true;
        poolSlots = perView;
        for (int view = 0; view < 4; ++view) {
            if (!covers(view)) continue;
            selectGpu(rank);
            for (int i = 0; i < perView; ++i) {
                const Resident *same = i ? &pool[view][0] : nullptr;
                pool[view][i].load(maps[view][0], same);
                poolFree[view][i] = true;
                used += pool[view][i].bytes;
            }
        }
    }
    bool hasFreeSlot(int view) const {
        if (!pooled) return false;
        for (int i = 0; i < poolSlots; ++i)
            if (poolFree[view][i]) return true;
        return false;
    }
    void admitPooled(int u, int view) {
        for (int i = 0; i < poolSlots; ++i)
            if (poolFree[view][i]) {
                poolFree[view][i] = false;
                slotOf[u] = i;
                viewOf[u] = view;
                return;
            }
        require(false, "pool exhausted");
    }
    Table tableFor(int u) const {
        if (pooled && slotOf[u] >= 0) return pool[viewOf[u]][slotOf[u]].table;
        return cache[u].table;
    }
    bool hasTable(int u) const {
        if (pooled) return slotOf[u] >= 0 && covers(viewOf[u]);
        return cache[u].base != nullptr;
    }
    void admit(int u, int view, const Packed (&maps)[4][5]) {
        if (!covers(view)) return;
        selectGpu(rank);
        const Resident *same = warm[view].base ? &warm[view] : nullptr;
        if (!same)
            for (int other = 0; other < maxUsers; ++other) {
                if (other == u || viewOf[other] != view || !cache[other].base) continue;
                if (cache[other].bytes == maps[view][0].bytes()) {
                    same = &cache[other];
                    break;
                }
            }
        auto &dst = cache[u];
        require(dst.base == nullptr, "user table not free");
        dst.load(maps[view][0], same);
        used += dst.bytes;
        viewOf[u] = view;
    }
    void release(int u) {
        if (pooled && slotOf[u] >= 0) {
            poolFree[viewOf[u]][slotOf[u]] = true;
            slotOf[u] = -1;
            viewOf[u] = -1;
            return;
        }
        if (cache[u].base) {
            selectGpu(rank);
            CU(cudaFree(cache[u].base));
            used -= cache[u].bytes;
            cache[u] = {};
        }
        viewOf[u] = -1;
    }
};

struct Session {
    int view = 0;
    int departure = 0;
    bool active = false;
};

struct Work {
    int user, frame, view, rank, pos, choices;
    double start, end;
};

struct Batch {
    mutex lock;
    condition_variable wake, done;
    int pending = 0, sequence = 0;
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
                query(seq.cams[job.frame], s.tableFor(job.user), s.out, s.cells);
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

void run(const vector<Sequence> &seqs, Slot *slots, const Packed (&maps)[4][5], int quotaGb,
         int seed, ofstream &frames, ofstream &summary, ofstream &tickLog) {
    size_t quota = 1000000000ull * quotaGb;
    for (int card = 0; card < width; ++card) {
        selectGpu(card);
        size_t free_bytes = 0, total_bytes = 0;
        CU(cudaMemGetInfo(&free_bytes, &total_bytes));
        size_t total = free_bytes + slots[card].used;
        size_t totalCap = total > (256ull << 20) ? total - (256ull << 20) : 0;
        slots[card].limit = quota < totalCap ? quota : totalCap;
    }
    array<Session, maxUsers> sessions{};
    Batch batch;
    batch.seqs = &seqs;
    vector<thread> threads;
    auto join = [&] {
        batch.close();
        for (auto &t : threads) t.join();
    };
    int admitted = 0, rejected = 0, activePeak = 0, activeCount = 0, nextId = 0, nextView = 0;
    unsigned long long rng = 0x9e3779b97f4a7c15ull ^
                             (static_cast<unsigned long long>(seed) * 0xbf58476d1ce4e5b9ull);
    auto nextRandom = [&] {
        unsigned long long z = (rng += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    long long totalFrames = 0, lateFrames = 0;
    array<int, maxUsers> userFrames{}, userLate{}, lastRun{}, maxRun{};
    vector<double> ends;
    try {
        for (int i = 0; i < width; ++i)
            threads.emplace_back([&batch, &slots, i] { batch.worker(slots[i]); });
        auto base = Clock::now();
        for (int tick = 0; tick < runTicks; ++tick) {
            for (int id = 0; id < maxUsers; ++id) {
                if (sessions[id].active && sessions[id].departure == tick) {
                    for (int card = 0; card < width; ++card) slots[card].release(id);
                    sessions[id].active = false;
                    --activeCount;
                }
            }
            if (tick < runArrivalTicks) {
                for (int a = 0; a < runArrivals; ++a) {
                    if (nextId >= maxUsers) { ++rejected; continue; }
                    int view = randomViews ? int(nextRandom() % 4) : (nextView % 4);
                    ++nextView;
                    int id = nextId++;
                    // Rejected arrivals also consume their ID and view in the common trace.
                    if (activeCap > 0 && activeCount >= activeCap) { ++rejected; continue; }
                    size_t need = maps[view][0].bytes();
                    bool fits = true;
                    if (poolMode) {
                        for (int card = 0; card < width; ++card) {
                            if (!(pairMask[view] & (1 << card))) continue;
                            if (!slots[card].hasFreeSlot(view)) fits = false;
                        }
                    } else {
                        for (int card = 0; card < width; ++card) {
                            if (!(pairMask[view] & (1 << card))) continue;
                            if (slots[card].used + need > slots[card].limit) fits = false;
                        }
                    }
                    if (!fits) {
                        ++rejected;
                        continue;
                    }
                    for (int card = 0; card < width; ++card) {
                        if (!(pairMask[view] & (1 << card))) continue;
                        if (poolMode) slots[card].admitPooled(id, view);
                        else slots[card].admit(id, view, maps);
                    }
                    sessions[id] = {view, tick + runLifetime, true};
                    ++admitted;
                    ++activeCount;
                }
            }
            vector<int> active;
            for (int id = 0; id < maxUsers; ++id)
                if (sessions[id].active) active.push_back(id);
            activePeak = max(activePeak, int(active.size()));
            auto release = base + chrono::nanoseconds(tick * 1000000000LL / 60);
            if (active.empty()) {
                tickLog << seed << ',' << quotaGb << ',' << tick << ",0,0,0,0,0\n";
                continue;
            }
            batch.release = release;
            batch.count.fill(0);
            for (size_t j = 0; j < active.size(); ++j) {
                int u = active[(tick + j) % active.size()];
                int view = sessions[u].view;
                int best = -1, available = 0;
                for (int k = 0; k < width; ++k) {
                    int g = (int(j) + k) % width;
                    if (!(pairMask[view] & (1 << g))) continue;
                    if (!slots[g].hasTable(u)) continue;
                    ++available;
                    if (best < 0 || batch.count[g] < batch.count[best]) best = g;
                }
                require(available == 2, "incomplete pair assignment");
                int pos = batch.count[best]++;
                batch.items[u] = {u, tick % segmentFrames, view, best, pos, available, 0, 0};
                batch.ids[best][pos] = u;
            }
            if (!active.empty()) this_thread::sleep_until(release);
            batch.submit();
            double latest = 0, sum = 0, service = 0;
            int late = 0;
            for (int u : active) {
                auto &job = batch.items[u];
                latest = max(latest, job.end);
                sum += job.end;
                service += job.end - job.start;
                bool isLate = job.end > 1000.0 / 60;
                ++userFrames[u];
                ++totalFrames;
                if (isLate) {
                    ++late;
                    ++lateFrames;
                    ++userLate[u];
                    lastRun[u]++;
                    maxRun[u] = max(maxRun[u], lastRun[u]);
                } else {
                    lastRun[u] = 0;
                }
                ends.push_back(job.end);
                if (writeFrames)
                    frames << seed << ',' << quotaGb << ',' << tick << ',' << u << ',' << job.view
                           << ',' << job.frame << ',' << job.start << ',' << job.end << ','
                           << (isLate ? 1 : 0) << '\n';
            }
            tickLog << seed << ',' << quotaGb << ',' << tick << ',' << active.size() << ',' << latest << ','
                    << sum << ',' << service << ',' << late << '\n';
        }
        join();
    } catch (...) {
        join();
        throw;
    }
    int usersLate = 0, worst = 0, maxConsecutive = 0, overOnePct = 0;
    for (int u = 0; u < maxUsers; ++u) {
        if (userLate[u]) ++usersLate;
        worst = max(worst, userLate[u]);
        maxConsecutive = max(maxConsecutive, maxRun[u]);
        if (userFrames[u] && double(userLate[u]) > .01 * userFrames[u]) ++overOnePct;
    }
    sort(ends.begin(), ends.end());
    double p95 = ends.empty() ? 0 : ends[size_t(ends.size() * .95)];
    double p99 = ends.empty() ? 0 : ends[size_t(ends.size() * .99)];
    summary << seed << ',' << quotaGb << ',' << activeCap;
    for (int c = 0; c < width; ++c) summary << ',' << slots[c].limit;
    summary << ',' << admitted << ',' << rejected << ',' << activePeak << ',' << totalFrames
            << ',' << lateFrames << ',' << usersLate << ',' << overOnePct << ',' << worst
            << ',' << maxConsecutive << ',' << p95 << ',' << p99
            << ',' << (ends.empty() ? 0 : ends.back()) << '\n';
    for (int u = 0; u < maxUsers; ++u)
        if (sessions[u].active) {
            for (int card = 0; card < width; ++card) slots[card].release(u);
            sessions[u].active = false;
        }
}

void buildMaps(const vector<Cell> &data, const string &trace, const vector<int> &groups,
               Packed (&maps)[4][5]) {
    const Plan plan("sortedH");
    Bench engine(data, 1, &plan);
    Builder builder;
    const char *views[] = {"P1", "P4", "Q1", "Q4"};
    for (int v = 0; v < 4; ++v) {
        Sequence seq(trace, string("new") + views[v] + "d90", views[v][1] - '0', groups);
        auto c = seq.cams[0];
        auto e = grid(c);
        engine.frame(c, plan, true, true);
        require(!engine.row.fallback && engine.row.moved, "source table");
        auto &list = engine.lists[0];
        auto counts = Costs(builder.profile(list, e));
        builder.scratch.reserve(nullptr, counts.at(0, bins));
        maps[v][0].capture(builder, list, e, counts, 0, bins);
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
}
}  // namespace

#ifndef FOCAL_ONLINE_LIBRARY
int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: focal_online cells.bin trace.csv placement library out.csv");
        if (getenv("FOCAL_TICKS")) runTicks = stoi(getenv("FOCAL_TICKS"));
        if (getenv("FOCAL_ARRIVAL_TICKS")) runArrivalTicks = stoi(getenv("FOCAL_ARRIVAL_TICKS"));
        if (getenv("FOCAL_LIFETIME")) runLifetime = stoi(getenv("FOCAL_LIFETIME"));
        if (getenv("FOCAL_ARRIVALS")) runArrivals = stoi(getenv("FOCAL_ARRIVALS"));
        if (getenv("FOCAL_ACTIVE_CAP")) activeCap = stoi(getenv("FOCAL_ACTIVE_CAP"));
        if (getenv("FOCAL_NO_FRAMES")) writeFrames = false;
        int poolSlots = getenv("FOCAL_POOL_SLOTS") ? stoi(getenv("FOCAL_POOL_SLOTS")) : 17;
        require(poolSlots > 0 && poolSlots <= maxPool, "pool slots");
        int seeds = getenv("FOCAL_SEEDS") ? stoi(getenv("FOCAL_SEEDS")) : 1;
        require(seeds >= 1, "seed count");
        randomViews = seeds > 1 || getenv("FOCAL_RANDOM_VIEWS");
        require(runTicks > 0 && runArrivalTicks >= 0 && runLifetime > 0 && runArrivals >= 0,
                "replay settings");
        require(runArrivalTicks * runArrivals <= maxUsers, "session count exceeds capacity");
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
        ofstream summary(argv[5]), frames(string(argv[5]) + ".frames"),
            tickLog(string(argv[5]) + ".ticks");
        require(summary.good() && frames.good() && tickLog.good(), "output open");
        summary << "seed,quota_gb,active_cap";
        for (int c = 0; c < width; ++c) summary << ",limit" << c;
        summary << ",admitted,rejected,active_peak,total_frames,late_frames,users_with_late,"
                   "users_over_1pct,worst_user_late,max_consecutive_late,p95_ms,p99_ms,max_ms\n";
        frames << "seed,quota_gb,tick,user,view,frame,start_ms,end_ms,late\n";
        tickLog << "seed,quota_gb,tick,active,last_ms,sum_ms,service_ms,late\n";
        Packed maps[4][5];
        buildMaps(data, argv[2], groups, maps);
        Background bg = loadBackground(argv[3], argv[4], argv[1]);
        Slot slots[width];
        for (int c = 0; c < width; ++c) slots[c].init(c, bg.regis[c]);
        if (getenv("FOCAL_POOL")) {
            poolMode = true;
            for (int c = 0; c < width; ++c) slots[c].initPool(maps, poolSlots);
        } else if (getenv("FOCAL_WARM")) {
            for (int c = 0; c < width; ++c) slots[c].warmup(maps);
        }
        int onlyQuota = getenv("FOCAL_QUOTA") ? stoi(getenv("FOCAL_QUOTA")) : 0;
        const int quotas[] = {10, 11, 12};
        int loops = onlyQuota > 0 ? 1 : 3;
        for (int qi = 0; qi < loops; ++qi) {
            int quota = onlyQuota > 0 ? onlyQuota : quotas[qi];
            for (int seed = 0; seed < seeds; ++seed) {
                run(seqs, slots, maps, quota, seed, frames, summary, tickLog);
                summary.flush();
                frames.flush();
                tickLog.flush();
            }
        }
        summary.flush();
        frames.flush();
        tickLog.flush();
        require(summary.good() && frames.good() && tickLog.good(), "output failure");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
#endif
