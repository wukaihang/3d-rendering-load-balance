// Four real queues at 60 Hz. All users have private tables and output images.
// Setup is outside the resident replay and has its own byte accounting.
#include "range_core.cuh"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace {
constexpr int clients = 24, steps = 60, rounds = 5;
constexpr int pairs[] = {3, 5, 9, 6, 10, 12};  // all 2-of-4 sets
constexpr int width = 4;
constexpr size_t fixedBytes = 8ull * N + 4;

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
        CU(cudaMemcpy(minimum, low.data(), 4ull * N, cudaMemcpyHostToDevice));
        return {prefix, pool, minimum};
    }
};

enum Layout { Pair, Split, Restricted, Expanded, Full };
const char *layoutName[] = {"pair", "split", "restricted", "expanded", "full"};
// Copies with the same content still occupy disjoint device memory.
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
    Resident cache[clients];
    Image out[clients];
    Cell *cells;
    unsigned *bad;
    Key *gold;
    size_t bytes;
    int rank;
    void init(int id, const vector<Cell> &data, const vector<Key> &ref) {
        rank = id;
        selectGpu(id);
        cells = static_cast<Cell *>(allocateGpu(20ull * data.size()));
        CU(cudaMemcpy(cells, data.data(), 20ull * data.size(), cudaMemcpyHostToDevice));
        gold = static_cast<Key *>(allocateGpu(12ull * N * steps));
        CU(cudaMemcpy(gold, ref.data(), 12ull * N * steps, cudaMemcpyHostToDevice));
        bad = static_cast<unsigned *>(allocateGpu(4));
        for (auto &img : out) img = imageAt(allocateGpu(12ull * N), 0, N);
    }
    void install(Layout layout, const Packed *maps) {
        selectGpu(rank);
        const Resident *source[5]{};
        bytes = 0;
        CU(cudaMemset(bad, 0, 4));
        for (int u = 0; u < clients; ++u) {
            bool first = pairs[u % 6] & (1 << rank);
            auto &dst = cache[u];
            if (dst.base) CU(cudaFree(dst.base));
            dst = {};
            if (layout == Pair && !first) continue;
            int k = layout == Pair || layout == Full ? 0 : (layout == Split ? 1 : 3) + !first;
            dst.load(maps[k], source[k]);
            source[k] = &dst;
            bytes += dst.bytes;
        }
    }
};

struct Work {
    int user, frame, rank, pos, choices;
    double start, end;
};

struct Batch {
    mutex lock;
    condition_variable wake, done;
    int pending = 0, sequence = 0;
    bool stop = false, verify = false;
    array<Work, clients> items;
    array<array<int, clients>, width> ids;
    array<int, width> count;
    Clock::time_point release;
    void worker(Slot &s, const Sequence &seq) {
        selectGpu(s.rank);
        int last = 0;
        while (true) {
            unique_lock<mutex> guard(lock);
            wake.wait(guard, [&]{ return stop || last != sequence; });
            if (stop) return;
            last = sequence;
            guard.unlock();
            for (int j = 0; j < count[s.rank]; ++j) {
                auto &job = items[ids[s.rank][j]];
                int u = job.user;
                job.start = elapsed(release);
                query(seq.cams[job.frame], s.cache[u].table, s.out[u], s.cells);
                if (verify) {
                    auto ref = imageAt(s.gold + 3ull * N * job.frame / 2, 0, N);
                    comparePixels<<<N/256, 256>>>(ref, s.out[u], s.bad);
                }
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
        done.wait(guard, [&]{ return pending == 0; });
    }
    void close() {
        lock_guard<mutex> guard(lock);
        stop = true;
        wake.notify_all();
    }
};

void play(Batch &batch, Slot *slots, const Sequence &seq, Edges edges, int cut, Layout layout,
          bool staggered, int rep, ofstream &log) {
    auto base = Clock::now();
    bool verify = rep < 0;
    for (int tick = 0; tick < steps; ++tick) {
        auto release = verify ? Clock::now() : base + chrono::nanoseconds(tick * 1000000000LL / 60);
        if (!verify) this_thread::sleep_until(release);
        batch.release = release;
        batch.verify = verify;
        batch.count.fill(0);
        for (int j = 0; j < clients; ++j) {
            int u = (tick + j) % clients;
            int frame = (tick + (staggered ? u * steps / clients : 0)) % steps;
            int idx = edges.bin<false>(seq.cams[frame].d);
            int best = -1, available = 0;
            for (int k = 0; k < width; ++k) {
                int g = (tick + j + k) % width;
                const auto &s = slots[g].cache[u];
                if (!s.base || idx < s.left || idx >= s.right) continue;
                if (layout == Restricted && bool(pairs[u % 6] & (1 << g)) != (idx < cut)) continue;
                ++available;
                if (best < 0 || batch.count[g] < batch.count[best]) best = g;
            }
            require(available == 2 || available == 4, "incomplete assignment");
            int pos = batch.count[best]++;
            batch.items[u] = {u, frame, best, pos, available, 0, 0};
            batch.ids[best][pos] = u;
        }
        batch.submit();
        if (verify) continue;
        double latest = 0, sum = 0, service = 0;
        int all = 0, late = 0;
        for (auto &job : batch.items) {
            latest = max(latest, job.end);
            sum += job.end;
            service += job.end - job.start;
            late += job.end > 1000.0 / 60;
            all += job.choices == 4;
        }
        log << rep << ',' << layoutName[layout] << ',' << staggered << ',' << tick;
        for (int g = 0; g < width; ++g) log << ',' << batch.count[g];
        log << ',' << all << ',' << latest << ',' << sum << ',' << service << ',' << late << '\n';
    }
    if (verify) {
        for (int g = 0; g < width; ++g) {
            selectGpu(g);
            unsigned bad;
            CU(cudaMemcpy(&bad, slots[g].bad, 4, cudaMemcpyDeviceToHost));
            require(!bad, "resident output mismatch");
            CU(cudaMemset(slots[g].bad, 0, 4));
        }
    }
}

void experiment(const vector<Cell> &data, Sequence &seq, ofstream &log, ofstream &mem) {
    const Plan plan("sortedH");
    Bench engine(data, 1, &plan);
    Builder builder;
    Camera c = seq.cams[0];
    auto e = grid(c);
    auto &list = engine.lists[0];
    engine.frame(c, plan, true, true);
    Costs costs(builder.profile(list, e));
    auto cut = costs.cut();
    auto cap = (115 * (fixedBytes + 16ull * max(costs.at(0, cut), costs.at(cut, bins))) + 99) / 100;
    int a = cut, b = cut;
    while (a < bins && fixedBytes + 16ull * costs.at(0, a + 1) <= cap) ++a;
    while (b > 0 && fixedBytes + 16ull * costs.at(b - 1, bins) <= cap) --b;
    Packed maps[5];
    builder.scratch.reserve(nullptr, costs.at(0, bins));
    maps[0].capture(builder, list, e, costs, 0, bins);
    maps[1].capture(builder, list, e, costs, 0, cut);
    maps[2].capture(builder, list, e, costs, cut, bins);
    maps[3].capture(builder, list, e, costs, 0, a);
    maps[4].capture(builder, list, e, costs, b, bins);
    CU(cudaFree(list.pool));
    CU(cudaFree(builder.scratch.pool));
    vector<Key> gold(3ull * N * steps / 2);
    engine.useBoxes = false;
    for (int i = 0; i < steps; ++i) {
        require(sameViewCert(c, seq.cams[i]), "view changed");
        Image img = engine.draw(seq.cams[i], 1, 0, true, true);
        CU(cudaMemcpy(gold.data() + 3ull * N * i / 2, img.keys, 12ull * N, cudaMemcpyDeviceToHost));
    }
    Slot slots[width];
    for (int i = 0; i < width; ++i) slots[i].init(i, data, gold);
    Batch batch;
    vector<thread> threads;
    auto join = [&]{
        batch.close();
        for (auto &t : threads) t.join();
    };
    try {
        for (auto &s : slots) threads.emplace_back([&batch, &seq, &s]{ batch.worker(s, seq); });
        log << "round,layout,staggered,tick,n0,n1,n2,n3,choices4,last_ms,sum_ms,service_ms,late\n"
            << fixed << setprecision(6);
        mem << "round,layout,cut,lo,hi,cap,bytes0,bytes1,bytes2,bytes3\n";
        for (int rep = 0; rep < rounds; ++rep) {
            for (int j = 0; j < 5; ++j) {
                auto layout = Layout((j + rep) % 5);
                mem << rep << ',' << layoutName[layout] << ',' << cut << ',' << b << ',' << a << ',' << cap;
                for (auto &slot : slots) {
                    slot.install(layout, maps);
                    mem << ',' << slot.bytes;
                }
                mem << endl;
                for (int k = 0; k < 2; ++k) {
                    bool staggered = (rep + j + k) % 2;
                    play(batch, slots, seq, e, cut, layout, staggered, -1, log);
                    play(batch, slots, seq, e, cut, layout, staggered, rep, log);
                }
                log.flush();
                require(log.good() && mem.good(), "output failure");
            }
        }
        join();
    } catch (...) {
        join();
        throw;
    }
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 5, "usage: resident cells.bin trace.csv P4|Q4 out.csv");
        string view = argv[3];
        require(view == "P4" || view == "Q4", "4x required");
        int count;
        CU(cudaGetDeviceCount(&count));
        require(count == width, "expected four devices");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require((data.size() == 83769368 || data.size() == 63640230) && groups.size() >= 4,
                "expected REGIS or G_08_01 geometry");
        ofstream log(argv[4]), mem(string(argv[4]) + ".memory");
        Sequence seq(argv[2], "new" + view + "d90", 4, groups);
        experiment(data, seq, log, mem);
        cout << view << " checked " << steps * clients * 5 * rounds * 2
             << " outputs, mismatched pixels 0" << endl;
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
