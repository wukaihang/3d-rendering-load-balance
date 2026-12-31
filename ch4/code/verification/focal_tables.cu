// Per-user table placement for one view of a focal model on four replicas.
// This measures resident table bytes for pair/split/restricted/expanded/full.
#include "range_core.cuh"

namespace {
constexpr int maxUsers = 64;
constexpr int pairs[] = {3, 5, 9, 6, 10, 12};
constexpr size_t fixedBytes = 8ull * N + 4;
const char *layoutName[] = {"pair", "split", "restricted", "expanded", "full"};
enum Layout { Pair, Split, Restricted, Expanded, Full };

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
    Cell *cells = nullptr;
    int rank = 0;
    size_t table_bytes = 0;

    void init(int id, const vector<Cell> &data) {
        rank = id;
        selectGpu(id);
        cells = static_cast<Cell *>(allocateGpu(20ull * data.size()));
        CU(cudaMemcpy(cells, data.data(), 20ull * data.size(), cudaMemcpyHostToDevice));
    }
    void clear(int users) {
        selectGpu(0);
        for (int u = 0; u < users; ++u) {
            if (cache[u].base) CU(cudaFree(cache[u].base));
            cache[u] = {};
        }
        table_bytes = 0;
    }
    void install(int users, Layout layout, const Packed (&maps)[5]) {
        selectGpu(0);
        const Resident *source[5]{};
        table_bytes = 0;
        for (int u = 0; u < users; ++u) {
            bool first = pairs[u % 6] & (1 << rank);
            auto &dst = cache[u];
            if (dst.base) CU(cudaFree(dst.base));
            dst = {};
            if (layout == Pair && !first) continue;
            int k = layout == Pair || layout == Full ? 0 : (layout == Split ? 1 : 3) + !first;
            dst.load(maps[k], source[k]);
            source[k] = &dst;
            table_bytes += dst.bytes;
        }
    }
};

size_t expected_bytes(int users, Layout layout, int rank, const Packed (&maps)[5]) {
    size_t total = 0;
    for (int u = 0; u < users; ++u) {
        bool first = pairs[u % 6] & (1 << rank);
        if (layout == Pair && !first) continue;
        int k = layout == Pair || layout == Full ? 0 : (layout == Split ? 1 : 3) + !first;
        total += maps[k].bytes();
    }
    return total;
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: focal_tables cells.bin trace.csv P1|P4|Q1|Q4 rank out.csv");
        string view = argv[3];
        require(view == "P1" || view == "P4" || view == "Q1" || view == "Q4", "view");
        int rank = stoi(argv[4]);
        require(rank >= 0 && rank < 4, "rank");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require(data.size() == 83769368 && groups.size() >= 4, "expected REGIS geometry");
        ofstream log(argv[5]);
        require(log.good(), "output open");
        log << "view,layout,users,rank,table_bytes,geometry_bytes\n";
        Packed maps[5];
        {
            const Plan plan("sortedH");
            Bench engine(data, 1, &plan);
            Builder builder;
            Sequence seq(argv[2], "new" + view + "d90", view[1] - '0', groups);
            auto c = seq.cams[0];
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
            maps[0].capture(builder, list, e, counts, 0, bins);
            maps[1].capture(builder, list, e, counts, 0, cut);
            maps[2].capture(builder, list, e, counts, cut, bins);
            maps[3].capture(builder, list, e, counts, 0, a);
            maps[4].capture(builder, list, e, counts, b, bins);
            CU(cudaFree(list.pool));
            list.pool = nullptr;
            list.capacity = 0;
            CU(cudaFree(builder.scratch.pool));
            builder.scratch.pool = nullptr;
            builder.scratch.capacity = 0;
        }
        Slot slot;
        slot.init(0, data);
        slot.rank = rank;
        const int counts[] = {4, 8, 16, 24, 32, 40, 48, 56, 64};
        for (int layout = 0; layout < 5; ++layout) {
            for (int users : counts) {
                size_t free_bytes = 0, total_bytes = 0;
                CU(cudaMemGetInfo(&free_bytes, &total_bytes));
                auto needed = expected_bytes(users, Layout(layout), rank, maps);
                if (needed + (256ull << 20) > free_bytes) break;
                slot.install(users, Layout(layout), maps);
                log << view << ',' << layoutName[layout] << ',' << users << ',' << slot.rank
                    << ',' << slot.table_bytes << ',' << 20ull * data.size() << '\n';
                log.flush();
                slot.clear(users);
            }
        }
        log.flush();
        require(log.good(), "output failure");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
