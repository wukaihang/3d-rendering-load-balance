// Per-user table placement for four views of one focal model on four replicas.
// Users cycle through P1/P4/Q1/Q4 and the six 2-of-4 card pairs.  One process
// measures one card; run it four times, once per rank.
#include "range_core.cuh"
#include <array>

namespace {
constexpr int maxUsers = 80;
constexpr int pairs[] = {3, 5, 9, 6, 10, 12};
constexpr size_t fixedBytes = 8ull * N + 4;
const char *layoutName[] = {"pair", "split", "restricted", "expanded", "full"};
enum Layout { Pair, Split, Restricted, Expanded, Full };

int pair_mask(int user, int mode) {
    if (mode == 1) {
        int view = user % 4;
        return view == 0 || view == 3 ? 3 : 12;  // {0,1} or {2,3}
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
    void install(int users, Layout layout, const Packed (&maps)[4][5], int mode) {
        selectGpu(0);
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
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 5 || argc == 6,
                "usage: focal_mixed cells.bin trace.csv rank out.csv [pair_mode]");
        int rank = stoi(argv[3]);
        require(rank >= 0 && rank < 4, "rank");
        int mode = argc == 6 ? stoi(argv[5]) : 0;
        require(mode == 0 || mode == 1, "pair mode");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require(data.size() == 83769368 && groups.size() >= 4, "expected REGIS geometry");
        ofstream log(argv[4]);
        require(log.good(), "output open");
        log << "view,layout,users,rank,table_bytes,geometry_bytes,checked,errors\n";
        Packed maps[4][5];
        const Plan plan("sortedH");
        Bench engine(data, 1, &plan);
        Builder builder;
        const char *views[] = {"P1", "P4", "Q1", "Q4"};
        vector<Sequence> seqs;
        seqs.reserve(4);
        for (int v = 0; v < 4; ++v) {
            seqs.emplace_back(argv[2], string("new") + views[v] + "d90", views[v][1] - '0', groups);
            auto &seq = seqs.back();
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
        vector<Edges> edges(4);
        vector<array<int, 2>> check_frames(4);
        for (int v = 0; v < 4; ++v) {
            edges[v] = grid(seqs[v].cams[0]);
            int cut = maps[v][1].right;
            int left = -1, right = -1;
            for (int t = 0; t < 60; ++t) {
                int idx = edges[v].bin<false>(seqs[v].cams[t].d);
                if (idx < cut && left < 0) left = t;
                if (idx >= cut && right < 0) right = t;
            }
            if (left < 0) left = 0;
            if (right < 0) right = left;
            check_frames[v] = {left, right};
        }
        Image refs[4][2];
        engine.useBoxes = false;
        for (int v = 0; v < 4; ++v) {
            for (int k = 0; k < 2; ++k) {
                auto r = engine.draw(seqs[v].cams[check_frames[v][k]], 1, 0, true, true);
                refs[v][k] = imageAt(allocateGpu(12ull * N), 0, N);
                CU(cudaMemcpy(refs[v][k].keys, r.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
        }
        engine.useBoxes = true;
        Slot slot;
        slot.init(0, data);
        slot.rank = rank;
        auto out = imageAt(allocateGpu(12ull * N), 0, N);
        auto *bad = static_cast<unsigned *>(allocateGpu(4));
        const int counts[] = {4, 8, 16, 24, 32, 40, 48, 56, 64};
        for (int layout = 0; layout < 5; ++layout) {
            for (int users : counts) {
                size_t free_bytes = 0, total_bytes = 0;
                CU(cudaMemGetInfo(&free_bytes, &total_bytes));
                auto needed = expected_bytes(users, Layout(layout), rank, maps, mode);
                if (needed + (256ull << 20) > free_bytes) break;
                slot.install(users, Layout(layout), maps, mode);
                int checked = 0, errors = 0;
                if (users == 4 || users == 64) {
                    for (int u = 0; u < users; ++u) {
                        int view = u % 4;
                        for (int k = 0; k < 2; ++k) {
                            auto &cam = seqs[view].cams[check_frames[view][k]];
                            auto &tab = slot.cache[u];
                            if (!tab.base) continue;
                            int idx = edges[view].bin<false>(cam.d);
                            if (idx < tab.left || idx >= tab.right) continue;
                            if (layout == Restricted) {
                                bool first = pair_mask(u, mode) & (1 << rank);
                                int cut = maps[view][1].right;
                                if (first != (idx < cut)) continue;
                            }
                            query(cam, tab.table, out, slot.cells);
                            CU(cudaMemset(bad, 0, 4));
                            comparePixels<<<N / 256, 256>>>(refs[view][k], out, bad);
                            CU(cudaGetLastError());
                            CU(cudaDeviceSynchronize());
                            unsigned b = 0;
                            CU(cudaMemcpy(&b, bad, 4, cudaMemcpyDeviceToHost));
                            ++checked;
                            errors += b ? 1 : 0;
                        }
                    }
                }
                log << "mixed" << ',' << layoutName[layout] << ',' << users << ',' << slot.rank
                    << ',' << slot.table_bytes << ',' << 20ull * data.size() << ',' << checked
                    << ',' << errors << '\n';
                log.flush();
                slot.clear(users);
            }
        }
        if (const char *segEnv = getenv("FOCAL_SEGMENT")) {
            int segUsers = stoi(segEnv);
            require(segUsers > 0 && segUsers <= maxUsers, "segment users");
            slot.install(segUsers, Pair, maps, mode);
            ofstream seg(string(argv[4]) + ".segment");
            require(seg.good(), "segment output");
            seg << "rank,view,users,frames,checks,errors\n";
            engine.useBoxes = false;
            for (int view = 0; view < 4; ++view) {
                if (!(pair_mask(view, mode) & (1 << rank))) continue;
                int users = 0;
                for (int u = 0; u < segUsers; ++u)
                    if (u % 4 == view && slot.cache[u].base) ++users;
                long checks = 0, errors = 0;
                for (int t = 0; t < 90; ++t) {
                    auto &cam = seqs[view].cams[t];
                    auto ref = engine.draw(cam, 1, 0, true, true);
                    CU(cudaMemcpy(refs[view][0].keys, ref.keys, 12ull * N,
                                  cudaMemcpyDeviceToDevice));
                    for (int u = 0; u < segUsers; ++u) {
                        if (u % 4 != view || !slot.cache[u].base) continue;
                        query(cam, slot.cache[u].table, out, slot.cells);
                        CU(cudaMemset(bad, 0, 4));
                        comparePixels<<<N / 256, 256>>>(refs[view][0], out, bad);
                        CU(cudaGetLastError());
                        CU(cudaDeviceSynchronize());
                        unsigned b = 0;
                        CU(cudaMemcpy(&b, bad, 4, cudaMemcpyDeviceToHost));
                        ++checks;
                        errors += b ? 1 : 0;
                    }
                }
                seg << rank << ',' << view << ',' << users << ',' << 90 << ',' << checks
                    << ',' << errors << '\n';
            }
            engine.useBoxes = true;
            seg.flush();
            require(seg.good(), "segment output");
            slot.clear(segUsers);
        }
        log.flush();
        require(log.good(), "output failure");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
