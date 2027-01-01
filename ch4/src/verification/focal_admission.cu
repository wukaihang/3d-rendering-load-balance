// Memory-only admission experiment on top of the 31-model background.
// Sessions arrive/depart at a fixed tick schedule, each owning private tables.
// The program allocates and frees real GPU tables and enforces per-card quotas;
// it does not render frames (timing/rendering is in focal_replay.cu).
#include "range_core.cuh"
#include <array>
#include <sstream>

namespace {
constexpr int maxUsers = 80;
constexpr int width = 4;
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

struct Background {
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
        }
        ++bg.models;
    }
    return bg;
}

struct Entry {
    int view = 0;
    int departure = 0;
    bool active = false;
};

struct Tables {
    Resident cache[width][maxUsers];
    Entry sessions[maxUsers];
    array<size_t, width> used{};
    array<size_t, width> limit{};

    int table_index(Layout layout, int view, int card) const {
        if (layout == Pair || layout == Full) return 0;
        bool first = pair_mask(view, 1) & (1 << card);
        if (layout == Split) return 1 + !first;
        return 3 + !first;
    }
    bool has_card(Layout layout, int view, int card) const {
        return layout != Pair || (pair_mask(view, 1) & (1 << card));
    }
    bool fits(int view, Layout layout, const Packed (&maps)[4][5], int &bad_card) const {
        for (int card = 0; card < width; ++card) {
            if (!has_card(layout, view, card)) continue;
            size_t need = maps[view][table_index(layout, view, card)].bytes();
            if (used[card] + need > limit[card]) {
                bad_card = card;
                return false;
            }
        }
        bad_card = -1;
        return true;
    }
    void admit(int id, int view, Layout layout, const Packed (&maps)[4][5]) {
        sessions[id] = {view, 0, true};
        for (int card = 0; card < width; ++card) {
            if (!has_card(layout, view, card)) continue;
            int k = table_index(layout, view, card);
            const Resident *same = nullptr;
            for (int other = 0; other < maxUsers; ++other) {
                if (other == id || !sessions[other].active || sessions[other].view != view)
                    continue;
                const auto &src = cache[card][other];
                if (src.base && src.bytes == maps[view][k].bytes()) {
                    same = &src;
                    break;
                }
            }
            auto &dst = cache[card][id];
            require(dst.base == nullptr, "user cache not free");
            selectGpu(card);
            dst.load(maps[view][k], same);
            used[card] += dst.bytes;
        }
    }
    void release(int id) {
        for (int card = 0; card < width; ++card) {
            auto &r = cache[card][id];
            if (r.base) {
                selectGpu(card);
                CU(cudaFree(r.base));
                used[card] -= r.bytes;
                r = {};
            }
        }
        sessions[id].active = false;
    }
    void clear() {
        for (int id = 0; id < maxUsers; ++id)
            if (sessions[id].active) release(id);
        for (auto &v : used) v = 0;
    }
};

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
}

void run(Tables &t, const Packed (&maps)[4][5], Layout layout, int quotaGb,
         const Background &bg, ofstream &summary, ofstream &timeline) {
    size_t quota = 1000000000ull * quotaGb;
    array<size_t, width> freeAtStart{};
    for (int card = 0; card < width; ++card) {
        selectGpu(card);
        size_t free_bytes = 0, total_bytes = 0;
        CU(cudaMemGetInfo(&free_bytes, &total_bytes));
        freeAtStart[card] = free_bytes;
        size_t reserve = 256ull << 20;
        t.limit[card] = free_bytes > reserve ? min(quota, free_bytes - reserve) : 0;
    }
    int nextSession = 0, admitted = 0, rejected = 0, idRejected = 0, activePeak = 0;
    array<size_t, width> peakUsed{};
    for (int tick = 0; tick < 120; ++tick) {
        for (int id = 0; id < maxUsers; ++id)
            if (t.sessions[id].active && t.sessions[id].departure == tick) t.release(id);
        if (tick < 60) {
            for (int a = 0; a < 2; ++a) {
                int view = nextSession % 4;
                ++nextSession;
                int id = -1;
                for (int j = 0; j < maxUsers; ++j)
                    if (!t.sessions[j].active) { id = j; break; }
                bool ok = false;
                int bad = -1;
                if (id >= 0 && t.fits(view, layout, maps, bad)) {
                    t.admit(id, view, layout, maps);
                    t.sessions[id].departure = tick + 40;
                    ok = true;
                }
                if (!ok) {
                    ++rejected;
                    if (id < 0) ++idRejected;
                } else ++admitted;
                int active = 0;
                for (auto &s : t.sessions) active += s.active;
                timeline << layoutName[layout] << ',' << quotaGb << ',' << tick << ',' << nextSession
                         << ',' << view << ',' << (ok ? 1 : 0) << ',' << (id < 0 ? "id" : (ok ? "ok" : "quota"))
                         << ',' << active << ',' << t.used[0] << ',' << t.used[1] << ',' << t.used[2]
                         << ',' << t.used[3] << '\n';
            }
        }
        int active = 0;
        for (auto &s : t.sessions) active += s.active;
        activePeak = max(activePeak, active);
        for (int c = 0; c < width; ++c) peakUsed[c] = max(peakUsed[c], t.used[c]);
    }
    summary << layoutName[layout] << ',' << quotaGb << ',' << bg.models;
    for (int c = 0; c < width; ++c) summary << ',' << bg.bytes[c];
    for (int c = 0; c < width; ++c) summary << ',' << freeAtStart[c];
    for (int c = 0; c < width; ++c) summary << ',' << t.limit[c];
    summary << ',' << admitted << ',' << rejected << ',' << idRejected << ',' << activePeak;
    for (int c = 0; c < width; ++c) summary << ',' << peakUsed[c];
    summary << '\n';
    t.clear();
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: focal_admission cells.bin trace.csv placement library out.csv");
        int count;
        CU(cudaGetDeviceCount(&count));
        require(count == width, "expected four devices");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require(data.size() == 83769368 && groups.size() >= 4, "expected REGIS geometry");
        ofstream summary(argv[5]), timeline(string(argv[5]) + ".timeline");
        require(summary.good() && timeline.good(), "output open");
        summary << "layout,quota_gb,models";
        for (int c = 0; c < width; ++c) summary << ",background" << c;
        for (int c = 0; c < width; ++c) summary << ",free" << c;
        for (int c = 0; c < width; ++c) summary << ",limit" << c;
        summary << ",admitted,rejected,id_rejected,active_peak";
        for (int c = 0; c < width; ++c) summary << ",peak_used" << c;
        summary << '\n';
        timeline << "layout,quota_gb,tick,session,view,admitted,reason,active,used0,used1,used2,used3\n";
        Packed maps[4][5];
        buildMaps(data, argv[2], groups, maps);
        cerr << "maps built" << endl;
        Background bg = loadBackground(argv[3], argv[4], argv[1]);
        cerr << "background models=" << bg.models << endl;
        Tables tables;
        const int quotas[] = {9, 10, 11, 12};
        for (int layout = 0; layout < 5; ++layout)
            for (int quota : quotas) {
                cerr << "run " << layoutName[layout] << " quota=" << quota << endl;
                run(tables, maps, Layout(layout), quota, bg, summary, timeline);
                summary.flush();
                timeline.flush();
            }
        summary.flush();
        timeline.flush();
        require(summary.good() && timeline.good(), "output failure");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
