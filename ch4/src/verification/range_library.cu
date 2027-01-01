// Measure the per-view full/left/right tables for a model catalogue.
// One process and one GPU; the manifest is read from standard input.
#include "range_core.cuh"

namespace {
const char *views[] = {"P1", "P4", "Q1", "Q4"};
}

int main(int argc, char **argv) {
    try {
        require(argc == 3, "usage: range_library trace.csv out.csv");
        selectGpu(0);
        ofstream log(argv[2]);
        require(log.good(), "output open");
        log << "model,source,quads,view,begin,raw,full,cut,left,right,min_dual,"
               "full_bytes,left_bytes,right_bytes,min_dual_bytes,pair_total_bytes,"
               "two_full_bytes,start_ms,profile_ms,full_ms,left_ms,right_ms\n";
        log << fixed << setprecision(6);
        int models;
        require(bool(cin >> models) && models > 0, "model count");
        Builder builder;
        for (int m = 0; m < models; ++m) {
            int id, n;
            string name, source, path;
            require(bool(cin >> id >> name >> source >> n >> path), "manifest");
            vector<int> groups;
            auto data = loadCells(path, groups);
            require(int(data.size()) == n && groups.size() >= 4, "geometry size");
            const Plan plan("sortedH");
            Bench engine(data, 1, &plan);
            for (const char *view : views) {
                Sequence seq(argv[1], string("new") + view + "d90", view[1] - '0', groups);
                for (int begin : {0, 90}) {
                    auto c = seq.cams[begin];
                    auto e = grid(c);
                    auto t = Clock::now();
                    engine.frame(c, plan, true, true);
                    double start = finish(t);
                    require(!engine.row.fallback && engine.row.moved, "source table");
                    auto &list = engine.lists[0];
                    unsigned raw = checkedPoolSize(*list.sizeHost);
                    t = Clock::now();
                    auto counts = Costs(builder.profile(list, e));
                    double profile = finish(t);
                    int cut = counts.cut();
                    auto full = counts.at(0, bins);
                    auto left = counts.at(0, cut);
                    auto right = counts.at(cut, bins);
                    builder.scratch.reserve(nullptr, full);
                    t = Clock::now();
                    builder.build(list, e, 0, bins, full);
                    double full_ms = finish(t);
                    t = Clock::now();
                    builder.build(list, e, 0, cut, left);
                    double left_ms = finish(t);
                    t = Clock::now();
                    builder.build(list, e, cut, bins, right);
                    double right_ms = finish(t);
                    unsigned long long fixed = 8ull * N + 4;
                    auto full_bytes = fixed + 16ull * full;
                    auto left_bytes = fixed + 16ull * left;
                    auto right_bytes = fixed + 16ull * right;
                    auto min_dual_bytes = max(left_bytes, right_bytes);
                    log << name << ',' << source << ',' << n << ',' << view << ',' << begin
                        << ',' << raw << ',' << full << ',' << cut << ',' << left << ','
                        << right << ',' << max(left, right) << ',' << full_bytes << ','
                        << left_bytes << ',' << right_bytes << ',' << min_dual_bytes << ','
                        << (2ull * left_bytes + 2ull * right_bytes) << ','
                        << (2ull * full_bytes) << ',' << start << ',' << profile << ','
                        << full_ms << ',' << left_ms << ',' << right_ms << '\n';
                }
            }
            log.flush();
            require(log.good(), "output failure");
            cout << name << " done" << endl;
        }
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
