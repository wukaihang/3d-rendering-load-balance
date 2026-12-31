#include "range_core.cuh"

namespace {
struct Segment {
    int left, right;
    string name;
};

void auditView(Bench &engine, Sequence &seq, int begin, Builder &builder,
               const string &view, ofstream &log, ofstream &events, unsigned *errors) {
    auto c = seq.cams[begin];
    auto e = grid(c);
    auto &list = engine.lists[0];
    const Plan plan("sortedH");
    Image out = engine.frame(c, plan, true, true);
    require(!engine.row.fallback && engine.row.moved, "full table missing");
    Table source{list.offset, list.pool, engine.lowerBound[0]};
    const unsigned raw = checkedPoolSize(*list.sizeHost);
    auto counts = Costs(builder.profile(list, e));
    require(counts.at(0, bins) <= raw, "more entries than input");
    Hist band;
    CU(cudaMemset(builder.hist, 0, sizeof(Hist)));
    countBand<<<N/256, 256>>>(list.offset, list.pool, e, builder.hist);
    CU(cudaGetLastError());
    CU(cudaMemcpy(&band, builder.hist, sizeof(Hist), cudaMemcpyDeviceToHost));
    unsigned before = 0, distinct = 0;
    for (int j = 0; j <= bins; ++j) {
        events << view << ',' << begin << ',' << raw << ',' << j << ',' << bitsOf(e.x[j]) << ','
               << counts.born[j] << ',' << counts.gone[j] << ',' << before << ',' << distinct << '\n';
        before += band.starts[j];
        distinct += band.ends[j];
    }
    require(before == raw && distinct <= 4 * N, "band histogram");
    const int cut = counts.cut();
    builder.scratch.reserve(nullptr, counts.at(0, bins));
    vector<Segment> jobs = {{0, bins, "all"}, {0, cut, "left"}, {cut, bins, "right"}};
    auto cells = engine.gpu[0].cells;

    // Each condition has the same prebuilt full table and preallocated workspaces.
    // Also time a fresh full start, including the first answer, on separate passes.
    for (int round = -1; round < 5; ++round) {
        auto t = Clock::now();
        out = engine.frame(c, plan, true, true);
        double start = finish(t);
        require(list.pool == source.pool && list.offset == source.offset &&
                *list.sizeHost == raw && engine.lowerBound[0] == source.low, "workspace changed");
        t = Clock::now();
        auto check = Costs(builder.profile(list, e));
        require(check.cut() == cut, "non-repeatable split");
        double profile = finish(t);
        for (int k = 0; k < int(jobs.size()); ++k) {
            auto job = jobs[(round + 1 + k) % jobs.size()];
            auto n = counts.at(job.left, job.right);
            t = Clock::now();
            Table table = builder.build(list, e, job.left, job.right, n);
            double build = finish(t);
            int tested = 0;
            double latency[2]{};
            for (int i = begin; i < begin + 90; ++i) {
                Camera q = seq.cams[i];
                require(sameViewCert(c, q), "view changed");
                int j = e.bin<false>(q.d);
                if (j < job.left || j >= job.right) continue;
                ++tested;
                for (int variant = 0; variant < 2; ++variant) {
                    int arm = (i + round + 1 + variant) % 2;
                    t = Clock::now();
                    query(q, arm ? table : source, out, cells);
                    latency[arm] += finish(t);
                    if (round == -1) {
                        comparePixels<<<N/256, 256>>>(seq.reference(i), out, errors);
                        CU(cudaGetLastError());
                    }
                }
            }
            if (round >= 0)
                log << view << ',' << begin << ',' << round << ',' << job.name << ',' << job.left
                    << ',' << job.right << ',' << raw << ',' << n << ',' << tested << ','
                    << start << ',' << profile << ',' << build << ',' << latency[0] << ','
                    << latency[1] << '\n';
        }
    }
    log.flush();
    events.flush();
    require(events.good() && log.good(), "output failure");
}

// Run ranks 0..3 concurrently on four cards with the same view. Each worker
// only serves its own interval, and releases the unfiltered pool before use.
void replica(Bench &engine, Sequence &seq, Builder &builder, int rank, const string &view,
             ofstream &log, unsigned *errors) {
    auto output = imageAt(allocateGpu(12ull * N), 0, N);
    log << "view,begin,rank,cut,left,right,raw,kept,bytes,frames,edges,errors\n";
    for (int begin : {0, 90}) {
        auto c = seq.cams[begin];
        auto e = grid(c);
        auto &src = engine.lists[0];
        engine.frame(c, Plan("sortedH"), true, true);
        require(!engine.row.fallback && engine.row.moved, "source table");
        unsigned raw = checkedPoolSize(*src.sizeHost);
        Costs counts(builder.profile(src, e));
        int cut = counts.cut();
        int left = rank < 2 ? 0 : cut, right = rank < 2 ? cut : bins;
        unsigned n = counts.at(left, right);
        auto &dst = builder.scratch;
        dst.reserve(nullptr, n);
        auto table = builder.build(src, e, left, right, n);
        CU(cudaDeviceSynchronize());
        CU(cudaFree(src.pool));
        src.pool = nullptr;
        src.capacity = 0;
        require(dst.capacity == n, "output allocation");
        unsigned long long bytes = 8ull * N + 4 + 16ull * n;
        int served = 0, probes = 0;
        engine.useBoxes = false;
        auto verify = [&](Camera q) -> int {
            require(sameViewCert(c, q), "different view");
            bool own = e.x[left] <= q.d && q.d < e.x[right];
            int b = e.bin<false>(q.d);
            require(own == (left <= b && b < right), "edge ownership");
            if (!own) return 0;
            query(q, table, output, engine.gpu[0].cells);
            CU(cudaGetLastError());
            CU(cudaDeviceSynchronize());
            Image ref = engine.draw(q, 1, 0, true, true);
            comparePixels<<<N / 256, 256>>>(ref, output, errors);
            CU(cudaGetLastError());
            CU(cudaDeviceSynchronize());
            return 1;
        };
        for (int i = begin; i < begin + 90; ++i) served += verify(seq.cams[i]);
        for (int j = 1; j < bins; ++j) {
            Camera q = c;
            q.hidden[0] = 132;
            q.hidden[1] = 1 + j % 3;
            q.hidden[2] = 4 + (j * 17) % 128;
            for (float value : {nextafterf(e.x[j], -INFINITY), e.x[j], nextafterf(e.x[j], INFINITY)}) {
                q.d = value;
                probes += verify(q);
            }
        }
        engine.useBoxes = true;
        unsigned bad;
        CU(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
        require(!bad, "resident table mismatch");
        log << view << ',' << begin << ',' << rank << ',' << cut << ',' << left << ',' << right
            << ',' << raw << ',' << n << ',' << bytes << ',' << served << ',' << probes << ',' << bad << endl;
        require(log.good(), "output failure");
        if (dst.pool) CU(cudaFree(dst.pool));
        dst.pool = nullptr;
        dst.capacity = 0;
    }
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 5 || argc == 6, "usage: range_cache cells.bin trace.csv P1|P4|Q1|Q4 out.csv [rank]");
        string view = argv[3];
        require(view == "P1" || view == "P4" || view == "Q1" || view == "Q4", "view");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require((data.size() == 83769368 || data.size() == 63640230) && groups.size() >= 4,
                "expected REGIS or G_08_01 geometry");
        ofstream log(argv[4]);
        const Plan plan("sortedH");
        Bench engine(data, 1, &plan);
        Sequence seq(argv[2], "new" + view + "d90", view[1] - '0', groups);
        auto *errors = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
        CU(cudaMemset(errors, 0, sizeof(unsigned)));
        Builder builder;
        if (argc == 6) {
            int rank = stoi(argv[5]);
            require(rank >= 0 && rank < 4, "card rank");
            replica(engine, seq, builder, rank, view, log, errors);
            return 0;
        }
        ofstream events(string(argv[4]) + ".events");
        events << "view,begin,raw,edge,bits,born,gone,before,distinct\n";
        log << "view,begin,round,range,left,right,raw,kept,frames,start_ms,profile_ms,build_ms,"
               "full_query_ms,range_query_ms\n" << fixed << setprecision(6);
        auto *gold = static_cast<Key *>(allocateGpu(12ull * N * 180));
        seq.prepare(engine, gold);
        for (int begin : {0, 90}) auditView(engine, seq, begin, builder, view, log, events, errors);
        unsigned bad;
        CU(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
        require(!bad, "reference mismatch");
        cout << view << " checked 720 output images, mismatched pixels " << bad << endl;
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
