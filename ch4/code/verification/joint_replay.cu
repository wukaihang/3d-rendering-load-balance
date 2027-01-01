// Replay private REGIS tables described by a cut and a two-card mask per user.
#define FOCAL_REPLAY_LIBRARY
#include "focal_replay.cu"

namespace {
using Range = tuple<int, int, int>;  // view, left, right
using Tables = map<Range, Packed>;
constexpr size_t imageBytes = 12ull * N;
constexpr size_t guardBytes = 256ull << 20;
constexpr int views = 4;
const char *viewNames[] = {"P1", "P4", "Q1", "Q4"};

struct Placement {
    int block, users, firstPhase;
    int cut[maxUsers], mask[maxUsers];
    size_t limits[width];

    Range range(int u, int g) const {
        if (mask[u] & (1 << g)) return {u % views, 0, cut[u]};
        return {u % views, cut[u], bins};
    }

    bool present(int u, int g) const {
        return cut[u] < bins || (mask[u] & (1 << g));
    }

    void read(int index, Tables &tables) {
        require(bool(cin >> block >> users >> firstPhase) && block == index &&
                users > 0 && users <= maxUsers && (firstPhase == 0 || firstPhase == 1),
                "bad placement");
        for (auto &cap : limits) require(bool(cin >> cap) && cap, "card limit");
        for (int u = 0; u < users; ++u) {
            require(bool(cin >> cut[u] >> mask[u]) && cut[u] > 0 && cut[u] <= bins &&
                    find(begin(pairs), end(pairs), mask[u]) != end(pairs), "cut or mask");
            for (int g = 0; g < width; ++g)
                if (present(u, g)) tables.try_emplace(range(u, g));
        }
    }
};

// Host copies let the full redraw and table builder release all GPU memory
// before installing the 31-model background and private tables.
void prepare(const vector<Cell> &data, const vector<Sequence> &seqs, const vector<Edges> &edges,
             Tables &tables, vector<vector<Key>> &gold, ofstream &cameras) {
    const Plan plan("sortedH");
    Bench engine(data, 1, &plan);
    Builder builder;
    cameras << "view,frame,depth_bits,bin\n";
    for (int v = 0; v < views; ++v) {
        const auto &seq = seqs[v];
        engine.useBoxes = true;
        engine.frame(seq.cams[0], plan, true, true);
        require(!engine.row.fallback && engine.row.moved, "source table");
        auto &list = engine.lists[0];
        Costs costs(builder.profile(list, edges[v]));
        builder.scratch.reserve(nullptr, costs.at(0, bins));
        for (auto &[key, packed] : tables) {
            auto [view, left, right] = key;
            if (v == view) packed.capture(builder, list, edges[v], costs, left, right);
        }
        CU(cudaFree(list.pool));
        list.pool = nullptr;
        list.capacity = 0;
        engine.useBoxes = false;
        for (int i = 0; i < segmentFrames; ++i) {
            auto c = seq.cams[i];
            require(sameViewCert(c, seq.cams[0]), "unexpected view change");
            Image ref = engine.draw(c, 1, 0, true, true);
            gold.emplace_back(imageBytes / sizeof(Key));
            CU(cudaMemcpy(gold.back().data(), ref.keys, imageBytes, cudaMemcpyDeviceToHost));
            cameras << v << ',' << i << ',' << bitsOf(c.d) << ',' << edges[v].bin<false>(c.d) << '\n';
        }
    }
    cameras.close();
    require(cameras.good(), "incomplete camera list");
}

void install(Slot &slot, const Placement &plan, const Tables &tables, const Background &bg,
             const vector<Sequence> &seqs, const vector<Edges> &edges,
             const vector<vector<Key>> &gold, ofstream &audit) {
    int g = slot.rank;
    slot.clear();
    slot.users = plan.users;
    size_t need = 0, free = 0, capacity = 0;
    for (int u = 0; u < plan.users; ++u)
        if (plan.present(u, g)) need += tables.at(plan.range(u, g)).bytes();
    CU(cudaMemGetInfo(&free, &capacity));
    require(need <= plan.limits[g] && need + guardBytes <= free, "insufficient table memory");
    map<Range, Resident *> sources;
    for (int u = 0; u < plan.users; ++u) {
        if (!plan.present(u, g)) continue;
        auto key = plan.range(u, g);
        auto &dst = slot.cache[u];
        dst.load(tables.at(key), sources[key]);
        sources[key] = &dst;
        slot.table_bytes += dst.bytes;
    }
    require(slot.table_bytes == need, "allocation accounting");
    size_t after;
    CU(cudaMemGetInfo(&after, &capacity));
    require(after >= guardBytes, "allocation guard");
    auto ref = imageAt(allocateGpu(imageBytes), 0, N);
    auto *bad = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
    int checks = 0;
    for (int v = 0; v < views; ++v) {
        for (int t = 0; t < segmentFrames; ++t) {
            auto c = seqs[v].cams[t];
            int idx = edges[v].bin<false>(c.d);
            CU(cudaMemcpy(ref.keys, gold[v * segmentFrames + t].data(), imageBytes,
                          cudaMemcpyHostToDevice));
            CU(cudaMemset(bad, 0, sizeof(unsigned)));
            for (int u = v; u < plan.users; u += views) {
                auto &r = slot.cache[u];
                if (!r.base || idx < r.left || idx >= r.right) continue;
                query(c, r.table, slot.out, slot.cells);
                comparePixels<<<N / 256, 256>>>(ref, slot.out, bad);
                CU(cudaGetLastError());
                ++checks;
            }
            unsigned errors;
            CU(cudaMemcpy(&errors, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
            require(errors == 0, "pixel mismatch");
        }
    }
    CU(cudaFree(ref.keys));
    CU(cudaFree(bad));
    audit << plan.block << ',' << g << ',' << bg.models << ',' << bg.bytes[g] << ','
          << free << ',' << after << ',' << need << ',' << checks << ",0" << endl;
}

void replay(const Placement &plan, Slot *slots, const vector<Sequence> &seqs,
            const vector<Edges> &edges, Batch &batch, ofstream &frames) {
    batch.users = plan.users;
    vector<Work> records(plan.users * replaySteps);
    for (int phase : {plan.firstPhase, 1 - plan.firstPhase}) {
        auto epoch = Clock::now() + chrono::milliseconds(100);
        for (int tick = 0; tick < replaySteps; ++tick) {
            batch.release = epoch + chrono::nanoseconds(tick * 1000000000LL / 60);
            this_thread::sleep_until(batch.release);
            // The installed ranges fully determine eligibility. No overlap restriction.
            assignWork(batch, slots, seqs, edges, {}, Split, 1, phase, tick);
            batch.submit();
            copy_n(batch.items.begin(), plan.users, records.begin() + tick * plan.users);
        }
        for (int i = 0; i < int(records.size()); ++i) {
            const auto &w = records[i];
            require(w.choices == 2, "wrong number of eligible GPUs");
            frames << plan.block << ',' << phase << ',' << i / plan.users << ',' << w.user
                   << ',' << w.frame << ',' << w.rank << ',' << w.pos << ',' << w.start
                   << ',' << w.end << '\n';
        }
        frames.flush();
        require(frames.good(), "incomplete timing records");
    }
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: joint_replay regis trace placement library output_dir");
        int count;
        CU(cudaGetDeviceCount(&count));
        require(count == width, "expected four devices");
        selectGpu(0);
        replaySteps = 180;
        int blocks;
        require(bool(cin >> blocks) && blocks > 0, "missing blocks");
        vector<Placement> plans(blocks);
        Tables tables;
        for (int b = 0; b < blocks; ++b) plans[b].read(b, tables);
        string folder = argv[5];
        ofstream cameras(folder + "/cameras.csv"), audit(folder + "/audit.csv"),
                 frames(folder + "/frames.csv");
        require(cameras && audit && frames, "output open");
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        vector<Sequence> seqs;
        vector<Edges> edges;
        for (auto view : viewNames) {
            seqs.emplace_back(argv[2], string("new") + view + "d90", view[1] - '0', groups);
            edges.push_back(grid(seqs.back().cams[0]));
        }
        vector<vector<Key>> gold;
        prepare(data, seqs, edges, tables, gold, cameras);
        CU(cudaDeviceReset());
        auto bg = loadBackground(argv[3], argv[4], argv[1]);
        require(bg.models == 31, "incomplete geometry");
        audit << "block,gpu,models,background,free_before,free_after,bytes,checks,errors\n";
        frames << "block,phase,tick,user,camera,gpu,position,start_ms,end_ms\n"
               << fixed << setprecision(6);
        Slot slots[width];
        Batch batch;
        batch.seqs = &seqs;
        vector<thread> threads;
        auto join = [&] {
            batch.close();
            for (auto &t : threads) t.join();
        };
        try {
            for (int g = 0; g < width; ++g) {
                slots[g].initFrom(g, bg.regis[g], 0);
                threads.emplace_back([&batch, &slots, g] { batch.worker(slots[g]); });
            }
            for (const auto &plan : plans) {
                for (auto &s : slots) install(s, plan, tables, bg, seqs, edges, gold, audit);
                replay(plan, slots, seqs, edges, batch, frames);
                cout << "completed block " << plan.block << " users " << plan.users << endl;
            }
            join();
        } catch (...) {
            join();
            throw;
        }
        audit.close();
        frames.close();
        require(audit.good() && frames.good(), "write failed");
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
