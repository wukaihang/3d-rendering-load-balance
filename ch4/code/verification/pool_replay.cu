// Simultaneous REGIS arrivals on an audited, preinstalled pair of private tables.
#define FOCAL_REPLAY_LIBRARY
#include "focal_replay.cu"

namespace {
constexpr int incumbents = 48, applicants = 60, windows = 3, span = 30;
constexpr int requests = incumbents + applicants, activeLimit = 68;
constexpr int seats[] = {21, 17, 22, 17};
constexpr int totalSeats = 77;
constexpr size_t guard = 256ull << 20;
constexpr size_t imageBytes = 12ull * N;
static_assert(totalSeats <= maxUsers && windows * span == segmentFrames);
enum Rule { Fixed, ExpandedPool, Preserve };

// The first 68 slot IDs are interleaved by view. The extra slots are small tables.
int viewOf(int slot) { return slot < 68 ? slot % 4 : (slot < 72 ? 0 : 2); }

struct Applicant { int view, phase; };
struct Trial {
    int block, seed, rule;
    array<int, windows> sizes;
    array<Applicant, requests> people;

    void read(int index) {
        require(bool(cin >> block >> seed >> rule) && block == index && rule >= Fixed &&
                rule <= Preserve, "trial");
        for (auto &size : sizes) require(bool(cin >> size), "batch size");
        auto ordered = sizes;
        sort(ordered.begin(), ordered.end());
        require(ordered == array<int, windows>{12, 20, 28}, "batch permutation");
        for (int u = 0; u < requests; ++u) {
            auto &a = people[u];
            require(bool(cin >> a.view >> a.phase) && a.phase >= 0 && a.phase < segmentFrames &&
                    a.view >= 0 && a.view < 4 && (u >= incumbents || u % 4 == a.view),
                    "applicant");
        }
    }
};

// Build one source per view, then redraw every camera independently with
// box culling disabled. Only the CPU copies survive the device reset.
void build(const vector<Cell> &data, const vector<Sequence> &seqs, Packed *tables,
           vector<vector<Key>> &gold) {
    const Plan plan("sortedH");
    Bench engine(data, 1, &plan);
    Builder builder;
    for (int v = 0; v < 4; ++v) {
        const auto &cams = seqs[v].cams;
        auto edges = grid(cams[0]);
        engine.useBoxes = true;
        engine.frame(cams[0], plan, true, true);
        require(!engine.row.fallback && engine.row.moved, "source table");
        auto &src = engine.lists[0];
        Costs costs(builder.profile(src, edges));
        builder.scratch.reserve(nullptr, costs.at(0, bins));
        tables[v].capture(builder, src, edges, costs, 0, bins);
        CU(cudaFree(src.pool));
        src.pool = nullptr;
        src.capacity = 0;
        engine.useBoxes = false;
        for (int t = 0; t < segmentFrames; ++t) {
            auto c = cams[t];
            require(sameViewCert(c, cams[0]), "view change");
            auto image = engine.draw(c, 1, 0, true, true);
            gold.emplace_back(imageBytes / sizeof(Key));
            CU(cudaMemcpy(gold.back().data(), image.keys, imageBytes, cudaMemcpyDeviceToHost));
        }
    }
}

void installPool(Slot &s, const Background &bg, const vector<Sequence> &seqs,
                 const Packed *tables, const vector<vector<Key>> &gold, ofstream &audit) {
    int g = s.rank;
    selectGpu(g);
    size_t before, after, capacity, need = 0, original = 0;
    CU(cudaMemGetInfo(&before, &capacity));
    for (int v = 0; v < 4; ++v) {
        if (!(pair_mask(v, 1) & (1 << g))) continue;
        need += tables[v].bytes() * seats[v];
        original += tables[v].bytes() * 17;
    }
    require(need <= 12000000000ull && need + guard <= before, "pool budget");
    auto ref = imageAt(allocateGpu(imageBytes), 0, N);
    auto *bad = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
    int checks = 0;
    for (int v = 0; v < 4; ++v) {
        if (!(pair_mask(v, 1) & (1 << g))) continue;
        vector<int> ids;
        for (int i = 0; i < totalSeats; ++i) {
            if (viewOf(i) != v) continue;
            s.cache[i].load(tables[v], ids.empty() ? nullptr : &s.cache[ids.front()]);
            s.table_bytes += s.cache[i].bytes;
            ids.push_back(i);
        }
        require(int(ids.size()) == seats[v], "view capacity");
        for (int t = 0; t < segmentFrames; ++t) {
            CU(cudaMemcpy(ref.keys, gold[v * segmentFrames + t].data(), imageBytes,
                          cudaMemcpyHostToDevice));
            CU(cudaMemset(bad, 0, sizeof(unsigned)));
            for (int id : ids) {
                query(seqs[v].cams[t], s.cache[id].table, s.out, s.cells);
                comparePixels<<<N / 256, 256>>>(ref, s.out, bad);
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
    CU(cudaMemGetInfo(&after, &capacity));
    require(need == s.table_bytes && after >= guard, "pool memory");
    audit << g << ',' << bg.models << ',' << bg.bytes[g] << ',' << before << ',' << after
          << ',' << original << ',' << need << ',' << checks << ",0" << endl;
}
using Assignment = array<int, requests>;

void admit(const Trial &trial, int first, int count, Assignment &assigned, vector<int> &active) {
    // All newcomers from the previous window have departed. Old slots never change.
    active.resize(incumbents);
    fill(assigned.begin() + incumbents, assigned.end(), -1);
    array<bool, totalSeats> taken{};
    auto pass = [&](int limit) {
        for (int u = first; u < first + count; ++u) {
            if (assigned[u] >= 0 || int(active.size()) >= activeLimit) continue;
            for (int i = incumbents; i < limit; ++i) {
                if (!taken[i] && viewOf(i) == trial.people[u].view) {
                    assigned[u] = i;
                    taken[i] = true;
                    active.push_back(u);
                    break;
                }
            }
        }
    };
    pass(trial.rule == ExpandedPool ? totalSeats : 68);
    if (trial.rule == Preserve) pass(totalSeats);
    sort(active.begin() + incumbents, active.end());
}

void playTrial(const Trial &trial, Slot *slots, Batch &batch, ofstream &frames) {
    Assignment assigned;
    assigned.fill(-1);
    vector<int> active;
    active.reserve(activeLimit);
    for (int u = 0; u < incumbents; ++u) {
        assigned[u] = u;
        active.push_back(u);
    }
    struct Record { int tick, person; Work job; };
    vector<Record> log;
    log.reserve(2 * segmentFrames * activeLimit);
    int next = incumbents;
    auto epoch = Clock::now() + chrono::milliseconds(80);
    for (int tick = 0; tick < 2 * segmentFrames; ++tick) {
        batch.release = epoch + chrono::nanoseconds(tick * 1000000000LL / 60);
        this_thread::sleep_until(batch.release);
        if (tick >= segmentFrames && tick % span == 0) {
            int n = trial.sizes[(tick - segmentFrames) / span];
            admit(trial, next, n, assigned, active);
            next += n;
        }
        batch.count.fill(0);
        for (int j = 0; j < int(active.size()); ++j) {
            int u = active[(tick % segmentFrames + j) % active.size()];
            int id = assigned[u];
            auto a = trial.people[u];
            require(id >= 0 && viewOf(id) == a.view, "slot mismatch");
            int camera = (a.phase + (u < incumbents ? tick : tick % span)) % segmentFrames;
            int best = -1, available = 0;
            for (int k = 0; k < width; ++k) {
                int g = (tick % segmentFrames + j + k) % width;
                if (!slots[g].cache[id].base) continue;
                ++available;
                if (best < 0 || batch.count[g] < batch.count[best]) best = g;
            }
            require(available == 2, "replica count");
            int pos = batch.count[best]++;
            // Batch workers index resident tables by physical slot, not by applicant.
            batch.items[id] = {id, camera, a.view, best, pos, available, 0, 0};
            batch.ids[best][pos] = id;
        }
        batch.submit();
        for (int u : active) log.push_back({tick, u, batch.items[assigned[u]]});
    }
    require(next == requests, "unprocessed arrivals");
    for (const auto &row : log) {
        const auto &w = row.job;
        frames << trial.block << ',' << row.tick << ',' << row.person << ',' << w.user << ','
               << w.frame << ',' << w.rank << ',' << w.pos << ',' << w.start << ',' << w.end << '\n';
    }
    frames.flush();
    require(frames.good(), "incomplete frames");
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: pool_replay regis trace placement library output_dir");
        int count;
        CU(cudaGetDeviceCount(&count));
        require(count == width, "expected four devices");
        selectGpu(0);
        int n;
        require(bool(cin >> n) && n > 0, "missing trials");
        vector<Trial> trials(n);
        for (int b = 0; b < n; ++b) trials[b].read(b);
        string folder = argv[5];
        ofstream audit(folder + "/audit.csv"), frames(folder + "/frames.csv");
        audit << "gpu,models,background,free_before,free_after,base_bytes,pool_bytes,checks,errors\n";
        frames << "block,tick,user,slot,camera,gpu,position,start_ms,end_ms\n" << fixed
               << setprecision(6);
        require(audit && frames, "output open");
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        vector<Sequence> seqs;
        for (string view : {"P1", "P4", "Q1", "Q4"})
            seqs.emplace_back(argv[2], "new" + view + "d90", view[1] - '0', groups);
        Packed tables[4];
        vector<vector<Key>> gold;
        build(data, seqs, tables, gold);
        CU(cudaDeviceReset());
        auto bg = loadBackground(argv[3], argv[4], argv[1]);
        require(bg.models == 31, "incomplete background");
        Slot slots[width];
        for (int g = 0; g < width; ++g) {
            slots[g].initFrom(g, bg.regis[g], totalSeats);
            installPool(slots[g], bg, seqs, tables, gold, audit);
        }
        audit.close();
        require(audit.good(), "incomplete audit");
        gold.clear();
        Batch batch;
        batch.seqs = &seqs;
        vector<thread> threads;
        auto join = [&] {
            batch.close();
            for (auto &t : threads) t.join();
        };
        try {
            for (int g = 0; g < width; ++g)
                threads.emplace_back([&batch, &slots, g] { batch.worker(slots[g]); });
            for (const auto &trial : trials) {
                playTrial(trial, slots, batch, frames);
                cout << "completed " << trial.block << " seed " << trial.seed << " rule "
                     << trial.rule << endl;
            }
            join();
        } catch (...) {
            join();
            throw;
        }
        frames.close();
        require(frames.good(), "output failure");
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
