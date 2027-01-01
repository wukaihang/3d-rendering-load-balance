// One process per GPU. Each local model copy has a private rendering state.
#define COORD_LIBRARY
#include "coord.cu"
#include <memory>
#include <thread>

namespace {
constexpr int frames = 180, period = 15;
constexpr double deadline = 1000.0 / 60;
const Plan methods[] = {Plan("final"), Plan("sortedH")};

struct Cost {
    double start, update;
};

struct Replica {
    int user;
    string name;
    Cost key, table;
    vector<Camera> inputs;
    unique_ptr<Bench> engine;

    void load(const vector<Frame> &trace) {
        int n;
        string path;
        require(bool(cin >> user >> name >> n >> quoted(path)
                         >> key.start >> key.update >> table.start >> table.update),
                "incomplete manifest");
        vector<int> groups;
        auto cells = loadCells(path, groups);
        require(cells.size() == size_t(n) && groups.size() >= 4, "unexpected model");
        engine = make_unique<Bench>(cells, 1, &methods[0]);
        require(engine->parallelLists, "set PARALLEL_LISTS=1");
        for (auto &f : trace) inputs.push_back(camera(f, 1, groups));
        require(inputs.size() == frames, "bad input length");
        for (int i = 0; i < frames; ++i)
            require(!sameViewCert(inputs[i], inputs[(i + frames - 1) % frames]) ==
                    (i % period == 0), "unexpected view boundary");
    }

    Image render(int input, bool table, bool reset) {
        Image img = engine->frame(inputs[input], methods[table], reset, false);
        CU(cudaDeviceSynchronize());
        require(!engine->row.fallback, "unexpected fallback");
        return img;
    }

    // Every legal segment is a single-key prefix followed by a table suffix.
    // Include both empty prefixes and empty suffixes. Keep the audit outside timing.
    void audit(Image *gold, unsigned *errors) {
        for (int view = 0; view < frames; view += period) {
            engine->useBoxes = false;
            for (int t = 0; t < period; ++t) {
                Image ref = engine->draw(inputs[view + t], 1, 0, true, true);
                CU(cudaMemcpy(gold[t].keys, ref.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
            engine->useBoxes = true;
            for (int cut = 0; cut <= period; ++cut) {
                CU(cudaMemset(errors, 0, sizeof(unsigned)));
                for (int t = 0; t < period; ++t) {
                    Image img = render(view + t, t >= cut, t == 0);
                    comparePixels<<<N / 256, 256>>>(gold[t], img, errors);
                    CU(cudaGetLastError());
                    CU(cudaDeviceSynchronize());
                }
                unsigned bad;
                CU(cudaMemcpy(&bad, errors, sizeof(unsigned), cudaMemcpyDeviceToHost));
                require(!bad, name + " pixel mismatch: view " + to_string(view) +
                              " cut " + to_string(cut));
            }
        }
    }
};

struct State {
    Cost key, table;
    Cost keyBudget, tableBudget;
    int age = 0;
    bool resident = false;
};

struct Decision {
    bool useTable;
    double service;
};

struct Upgrade {
    int slot;
    double delta, saving;
};

// The selector sees only current events, resident methods and observed timing.
// The 15-frame lifetime is a fixed estimate from the calibration trace.
struct Controller {
    double margin;
    bool defer;
    double scale = 1;
    vector<Upgrade> options;

    void choose(const vector<State> &states, double lag, vector<Decision> &plan) {
        options.clear();
        double load = 0;
        for (int i = 0; i < int(states.size()); ++i) {
            const auto &s = states[i];
            double charge = s.age ? s.keyBudget.update : s.keyBudget.start;
            if (s.resident) charge = s.tableBudget.update;
            plan[i] = {s.resident, charge};
            load += charge;
            if (s.resident || (!defer && s.age)) continue;
            // Hold eligibility and ranking fixed when changing the budget model.
            double base = s.age ? s.key.update : s.key.start;
            int remaining = max(0, period - 1 - s.age);
            double delta = s.table.start - base;
            double saving = remaining * (s.key.update - s.table.update) - delta;
            if (saving > 0) options.push_back({i, delta, saving});
        }
        // A non-positive setup increment ranks ahead of all paid upgrades.
        sort(options.begin(), options.end(), [](const Upgrade &a, const Upgrade &b) {
            double lhs = a.saving * max(0.0, b.delta);
            double rhs = b.saving * max(0.0, a.delta);
            return lhs == rhs ? a.slot < b.slot : lhs > rhs;
        });
        for (auto &option : options) {
            double build = states[option.slot].tableBudget.start;
            double extra = build - plan[option.slot].service;
            if (option.delta > 0 && lag + scale * (load + extra) > deadline - margin)
                continue;
            load += extra;
            plan[option.slot] = {true, build};
        }
    }

    void observe(double actual, double estimated) {
        // Do not reclaim the safety margin after one fast batch.
        const double ratio = clamp(actual / estimated, 1.0, 2.0);
        scale += (ratio - scale) / 8;
    }
};

struct Record {
    int tick, user, input;
    bool table, built;
    double start, end;
};

struct Tick {
    double lag, decision, scale, estimated, service;
};

void run(vector<Replica> &local, const string &prefix, int block, int steps, int rotation,
         const string &policy, double margin) {
    int n = int(local.size());
    bool dynamic = policy == "rolling" || policy == "immediate" || policy == "mean" ||
                   policy == "count" || policy == "no_feedback" || policy == "no_margin" ||
                   policy == "no_feedback_no_margin";
    require(dynamic || policy == "key" || policy == "table" || policy == "online" ||
            policy == "feasible", "unknown policy");
    bool feedback = dynamic && policy != "no_feedback" && policy != "no_feedback_no_margin";
    double unit = 0;
    if (policy == "count")
        require(bool(cin >> unit) && unit > 0, "missing request cost");
    auto budget = [&](Cost c) -> Cost {
        if (policy == "count") return {unit, unit};
        if (policy == "mean") {
            double average = (c.start + (period - 1) * c.update) / period;
            return {average, average};
        }
        return c;
    };
    vector<int> offsets(n), fixedMethod(n), inputs(n);
    vector<State> states;
    for (int j = 0; j < n; ++j) {
        int user;
        require(bool(cin >> user >> offsets[j] >> fixedMethod[j]) && user == local[j].user &&
                offsets[j] >= 0 && offsets[j] < period &&
                (fixedMethod[j] == 0 || fixedMethod[j] == 1), "bad binding");
        auto &r = local[j];
        states.push_back({r.key, r.table, budget(r.key), budget(r.table)});
    }
    Controller control{margin, policy != "immediate"};
    vector<Decision> plan(n);
    vector<Record> log;
    vector<Tick> ticks;
    log.reserve(steps * n);
    ticks.reserve(steps);
    Clock::time_point epoch;
    // Pre-roll the preceding segment so offset users have valid private states.
    for (int t = -period; t < steps; ++t) {
        if (t == 0) {
            cout << "ready " << block << endl;
            long long stamp;
            require(bool(cin >> stamp), "missing clock");
            epoch = Clock::time_point(chrono::nanoseconds(stamp));
            require(Clock::now() < epoch, "missed barrier");
        }
        auto release = epoch + chrono::nanoseconds(t * 1000000000LL / 60);
        if (t >= 0) this_thread::sleep_until(release);
        auto decisionStart = Clock::now();
        double lag = t < 0 ? 0 : chrono::duration<double, milli>(decisionStart - release).count();
        for (int j = 0; j < n; ++j) {
            auto &s = states[j];
            auto &r = local[j];
            int input = inputs[j] = (frames + t + offsets[j]) % frames;
            if (t == -period || !sameViewCert(r.inputs[input], r.engine->previousCam)) {
                s.age = 0;
                s.resident = false;
            } else {
                ++s.age;
            }
            if (!dynamic) {
                bool table = fixedMethod[j] != 0;
                const auto &cost = table ? s.table : s.key;
                plan[j] = {table, s.age ? cost.update : cost.start};
            }
        }
        if (dynamic) control.choose(states, lag, plan);
        Tick sample{lag, elapsed(decisionStart), control.scale, 0, 0};
        for (int k = 0; k < n; ++k) {
            int j = (k + t + rotation + period * n) % n;
            auto &r = local[j];
            auto &s = states[j];
            bool table = plan[j].useTable;
            double begin = elapsed(release);
            r.render(inputs[j], table, t == -period);
            double end = elapsed(release);
            bool build = table && !s.resident;
            require(r.engine->row.moved == (!s.age || build), "invalid private state reuse");
            s.resident = table;
            sample.estimated += plan[j].service;
            sample.service += end - begin;
            if (t >= 0) log.push_back({t, r.user, inputs[j], table, build, begin, end});
        }
        if (t >= 0) {
            ticks.push_back(sample);
            if (feedback) control.observe(sample.service, sample.estimated);
        }
    }
    ofstream output(prefix + ".frames.csv"), batches(prefix + ".ticks.csv");
    output << "tick,session,input,table,build,start_ms,end_ms\n" << fixed << setprecision(6);
    for (auto &rec : log)
        output << rec.tick << ',' << rec.user << ',' << rec.input << ',' << rec.table << ','
               << rec.built << ',' << rec.start << ',' << rec.end << '\n';
    batches << "lag_ms,decision_ms,scale,estimated_ms,service_ms\n" << setprecision(12);
    for (auto &tick : ticks)
        batches << tick.lag << ',' << tick.decision << ',' << tick.scale << ','
                << tick.estimated << ',' << tick.service << '\n';
    output.close();
    batches.close();
    require(output.good() && batches.good(), "incomplete timing records");
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 3, "usage: rolling output-prefix trace.csv");
        string prefix = argv[1];
        auto q = trace(argv[2], "newQ1d15", "W6", frames);
        selectGpu(0);
        CU(cudaFree(nullptr));
        size_t free, capacity;
        CU(cudaMemGetInfo(&free, &capacity));
        int n;
        require(bool(cin >> n) && n > 0 && n <= 31, "bad copy count");
        vector<Replica> local(n);
        Image gold[period];
        for (auto &img : gold) img = imageAt(allocateGpu(12ull * N), 0, N);
        auto *errors = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
        ofstream inventory(prefix + ".inventory.csv");
        inventory << "session,model,capacity,ready_used,checked_frames,errors\n";
        for (auto &r : local) {
            r.load(q);
            r.audit(gold, errors);
            CU(cudaMemGetInfo(&free, &capacity));
            inventory << r.user << ',' << r.name << ',' << capacity << ',' << capacity - free
                      << ',' << frames * (period + 1) << ",0" << endl;
        }
        for (auto &img : gold) CU(cudaFree(img.keys));
        CU(cudaFree(errors));
        inventory.close();
        require(inventory.good(), "incomplete audit");
        cout << "loaded v2" << endl;
        int block, steps, rotation;
        string policy;
        double margin;
        while (cin >> block && block >= 0) {
            require(bool(cin >> steps >> rotation >> policy >> margin) && steps > 0,
                    "incomplete run specification");
            run(local, prefix, block, steps, rotation, policy, margin);
            CU(cudaMemGetInfo(&free, &capacity));
            cout << "done " << block << ' ' << capacity - free << endl;
        }
        require(cin && block == -1, "unexpected end of run");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
