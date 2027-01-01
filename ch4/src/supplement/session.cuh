#pragma once
#include "render.cuh"

namespace study {

// The two workers use the same release barrier, selection and local rendering loop.

void load(vector<Replica> &local, const string &prefix, const vector<Frame> &edits) {
    size_t free, capacity;
    CU(cudaMemGetInfo(&free, &capacity));
    ofstream inventory(prefix + ".inventory.csv");
    inventory << "session,model,owner,capacity,ready_used,checked_frames,errors,"
                 "reference_frames,empty_frames,foreground_pixels,pool_records\n";
    map<string, Replica *> owners;
    Audit audit;
    for (auto &r : local) {
        int count, single;
        string path;
        require(bool(cin >> r.user >> r.name >> count >> single >> quoted(path)), "missing model");
        auto &owner = owners[r.name];
        if (!owner) {
            vector<int> groups;
            auto data = loadCells(path, groups);
            require(data.size() == size_t(count), "geometry size mismatch");
            r.engine = make_unique<Bench>(data, 1, &methods[0]);
            r.inputs = cameras(edits, groups, single);
            owner = &r;
        } else {
            auto &device = owner->engine->gpu[0];
            require(owner->engine->count == count, "shared geometry size mismatch");
            r.engine = privateState(device.cells, device.boxes, count);
            r.inputs = owner->inputs;
        }
        require(r.engine->parallelLists, "set PARALLEL_LISTS=1");
        audit.checkReplica(r);
        inventory << r.user << ',' << r.name << ',' << owner->user << ',' << capacity << ','
                  << memoryUsed() << ',' << 8 * frames << ",0," << 2 * frames << ','
                  << audit.empty << ',' << audit.pixels << ',' << r.engine->lists[0].capacity
                  << endl;
    }
    inventory.close();
    require(inventory.good(), "incomplete inventory");
    audit.release();
}

struct Visit {
    int shift, start, stop;
    bool active(int t) const { return (start == 0 || t >= start) && t < stop; }
};

void save(const string &prefix, const vector<Record> &log, const vector<Tick> &ticks) {
    ofstream output(prefix + ".frames.csv"), samples(prefix + ".ticks.csv");
    output << "tick,session,input,table,build,start_ms,end_ms\n" << fixed << setprecision(6);
    for (auto &rec : log)
        output << rec.tick << ',' << rec.user << ',' << rec.input << ',' << rec.table << ','
               << rec.built << ',' << rec.start << ',' << rec.end << '\n';
    samples << "lag_ms,decision_ms,scale,estimated_ms,service_ms\n" << setprecision(15);
    for (auto &tick : ticks)
        samples << tick.lag << ',' << tick.decision << ',' << tick.scale << ','
                << tick.estimated << ',' << tick.service << '\n';
    output.close();
    samples.close();
    require(output.good() && samples.good(), "incomplete logs");
}

template<class OnRelease>
void replay(vector<Replica> &local, const string &prefix, int block, OnRelease onRelease) {
    int steps, n, rotation, warmup;
    double margin;
    string policy, views;
    require(bool(cin >> steps >> n >> rotation >> warmup >> policy >> margin >> views)
            && steps > 0 && n > 0 && size_t(n) <= local.size() && rotation >= 0
            && warmup >= 1 && warmup <= frames && margin >= 0 && margin < deadline
            && views.size() == frames && views.find_first_not_of("01") == string::npos,
            "invalid replay");
    require(policy == "rolling" || policy == "immediate" || policy == "key" ||
            policy == "no_feedback", "invalid policy");

    vector<Visit> visits(n);
    vector<State> states(n);
    for (int j = 0; j < n; ++j) {
        auto &v = visits[j];
        int sid;
        Cost key, table;
        require(bool(cin >> sid >> v.shift >> v.start >> v.stop
                         >> key.start >> key.update >> table.start >> table.update)
                && sid == local[j].user && v.shift >= 0 && v.shift < frames
                && v.start >= 0 && v.start < v.stop && v.stop <= steps, "invalid binding");
        states[j] = {key, table, key, table};
    }

    Controller control{margin, policy != "immediate"};
    vector<Record> log;
    vector<Tick> ticks;
    vector<int> active;
    vector<State> ready;
    vector<Decision> plan(n);
    vector<int> inputs(n);
    vector<bool> reset(n);
    active.reserve(n);
    ready.reserve(n);
    log.reserve(steps * n);
    ticks.reserve(steps);
    Clock::time_point epoch;
    for (int t = -warmup; t < steps; ++t) {
        if (t == 0) {
            cout << "ready " << block << endl;
            long long stamp;
            require(bool(cin >> stamp), "missing release clock");
            epoch = Clock::time_point(chrono::nanoseconds(stamp));
            require(Clock::now() < epoch, "missed release barrier");
        }
        auto release = epoch + chrono::nanoseconds(t * 1000000000LL / 60);
        if (t >= 0) {
            this_thread::sleep_until(release);
            onRelease(t, epoch, visits);
        }
        auto decisionStart = Clock::now();
        double lag = t < 0 ? 0 : chrono::duration<double, milli>(decisionStart - release).count();
        active.clear();
        ready.clear();
        for (int j = 0; j < n; ++j) {
            const auto &v = visits[j];
            if (!v.active(t)) continue;
            auto &r = local[j];
            auto &s = states[j];
            const int edit = (t + frames + v.shift - v.start) % frames;
            const int input = inputs[j] = (views[edit] - '0') * frames + edit;
            reset[j] = v.start ? v.start == t : t == -warmup;
            if (reset[j] || !sameViewCert(r.inputs[input], r.engine->previousCam)) {
                s.age = 0;
                s.resident = false;
            } else {
                ++s.age;
            }
            if (policy == "key") plan[active.size()] = {false, s.age ? s.key.update : s.key.start};
            active.push_back(j);
            ready.push_back(s);
        }
        require(!active.empty(), "empty active set");
        if (policy != "key") control.choose(ready, lag, plan);
        Tick sample{lag, elapsed(decisionStart), control.scale, 0, 0};
        int count = int(active.size());
        for (int k = 0; k < count; ++k) {
            int pos = (k + t + rotation + warmup * count) % count;
            int j = active[pos];
            auto &r = local[j];
            auto &s = states[j];
            bool table = plan[pos].useTable;
            bool build = table && !s.resident;
            double begin = elapsed(release);
            r.render(inputs[j], table, reset[j]);
            double end = elapsed(release);
            require(r.engine->row.moved == (!s.age || build), "invalid private state reuse");
            s.resident = table;
            sample.estimated += plan[pos].service;
            sample.service += end - begin;
            if (t >= 0) log.push_back({t, r.user, inputs[j], table, build, begin, end});
        }
        if (t >= 0) {
            ticks.push_back(sample);
            if (policy == "rolling" || policy == "immediate")
                control.observe(sample.service, sample.estimated);
        }
    }
    save(prefix, log, ticks);
}

}  // namespace study
