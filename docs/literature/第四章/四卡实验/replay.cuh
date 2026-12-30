#pragma once
#include "scheduler.hpp"

struct Task {
    Request req{};
    int warm = -1;
    int repeats = 1;
    Camera prior{};
    Version version{};
    Choice choice{};
    Slot *table = nullptr;
    int before = -1, after = -1, previousTarget = -1;
    bool initial = false;
    Waits waits{};
    Rooms room{};
    double dispatch = 0, queued = 0, begin = 0, finish = 0, commit = 0;
    size_t useful = 0, held = 0;
    Sample sample{};
};

using Jobs = vector<Task>;
using Calibration = array<Costs, 2>;

static Jobs readJobs(const vector<Trace> &traces, const string &path, double backgroundMs) {
    ifstream input(path);
    Jobs jobs;
    int user;
    while (input >> user) {
        Task j;
        auto &r = j.req;
        r.user = user;
        int idx, frame;
        input >> r.frame >> idx >> frame >> r.epoch >> r.arrival >> r.deadline >> j.warm;
        require(input && isfinite(r.arrival) && r.deadline > r.arrival && j.warm >= -1 && j.warm < cards,
                "invalid job");
        require(jobs.empty() || r.arrival >= jobs.back().req.arrival, "unsorted input");
        const auto &trace = traces.at(idx);
        r.zoom = trace.zoom;
        r.cam = trace.frames.at(frame);
        if (user < 0) {
            require(user == -1 && j.warm >= 0, "illegal background task");
            // A fixed number of full draws per burst, never an artificial delay or a timer spin.
            j.repeats = max(1, int(round((r.deadline - r.arrival) / backgroundMs)));
            j.choice = {'X', j.warm, backgroundMs * j.repeats};
        }
        jobs.push_back(j);
    }
    require(input.eof() && !jobs.empty(), "missing schedule");
    return jobs;
}

// Only the dispatcher mutates the allocator. A slot held by an outstanding ticket
// is unavailable until the worker's completion has been consumed.
struct Slots {
    vector<Slot *> free[cards][3];
    size_t held[cards]{};
    explicit Slots(Farm &farm) {
        for (auto &r : farm)
            for (auto &slot : r.slots)
                free[r.id][slot.bin].push_back(&slot);
    }
    Slot *reserve(int gpu, int bin) {
        auto &f = free[gpu][bin];
        require(!f.empty(), "double reservation");
        auto s = f.back();
        f.pop_back();
        held[gpu] += Slot::bytes(bin);
        return s;
    }
    void release(Slot *s) {
        if (!s)
            return;
        auto &f = free[s->gpu][s->bin];
        require(find(f.begin(), f.end(), s) == f.end(), "duplicate release");
        f.push_back(s);
        held[s->gpu] -= Slot::bytes(s->bin);
    }
};

static bool publish(State &state, Task &j, Slots &slots) {
    if (!state.busy || !state.pending.matches(j.version) || j.req.user != j.version.user ||
        j.req.epoch != j.version.epoch || j.req.frame != j.version.frame)
        return false;
    auto old = state.table;
    if (j.table)
        state.table = j.table;
    if (state.table != old)
        slots.release(old);
    state.cam = j.req.cam;
    state.frame = j.req.frame;
    state.epoch = j.req.epoch;
    state.age = j.initial ? 1 : state.age + 1;
    state.target = j.choice.action == 'R' ? -1 : j.choice.target;
    state.credit = j.choice.credit;
    state.busy = false;
    j.after = state.table ? state.table->gpu : -1;
    j.useful = state.table ? state.table->useful() : 0;
    return true;
}

static void checkPublication(Farm &farm) {
    Slots slots(farm);
    State s;
    s.busy = true;
    s.pending = {5, 2, 17, 9};
    auto origin = s.table = slots.reserve(0, 0);
    Task j;
    j.req = {5, 17, 2, 1, {}};
    j.table = slots.reserve(3, 0);
    for (Version bad : {Version{4, 2, 17, 9}, {5, 1, 17, 9}, {5, 2, 16, 9}, {5, 2, 17, 8}}) {
        j.version = bad;
        require(!publish(s, j, slots) && s.table == origin && s.busy, "stale publication");
    }
    slots.release(j.table);
    j.version = s.pending;
    j.table = slots.reserve(1, 0);
    require(publish(s, j, slots) && j.after == 1 && !slots.held[0] && !slots.held[3], "bad handoff");
    require(!publish(s, j, slots), "duplicate completion");
}

struct Queue {
    deque<int> pending;
    double sum = 0, started = 0;
    atomic<int> active{-1};
    exception_ptr failure;
    thread worker;

    double wait(double now, const Jobs &jobs) const {
        if (pending.empty())
            return 0;
        double first = jobs[pending.front()].choice.cost;
        return max(0., sum - min(first, max(0., now - started)));
    }
    void start(double now) {
        started = now;
        active.store(pending.front(), memory_order_release);
    }
};

struct Service {
    Farm &farm;
    Jobs &jobs;
    Queue queues[cards];
    vector<int> order[cards];
    atomic<bool> stop{false};
    atomic<int> ready{0};
    Clock::time_point zero;

    void serve(int g) {
        auto &q = queues[g];
        bindCpu(g);
        selectGpu(g);
        ++ready;
        while (!stop.load(memory_order_relaxed)) {
            int idx = q.active.load(memory_order_acquire);
            if (idx < 0) {
                this_thread::yield();
                continue;
            }
            try {
                auto &j = jobs[idx];
                auto op = operation(j.choice.action);
                j.begin = elapsed(zero);
                for (int rep = 0; rep < j.repeats; ++rep) {
                    auto s = farm[g].draw(op, j.req.cam, j.table, false, j.prior);
                    j.sample.ms += s.ms;
                    j.sample.gpuMs += s.gpuMs;
                }
                j.finish = elapsed(zero);
            } catch (...) {
                q.failure = current_exception();
            }
            q.active.store(-1, memory_order_release);
        }
    }

    Service(Farm &farm, Jobs &jobs) : farm(farm), jobs(jobs) {
        for (int g = 0; g < cards; ++g) {
            order[g].reserve(jobs.size());
            queues[g].worker = thread([this, g] { serve(g); });
        }
        while (ready != cards)
            this_thread::yield();
        zero = Clock::now() + chrono::milliseconds(2) -
               chrono::duration_cast<Clock::duration>(chrono::duration<double, milli>(jobs[0].req.arrival));
    }

    void join() {
        stop = true;
        for (auto &q : queues)
            if (q.worker.joinable())
                q.worker.join();
    }
    ~Service() { join(); }

    void submit(int i) {
        auto &j = jobs[i];
        int g = j.choice.gpu;
        auto &q = queues[g];
        order[g].push_back(i);
        q.pending.push_back(i);
        q.sum += j.choice.cost;
        j.queued = elapsed(zero);
        if (q.pending.size() == 1)
            q.start(j.queued);
    }

    int poll(int g) {
        auto &q = queues[g];
        if (q.pending.empty() || q.active.load(memory_order_acquire) != -1)
            return -1;
        if (q.failure)
            rethrow_exception(q.failure);
        int i = q.pending.front();
        q.pending.pop_front();
        q.sum -= jobs[i].choice.cost;
        if (!q.pending.empty())
            q.start(elapsed(zero));
        else
            q.sum = 0;
        return i;
    }

    // Replay the exact per-GPU FIFO and slot assignments. No timed operation uses a remote buffer.
    void audit() {
        join();
        parallel([&](int g) {
            for (int i : order[g]) {
                const auto &j = jobs[i];
                if (j.req.user < 0)
                    continue;
                try {
                    farm[g].draw(operation(j.choice.action), j.req.cam, j.table, true, j.prior);
                } catch (...) {
                    cerr << "audit user=" << j.req.user << " frame=" << j.req.frame << '\n';
                    throw;
                }
            }
        });
    }
};

static void writeLog(const Jobs &jobs, const string &file) {
    ofstream log(file);
    log << "user,frame,epoch,zoom,arrival,deadline,dispatch,queued,start,finish,commit,gpu,action,before,"
           "after,"
           "initial,target,old_target,increment,threshold,credit,guard,cost,q0,q1,q2,q3,rooms,service_ms,"
           "gpu_ms,table_bytes,reserved_bytes,version,repeats,key_diff,color_diff\n";
    log << fixed << setprecision(9);
    for (auto &j : jobs) {
        auto &r = j.req;
        auto &a = j.choice;
        log << r.user << ',' << r.frame << ',' << r.epoch << ',' << r.zoom << ',' << r.arrival << ','
            << r.deadline << ',' << j.dispatch << ',' << j.queued << ',' << j.begin << ',' << j.finish << ','
            << j.commit << ',' << a.gpu << ',' << a.action << ',' << j.before << ',' << j.after << ','
            << j.initial << ',' << a.target << ',' << j.previousTarget << ',' << a.increment << ','
            << a.threshold << ',' << a.credit << ',' << a.guard << ',' << a.cost << ',';
        for (auto w : j.waits)
            log << w << ',';
        for (auto room : j.room)
            log << room;
        log << ',' << j.sample.ms << ',' << j.sample.gpuMs << ',' << j.useful << ',' << j.held << ','
            << j.version.ticket << ',' << j.repeats << (r.user < 0 ? ",,\n" : ",0,0\n");
    }
    require(bool(log.flush()), "write failed: " + file);
}

static void replay(Farm &farm, Jobs &jobs, const Policy &policy, const Calibration &costs, int users) {
    Slots slots(farm);
    vector<State> sessions(users);
    Service service(farm, jobs);
    unsigned long long ticket = 0;
    int ordinal = 0;
    auto dispatch = [&](State &s) {
        int i = s.backlog.front();
        s.backlog.pop_front();
        auto &j = jobs[i];
        auto &r = j.req;
        require(
            !s.busy && r.frame == s.frame + 1 &&
                (r.epoch == s.epoch + 1 || (s.frame >= 0 && r.epoch == s.epoch && sameView(r.cam, s.cam))),
            "invalid session order");
        j.dispatch = elapsed(service.zero);
        j.initial = r.epoch != s.epoch;
        j.prior = s.cam;
        if (j.initial) {
            slots.release(s.table);
            s.table = nullptr;
            s.target = -1;
            s.credit = 0;
        }
        j.before = s.table ? s.table->gpu : -1;
        j.previousTarget = s.target;
        int bin = policy.rule == "light" ? 2 : binFor(r.zoom);
        for (int g = 0; g < cards; ++g) {
            j.waits[g] = service.queues[g].wait(j.dispatch, jobs);
            j.room[g] = !slots.free[g][bin].empty();
        }
        auto &a = j.choice;
        a = decide(policy, s, r, costs[binFor(r.zoom)], j.waits, j.room, r.deadline - j.dispatch, j.warm,
                   ordinal++);
        if (operation(a.action) == Op::Build || a.action == 'L')
            j.table = slots.reserve(a.gpu, bin);
        if (a.action == 'H' || a.action == 'E')
            j.table = s.table;
        j.held = slots.held[a.gpu];
        j.version = s.pending = {r.user, r.epoch, r.frame, ++ticket};
        s.busy = true;
        service.submit(i);
    };
    size_t arrivals = 0, finished = 0;
    while (finished < jobs.size()) {
        for (int g = 0; g < cards; ++g) {
            int i = service.poll(g);
            if (i < 0)
                continue;
            auto &j = jobs[i];
            ++finished;
            if (j.req.user < 0) {
                j.commit = elapsed(service.zero);
                continue;
            }
            auto &s = sessions.at(j.req.user);
            require(publish(s, j, slots), "invalid completion");
            j.commit = elapsed(service.zero);
            if (!s.backlog.empty())
                dispatch(s);
        }
        if (arrivals == jobs.size() || jobs[arrivals].req.arrival > elapsed(service.zero)) {
            this_thread::yield();
            continue;
        }
        int i = int(arrivals++);
        auto &j = jobs[i];
        if (j.req.user < 0) {
            j.dispatch = elapsed(service.zero);
            service.submit(i);
        } else {
            auto &s = sessions.at(j.req.user);
            s.backlog.push_back(i);
            if (!s.busy)
                dispatch(s);
        }
    }
    for (auto &s : sessions) {
        require(s.backlog.empty() && !s.busy, "outstanding work at shutdown");
        slots.release(s.table);
    }
    for (int g = 0; g < cards; ++g)
        require(!slots.held[g] && !service.order[g].empty(), "resource leak or unused GPU");
    service.audit();
}

static void online(Farm &farm, const vector<Trace> &traces, const string &out) {
    Calibration costs{};
    ifstream input(out + "/costs.txt");
    for (auto &c : costs) {
        for (auto v : {&c.hot, &c.direct, &c.build, &c.delayed, &c.rebuild, &c.lightStart, &c.lightEdit}) {
            input >> *v;
            require(input && isfinite(*v) && *v > 0, "missing or invalid calibration");
        }
    }
    ifstream plan(out + "/plan.txt");
    double backgroundMs;
    input >> backgroundMs;
    require(input && isfinite(backgroundMs) && backgroundMs > 0, "missing external load cost");
    int users = 0;
    plan >> users;
    require(users > 0 && users % 8 == 0, "expected groups of eight sessions");
    parallel([&](int g) {
        auto &r = farm[g];
        for (int i = 0; i < min(22, users / 4 + 2); ++i) {
            r.addSlot(0);
            r.addSlot(1);
        }
        for (int i = 0; i < users / 2; ++i)
            r.addSlot(2);
    });
    checkPublication(farm);
    bindCpu(cards);
    string name, rule;
    int runs = 0;
    while (plan >> name >> rule) {
        require(name.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") == string::npos,
                "invalid schedule name");
        Policy policy(rule);
        auto jobs = readJobs(traces, out + "/" + name + ".txt", backgroundMs);
        cerr << "replay " << name << ' ' << rule << " (" << jobs.size() << " requests)\n";
        // Pre-warm all devices equally, discard logical state before opening the arrival window.
        parallel([&](int g) {
            auto &r = farm[g];
            auto &t = traces.front();
            for (int i = 0; i < 10; ++i) {
                r.draw(Op::Build, t.frames[i], &r.slots[binFor(t.zoom)], false);
                r.draw(Op::Direct, t.frames[i], nullptr, false);
            }
        });
        replay(farm, jobs, policy, costs, users);
        writeLog(jobs, out + "/" + name + "-" + rule + ".csv");
        ++runs;
    }
    require(plan.eof() && runs, "missing run plan");
}
