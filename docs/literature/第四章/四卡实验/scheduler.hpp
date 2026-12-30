#pragma once

// The controller sees only the head request of each session and current reservations.
using Waits = array<double, cards>;
using Rooms = array<bool, cards>;

struct Costs {
    double hot, direct, build, delayed, rebuild, lightStart, lightEdit;
};

struct State {
    int epoch = 0, frame = -1, age = 0;
    Camera cam{};
    Slot *table = nullptr;
    int target = -1;
    double credit = 0;
    Version pending{};
    deque<int> backlog;
    bool busy = false;
};

struct Choice {
    char action;
    int gpu;
    double cost;
    int target = -1;
    double increment = 0, threshold = 0, credit = 0;
    bool guard = false;
};

struct Policy {
    string rule, admission = "immediate";
    int fixed = 0;
    explicit Policy(string name) {
        auto sep = name.find('_');
        if (sep != string::npos) {
            admission = name.substr(0, sep);
            name = name.substr(sep + 1);
        }
        require(admission == "immediate" || admission == "delay" || admission == "bounded" ||
                    admission == "recover" || admission == "direct",
                "unknown admission");
        if (name == "fixed2" || name == "fixed4" || name == "fixed8")
            fixed = name.back() - '0';
        require(name == "pin" || name == "stay" || name == "move" || name == "greedy" || name == "credit" ||
                    name == "guarded" || name == "history" || name == "light" || name == "round" ||
                    name == "mapped" || name == "shortest" || fixed,
                "unknown rule");
        rule = name;
    }
};

static int fastest(const Waits &q, const Rooms &room, int exclude = -1) {
    int best = -1;
    for (int g = 0; g < cards; ++g)
        if (room[g] && g != exclude && (best < 0 || q[g] < q[best]))
            best = g;
    return best;
}

// Empirical residual life from equal numbers of 15- and 180-frame E2 traces.
// One 15-frame trace contributes twelve completed views per one long view.
static double remaining(int age) {
    return age <= 15 ? (12. * (16 - age) + (181 - age)) / 13 : max(1, 181 - age);
}

static Choice decide(const Policy &policy, const State &state, const Request &req, const Costs &c,
                     const Waits &q, const Rooms &room, double slack, int warm, int sequence) {
    const auto &rule = policy.rule;
    const bool start = req.epoch != state.epoch;
    const int owner = start || !state.table ? -1 : state.table->gpu;
    constexpr Rooms all{true, true, true, true};
    if (warm >= 0) {
        require((owner < 0 && room[warm]) || owner == warm, "invalid fixed pre-roll");
        return owner < 0 ? Choice{'B', warm, c.build} : Choice{'H', warm, c.hot};
    }
    if (rule == "round")
        return {'V', sequence % cards, c.direct};
    if (rule == "mapped")
        return {'V', req.user % cards, c.direct};
    if (rule == "shortest")
        return {'V', fastest(q, all), c.direct};
    if (rule == "light") {
        int g = owner < 0 ? fastest(q, room) : owner;
        require(g >= 0, "light baseline exceeds capacity");
        return owner < 0 ? Choice{'L', g, c.lightStart} : Choice{'E', g, c.lightEdit};
    }
    if (owner < 0) {
        Choice v{'V', fastest(q, all), c.direct};
        int g = fastest(q, room);
        if (g < 0 || policy.admission == "direct")
            return v;
        Choice b{start ? 'B' : 'A', g, start ? c.build : c.delayed};
        double finish = q[g] + b.cost;
        if (policy.admission == "immediate" || finish <= slack)
            return b;
        if (policy.admission == "recover" && q[v.gpu] + v.cost > slack)
            return b;
        if (policy.admission == "bounded") {
            v.increment = max(0., q[v.gpu] + v.cost - q[g] - c.hot);
            v.threshold = max(0., b.cost - c.hot);
            v.credit = (start ? 0 : state.credit) + v.increment;
            if (v.credit >= v.threshold)
                return b;
        }
        return v;
    }
    Choice home{'H', owner, c.hot};
    double h = q[owner] + c.hot;
    if (rule == "pin" || (rule == "guarded" && h <= slack))
        return home;
    int d = fastest(q, all, owner);
    Choice keep = rule != "move" && q[d] + c.direct < h ? Choice{'D', d, c.direct} : home;
    const double f = q[keep.gpu] + keep.cost;
    int g = fastest(q, room, owner);
    if (rule == "stay" || g < 0)
        return keep;
    Choice move{'R', g, c.rebuild};
    double m = q[g] + c.rebuild;
    if (rule == "guarded" && min(f, m) > slack)
        return home;
    if (m < f)
        return move;
    if (rule == "greedy" || rule == "move")
        return keep;
    double delta = f - (q[g] + c.hot);
    if (delta <= 0.)
        return keep;
    keep.target = g;
    keep.increment = policy.fixed ? 1. : delta;
    keep.threshold = policy.fixed ? double(policy.fixed) : max(0., c.rebuild - c.hot);
    double sum = keep.increment + (state.target == g ? state.credit : 0.);
    if (rule == "history")
        sum = remaining(state.age + 1) * delta;
    bool due = sum >= keep.threshold;
    keep.guard = due && f <= slack && slack < m;
    if (due && !keep.guard) {
        move.increment = keep.increment;
        move.threshold = keep.threshold;
        move.target = g;
        return move;
    }
    if (rule != "history")
        keep.credit = min(sum, keep.threshold);
    return keep;
}

static Op operation(char action) {
    switch (action) {
    case 'L':
        return Op::LightStart;
    case 'E':
        return Op::LightEdit;
    case 'H':
        return Op::Hot;
    case 'B':
    case 'R':
    case 'A':
        return Op::Build;
    case 'V':
    case 'D':
    case 'X':
        return Op::Direct;
    default:
        throw runtime_error("invalid action");
    }
}
