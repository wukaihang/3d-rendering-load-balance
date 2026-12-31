// Count recoverable tiles against independent, unculled full renderings.
// This program measures opportunities. It does not time the proposed scheduler.
#define COORD_LIBRARY
#include "coord.cu"
#include "cag_replay.cuh"

namespace {
constexpr int lengths[] = {1, 5, 10, 15, 30, 90};
constexpr int frames = 180, metrics = 7;
static_assert(B == 32 && W == 1920 && H == 1080);
const char *rules[] = {"first", "change", "rolling", "previous_mask", "distinct"};

// For the last rule keep the two most recent distinct non-background keys
// per pixel. No access to this frame's winners before its evaluation.
__global__ void advance(Key *a, Key *b, const Key *output) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    Key k = output[p];
    if (k != ~Key(0) && k != a[p]) {
        b[p] = a[p];
        a[p] = k;
    }
}

__global__ void countTiles(const Key *a, const Key *b, const Key *truth, unsigned *counts) {
    int t = blockIdx.x;
    bool live = false, differsA = false, differsB = false;
    bool missesA = false, missesB = false, missesBoth = false;
    for (int j = threadIdx.x; j < B * B; j += blockDim.x) {
        int x = t % NX * B + j % B, y = t / NX * B + j / B;
        if (x >= W || y >= H) continue;
        int p = y * W + x;
        Key k = truth[p];
        bool da = !a || a[p] != k;
        bool db = !b || b[p] != k;
        differsA |= da;
        differsB |= db;
        if (k == ~Key(0)) continue;
        live = true;
        missesA |= da;
        missesB |= db;
        missesBoth |= da && db;
    }
    int flags = __syncthreads_or(live);
    int exactA = !__syncthreads_or(differsA);
    int exactB = !__syncthreads_or(differsB);
    int fromA = !__syncthreads_or(missesA);
    int fromB = !__syncthreads_or(missesB);
    int mix = !__syncthreads_or(missesBoth);
    if (!threadIdx.x && flags) {
        atomicAdd(counts, 1u);
        atomicAdd(counts + 1, exactA || exactB);
        atomicAdd(counts + 2, fromA);
        atomicAdd(counts + 3, fromB);
        atomicAdd(counts + 4, fromA || fromB);
        atomicAdd(counts + 5, mix);
        atomicAdd(counts + 6, mix && !fromA && !fromB);
    }
}

bool sameHidden(const Camera &a, const Camera &b) {
    return equal(begin(a.hidden), end(a.hidden), begin(b.hidden));
}
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 5, "usage: history_trace cells.bin trace.csv P1|P4|Q1|Q4 out.csv");
        string view = argv[3];
        require(view == "P1" || view == "P4" || view == "Q1" || view == "Q4", "view");
        selectGpu(0);
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        require((data.size() == 83769368 || data.size() == 63640230) && groups.size() >= 4,
                "expected REGIS or G_08_01 geometry");
        const Plan plan("sortedH");
        Bench engine(data, 1, &plan);
        auto *gold = static_cast<Key *>(allocateGpu(12ull * N * frames));
        auto *recent = static_cast<Key *>(allocateGpu(16ull * N));
        vector<unsigned> rows(frames * size(rules) * metrics);
        auto *counts = static_cast<unsigned *>(allocateGpu(rows.size() * sizeof(unsigned)));
        ofstream log(argv[4]);
        log << "view,dwell,frame,rule,age,first,second,active,exact_one,from_a,from_b,single,pair,extra\n";
        for (int dwell : lengths) {
            Sequence seq(argv[2], "new" + view + "d" + to_string(dwell), view[1] - '0', groups);
            seq.prepare(engine, gold);
            CU(cudaMemset(counts, 0, rows.size() * sizeof(unsigned)));
            vector<pair<int, int>> refs;
            int first = -1, changed = -1, lastOther = -1;
            for (int i = 0; i < frames; ++i) {
                if (seq.force[i]) {
                    first = i;
                    changed = lastOther = -1;
                    CU(cudaMemset(recent, 255, 16ull * N));
                }
                int age = i - first;
                require(age == i % dwell, "unexpected view boundary");
                auto keys = [&](int j) -> const Key * {
                    require(j < i && (j == -1 || j >= first), "noncausal source");
                    return j < 0 ? nullptr : seq.reference(j).keys;
                };
                auto record = [&](int a, int b, bool local = false) {
                    const Key *l = local ? recent : keys(a);
                    const Key *r = local ? recent + N : keys(b);
                    countTiles<<<NT, 256>>>(l, r, seq.reference(i).keys, counts + metrics * refs.size());
                    refs.emplace_back(a, b);
                };
                record(age ? first : -1, age > 1 ? first + 1 : -1);
                record(age ? first : -1, changed);
                record(age ? i - 1 : -1, age > 1 ? i - 2 : -1);
                record(age ? i - 1 : -1, lastOther);
                record(-1, -1, true);
                if (age && changed < 0 && !sameHidden(seq.cams[first], seq.cams[i])) changed = i;
                if (age && !sameHidden(seq.cams[i - 1], seq.cams[i])) lastOther = i - 1;
                advance<<<N / 256, 256>>>(recent, recent + N, seq.reference(i).keys);
            }
            CU(cudaGetLastError());
            CU(cudaMemcpy(rows.data(), counts, rows.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < refs.size(); ++j) {
                int i = j / size(rules);
                const auto *v = rows.data() + j * metrics;
                require(v[1] <= v[4] && v[4] <= v[5] && v[5] <= v[0] && v[4] + v[6] == v[5],
                        "inconsistent oracle counts");
                require(v[0] == rows[i * size(rules) * metrics] && (i % dwell || !v[5]), "view reset");
                log << view << ',' << dwell << ',' << i << ',' << rules[j % size(rules)] << ','
                    << i % dwell << ',' << refs[j].first << ',' << refs[j].second;
                for (int k = 0; k < metrics; ++k) log << ',' << v[k];
                log << '\n';
            }
            log.flush();
            require(log.good(), "output failure");
        }
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
