// Fixed action for each camera stay. The lag selector receives no future length.
// Its clock includes age counting, selection and the same per-view reset as replay.
#define COORD_LIBRARY
#define POLICY_CONTRAST
#include "coord.cu"

constexpr int NVIEWS = 24, NSTEPS = 360, NCAL = 3, NMETHODS = 4, NARMS = 7;
constexpr unsigned RESERVE = 1u << 25;
static const array<string, NARMS> names = {"V", "final", "list", "sorted", "lag", "known", "replay"};
using Budget = array<double, NMETHODS>;
struct Pricing {
    Budget first{}, update{};
    int choose(int dwell) const {
        int best = 0;
        for (int i = 1; i < NMETHODS; i++)
            if (first[i] + (dwell - 1) * update[i] < first[best] + (dwell - 1) * update[best])
                best = i;
        return best;
    }
};
struct Causal {
    int selected = -1, view = -1, age = 0;
    int tick(const Pricing &prices, bool newView, int arm, const int *spans, const int *replay) {
        if (newView) {
            view++;
            if (arm < NMETHODS)
                selected = arm;
            else if (arm == 4)
                selected = prices.choose(max(age, 1));
            else if (arm == 5)
                selected = prices.choose(spans[view]);
            else
                selected = replay[view];
            age = 0;
        }
        age++;
        return selected;
    }
};
static double median3(double a, double b, double c) {
    return max(min(a, b), min(max(a, b), c));
}

int main(int argc, char **argv) {
    try {
        require(argc == 7, "policy cells trace cases costs wall audit");
        ifstream f(argv[1], ios::ate | ios::binary);
        auto bytes = long(f.tellg());
        require(bytes > 0 && bytes % sizeof(Cell) == 0 && bytes / sizeof(Cell) < 1000000000, "file size");
        vector<Cell> data(bytes / sizeof(Cell));
        f.seekg(0);
        f.read((char *)data.data(), bytes);
        require(bool(f), "data");
        vector<int> groups, hist(133);
        for (auto c : data)
            hist.at(1 + c.loc / (DX * DY))++;
        for (int i = 1; i <= 132; i++)
            if (hist[i] >= 100000)
                groups.push_back(i);
        Bench b(data, 4);
        b.parallelLists = true;
        vector<Plan> plans;
        for (int i = 0; i < NMETHODS; i++)
            plans.emplace_back(names[i]);
        Pricing prices[5]{};
        ifstream costs(argv[4]);
        for (int z : {1, 4})
            for (int m = 0; m < NMETHODS; m++) {
                int zoom;
                string name;
                require(bool(costs >> zoom >> name >> prices[z].first[m] >> prices[z].update[m]), "costs");
                require(zoom == z && name == names[m] && prices[z].first[m] > 0 && prices[z].update[m] > 0,
                        "pricing");
            }
        // Allocation is uniform across methods. No view-dependent pool size
        // is inferred from study inputs. All contents are rebuilt at each cut.
        for (int g = 0; g < 4; g++) {
            selectGpu(g);
            auto &l = b.lists[g];
            l.offset = (unsigned *)allocateGpu(4ull * (N + 1));
            l.cursor = (unsigned *)allocateGpu(4ull * (N + 1));
            l.sizeHost = (unsigned *)allocatePinned(4);
            CU(cub::DeviceScan::ExclusiveSum(nullptr, l.scratch, l.cursor, l.offset, N + 1, b.gpu[g].stream));
            l.temp = allocateGpu(l.scratch);
            l.capacity = RESERVE;
            l.pool = (Fragment *)allocateGpu(16ull * RESERVE);
            cerr << "gpu=" << g << " candidate_workspace=" << l.bytes() << "\n";
        }
        selectGpu(0);
        auto gold = (Key *)allocateGpu(12ull * NSTEPS * N);
        auto err = (unsigned *)allocateGpu(4);
        ofstream wall(argv[5]), audit(argv[6]);
        ifstream cases(argv[3]);
        require(wall.good() && audit.good() && cases.good(), "csv");
        cout << "trace,round,method,frame,view,age,selected,phase,ms,payload,index,control,wrong\n"
             << fixed << setprecision(6);
        audit << "trace,method,frame,gpu,selected,clusters,fragments,csr_bytes\n";
        wall << fixed << setprecision(6);
        string name;
        int zoom = 0, length = 0;
        while (cases >> name >> zoom >> length) {
            require(length == NSTEPS && (zoom == 1 || zoom == 4), "trace");
            auto frames = trace(argv[2], name, "W6", NSTEPS);
            vector<Camera> cams;
            int view = -1, spans[NVIEWS]{}, replay[NVIEWS]{};
            Budget cal[NCAL][NVIEWS]{};
            for (auto &x : frames) {
                if (x.action == "new_view")
                    view++;
                require(view >= 0 && view < NVIEWS, "cut sequence");
                spans[view]++;
                cams.push_back(camera(x, zoom, groups));
            }
            require(view == NVIEWS - 1, "view count");
            b.useBoxes = false;
            for (int i = 0; i < NSTEPS; i++) {
                auto img = b.draw(cams[i], 1, 0, true, true);
                CU(cudaMemcpy(gold + 3ull * N * i / 2, img.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
            CU(cudaDeviceSynchronize());
            b.useBoxes = true;
            for (int rep = -NCAL; rep <= NARMS; rep++) {
                if (rep == 0)
                    for (int j = 0; j < NVIEWS; j++) {
                        Budget times{};
                        for (int i = 0; i < NMETHODS; i++)
                            times[i] = median3(cal[0][j][i], cal[1][j][i], cal[2][j][i]);
                        replay[j] = min_element(times.begin(), times.end()) - times.begin();
                    }
                int methods = rep < 0 ? NMETHODS : NARMS;
                for (int j = 0; j < methods; j++) {
                    int arm = (j + (rep < 0 ? rep + NCAL : rep)) % methods;
                    cerr << name << " " << rep << " " << names[arm] << "\n";
                    auto step = [&](Causal &state, int i) {
                        bool cut = frames[i].action == "new_view";
                        int id = state.tick(prices[zoom], cut, arm, arm == 5 ? spans : nullptr,
                                            arm == 6 ? replay : nullptr);
                        return b.frame(cams[i], plans[id], cut, cut);
                    };
                    b.audit = false;
                    Causal warm;
                    step(warm, 0);
                    for (int k = 1; k < 8; k++)
                        b.frame(cams[0], plans[warm.selected], false, false);
                    b.audit = rep == 0;
                    Causal state;
                    for (int i = 0; i < NSTEPS; i++) {
                        auto t = Clock::now();
                        Image img = step(state, i);
                        double ms = elapsed(t);
                        if (rep < 0)
                            cal[rep + NCAL][state.view][arm] += ms;
                        int selected = state.selected;
                        auto &s = b.row;
                        if (b.audit) {
                            b.readout(name, plans[selected], i);
                            for (int g = 0; g < 4; g++) {
                                selectGpu(g);
                                require(b.lists[g].capacity == RESERVE, "capacity grew");
                                Key work[2];
                                CU(cudaMemcpy(work, b.gpu[g].work, 16, cudaMemcpyDeviceToHost));
                                audit << name << "," << names[arm] << "," << i << "," << g << ","
                                      << names[selected] << "," << work[0] << "," << work[1] << ","
                                      << b.lists[g].bytes() << "\n";
                            }
                        }
                        selectGpu(0);
                        auto ref = imageAt(gold + 3ull * N * i / 2, 0, N);
                        CU(cudaMemset(err, 0, 4));
                        comparePixels<<<N / 256, 256>>>(ref, img, err);
                        unsigned bad;
                        CU(cudaMemcpy(&bad, err, 4, cudaMemcpyDeviceToHost));
                        require(!bad, "policy mismatch");
                        cout << name << "," << rep << "," << names[arm] << "," << i << "," << state.view
                             << "," << state.age << "," << names[selected] << "," << s.phase << "," << ms
                             << "," << s.payload << "," << s.index << "," << s.control << "," << bad << "\n";
                    }
                    cout.flush();
                    if (rep > 0) {
                        Causal continuous;
                        auto t = Clock::now();
                        for (int i = 0; i < NSTEPS; i++)
                            step(continuous, i);
                        auto ms = elapsed(t);
                        wall << name << "," << rep << "," << names[arm] << "," << ms << endl;
                    }
                }
            }
        }
        require(cases.eof() && length, "empty or malformed case file");
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 1;
    }
}
