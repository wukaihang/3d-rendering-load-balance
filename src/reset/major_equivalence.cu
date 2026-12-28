// Synthetic correctness checks only. The generated list pool and its CPU
// oracle do not use the GPU fragment generator. No performance measurements.
#define COORD_LIBRARY
#include "coord.cu"
#include <random>
#include <cstring>

static void checkIntervals(const string &dst) {
    selectGpu(0);
    constexpr unsigned count = 256;
    vector<unsigned> offsets(1, 0);
    vector<Fragment> original;
    mt19937 gen(729013);
    for (unsigned p = 0; p < count; ++p) {
        // Mix all three execution paths in each warp.
        const unsigned specials[] = {0, 1, 2, 4, 7, 8, 9, 15, 16, 31, 32, 33, 64, 129, 513, 1025};
        unsigned n = (p & 16) ? (gen() % 160) : specials[p % 16];
        for (unsigned i = 0; i < n; ++i) {
            unsigned id = unsigned(original.size());
            unsigned bits = 0x3f800000u + (gen() % 3);
            float h = float(int(gen() % 9) - 4) * .125f;
            if (i % 7 == 0)
                h = i % 2 ? -0.f : 0.f;
            original.push_back({(Key(bits) << 32) | id, h, int(gen() % 7) + 1});
        }
        // A specified permutation is reproducible with any standard library.
        for (unsigned i = n; i > 1; --i)
            swap(original[offsets.back() + i - 1], original[offsets.back() + gen() % i]);
        offsets.push_back(unsigned(original.size()));
    }
    size_t bytes = sizeof(Fragment) * original.size();
    auto off = (unsigned *)allocateGpu((count + 1) * 4);
    auto pool = (Fragment *)allocateGpu(bytes);
    auto aux = (unsigned *)allocateGpu(count * 4);
    auto result = (Key *)allocateGpu(count * sizeof(Key));
    CU(cudaMemcpy(off, offsets.data(), offsets.size() * 4, cudaMemcpyHostToDevice));
    vector<Fragment> expected = original, actual(original.size());
    for (unsigned p = 0; p < count; ++p)
        sort(expected.begin() + offsets[p], expected.begin() + offsets[p + 1],
             [](Fragment a, Fragment b) { return a.key < b.key; });
    ofstream out(dst + "/intervals.csv");
    out << "interval,length,queries,order_errors,linearH_errors,sorted_errors,sortedH_errors\n";
    vector<Key> check(count), a(count), b(count), c(count);
    vector<unsigned> tests(count);
    ofstream edges(dst+"/threshold.csv");
    edges << "order,nonempty,thresholds,errors\n";
    auto counters=(unsigned*)allocateGpu(8);
    for (bool ordered : {false, true}) {
        CU(cudaMemcpy(pool, original.data(), bytes, cudaMemcpyHostToDevice));
        if (ordered) {
            orderLists<<<1, count>>>(off, pool);
            CU(cudaMemcpy(actual.data(), pool, bytes, cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < actual.size(); ++i)
                require(actual[i].key == expected[i].key && actual[i].group == expected[i].group &&
                            memcmp(&actual[i].h, &expected[i].h, sizeof(float)) == 0,
                        "sorted fragment attributes");
        }
        listMinimum<<<1, count>>>(off, pool, aux);
        CU(cudaMemset(counters,0,8));
        if (ordered) thresholdEdges<true><<<1,count>>>(off,pool,aux,counters);
        else thresholdEdges<false><<<1,count>>>(off,pool,aux,counters);
        unsigned v[2], nonempty=0;
        CU(cudaMemcpy(v,counters,8,cudaMemcpyDeviceToHost));
        for (unsigned i=0;i<count;i++) nonempty+=offsets[i]!=offsets[i+1];
        edges << ordered << "," << nonempty << "," << v[0] << "," << v[1] << "\n";
        require(v[0]==nonempty*3 && !v[1] && edges.good(),"minimum neighbours");
        for (float d : {-1.f, -.5f, nextafterf(0.f, -INFINITY), -0.f, 0.f, nextafterf(0.f, INFINITY), .125f,
                        .5f, 1.f}) {
            for (int mask = 0; mask < 3; ++mask) {
                Camera cam{};
                cam.d = d;
                if (mask)
                    cam.hidden[0] = 1;
                if (mask > 1) {
                    cam.hidden[1] = 4;
                    cam.hidden[2] = 7;
                }
                fill(check.begin(), check.end(), ~Key(0));
                for (unsigned p = 0; p < count; ++p) {
                    for (unsigned i = offsets[p]; i < offsets[p + 1]; ++i) {
                        auto v = original[i];
                        if (v.h <= d && v.group != cam.hidden[0] && v.group != cam.hidden[1] &&
                            v.group != cam.hidden[2])
                            check[p] = min(check[p], v.key);
                    }
                    if (ordered)
                        ++tests[p];
                }
                auto read = [&](vector<Key> &values) {
                    CU(cudaMemcpy(values.data(), result, count * sizeof(Key), cudaMemcpyDeviceToHost));
                    require(values == check, "interval query against CPU oracle");
                };
                if (ordered) {
                    firstEligible<false><<<1, count>>>(cam, off, pool, result, nullptr);
                    read(b);
                    firstEligible<false, true><<<1, count>>>(cam, off, pool, result, nullptr, aux);
                    read(c);
                } else {
                    firstEligible<false, true, false><<<1, count>>>(cam, off, pool, result, nullptr, aux);
                    read(a);
                }
            }
        }
    }
    for (unsigned p = 0; p < count; ++p)
        out << p << "," << offsets[p + 1] - offsets[p] << "," << tests[p] << ",0,0,0,0\n";
    require(out.good(), "interval output");
    CU(cudaFree(off));
    CU(cudaFree(pool));
    CU(cudaFree(aux));
    CU(cudaFree(result));
    CU(cudaFree(counters));
}

static void checkFrames(const string &dst) {
    // All four partitions project to the same pixel. Repeated cells have
    // different triangle IDs. The two middle layers include an exact tie.
    vector<Cell> data;
    for (int g = 0; g < 4; ++g) {
        float z = g == 0 ? 300 : g == 1 ? 100 : 200;
        unsigned loc = (g * DY + DY / 2) * DX + DX / 2;
        data.insert(data.end(), CLUSTER, Cell{loc, z, z, z, z});
    }
    Bench bench(data, 4);
    bench.audit = true;
    Camera cam{{0, 2200, 0}, {2200, 0, 0}, {0, 0, 1}, {0, 0, 1}, 1, W, H, {}};
    vector<Camera> cases;
    vector<int> winner;
    auto add = [&](int id) {
        cases.push_back(cam);
        winner.push_back(id);
    };
    add(0);
    cam.hidden[0] = 2;
    add(0);
    cam.hidden[1] = 1;
    add(2);
    cam.hidden[0] = 3;
    cam.hidden[2] = 4;
    add(1);
    cam.hidden[0] = 0;
    add(2);
    cam.hidden[0] = 3;
    add(1);
    cam.d = nextafterf(100.f / Scale, -INFINITY);
    add(-1);
    cam.d = 100.f / Scale;
    add(1);
    cam.d = nextafterf(cam.d, INFINITY);
    add(1);
    cam.eye = {0, 0, -1};
    add(1);
    add(1); // identical input
    fill(begin(cam.hidden), end(cam.hidden), 0);
    cam.d = -2;
    add(-1);
    cam.d = 2;
    add(1);
    constexpr unsigned px = H / 2 * W + W / 2;
    auto gold = (Key *)allocateGpu(12ull * cases.size() * N);

    vector<Key> keys(cases.size());
    bench.useBoxes = false;
    for (unsigned i = 0; i < cases.size(); ++i) {
        auto img = bench.draw(cases[i], 1, 0, true, true);
        CU(cudaMemcpy(gold + 3ull * N * i / 2, img.keys, 12ull * N, cudaMemcpyDeviceToDevice));
        CU(cudaMemcpy(&keys[i], img.keys + px, sizeof(Key), cudaMemcpyDeviceToHost));
        require(winner[i] < 0 ? keys[i] == ~Key(0) : unsigned(keys[i]) == 2u * winner[i] * CLUSTER,
                "reference tie or background");
    }
    require(keys[8] != keys[9] && unsigned(keys[8]) == unsigned(keys[9]), "same ID changed depth");
    bench.useBoxes = true;
    ofstream out(dst + "/equivalence.csv");
    out << "method,frame,phase,pixels,expected_key,actual_key,errors,local,remote,global_key,color\n";
    for (auto name :
         {"V",      "DU",      "incV",  "fullID", "idDU",   "sDU",    "inc",    "matched", "dense",
          "sparse", "K11",     "joint", "final",  "direct", "copyID", "tiles",  "list",    "listH",
          "sorted", "sortedH", "top2",  "top4",   "top4H",  "top4C",  "top4HC", "finalC"}) {
        Plan p(name);
        for (unsigned i = 0; i < cases.size(); ++i) {
            auto img = bench.frame(cases[i], p, !i, !i);
            bench.readout("ties", p, i);
            Key got;
            auto ref = imageAt(gold + 3ull * N * i / 2, 0, N);
            auto err = verifyImage<true>(ref,img,bench.auditErrors[0],"equivalence",0);
            CU(cudaMemcpy(&got, img.keys + px, sizeof(Key), cudaMemcpyDeviceToHost));
            auto &r=bench.row;
            bool processed=r.phase!="same";
            bool cache=p.sparse || p.name=="DU" || p.name=="inc";
            out << name << "," << i << "," << r.phase << "," << N << "," << keys[i] << "," << got
                << "," << err.keys+err.colors << "," << audited(r.local,0,4,processed)
                << "," << audited(r.remote,1,4,processed && cache && p.name!="direct")
                << "," << err.keys << "," << err.colors << "\n";
            out.flush();
            require(got == keys[i] && out.good(), "frame winner or color mismatch");
        }
    }
    // Change the clipping normal without moving the camera. Then force
    // unculled drawing and resume the original route without an explicit reset.
    vector<Camera> next{cases[0],cases[0],cases[2],cases[3],cases[3],cases[6],cases[6],cases[0]};
    for (unsigned i=1;i<next.size();i++) next[i].n={1,0,0};
    bench.useBoxes=false;
    for (unsigned i=0;i<next.size();i++) {
        auto ref=bench.draw(next[i],1,0,true,true);
        CU(cudaMemcpy(gold+3ull*N*i/2,ref.keys,12ull*N,cudaMemcpyDeviceToDevice));
    }
    bench.useBoxes=true;
    ofstream fallback(dst+"/fallback.csv");
    fallback<<"method,frame,cards,fallback,moved,local,remote,global_key,color\n";
    for (auto name: {"final","finalC","sortedH","listH","top4HC"}) {
        Plan plan(name);
        for (unsigned i=0;i<next.size();i++) {
            bench.cards=i==5 ? 1 : i==6 ? 2 : 4;
            bench.forceFull=i==2 || i==3;
            if (i==7) bench.invalidateLayout();
            auto img=bench.frame(next[i],plan,!i,false);
            auto ref=imageAt(gold+3ull*N*i/2,0,N);
            auto err=verifyImage<true>(ref,img,bench.auditErrors[0],"fallback",0);
            auto &r=bench.row;
            require(r.fallback==bench.forceFull && (r.moved || i==3),"history invalidation");
            fallback<<name<<","<<i<<","<<bench.cards<<","<<r.fallback<<","<<r.moved<<","
                    <<audited(r.local,0,bench.cards,true)<<","
                    <<audited(r.remote,1,bench.cards,!r.fallback && bench.cards>1)<<","
                    <<err.keys<<","<<err.colors<<"\n";
        }
    }
    require(fallback.good(),"fallback log");
}

static void checkDomain(const string &dst) {
    ofstream out(dst+"/domain.csv");
    out<<"test,expected_rejection,rejected\n";
    auto test=[&](string label,bool reject,auto fn) {
        bool rejected=false;
        try { fn(); } catch(const exception &) { rejected=true; }
        out<<label<<","<<reject<<","<<rejected<<"\n";
        require(reject==rejected,label);
    };
    test("max_ID",false,[]{checkedCellCount(INT_MAX-CLUSTER);});
    test("reserved_ID",true,[]{checkedCellCount(1ull<<31);});
    test("no_cells",true,[]{checkedCellCount(0);});
    test("valid_layer",false,[]{checkCell({131u*DX*DY,0,0,0,0});});
    test("layer_133",true,[]{checkCell({132u*DX*DY,0,0,0,0});});
    test("nonfinite",true,[]{checkCell({0,0,0,NAN,0});});
    test("grid_edge",true,[]{checkCell({DX-1,0,0,0,0});});
    test("normal_zero",true,[]{validateNormal({});});
    test("normal_inf",true,[]{validateNormal({1,INFINITY,1});});
    test("label",true,[]{auto f=basic(); f.hidden[0]=1999; camera(f,1,{1,2,3,4});});
    test("missing_mapping",true,[]{auto f=basic(); f.hidden[0]=1; camera(f,1,{1,2,3});});
    test("direct",false,[]{auto f=basic(); parseThreshold(f,"d:bf800000"); require(camera(f,1,{}).d==-1,"direct");});
    test("direct_nan",true,[]{auto f=basic(); parseThreshold(f,"d:7fc00000");});
    test("bad_fraction",true,[]{auto f=basic(); parseThreshold(f,"1.001");});
    test("invalid_angle",true,[]{auto f=basic(); f.az=INFINITY; camera(f,1,{});});
    test("run_32",false,[]{require(validRun((1u<<27)-32,32,1u<<27),"run");});
    test("run_last",false,[]{require(validRun((1u<<27)-1,1,1u<<27),"run");});
    test("run_overflow",true,[]{require(validRun(1u<<27,1,(1u<<27)+1),"run");});
    test("run_cross",true,[]{require(validRun(31,2,64),"run");});
    test("run_end",true,[]{require(validRun(32,2,33),"run");});
    test("run_long",true,[]{require(validRun(0,33,64),"run");});
    test("run_empty",true,[]{require(validRun(1,0,32),"run");});
    test("pool_empty",false,[]{checkedPoolSize(0);});
    test("pool_last",false,[]{checkedPoolSize(UINT_MAX);});
    test("pool_overflow",true,[]{checkedPoolSize(1ull<<32);});
    auto counts=(unsigned*)allocateGpu(N*4ull);
    auto total=(Key*)allocateGpu(8);
    unsigned x[]={UINT_MAX-1u,1,1};
    CU(cudaMemset(counts,0,N*4ull));
    CU(cudaMemset(total,0,8));
    CU(cudaMemcpy(counts,x,sizeof(x),cudaMemcpyHostToDevice));
    sumCounts64<<<N/256,256>>>(counts,total);
    Key sum=0;
    CU(cudaMemcpy(&sum,total,8,cudaMemcpyDeviceToHost));
    require(sum==(1ull<<32),"wide reduction");
    test("device_overflow",true,[&]{checkedPoolSize(sum);});
    CU(cudaFree(counts));
    CU(cudaFree(total));
    for (auto s: {"H1|F30|F38|M1","M1|","F1x"}) {
        string path=dst+"/invalid.csv";
        ofstream(path)<<"bad,W6,0,0,0,anchor,1,2,1|2|3,1,"<<s<<",0,0\n";
        test(s,true,[&]{trace(path,"bad","W6",1);});
        remove(path.c_str());
    }
    require(out.good(),"domain log");
}
int main(int argc, char **argv) {
    try {
        require(argc == 2, "usage: equivalence output");
        checkDomain(argv[1]);
        checkIntervals(argv[1]);
        checkFrames(argv[1]);
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 1;
    }
}
