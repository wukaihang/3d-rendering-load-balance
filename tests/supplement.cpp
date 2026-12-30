#include "certificate.hpp"
#include <random>
#include <set>

struct Fragment {
    Key key;
    float h;
    int group;
};
#include "chain.hpp"

static void testChains() {
    mt19937 rng(80123);
    size_t checks = 0;
    for (unsigned n : {0, 1, 2, 8, 9, 31, 32, 33, 127, 256}) {
        vector<Fragment> ref;
        for (unsigned j = 0; j < n; ++j) {
            // Equal depths and unique stable primitive IDs, including signed zeros.
            float h = j < 2 ? (j ? -0.f : 0.f) : (int(rng()%17)-8) / 8.f;
            ref.push_back({(Key(bitsOf(1.f))<<32) | j, h, int(j%4)+1});
        }
        auto pool = ref;
        vector<unsigned> links(n);
        unsigned head = ~0u, low = ~0u;
        ChainView chain{&head, links.data(), pool.data(), &low};
        for (int repeat=0; repeat<7; ++repeat) {
            shuffle(pool.begin(), pool.end(), rng);
            head = ~0u;
            low = ~0u;
            float m = n ? pool.front().h : 0.f;
            for (unsigned j=0; j<n; ++j) {
                links[j] = head;
                head = j;
                low = min(low, orderedHeight(pool[j].h));
                m = min(m, pool[j].h);
            }
            require(chain.matches(0,n,ref.data(),0,n), "valid chain");
            for (float d : {nextafterf(m,-INFINITY),m,nextafterf(m,INFINITY),-0.f,0.f,.5f,1.f}) {
                for (int mask=0; mask<8; ++mask) {
                    Camera c{};
                    c.d = d;
                    for (int k=0;k<3;++k) if (mask & (1<<k)) c.hidden[k] = k+1;
                    Key best = ~Key(0);
                    for (auto f:ref)
                        if (f.h<=d && !(mask & (1<<(f.group-1)))) best = min(best, f.key);
                    unsigned a=0, b=0;
                    require(chain.query<false,true>(0,c,a)==best && a==n, "unbounded result");
                    require(chain.query<true,true>(0,c,b)==best && b==(m>d?0:n), "bounded result");
                    require(chain.query<true,false>(0,c,b)==best &&
                            chain.query<false,false>(0,c,a)==best, "timed query");
                    ++checks;
                }
            }
        }
        low ^= 1;
        require(!chain.matches(0,n,ref.data(),0,n), "wrong bound accepted");
        low ^= 1;
        if (n) {
            auto saved = links[head];
            links[head] = head;
            require(!chain.matches(0,n,ref.data(),0,n), "cycle accepted");
            links[head] = n;
            require(!chain.matches(0,n,ref.data(),0,n), "invalid index accepted");
            links[head] = saved;
            if (n>1) {
                pool[head] = pool[saved];
                require(!chain.matches(0,n,ref.data(),0,n), "duplicate accepted");
            }
        }
    }
    cout << checks << " linked-list cases and corruption controls passed\n";
}

int main(int argc, char **argv) {
    testChains();
    int total=0;
    for (int i=1;i<argc;++i) {
        string base=argv[i], name;
        ifstream cases(base+".cases.txt");
        int zoom, length;
        set<string> names;
        while (cases>>name>>zoom>>length) {
            require(names.insert(name).second && length==180 && (zoom==1 || zoom==4), "case inventory");
            auto frames=trace(base+".trace.csv",name,"W6",180);
            for (const auto &f:frames) {
                int dwell=name[0]=='p'?180:60;
                require(f.action==(f.id%dwell?"edit":"new_view"), "unexpected reset");
            }
            total+=int(frames.size());
        }
        require(cases.eof() && !names.empty(), "invalid inventory");
    }
    require(total==2340, "missing frames");
    cout << total << " W6 frames parsed with geometry.hpp\n";
}
