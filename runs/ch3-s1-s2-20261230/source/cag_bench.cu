// Same-process balanced GPU-count and representation experiment.
// All comparisons, query enumeration and file writes lie outside timed regions.
#define COORD_LIBRARY
#include "coord.cu"
#include "cag_replay.cuh"

struct Order {
    struct Arm {int round,slot,cards; Plan plan;};
    vector<vector<Arm>> rows;
    explicit Order(const string &path) {
        ifstream f(path);
        string line;
        getline(f,line);
        while(getline(f,line)) {
            replace(line.begin(),line.end(),',',' ');
            string label,method;
            int r,s,g;
            istringstream row(line);
            require(bool(row>>label>>r>>s>>method>>g) && r>0 && (g==1 || g==2 || g==4),"order");
            if (r==int(rows.size()+1)) rows.emplace_back();
            require(r==int(rows.size()) && s==int(rows.back().size()+1),"noncontiguous rotation");
            rows.back().push_back({r,s,g,Plan(method)});
        }
        require(!rows.empty(),"empty rotation");
        size_t n=rows[0].size();
        require(n && rows.size()%n==0,"rotation size");
        map<pair<int,string>,size_t> slots;
        map<pair<string,string>,size_t> adjacent;
        for(auto &v:rows) {
            set<string> names;
            string prior;
            for(auto &arm:v) {
                string name=arm.plan.name+"_"+to_string(arm.cards);
                require(names.insert(name).second,"duplicate treatment");
                slots[{arm.slot,name}]++;
                if(!prior.empty()) adjacent[{prior,name}]++;
                prior=name;
            }
            require(names.size()==n,"incomplete order");
        }
        require(slots.size()==n*n && adjacent.size()==n*(n-1),"missing slot or predecessor");
        for(auto &x:slots) require(x.second==rows.size()/n,"slot imbalance");
        for(auto &x:adjacent) require(x.second==rows.size()/n,"predecessor imbalance");
    }
};

// Independently classify each nonempty interval. A hidden-only failure is
// distinct from an interval without any point on the retained side.
enum Field {F,Active,Pruned,Hidden,Found,PrunedLen,HiddenLen,FoundLen,Inside,Eligible,
            Visits,MaxDepth,Wrong,NFields};
__global__ void classify(const unsigned *offset,const Fragment *pool,Camera c,const Key *keys,
                         bool sorted,bool bounded,unsigned *out) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned start=offset[p],stop=offset[p+1],length=stop-start;
    unsigned inside=0,eligible=0,first=length;
    Key best=~Key(0);
    for (unsigned i=start;i<stop;i++) {
        auto f=pool[i];
        if (f.h<=c.d) {
            ++inside;
            if (!hidesCert(c,f.group)) {
                best=min(best,f.key);
                first=min(first,i-start+1);
                ++eligible;
            }
        }
    }
    unsigned pruned=length && !inside,hidden=inside && !eligible,found=eligible>0;
    unsigned visits=bounded && !inside?0u:sorted?first:length;
    unsigned stats[NFields]={length,unsigned(length>0),pruned,hidden,found,pruned*length,hidden*length,
                             found*length,inside,eligible,visits,length,unsigned(best!=keys[p])};
    for(int j=0;j<NFields;j++) {
        unsigned value=j==MaxDepth ? __reduce_max_sync(~0u,stats[j]) : __reduce_add_sync(~0u,stats[j]);
        if (!(threadIdx.x&31) && value) {
            if (j==MaxDepth) atomicMax(out+j,value);
            else atomicAdd(out+j,value);
        }
    }
}
static float span(cudaEvent_t a,cudaEvent_t b) {
    float t=0;
    CU(cudaEventElapsedTime(&t,a,b));
    return t;
}
static string armKey(const string &prefix,const Sequence &seq,const Order::Arm &arm,int r,int order) {
    return prefix+seq.name+","+to_string(r)+","+to_string(order)+","+to_string(arm.slot)+","+
           to_string(arm.cards)+","+arm.plan.name+",";
}
struct Report {
    string prefix;
    ofstream input,frames,wall,audit,stage;
    unsigned *scratch[4];
    Report(const string &path,const string &base):prefix(base),input(path+".input.csv"),
       frames(path+".frames.csv"),wall(path+".wall.csv"),audit(path+".audit.csv"),stage(path+".stage.csv") {
        const string header="batch,host,model,block,trace,round,trace_order,slot,cards,method,";
        input<<"batch,host,model,block,trace,frame,event,ux,uy,uz,rx,ry,rz,nx,ny,nz,ex,ey,ez,d,h1,h2,h3\n";
        frames<<header<<"frame,event,phase,ms,payload,index_bytes,control,build,grow,fallback,global_key,color\n";
        wall<<header<<"wall_ms,global_key,color\n";
        audit<<header<<"frame,gpu,local,remote,global_key,color,live,changed,clusters,fragments,"
                       "pool_capacity,table_bytes,compact_bytes,F,active,pruned,hidden,found,pruned_length,"
                       "hidden_length,found_length,inside,eligible,visits,max_depth,overflow,missing,"
                       "recovered,prefix_hit,dirty_tiles,unchanged_marked\n";
        stage<<header<<"frame,gpu,seed,raster,fill,sort,minimum,build,query,recovery,pack,d2h,h2d,decode,merge,mark,clear\n";
        for(auto f:{&frames,&wall,&stage}) *f<<fixed<<setprecision(6);
        for (int g=0;g<4;g++) {
            selectGpu(g);
            scratch[g]=(unsigned*)allocateGpu(NFields*4);
        }
        selectGpu(0);
        check();
    }
    void check() {
        for(auto f:{&input,&frames,&wall,&audit,&stage}) {
            f->flush(); require(bool(*f),"measurement output");
        }
    }
    void record(const Sequence &seq) {
        for(int i=0;i<180;i++)
            input<<prefix<<seq.name<<','<<i<<','<<seq.events[i]<<','<<cameraBits(seq.cams[i])<<'\n';
    }
    void profileFrame(Bench &b,const Plan &p,const string &id,int i) {
        bool processed=b.row.phase!="same";
        for (int g=0;g<b.cards;g++) {
            auto &d=b.gpu[g];
            auto &s=b.s[g];
            selectGpu(g);
            float fill=0,sort=0,low=0,build=0,query=0,recovery=0;
            if (processed && p.isList()) {
                if (b.row.moved) {
                    if (p.linked) {
                        // H is fused into insertion, no separate minimum pass.
                        fill=span(d.begin,b.ordered[g]);
                    } else {
                        fill=span(d.begin,b.filled[g]);
                        if (p.orderedList()) sort=span(b.filled[g],b.sortedAt[g]);
                        if (p.hasMinimum()) low=span(b.sortedAt[g],b.ordered[g]);
                    }
                    build=span(d.begin,b.ordered[g]);
                }
                query=span(b.ordered[g],d.end);
            } else if (processed && p.isTop()) {
                if (b.row.moved) build=span(d.begin,b.prefixBuilt[g]);
                query=span(b.prefixBuilt[g],b.prefixRead[g]);
                recovery=span(b.prefixRead[g],d.end);
            }
            bool tiles=p.name=="tiles" && b.row.phase=="update";
            float mark=tiles?span(b.seed[g].a,b.markedAt[g]):0;
            float clear=tiles?span(b.markedAt[g],b.seed[g].b):0;
            bool data=processed && g && d.r.sizes.x;
            stage<<id<<i<<','<<g<<','<<(b.row.phase=="update"?b.seed[g].ms():0)<<','
                 <<(processed?span(d.begin,d.end):0)<<','<<fill<<','<<sort<<','<<low<<','<<build<<','
                 <<query<<','<<recovery<<','<<(processed && g?s.encode.ms():0)<<','<<(data?s.outbound.ms():0);
            selectGpu(0);
            stage<<','<<(data?s.inbound.ms():0)<<','<<(data?s.decode.ms():0)<<','
                 <<(processed && !g ? b.merge.ms():0)<<','<<mark<<','<<clear<<'\n';
        }
    }
    void auditFrame(Bench &b,const Plan &p,const string &id,int i,const Sequence &seq,PixelAudit result) {
        bool processed=b.row.phase!="same";
        Key remote=0;
        for(int g=0;g<b.cards;g++) {
            selectGpu(g);
            auto &d=b.gpu[g];
            auto &l=b.lists[g];
            auto &r=b.row;
            // V overwrites its root image during merge. Use the local reference
            // already compared against that root *before* the in-place merge.
            auto keys=(!g && !p.sparse)?b.localRef[0].keys:d.image.keys;
            unsigned v[6]{},q[NFields]{},z[10]{};
            Key work[2]{};
            unsigned tileCounts[2]{};
            bool tiles=p.name=="tiles" && b.row.phase=="update";
            if(tiles) {
                CU(cudaMemset(scratch[g],0,sizeof(tileCounts)));
                checkMarked<<<NT,256>>>(b.history[g],keys,d.reuse,scratch[g]);
                CU(cudaMemcpy(tileCounts,scratch[g],sizeof(tileCounts),cudaMemcpyDeviceToHost));
                require(!tileCounts[0],"changed tile not marked");
            }
            if(!i) CU(cudaMemset(b.history[g],255,8ull*N));
            if(processed) {
                CU(cudaMemset(b.counts[g],0,24));
                coverage<<<N/256,256>>>(d.cells,b.history[g],keys,seq.cams[i],{},false,b.counts[g],nullptr);
                CU(cudaMemcpy(v,b.counts[g],24,cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(work,d.work,16,cudaMemcpyDeviceToHost));
                if(!i) require(v[0]==v[2],"warmup leaked into audit");
                if(g) remote+=p.sparse?v[2]:v[0];
            }
            if(p.isList() && processed) {
                CU(cudaMemset(scratch[g],0,NFields*4));
                classify<<<N/256,256>>>(l.offset,l.pool,seq.cams[i],keys,p.orderedList(),p.hasMinimum(),scratch[g]);
                CU(cudaMemcpy(q,scratch[g],sizeof(q),cudaMemcpyDeviceToHost));
                require(!q[Wrong] && q[F]==*l.sizeHost && q[Found]==v[0] &&
                        q[Pruned]+q[Hidden]+q[Found]==q[Active] &&
                        q[PrunedLen]+q[HiddenLen]+q[FoundLen]==q[F],"interval accounting");
                if(p.linked) {
                    CU(cudaMemcpy(z,b.queryCounts[g],sizeof(z),cudaMemcpyDeviceToHost));
                    require(q[Visits]==z[2],"PPLL traversal count");
                } else if(p.orderedList() || p.hasMinimum()) {
                    CU(cudaMemcpy(z,b.queryCounts[g],sizeof(z),cudaMemcpyDeviceToHost));
                    require(q[Visits]==z[2] && q[Eligible]==z[5] && z[3]==q[Pruned]+q[Hidden] && !z[7]
                            && (!p.hasMinimum() || (q[Pruned]==z[8] && q[PrunedLen]==z[9])),"query accounting");
                }
            }
            if(p.isTop() && processed) {
                CU(cudaMemcpy(z,b.queryCounts[g],8*4,cudaMemcpyDeviceToHost));
                require(z[0]==*l.sizeHost && z[6]+z[5]==v[0] && !z[7],"prefix accounting");
                q[F]=z[0]; q[Active]=z[1]; q[Found]=v[0];
            }
            int dirty=0;
            if(processed && (r.phase=="update" || p.isTop())) {
                CU(cudaMemcpy(b.hostMask,d.reuse,NT,cudaMemcpyDeviceToHost));
                dirty=count(b.hostMask,b.hostMask+NT,0);
            }
            audit<<id<<i<<','<<g<<','<<audited(r.local,g,g+1,processed)<<','
                 <<audited(r.remote,g,g+1,processed && g && p.sparse)<<','<<result.keys<<','<<result.colors
                 <<','<<v[0]<<','<<v[2]<<','<<work[0]<<','<<work[1]<<','<<(p.isList()?l.capacity:0)
                 <<','<<(p.isList()?(p.linked?Chains::bytes():l.bytes())+(p.hasMinimum()?4ull*N:0):0)
                 <<','<<(p.compact()?(d.compactBlocks+1)*4:0);
            for(int j=0;j<Wrong;j++) {
                if(processed && (p.isList() || (p.isTop() && (j==F || j==Active || j==Found))))
                    audit<<','<<q[j];
                else audit<<",NA";
            }
            if(processed && p.isTop()) audit<<','<<z[3]<<','<<z[4]<<','<<z[5]<<','<<z[6];
            else audit<<",NA,NA,NA,NA";
            require(tileCounts[1]<=unsigned(dirty),"unchanged tile count");
            audit<<','<<dirty<<','<<(tiles?to_string(tileCounts[1]):"NA")<<'\n';
        }
        require(remote*(p.id?4:8)==Key(b.row.payload),"delta/nonempty counts disagree with wire");
        selectGpu(0);
    }
};

// Equal capacity policy for the entire timed block, including the compacted
// cluster indices. First-use costs are measured by cag_resource separately.
static void preallocate(Bench &b,size_t slots) {
    for(int g=0;g<4;g++) {
        selectGpu(g);
        auto &d=b.gpu[g];
        if (slots) {
            b.lists[g].reserve(d.stream,slots);
            b.chains[g].reserve();
            b.lowerBound[g]=(unsigned*)allocateGpu(4ull*N);
        }
    }
    selectGpu(0);
}
static void replay(Bench &b,Report &out,const Sequence &seq,const Order::Arm &arm,int r,int order,size_t slots) {
    auto &p=arm.plan;
    b.cards=arm.cards;
    string id=armKey(out.prefix,seq,arm,r,order);
    cerr<<id<<"begin\n";
    // Warm up eight real frames and force a cold logical restart.
    b.audit=b.profile=false;
    for(int i=0;i<8;i++) b.frame(seq.cams[i],p,!i,seq.force[i]);
    b.audit=r==0; b.profile=r==-1;
    int index=0;
    try {
        for(int i=0;i<180;i++) {
            index=i;
            double ms;
            auto img=b.timedFrame(seq.cams[i],p,!i,seq.force[i],ms);
            auto &v=b.row;
            require((v.phase=="same")==(seq.events[i]=="same") && bool(seq.force[i])==v.moved,
                    "unplanned camera change or static frame");
            require(!v.fallback && v.control==(v.phase=="same"?0:8*(b.cards-1)) &&
                    (b.cards!=1 || !(v.payload || v.index || v.control)),"wire or fallback");
            for(int g=0;g<b.cards;g++)
                require(b.lists[g].capacity==slots,"reserved pool grew");
            if(r<=0) b.readout(seq.name,p,i);
            auto e=verifyImage<true>(seq.reference(i),img,b.auditErrors[0],"frame",0);
            if(b.audit) out.auditFrame(b,p,id,i,seq,e);
            else if(b.profile) out.profileFrame(b,p,id,i);
            else out.frames<<id<<i<<','<<seq.events[i]<<','<<v.phase<<','<<ms<<','<<v.payload<<','
                           <<v.index<<','<<v.control<<','<<(v.moved && (p.isList() || p.isTop()))
                           <<",0,"<<v.fallback<<','<<e.keys<<','<<e.colors<<'\n';
        }
        if(r>0) {
            for(int i=0;i<8;i++) b.frame(seq.cams[i],p,!i,seq.force[i]);
            auto start=Clock::now();
            for(int i=0;i<180;i++)
                b.continuousFrame(seq.cams[i],p,!i,seq.force[i]);
            double wall=elapsed(start);
            auto e=verifyImage<true>(seq.reference(179),b.result,b.auditErrors[0],"uninterrupted",0);
            out.wall<<id<<wall<<','<<e.keys<<','<<e.colors<<'\n';
        }
        out.check();
    } catch (...) {
        cerr<<"failed input="<<id<<" frame="<<index<<'\n';
        throw;
    }
}
int main(int argc,char **argv) {
    try {
        if (argc==10 && string(argv[1])=="check-input") {
            Order rotation(argv[2]);
            for (auto &arm:rotation.rows.front()) {
                auto &p=arm.plan;
                require(arm.cards==4 && !p.cert && (p.name=="V" ||
                        (p.fast && p.id && p.sparse && p.delta)), "unexpected transfer path");
                require(p.inc==(p.name=="tiles" || p.name=="final"), "wrong redraw path");
                require(p.isList()==(rotation.rows.front().size()==6), "wrong table path");
            }
            Sequence seq(argv[3],argv[4],stoi(argv[5]),
                         {stoi(argv[6]),stoi(argv[7]),stoi(argv[8]),stoi(argv[9])});
            for(int i=0;i<180;i++)
                cout<<i<<','<<seq.events[i]<<','<<cameraBits(seq.cams[i])<<'\n';
            return 0;
        }
        require(argc>=13,"bench cells traces cases order root batch host model block slots rounds trace [trace2]");
        require(W==1920 && H==1080 && (argc==13 || argc==14),"study dimensions");
        vector<int> groups;
        auto cells=loadCells(argv[1],groups);
        Order rotation(argv[4]);
        int rounds=stoi(argv[11]);
        require(rounds>0 && rounds<=int(rotation.rows.size()),"wrong round count");
        ifstream cases(argv[3]);
        map<string,int> zoom;
        string label;
        int z,len;
        while(cases>>label>>z>>len)
            require(len==180 && zoom.emplace(label,z).second,"duplicate trace");
        require(cases.eof() && !zoom.empty(),"case inventory");
        Bench b(cells,4);
        require(b.parallelLists,"PARALLEL_LISTS required");
        size_t slots=stoull(argv[10]);
        for(auto &arm:rotation.rows.front())
            require(arm.cards==4 && (arm.plan.isList()?slots==supplementSlots:slots==0),
                    "wrong slot budget or card count");
        preallocate(b,slots);
        Report out(argv[5],string(argv[6])+","+argv[7]+","+argv[8]+","+argv[9]+",");
        vector<Sequence> seqs;
        for (int j=12;j<argc;j++) {
            seqs.emplace_back(argv[2],argv[j],zoom.at(argv[j]),groups);
            auto &seq=seqs.back();
            out.record(seq);
            seq.prepare(b,(Key*)allocateGpu(12ull*180*N));
        }
        cerr<<"gold_bytes="<<seqs.size()*12ull*180*N<<'\n';
        // Audits must pass before recording a time. Stage and audit sequences
        // use the first row solely for convenience. No ranking uses either.
        for(int pass=-1;pass<=rounds;pass++) {
            int r=pass==-1?0:pass==0?-1:pass;
            for(size_t j=0;j<seqs.size();j++) {
                auto &seq=seqs[r>0 && r%2==0?seqs.size()-1-j:j];
                for(auto &arm:rotation.rows[max(1,r)-1])
                    replay(b,out,seq,arm,r,int(j+1),slots);
            }
        }
        out.check();
    } catch(const exception &e) { cerr<<e.what()<<'\n';return 1; }
}
