// E4. One process per job, only the requested method and devices. No reference
// buffers or second method are present. This probe never supplies rankings.
#define CAG_RESOURCE
#define COORD_LIBRARY
#include "coord.cu"
#include "cag_replay.cuh"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

template<class T> struct Mapping {
    const T *ptr;
    size_t bytes;
    explicit Mapping(const string &path) {
        int f=open(path.c_str(),O_RDONLY);
        struct stat info{};
        require(f>=0 && !fstat(f,&info) && info.st_size>0 && info.st_size%sizeof(T)==0,"bad array: "+path);
        bytes=info.st_size;
        ptr=static_cast<const T*>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,f,0));
        close(f);
        require(ptr!=MAP_FAILED,"mapping failed: "+path);
    }
    size_t size() const { return bytes/sizeof(T); }
    const T *data() const { return ptr; }
    Mapping(const Mapping &)=delete;
    ~Mapping() { munmap(const_cast<T*>(ptr),bytes); }
};
struct Model: Mapping<Cell> {
    Mapping<Bounds> boxes;
    Model(const string &path,const string &prefix): Mapping<Cell>(path),boxes(prefix+".bounds") {
        require(boxes.size()==(size()+CLUSTER-1)/CLUSTER,"stale boxes");
    }
};
// Both immutable files are verified once before a group of processes. Mapping
// them does not skip device allocation or the upload of geometry/cluster data.
static const Mapping<Bounds> &makeBoxes(const Model &m) {return m.boxes;}

struct Allocation { int gpu; size_t bytes; bool pinned; };
static map<void*,Allocation> ledger;
static size_t live[4]{},peak[4]{},peakDevice[4]{},pinned=0,peakPinned=0,sumPeak=0;
static int part=-1,frameNo=-1;
static double mallocMs=0;
static string job;
static size_t usage(int g) {
    size_t free=0,total=0;
    CU(cudaMemGetInfo(&free,&total));
    peakDevice[g]=max(peakDevice[g],total-free);
    return total-free;
}
static void allocationLog(Allocation a,bool add,double ms,const char *file,int line) {
    int g=a.gpu;
    auto &value=a.pinned?pinned:live[g];
    if (add) value+=a.bytes; else value-=a.bytes;
    peak[g]=max(peak[g],live[g]);
    peakPinned=max(peakPinned,pinned);
    sumPeak=max(sumPeak,accumulate(begin(live),end(live),size_t(0)));
    mallocMs+=ms;
    const char *stem=strrchr(file,'/');
    cout<<"A,"<<job<<','<<part<<','<<frameNo<<','<<g<<','<<a.pinned<<','<<add<<','<<a.bytes<<','<<ms<<','
        <<(stem?stem+1:file)<<','<<line<<','<<live[g]<<','<<pinned<<','<<usage(g)<<'\n';
}
void *recordAllocation(size_t bytes,bool host,const char *file,int line) {
    int g=0;
    CU(cudaGetDevice(&g));
    void *p=nullptr;
    auto start=Clock::now();
    if (host) CU(cudaHostAlloc(&p,bytes,cudaHostAllocPortable));
    else CU(cudaMalloc(&p,bytes));
    double ms=elapsed(start);
    Allocation a{g,bytes,host};
    require(ledger.emplace(p,a).second,"duplicate allocation");
    allocationLog(a,true,ms,file,line);
    return p;
}
cudaError_t recordRelease(void *p) {
    auto a=ledger.at(p);
    int g;
    CU(cudaGetDevice(&g));
    require(g==a.gpu,"wrong device on release");
    auto start=Clock::now();
    auto result=a.pinned?cudaFreeHost(p):cudaFree(p);
    double ms=elapsed(start);
    if(result==cudaSuccess) {
        allocationLog(a,false,ms,"release",0);
        ledger.erase(p);
    }
    return result;
}
static void snapshot(const string &phase,int cards,const Plan &p,const Bench *b,double ms) {
    for(int g=0;g<cards;g++) {
        selectGpu(g);
        CU(cudaDeviceSynchronize());
        size_t observed=usage(g);
        size_t capacity=0,slots=0,csr=0,prefix=0,minimum=0,compact=0,scratch=0,model=0,boxes=0;
        if(b) {
            auto &l=b->lists[g];
            model=sizeof(Cell)*b->count;
            boxes=sizeof(Bounds)*((b->count+CLUSTER-1)/CLUSTER);
            if(p.linked) {
                capacity=supplementSlots; slots=*b->chains[g].host; csr=Chains::bytes();
            } else if(l.offset) {
                capacity=l.capacity; slots=*l.sizeHost; csr=l.bytes(); scratch=l.scratch;
            }
            if(b->prefixes[g].capacity) prefix=Prefix::bytes(p.depth());
            if(b->lowerBound[g]) minimum=4ull*N;
            if(b->selectedClusters[g]) compact=4ull*(b->gpu[g].compactBlocks+1);
        }
        size_t need=live[g]-(capacity-slots)*(p.linked?20ull:sizeof(Fragment));
        cout<<"R,"<<job<<','<<part<<','<<frameNo<<','<<phase<<','<<g<<','<<ms<<','<<observed<<','
            <<peakDevice[g]<<','<<live[g]<<','<<peak[g]<<','<<sumPeak<<','<<pinned<<','<<peakPinned<<','
            <<model<<','<<boxes<<','<<csr<<','<<scratch<<','<<slots<<','<<capacity<<','<<minimum<<','
            <<prefix<<','<<compact<<','<<need<<'\n';
    }
    selectGpu(0);
}
int main(int argc,char **argv) {
    try {
        if (argc==4 && string(argv[1])=="prepare") {
            vector<int> groups;
            auto cells=loadCells(argv[2],groups);
            auto boxes=makeBoxes(cells);
            ofstream binary(string(argv[3])+".bounds",ios::binary);
            binary.write(reinterpret_cast<const char*>(boxes.data()),boxes.size()*sizeof(Bounds));
            ofstream text(string(argv[3])+".groups");
            for (int g:groups) text<<g<<"\n";
            require(binary.good() && text.good() && groups.size()>=4,"preparation failed");
            return 0;
        }
        require(argc==9 || argc==11,"resource cells prefix traces cases method cards job trace [second third]");
        job=argv[7];
        Plan plan(argv[5]);
        int cards=stoi(argv[6]);
        require(cards==1 || cards==2 || cards==4,"device selection");
        cout<<fixed<<setprecision(6);
        auto start=Clock::now();
        int visible=0;
        CU(cudaGetDeviceCount(&visible));
        require(visible==cards,"device mask does not match job");
        for(int g=0;g<cards;g++) {
            selectGpu(g);
            CU(cudaFree(nullptr));
        }
        snapshot("context",cards,plan,nullptr,elapsed(start));
        Model model(argv[1],argv[2]);
        ifstream mapping(string(argv[2])+".groups");
        vector<int> groups;
        int g;
        while(mapping>>g) groups.push_back(g);
        require(mapping.eof() && groups.size()>=4,"layer mapping");
        ifstream cases(argv[4]);
        map<string,int> zoom;
        string label;
        int z,len;
        while(cases>>label>>z>>len) require(len==180 && zoom.emplace(label,z).second,"invalid resource case");
        vector<Sequence> seqs;
        for(int i=8;i<argc;i++) seqs.emplace_back(argv[3],argv[i],zoom.at(argv[i]),groups);
        start=Clock::now();
        Bench b(model,cards,&plan);
        require(b.parallelLists,"parallel list path required");
        require(plan.isList() && cards==4,"isolated table experiment only");
        for (int g=0;g<cards;g++) {
            selectGpu(g);
            if (plan.linked) b.chains[g].reserve();
            else {
                b.lists[g].reserve(b.gpu[g].stream,supplementSlots);
                *b.lists[g].sizeHost=0;
            }
            if (plan.hasMinimum()) b.lowerBound[g]=(unsigned*)allocateGpu(4ull*N);
        }
        snapshot("setup",cards,plan,&b,elapsed(start));
        for(auto &seq:seqs) {
            ++part;
            for(frameNo=0;frameNo<180;frameNo++) {
                size_t capacity=0;
                for(int g=0;g<cards;g++) capacity+=b.lists[g].capacity;
                mallocMs=0;
                double ms;
                b.timedFrame(seq.cams[frameNo],plan,!frameNo,seq.force[frameNo],ms);
                auto &r=b.row;
                require(!r.fallback && (cards!=1 || !(r.control||r.payload||r.index)),"unexpected resource path");
                size_t next=0;
                for(int g=0;g<cards;g++) next+=b.lists[g].capacity;
                cout<<"F,"<<job<<','<<part<<','<<frameNo<<','<<seq.name<<','<<seq.events[frameNo]<<','<<ms
                    <<','<<mallocMs<<','<<(next>capacity)<<','<<r.payload+r.index+r.control<<'\n';
                if (!frameNo || next>capacity || mallocMs || frameNo==179)
                    snapshot(!frameNo?"first":next>capacity?"grow":frameNo==179?"last":"alloc",cards,plan,&b,ms);
            }
        }
        part=frameNo=-1;
        start=Clock::now();
        while(!ledger.empty()) {
            auto it=ledger.begin();
            selectGpu(it->second.gpu);
            CU(recordRelease(it->first));
        }
        snapshot("released",cards,plan,nullptr,elapsed(start));
        require(!pinned && !accumulate(begin(live),end(live),size_t(0)) && cout.good(),"memory ledger");
        cout.flush();
    } catch(const exception &e) { cerr<<e.what()<<'\n';return 1; }
}
