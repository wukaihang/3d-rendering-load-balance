// R3. Exact whole-tile validity on replicated geometry. See README for cost scope.
#define GEO_EMBED
#include "render.cu"
#ifndef TILE
#define TILE 32
#endif
constexpr int B=TILE;
static_assert(B==8||B==16||B==32||B==64,"TILE");
struct Record {
    unsigned a;
    unsigned wins[64];
    unsigned thresholds[3];
    int group[3];
};
struct Packet {int tile,pad;Key k[B*B];unsigned col[B*B];};
BOTH inline void summarize(CertRaw raw,int t,Record& r,bool exact){
    r.a=raw.low[t];
    for(int i=0;i<64;i++)r.wins[i]=raw.wins[64*t+i];
    for(int i=0;i<3;i++){r.thresholds[i]=~0u;r.group[i]=-1;}
    if(!exact)return;
    for(int g=1;g<2048;g++){
        unsigned h=raw.tau[t*2048+g];
        if(h>=r.thresholds[2])continue;
        int i=2;
        while(i && r.thresholds[i-1]>h){
            r.thresholds[i]=r.thresholds[i-1];r.group[i]=r.group[i-1];--i;
        }
        r.thresholds[i]=h;r.group[i]=g;
    }
}
static bool hides(Camera c,int g){return g==c.hidden[0]||g==c.hidden[1]||g==c.hidden[2];}
static bool valid(const Record& r,Camera base,Camera c,bool exact){
    if(c.hidden[2]||orderedHeight(c.d)<r.a)return false;
    for(int g:c.hidden)if(g && (r.wins[g/32]&(1u<<(g%32))))return false;
    if(!exact){
        if(c.d>base.d)return false;
        for(int g:base.hidden)if(g&&!hides(c,g))return false;
        return true;
    }
    for(int i=0;i<3;i++)
        if(r.thresholds[i]<=orderedHeight(c.d)&&!hides(c,r.group[i]))return false;
    return true;
}
static bool sameView(Camera a,Camera b){
    for(auto v:{minus3(a.r,b.r),minus3(a.u,b.u),minus3(a.n,b.n)})
        if(v.x||v.y||v.z)return false;
    return a.w==b.w&&a.h==b.h;
}
static int tileOf(int i,int w,int nx){return (i/w/B)*nx+((i%w)/B);}
BOTH static inline void oneWinner(const Tri* tris,int p,Camera c,CertRaw raw){
    Key key=raw.anchor[p];
    if(key==~Key(0))return;
    unsigned id=unsigned(key);
    raster<true,true>(tris[id],id,c,{nullptr,nullptr,0,c.w*c.h},raw,p);
}
#ifdef __CUDACC__
__global__ void winnerKernel(const Tri* tris,Camera c,CertRaw raw){
    int p=blockDim.x*blockIdx.x+threadIdx.x;
    if(p<c.w*c.h)oneWinner(tris,p,c,raw);
}
__global__ void certificateKernel(const Tri* tris,int n,Camera c,CertRaw raw){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n)raster<true>(tris[i],i,c,{nullptr,nullptr,0,c.w*c.h},raw);
}
__global__ void reduceKernel(CertRaw raw,int n,Record* r,bool exact){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n)summarize(raw,i,r[i],exact);
}
__global__ void packKernel(Image img,int w,int nx,const unsigned char* reuse,Packet* packets,int* count){
    int tile=blockIdx.x;
    if(reuse[tile])return;
    __shared__ int active,slot;
    if(threadIdx.x==0)active=0;
    __syncthreads();
    int x0=tile%nx*B,y0=tile/nx*B;
    for(int p=threadIdx.x;p<B*B;p+=blockDim.x){
        int x=x0+p%B,y=y0+p/B;
        if(x<w && y*w+x<img.size && img.keys[y*w+x]!=~Key(0))atomicExch(&active,1);
    }
    __syncthreads();
    if(!active)return;
    if(threadIdx.x==0){
        slot=atomicAdd(count,1);packets[slot].tile=tile;packets[slot].pad=0;
    }
    __syncthreads();
    for(int p=threadIdx.x;p<B*B;p+=blockDim.x){
        int x=x0+p%B,y=y0+p/B,i=y*w+x;bool inside=x<w&&i<img.size;
        packets[slot].k[p]=inside?img.keys[i]:~Key(0);
        packets[slot].col[p]=inside?img.color[i]:0u;
    }
}
__global__ void initializeKernel(Image dst,Image local,Image anchor,const unsigned char* mask,int w,int nx){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=local.size)return;
    Image source=mask[(p/w/B)*nx+(p%w)/B]?anchor:local;
    dst.keys[p]=source.keys[p];dst.color[p]=source.color[p];
}
__global__ void unpackKernel(Image dst,const Packet* packets,int w,int nx){
    const Packet& q=packets[blockIdx.x];
    for(int j=threadIdx.x;j<B*B;j+=blockDim.x){
        int x=(q.tile%nx)*B+j%B,y=(q.tile/nx)*B+j/B;
        int p=y*w+x;if(x>=w||p>=dst.size)continue;
        if(q.k[j]<dst.keys[p]){dst.keys[p]=q.k[j];dst.color[p]=q.col[j];}
    }
}
#endif

struct Cache {
    const Scene& scene;
    int w,h,nx,nt;
    bool enabled,exact,fast,have=false;
    Camera base{};
    vector<Record> rec;
    vector<unsigned char> mask;
    long long payload=0,control=0,internal=0;
    int packets=0;
    double build=0;
    CertRaw raw{};
#ifdef __CUDACC__
    Runner engine;
    Image snapshot{};
    Record* reduced=nullptr;
    unsigned char* skip[4]{};
    int* counts[4]{};
    Packet* sent[4]{};
    Link links[4];
#else
    vector<Work> jobs;
    Output result,snapshot;
    vector<unsigned> lows,wins,tau;
#endif
    Cache(const Scene& s,vector<Work> jobsIn,int width,int height,string method,bool host):
        scene(s),w(width),h(height),nx((w+B-1)/B),nt(nx*((h+B-1)/B)),
        enabled(method!="H1"),exact(method=="C1"),fast(method=="Cfast"),rec(enabled?nt:0),mask(nt)
#ifdef __CUDACC__
        ,engine(s,std::move(jobsIn),w*h,host)
#else
        ,jobs(std::move(jobsIn)),result(w*h),snapshot(w*h)
#endif
    {
        require(method=="C0"||method=="C1"||method=="H1"||fast,"bad method");
#ifdef __CUDACC__
        selectGpu(0);
        if(enabled){
            snapshot=imageAt(allocateGpu(12ull*w*h),0,w*h);
            reduced=(Record*)allocateGpu(sizeof(Record)*nt);
            raw={snapshot.keys,(unsigned*)allocateGpu(nt*4ull),(unsigned*)allocateGpu(nt*64ull*4),
                fast?nullptr:(unsigned*)allocateGpu(nt*2048ull*4),B,nx};
        }
        for(int g=0;g<4;g++){
            selectGpu(g);skip[g]=(unsigned char*)allocateGpu(nt);
            if(!g)continue;
            counts[g]=(int*)allocateGpu(sizeof(int));
            sent[g]=(Packet*)allocateGpu(nt*sizeof(Packet));
            links[g].init(g,sent[g],nt*sizeof(Packet),host);
        }
#else
        (void)host;
        if(enabled){lows.resize(nt);wins.resize(nt*64);if(!fast)tau.resize(nt*2048);}
#endif
    }
    void construct(Camera c){
        auto t=Clock::now();
#ifdef __CUDACC__
        selectGpu(0);
        CU(cudaMemcpy(snapshot.keys,engine.result.keys,12ull*w*h,cudaMemcpyDeviceToDevice));
        CU(cudaMemset(raw.low,0,nt*4ull));CU(cudaMemset(raw.wins,0,nt*64ull*4));
        if(fast){
            winnerKernel<<<(w*h+127)/128,128>>>(engine.workers[0].tris,c,raw);
        }else{
            CU(cudaMemset(raw.tau,255,nt*2048ull*4));
            int n=int(scene.tris.size());
            certificateKernel<<<(n+127)/128,128>>>(engine.workers[0].tris,n,c,raw);
        }
        CU(cudaGetLastError());
        reduceKernel<<<(nt+127)/128,128>>>(raw,nt,reduced,exact);CU(cudaGetLastError());
        CU(cudaMemcpy(rec.data(),reduced,sizeof(Record)*nt,cudaMemcpyDeviceToHost));
        internal+=sizeof(Record)*nt;
#else
        snapshot=result;
        fill(lows.begin(),lows.end(),0u);fill(wins.begin(),wins.end(),0u);fill(tau.begin(),tau.end(),~0u);
        raw={snapshot.keys.data(),lows.data(),wins.data(),tau.data(),B,nx};
        if(fast){
            for(int p=0;p<w*h;p++)oneWinner(scene.tris.data(),p,c,raw);
        }else{
            for(unsigned i=0;i<scene.tris.size();i++)raster<true>(scene.tris[i],i,c,{nullptr,nullptr,0,w*h},raw);
        }
        for(int j=0;j<nt;j++)summarize(raw,j,rec[j],exact);
#endif
        base=c;have=true;build=elapsed(t);
    }
    void run(Camera c,bool force){
        internal=control=payload=packets=0;build=0;
        bool reset=enabled&&(!have||force||!sameView(c,base)||c.hidden[2]!=0);
        for(int i=0;i<nt;i++)mask[i]=enabled&&!reset&&valid(rec[i],base,c,exact);
#ifdef __CUDACC__
        engine.draw(c);
        int n[4]{};
        for(int g=0;g<4;g++){
            selectGpu(g);
            if(enabled){CU(cudaMemcpy(skip[g],mask.data(),nt,cudaMemcpyHostToDevice));if(g)control+=nt;else internal+=nt;}
            else CU(cudaMemset(skip[g],0,nt));
            if(!g){
                initializeKernel<<<(w*h+255)/256,256>>>(engine.result,engine.workers[0].img,snapshot,skip[0],w,nx);
            }else{
                CU(cudaMemset(counts[g],0,sizeof(int)));
                packKernel<<<nt,256>>>(engine.workers[g].img,w,nx,skip[g],sent[g],counts[g]);
            }
            CU(cudaGetLastError());
        }
        for(int g=1;g<4;g++){
            selectGpu(g);CU(cudaMemcpy(&n[g],counts[g],sizeof(int),cudaMemcpyDeviceToHost));
            control+=sizeof(int);
            if(n[g])links[g].queue(n[g]*sizeof(Packet));
        }
        for(int g=1;g<4;g++)if(n[g])links[g].stageToRoot(n[g]*sizeof(Packet));
        for(int g=1;g<4;g++)if(n[g]){
            links[g].wait();selectGpu(0);
            unpackKernel<<<n[g],256>>>(engine.result,(Packet*)links[g].to,w,nx);
            CU(cudaGetLastError());packets+=n[g];
        }
        selectGpu(0);CU(cudaDeviceSynchronize());
#else
        fill(result.keys.begin(),result.keys.end(),~Key(0));
        for(int g=0;g<4;g++){
            vector<Key> local(w*h,~Key(0));vector<unsigned char> occ(nt);
            for(unsigned id:jobs[g].ids)raster(scene.tris[id],id,c,{local.data(),nullptr,0,w*h});
            for(int i=0;i<w*h;i++){
                int t=tileOf(i,w,nx);
                if(mask[t])result.keys[i]=snapshot.keys[i];
                else if(local[i]!=~Key(0)){occ[t]=1;result.keys[i]=min(result.keys[i],local[i]);}
            }
            if(g)packets+=accumulate(occ.begin(),occ.end(),0);
        }
        for(int i=0;i<w*h;i++)result.color[i]=shade(scene.tris.data(),result.keys[i]);
        control=3*(sizeof(int)+(enabled?nt:0));
#endif
        payload=packets*static_cast<long long>(sizeof(Packet));
        if(reset)construct(c);
    }
    void get(Output& out){
#ifdef __CUDACC__
        engine.get(out);
#else
        out=result;
#endif
    }
};

int main(int argc,char** argv){
    try{
        require(argc==13,"cache data ds trace_csv trace frames w h part method check|time output auto|host");
        string ds=argv[2],name=argv[4],method=argv[9],phase=argv[10],prefix=argv[11];
        int n=stoi(argv[5]),w=stoi(argv[6]),h=stoi(argv[7]);
        require(n>=1&&n<=600&&w>=32&&w<=4096&&h>=32&&h<=4096,"invalid size");
        require(phase=="check"||phase=="time","bad phase");bool check=phase=="check";
        auto fs=trace(argv[3],ds,name,n);Scene scene(argv[1],ds);auto cams=scene.project(fs,w,h);
        float zoom=getenv("ZOOM")?stof(getenv("ZOOM")):1.f;require(zoom>0&&zoom<=8,"zoom");
        for(auto& c:cams){c.r=scaled(c.r,zoom);c.u=scaled(c.u,zoom);}
        Cache worker(scene,layout(scene,h,4,1,argv[8]),w,h,method,string(argv[12])=="host");
#ifdef __CUDACC__
        string device="cuda";
#else
        string device="cpu_emulation";
#endif
        Output out(w*h),gold(w*h),old(w*h);
        unique_ptr<Runner> ref;
        if(check)ref=make_unique<Runner>(scene,layout(scene,h,1,1,"-"),w*h,true);
        worker.run(cams[0],true);worker.have=false;
        cout<<"backend,mode,dataset,trace,frame,action,width,height,tile,method,anchor,tiles,reused,packets,payload_B,control_B,root_metadata_B,build_ms,draw_to_ready_ms,wrong_pixels,false_accept,false_reject\n";
        for(int i=0;i<n;++i){
            bool force=i==0||fs[i].action=="anchor"||fs[i].action=="reset"||fs[i].action=="new_view";
            Camera c=cams[i];
            bool rebuilt=worker.enabled&&(!worker.have||force||!sameView(c,worker.base)||c.hidden[2]);
            auto t=Clock::now();worker.run(c,force);double ms=elapsed(t);
            int err=0,fa=0,fr=0;
            if(check||i==0)worker.get(out);
            if(i==0)out.save(prefix+".ppm",w,h);
            bool audit=check&&worker.enabled&&!rebuilt;
            if(check){
                ref->run(c);ref->get(gold);
                vector<unsigned char> change(worker.nt);
                for(int p=0;p<w*h;p++){
                    if(out.keys[p]!=gold.keys[p]||out.color[p]!=gold.color[p])++err;
                    if(audit&&(old.keys[p]!=gold.keys[p]||old.color[p]!=gold.color[p]))change[tileOf(p,w,worker.nx)]=1;
                }
                if(rebuilt)old=gold;
                if(audit)for(int j=0;j<worker.nt;j++){
                    fa+=worker.mask[j]&&change[j];fr+=!worker.mask[j]&&!change[j];
                }
            }
            cout<<device<<","<<phase<<","<<ds<<","<<name<<","<<i<<","<<fs[i].action<<","<<w<<","<<h<<","<<B<<","<<method
                <<","<<rebuilt<<","<<worker.nt<<","<<accumulate(worker.mask.begin(),worker.mask.end(),0)
                <<","<<worker.packets<<","<<worker.payload<<","<<worker.control<<","<<worker.internal<<","<<worker.build<<","<<ms
                <<","<<(check?to_string(err):"NA")<<","<<(audit?to_string(fa):"NA")<<","<<(audit?to_string(fr):"NA")<<"\n";
            if(err||fa||(fr&&worker.exact)){cerr<<"inconsistent frame "<<i<<"\n";return 3;}
        }
        return 0;
    }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
