// Pilot renderer. Build with nvcc for Volta or as plain C++ for host emulation.
#ifdef __CUDACC__
#include "transfer.cuh"
#endif
#include "geometry.hpp"
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <memory>
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
struct Output {
    vector<Key> keys;
    vector<unsigned> color;
    explicit Output(int n):keys(n,~Key(0)),color(n,0xff261e17u){}
    void save(const string& path,int w,int h){
        ofstream f(path,ios::binary); f<<"P6\n"<<w<<" "<<h<<"\n255\n";
        for(unsigned v:color)for(int k=0;k<3;k++)f.put(char(v>>(8*k)));
        f.close();require(bool(f),"could not write image");
    }
};
static vector<int> assignments(const Scene& scene,int owners,const string& file){
    vector<int> out;
    if(file!="-"){
        require(owners==4,"partition file requires four data owners");
        ifstream f(file); int x;
        while(f>>x){require(x>=0&&x<owners,"bad partition");out.push_back(x);}
        require(f.eof()&&out.size()==scene.clusters.size(),"invalid partition length");
    }else{
        int group=-1,base=-1,pos=0;
        for(auto& c:scene.clusters){
            if(group!=c.group){base=(base+1)%owners;group=c.group;pos=0;}
            out.push_back((base+pos++)%owners);
        }
    }
    return out;
}
struct Work {
    int y,rows,owner; vector<unsigned> ids;
};
static vector<Work> layout(const Scene& scene,int h,int gpus,int bands,const string& part){
    require((gpus==1||gpus==2||gpus==4) && bands>0 && gpus%bands==0 && h>=bands,"invalid layout");
    int k=gpus/bands;auto p=assignments(scene,k,part);
    vector<Work> jobs;
    for(int gpu=0;gpu<gpus;gpu++){
        int strip=gpu/k; Work j{h*strip/bands,h*(strip+1)/bands-h*strip/bands,gpu%k,{}};
        for(int i=0;i<int(p.size());i++)if(p[i]==j.owner){
            auto& c=scene.clusters[i];for(int q=c.start;q<c.end;q++)j.ids.push_back(unsigned(q));
        }
        require(!j.ids.empty(),"empty GPU job");jobs.push_back(std::move(j));
    }
    return jobs;
}
BOTH inline unsigned shade(const Tri* tris,Key key){
    return key==~Key(0)?0xff261e17u:rgba(tris[unsigned(key)].group);
}
#ifndef __CUDACC__
struct Runner {
    const Scene& scene; vector<Work> jobs; Output result;
#ifdef GEO_FEEDBACK
    double localMs[4]{};
#endif
    Runner(const Scene& s,vector<Work> j,int n,bool):scene(s),jobs(std::move(j)),result(n){}
    void run(Camera c){
        fill(result.keys.begin(),result.keys.end(),~Key(0));
        for(auto& j:jobs){
#ifdef GEO_FEEDBACK
            auto t=Clock::now();
#endif
            vector<Key> local(c.w*j.rows,~Key(0));
            Image buf{local.data(),nullptr,j.y,int(local.size())};
            for(auto i:j.ids)raster(scene.tris[i],i,c,buf);
#ifdef GEO_FEEDBACK
            localMs[&j-jobs.data()]=elapsed(t);
#endif
            for(int q=0;q<buf.size;q++){
                auto& key=result.keys[j.y*c.w+q];
                key=min(key,local[q]);
            }
        }
        for(size_t i=0;i<result.keys.size();i++)result.color[i]=shade(scene.tris.data(),result.keys[i]);
    }
    void get(Output& out){out=result;}
};
#else
__global__ void drawKernel(const Tri* all,const unsigned* ids,int count,Camera c,Image img){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count){unsigned idx=ids[i];raster(all[idx],idx,c,img);}
}
__global__ void shadeKernel(const Tri* tris,Image img){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<img.size)img.color[i]=shade(tris,img.keys[i]);
}
struct Inputs {Image data[4];int count;};
__global__ void mergeKernel(Inputs in,int w,int n,Key* keys,unsigned* color){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    Key best=~Key(0);unsigned rgb=0xff261e17u;
    for(int r=0;r<in.count;r++){
        Image img=in.data[r];int p=i-img.offset*w;
        if(p>=0 && p<img.size && img.keys[p]<best){best=img.keys[p];rgb=img.color[p];}
    }
    keys[i]=best;color[i]=rgb;
}
static Image imageAt(void* raw,int pos,int n){
    Key* ptr=static_cast<Key*>(raw);return {ptr,reinterpret_cast<unsigned*>(ptr+n),pos,n};
}
struct Worker { Tri* tris;unsigned* ids;Image img;cudaStream_t stream;Link link;int count; };
struct Runner {
    Worker workers[4]{};Inputs in{};int pixels;Image result{};
#ifdef GEO_FEEDBACK
    cudaEvent_t before[4]{},after[4]{};
    float localMs[4]{};
#endif
    Runner(const Scene& s,vector<Work> jobs,int n,bool host):pixels(n){
        in.count=int(jobs.size());int h=0;
        for(auto& j:jobs)h=max(h,j.y+j.rows);
        for(int g=0;g<in.count;g++){
            auto& j=jobs[g];auto& r=workers[g];selectGpu(g);
            CU(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
#ifdef GEO_FEEDBACK
            CU(cudaEventCreate(&before[g]));CU(cudaEventCreate(&after[g]));
#endif
            size_t triBytes=s.tris.size()*sizeof(Tri);
            r.tris=(Tri*)allocateGpu(triBytes);
            CU(cudaMemcpy(r.tris,s.tris.data(),triBytes,cudaMemcpyHostToDevice));
            r.count=int(j.ids.size());size_t idBytes=j.ids.size()*sizeof(unsigned);
            r.ids=(unsigned*)allocateGpu(idBytes);
            CU(cudaMemcpy(r.ids,j.ids.data(),idBytes,cudaMemcpyHostToDevice));
            int area=j.rows*(n/h);
            r.img=imageAt(allocateGpu(12ull*area),j.y,area);
            CU(cudaDeviceSynchronize());
            if(g==0)in.data[g]=r.img;
            else{
                r.link.init(g,r.img.keys,12ull*area,host);
                in.data[g]=imageAt(r.link.to,j.y,area);
            }
        }
        selectGpu(0);
        result=in.count>1?imageAt(allocateGpu(12ull*n),0,n):workers[0].img;
    }
    void draw(Camera c){
        for(int g=0;g<in.count;g++){
            selectGpu(g);auto& r=workers[g];
#ifdef GEO_FEEDBACK
            CU(cudaEventRecord(before[g],r.stream));
#endif
            CU(cudaMemsetAsync(r.img.keys,255,8ull*r.img.size,r.stream));
            drawKernel<<<(r.count+127)/128,128,0,r.stream>>>(r.tris,r.ids,r.count,c,r.img);
            CU(cudaGetLastError());
            shadeKernel<<<(r.img.size+255)/256,256,0,r.stream>>>(r.tris,r.img);
            CU(cudaGetLastError());
#ifdef GEO_FEEDBACK
            CU(cudaEventRecord(after[g],r.stream));
#endif
        }
        for(int g=0;g<in.count;g++){
            selectGpu(g);CU(cudaStreamSynchronize(workers[g].stream));
#ifdef GEO_FEEDBACK
            CU(cudaEventElapsedTime(&localMs[g],before[g],after[g]));
#endif
        }
    }
    void run(Camera c){
        draw(c);
        if(in.count==1)return;
        for(int g=1;g<in.count;g++)workers[g].link.queue(12ull*workers[g].img.size);
        for(int g=1;g<in.count;g++)workers[g].link.stageToRoot(12ull*workers[g].img.size);
        for(int g=1;g<in.count;g++)workers[g].link.wait();
        selectGpu(0);
        mergeKernel<<<(pixels+255)/256,256>>>(in,c.w,pixels,result.keys,result.color);
        CU(cudaGetLastError());CU(cudaDeviceSynchronize());
    }
    void get(Output& out){
        selectGpu(0);
        CU(cudaMemcpy(out.keys.data(),result.keys,8ull*pixels,cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(out.color.data(),result.color,4ull*pixels,cudaMemcpyDeviceToHost));
    }
};
#endif
#ifndef GEO_EMBED
int main(int argc,char** argv){
    try{
        if(argc!=14){
            cerr<<"Usage: render data_dir dataset trace_csv demo|W1|W2|W5 count width height gpus bands partition_or_- check|time|graph output_prefix auto|host\n";return 1;
        }
        string ds=argv[2],name=argv[4],part=argv[10],mode=argv[11],prefix=argv[12],path=argv[13];
        int count=stoi(argv[5]),w=stoi(argv[6]),h=stoi(argv[7]),gpus=stoi(argv[8]),bands=stoi(argv[9]);
        require(count>0 && count<=600 && w>=32 && h>=32 && w<=4096 && h<=4096,"invalid resolution or count");
        require(mode=="check"||mode=="time"||mode=="graph","bad mode");
        require(path=="auto"||path=="host","bad transport");
        auto ts=Clock::now();
        auto fs=trace(argv[3],ds,name,count);
        Scene scene(argv[1],ds);auto cams=scene.project(fs,w,h);
        const char* zoomText=std::getenv("ZOOM");
        const float zoom=zoomText?stof(zoomText):1.f;
        require(zoom>0 && zoom<=8,"ZOOM must be in (0,8]");
        for(auto& c:cams){c.r=scaled(c.r,zoom);c.u=scaled(c.u,zoom);}
        cerr<<"zoom="<<zoom<<"\n";
        if(mode=="graph"){
            scene.hypergraph(cams[0],prefix+".hgr");
            cerr<<"graph_with_load_ms="<<elapsed(ts)<<"\n";return 0;
        }
        auto jobs=layout(scene,h,gpus,bands,part);long long bytes=0;
        for(int g=1;g<gpus;g++)bytes+=12ll*jobs[g].rows*w;
#ifdef __CUDACC__
        const string backend="cuda";
        int n=0;CU(cudaGetDeviceCount(&n));require(n>=gpus,"too few visible devices");
#else
        const string backend="cpu_emulation";bytes=0;
#endif
        Runner engine(scene,std::move(jobs),w*h,path=="host");
        cerr<<"load_build_upload_ms="<<elapsed(ts)<<" backend="<<backend<<"\n";
        unique_ptr<Runner> ref;
        if(mode=="check"&&gpus>1)ref=make_unique<Runner>(scene,layout(scene,h,1,1,"-"),w*h,true);
        Output out(w*h),gold(w*h);
        for(int i=0;i<3;i++)engine.run(cams[0]);
        cout<<"backend,mode,dataset,trace,frame,action,width,height,gpus,bands,planned_remote_bytes,draw_to_ready_ms,wrong_pixels\n";
        for(int i=0;i<count;i++){
            auto t=Clock::now();engine.run(cams[i]);double ms=elapsed(t);
            int err=0;
            if(mode=="check"||i==0)engine.get(out);
            if(i==0){
                auto hits=count_if(out.keys.begin(),out.keys.end(),[](Key k){return k!=~Key(0);});
                require(hits>0,"first frame is empty");cerr<<"first_frame_nonempty="<<hits<<"\n";
                out.save(prefix+".ppm",w,h);
            }
            if(ref){
                ref->run(cams[i]);ref->get(gold);
                for(int p=0;p<w*h;p++)err+=(out.keys[p]!=gold.keys[p] || out.color[p]!=gold.color[p]);
            }
            cout<<backend<<","<<mode<<","<<ds<<","<<name<<","<<i<<","<<fs[i].action<<","<<w<<","<<h<<","<<gpus<<","<<bands<<","<<bytes<<","<<fixed<<setprecision(5)<<ms<<","<<(ref?to_string(err):"NA")<<"\n";
            if(err){cerr<<"frame="<<i<<" mismatch="<<err<<"\n";return 3;}
        }
        return 0;
    }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
#endif
