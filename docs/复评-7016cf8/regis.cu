// REGIS II top surfaces at their original 100 m spacing. Single and multi-GPU
// arms share the same packed cells, projection, stable IDs, and CUDA rasterizer.
#define GEO_EMBED
#include "render.cu"
#include "certificate.hpp"
constexpr int W=1920,H=1080,B=32,N=W*H,NX=(W+B-1)/B,NT=NX*((H+B-1)/B);
#include "pack.cuh"

struct Cell { unsigned loc; float a,b,c,d; };
static_assert(sizeof(Cell)==20);
constexpr int DX=2800,DY=3250;
constexpr float Scale=220000.f;

// Optional stronger control for all GPU counts. Each 128-cell block has a
// conservative object-space bounding box. Keep borderline boxes. Check the
// culled results against full single-card rasterization for every camera.
struct Bounds { V center, radius; int group; };
#ifdef REGIS_CULL
static vector<Bounds> makeBoxes(const vector<Cell>& cells){
    vector<Bounds> out;
    for(size_t start=0;start<cells.size();start+=128){
        V lo{2,2,2},hi{-2,-2,-2};
        int group=1+cells[start].loc/(DX*DY);
        for(size_t i=start;i<min(start+128,cells.size());i++){
            Cell q=cells[i];
            if(int(1+q.loc/(DX*DY))!=group)group=-1;
            int x=int(q.loc%DX)-DX/2,y=int((q.loc/DX)%DY)-DY/2;
            lo.x=min(lo.x,x*100.f/Scale);hi.x=max(hi.x,(x+1)*100.f/Scale);
            lo.y=min(lo.y,y*100.f/Scale);hi.y=max(hi.y,(y+1)*100.f/Scale);
            lo.z=min(lo.z,min({q.a,q.b,q.c,q.d})/Scale);
            hi.z=max(hi.z,max({q.a,q.b,q.c,q.d})/Scale);
        }
        out.push_back({{(lo.x+hi.x)/2,(lo.y+hi.y)/2,(lo.z+hi.z)/2},scaled(minus3(hi,lo),.5f),group});
    }
    return out;
}
__device__ inline float projectedExtent(V axis, V radius){
    return dot3({fabsf(axis.x),fabsf(axis.y),fabsf(axis.z)},radius);
}
__device__ inline bool discard(const Bounds& box,Camera cam){
    for(int g:cam.hidden)if(g==box.group)return true;
    return dot3(cam.n,box.center)-projectedExtent(cam.n,box.radius)>cam.d+1.e-5f ||
           fabsf(dot3(cam.r,box.center))>cam.w*.5f+projectedExtent(cam.r,box.radius)+1.f ||
           fabsf(dot3(cam.u,box.center))>cam.h*.5f+projectedExtent(cam.u,box.radius)+1.f;
}
#endif

template<bool cert>
__global__ void cellsKernel(const Cell* cells,int first,int end,Camera cam,Image image,CertRaw raw,
                            const Bounds* boxes){
#ifdef REGIS_CULL
    int block=first/128+blockIdx.x;
    if(!cert && boxes && discard(boxes[block],cam))return;
    int i=block*128+threadIdx.x;
    if(i<first)return;
#else
    int i=first+blockIdx.x*blockDim.x+threadIdx.x;
#endif
    if(i>=end)return;
    const auto q=cells[i];
    int group=1+q.loc/(DX*DY);
    if constexpr(!cert){
        for(int g:cam.hidden)if(g==group)return;
    }
    int x=int(q.loc%DX)-DX/2,y=int((q.loc/DX)%DY)-DY/2;
    float l=(100.f*x)/Scale,r=(100.f*(x+1))/Scale,s=(100.f*y)/Scale,t=(100.f*(y+1))/Scale;
    V a{l,s,q.a/Scale}, b{r,s,q.b/Scale}, c{r,t,q.c/Scale}, d{l,t,q.d/Scale};
    raster<cert>(Tri{{a,b,c},group},2u*i,cam,image,raw);
    raster<cert>(Tri{{a,c,d},group},2u*i+1,cam,image,raw);
}

__global__ void cellColors(const Cell* cells, Image img){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<N){
        Key k=img.keys[i];
        img.color[i]=k==~Key(0)?0xff261e17u:rgba(1+cells[unsigned(k)/2].loc/(DX*DY));
    }
}

struct Device {
    Cell* cells;
    Bounds* boxes;
    Image image;
    cudaStream_t stream;
    Packet* payload;
    unsigned char* reuse;
    int *counter, number;
    Link link;
};

struct Test {
    Device gpu[4]{};
    Image snapshot, result;
    CertRaw raw{};
    CertRecord* rec;
    vector<CertRecord> cpu=vector<CertRecord>(NT);
    vector<unsigned char> mask=vector<unsigned char>(NT);
    Camera base{};
    int count;
    bool valid=false;
    long long remote=0;
    bool rebuild=false;
    bool useBoxes=true;
    explicit Test(vector<Cell>& data): count(int(data.size())){
#ifdef REGIS_CULL
        auto boxes=makeBoxes(data);
#endif
        for(int g=0;g<4;g++){
            selectGpu(g);auto& d=gpu[g];
            CU(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
            size_t bytes=data.size()*sizeof(Cell);
            d.cells=(Cell*)allocateGpu(bytes);
            CU(cudaMemcpy(d.cells,data.data(),bytes,cudaMemcpyHostToDevice));
#ifdef REGIS_CULL
            size_t boxBytes=boxes.size()*sizeof(Bounds);
            d.boxes=(Bounds*)allocateGpu(boxBytes);
            CU(cudaMemcpy(d.boxes,boxes.data(),boxBytes,cudaMemcpyHostToDevice));
#endif
            d.image=imageAt(allocateGpu(12ull*N),0,N);
            d.reuse=(unsigned char*)allocateGpu(NT);
            if(g){
                d.payload=(Packet*)allocateGpu(NT*sizeof(Packet));d.counter=(int*)allocateGpu(4);
                d.link.init(g,d.payload,NT*sizeof(Packet),true);
            }
        }
        selectGpu(0);
        result=imageAt(allocateGpu(12ull*N),0,N);
        snapshot=imageAt(allocateGpu(12ull*N),0,N);
        raw={snapshot.keys,(unsigned*)allocateGpu(NT*4),(unsigned*)allocateGpu(NT*64*4),
             (unsigned*)allocateGpu(NT*2048*4),B,NX};
        rec=(CertRecord*)allocateGpu(NT*sizeof(CertRecord));
    }
    void construct(Camera cam){
        CU(cudaMemcpy(snapshot.keys,result.keys,12ull*N,cudaMemcpyDeviceToDevice));
        CU(cudaMemset(raw.low,0,NT*4));CU(cudaMemset(raw.wins,0,NT*64*4));
        CU(cudaMemset(raw.tau,255,NT*2048*4));
        cellsKernel<true><<<(count+127)/128,128>>>(gpu[0].cells,0,count,cam,snapshot,raw,nullptr);
        CU(cudaGetLastError());
        reduceKernel<<<(NT+127)/128,128>>>(raw,NT,rec,true);CU(cudaGetLastError());
        CU(cudaMemcpy(cpu.data(),rec,NT*sizeof(CertRecord),cudaMemcpyDeviceToHost));
        valid=true;base=cam;
    }
    Image draw(Camera cam,int cards,bool cert,bool force){
        remote=0;
        rebuild=cert&&(!valid||force||!sameViewCert(cam,base)||cam.hidden[2]);
        if(cert){
            for(int t=0;t<NT;t++)mask[t]=!rebuild&&validCert(cpu[t],cam,true);
        }
        for(int g=0;g<cards;g++){
            selectGpu(g);auto& d=gpu[g];
            int first=int(static_cast<long long>(g)*count/cards);
            int end=int(static_cast<long long>(g+1)*count/cards);
            CU(cudaMemsetAsync(d.image.keys,255,8ull*N,d.stream));
#ifdef REGIS_CULL
            int blocks=(end+127)/128-first/128;
#else
            int blocks=(end-first+127)/128;
#endif
            cellsKernel<false><<<blocks,128,0,d.stream>>>(d.cells,first,end,cam,d.image,{},useBoxes?d.boxes:nullptr);
            CU(cudaGetLastError());
            cellColors<<<(N+255)/256,256,0,d.stream>>>(d.cells,d.image);CU(cudaGetLastError());
        }
        for(int g=0;g<cards;g++){
            selectGpu(g);CU(cudaStreamSynchronize(gpu[g].stream));
        }
        if(cards==1)return gpu[0].image;
        for(int g=0;g<cards;g++){
            selectGpu(g);auto& d=gpu[g];
            if(cert){
                CU(cudaMemcpy(d.reuse,mask.data(),NT,cudaMemcpyHostToDevice));
                if(g)remote+=NT;
            }else CU(cudaMemset(d.reuse,0,NT));
            if(g){
                CU(cudaMemset(d.counter,0,4));
                packKernel<<<NT,256>>>(d.image,W,NX,d.reuse,d.payload,d.counter);
            }else initializeKernel<<<(N+255)/256,256>>>(result,d.image,snapshot,d.reuse,W,NX);
            CU(cudaGetLastError());
        }
        for(int g=1;g<cards;g++){
            auto& d=gpu[g];selectGpu(g);
            CU(cudaMemcpy(&d.number,d.counter,4,cudaMemcpyDeviceToHost));
            remote+=4+d.number*sizeof(Packet);
            if(d.number)d.link.queue(d.number*sizeof(Packet));
        }
        for(int g=1;g<cards;g++){
            auto& d=gpu[g];
            if(d.number)d.link.stageToRoot(d.number*sizeof(Packet));
        }
        for(int g=1;g<cards;g++){
            auto& d=gpu[g];
            if(d.number){
                d.link.wait();selectGpu(0);
                unpackKernel<<<d.number,256>>>(result,(Packet*)d.link.to,W,NX);
                CU(cudaGetLastError());
            }
        }
        selectGpu(0);CU(cudaDeviceSynchronize());
        if(rebuild)construct(cam);
        return result;
    }
};

static Camera camera(const Frame& f,int zoom,const vector<int>& groups){
    double a=f.az*3.141592653589793/180,b=f.el*3.141592653589793/180;
    V r{float(-sin(a)),float(cos(a)),0},u{float(-cos(a)*sin(b)),float(-sin(a)*sin(b)),float(cos(b))};
    V eye{float(cos(a)*cos(b)),float(sin(a)*cos(b)),float(sin(b))};
    V n=scaled(f.n,1.f/sqrtf(dot3(f.n,f.n)));
    const float extent=(fabsf(n.x)*140000.f+fabsf(n.y)*162500.f+fabsf(n.z)*1300.f)/Scale;
    float sc=zoom*H/2.1f;
    Camera c{scaled(u,-sc),scaled(r,sc),n,eye,f.frac>=1?2.f:float((2*f.frac-1)*extent),W,H,{}};
    // Preserve the hide/set pattern. Substitute REGIS groups for Swiss IDs.
    for(int k=0;k<3;k++){
        int id=f.hidden[k];
        if(id)c.hidden[k]=groups.at(id==2001||id==1747?0:id==1030||id==1936||id==1387?1:id==1038?2:3);
    }
    return c;
}

int main(int argc,char** argv){
    try{
        require(argc==3,"usage: regis cells.bin trace.csv");
        ifstream file(argv[1],ios::binary|ios::ate);long long bytes=file.tellg();
        require(bytes>0 && bytes%sizeof(Cell)==0 && bytes/sizeof(Cell)<1000000000,"invalid cells");
        vector<Cell> data(bytes/sizeof(Cell));
        file.seekg(0);file.read((char*)data.data(),bytes);require(bool(file),"invalid read");
        vector<int> counts(133),groups;
        for(auto& cell:data)counts.at(1+cell.loc/(DX*DY))++;
        for(int i=1;i<=132;i++)if(counts[i]>=100000)groups.push_back(i);
        cerr<<"cells "<<data.size()<<" triangles "<<2*data.size()<<" bytes "<<bytes<<" hidden groups";
        for(int i=0;i<4;i++)cerr<<" "<<groups.at(i);
        cerr<<"\n";
        Test test(data);
        cout<<"trace,zoom,round,method,frame,ms,remote_B,rebuild,wrong_pixels\n"<<fixed<<setprecision(6);
        vector<string> names={"single","H1x2","H1x4","C1x4"};
        vector<int> ngpu={1,2,4,4};
        vector<Output> truth;
        for(int f=0;f<120;f++)truth.emplace_back(N);
        Output actual(N);
        auto read=[](Output& dst,Image src){
            selectGpu(0);
            CU(cudaMemcpy(dst.keys.data(),src.keys,8ull*N,cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(dst.color.data(),src.color,4ull*N,cudaMemcpyDeviceToHost));
        };
        for(string name:{"W6","W5"})for(int zoom:{1,2}){
            auto frames=trace(argv[2],"R2",name,120);
            vector<Camera> cams;
            for(auto& f:frames)cams.push_back(camera(f,zoom,groups));
            for(int rep=0;rep<=6;rep++){
                const int orders[6][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1},{0,1,2,3},{3,2,1,0}};
                int begin=0;
#ifdef REGIS_CULL
                if(!rep)begin=-1;
#endif
                for(int pos=begin;pos<4;pos++){
                    int m=rep?orders[rep-1][pos]:max(0,pos);
                    bool gold=!rep&&pos==begin;
                    test.useBoxes=!gold;
                    string label=pos<0?"reference":names[m];
                    cerr<<name<<" "<<zoom<<" "<<rep<<" "<<label<<"\n";
                    for(int warm=0;warm<8;warm++)test.draw(cams[0],ngpu[m],m==3,warm==0);
                    test.valid=false;
                    for(int i=0;i<120;i++){
                        bool force=i==0||frames[i].action=="anchor"||frames[i].action=="new_view";
                        auto start=Clock::now();
                        Image img=test.draw(cams[i],ngpu[m],m==3,force);
                        double ms=elapsed(start);
                        int err=0;
                        if(!rep){
                            if(gold){
                                read(truth[i],img);
                                if(!i)require(any_of(truth[i].keys.begin(),truth[i].keys.end(),
                                    [](Key k){return k!=~Key(0);}),"first frame empty");
                            }else{
                                read(actual,img);
                                for(int j=0;j<N;j++)err+=actual.keys[j]!=truth[i].keys[j]||actual.color[j]!=truth[i].color[j];
                            }
                        }
                        cout<<name<<","<<zoom<<","<<rep<<","<<label<<","<<i<<","<<ms<<","
                            <<test.remote<<","<<test.rebuild<<","<<(!rep&&!gold?to_string(err):"NA")<<"\n";
                        require(!err,"different pixels detected");
                    }
                    cout.flush();
                }
            }
        }
        return 0;
    }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
