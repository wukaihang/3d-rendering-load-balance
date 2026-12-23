// Diagnostic for fixed-view group labels (not depth or primitive picking).
__device__ unsigned char* g_mask;
#define GEO_EMBED
#include "render.cu"
#include <zlib.h>
#include <set>
#include <map>
constexpr int W=1920,H=1080,N=W*H;
using U=unsigned short;
constexpr U BG=2047;
struct Row { U g, x, y; };
struct History { Row r[3]; };
struct Prediction { U d[3], c[3]; };
__device__ bool member(U v,Row r){return v && (r.g==v || r.x==v || r.y==v);}
__device__ bool off(U v,U i,U j){return v==i || v==j;}
__device__ void restrictTo(Row& a,Row b){
    if(!member(a.x,b))a.x=0;
    if(!member(a.y,b))a.y=0;
}
__device__ void options(const History& h,U i,U j,U* out){
    bool seen=false; Row a{};
    for(auto b:h.r)if(b.g && !off(b.g,i,j)){
        if(!seen){a=b;seen=true;}
        else {
            if(!member(a.g,b))a.g=0;
            restrictTo(a,b);
        }
    }
    int k=0;
    U v[]={a.g,a.x,a.y};
    for(U t:v)if(t && !off(t,i,j))out[k++]=t;
    if(seen && !k)asm("trap;");
}
__global__ void forecast(const History* hist,U i,U j,Prediction* pr,unsigned char* skip){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=N)return;
    History h=hist[p]; Prediction a{};
    options(h,i,j,a.d);
    for(int k=0;k<3;++k)if(h.r[k].g)for(int t=0;t<3;++t)
        if(h.r[t].g && !member(h.r[k].g,h.r[t]))restrictTo(h.r[t],h.r[k]);
    options(h,i,j,a.c);
    pr[p]=a;skip[p]=a.c[0] && !a.c[1];
}
__device__ U label(Key k,const Tri* t){return k==~Key(0)?BG:t[unsigned(k)].group;}
__global__ void capture(const Tri* tris,const Key* keys,U* labels){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<N) labels[p]=label(keys[p],tris);
}
__global__ void commit(const Tri* tris,const Key* keys,const U* labels,
                       const Prediction* pr,U i,U j,History* hist){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=N)return;
    U g=pr[p].c[0] && !pr[p].c[1]?pr[p].c[0]:label(keys[p],tris);
    if(g!=labels[p])asm("trap;");
    if(hist[p].r[0].g && !off(hist[p].r[0].g,i,j))return; // all-visible anchor
    Row b{g,i,j};
    for(auto& row:hist[p].r){
        if(!row.g){row=b;return;}
        if(row.g==g){restrictTo(row,b);return;}
    }
    asm("trap;");
}
struct Pack {
    vector<U> raw;
    vector<Bytef> bits;
    unsigned nb=0; size_t plain=0;
    void put(const U* choice,U g){
        if(!choice[0]){raw.push_back(g);return;}
        int k=0;while(k<3 && choice[k]!=g)++k;
        require(k<3,"candidate lost");
        if(!choice[1])return;
        int n=choice[2]?2:1;
        for(int i=0;i<n;++i){
            if(!(nb&7))bits.push_back(0);
            bits.back()|=((k>>i)&1)<<(nb&7);
            ++nb;
        }
        ++plain;
    }
    size_t size()const{return plain+raw.size();}
};
static size_t zipCheck(const void* ptr,size_t n){
    if(!n)return 0;
    auto p=(const Bytef*)ptr;
    vector<Bytef> buf(compressBound(n)), restored(n);
    uLongf len=buf.size(),m=n;
    require(compress2(buf.data(),&len,p,n,1)==Z_OK,"compress");
    require(uncompress(restored.data(),&m,buf.data(),len)==Z_OK && m==n &&
            !memcmp(p,restored.data(),n),"uncompress");
    return len;
}
static size_t sizeOf(const Pack& p){
    return zipCheck(p.raw.data(),p.raw.size()*2)+zipCheck(p.bits.data(),p.bits.size());
}
static void decode(const Pack& z,const vector<Prediction>& pr,const vector<int>& ids,
                   const vector<U>& labels,bool closure){
    int u=0,v=0;
    for(int p:ids){
        auto a=closure?pr[p].c:pr[p].d;
        U g=0;
        if(!a[0])g=z.raw.at(u++);
        else{
            unsigned k=0;
            for(int t=1;t<=2 && a[t];++t,++v) k|=((z.bits.at(v/8)>>(v&7))&1u)<<(t-1);
            require(k<3,"bad symbol");g=a[k];
        }
        require(g==labels[p],"bad decode");
    }
    require(u==z.raw.size() && v==z.nb,"trailing symbols");
}
int main(int argc,char** argv){
    require(argc==3,"probe DATA CSV");
    auto hist=(History*)allocateGpu(N*sizeof(History));
    auto pred=(Prediction*)allocateGpu(N*sizeof(Prediction));
    auto skip=(unsigned char*)allocateGpu(N);
    auto truth=(U*)allocateGpu(N*sizeof(U));
    vector<Prediction> pr(N);vector<U> labels(N);
    unsigned char* none=nullptr;
    constexpr int grid=(N+255)/256;
    cerr<<"zlib "<<zlibVersion()<<endl;
    cout<<"model,order,frame,mask1,mask2,duplicate,anchor_pixels,direct_pixels,closure_pixels,unknown_pixels,direct_bits,closure_bits,anchor_B,direct_B,closure_B,full_us,predict_us,masked_us,commit_us\n";
    for(string ds:{"R1","R2"}){
        Scene s(argv[1],ds);Runner gpu(s,layout(s,H,1,1,"-"),N,true);
        auto ref=trace(argv[2],ds,"W2",600);
        auto cams=s.project(ref,W,H);
        auto& w=gpu.workers[0];
        for(int k=0;k<20;++k)gpu.run(cams[0]);
        for(string order:{"W2","pairs_first"}){
            auto frames=cams;
            if(order!="W2")stable_partition(frames.begin()+1,frames.end(),[](auto& c){return c.hidden[1]!=0;});
            CU(cudaMemset(hist,0,N*sizeof(History)));
            vector<vector<int>> idx(2048);
            set<pair<int,int>> past;
            int no=0;
            for(auto& c:frames){
                Camera test=c;fill(test.hidden,test.hidden+3,0);
                require(!memcmp(&test,&cams[0],sizeof(Camera)) && !c.hidden[2],"invalid state");
                int a=c.hidden[0],b=c.hidden[1];
                bool duplicate=!past.insert(minmax(a,b)).second;
                CU(cudaMemcpyToSymbol(g_mask,&none,sizeof(none)));
                auto start=Clock::now();
                gpu.run(c);auto full=elapsed(start)*1000;
                capture<<<grid,256>>>(w.tris,w.img.keys,truth);
                CU(cudaMemcpy(labels.data(),truth,N*sizeof(U),cudaMemcpyDeviceToHost));
                start=Clock::now();
                forecast<<<grid,256>>>(hist,a,b,pred,skip);
                CU(cudaDeviceSynchronize());auto predict=elapsed(start)*1000;
                CU(cudaMemcpy(pr.data(),pred,N*sizeof(Prediction),cudaMemcpyDeviceToHost));
                vector<int> ids;
                if(!no){
                    ids.resize(N);iota(ids.begin(),ids.end(),0);
                    for(int i=0;i<N;++i)idx[labels[i]].push_back(i);
                }else if(!duplicate){
                    ids.resize(idx[a].size()+idx[b].size());
                    merge(idx[a].begin(),idx[a].end(),idx[b].begin(),idx[b].end(),ids.begin());
                }
                Pack direct,closure;
                vector<U> anchor;
                for(int p:ids){
                    anchor.push_back(labels[p]);
                    direct.put(pr[p].d,labels[p]);
                    closure.put(pr[p].c,labels[p]);
                }
                decode(direct,pr,ids,labels,false);
                decode(closure,pr,ids,labels,true);
                CU(cudaMemcpyToSymbol(g_mask,&skip,sizeof(skip)));
                double masked=0;
                if(closure.size()){
                    start=Clock::now();gpu.run(c);masked=elapsed(start)*1000;
                }
                start=Clock::now();
                commit<<<grid,256>>>(w.tris,w.img.keys,truth,pred,a,b,hist);
                CU(cudaDeviceSynchronize());auto save=elapsed(start)*1000;
                cout<<ds<<","<<order<<","<<no++<<","<<a<<","<<b<<","<<duplicate<<","<<ids.size()
                    <<","<<direct.size()<<","<<closure.size()<<","<<closure.raw.size()<<","<<direct.nb<<","<<closure.nb
                    <<","<<zipCheck(anchor.data(),2*anchor.size())<<","<<sizeOf(direct)<<","<<sizeOf(closure)
                    <<","<<full<<","<<predict<<","<<masked<<","<<save<<"\n";
            }
            cout.flush();cerr<<ds<<" "<<order<<" complete\n";
        }
    }
}
