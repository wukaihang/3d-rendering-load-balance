// Counterfactual replay, NOT a new algorithm or a timed comparison.
// Suppress real local deltas when the correct global key is unchanged.
// Re-synchronize all remote replicas at the start of every view.
#define STABLE_LAYOUT
#define COORD_LIBRARY
#include "coord.cu"

__device__ static unsigned keyColor(Key k,const Cell *cells){
    return k==~Key(0)?0xff261e17u:rgba(1+cells[cellOfKey(unsigned(k))].loc/(DX*DY));
}
__global__ void probe(const Key *root,const Key *a,const Key *b,const Key *c,Image correct,
                      const Cell *cells,Key *history,bool reset,unsigned *counts) {
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    const Key global=correct.keys[p];
    const bool same=!reset && history[p]==global;
    Key merged=root[p], check=root[p];
    Key current[3]={a[p],b[p],c[p]};
    unsigned changes=0,hidden=0,stale=0;
    for(int i=0;i<3;i++){
        Key now=current[i];
        Key &old=history[(1+i)*N+p];
        Key &replica=history[(4+i)*N+p];
        bool delta=reset || old!=now;
        changes+=!reset && delta;
        hidden+=same && delta;
        if(delta && !same) replica=now;
        old=now;
        check=min(check,now);
        merged=min(merged,replica);
        stale+=replica!=now;
    }
    unsigned stats[]={!same && !reset,changes,hidden,stale,merged!=global,
                      keyColor(merged,cells)!=correct.color[p],check!=global,
                      keyColor(check,cells)!=correct.color[p],unsigned(hidden!=0)};
    history[p]=global;
    for(int k=0;k<9;k++){
        unsigned s=__reduce_add_sync(0xffffffffu,stats[k]);
        if(!(threadIdx.x&31) && s) atomicAdd(counts+k,s);
    }
}

int main(int argc,char** argv) {
    try {
        require(argc==6,"visibility cells trace cases row|layer output.csv");
        vector<int> groups;
        auto data=loadCells(argv[1],groups);
        const bool layer=string(argv[4])=="layer";
        StableLayout layout(data,4,layer);
        Bench b(data,4); b.audit=true;
        Plan plan("final");
        selectGpu(0);
        Key *gold=(Key*)allocateGpu(12ull*180*N),*history=(Key*)allocateGpu(7ull*8*N);
        unsigned *counts=(unsigned*)allocateGpu(9*4);
        ifstream cases(argv[3]); ofstream out(argv[5]);
        string name; int zoom=0,len=0;
        out<<"trace,layout,frame,reset,global_changes,local_remote_changes,suppressed,stale,wrong_keys,wrong_colors,control_key_errors,control_color_errors,pixels_suppressed,local_errors,remote_errors,global_key_errors,color_errors\n";
        while(cases>>name>>zoom>>len) {
            cerr<<name<<' '<<argv[4]<<'\n';
            require(len<=180 && len>0,"expected <=180 frames");
            const auto frames=trace(argv[2],name,"W6",len);
            vector<Camera> cams;
            for(auto &x:frames) cams.push_back(camera(x,zoom,groups));
            selectGpu(0);
            layout.reference(b.gpu[0].cells,true);
            b.useBoxes=false;
            for(int i=0;i<len;++i) {
                Image ref=b.draw(cams[i],1,0,true,true);
                CU(cudaMemcpy(gold+3ull*N*i/2,ref.keys,12ull*N,cudaMemcpyDeviceToDevice));
            }
            CU(cudaDeviceSynchronize());
            b.useBoxes=true;
            layout.reference(b.gpu[0].cells,false);
            for(int i=0;i<len;++i) {
                bool force=!i || frames[i].action=="anchor" || frames[i].action=="new_view";
                bool reset=force || !sameViewCert(cams[i],cams[i-1]);
                cerr<<name<<" frame="<<i<<"\n";
                auto image=b.frame(cams[i],plan,!i,force);
                selectGpu(0);
                auto err=verifyImage<true>(imageAt(gold+3ull*N*i/2,0,N),image,b.auditErrors[0],"visibility",0);
                CU(cudaMemset(counts,0,9*4));
                probe<<<N/256,256>>>(b.gpu[0].image.keys,b.cache(1,4),b.cache(2,4),b.cache(3,4),
                                      image,b.gpu[0].cells,history,reset,counts);
                unsigned h[9]; CU(cudaMemcpy(h,counts,sizeof(h),cudaMemcpyDeviceToHost));
                require(!h[6] && !h[7],"control merge");
                require(h[5]<=h[4] && h[2]<=h[1] && h[8]<=h[2] && h[4]<=h[3],"probe count");
                if (!reset) require(h[1]*4ull==b.row.payload,"inconsistent delta count");
                out<<name<<','<<argv[4]<<','<<i<<','<<reset;
                for(auto x:h) out<<','<<x;
                bool processed=b.row.phase!="same";
                out<<','<<audited(b.row.local,0,4,processed)<<','<<audited(b.row.remote,1,4,processed)
                   <<','<<err.keys<<','<<err.colors<<'\n';
            }
            out.flush(); require(out.good(),"write failure");
        }
        require(cases.eof() && len,"empty or incomplete cases");
    } catch(const exception &e){cerr<<e.what()<<'\n';return 1;}
}
