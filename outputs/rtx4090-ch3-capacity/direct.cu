// With a single owner and no culling, the work list is the identity permutation.
#include "refine.inc"
__global__ void directKernel(const Tri* tris,int count,Camera c,Image img){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count)raster(tris[i],unsigned(i),c,img);
}
int main(int argc,char** argv){
    require(argc==2,"direct <geo-rtx4090>");
    string base=argv[1];
    Scene s(base+"/data","R2");
    constexpr int w=1920,h=1080,n=w*h;
    auto cams=s.project(trace(base+"/trace.csv","R2","W8",8),w,h);
    for(int i=0;i<3;i++)refine(s);
    cerr<<"refined triangles="<<s.tris.size()<<" clusters="<<s.clusters.size()<<" tri_B="<<sizeof(Tri)<<"\n";
    Runner single(s,layout(s,h,1,1,"-"),n,false);
    auto& r=single.workers[0];
    auto drawDirect=[&](Camera c){
        selectGpu(0);
        CU(cudaMemsetAsync(r.img.keys,255,8ull*r.img.size,r.stream));
        directKernel<<<(r.count+127)/128,128,0,r.stream>>>(r.tris,r.count,c,r.img);
        CU(cudaGetLastError());
        shadeKernel<<<(r.img.size+255)/256,256,0,r.stream>>>(r.tris,r.img);
        CU(cudaGetLastError()); CU(cudaStreamSynchronize(r.stream));
    };
    Output a(n),ref(n);
    cout<<"zoom,triangles,method,rep,frame,state,ms,remote_B\n";
    for(int zoom:{1,2}){
        auto views=cams;
        for(auto& c:views){c.r=scaled(c.r,zoom);c.u=scaled(c.u,zoom);}
        for(Camera c:views){
            single.run(c);single.get(ref);drawDirect(c);single.get(a);
            require(a.keys==ref.keys&&a.color==ref.color,"image mismatch");
        }
        cerr<<"zoom="<<zoom<<" checks=8 match\n";
        for(int rep=1;rep<=5;rep++)for(int j=0;j<2;j++){
            bool direct=(rep+j+zoom)%2;
            auto draw=[&](Camera c){ if(direct)drawDirect(c);else single.run(c); };
            for(Camera c:views)draw(c);
            for(int f=0;f<160;f++){
                int state=f%8;
                auto start=Clock::now();
                draw(views[state]);
                double time=elapsed(start);
                cout<<zoom<<","<<s.tris.size()<<","<<(direct?"direct":"single")<<","<<rep<<","<<f<<","<<state<<","<<fixed<<setprecision(6)<<time<<",0\n";
            }
            cerr<<"zoom="<<zoom<<" rep="<<rep<<" direct="<<direct<<" OK\n";
        }
    }
    return 0;
}
