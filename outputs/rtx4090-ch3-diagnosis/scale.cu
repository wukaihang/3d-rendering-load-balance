// Diagnostic stress test. Midpoint subdivision preserves the underlying piecewise planar surface.
// Identifiers and FP sampling can change across levels. Compare against the same-level reference only.
#define main unused_cache_program
#include "../../deploy/rtx4090/cache.cu"
#undef main
static V mid(V a,V b){ return {(a.x+b.x)*0.5f,(a.y+b.y)*0.5f,(a.z+b.z)*0.5f}; }
static void refine(Scene& scene){
    vector<Tri> new_tris;
    new_tris.reserve(4*scene.tris.size());
    for(const auto& t:scene.tris){
        auto a=t.v[0],b=t.v[1],c=t.v[2],d=mid(a,b),e=mid(b,c),f=mid(c,a);
#ifdef BISECT
        for(Tri u:{Tri{{a,d,c},t.group},Tri{{d,b,c},t.group}})
#else
        for(Tri u:{Tri{{a,d,f},t.group},Tri{{d,b,e},t.group},Tri{{f,e,c},t.group},Tri{{d,e,f},t.group}})
#endif
            new_tris.push_back(u);
    }
    scene.tris.swap(new_tris);
    scene.clusters.clear();
    // Inherit Morton order of parents, keep children together, retain 1024-triangle cluster limit.
    for(int i=0,j;i<int(scene.tris.size());i=j){
        int group=scene.tris[i].group;
        for(j=i+1;j<int(scene.tris.size())&&scene.tris[j].group==group;++j){}
        for(int k=i;k<j;k+=1024)scene.clusters.push_back({k,min(k+1024,j),group});
    }
}
int main(int argc,char** argv){
    require(argc==3,"scale <geo-rtx4090> <0|1|2>");
    string base=argv[1];
    int level=stoi(argv[2]);require(level>=0&&level<=2,"level");
    Scene s(base+"/data","R2");
    auto cams=s.project(trace(base+"/trace.csv","R2","W8",8),1920,1080);
    for(int i=0;i<level;i++)refine(s);
    cerr<<"level="<<level<<" triangles="<<s.tris.size()<<" clusters="<<s.clusters.size()<<" tri_B="<<sizeof(Tri)<<"\n";
    const string method[]={"single","dual","data4","screen4","H1"};
    int n[]={1,2,4,4}, bands[]={1,1,1,4};
    unique_ptr<Runner> engines[4];
    for(int i=0;i<4;i++)engines[i]=make_unique<Runner>(s,layout(s,1080,n[i],bands[i],"-"),1920*1080,false);
    Cache h(s,layout(s,1080,4,1,"-"),1920,1080,"H1",false);
    Output a(1920*1080),ref(1920*1080);
    cout<<"level,triangles,method,rep,frame,state,ms,remote_B\n";
    for(int rep=0;rep<=5;rep++)for(int j=0;j<5;j++){
        int i=(j+rep)%5;
        auto draw=[&](Camera c){ if(i==4)h.run(c,false);else engines[i]->run(c); };
        for(int k=0;k<8;k++)draw(cams[k]);
        for(int f=0;f<(rep==0?8:160);f++){
            int state=f%8;
            auto start=Clock::now();
            draw(cams[state]);
            double time=elapsed(start);
            if(!rep){
                if(i==4)h.get(a);else engines[i]->get(a);
                engines[0]->run(cams[state]);engines[0]->get(ref);
                require(a.keys==ref.keys&&a.color==ref.color,"image mismatch");
            }else{
                auto bytes=i==4?h.payload+h.control:12ll*1920*1080*(n[i]-1)/bands[i];
                cout<<level<<","<<s.tris.size()<<","<<method[i]<<","<<rep<<","<<f<<","<<state<<","<<fixed<<setprecision(6)<<time<<","<<bytes<<"\n";
            }
        }
        cerr<<"level="<<level<<" "<<method[i]<<" rep="<<rep<<" OK\n";
    }
}
