// Reuse the diagnostic's subdivision, image comparisons, original draw and transfer paths.
#include <map>
#include "../../deploy/rtx4090/geometry.hpp"
#include "refine.inc"

// Count an indexed representation without rounding any coordinates or changing face order.
static void sizeIndexed(const Scene& scene){
    uint64_t vertices=0, peak=0;
    for(auto cl:scene.clusters){
        map<array<unsigned,3>,uint16_t> ids;
        vector<V> verts;
        for(int i=cl.start;i<cl.end;i++){
            const Tri& tri=scene.tris[i]; require(cl.group==tri.group,"group");
            for(V v:tri.v){
                array<unsigned,3> xyz;
                static_assert(sizeof(xyz)==sizeof(v)&&sizeof(v)==12);
                memcpy(&xyz,&v,sizeof(v));
                auto entry=ids.emplace(xyz,uint16_t(verts.size()));
                if(entry.second)verts.push_back(v);
                require(!memcmp(&verts[entry.first->second],&v,sizeof(v)),"vertex");
            }
        }
        vertices+=verts.size();peak=max(peak,uint64_t(verts.size()));
    }
    // Per block: uint64 vertex offset, uint32 start, int32 group. Last end from global count.
    cerr<<"R2 local_vertices="<<vertices<<" peak="<<peak<<" clusters="<<scene.clusters.size()
        <<" raw_bytes="<<sizeof(Tri)*scene.tris.size()<<" indexed_bytes="
        <<12*vertices+6*scene.tris.size()+16*scene.clusters.size()<<"\n";
}
int main(int argc,char** argv){
    require(argc==2,"pressure <geo-rtx4090>");
    string base=argv[1];
    Scene s(base+"/data","R2"); sizeIndexed(s);
    constexpr int w=1920,h=1080,n=w*h;
    auto cams=s.project(trace(base+"/trace.csv","R2","W8",8),w,h);
    for(int i=0;i<3;i++)refine(s);
    cerr<<"refined triangles="<<s.tris.size()<<" clusters="<<s.clusters.size()<<" tri_B="<<sizeof(Tri)<<"\n";
    Cache multi(s,layout(s,h,4,1,"-"),w,h,"H1",false);
    // Share GPU 0 geometry with the single-GPU runner. The inputs parameter is not used for a single GPU.
    struct Single {
        Worker r;
        explicit Single(Cache& shared,int count):r(shared.engine.workers[0]){
            selectGpu(0);
            r.count=count;
            r.ids=(unsigned*)allocateGpu(sizeof(unsigned)*count);
            vector<unsigned> all(count);
            iota(all.begin(),all.end(),0u);
            CU(cudaMemcpy(r.ids,all.data(),count*sizeof(unsigned),cudaMemcpyHostToDevice));
        }
        void run(Camera c){
            selectGpu(0);
            CU(cudaMemsetAsync(r.img.keys,255,8ull*r.img.size,r.stream));
            drawKernel<<<(r.count+127)/128,128,0,r.stream>>>(r.tris,r.ids,r.count,c,r.img);
            CU(cudaGetLastError());
            shadeKernel<<<(r.img.size+255)/256,256,0,r.stream>>>(r.tris,r.img);
            CU(cudaGetLastError()); CU(cudaStreamSynchronize(r.stream));
        }
        void get(Output& out){
            CU(cudaMemcpy(out.keys.data(),r.img.keys,8ull*r.img.size,cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(out.color.data(),r.img.color,4ull*r.img.size,cudaMemcpyDeviceToHost));
        }
    } single(multi,int(s.tris.size()));
    Output a(n),ref(n);
    cout<<"zoom,triangles,method,rep,frame,state,ms,remote_B\n";
    for(int zoom:{1,2}){
        auto views=cams;
        for(auto& c:views){c.r=scaled(c.r,zoom);c.u=scaled(c.u,zoom);}
        for(Camera c:views){
            single.run(c);single.get(ref);multi.run(c,false);multi.get(a);
            require(a.keys==ref.keys&&a.color==ref.color,"image mismatch");
        }
        cerr<<"zoom="<<zoom<<" checks=8 match\n";
        for(int rep=1;rep<=5;rep++)for(int j=0;j<2;j++){
            bool use4=(rep+j+zoom)%2;
            auto draw=[&](Camera c){ if(use4)multi.run(c,false);else single.run(c); };
            for(Camera c:views)draw(c);
            for(int f=0;f<160;f++){
                int state=f%8;
                auto start=Clock::now();
                draw(views[state]);
                double time=elapsed(start);
                cout<<zoom<<","<<s.tris.size()<<","<<(use4?"H1":"single")<<","<<rep<<","<<f<<","<<state<<","<<fixed<<setprecision(6)<<time<<","<<(use4?multi.payload+multi.control:0)<<"\n";
            }
            cerr<<"zoom="<<zoom<<" rep="<<rep<<" multi="<<use4<<" OK\n";
        }
    }
}
