// Diagnostic only. Replicate Runner::run with two extra host timestamps at existing barriers.
#define GEO_EMBED
#include "../../deploy/rtx4090/render.cu"
struct Method {string name; int n, bands;};
int main(int argc,char** argv){
    require(argc==3,"stages <extracted geo-rtx4090 directory> R1|R2");
    string base=argv[1], ds=argv[2];
    Scene scene(base+"/data",ds);
    auto cams=scene.project(trace(base+"/trace.csv",ds,"W5",600),1920,1080);
    Method methods[]={{"single",1,1},{"dual",2,1},{"data4",4,1},{"island22",4,2},{"screen4",4,4},{"km1",4,1}};
    unique_ptr<Runner> engines[6];
    for(int i=0;i<6;i++){
        auto m=methods[i];
        auto jobs=layout(scene,1080,m.n,m.bands,i==5?base+"/partitions/"+ds+".part":"-");
        engines[i]=make_unique<Runner>(scene,move(jobs),1920*1080,false);
    }
    Output a(1920*1080),gold(1920*1080);
    cout<<"dataset,method,rep,frame,draw_sync_ms,transfer_ms,merge_sync_ms,total_ms\n";
    for(int rep=0;rep<4;rep++)for(int j=0;j<6;j++){
        int i=(j+rep)%6;
        auto& e=*engines[i];
        for(int k=0;k<3;k++) e.run(cams[0]);
        for(int f=0;f<600;f+=(rep?1:60)){
            auto t=Clock::now();
            e.draw(cams[f]);
            auto d=Clock::now(),x=d,y=d;
            if(e.in.count>1){
                for(int g=1;g<e.in.count;g++)e.workers[g].link.queue(12ull*e.workers[g].img.size);
                for(int g=1;g<e.in.count;g++)e.workers[g].link.stageToRoot(12ull*e.workers[g].img.size);
                for(int g=1;g<e.in.count;g++)e.workers[g].link.wait();
                x=Clock::now();
                selectGpu(0);
                mergeKernel<<<(e.pixels+255)/256,256>>>(e.in,1920,e.pixels,e.result.keys,e.result.color);
                CU(cudaGetLastError()); CU(cudaDeviceSynchronize());
                y=Clock::now();
            }
            if(rep==0){
                e.get(a);engines[0]->run(cams[f]);engines[0]->get(gold);
                require(a.keys==gold.keys && a.color==gold.color,"image mismatch");
                continue;
            }
            auto ms=[](auto delta){return chrono::duration<double,milli>(delta).count();};
            cout<<ds<<","<<methods[i].name<<","<<rep<<","<<f<<","<<fixed<<setprecision(6)
                <<ms(d-t)<<","<<ms(x-d)<<","<<ms(y-x)<<","<<ms(y-t)<<"\n";
        }
        cerr<<ds<<" "<<methods[i].name<<" "<<rep<<" OK\n";
    }
}
