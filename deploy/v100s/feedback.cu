// T32 controlled adaptation of realized-throughput feedback to image strips.
#define GEO_FEEDBACK
#define GEO_EMBED
#include "render.cu"
using Strips=array<int,4>;

static Strips equalRows(int h){
    Strips z{};for(int g=0;g<4;g++)z[g]=h*(g+1)/4-h*g/4;
    return z;
}
static Strips advanceRows(const Runner& engine,Strips old,int h){
    double rate[4]{},sum=0;
    for(int g=0;g<4;g++){
        double t=double(engine.localMs[g]);
        if(!(t>0 && isfinite(t)))return old;
        sum+=(rate[g]=old[g]/t);
    }
    // Damped proportional feedback. Guarantee nonempty, disjoint bands.
    Strips sizes{};double target=0;int y=0;
    for(int g=0;g<4;g++){
        target+=0.5*(old[g]+h*rate[g]/sum);
        int next=g==3?h:std::clamp(int(round(target)),y+1,h-3+g);
        sizes[g]=next-y;y=next;
    }
    return sizes;
}
static void applyRows(Runner& engine,Strips rows,int w,int h){
    int y=0;
    for(int g=0;g<4;g++){
        require(rows[g]>0 && y+rows[g]<=h,"invalid strip bounds");
#ifdef __CUDACC__
        auto& worker=engine.workers[g];
        worker.img=imageAt(worker.img.keys,y,rows[g]*w);
        engine.in.data[g]=g?imageAt(worker.link.to,y,rows[g]*w):worker.img;
#else
        engine.jobs[g].rows=rows[g]; engine.jobs[g].y=y;
#endif
        y+=rows[g];
    }
    require(y==h,"uncovered rows");
}
int main(int argc,char** argv){
    try{
        require(argc==11,"feedback data ds trace_csv trace frames w h reps prefix auto|host");
        string ds=argv[2],tr=argv[4],out=argv[9];
        int n=stoi(argv[5]),w=stoi(argv[6]),h=stoi(argv[7]),reps=stoi(argv[8]);
        require(n>=1&&n<=600&&w>=32&&w<=4096&&h>=32&&h<=4096&&reps>=0&&reps<=50,"invalid shape");
        Scene scene(argv[1],ds);auto cams=scene.project(trace(argv[3],ds,tr,n),w,h);
        auto jobs=layout(scene,h,4,4,"-");
        // Allocate capacity once. Pack key and color planes contiguously at each new size.
        for(auto& j:jobs){j.rows=h;j.y=0;}
        Runner engine(scene,std::move(jobs),w*h,string(argv[10])=="host");
        Runner gold(scene,layout(scene,h,1,1,"-"),w*h,true);
        Output actual(w*h),expected(w*h);
#ifdef __CUDACC__
        string backend="cuda";
#else
        string backend="cpu_emulation";
#endif
        ofstream f(out+"/feedback.csv");
        f<<"backend,dataset,trace,rep,method,frame,rows0,rows1,rows2,rows3,local0_ms,local1_ms,local2_ms,local3_ms,remote_B,ms,wrong_pixels\n";
        for(int rep=0;rep<=reps;rep++)for(int k=0;k<2;k++){
            bool adaptive=((rep+k)%2)==1;
            Strips rows=equalRows(h);
            applyRows(engine,rows,w,h);for(int i=0;i<3;i++)engine.run(cams[0]);
            for(int i=0;i<n;i++){
                auto t=Clock::now();applyRows(engine,rows,w,h);
                engine.run(cams[i]);
                auto future=adaptive?advanceRows(engine,rows,h):rows;
                double ms=elapsed(t);int err=0;
                if(rep==0){
                    engine.get(actual);gold.run(cams[i]);gold.get(expected);
                    for(int j=0;j<w*h;j++)err+=actual.keys[j]!=expected.keys[j]||actual.color[j]!=expected.color[j];
                }
                f<<backend<<","<<ds<<","<<tr<<","<<rep<<","<<(adaptive?"rate50":"equal")<<","<<i;
                for(auto y:rows)f<<","<<y;
                for(auto z:engine.localMs)f<<","<<z;
                f<<","<<12ll*w*(h-rows[0])<<","<<ms<<","<<(rep?"NA":to_string(err))<<"\n";
                if(err){f.flush();throw runtime_error("strip image mismatch");}
                rows=future;
            }
        }
        f.close();require(bool(f),"feedback output");
    }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
