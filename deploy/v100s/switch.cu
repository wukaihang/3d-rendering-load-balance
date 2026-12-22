// Online service over four resident layouts. W8 = calibration, W7 = separate temporal orders.
#define GEO_EMBED
#include "render.cu"
struct Choice {string label; int table[4][8];};
static bool equalState(const Camera& a,const Camera& b){
    for(auto z:{minus3(a.r,b.r),minus3(a.u,b.u),minus3(a.n,b.n)})
        if(z.x||z.y||z.z)return false;
    if(a.d!=b.d)return false;
    for(int i=0;i<3;i++)if(a.hidden[i]!=b.hidden[i])return false;
    return true;
}
int main(int argc,char** argv){
    try{
        require(argc==11,"switch data ds csv width height n samples prefix auto|host fit|check|time");
        string ds=argv[2],out=argv[8],phase=argv[10];
        bool fit=phase=="fit",check=phase=="check",host=string(argv[9])=="host";
        int w=stoi(argv[4]),h=stoi(argv[5]),n=stoi(argv[6]),repeat=stoi(argv[7]);
        require(w>=32&&w<=4096&&h>=32&&h<=4096&&n>0&&n<=600&&repeat>0&&repeat<=100,"invalid shape");
        require(fit||check||phase=="time","bad phase");
        auto begin=Clock::now();
        Scene scene(argv[1],ds);
        auto states=scene.project(trace(argv[3],ds,"W8",8),w,h);
        auto input=scene.project(trace(argv[3],ds,"W7",n),w,h);
        unique_ptr<Runner> plan[4];
        int counts[]={1,4,4,4}, bands[]={1,1,2,4};
        for(int i=0;i<4;i++){
            plan[i]=make_unique<Runner>(scene,layout(scene,h,counts[i],bands[i],"-"),w*h,host);
            plan[i]->run(states[0]);
        }
        cerr<<"load_and_prewarm_ms="<<elapsed(begin)<<"\n";
        if(fit){
            ofstream f(out+"/pair_times.csv");
            f<<"rep,previous,state,layout,ms\n";
            for(int rep=0;rep<repeat;rep++)for(int j=0;j<128;j++){
                int k=(j*37+rep*19)%128,s=k/16,a=k/4%4,q=k%4;
                plan[a]->run(states[s]);auto t=Clock::now();plan[q]->run(states[s]);double ms=elapsed(t);
                f<<rep<<","<<a<<","<<s<<","<<q<<","<<setprecision(9)<<ms<<"\n";
            }
            f.close();require(bool(f),"pair_times.csv");return 0;
        }
        ifstream policyFile(out+"/policies.txt");vector<Choice> policies;Choice x;
        while(policyFile>>x.label){
            for(auto& row:x.table)for(int& v:row)require(bool(policyFile>>v)&&v>=0&&v<4,"policy table");
            policies.push_back(x);
        }
        require(!policies.empty(),"no policies");
        ofstream f(out+"/"+phase+"_online.csv");
        f<<"phase,rep,policy,frame,state,previous,layout,ms,wrong_pixels\n";
        Output actual(w*h),gold(w*h);
        for(int rep=0;rep<(check?1:repeat);rep++)for(int z=0;z<int(policies.size());z++){
            auto& p=policies[(z+rep+(check?0:1))%policies.size()];
            int a=0;plan[0]->run(states[0]);
            for(int i=0;i<n;i++){
                auto t=Clock::now();int s=0;
                for(;s<8;s++)if(equalState(input[i],states[s]))break;
                require(s<8,"unknown W7 state");
                int q=p.table[a][s];
                plan[q]->run(input[i]);double ms=elapsed(t);
                int errors=0;
                if(check){
                    plan[q]->get(actual);plan[0]->run(input[i]);plan[0]->get(gold);
                    for(int j=0;j<w*h;j++)errors+=actual.keys[j]!=gold.keys[j]||actual.color[j]!=gold.color[j];
                }
                f<<phase<<","<<(check?0:rep+1)<<","<<p.label<<","<<i<<","<<s<<","<<a<<","<<q<<","<<ms<<","<<(check?to_string(errors):"NA")<<"\n";
                if(errors){f.flush();throw runtime_error("policy image mismatch");}
                a=q;
            }
        }
        f.close();require(bool(f),"write online output");
    }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
