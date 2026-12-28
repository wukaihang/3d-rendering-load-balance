// Exercise both production replay entry points. The injected observations and
// real measurements stay in separate diagnostics and never enter a ranking.
#define COORD_LIBRARY
#include "coord.cu"

struct Step {
    Camera cam;
    bool reset, force;
    FeedbackSample sample;
};
struct Log {
    int age, gate;
    bool use, build, reuse;
    double B, T;
    string phase;
    bool operator==(const Log &v) const {
        return tie(age,gate,use,build,reuse,B,T,phase)==tie(v.age,v.gate,v.use,v.build,v.reuse,v.B,v.T,v.phase);
    }
};
static void run(Bench &b,const string &name,const vector<Step> &steps,bool injected,ofstream &log) {
    Plan p("costV3");
    vector<Log> initial;
    unsigned builds=0,same=0;
    bool lower=false,upper=false,floor=false;
    for (bool uninterrupted:{false,true}) {
        double B=0,T=0;
        int age=0;
        bool valid=false;
        Camera prior{};
        for (unsigned i=0;i<steps.size();i++) {
            auto &s=steps[i];
            auto sample = injected ? &s.sample : nullptr;
            bool moved=s.reset || s.force || !sameViewCert(s.cam,prior);
            if (s.reset) B=T=0;
            age=moved ? 0 : age+1;
            if (moved) valid=false;
            bool repeated=!moved && s.cam.d==prior.d &&
                          equal(begin(s.cam.hidden),end(s.cam.hidden),begin(prior.hidden));
            int gate=max(4,min(120,int(B/max(.01,T/5.))));
            bool use=!repeated && (valid || age>=gate);
            bool build=use && !valid;
            prior=s.cam;
            double observed=0;
            if (uninterrupted)
                b.continuousFrame(s.cam,p,s.reset,s.force,sample);
            else
                b.timedFrame(s.cam,p,s.reset,s.force,observed,sample);
            const auto &r=b.row;
            require(r.previousB==B && r.previousT==T && b.age==age && r.gate==gate,"prior feedback or gate");
            require(use==r.use && build==(r.phase=="build") && (use&&!build)==(r.phase=="reuse") &&
                    repeated==(r.phase=="same"),"unexpected control state");
            require(repeated ? b.previous==T : b.previous>0,"missing or overwritten frame observation");
            if (!repeated && !uninterrupted && !injected) require(b.previous==observed,"wrong T");
            if (!repeated && injected) require(b.previous==s.sample.frame,"injected T");
            if (build) {
                require(r.build>0 && b.lastCost==(injected ? s.sample.build : r.build),"missing B");
                valid=true;
            } else require(b.lastCost==B,"overwritten B");
            lower|=gate==4;
            upper|=gate==120;
            floor|=B>0 && T<.05;
            builds+=build;
            same+=repeated;
            Log x{age,gate,use,build,use&&!build,b.lastCost,b.previous,r.phase};
            if (!uninterrupted) initial.push_back(x);
            else if (injected) require(initial.at(i)==x,"injection paths differ");
            log<<name<<','<<injected<<','<<uninterrupted<<','<<i<<','<<s.reset<<','<<s.force<<','<<age<<','
               <<gate<<','<<use<<','<<build<<','<<x.reuse<<','<<r.phase<<','<<B<<','<<T<<','
               <<b.lastCost<<','<<b.previous<<','<<r.build<<'\n';
            B=b.lastCost;
            T=b.previous;
        }
    }
    require(builds && same && lower && (!injected || (upper && floor)) && log.good(),"feedback coverage");
    log.flush();
}
int main(int argc,char **argv) {
    try {
        require(argc==5,"feedback cells trace cases output");
        vector<int> groups;
        auto data=loadCells(argv[1],groups);
        Bench b(data,4);
        ofstream log(argv[4]);
        log<<"trace,injected,wall,frame,reset,force,age,gate,use,build,reuse,phase,prior_B,prior_T,B,T,measured_build_ms\n"
           <<setprecision(17);
        ifstream cases(argv[3]);
        string name;
        int z=0,len=0;
        while (cases>>name>>z>>len) {
            vector<Step> script;
            for(auto &f:trace(argv[2],name,"W6",len))
                script.push_back({camera(f,z,groups),!f.id,!f.id || f.action=="new_view" || f.action=="anchor",{}});
            script.push_back({script.back().cam,false,false,{}});
            run(b,name,script,false,log);
        }
        require(cases.eof() && len,"feedback inputs");
        if (groups.size()>40) {
            vector<Step> script;
            int view=0;
            for (int stay:{7,130,3,40,2,60}) {
                auto f=basic();
                f.az=view%2?250:213; f.el=57;
                for(int j=0;j<stay;j++) {
                    f.frac=.4+.002*j;
                    // Cover an explicit refresh within a view and a full state reset.
                    bool reset=(!view || view==3) && !j;
                    bool force=j==16 && view==3;
                    script.push_back({camera(f,1,groups),reset,force,
                                      {view==0 ? 2. : .4,view<2 ? .02 : .5}});
                    if (j==5) script.push_back({script.back().cam,false,false,{999.,999.}});
                }
                ++view;
            }
            run(b,"mixed",script,true,log);
            run(b,"mixed",script,false,log);
        }
    } catch(const exception &e) { cerr<<e.what()<<'\n'; return 1; }
}
