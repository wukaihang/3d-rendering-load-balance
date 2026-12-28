// E1 control generation. Enumerate all unclipped candidates with no viewport
// culling and derive a nearest attainable cumulative frequency in FP32.
#define COORD_LIBRARY
#include "coord.cu"

static vector<string> fields(string line) {
    vector<string> columns;
    stringstream s(line);
    string x;
    while (getline(s,x,',')) columns.push_back(x);
    return columns;
}
struct Population {
    V normal;
    Camera view;
    vector<float> heights;
    array<Key,4> counts{};
    int low,high;
    void build(Bench &b,const vector<int> &groups,int az,double alpha) {
        Frame f=basic();
        f.az=az; f.el=57;
        auto base=camera(f,4,groups);
        const double a=f.az*3.141592653589793/180;
        double r=sqrt(1-alpha*alpha);
        f.n={float(alpha*base.eye.x-r*sin(a)),float(alpha*base.eye.y+r*cos(a)),
             float(alpha*base.eye.z)};
        normal=f.n;
        view=camera(f,4,groups);
        heights.clear(); counts.fill(0);
        for(int g=0;g<4;g++) {
            selectGpu(g);
            auto &d=b.gpu[g]; auto &l=b.lists[g];
            int first=int(1LL*g*b.count/4),end=int(1LL*(g+1)*b.count/4);
            int blocks=(end+CLUSTER-1)/CLUSTER-first/CLUSTER;
            l.build(view,d.cells,nullptr,d.image,first,end,blocks,d.stream);
            CU(cudaStreamSynchronize(d.stream));
            vector<Fragment> fragments(*l.sizeHost);
            if (!fragments.empty())
                CU(cudaMemcpy(fragments.data(),l.pool,16ull*fragments.size(),cudaMemcpyDeviceToHost));
            for(auto &v:fragments) {
                heights.push_back(v.h);
                for (int i=0;i<4;i++) counts[i]+=v.group==groups.at(i);
            }
        }
        selectGpu(0);
        require(!heights.empty(),"empty control view");
        sort(heights.begin(),heights.end());
        // The group mapping is ascending, both ties go to the first group.
        low=int(min_element(counts.begin(),counts.end())-counts.begin());
        high=int(max_element(counts.begin(),counts.end())-counts.begin());
        require(counts[low]!=counts[high],"undifferentiated hidden coverage");
        cerr<<"camera="<<az<<" alpha="<<alpha<<" F="<<heights.size()<<" low="<<groups[low]
            <<" high="<<groups[high]<<"\n";
    }
    pair<float,size_t> quantile(double target) const {
        const double rank=target*heights.size();
        auto h=heights.at(size_t(ceil(rank))-1);
        auto limits=equal_range(heights.begin(),heights.end(),h);
        auto lower=limits.first-heights.begin(), upper=limits.second-heights.begin();
        if(rank-lower < upper-rank)
            return {lower?heights[lower-1]:nextafterf(h,-INFINITY),lower};
        return {h,upper};
    }
};
int main(int argc,char **argv) {
    try {
        require(argc==3,"quantiles cells design");
        vector<int> groups;
        auto data=loadCells(argv[1],groups);
        Bench b(data,4);
        string root=string(argv[2])+"/";
        ifstream targets(root+"E1_targets.csv"),phase(root+"E1_phase.csv");
        ofstream cases(root+"E1_REGIS.cases.txt"), script(root+"E1_REGIS.trace.csv"),
                 audit(root+"E1_thresholds.csv"), coverage(root+"E1_coverage.csv");
        script<<setprecision(9);
        audit<<"trace,frame,target,d_bits,retained,F,actual,delta_pp,off_target,layer,hidden,coverage,same,dot\n"
             <<setprecision(17);
        coverage<<"az,alpha,group,F,layer_candidates,coverage,rank\n"<<setprecision(12);
        double delta[180]; bool active[180];
        string line;
        getline(phase,line);
        for (int i=0;i<180;i++) {
            getline(phase,line);
            auto row=fields(line);
            require(stoi(row.at(0))==i,"phase");
            delta[i]=stod(row.at(1)); active[i]=stoi(row.at(2));
        }
        Population pop;
        string previous;
        int count=0;
        getline(targets,line);
        while (getline(targets,line)) {
            auto row=fields(line);
            const string &name=row.at(0);
            require(row.at(2)=="57" && row.at(3)=="4" && row.at(7)=="180","target");
            string current=row[1]+"_"+row[4];
            if (previous!=current) {
                pop.build(b,groups,stoi(row[1]),stod(row[4]));
                previous=current;
                for(int j=0;j<4;j++)
                    coverage<<row[1]<<','<<row[4]<<','<<groups[j]<<','<<pop.heights.size()<<','<<pop.counts[j]
                            <<','<<double(pop.counts[j])/pop.heights.size()<<','
                            <<(j==pop.low?"low":j==pop.high?"high":"middle")<<'\n';
            }
            const string labels[]{"H1","F30","F38","M1"};
            int j=row[6]=="none"?-1:row[6]=="low"?pop.low:pop.high;
            cases<<name<<" 4 180\n"; ++count;
            float old=0; bool wasHidden=false;
            for(int i=0;i<180;i++) {
                double target=stod(row[5])+delta[i];
                auto [d,n]=pop.quantile(target);
                double actual=double(n)/pop.heights.size();
                bool hidden=j>=0 && active[i];
                bool same=i>0 && old==d && wasHidden==hidden;
                V v=pop.normal;
                script<<name<<",W6,"<<i<<",0,"<<i<<','<<(i?"edit":"new_view")<<','<<row[1]<<",57,"
                      <<v.x<<'|'<<v.y<<'|'<<v.z<<",d:"<<hex<<setfill('0')<<setw(8)<<bitsOf(d)<<dec<<','
                      <<(hidden?labels[j]:"")<<",0,0\n";
                audit<<name<<','<<i<<','<<target<<','<<bitsOf(d)<<','<<n<<','<<pop.heights.size()<<','
                     <<actual<<','<<100*(actual-target)<<','<<(abs(actual-target)>.01)<<','
                     <<(j<0?0:groups[j])<<','<<hidden<<','<<(j<0?0:double(pop.counts[j])/pop.heights.size())
                     <<','<<same<<','<<dot3(pop.view.eye,pop.view.n)<<'\n';
                old=d; wasHidden=hidden;
            }
        }
        require(count==90 && script.good() && audit.good() && cases.good() && coverage.good(),"E1 design");
    } catch(const exception &e) { cerr<<e.what()<<'\n';return 1; }
}
