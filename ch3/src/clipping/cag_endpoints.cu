// The eight endpoint hypotheses originated in the review. Independently
// query the production sortedH kernel and the unculled local redraw at
// adjacent FP32 values taken from this build's unrounded intervals.
#define COORD_LIBRARY
#include "coord.cu"

int main(int argc, char** argv) {
    try {
        require(argc==3,"endpoints cells output");
        vector<int> groups;
        auto data=loadCells(argv[1],groups);
        Bench b(data,4);
        require(b.parallelLists,"set PARALLEL_LISTS=1");
        Plan plan("sortedH");
        ofstream out(string(argv[2])+".csv");
        out<<"az,el,nz,gpu,dot_eye_n,endpoint,F,nonempty,nonmonotone,reverse_pairs,reverse_tied_depth,wrong_endpoint,example_pixel,end_h,end_bits,min_h,min_bits,first_eligible_key,check_key\n"<<setprecision(10);
        ofstream edges(string(argv[2])+".edges.csv");
        edges<<"az,el,nz,gpu,nonempty,checks,errors\n";
        ofstream example(string(argv[2])+".witness.csv");
        example<<"az,el,gpu,x,y,step,m_bits,d_bits,endpoint_bits,reference,sortedH,endpoint_only\n";
        bool witnessed=false;
        for (array<int,3> view:vector<array<int,3>>{{213,57,0},{250,57,0},{121,54,0},{319,54,0},
                                                   {304,27,0},{66,27,0},{213,57,1},{250,57,1}}) {
            Frame f=basic(); f.az=view[0]; f.el=view[1];
            f.n=view[2]?V{0,0,1}:V{1,2,.2f};
            Camera c=camera(f,4,groups);
            float sign=dot3(c.n,c.eye);
            require(sign!=0.f,"unexpected exactly parallel");
            bool front=sign<0.f;
            selectGpu(0);
            b.frame(c,plan,true,true);
            for(int g=0;g<4;++g) {
                selectGpu(g);
                auto &l=b.lists[g];
                auto &d=b.gpu[g];
                vector<unsigned> off(N+1), low(N);
                CU(cudaMemcpy(off.data(),l.offset,4ull*(N+1),cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(low.data(),b.lowerBound[g],4ull*N,cudaMemcpyDeviceToHost));
                vector<Fragment> fs(off[N]);
                if(!fs.empty()) CU(cudaMemcpy(fs.data(),l.pool,sizeof(Fragment)*fs.size(),cudaMemcpyDeviceToHost));
                int nonempty=0,badmono=0,diff=0,wp=-1;
                long long pairs=0,tie=0;
                float we=0,wm=0;
                Key wk=0;
                for(int p=0;p<N;++p){
                    auto lo=off[p], hi=off[p+1];
                    if (lo==hi) { require(low[p]==~0u,"empty bound");continue; }
                    ++nonempty;
                    bool fail=false;
                    unsigned imin=lo;
                    for(unsigned i=lo+1;i<hi;++i) {
                        if(fs[i-1].key>=fs[i].key) throw runtime_error("key order");
                        bool inv=front?fs[i-1].h>fs[i].h:fs[i-1].h<fs[i].h;
                        if(inv) { fail=true; ++pairs; tie+=(fs[i-1].key>>32)==(fs[i].key>>32); }
                        if(fs[i].h<fs[imin].h) imin=i;
                    }
                    auto e=fs[front?lo:hi-1].h, m=fs[imin].h;
                    if(orderedHeight(m)!=low[p]) throw runtime_error("actual bound disagrees with exhaustive minimum");
                    badmono+=fail;
                    if(e>m) {
                        ++diff;
                        if(wp<0){ wp=p; we=e; wm=m; wk=fs[imin].key; }
                    }
                }
                CU(cudaMemset(b.queryCounts[g],0,8));
                thresholdEdges<true><<<N/256,256>>>(l.offset,l.pool,b.lowerBound[g],b.queryCounts[g]);
                unsigned q[2];
                CU(cudaMemcpy(q,b.queryCounts[g],8,cudaMemcpyDeviceToHost));
                require(q[0]==3u*nonempty && !q[1],"FP32 interval edges");
                edges<<view[0]<<','<<view[1]<<','<<f.n.z<<','<<g<<','<<nonempty<<','<<q[0]<<','<<q[1]<<'\n';
                if (view[0]==213 && view[1]==57 && !view[2] && g==0) {
                    const unsigned pixel=364*W+1577;
                    require(off[pixel+1]>off[pixel],"empty witness");
                    float m=fs[off[pixel]].h;
                    for(unsigned i=off[pixel];i<off[pixel+1];i++) m=min(m,fs[i].h);
                    float endpoint=fs[front?off[pixel]:off[pixel+1]-1].h;
                    require(endpoint>m,"endpoint simplification did not fail");
                    for(int step=-1;step<=1;++step) {
                        Camera test=c;
                        test.d=step==0?m:nextafterf(m,step<0?-INFINITY:INFINITY);
                        auto ref=b.localRef[g];
                        int end=b.count/4, blocks=(end+CLUSTER-1)/CLUSTER;
                        CU(cudaMemsetAsync(ref.keys,255,8ull*N,d.stream));
                        cellsKernel<false><<<blocks,CLUSTER,0,d.stream>>>(d.cells,0,end,test,ref,{},nullptr);
                        firstEligible<false,true><<<N/256,256,0,d.stream>>>(test,l.offset,l.pool,
                                                    d.image.keys,nullptr,b.lowerBound[g]);
                        verifyImage<false>(ref,d.image,b.auditErrors[g],"FP32 edges",g,d.stream);
                        Key actual,expected;
                        CU(cudaMemcpy(&expected,ref.keys+pixel,8,cudaMemcpyDeviceToHost));
                        CU(cudaMemcpy(&actual,d.image.keys+pixel,8,cudaMemcpyDeviceToHost));
                        Key shortcut=endpoint>test.d?~Key(0):actual;
                        require((expected==~Key(0))==(step<0),"wrong minimum threshold");
                        witnessed |= step==0 && shortcut!=expected;
                        example<<"213,57,0,1577,364,"<<step<<','<<bitsOf(m)<<','<<bitsOf(test.d)<<','
                               <<bitsOf(endpoint)<<','<<expected<<','<<actual<<','<<shortcut<<'\n';
                    }
                }
                out<<view[0]<<','<<view[1]<<','<<f.n.z<<','<<g<<','<<sign<<','<<(front?"front":"back")<<','
                   <<off[N]<<','<<nonempty<<','<<badmono<<','<<pairs<<','<<tie<<','<<diff;
                if(wp>=0) {
                    Camera test=c; test.d=wm;
                    auto ref=b.localRef[g];
                    int first=int(1LL*g*b.count/4), last=int(1LL*(g+1)*b.count/4);
                    int blocks=(last+CLUSTER-1)/CLUSTER-first/CLUSTER;
                    CU(cudaMemsetAsync(ref.keys,255,8ull*N,d.stream));
                    cellsKernel<false><<<blocks,CLUSTER,0,d.stream>>>(d.cells,first,last,test,ref,{},nullptr);
                    CU(cudaStreamSynchronize(d.stream));
                    Key got;
                    CU(cudaMemcpy(&got,ref.keys+wp,sizeof(Key),cudaMemcpyDeviceToHost));
                    require(got==wk && got!=~Key(0),"expected local candidate at minimum");
                    out<<','<<wp<<','<<we<<','<<bitsOf(we)<<','<<wm<<','<<bitsOf(wm)<<','<<wk<<','<<got<<'\n';
                } else out<<",,,,,,,\n";
                out.flush();
                require(out.good(),"write error");
            }
        }
        require(witnessed && example.good() && edges.good(),"missing endpoint witness");
    } catch(const exception &e) {cerr<<e.what()<<'\n';return 1;}
}
