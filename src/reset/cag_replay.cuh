#pragma once
// One immutable sequence, also used by the isolated memory replay.
#include <map>
#include <set>
struct Sequence {
    string name;
    int zoom;
    vector<Camera> cams;
    vector<int> force;
    vector<string> events;
    Key *gold=nullptr;
    Sequence(const string &file,const string &label,int scale,const vector<int> &groups)
        : name(label),zoom(scale) {
        for (auto &f:trace(file,label,"W6",180)) {
            auto c=camera(f,zoom,groups);
            bool cut=!f.id || f.action=="anchor" || f.action=="new_view" || !sameViewCert(c,cams.back());
            string event="start";
            if (!cut) {
                auto &a=cams.back();
                bool mask=!equal(begin(a.hidden),end(a.hidden),begin(c.hidden));
                if (!mask && c.d==a.d) event="same";
                else event=string(mask?"mask":"fixed")+(c.d<a.d?"_retreat":"_other");
            }
            cams.push_back(c);
            force.push_back(cut);
            events.push_back(event);
        }
    }
    Image reference(int i) const { return imageAt(gold+3ull*N*i/2,0,N); }
    void prepare(Bench &b,Key *buffer) {
        gold=buffer;
        selectGpu(0);
        b.useBoxes=false;
        for (int i=0;i<180;i++) {
            Image ref=b.draw(cams[i],1,0,true,true);
            CU(cudaMemcpy(reference(i).keys,ref.keys,12ull*N,cudaMemcpyDeviceToDevice));
        }
        CU(cudaDeviceSynchronize());
        b.useBoxes=true;
    }
};
static string cameraBits(const Camera &c) {
    ostringstream s;
    for (auto a:{c.u,c.r,c.n,c.eye})
        s<<bitsOf(a.x)<<','<<bitsOf(a.y)<<','<<bitsOf(a.z)<<',';
    s<<bitsOf(c.d);
    for (int g:c.hidden) s<<','<<g;
    return s.str();
}
static int blocksFor(int g,int n,int count) {
    int start=int(1LL*g*count/n),stop=int(1LL*(g+1)*count/n);
    return (stop+CLUSTER-1)/CLUSTER-start/CLUSTER;
}
