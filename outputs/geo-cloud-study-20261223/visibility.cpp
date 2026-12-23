// Fixed-camera W6, single pixel center sample. CPU diagnostic, not a frame-time benchmark.
#include <vector>
#include <zlib.h>
struct Fragment { unsigned long long key; float h; int group; };
static_assert(sizeof(Fragment)==16);
constexpr int w=1920, hgt=1080, pixels=w*hgt, edge=32;
static std::vector<std::vector<Fragment>> buffer(pixels);
static void collect(int pixel,unsigned long long key,float h,int group){
    buffer[pixel].push_back({key,h,group});
}
#include "collect.hpp"

template<typename T> static void append(vector<Bytef>& a, const T& v){
    auto p=reinterpret_cast<const Bytef*>(&v);
    a.insert(a.end(),p,p+sizeof(v));
}
static size_t zipped(const vector<Bytef>& a){
    if(a.empty())return 0;
    vector<Bytef> out(compressBound(a.size()));
    uLongf len=out.size();
    require(compress2(out.data(),&len,a.data(),a.size(),1)==Z_OK,"zlib");
    return len;
}
// Output the minimum number of group hides to reveal f, capped at three.
// All groups are individually hideable, and equality includes the threshold.
static int needed(const vector<Fragment>& v,int i,float low,float high){
    const auto& f=v[i];
    if(f.h>high)return 3;
    float first=max(low,f.h);
    int seen[2]{},n=0;
    for(int j=0;j<i;j++){
        const auto& b=v[j];
        if(b.h>first)continue;
        if(b.group==f.group)return 3;
        if(b.group==seen[0]||b.group==seen[1])continue;
        if(n==2)return 3;
        seen[n++]=b.group;
    }
    return n;
}
// Simple strong baseline. If h is nondecreasing we need at most the first
// three distinct groups. Otherwise keep everything in (low,high] plus
// the first three distinct groups in the persistent prefix h<=low.
static size_t simple(const vector<Fragment>& v,float low,float high){
    bool rising=is_sorted(v.begin(),v.end(),[](auto& a,auto& b){return a.h<b.h;});
    int groups[3]{},n=0;
    size_t count=0;
    for(auto& f:v){
        if(f.h>high)continue;
        if(!rising && f.h>low){++count;continue;}
        if(n<3 && find(groups,groups+n,f.group)==groups+n){groups[n++]=f.group;++count;}
    }
    return count;
}
// In the depth-sorted prefix keep up to three smallest per-group h values.
// Anyone with >=3 blockers already fails. Otherwise the list stores all blockers.
static void linear(const vector<Fragment>& v,float low,float high,vector<Fragment>& out){
    pair<float,int> best[3];
    int n=0;
    for(auto& f:v){
        if(f.h>high)continue;
        float earliest=max(low,f.h);
        bool ok=n<3 || best[2].first>earliest;
        int j=0;
        for(;j<n&&best[j].second!=f.group;++j){}
        if(ok && (j==n || best[j].first>earliest))out.push_back(f);
        if(j<n && best[j].first<=f.h)continue;
        if(j==3 && best[2].first<=f.h)continue;
        if(j==n && n<3)++n;
        j=min(j,2);
        best[j]={f.h,f.group};
        while(j && best[j-1].first>best[j].first){swap(best[j-1],best[j]);--j;}
    }
}
static Key answer(const vector<Fragment>& v,const Camera& c){
    for(auto& f:v)if(f.h<=c.d && find(c.hidden,c.hidden+3,f.group)==c.hidden+3)return f.key;
    return ~Key(0);
}
static void writePixel(vector<Bytef>& bytes,int p,const vector<Fragment>& v){
    if(v.empty())return;
    append(bytes,p);append(bytes,unsigned(v.size()));
    for(auto& f:v)append(bytes,f);
}
static size_t frameBytes(const vector<unsigned>& now,const vector<unsigned>& last,bool anchor){
    vector<Bytef> a;
    if(anchor){
        auto begin=reinterpret_cast<const Bytef*>(now.data());
        a.assign(begin,begin+4*pixels);
    }else{
        for(int y=0;y<hgt;y+=edge)for(int x=0;x<w;x+=edge){
            int end=min(hgt,y+edge);
            bool same=true;
            for(int j=y;j<end&&same;++j){
                int s=j*w+x;
                same=!memcmp(now.data()+s,last.data()+s,4*edge);
            }
            if(same)continue;
            append(a,unsigned((y/edge)*(w/edge)+x/edge));
            for(int j=y;j<end;++j){
                auto begin=reinterpret_cast<const Bytef*>(now.data()+j*w+x);
                a.insert(a.end(),begin,begin+4*edge);
            }
        }
    }
    return zipped(a);
}
static void segment(const Scene& scene,const string& name,int seg,const vector<Camera>& cams){
    int base=seg*60;
    const auto& ref=cams[base];
    for(auto& v:buffer)v.clear();
    Camera all=ref;
    fill(all.hidden,all.hidden+3,0);
    all.d=numeric_limits<float>::infinity();
    vector<Key> scratch(pixels,~Key(0));
    for(unsigned i=0;i<scene.tris.size();++i)
        raster(scene.tris[i],i,all,{scratch.data(),nullptr,0,pixels});
    float low=cams[600+2*seg].d, high=cams[601+2*seg].d;
    vector<Bytef> full,packet;
    vector<int> occupied;
    vector<vector<Fragment>> kept;
    size_t count=0,all2=0,narrow[3]={},errors=0;
    size_t baseline=0,local[2]{},load[2][4]{};
    struct Stream {
        vector<Bytef> layers,delta[60];
        size_t deltaBytes() const{
            size_t bytes=0;
            for(auto& d:delta)bytes+=zipped(d);
            return bytes;
        }
    } streams[2][4];
    vector<Fragment> merged,check;
    vector<Fragment> parts[4];
    auto depthLess=[](auto& a,auto& b){return a.key<b.key;};
    for(int p=0;p<pixels;++p){
        auto& v=buffer[p];
        if(v.empty())continue;
        sort(v.begin(),v.end(),[](auto& a,auto& b){return a.key<b.key;});
        occupied.push_back(p);
        kept.emplace_back();
        count+=v.size();
        for(int i=0;i<int(v.size());++i){
            all2+=needed(v,i,-INFINITY,INFINITY)<=2;
            int k=needed(v,i,low,high);
            for(int t=k;t<=2;++t)++narrow[t];
            if(k<=2)kept.back().push_back(v[i]);
        }
        writePixel(full,p,v);
        writePixel(packet,p,kept.back());
        baseline+=simple(v,low,high);
        auto same=[&](){return check.size()==kept.back().size()&&equal(check.begin(),check.end(),
            kept.back().begin(),[](auto& a,auto& b){return a.key==b.key;});};
        check.clear();linear(v,low,high,check);
        require(same(),"linear scan mismatch");
        for(int mode=0;mode<2;++mode){
            for(auto& part:parts)part.clear();
            for(auto& f:v){
                size_t id=unsigned(f.key);
                int gpu=mode==0?4*id/scene.tris.size():(id/1024)%4;
                parts[gpu].push_back(f);
                ++load[mode][gpu];
            }
            merged.clear();
            Key reconstructed[60];
            fill(reconstructed,reconstructed+60,~Key(0));
            for(int j=0;j<4;++j){
                auto& part=parts[j];
                if(part.empty())continue;
                check.clear();linear(part,low,high,check);
                merged.insert(merged.end(),check.begin(),check.end());
                auto& s=streams[mode][j];
                writePixel(s.layers,p,check);
                Key prev=~Key(0);
                for(int z=0;z<60;++z){
                    auto key=answer(part,cams[base+z]);
                    require(key==answer(check,cams[base+z]),"local query mismatch");
                    reconstructed[z]=min(reconstructed[z],key);
                    if(key!=prev){
                        append(s.delta[z],p);append(s.delta[z],key);
                        prev=key;
                    }
                }
            }
            for(int z=0;z<60;++z)
                require(reconstructed[z]==answer(kept.back(),cams[base+z]),"composited query mismatch");
            local[mode]+=merged.size();
            sort(merged.begin(),merged.end(),depthLess);
            check.clear();linear(merged,low,high,check);
            require(same(),"shard merge mismatch");
        }
    }
    vector<unsigned> now(pixels,0xff261e17u),last=now;
    size_t tiles=0;
    for(int f=base;f<base+60;++f){
        auto& c=cams[f];
        require(!memcmp(&c.r,&ref.r,sizeof(V))&&!memcmp(&c.u,&ref.u,sizeof(V))
            &&!memcmp(&c.n,&ref.n,sizeof(V))&&!memcmp(&c.eye,&ref.eye,sizeof(V))
            &&c.d>=low&&c.d<=high&&c.hidden[2]==0,"window out of range");
        for(size_t j=0;j<occupied.size();++j){
            int p=occupied[j];Key key=answer(buffer[p],c);
            errors+=key!=answer(kept[j],c);
            now[p]=key==~Key(0)?0xff261e17u:rgba(scene.tris[unsigned(key)].group);
        }
        tiles+=frameBytes(now,last,f==base);
        swap(now,last);
    }
    cout<<name<<","<<seg<<","<<dot3(ref.eye,ref.n)<<","<<occupied.size()<<","<<count<<","<<all2<<","
        <<narrow[0]<<","<<narrow[1]<<","<<narrow[2]<<","<<zipped(full)<<","<<zipped(packet)<<","
        <<tiles<<","<<errors<<","<<baseline;
    for(int m=0;m<2;++m){
        cout<<","<<local[m];
        for(auto x:load[m])cout<<","<<x;
    }
    for(auto& mode:streams)for(auto& s:mode)cout<<","<<zipped(s.layers)<<","<<s.deltaBytes();
    cout<<endl;
    require(!errors,"winner mismatch");
}
int main(int argc,char** argv){
    require(argc==3,"probe DATA_ROOT TRACE_CSV");
    cerr<<"zlib "<<zlibVersion()<<endl;
    cout<<"scene,segment,eye_dot_normal,occupied_pixels,fragments,all_k2,range_k0,range_k1,range_k2,full_layers_B,range_k2_B,delta_rgba_B,mismatches,simple_k2,contig_k2,contig_0,contig_1,contig_2,contig_3,stripe_k2,stripe_0,stripe_1,stripe_2,stripe_3";
    for(auto m:{"contig","stripe"})for(int j=0;j<4;++j)cout<<","<<m<<"_"<<j<<"_layers_B,"<<m<<"_"<<j<<"_keys_B";
    cout<<endl;
    for(string ds:{"R1","R2"}){
        Scene s(argv[1],ds);
        auto fs=trace(argv[2],ds,"W6",600);
        for(int seg=0;seg<10;++seg)for(double d:{.20,.86}){
            auto f=fs[60*seg]; f.frac=d;fs.push_back(f);
        }
        auto cams=s.project(fs,w,hgt);
        for(int seg=0;seg<10;++seg)segment(s,ds,seg,cams);
    }
}
