#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif
using Key = unsigned long long;
struct V { float x,y,z; };
struct Tri { V v[3]; int group; };
struct Camera { V u,r,n,eye; float d; int w,h; int hidden[3]; };
struct Cluster { int start, end, group; };
struct Frame { int id; double az,el,frac; V n; int hidden[3]; string action; };
struct Image { Key* keys; unsigned* color; int offset, size; };
static_assert(sizeof(Key)==8 && sizeof(unsigned)==4,"key width");
static void require(bool b,const string& msg){ if(!b) throw runtime_error(msg); }
BOTH inline float dot3(V a,V b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
BOTH inline V scaled(V a,float b){ return {a.x*b,a.y*b,a.z*b}; }
BOTH inline V minus3(V a,V b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }
BOTH inline unsigned rgba(int g){
    unsigned h=unsigned(g)*2654435761u;
    return (0xff000000u|((h>>2)&0xbfbfbfu)|0x303030u);
}
static int groupId(char type, int id){
    require(id>=1 && id<=999 && (type=='M'||type=='F'||type=='H'),"invalid object key");
    return id + (type=='F'?1000:type=='H'?2000:0);
}
static Frame basic(){return {0,35,28,1,{1,1,0},{0,0,0},"start"};}
static vector<Frame> trace(const string& path,const string& dataset,const string& name,int cap){
    if(name=="demo"){
        vector<Frame> fs;
        for(int i=0;i<cap;i++){
            Frame f=basic(); f.id=i; f.frac=1.-.7*(i%12)/11.; f.az+=5*(i/12);
            if(i%3) f.hidden[0]=dataset=="R1"?3:2001;
            fs.push_back(f);
        }
        return fs;
    }
    require(name=="W0"||name=="W1"||name=="W2"||name=="W5"||name=="W6"||name=="W7"||name=="W8","unsupported trace");
    ifstream in(path); require(bool(in),"cannot open trace: "+path);
    string line; vector<Frame> out;
    while(getline(in,line)){
        stringstream row(line); string a[13];
        for(auto& col:a) getline(row,col,',');
        if(a[0]!=dataset || a[1]!=name) continue;
        Frame f=basic(); f.id=stoi(a[2]); f.az=stod(a[6]); f.el=stod(a[7]);
        f.action=a[5]; f.frac=stod(a[9]);
        require(sscanf(a[8].c_str(),"%f|%f|%f",&f.n.x,&f.n.y,&f.n.z)==3,"bad normal");
        stringstream h(a[10]); string id; int k=0;
        while(getline(h,id,'|')){
            require(k<3 && id.size()>=2,"invalid mask"); f.hidden[k++]=groupId(id[0],stoi(id.substr(1)));
        }
        require(f.id==int(out.size()) && f.frac>=0 && f.frac<=1,"bad trace sequence");
        out.push_back(f); if(int(out.size())==cap) break;
    }
    require(int(out.size())==cap,"not enough matching frames");
    return out;
}

struct Scene {
    using D = array<double,3>;
    D lo{1e100,1e100,1e100}, hi{-1e100,-1e100,-1e100}, origin{};
    double radius=0;
    vector<Tri> tris;
    vector<Cluster> clusters;
    int groups=0;
    static unsigned spread(unsigned a){
        a=(a|(a<<16))&0x030000ff;
        a=(a|(a<<8))&0x0300f00f;
        a=(a|(a<<4))&0x030c30c3;
        return (a|(a<<2))&0x09249249;
    }
    static unsigned axis(float c){return spread(unsigned(clamp((c+1.f)*511.5f,0.f,1023.f)));}
    static unsigned code(const Tri& t){
        V a=t.v[0],b=t.v[1],c=t.v[2];
        return axis((a.x+b.x+c.x)/3) | (axis((a.y+b.y+c.y)/3)<<1) | (axis((a.z+b.z+c.z)/3)<<2);
    }
    void parse(const string& prefix,char kind,bool measure){
        ifstream f(prefix+"/"+kind+".ts");
        require(bool(f),"missing .ts for "+prefix+"; run prepare.py");
        vector<V> verts; vector<bool> seen; string line; int obj=0; bool keep=false;
        while(getline(f,line)){
            const char* p=line.c_str();
            if(line.rfind("GOCAD TSurf",0)==0){
                obj++; keep=kind!='M'||(obj!=2&&obj!=4);
                verts.clear(); seen.clear();
                if(keep&&!measure)++groups;
            }else if(!keep) continue;
            else if(line.rfind("PVRTX ",0)==0 || line.rfind("VRTX ",0)==0){
                int id; D q;
                require(sscanf(p,"%*s %d %lf %lf %lf",&id,&q[0],&q[1],&q[2])==4 && id>0 && id<10000000,"bad vertex");
                if(measure){
                    for(int i=0;i<3;i++){lo[i]=min(lo[i],q[i]);hi[i]=max(hi[i],q[i]);}
                }else{
                    if(id>=int(verts.size())){verts.resize(id+1);seen.resize(id+1);}
                    require(!seen[id],"reused vertex ID"); seen[id]=true;
                    for(int i=0;i<3;i++)q[i]=(q[i]-origin[i])/radius;
                    verts[id]={float(q[0]),float(q[1]),float(q[2])};
                }
            }else if(!measure && (line.rfind("PATOM ",0)==0 || line.rfind("ATOM ",0)==0)){
                int id,ref;
                require(sscanf(p,"%*s %d %d",&id,&ref)==2 && id>0 && id<10000000 &&
                    ref>0 && ref<int(seen.size()) && seen[ref],"invalid atom");
                if(id>=int(verts.size())){verts.resize(id+1);seen.resize(id+1);}
                require(!seen[id],"reused atom ID");
                verts[id]=verts[ref];seen[id]=true;
            }else if(!measure && line.rfind("TRGL ",0)==0){
                int ids[3];
                require(sscanf(p,"TRGL %d %d %d",ids,ids+1,ids+2)==3,"bad face");
                for(int id:ids)require(id>0&&id<int(seen.size())&&seen[id],"unresolved index");
                tris.push_back({{verts[ids[0]],verts[ids[1]],verts[ids[2]]},groupId(kind,obj)});
            }
        }
    }
    Scene(const string& root,const string& ds){
        require(ds=="R1"||ds=="R2","choose R1 or R2");
        string kinds=ds=="R1"?"M":"HF";
        for(char k:kinds) parse(root+"/"+ds,k,true);
        for(int i=0;i<3;i++){
            origin[i]=(hi[i]+lo[i])*.5;
            radius+=(hi[i]-origin[i])*(hi[i]-origin[i]);
        }
        radius=sqrt(radius);require(radius>0 && isfinite(radius),"empty bounds");
        size_t expected=ds=="R1"?165717:5644546;
        tris.reserve(expected);
        for(char k:kinds) parse(root+"/"+ds,k,false);
        require(tris.size()==expected && groups==(ds=="R1"?73:937),"unexpected count, check source");
        for(int i=0,j;i<int(tris.size());i=j){
            for(j=i+1;j<int(tris.size())&&tris[j].group==tris[i].group;++j){}
            stable_sort(tris.begin()+i,tris.begin()+j,[](const Tri& a,const Tri& b){return code(a)<code(b);});
            for(int k=i;k<j;k+=1024)clusters.push_back({k,min(k+1024,j),tris[i].group});
        }
        cerr<<"dataset="<<ds<<" groups="<<groups<<" triangles="<<tris.size()<<" clusters="<<clusters.size()<<"\n";
    }
    vector<Camera> project(const vector<Frame>& frames,int w,int h)const{
        vector<Camera> cams; V prev{}; float mn=0,mx=0;
        for(auto& f:frames){
            double a=f.az*3.141592653589793/180, b=f.el*3.141592653589793/180;
            V r{float(-sin(a)),float(cos(a)),0},u{float(-cos(a)*sin(b)),float(-sin(a)*sin(b)),float(cos(b))};
            V eye{float(cos(a)*cos(b)),float(sin(a)*cos(b)),float(sin(b))};
            require(dot3(f.n,f.n)>0,"zero normal");
            V n=scaled(f.n,1.f/sqrtf(dot3(f.n,f.n)));
            if(n.x!=prev.x||n.y!=prev.y||n.z!=prev.z){
                mn=2; mx=-2;
                for(auto& t:tris)for(V v:t.v){float a0=dot3(n,v);mn=min(mn,a0);mx=max(mx,a0);}
                prev=n;
            }
            float sc=min(w,h)/2.1f;
            Camera c{scaled(u,-sc),scaled(r,sc),n,eye,f.frac>=1?2.f:float(mn+(mx-mn)*f.frac),w,h,{}};
            copy_n(f.hidden,3,c.hidden);cams.push_back(c);
        }
        return cams;
    }
    void hypergraph(Camera c,const string& file)const{
        int tx=(c.w+31)/32,ty=(c.h+31)/32;
        vector<vector<int>> edges(tx*ty);
        for(int i=0;i<int(clusters.size());i++){
            auto cl=clusters[i];float l=1e8f,r=-l,t=l,b=r;
            for(int j=cl.start;j<cl.end;j++)for(V v:tris[j].v){
                float x=c.w*.5f+dot3(v,c.r),y=c.h*.5f+dot3(v,c.u);
                l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);
            }
            for(int y=max(0,int(t/32));y<=min(ty-1,int(b/32));y++)
             for(int x=max(0,int(l/32));x<=min(tx-1,int(r/32));x++)edges[y*tx+x].push_back(i+1);
        }
        ofstream o(file); require(bool(o),"cannot create .hgr");
        o<<count_if(edges.begin(),edges.end(),[](auto& e){return e.size()>1;})<<" "<<clusters.size()<<" 10\n";
        for(auto& e:edges)if(e.size()>1){
            for(int v:e)o<<v<<" ";
            o<<"\n";
        }
        for(auto& x:clusters)o<<x.end-x.start<<"\n";
        o.close();require(bool(o),"cannot write graph");
    }
};

// The same two-sided, center-sampled orthographic test is used on each device.
// Shared edges are inclusive. Equal depths use the smaller stable primitive ID.
struct CertRaw {
    Key* anchor;
    unsigned *low, *wins, *tau;
    int block, nx;
};
// Ordered representation of finite floats. Treat both signed zeros as the same threshold.
BOTH inline unsigned orderedHeight(float h){
    if(h==0.f)return 0x80000000u;
    unsigned u;
#ifdef __CUDA_ARCH__
    u=__float_as_uint(h);
#else
    memcpy(&u,&h,4);
#endif
    return (u>>31)?~u:(u^0x80000000u);
}
template<bool Certify=false, bool WinnerOnly=false>
BOTH inline void raster(const Tri& tri,unsigned id,Camera c,Image img,CertRaw raw={},int winnerPixel=0){
    if(!Certify)for(int k=0;k<3;++k) if(tri.group==c.hidden[k])return;
    V v=tri.v[0],a=minus3(tri.v[1],v),b=minus3(tri.v[2],v);
    float x0=dot3(v,c.r)+.5f*c.w,y0=dot3(v,c.u)+.5f*c.h;
    float ax=dot3(a,c.r),ay=dot3(a,c.u),bx=dot3(b,c.r),by=dot3(b,c.u);
    float det=ax*by-ay*bx;
    if(fabsf(det)<1.e-10f)return;
    int xl=int(ceilf(x0+fminf(0,fminf(ax,bx))-.5f));
    int xr=int(floorf(x0+fmaxf(0,fmaxf(ax,bx))-.5f));
    int yl=int(ceilf(y0+fminf(0,fminf(ay,by))-.5f));
    int yr=int(floorf(y0+fmaxf(0,fmaxf(ay,by))-.5f));
    if(xl<0)xl=0;
    if(xr>=c.w)xr=c.w-1;
    if(yl<img.offset)yl=img.offset;
    int end=img.offset+img.size/c.w;
    if(yr>=end)yr=end-1;
    if constexpr(WinnerOnly){
        // The global reference key already identifies the triangle covering this sample.
        xl=xr=winnerPixel%c.w;
        yl=yr=winnerPixel/c.w;
    }
    for(int y=yl;y<=yr;y++) for(int x=xl;x<=xr;x++){
        float dx=x+.5f-x0,dy=y+.5f-y0;
        float s=(dx*by-dy*bx)/det,t=(ax*dy-ay*dx)/det;
        if(s<0||t<0||s+t>1.f)continue;
        V p{v.x+s*a.x+t*b.x,v.y+s*a.y+t*b.y,v.z+s*a.z+t*b.z};
        const float h=dot3(c.n,p);
        if(!Certify && h>c.d)continue;
        float depth=2.f-dot3(c.eye,p); // strictly positive, binary32 sorts as unsigned
        unsigned bits;
#ifdef __CUDA_ARCH__
        bits=__float_as_uint(depth);
#else
        memcpy(&bits,&depth,4);
#endif
        Key key=(Key(bits)<<32)|id;int idx=(y-img.offset)*c.w+x;
        if constexpr(Certify){
            int tile=(y/raw.block)*raw.nx+(x/raw.block);
            unsigned q=orderedHeight(h), bit=1u<<(tri.group%32);
            int word=tile*64+tri.group/32,slot=tile*2048+tri.group;
            if(key==raw.anchor[idx]){
#ifdef __CUDA_ARCH__
                atomicMax(raw.low+tile,q); atomicOr(raw.wins+word,bit);
#else
                raw.low[tile]=std::max(raw.low[tile],q); raw.wins[word]|=bit;
#endif
            }else if(!WinnerOnly && key<raw.anchor[idx]){
#ifdef __CUDA_ARCH__
                atomicMin(raw.tau+slot,q);
#else
                raw.tau[slot]=std::min(raw.tau[slot],q);
#endif
            }
            continue;
        }
#ifdef __CUDA_ARCH__
        atomicMin(img.keys+idx,key);
#else
        img.keys[idx]=std::min(img.keys[idx],key);
#endif
    }
}
