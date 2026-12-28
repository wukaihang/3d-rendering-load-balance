#pragma once
#include <algorithm>
#include <array>
#include <type_traits>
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
struct Frame {
    int id; double az,el,frac; V n; int hidden[3]; string action;
    // A direct clipping coordinate is explicitly tagged. Fractions retain
    // their old interpretation, including the fully open endpoint.
    bool direct = false;
    float threshold = 0;
};
struct Image { Key* keys; unsigned* color; int offset, size; };
static_assert(sizeof(Key)==8 && sizeof(unsigned)==4 && sizeof(float)==4 &&
              numeric_limits<float>::is_iec559, "key and FP32 format");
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
inline unsigned bitsOf(float x) {
    unsigned bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}
inline float fromBits(unsigned bits) {
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}
static double traceNumber(const string &s) {
    size_t end = 0;
    double x = stod(s, &end);
    require(end == s.size() && isfinite(x), "nonfinite or malformed trace value: " + s);
    return x;
}
static int traceIndex(const string &s) {
    require(!s.empty() && s.find_first_not_of("0123456789") == string::npos, "bad index: " + s);
    return stoi(s);
}
static void validateNormal(V n) {
    const float s = dot3(n,n);
    require(isfinite(s) && s > 0, "nonfinite or zero normal");
}
static void parseThreshold(Frame &f, const string &s) {
    f.direct = s.rfind("d:",0) == 0;
    if (f.direct) {
        require(s.size()==10 && s.find_first_not_of("0123456789abcdefABCDEF",2)==string::npos,
                "expected d: followed by eight hex digits");
        f.threshold = fromBits(unsigned(stoul(s.substr(2),nullptr,16)));
        require(isfinite(f.threshold), "nonfinite clipping coordinate");
    } else {
        f.frac = traceNumber(s);
        require(f.frac>=0 && f.frac<=1, "fraction out of range");
    }
}
static vector<Frame> trace(const string& path,const string& dataset,const string& name,int cap){
    require(name=="W5" || name=="W6", "unsupported trace");
    ifstream in(path); require(bool(in),"cannot open trace: "+path);
    string line; vector<Frame> out;
    while(getline(in,line)){
        stringstream row(line); string a[13];
        for(auto& col:a) getline(row,col,',');
        if(a[0]!=dataset || a[1]!=name) continue;
        Frame f=basic(); f.id=traceIndex(a[2]); f.az=traceNumber(a[6]); f.el=traceNumber(a[7]);
        f.action=a[5]; parseThreshold(f,a[9]);
        char extra;
        require(sscanf(a[8].c_str(),"%f|%f|%f%c",&f.n.x,&f.n.y,&f.n.z,&extra)==3,"bad normal");
        validateNormal(f.n);
        stringstream h(a[10]); string id; int k=0;
        require(a[10].empty() || a[10].back()!='|',"empty mask label");
        while(getline(h,id,'|')){
            require(k<3 && id.size()>=2,"invalid mask"); f.hidden[k++]=groupId(id[0],traceIndex(id.substr(1)));
        }
        require(f.id==int(out.size()) && f.frac>=0 && f.frac<=1,"bad trace sequence");
        out.push_back(f); if(int(out.size())==cap) break;
    }
    require(int(out.size())==cap,"not enough matching frames");
    return out;
}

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
template<bool Certify=false, class Sink=std::nullptr_t>
BOTH inline void raster(const Tri& tri,unsigned id,Camera c,Image img,CertRaw raw={},unsigned long long* fragments=nullptr, Sink sink=nullptr){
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
    for(int y=yl;y<=yr;y++) for(int x=xl;x<=xr;x++){
        float dx=x+.5f-x0,dy=y+.5f-y0;
        float s=(dx*by-dy*bx)/det,t=(ax*dy-ay*dx)/det;
        if(s<0||t<0||s+t>1.f)continue;
        V p{v.x+s*a.x+t*b.x,v.y+s*a.y+t*b.y,v.z+s*a.z+t*b.z};
        const float h=dot3(c.n,p);
        if(!Certify && std::is_same_v<Sink,std::nullptr_t> && h>c.d)continue;
        float depth=2.f-dot3(c.eye,p); // strictly positive, binary32 sorts as unsigned
        if (!(depth > 0.f && isfinite(depth) && isfinite(h)) || id == ~0u) {
#ifdef __CUDA_ARCH__
            printf("invalid sample: primitive=%u pixel=(%d,%d) depth=%g h=%g\n",id,x,y,depth,h);
            asm("trap;");
#else
            throw runtime_error("sample outside visibility key domain");
#endif
        }
        unsigned bits;
#ifdef __CUDA_ARCH__
        bits=__float_as_uint(depth);
#else
        memcpy(&bits,&depth,4);
#endif
        Key key=(Key(bits)<<32)|id;int idx=(y-img.offset)*c.w+x;
        if constexpr(!std::is_same_v<Sink,std::nullptr_t>){
#ifdef __CUDA_ARCH__
            sink(idx,key,h,tri.group);
#endif
            continue;
        }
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
            }else if(key<raw.anchor[idx]){
#ifdef __CUDA_ARCH__
                atomicMin(raw.tau+slot,q);
#else
                raw.tau[slot]=std::min(raw.tau[slot],q);
#endif
            }
            continue;
        }
#ifdef __CUDA_ARCH__
        if(fragments)atomicAdd(fragments,1ull);
        atomicMin(img.keys+idx,key);
#else
        img.keys[idx]=std::min(img.keys[idx],key);
#endif
    }
}
