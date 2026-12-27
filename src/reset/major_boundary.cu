// Floating-point differential tests against the same sample rule without cluster culling.
// All inputs are generated here. No performance measurements in this executable.
#define COORD_LIBRARY
#include "coord.cu"
#include <random>

enum Counter {eligible, required, oldSamples, oldInvalid, cullError, keepError, localError, cacheError,
              globalError, onEdge, onViewport, adjacent, newEligible, seen, lostValid,
#ifdef NEAR_CONTROL
              closeSamples, closeEligible, closeHistory,
#endif
              counters};

struct AuditSink {
    Camera c, prior;
    const Cell *cells;
    const Bounds *boxes;
    const Key *history;
    const unsigned char *intact;
    Key *reference;
    unsigned *count;
    bool initial;
    __device__ void operator()(int p, Key k, float h, int group) const {
        atomicAdd(count+seen,1u);
        Key old=initial ? ~Key(0) : history[p];
        bool ok=h<=c.d && !hidesCert(c,group);
#ifdef NEAR_CONTROL
        // At flat cells the two triangles have the same |det|. Re-evaluate the
        // exact projected edge differences, not the requested camera setting.
        Cell q=cells[unsigned(k)/2];
        if (q.a==q.b && q.b==q.c && q.c==q.d) {
            int u=int(q.loc%DX)-DX/2, v=int(q.loc/DX%DY)-DY/2;
            float dx=((u+1)*100.f/Scale-u*100.f/Scale)*c.r.x;
            float dy=((v+1)*100.f/Scale-v*100.f/Scale)*c.u.y;
            float det=fabsf(dx*dy);
            if (det>=1.e-10f && det<=2.1e-10f) {
                atomicAdd(count+closeSamples,1u);
                if (ok) atomicAdd(count+closeEligible,1u);
                if (old==k) atomicAdd(count+closeHistory,1u);
            }
        }
#endif
        if (old==k) {
            atomicAdd(count+oldSamples,1u);
            bool retained=survives(cells,old,p,c,prior.d);
            if (!ok) {
                atomicAdd(count+oldInvalid,1u);
                if (retained) atomicAdd(count+keepError,1u);
            } else if (!retained) atomicAdd(count+lostValid,1u);
        }
        int x=p%W,y=p/W;
        if (x==0 || x==W-1 || y==0 || y==H-1) atomicAdd(count+onViewport,1u);
        if (x%B==0 || x%B==B-1 || y%B==0 || y%B==B-1) atomicAdd(count+onEdge,1u);
        if (h==c.d || nextafterf(h,-INFINITY)==c.d || nextafterf(h,INFINITY)==c.d)
            atomicAdd(count+adjacent,1u);
        if (!ok) return;
        atomicMin(reference+p,k);
        atomicAdd(count+eligible,1u);
        Bounds box=boxes[unsigned(k)/2/CLUSTER];
        bool added=!initial && (h>prior.d || hidesCert(prior,group));
        if (added) atomicAdd(count+newEligible,1u);
        // Every eligible sample in a marked tile, and every admission outside
        // such tiles, must survive the incremental test. Full pass ignores it.
        bool needed=initial || added || !intact[(y/B)*NX+x/B];
        if (needed) atomicAdd(count+required,1u);
        bool rejected=discard(box,c);
        if (!initial && needed) {
            bool layer=box.group<0 || hidesCert(prior,box.group);
            bool band=c.d>prior.d && dot3(c.n,box.center)+projectedExtent(c.n,box.radius)>=prior.d-1.e-5f;
            rejected |= !layer && !band && !dirty(box,c,intact);
        }
        if (rejected) atomicAdd(count+cullError,1u);
    }
};
__global__ void combineRef(const Key *input, Key *out) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    out[p]=min(out[p],input[p]);
}
__global__ void sampleAnchor(const Cell *cells,const Key *keys,Camera c,unsigned *first,float *height) {
    if (*first<N) {
        V v=samplePoint(cells,unsigned(keys[*first]),*first,c);
        *height=dot3(c.n,v);
    } else *height=0;
}
__global__ void locate(const Key *keys,unsigned *first) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    if (keys[p]!=~Key(0)) atomicMin(first,p);
}
__global__ void compareRef(const Key *reference,const Cell *cells,Image img,unsigned *errors) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    Key k=reference[p];
    unsigned col=k==~Key(0) ? 0xff261e17u : rgba(1+cells[unsigned(k)/2].loc/(DX*DY));
    if (k!=img.keys[p] || col!=img.color[p]) atomicAdd(errors,1u);
}
// Independent triangles with a pixel-center vertex. Both sides of the production
// determinant cutoff are populated, including single-ULP neighbours.
__global__ void testDet(Key *keys,unsigned *errors,unsigned *totals) {
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    float dx=ldexpf(1.f,-int(t/4%9));
    float cutoff=1.e-10f,target=cutoff;
    int step=int(t/36)-16;
    for (int i=0;i<abs(step);i++) target=nextafterf(target,step<0?0.f:INFINITY);
    // Keep y perturbations representable by using z for the half-pixel translation.
    Camera c{{0,1,.5f},{1,0,0},{0,0,1},{0,0,1},2,1,2,{}};
    V a{0,0,1}, b{t&1 ? dx:-dx,0,1}, v{0,(t&2 ? target:-target)/dx,1};
    Image sample{keys+t,nullptr,1,1};
    raster(Tri{{a,b,v},1},7,c,sample);
    bool accept=target>=cutoff;
    if ((keys[t]!=~Key(0))!=accept) atomicAdd(errors,1u);
    atomicAdd(totals+unsigned(accept),1u);
}

int main() {
    try {
        constexpr unsigned seed=27021997;
        mt19937 gen(seed);
        vector<Cell> data;
        // Six distinct cluster types per device, with flat and sloped surfaces,
        // homogeneous and mixed groups, and coincident heights across partitions.
        for(int g=0;g<4;g++) for(int group=0;group<6;group++) for(int i=0;i<CLUSTER;i++) {
            int x=int(gen()%2300)-1150, y=int(gen()%1300)-650;
            int edgeX[]={-W/2,W/2-1,-1,0,31,32,63,64};
            int edgeY[]={-H/2,H/2-1,-1,0,3,4,35,36};
            int pitch=1<<(i/8%4);
            if (i<96) {
                x=int(floor((edgeX[i%8]+.5)/pitch));
                y=int(floor((edgeY[(i+int(i/8))%8]+.5)/pitch));
            }
            int layer=1+g*6+group;
            if (group==5 && (i&1)) --layer;
            float z=50.f*(1+group%3*2);
            if (group==4) z=-50;
            float slope=group==3 || group==5 ? float(int(gen()%11)-5) : 0;
            unsigned loc=unsigned(((layer-1)*DY+DY/2+y)*DX+DX/2+x);
#ifdef NEAR_CONTROL
            if (i<8) {
                // Place a horizontal bottom edge exactly on a pixel-centre row
                // for each of the four scales. Tilt the four controls so that
                // rejected flat triangles do not imply an empty scene.
                loc=unsigned(((layer-1)*DY+DY/2)*DX+DX/2);
                z=50.f/float(1<<(i%4));
                float tilt=i<4 ? 0.f:1.f;
                data.push_back(Cell{loc,z,z,z+tilt,z+tilt});
                continue;
            }
#endif
            data.push_back(Cell{loc,z,z+slope,z-slope,z+2*slope});
        }
        Bench b(data,4);
        Plan plan("final");
        unsigned *count[4]{};
        for(int g=0;g<4;g++) {
            selectGpu(g); count[g]=(unsigned*)allocateGpu(counters*sizeof(unsigned));
        }
        selectGpu(0);
        auto first=(unsigned*)allocateGpu(4);
        auto height=(float*)allocateGpu(4);
        auto global=(Key*)allocateGpu(8ull*N);
        auto scratch=(Key*)allocateGpu(8ull*N);
        CU(cudaMemset(count[0],0,counters*4));
        CU(cudaMemset(scratch,255,33*36*8));
        testDet<<<33,36>>>(scratch,count[0],count[0]+1);
        unsigned det[3]; CU(cudaMemcpy(det,count[0],12,cudaMemcpyDeviceToHost));
        cerr<<"seed="<<seed<<" determinant_rejected="<<det[1]<<" accepted="<<det[2]<<" wrong="<<det[0]<<"\n";
        require(!det[0] && det[1] && det[2],"determinant");
        cout<<"case,step,projection,pitch,normal,threshold,eligible,required,old,invalid,cull_error,keep_error,local_error,cache_error,global_error,tile_edge,viewport_edge,near_threshold,admitted,samples,lost_valid";
#ifdef NEAR_CONTROL
        cout<<",near_samples,near_eligible,near_old";
#endif
        cout<<"\n";
        cout<<setprecision(10);
        int n=0;
        #ifdef NEAR_CONTROL
        constexpr int projectionBegin=3;
#else
        constexpr int projectionBegin=0;
#endif
        for(int projection=projectionBegin;projection<6;projection++)
        for(int mag=0;mag<4;mag++)
        for(int normal=0;normal<5;normal++) {
            float pitch=float(1<<mag);
            float scale=Scale/100.f*pitch;
            V normals[]={{0,0,1},{1,0,0},{1,1.e-7f,0},{1.e-7f,0,1},{.44721359f,.89442718f,1.e-7f}};
            Camera cam{{0,scale,0},{scale,0,0},normals[normal],{0,0,1},2.f,W,H,{}};
            if (projection==1 || projection==2)
                cam.r.x=nextafterf(scale,projection==1 ? 0.f:INFINITY);
            if (projection>=3) {
                float det=projection==3 ? .5e-10f : projection==4 ? 1.e-10f : 2.e-10f;
                cam.u={0,det*Scale/(100.f*pitch),scale};
                cam.eye={0,-1,cam.u.y/scale};
            }
            float h=0;
            Camera prior=cam;
            for (int step=0;step<7;step++) {
                float below=nextafterf(h,-INFINITY),above=nextafterf(h,INFINITY);
                float values[]={2,above,h,below,h,2,-2};
                cam.d=values[step];
                fill(begin(cam.hidden),end(cam.hidden),0);
                if(step==1 || step==2) {cam.hidden[0]=1;cam.hidden[1]=7;cam.hidden[2]=13;}
                if(step==4) cam.hidden[0]=2;
                bool reset=!step;
                auto image=b.frame(cam,plan,reset,reset);
                require(reset || b.row.phase=="update","unexpected fallback");
                selectGpu(0);
                CU(cudaMemset(global,255,N*8ull));
                unsigned total[counters]{};
                for(int g=0;g<4;g++) {
                    selectGpu(g);
                    auto &d=b.gpu[g];
                    auto ref=b.localRef[g].keys;
                    CU(cudaMemset(count[g],0,counters*4));
                    CU(cudaMemset(ref,255,N*8ull));
                    int start=g*6*CLUSTER;
                    // cert=true with a sink visits every unmasked, unclipped sample.
                    cellsKernel<true><<<6,CLUSTER>>>(d.cells,start,start+6*CLUSTER,cam,d.image,{},nullptr,
                        nullptr,nullptr,{},AuditSink{cam,prior,d.cells,d.boxes,b.history[g],d.reuse,ref,count[g],reset});
                    checkLocal<<<N/256,256>>>(ref,d.image.keys,count[g]+localError);
                    CU(cudaMemcpy(b.history[g],ref,N*8ull,cudaMemcpyDeviceToDevice));
                    unsigned v[counters];
                    CU(cudaMemcpy(v,count[g],sizeof(v),cudaMemcpyDeviceToHost));
                    for (int i=0;i<counters;++i) total[i]+=v[i];
                    if(!g) {
                        if(reset) {
                            CU(cudaMemset(first,255,4));
                            locate<<<N/256,256>>>(ref,first);
                            sampleAnchor<<<1,1>>>(d.cells,ref,cam,first,height);
                            CU(cudaMemcpy(&h,height,4,cudaMemcpyDeviceToHost));
                        }
                        combineRef<<<N/256,256>>>(ref,global);
                    } else {
                        // Cache consistency is compared to actual sender bytes separately
                        // from the local reference test.
                        CU(cudaMemcpy(d.link.stage,d.image.keys,N*8ull,cudaMemcpyDeviceToHost));
                        selectGpu(0);
                        CU(cudaMemcpy(scratch,d.link.stage,N*8ull,cudaMemcpyHostToDevice));
                        CU(cudaMemset(first,0,4));
                        checkLocal<<<N/256,256>>>(scratch,d.r.cache,first);
                        unsigned err=0;
                        CU(cudaMemcpy(&err,first,4,cudaMemcpyDeviceToHost));
                        total[cacheError]+=err;
                        selectGpu(g);
                        CU(cudaMemcpy(d.link.stage,ref,N*8ull,cudaMemcpyDeviceToHost));
                        selectGpu(0);
                        CU(cudaMemcpy(scratch,d.link.stage,N*8ull,cudaMemcpyHostToDevice));
                        combineRef<<<N/256,256>>>(scratch,global);
                    }
                }
                CU(cudaMemset(first,0,4));
                compareRef<<<N/256,256>>>(global,b.gpu[0].cells,image,first);
                CU(cudaMemcpy(total+globalError,first,4,cudaMemcpyDeviceToHost));
                cout<<n<<","<<step<<","<<projection<<","<<pitch<<","<<normal<<","<<cam.d;
                for(auto value:total) cout<<","<<value;
                cout<<endl;
                for (int j=cullError;j<=globalError;++j) require(total[j]==0,"boundary mismatch");
                require(total[lostValid]==0,"unexpected invalidation");
                prior=cam;
            }
            n++;
        }
    } catch (const exception &e) {
        cerr<<e.what()<<"\n";
        return 1;
    }
}
