// Chapter 3 session renderer (CUDA measurement backend).
//
// Renders the six script classes (W1, W2, W5, W6, Motion, Relief) for R1/R2 at
// 1080p and 540p and emits, per script:
//   * truth frames               (.rgba)       -- reference / base-stream source
//   * per-frame per-component    (.diff)       -- counterfactual B_j + changed pixels
//   * per-frame per-tile         (.tiles)      -- exact tile summary (anchor)
//   * per-frame camera table     (.frames.csv) -- camera / clip / mask / zoom
//   * per-dataset cluster boxes  (.clusters.bin) -- coarse geometry for 3-1
//
// Operation components (可撤销的操作分量):
//   op 0 view  -- camera rotation  (eye, right, up)
//   op 1 cut   -- clipping plane   (normal, distance)
//   op 2 hide  -- visibility mask  (three hidden group ids)
//   op 3 light -- relief shading   (flat vs face-lit; only varies in Relief)
//
// Scope can be narrowed for smoke tests via DATASETS, WIDTHS, SCRIPTS.
#define GEO_EMBED
#include "render.cu"
#include <cstdlib>
#include "certificate.hpp"

// Face-normal diffuse shading, identical to the exploratory V5 Relief script.
__global__ void relief(const Tri* tris, Image img){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=img.size || img.keys[i]==~Key(0))return;
    Tri t=tris[unsigned(img.keys[i])];V a=minus3(t.v[1],t.v[0]),b=minus3(t.v[2],t.v[0]);
    V c{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    float light=fminf(1.f,.23f+.77f*fabsf(dot3(c,V{.36f,.48f,.80f}))*rsqrtf(fmaxf(dot3(c,c),1.e-30f)));
    unsigned col=img.color[i],y=0xff000000u;
    for(int k=0;k<24;k+=8)y|=unsigned(float((col>>k)&255)*light+.5f)<<k;
    img.color[i]=y;
}

// Exact per-tile summary from a finished rasterization (truth frame).
__global__ void tileSummary(const Key* keys,const Tri* tris,int w,int h,int tile,int nx,int ny,
                            int groupWords,unsigned* gmask,unsigned* dmin,unsigned* dmax){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=nx*ny)return;
    int tx=t%nx, ty=t/nx;
    int x0=tx*tile, y0=ty*tile, x1=min(x0+tile,w), y1=min(y0+tile,h);
    unsigned lo=0xffffffffu, hi=0u;
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
        Key k=keys[y*w+x];
        if(k==~Key(0))continue;
        unsigned depth=unsigned(k>>32), id=unsigned(k);
        lo=min(lo,depth); hi=max(hi,depth);
        int g=tris[id].group;
        atomicOr(&gmask[t*groupWords+g/32],1u<<(g%32));
    }
    dmin[t]=lo; dmax[t]=hi;
}

static void writeClusters(const Scene& sc,const string& path){
    ofstream f(path,ios::binary);require(bool(f),"cannot create cluster file");
    for(auto& cl:sc.clusters){
        float lo[3]={1e30f,1e30f,1e30f},hi[3]={-1e30f,-1e30f,-1e30f};
        for(int j=cl.start;j<cl.end;j++)for(int k=0;k<3;k++){
            V v=sc.tris[j].v[k];float p[3]={v.x,v.y,v.z};
            lo[k]=fminf(lo[k],p[k]);hi[k]=fmaxf(hi[k],p[k]);
        }
        int group=cl.group;
        f.write((char*)&group,4);f.write((char*)lo,12);f.write((char*)hi,12);
    }
    f.close();require(!f.fail(),"cluster write");
}

static vector<string> csvList(const char* env,const vector<string>& def){
    if(!env)return def;
    string s=env;vector<string> out;string cur;
    for(char ch:s){if(ch==','){if(!cur.empty())out.push_back(cur);cur.clear();}else cur+=ch;}
    if(!cur.empty())out.push_back(cur);
    return out.empty()?def:out;
}

int main(int argc,char** argv){
    try{
        require(argc==4,"usage: render_session data_dir trace_csv out_dir");
        string data=argv[1], traceCsv=argv[2], outDir=argv[3];
        auto datasets=csvList(getenv("DATASETS"),{"R1","R2"});
        auto scripts=csvList(getenv("SCRIPTS"),{"W1","W2","W5","W6","Motion","Relief"});
        auto widthText=csvList(getenv("WIDTHS"),{"1920","960"});
        vector<int> widths;for(auto& w:widthText)widths.push_back(stoi(w));
        cout<<"model,trace,width,frame,action,gpu_ms\n";
        for(string ds:datasets){
            Scene sc(data,ds);
            int maxGroup=0;
            for(auto& c:sc.clusters)maxGroup=max(maxGroup,c.group);
            int groupWords=(maxGroup+31)/32;   // group ids are sparse (R2: 1001..2001)
            writeClusters(sc,outDir+"/"+ds+".clusters.bin");
            for(int w:widths){
                int h=w*9/16,n=w*h;
                int tile=32,nx=(w+tile-1)/tile,ny=(h+tile-1)/tile;
                size_t gw=(size_t)nx*ny*groupWords, dw=(size_t)nx*ny;
                vector<unsigned> tileBuf(gw+2*dw);
                unsigned *dgmask,*ddmin,*ddmax;
                cudaMalloc(&dgmask,gw*4);cudaMalloc(&ddmin,dw*4);cudaMalloc(&ddmax,dw*4);
                Runner gpu(sc,layout(sc,h,1,1,"-"),n,true);
                auto& g=gpu.workers[0];
                cudaEvent_t t0,t1;CU(cudaEventCreate(&t0));CU(cudaEventCreate(&t1));
                for(string id:scripts){
                    bool move=id=="Motion"||id=="Relief";
                    auto fs=trace(traceCsv,ds,move?"W6":id,120);
                    if(move)for(int f=0;f<120;++f){
                        auto& x=fs[f];double s=min(90,f);
                        x.az=15+1.6*s+(f>=60?50:0);
                        x.el=31+18*sin(.07*s);
                        x.n={1,.5f,.2f};
                        x.frac=.62+.30*sin(.105*s);
                        x.action=f>=90?"hold":f==60?"jump":"move";
                        if(f>=90)copy_n(fs[90].hidden,3,x.hidden);
                    }
                    auto cams=sc.project(fs,w,h);
                    for(int rep=0;rep<12;++rep)gpu.run(cams[0]);
                    string base=outDir+"/"+ds+"_"+id+"_"+to_string(w);
                    ofstream rgba(base+".rgba",ios::binary);
                    ofstream frames(base+".frames.csv");
                    frames<<"frame,az,el,nx,ny,nz,frac,d,h0,h1,h2,zoom,action\n";
                    ofstream diff(base+".diff",ios::binary);
                    ofstream tiles(base+".tiles",ios::binary);
                    int header[4]={nx,ny,tile,groupWords};
                    tiles.write((char*)header,sizeof(header));
                    // C1 exact validity certificate: per-tile reuse mask vs the
                    // anchor frame (recomputed whenever the view changes).
                    ofstream cert(base+".cert",ios::binary);
                    size_t nt=(size_t)nx*ny;
                    Key* anchorKeys=nullptr;cudaMalloc(&anchorKeys,8ull*n);
                    unsigned *dLow=nullptr,*dWins=nullptr,*dTau=nullptr;
                    cudaMalloc(&dLow,nt*4);cudaMalloc(&dWins,nt*64*4);cudaMalloc(&dTau,nt*2048*4);
                    CertRecord* dRec=nullptr;cudaMalloc(&dRec,nt*sizeof(CertRecord));
                    vector<CertRecord> hRec(nt);
                    vector<unsigned char> certMask(nt);
                    Camera baseCam{};bool haveCert=false;
                    int anchorFrame=0;
                    Camera prev{};
                    vector<unsigned> truth(n),out(n);
                    auto draw=[&](Camera q,vector<unsigned>& img,bool lit){
                        gpu.run(q);
                        if(lit)relief<<<(n+255)/256,256,0,g.stream>>>(g.tris,g.img);
                        CU(cudaMemcpy(img.data(),g.img.color,n*4,cudaMemcpyDeviceToHost));
                    };
                    for(int f=0;f<120;++f){
                        Camera c=cams[f];
                        float zoom=move?1.7f+.66f*sin(.10f*min(f,90)):1.f;
                        c.r=scaled(c.r,zoom);c.u=scaled(c.u,zoom);
                        CU(cudaEventRecord(t0,g.stream));
                        draw(c,truth,id=="Relief");
                        CU(cudaEventRecord(t1,g.stream));CU(cudaEventSynchronize(t1));float ms;
                        CU(cudaEventElapsedTime(&ms,t0,t1));
                        rgba.write((char*)truth.data(),n*4);
                        frames<<f<<","<<fs[f].az<<","<<fs[f].el<<","<<fs[f].n.x<<","<<fs[f].n.y
                              <<","<<fs[f].n.z<<","<<fs[f].frac<<","<<c.d<<","<<c.hidden[0]<<","
                              <<c.hidden[1]<<","<<c.hidden[2]<<","<<zoom<<","<<fs[f].action<<"\n";
                        cudaMemset(dgmask,0,gw*4);
                        tileSummary<<<(nx*ny+255)/256,256>>>(g.img.keys,g.tris,w,h,tile,nx,ny,
                            groupWords,dgmask,ddmin,ddmax);
                        CU(cudaGetLastError());
                        cudaMemcpy(tileBuf.data(),dgmask,gw*4,cudaMemcpyDeviceToHost);
                        cudaMemcpy(tileBuf.data()+gw,ddmin,dw*4,cudaMemcpyDeviceToHost);
                        cudaMemcpy(tileBuf.data()+gw+dw,ddmax,dw*4,cudaMemcpyDeviceToHost);
                        tiles.write((char*)tileBuf.data(),(gw+2*dw)*4);
                        // C1 reuse decision: no reuse on reset (view change /
                        // 3 hidden groups); otherwise check the exact certificate.
                        bool reset=!haveCert||!sameViewCert(c,baseCam)||c.hidden[2]!=0;
                        if(reset)fill(certMask.begin(),certMask.end(),0);
                        else for(size_t i=0;i<nt;i++)certMask[i]=validCert(hRec[i],c,true)?1:0;
                        cert.write((char*)&anchorFrame,4);           // anchor for this frame
                        cert.write((char*)certMask.data(),certMask.size());
                        if(reset){
                            cudaMemcpy(anchorKeys,g.img.keys,8ull*n,cudaMemcpyDeviceToDevice);
                            cudaMemset(dLow,0,nt*4);cudaMemset(dWins,0,nt*64*4);
                            cudaMemset(dTau,255,nt*2048*4);   // ~0u
                            CertRaw raw{anchorKeys,dLow,dWins,dTau,32,nx};
                            int ntri=(int)sc.tris.size();
                            certificateKernel<<<(ntri+127)/128,128>>>(g.tris,ntri,c,raw);
                            CU(cudaGetLastError());
                            reduceKernel<<<(nt+127)/128,128>>>(raw,(int)nt,dRec,true);
                            CU(cudaGetLastError());
                            cudaMemcpy(hRec.data(),dRec,nt*sizeof(CertRecord),cudaMemcpyDeviceToHost);
                            baseCam=c;haveCert=true;anchorFrame=f;
                        }
                        if(f){
                            vector<unsigned> sparse;
                            for(int op=0;op<4;++op){
                                Camera oldc=c;
                                bool lit=id=="Relief";
                                if(op==0){oldc.eye=prev.eye;oldc.r=prev.r;oldc.u=prev.u;}
                                if(op==1){oldc.n=prev.n;oldc.d=prev.d;}
                                if(op==2)copy_n(prev.hidden,3,oldc.hidden);
                                if(op==3){if(id!="Relief")continue;lit=false;}
                                if(op!=3 && !memcmp(&c,&oldc,sizeof(Camera)))continue;
                                draw(oldc,out,lit);
                                sparse.clear();
                                for(int p=0;p<n;++p)if(out[p]!=truth[p]){
                                    sparse.push_back(p);sparse.push_back(out[p]);
                                }
                                int row[3]={f,op,int(sparse.size()/2)};
                                diff.write((char*)row,sizeof(row));
                                diff.write((char*)sparse.data(),sparse.size()*4);
                            }
                            prev=c;
                        }
                        cout<<ds<<","<<id<<","<<w<<","<<f<<","<<fs[f].action<<","<<ms<<"\n";
                    }
                    cert.close();
                    cudaFree(anchorKeys);cudaFree(dLow);cudaFree(dWins);cudaFree(dTau);cudaFree(dRec);
                    rgba.close();frames.close();diff.close();tiles.close();
                    require(!rgba.fail()&&!frames.fail()&&!diff.fail()&&!tiles.fail()&&!cert.fail(),"file write");
                    cout.flush();
                }
                CU(cudaEventDestroy(t0));CU(cudaEventDestroy(t1));
                cudaFree(dgmask);cudaFree(ddmin);cudaFree(ddmax);
            }
        }
        return 0;
    }catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
}
