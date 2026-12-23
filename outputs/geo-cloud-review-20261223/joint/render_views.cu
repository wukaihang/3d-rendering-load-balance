#define GEO_EMBED
#include "render.cu"
__global__ void relief(const Tri* tris,Image img){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=img.size || img.keys[i]==~Key(0))return;
    Tri t=tris[unsigned(img.keys[i])];V a=minus3(t.v[1],t.v[0]),b=minus3(t.v[2],t.v[0]);
    V c{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    float light=fminf(1.f,.23f+.77f*fabsf(dot3(c,V{.36f,.48f,.80f}))*rsqrtf(fmaxf(dot3(c,c),1.e-30f)));
    unsigned col=img.color[i],y=0xff000000u;
    for(int k=0;k<24;k+=8)y|=unsigned(float((col>>k)&255)*light+.5f)<<k;
    img.color[i]=y;
}
int main(int argc,char** argv){
    require(argc==4||argc==5,"data trace output [contrast]");
    bool contrast=argc==5;
    cout<<"model,trace,width,frame,action,gpu_ms\n";
    for(string ds:{"R1","R2"}){
        Scene sc(argv[1],ds);
        for(int w:{1920,960}){
            if(contrast&&w!=1920)continue;
            int h=w*9/16,n=w*h;
            Runner gpu(sc,layout(sc,h,1,1,"-"),n,true);
            auto& g=gpu.workers[0]; vector<unsigned> out(n);
            cudaEvent_t t0,t1;CU(cudaEventCreate(&t0));CU(cudaEventCreate(&t1));
            for(string id:{"W1","W2","W5","W6","Motion","Relief"}){
                bool move=id=="Motion"||id=="Relief";
                auto fs=trace(argv[2],ds,move?"W6":id,120);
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
                ofstream file(string(argv[3])+"/"+ds+"_"+id+"_"+to_string(w)+(contrast?".diff":".rgba"),ios::binary);
                Camera prev{};
                vector<unsigned> truth(n),sparse;
                for(int f=0;f<120;++f){
                    Camera c=cams[f];
                    float zoom=move?1.7+.66*sin(.10*min(f,90)):1.f;
                    c.r=scaled(c.r,zoom);c.u=scaled(c.u,zoom);
                    if(contrast){
                        auto draw=[&](Camera q,vector<unsigned>& img){
                            gpu.run(q);
                            if(id=="Relief")relief<<<(n+255)/256,256,0,g.stream>>>(g.tris,g.img);
                            CU(cudaMemcpy(img.data(),g.img.color,n*4,cudaMemcpyDeviceToHost));
                        };
                        draw(c,truth);
                        if(f)for(int op=0;op<3;++op){
                            Camera old=c;
                            if(op==0){old.eye=prev.eye;old.r=prev.r;old.u=prev.u;}
                            if(op==1){old.n=prev.n;old.d=prev.d;}
                            if(op==2)copy_n(prev.hidden,3,old.hidden);
                            if(!memcmp(&c,&old,sizeof(Camera)))continue;
                            draw(old,out);
                            sparse.clear();
                            for(int p=0;p<n;++p)if(out[p]!=truth[p]){
                                sparse.push_back(p);sparse.push_back(out[p]);
                            }
                            int row[3]={f,op,int(sparse.size()/2)};
                            file.write((char*)row,sizeof(row));
                            file.write((char*)sparse.data(),sparse.size()*4);
                        }
                        prev=c;
                        continue;
                    }
                    CU(cudaEventRecord(t0,g.stream));
                    gpu.run(c);
                    if(id=="Relief")relief<<<(n+255)/256,256,0,g.stream>>>(g.tris,g.img);
                    CU(cudaEventRecord(t1,g.stream));CU(cudaEventSynchronize(t1));float ms;
                    CU(cudaEventElapsedTime(&ms,t0,t1));
                    CU(cudaMemcpy(out.data(),g.img.color,n*4,cudaMemcpyDeviceToHost));
                    file.write((char*)out.data(),n*4);
                    cout<<ds<<","<<id<<","<<w<<","<<f<<","<<fs[f].action<<","<<ms<<"\n";
                }
                file.close(); require(!file.fail(),"file write");cout.flush();
            }
            CU(cudaEventDestroy(t0));CU(cudaEventDestroy(t1));
        }
    }
}
