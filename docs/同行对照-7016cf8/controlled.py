"""Follow-up: use GPU 0 local image in place for every key-only arm.
Compare first-3 vs a simple full table and test separate trace excerpts.
"""
from peers import HERE, ROOT, instrument, gzip, shutil, sys, Path, subprocess

CHECK=r"""
// All 132 group IDs of REGIS. Read every candidate in parallel. No top-k.
__global__ void directCheck(CertRaw r,Camera cam,unsigned char* mask){
    int g=threadIdx.x+1, tile=blockIdx.x;
    unsigned q=orderedHeight(cam.d);
    bool hidden=g==cam.hidden[0]||g==cam.hidden[1];
    bool bad=g<=132 && (hidden ?
        (r.wins[64*tile+g/32]&(1u<<(g%32)))!=0 :
        r.tau[2048*tile+g]<=q);
    bool fail=__syncthreads_or(bad);
    if(g==1)mask[tile]=!fail && !cam.hidden[2] && q>=r.low[tile];
}
"""


def variant():
    s=instrument().replace('#include "streams.cuh"', '#include "control.cuh"')
    def patch(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    patch('    void construct(Camera cam){','    void construct(Camera cam,bool direct){')
    patch('        reduceKernel<<<','''        if(direct){
            CU(cudaDeviceSynchronize());
            valid=true;base=cam;
            return;
        }
        reduceKernel<<<''')
    patch('m==8, runs','m==8||m==9, direct=m==9, runs')
    patch('        if(cert){\n            for(int t=0;t<NT;t++)mask', '''        if(direct&&!rebuild){
            selectGpu(0);
            directCheck<<<NT,160>>>(raw,cam,gpu[0].reuse);
            CU(cudaMemcpy(mask.data(),gpu[0].reuse,NT,cudaMemcpyDeviceToHost));
        }else if(cert){
            for(int t=0;t<NT;t++)mask''')
    patch('        if(cards==1)return gpu[0].image;', '''        if(cards==1)return gpu[0].image;
        // For key-only methods the root output can overwrite the local image.
        // Keep the separately allocated result for H1/C1/K.
        static Image original=result;
        result=key?gpu[0].image:original;''')
    patch('''                if(cert)initializeKernel<<<(N+255)/256,256>>>(result,d.image,snapshot,d.reuse,W,NX);
                else CU(cudaMemcpy(result.keys,d.image.keys,N*8ull,cudaMemcpyDeviceToDevice));''','')
    patch('gpu[3].r.cache,gpu[0].reuse);','gpu[3].r.cache,gpu[0].reuse,snapshot.keys);')
    patch('construct(cam);','construct(cam,direct);')
    patch(',"DC"};',',"DC","DF"};')
    patch('for(string name:{"W6","W5"})for(int zoom:{1,2}){','''for(string segment:{"W6a","W6b","W5b"})for(int zoom:{1,2}){
            string name=segment.substr(0,2);''')
    patch('trace(argv[2],"R2",name,120);','''trace(argv[2],"R2",name,600);
            if(segment.back()=='b')frames.erase(frames.begin(),frames.begin()+480);
            frames.resize(120);''')
    patch('cout<<name<<","<<zoom','cout<<segment<<","<<zoom')
    patch('cerr<<name<<" "<<zoom','cerr<<segment<<" "<<zoom')
    patch('rep<=18','rep<=8')
    patch('const int order[]={0,1,8,2,7,3,6,4,5};','''const int order[]={0,1,7,2,6,3,5,4};
                const int arms[]={0,1,2,3,5,7,8,9};''')
    patch('pos<9','pos<8')
    patch('int m=rep?(order[rep<=9?pos:8-pos]+rep-1)%9:max(0,pos);',
          'int m=arms[rep?(order[pos]+rep-1)%8:max(0,pos)];')
    return s


def build(out):
    h=(HERE/'streams.cuh').read_text()
    h=h.replace('const unsigned char* mask){\n    int p=', 'const unsigned char* mask,const Key* anchor){\n    int p=')
    h=h.replace('    Key k=out.keys[p];','    Key k=mask[(p/W/B)*NX+p%W/B]?anchor[p]:out.keys[p];')
    h=h.replace('    out.color[p]=k==','    out.keys[p]=k;\n    out.color[p]=k==')
    (out/'control.cuh').write_text(h+CHECK)
    src=out/'control.cu'
    src.write_text(variant())
    subprocess.run(['nvcc','-O3','-arch=sm_89','-std=c++17','--fmad=false','-DREGIS_CULL',
                    '-I',ROOT/'src/renderer',src,'-o',out/'control'],check=True)


def measure(out):
    with (out/'control.csv').open('w') as f:
        subprocess.run([out/'control',out/'cells.bin',ROOT/'data/交互状态序列.csv'],stdout=f,check=True)
    with (out/'control.csv').open('rb') as f,gzip.open(out/'control.csv.gz','wb') as z:
        shutil.copyfileobj(f,z)


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    build(out)
    if '--build-only' not in sys.argv:
        measure(out)
