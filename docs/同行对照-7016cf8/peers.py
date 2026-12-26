"""Build the same camera, geometry and timing harness with matched peer treatments."""
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent / '复评-7016cf8'


def instrument():
    src = (PREV / 'regis.cu').read_text()

    def patch(a, b):
        nonlocal src
        assert src.count(a) == 1, a
        src = src.replace(a,b)

    patch('struct Device {', '#include "streams.cuh"\nstruct Device {\n    Runs r;')
    patch('struct Test {','''struct Test {
    bool check=false;
    FullTable full;
    int checked=0, hit=0;''')
    patch('d.link.init(g,d.payload,NT*sizeof(Packet),true);',
          'd.link.init(g,d.payload,NT*sizeof(Packet),true); d.r.init(g,d.payload);')
    patch('bool cert,bool force){','''int m,bool force,bool cold=false){
        bool cert=m==2||m==4||m==6||m==8, runs=m>=3, key=m>=5, delta=m>=7;
        checked=hit=0;''')
    patch('        for(int g=0;g<cards;g++){\n            selectGpu(g);auto& d=gpu[g];\n            int first=',
          '''        if(check && cert && !rebuild){
            for(int t=0;t<NT;t++){
                bool v=full.reusable(cam,t);
                require(v==bool(mask[t]),"top-3 mismatch");
                checked++;hit+=int(v);
            }
        }
        for(int g=0;g<cards;g++){
            selectGpu(g);auto& d=gpu[g];
            int first=''')
    patch('cellColors<<<','if(!key)cellColors<<<')
    patch('            if(g){\n                CU(cudaMemset(d.counter,0,4));','''            if(g&&runs){
                Runs& r=d.r;
                if(delta&&cold)CU(cudaMemset(r.last,255,8ull*N));
                CU(cudaMemset(r.counter,0,8));
                #define ENCODE(K,D) encode<K,D><<<N/256,256>>>(d.image,d.reuse,r.counter,r.index,r.pixels,r.last)
                if(delta)ENCODE(true,true);
                else if(key)ENCODE(true,false);
                else ENCODE(false,false);
                #undef ENCODE
            }else if(g){
                CU(cudaMemset(d.counter,0,4));''')
    patch('}else initializeKernel<<<','''}else if(key){
                if(delta&&cold)for(int j=1;j<4;j++)CU(cudaMemset(gpu[j].r.cache,255,8ull*N));
                if(cert)initializeKernel<<<(N+255)/256,256>>>(result,d.image,snapshot,d.reuse,W,NX);
                else CU(cudaMemcpy(result.keys,d.image.keys,N*8ull,cudaMemcpyDeviceToDevice));
            }else initializeKernel<<<''')
    patch('            CU(cudaMemcpy(&d.number','''            if(runs){
                auto& r=d.r;
                CU(cudaMemcpy(&r.sizes,r.counter,8,cudaMemcpyDeviceToHost));
                remote+=8+r.indexBytes()+r.bytes(key);
                if(r.sizes.x){
                    r.scan.queue(r.indexBytes());
                    d.link.queue(r.bytes(key));
                }
                continue;
            }
            CU(cudaMemcpy(&d.number''')
    patch('            if(d.number)d.link.stageToRoot', '''            if(runs){
                auto& r=d.r;
                if(r.sizes.x){
                    r.scan.stageToRoot(r.indexBytes());
                    d.link.stageToRoot(r.bytes(key));
                }
                continue;
            }
            if(d.number)d.link.stageToRoot''')
    patch('            if(d.number){','''            if(runs){
                auto& r=d.r;
                if(r.sizes.x){
                    r.scan.wait();d.link.wait();selectGpu(0);
                    #define DECODE(K,D) decode<K,D><<<(r.sizes.y+7)/8,256>>>(result,r.sizes.y,(uint2*)r.scan.to,(unsigned*)d.link.to,r.cache)
                    if(delta)DECODE(true,true);
                    else if(key)DECODE(true,false);
                    else DECODE(false,false);
                    #undef DECODE
                    CU(cudaGetLastError());
                }
                continue;
            }
            if(d.number){''')
    patch('        selectGpu(0);CU(cudaDeviceSynchronize());\n        if(rebuild)construct(cam);','''        selectGpu(0);
        if(key)resolve<<<N/256,256>>>(result,gpu[0].cells,delta?gpu[1].r.cache:nullptr,
                                     gpu[2].r.cache,gpu[3].r.cache,gpu[0].reuse);
        CU(cudaDeviceSynchronize());
        if(rebuild){
            construct(cam);
            if(check)full.read(raw);
        }''')
    patch('wrong_pixels\\n','wrong_pixels,checked_tiles,reused_tiles\\n')
    patch('{"single","H1x2","H1x4","C1x4"}','{"single","H1","C1","K","KC","V","VC","D","DC"}')
    patch('        vector<int> ngpu={1,2,4,4};','')
    patch('rep<=6','rep<=18')
    patch(src[src.index('                const int orders'):src.index('                int begin=')],
          '''                test.check=!rep;
                const int order[]={0,1,8,2,7,3,6,4,5};
''')
    patch('pos<4','pos<9')
    patch('orders[rep-1][pos]','(order[rep<=9?pos:8-pos]+rep-1)%9')
    patch('ngpu[m],m==3,warm==0','m?4:1,m,warm==0,warm==0')
    patch('ngpu[m],m==3,force','m?4:1,m,force,i==0')
    patch('to_string(err):"NA")','to_string(err):"NA")<<","<<test.checked<<","<<test.hit')
    return src


def run(out):
    src = out / 'peer.cu'
    src.write_text(instrument())
    subprocess.run(['nvcc', '-O3', '-arch=sm_89', '-std=c++17', '--fmad=false','-DREGIS_CULL',
                    '-I', ROOT / 'src/renderer', '-I', HERE, src, '-o', out / 'peer'], check=True)
    with (out / 'timings.csv').open('w') as f:
        subprocess.run([out/'peer',out/'cells.bin',ROOT/'data/交互状态序列.csv'],stdout=f,check=True)
    with (out/'timings.csv').open('rb') as f, gzip.open(out/'timings.csv.gz','wb') as z:
        shutil.copyfileobj(f,z)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
