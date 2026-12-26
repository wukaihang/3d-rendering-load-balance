"""Whole-trace sensitivity. Plain delta now needs neither mask reads nor clears."""
from controlled import build,ROOT,Path,subprocess,sys,gzip,shutil


def run(out):
    build(out)
    h=(out/'control.cuh').read_text()
    h=h.replace('template<bool onlyKey,bool delta>\n__global__ void encode',
                'template<bool onlyKey,bool delta,bool bare=false>\n__global__ void encode')
    h=h.replace('bool good=!mask[','bool good=bare||!mask[')
    h=h.replace('__global__ void resolve','template<bool bare=false>\n__global__ void resolve')
    h=h.replace('Key k=mask[','Key k=!bare&&mask[').replace('if(a&&!mask[(p/W/B)*NX+p%W/B])',
                                                           'if(a&&(bare||!mask[(p/W/B)*NX+p%W/B]))')
    (out/'whole.cuh').write_text(h)
    s=(out/'control.cu').read_text().replace('#include "control.cuh"','#include "whole.cuh"')
    s=s.replace('}else CU(cudaMemset(d.reuse,0,NT));','}else if(m!=10)CU(cudaMemset(d.reuse,0,NT));')
    s=s.replace('if(delta)ENCODE(true,true);','''if(m==10)encode<true,true,true><<<N/256,256>>>(d.image,nullptr,r.counter,r.index,r.pixels,r.last);
                else if(delta)ENCODE(true,true);''')
    s=s.replace('if(key)resolve<<<','''if(m==10)resolve<true><<<N/256,256>>>(result,gpu[0].cells,gpu[1].r.cache,
                                        gpu[2].r.cache,gpu[3].r.cache,nullptr,nullptr);
        else if(key)resolve<false><<<''')
    s=s.replace('"DC","DF"}','"DC","DF","DU"}').replace('0,1,2,3,5,7,8,9','0,2,3,5,7,8,9,10')
    s=s.replace('{"W6a","W6b","W5b"}','{"W6","W5"}').replace('            frames.resize(120);','')
    s=s.replace('f<120;f++','f<600;f++').replace('i<120;i++','i<600;i++')
    s=s.replace('for(int j=0;j<N;j++)err+=actual.keys[j]!=truth[i].keys[j]||actual.color[j]!=truth[i].color[j];',
                '''err=int(memcmp(actual.keys.data(),truth[i].keys.data(),N*8ull)!=0 ||
                                        memcmp(actual.color.data(),truth[i].color.data(),N*4ull)!=0);''')
    assert all(t in s for t in ['m==10','i<600;i++','f<600;f++','"DU"','memcmp('])
    src=out/'whole.cu'
    src.write_text(s)
    subprocess.run(['nvcc','-O3','-arch=sm_89','-std=c++17','--fmad=false','-DREGIS_CULL',
                    '-I',ROOT/'src/renderer',src,'-o',out/'whole'],check=True)
    with (out/'whole.csv').open('w') as f:
        subprocess.run([out/'whole',out/'cells.bin',ROOT/'data/交互状态序列.csv'],stdout=f,check=True)
    with (out/'whole.csv').open('rb') as f,gzip.open(out/'whole.csv.gz','wb') as z:
        shutil.copyfileobj(f,z)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
