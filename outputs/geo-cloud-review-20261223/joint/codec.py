"""Produce empirical frame traces and reference/decoded distortion matrices."""
import numpy as np
from pathlib import Path
import av,csv,zlib,sys,time,statistics
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
P=Path(sys.argv[1])
clock=time.perf_counter_ns
F=120
def read(ds,tr,w):
    return np.memmap(P/f'{ds}_{tr}_{w}.rgba',mode='r',dtype='uint8',shape=(F,w*9//16,w,4))
def calc(x,y):
    # RMS squared over the same spatially stratified sample for current and past views.
    m=((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*(x@y.T))/x.shape[1]
    return np.maximum(m,0).astype(np.float32)
def work(spec):
    ds,tr=spec
    base=f'{ds}_{tr}'
    rng=np.random.default_rng(20261223)
    yy,xx=np.mgrid[0:1080:8,0:1920:8]
    yy+=rng.integers(8,size=yy.shape)
    xx+=rng.integers(8,size=xx.shape)
    def sample(arr):
        return arr[yy,xx,:3].ravel()
    orig=read(ds,tr,1920)
    x=np.array([sample(r) for r in orig],dtype=np.float64)
    mats={'stale':calc(x,x)}
    rows=[]
    for w in [960,1920]:
        frames=read(ds,tr,w)
        for q in (23,37):
            for hz in (60,30):
                name=f'{w}-{q}-{hz}'
                enc=av.CodecContext.create('libx264','w')
                enc.width=w;enc.height=w*9//16;enc.pix_fmt='yuv420p'
                enc.time_base=Fraction(1,hz);enc.framerate=Fraction(hz)
                enc.thread_count=2
                enc.options={'preset':'ultrafast','tune':'zerolatency','crf':str(q),
                        'x264-params':f'keyint={hz//2}:min-keyint={hz//2}:scenecut=0:bframes=0:rc-lookahead=0'}
                dec=av.CodecContext.create('h264','r');dec.thread_count=1
                y=[]
                for idx,i in enumerate(range(0,F,60//hz)):
                    t=clock()
                    src=av.VideoFrame.from_ndarray(frames[i],format='rgba')
                    src.pts=idx
                    pkt,=enc.encode(src)
                    mid=clock()
                    pic,=dec.decode(pkt)
                    dest=pic.reformat(width=1920,height=1080,format='rgb24',interpolation='BILINEAR').to_ndarray()
                    end=clock()
                    y.append(sample(dest))
                    rows.append([ds,tr,name,i,pkt.size,(mid-t)*1.e-6,(end-mid)*1.e-6,int(pkt.is_keyframe)])
                assert not enc.encode(None) and not dec.decode(None)
                mats[name]=calc(x,np.array(y,dtype=np.float64))
    # A true-colour lossless baseline based on the same renderer. No frames skipped.
    last=None
    for i,arr in enumerate(orig):
        t=clock()
        a=arr if last is None else np.bitwise_xor(last,arr)
        z=zlib.compress(a,1)
        mid=clock()
        b=np.frombuffer(zlib.decompress(z),np.uint8).reshape(arr.shape)
        if last is not None:b=np.bitwise_xor(last,b)
        end=clock()
        assert np.array_equal(b,arr);last=b
        rows.append([ds,tr,'xor',i,len(z),(mid-t)*1.e-6,(end-mid)*1.e-6,int(i==0)])
    np.savez_compressed(P/(base+'.npz'),**mats)
    print('done',base,flush=True)
    return rows
if __name__=='__main__':
    print(av.__version__,av.library_versions,np.__version__,zlib.ZLIB_RUNTIME_VERSION,flush=True)
    specs=[(s,t) for s in ('R1','R2') for t in ('W1','W2','W5','W6','Motion','Relief')]
    with (P/'codec.csv').open('w',newline='') as f,ProcessPoolExecutor(max_workers=4) as pool:
        out=csv.writer(f,lineterminator='\n');out.writerow(['model','trace','mode','frame','bytes','encode_ms','decode_ms','key'])
        for ans in pool.map(work,specs):
            out.writerows(ans);f.flush()
