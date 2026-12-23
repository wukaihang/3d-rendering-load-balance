"""Falsification probe: compare selective repair with matching high-chroma and exact codecs.
In this probe a corrected pixel is explicitly replaced with the source RGB value.
This is a fixed round trip test of a representation. Does not benchmark the network."""
from effect import read_effects,pictures,read,Path,P,F,np,av,Fraction,zlib,csv,ProcessPoolExecutor
def stream(base,fmt,q):
    enc=av.CodecContext.create('libx264rgb' if fmt=='rgb24' else 'libx264','w')
    enc.width=1920;enc.height=1080;enc.pix_fmt=fmt
    enc.time_base=Fraction(1,60);enc.framerate=Fraction(60);enc.thread_count=2
    enc.options={'preset':'ultrafast','tune':'zerolatency','crf':str(q),
        'x264-params':'keyint=30:min-keyint=30:scenecut=0:bframes=0:rc-lookahead=0'}
    dec=av.CodecContext.create('h264','r');dec.thread_count=1
    for i,arr in enumerate(base):
        src=av.VideoFrame.from_ndarray(arr,format='rgba')
        src.pts=i
        pkt,=enc.encode(src)
        pic,=dec.decode(pkt)
        yield pkt.size,pic.to_ndarray(format='rgb24')
def sparse(idx,target):
    if not len(idx): return 0
    d=np.diff(idx.astype('i4'),prepend=-1).astype('<u4')
    packet=zlib.compress(d.tobytes()+target.tobytes(),1)
    stream=zlib.decompress(packet)
    restored=np.frombuffer(stream[:len(d)*4],'<u4').cumsum()-1
    assert np.array_equal(restored,idx)
    assert np.array_equal(np.frombuffer(stream[len(d)*4:],np.uint8).reshape(-1,3),target)
    return 4+len(packet)
def probe(spec):
    ds,tr=spec;truth=read(ds,tr,1920)
    streams={'420_23':pictures(ds,tr,1920,23),'420_37':pictures(ds,tr,1920,37),
             '444_23':stream(truth,'yuv444p',23),'444_37':stream(truth,'yuv444p',37),
             'rgb_23':stream(truth,'rgb24',23),'lossless':stream(truth,'rgb24',0)}
    ops=read_effects(ds,tr);rows=[]
    for i,a in enumerate(truth):
        frame=a.reshape(-1,4)[:,:3]
        delta=0
        if not i: delta=len(zlib.compress(frame.tobytes(),1))
        else:
            ids=np.flatnonzero(a.view('u4').ravel()!=truth[i-1].view('u4').ravel())
            delta=sparse(ids,frame[ids])
        for method,it in streams.items():
            n,img=next(it);img=img.reshape(-1,3)
            if method=='lossless':assert np.array_equal(img,frame)
            counts=bad=amb=0
            lists=[[] for _ in range(4)]
            for op,idx,old in ops[i]:
                t=frame[idx].astype('i4');v=img[idx].astype('i4')
                cur=((v-t)**2).sum(1);before=((v-old)**2).sum(1)
                energy=((t-old)**2).sum(1)
                counts+=len(idx)
                miss=cur>=before;bad+=int(miss.sum())
                amb+=int(2*miss.sum()>len(idx))
                prev=truth[i-1].reshape(-1,4)[idx,:3].astype('i4')
                temporal=(cur>=((v-prev)**2).sum(1)) & (prev!=t).any(1)
                for ls,m in zip(lists,[miss,4*cur>=energy,cur>0,temporal]):
                    ls.append(idx[m])
            arrays=[np.unique(np.concatenate(x)) if x else np.array([],dtype=int) for x in lists]
            payloads=[sparse(ix,frame[ix]) for ix in arrays]
            remain=len(np.setdiff1d(arrays[0],arrays[-1],assume_unique=True))
            rows.append([ds,tr,method,i,n,delta,counts,bad,amb,len(arrays[0]),remain,*payloads])
    print(ds,tr,'ok',flush=True)
    return rows
if __name__=='__main__':
    specs=[(s,t) for s in ('R1','R2') for t in ('W1','W2','W5','W6','Motion','Relief')]
    with open(P/'envelope.csv','w') as f,ProcessPoolExecutor(max_workers=4) as pool:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('model trace mode frame base_B sparse_lossless_B affected wrong majority unique_wrong previous_missed correct_B bound_B support_B previous_B'.split())
        for batch in pool.map(probe,specs):
            out.writerows(batch);f.flush()
