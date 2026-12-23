"""Paired action diagnostic. Compares full pixels only on counterfactual support.
The correction is a post-decode overlay and never enters video reference buffers."""
from codec import *
from collections import defaultdict
def pictures(ds,tr,w,q):
    frames=read(ds,tr,w)
    enc=av.CodecContext.create('libx264','w')
    enc.width=w;enc.height=w*9//16;enc.pix_fmt='yuv420p'
    enc.time_base=Fraction(1,60);enc.framerate=Fraction(60);enc.thread_count=2
    enc.options={'preset':'ultrafast','tune':'zerolatency','crf':str(q),
                 'x264-params':'keyint=30:min-keyint=30:scenecut=0:bframes=0:rc-lookahead=0'}
    dec=av.CodecContext.create('h264','r');dec.thread_count=1
    for i,arr in enumerate(frames):
        src=av.VideoFrame.from_ndarray(arr,format='rgba')
        src.pts=i
        pkt,=enc.encode(src)
        pic,=dec.decode(pkt)
        yield pkt.size,pic.reformat(width=1920,height=1080,format='rgb24',interpolation='BILINEAR').to_ndarray()

def read_effects(ds,tr):
    res=defaultdict(list)
    with (P/f'{ds}_{tr}_1920.diff').open('rb') as f:
        while head:=f.read(12):
            i,op,n=map(int,np.frombuffer(head,'<i4'))
            buf=np.frombuffer(f.read(n*8),'<u4').reshape(n,2)
            res[i].append((['view','cut','hide'][op],buf[:,0],buf.view('uint8')[:,4:7]))
    return res

rules=['mse','norm','energy','bound','previous','angle','margin']
def repair(cost,scores,budget,bad,per_event):
    order=np.argsort(-(scores/cost),kind='stable')
    order=order[scores[order]>0]
    end=np.searchsorted(np.cumsum(cost[order]),budget,side='right')
    chosen=order[:end]
    # Continue past an oversized packet to give every rule the same chance to fill its budget.
    left=budget-int(cost[chosen].sum());chosen=chosen.tolist()
    cheapest=cost.min()
    for k in order[end:]:
        if left<cheapest:break
        if cost[k]<=left:
            left-=int(cost[k]);chosen.append(k)
    majority=sum(2*(e.sum()-e[chosen].sum())>n for e,n in per_event)
    return int(bad[chosen].sum()),budget-left,majority

def diagnose(spec):
    ds,tr=spec
    base=read(ds,tr,1920)
    mat=dict(np.load(P/f'{ds}_{tr}.npz'))
    effects=read_effects(ds,tr)
    rng=np.random.default_rng(20261223)
    yy,xx=np.mgrid[0:1080:8,0:1920:8]
    yy+=rng.integers(8,size=yy.shape);xx+=rng.integers(8,size=xx.shape)
    with open(P/'codec.csv') as f:
        bytes_ref={(r['mode'],int(r['frame'])):int(r['bytes']) for r in csv.DictReader(f) if (r['model'],r['trace'])==spec}
    streams={f'{w}-{q}-60':pictures(ds,tr,w,q) for w in [960,1920] for q in [23,37]}
    ans=[];ops=[]
    for i,orig in enumerate(base):
        rgb=orig[:,:,:3]
        rows=effects[i]
        points=[]
        for op,idx,old in rows:
            tile=idx//(1920*16)*120+idx%1920//16
            target=orig.reshape(-1,4)[idx,:3].astype('i4')
            strength=((target-old)**2).sum(1)
            assert np.all(strength>0)
            points.append((op,idx,old,tile,target,strength))
        if points:
            union=np.unique(np.concatenate([t[3] for t in points]))
        else:union=np.array([],int)
        cost=[]
        for k in union:
            y,x=divmod(int(k),120)
            patch=rgb[y*16:y*16+16,x*16:x*16+16]
            cost.append(4+len(zlib.compress(patch.tobytes(),1))) # 16-bit index, 16-bit length
        cost=np.array(cost,dtype=np.int64)
        for mode,stream in streams.items():
            n,img=next(stream)
            assert n==bytes_ref[mode,i]
            err=np.mean((img[yy,xx].astype('i4')-rgb[yy,xx])**2)
            assert abs(err-mat[mode][i,i])<.001
            scores=np.zeros((len(rules),len(union)))
            per_event=[]
            for op,idx,old,tile,target,energy in points:
                rec=img.reshape(-1,3)[idx].astype('i4')
                cur=((rec-target)**2).sum(1)
                before=((rec-old)**2).sum(1)
                fail=(cur>=before)
                ops.append([ds,tr,mode,i,op,n,len(idx),int(fail.sum()),int((cur==before).sum()),
                            int(energy.sum()),int(cur.sum()),int(before.sum()),round(err,6)])
                prev=base[i-1].reshape(-1,4)[idx,:3].astype('i4')
                temp=(cur>=((rec-prev)**2).sum(1)) & (prev!=target).any(axis=1)
                isotropic=np.maximum(0,1-np.sqrt(energy/np.maximum(4*cur,1.e-10)))/2
                assert np.all(4*cur[fail]>=energy[fail])
                ids=tile.astype(int)
                for j,weight in enumerate([cur,cur/energy,energy,4*cur>=energy,temp,isotropic,fail]):
                    contribution=np.bincount(ids,weights=weight,minlength=8160)[union]
                    scores[j]+=contribution
                per_event.append((contribution,len(idx)))
            if not len(union): continue
            for budget in (512,2048):
                out=[ds,tr,mode,i,n,budget,sum(len(t[1]) for t in points),int(scores[-1].sum()),int(cost.sum())]
                out.append(sum(2*e.sum()>n for e,n in per_event))
                for score in scores:out.extend(repair(cost,score,budget,scores[-1],per_event))
                ans.append(out)
    print(ds,tr,'ok',flush=True)
    return ops,ans
if __name__=='__main__':
    specs=[(s,t) for s in ('R1','R2') for t in ('W1','W2','W5','W6','Motion','Relief')]
    with open(P/'effects.csv','w') as f,open(P/'repair.csv','w') as g,ProcessPoolExecutor(max_workers=4) as pool:
        a,b=[csv.writer(x,lineterminator='\n') for x in (f,g)]
        a.writerow('model trace mode frame op video_B points wrong tied energy mse_new_sum mse_old_sum sample_mse'.split())
        b.writerow('model trace mode frame video_B budget points wrong all_patch_B majority'.split()
                   +[k+'_'+v for k in rules for v in ['save','B','majority']])
        for ops,rows in pool.map(diagnose,specs):
            a.writerows(ops);b.writerows(rows);f.flush();g.flush()
