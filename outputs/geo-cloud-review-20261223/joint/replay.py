"""Offline finite-action bounds, NOT a trained controller or a real network."""
from pathlib import Path
import itertools,sys,csv,statistics
from collections import defaultdict
import numpy as np
P=Path(sys.argv[1])
rows=defaultdict(list); gpu=defaultdict(list)
for r in csv.DictReader(open(P/'codec.csv')):
    rows[r['model'],r['trace'],r['mode']].append(r)
for r in csv.DictReader(open(P/'render.csv')):
    gpu[r['model'],r['trace'],r['width']].append(float(r['gpu_ms']))
modes=sorted(set(k[-1] for k in rows if k[-1]!='xor'))
seqs=np.array(list(itertools.product(range(len(modes)),repeat=4)),dtype=int)
const=(seqs==seqs[:,:1]).all(axis=1)
assert len(modes)==8 and len(seqs)==4096 and const.sum()==8
period=1000/60
links={'2':[2]*4,'8':[8]*4,'25':[25]*4,'80':[80]*4,
       'dip':[25,2,2,25],'rise':[2,25,25,2]}
def send(t,bits,rates):
    # Fluid service with capacity changes every 500 ms. Last rate persists while draining.
    knots=np.cumsum([r*500 for r in rates[:3]])
    amount=t*rates[0]
    for i in range(1,4):amount+=np.maximum(0,t-i*500)*(rates[i]-rates[i-1])
    target=amount+bits/1000.
    done=target/rates[0]
    for i in range(1,4):done+=np.maximum(0,target-knots[i-1])*(1/rates[i]-1/rates[i-1])
    return done
def choose(ds,tr,link,speed,mat,table):
    n=len(seqs)
    # First source image is already displayed before this trial. Frame zero also starts an IDR.
    tx=np.zeros(n);rx=tx.copy();enc=tx.copy();rd=tx.copy()
    src=np.zeros((n,120),dtype=int);profile=np.full_like(src,8)
    lossmat=np.empty((9,120,120))
    for k,m in enumerate(modes):
        lossmat[k]=mat[m][:,np.arange(120)//(60//int(m.split('-')[2]))]
    lossmat[8]=mat['stale']
    arrivals=np.full((n,120),np.inf)
    for i in range(120):
        c=seqs[:,i//30]
        b,g,e,d=table[c,i].T
        active=b>0
        rd=np.where(active,np.maximum(rd,i*period+6)+g,rd)
        enc=np.where(active,np.maximum(enc,rd)+e*speed,enc)
        tx=np.where(active,send(np.maximum(tx,enc),8*b,links[link]),tx)
        rx=np.where(active,np.maximum(rx,tx+6)+d*speed,rx)
        arrivals[:,i]=np.where(active,rx,np.inf)
    # The next display tick presents the most recent decoded picture. Nothing jumps a dependency.
    q=np.arange(n)
    last=np.full(n,-1,dtype=int)
    for i in range(120):
        while True:
            nxt=last+1
            if np.all(nxt>i):break
            ok=(nxt<=i)&(arrivals[q,np.minimum(nxt,119)]<=i*period)
            # Unscheduled 30 Hz slots may be passed over.
            skip=(nxt<=i)&(~np.isfinite(arrivals[q,np.minimum(nxt,119)]))
            if not np.any(ok|skip):break
            last[ok|skip]+=1
            src[ok,i]=last[ok]
            profile[ok,i]=seqs[ok,last[ok]//30]
            if i<119:
                src[ok,i+1]=last[ok]
                profile[ok,i+1]=profile[ok,i]
        if i<119:
            src[:,i+1]=src[:,i];profile[:,i+1]=profile[:,i]
    ticks=np.arange(120)
    stale=mat['stale'][ticks,src].mean(axis=1,dtype=np.float64)
    same=lossmat[profile,src,src].mean(axis=1)
    true=lossmat[profile,ticks,src].mean(axis=1)
    lam=stale+same
    ages=(ticks-src)*period
    p95=np.partition(ages,113,axis=1)[:,113]
    mean_age=ages.mean(axis=1)
    drain=np.maximum(0,rx-2000)
    # Keep a separate unrestricted output and age sensitivities. These are not service-level claims.
    for cap in (0,100,150,200):
        mask=(p95<=cap+1e-6)&(drain<=cap+1e-6) if cap else np.ones(n,bool)
        r=dict(model=ds,trace=tr,link=link,codec_scale=speed,age_cap=cap,feasible=int(mask.sum()))
        for name,cost,valid in [('best',true,mask),('fixed',true,mask&const),
                                 ('add',lam,mask),('quality',same,mask),('fresh',mean_age,mask)]:
            if valid.any():
                z=np.argmin(np.where(valid,cost,np.inf))
                r[name+'_path']=' '.join(modes[k] for k in seqs[z])
                for s,v in [('err',true),('same',same),('stale',stale),('p95',p95),('tail',drain)]:
                    r[name+'_'+s]=round(v[z],6)
            else:
                for s in ('path','err','same','stale','p95','tail'):r[name+'_'+s]=''
        yield r
def run():
    for ds,tr in sorted(set(k[:2] for k in rows)):
        mat=dict(np.load(P/f'{ds}_{tr}.npz'))
        table=np.zeros((8,120,4))
        for k,m in enumerate(modes):
            r=rows[ds,tr,m]
            assert [int(a['frame']) for a in r if int(a['key'])]==[0,30,60,90]
            en,de=[statistics.median(float(a[col]) for a in r) for col in ('encode_ms','decode_ms')]
            for a in r:
                i=int(a['frame'])
                table[k,i]=[int(a['bytes']),gpu[ds,tr,m.split('-')[0]][i],en,de]
        for link,speed in itertools.product(links,[1.,.25]):
            yield from choose(ds,tr,link,speed,mat,table)
if __name__=='__main__':
    data=list(run())
    with open(P/'oracle.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        writer.writeheader();writer.writerows(data)
