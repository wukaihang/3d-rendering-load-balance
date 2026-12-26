"""Recheck all pixel tests, deterministic bytes and paired time comparisons."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
import numpy as np
import sys


def save(name,rows):
    with (base/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(control,whole):
    segments=['W6a','W6b','W5b'] if control else ['W6','W5']
    reps=8 if control else 18
    arms=['single','H1','C1','K','V','D','DC','DF'] if control else ['single','H1','C1','K','KC','V','VC','D','DC']
    pairs=[('C1','H1'),('C1','K'),('C1','V'),('C1','D'),('DC','D'),('DC','V')]
    pairs+=[('DF','D'),('DC','DF')] if control else [('KC','K'),('VC','V')]
    prefix='control_' if control else ''
    raw='control.csv.gz' if control else 'timings.csv.gz'
    frames=600 if whole else 120
    if whole:
        segments=['W6','W5']
        arms=['single','C1','K','V','D','DC','DF','DU']
        pairs=[('C1','K'),('C1','V'),('C1','DU'),('DC','D'),('DC','DU'),
               ('DF','DU'),('DC','DF'),('DC','V'),('DC','K'),('D','DU')]
        prefix,raw='whole_','whole.csv.gz'

    data=defaultdict(list)
    with gzip.open(base/raw,'rt') as f:
        for r in csv.DictReader(f):
            data[r['trace'],int(r['zoom']),r['method'],int(r['round'])].append(r)
    assert len(data)==len(segments)*2*(len(arms)*(reps+1)+1)
    rng=np.random.default_rng(42)
    boot=rng.integers(0,reps,size=(20000,reps))
    summary=[]
    paired=[]
    valid=[]
    for tr in segments:
        for z in [1,2]:
            arm={}
            for m in arms:
                values=[]
                for rep in range(reps+1):
                    rows=data[tr,z,m,rep]
                    assert [int(r['frame']) for r in rows]==list(range(frames))
                    size=sum(int(r['remote_B']) for r in rows)
                    if not rep:
                        size0=size
                        assert sum(int(r['wrong_pixels']) for r in rows)==0
                        valid.append(dict(trace=tr,zoom=z,method=m,rebuild=sum(int(r['rebuild']) for r in rows),
                                          checked=sum(int(r['checked_tiles']) for r in rows),
                                          reused=sum(int(r['reused_tiles']) for r in rows),
                                          wrong_pixels=0,tested_pixels=len(rows)*1920*1080))
                        continue
                    assert size==size0
                    a=np.array([float(r['ms']) for r in rows])
                    values.append([np.percentile(a,95,method='inverted_cdf'),a.sum(),size/frames/1e6])
                arm[m]=np.array(values)
                p,total,mb=np.median(arm[m],axis=0)
                sp,st,_=np.median(arm['single'],axis=0)
                summary.append(dict(trace=tr,zoom=z,method=m,p95_ms=round(p,7),total_ms=round(total,6),
                                    MB_frame=round(mb,7),p95_speedup=round(sp/p,5),total_speedup=round(st/total,5)))
                print(tr,z,m,*(round(x,4) for x in (p,total,mb,sp/p,st/total)))
            if control:
                if whole:
                    assert arm['D'][0,2]==arm['DU'][0,2]
                assert arm['DF'][0,2]==arm['DC'][0,2]
                assert [r['reused_tiles'] for r in data[tr,z,'DF',0]]==[r['reused_tiles'] for r in data[tr,z,'DC',0]]
            for m,ref in pairs:
                for j,metric in enumerate(['P95','total']):
                    a=arm[m][:,j]
                    b=arm[ref][:,j]
                    delta=100*(1-a/b)
                    lo,hi=np.percentile(np.median(delta[boot],axis=1),[2.5,97.5])
                    paired.append(dict(trace=tr,zoom=z,method=m,reference=ref,metric=metric,
                                       wins=int((a<b).sum()),median_gain_pct=round(np.median(delta),4),
                                       low=round(lo,4),high=round(hi,4),
                                       bytes_saved_pct=round(100*(1-arm[m][0,2]/arm[ref][0,2]),4)))
    save(prefix+'render.csv',summary)
    save(prefix+'paired.csv',paired)
    save(prefix+'checked.csv',valid)


if __name__=='__main__':
    base=Path(sys.argv[1])
    run('--control' in sys.argv or '--whole' in sys.argv,'--whole' in sys.argv)
