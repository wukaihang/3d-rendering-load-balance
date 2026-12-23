"""Idle-link sensitivity. Never push back a base packet. Oracle diagnostic only."""
import csv,statistics
from replay import *
keys=['mse','norm','energy','bound','previous','angle','margin']
def simulate(ds,tr,m,link,setup,deadline):
    frames=rows[ds,tr,m]
    gm=gpu[ds,tr,m.split('-')[0]]
    en,de=[statistics.median(float(a[col]) for a in frames) for col in ('encode_ms','decode_ms')]
    rd=enc=tx=rx=0.
    done=[];arr=[]
    for i,a in enumerate(frames):
        assert int(a['frame'])==i
        rd=max(rd,i*period+6)+gm[i]
        enc=max(rd,enc)+en
        tx=float(send(max(tx,enc),8*int(a['bytes']),links[link]))
        rx=max(tx+6,rx)+de
        done.append((enc,tx,rx))
        arr.append(int(np.ceil(rx/period-1e-8)))
    rr=dict(model=ds,trace=tr,mode=m,link=link,setup=setup,deadline=deadline,
            points=0,unseen=0,base_wrong=0,on_time=0)
    for k in keys:rr[k+'_save']=rr[k+'_B']=0
    for i,(enc,tx,rx) in enumerate(done):
        group=patch[ds,tr,m,i]
        if not group:continue
        n=int(group[0]['points']);rr['points']+=n
        end=arr[i]*period
        if end>i*period+deadline+1e-6 or (i<119 and arr[i+1]==arr[i]):
            rr['unseen']+=n
            continue
        rr['on_time']+=1
        rr['base_wrong']+=int(group[0]['wrong'])
        # Corrections must precede the FIRST display of their version.
        # Tail packet decoding and compositing are free in this optimistic test.
        free=done[i+1][0] if i<119 else float('inf')
        for k in keys:
            feasible=[(0,0)]
            for a in group:
                cost=int(a[k+'_B']); t=float(send(max(enc+setup,tx),8*cost,links[link]))
                if t<=free and t+6<=end:
                    feasible.append((int(a[k+'_save']),-cost))
            saved,neg=max(feasible)
            rr[k+'_save']+=saved;rr[k+'_B']-=neg
    return rr
if __name__=='__main__':
    patch=defaultdict(list)
    for r in csv.DictReader(open(P/'repair.csv')):
        patch[r['model'],r['trace'],r['mode'],int(r['frame'])].append(r)
    out=[simulate(ds,tr,m,ln,s,d) for ds,tr,m in sorted(rows) if m.endswith('-60')
            for ln in links for s in (0,5,15) for d in (1000/30,50,100)]
    with open(P/'delivery.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
        writer.writeheader();writer.writerows(out)
