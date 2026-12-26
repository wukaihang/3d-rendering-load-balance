"""Future-blind reassessment. Fixed calibration, exogenous noise, equal byte cap."""
from collections import deque
from layouts import (G,B,CAP,T,ROOT,capacity,targets,traces,layout,write_csv,Path,
                     online,np,sys)
from copy_delay import delayed


def run_one(method,cal,tr,pilot,seed):
    if method=='original':
        a=online.evaluate(tr,cal)
        return a['worst_p95_ms'],a['pass_tenants'],round(a['replication_ms']/cal.load_ms)
    cards=[dict.fromkeys(v,0.) for v in layout(method,pilot,seed)]
    n,slots,_=tr.shape
    rng=np.random.default_rng(0)
    busy=[0.]*G
    lat=np.empty((n,slots))
    copies=0
    recent=deque(maxlen=32*n)
    for s in range(slots):
        now=s*1000./60.
        for b,limit in targets(method,recent,n):
            for _ in range(limit):
                cand=[g for g in range(G) if b not in cards[g]]
                if not cand:
                    break
                g=min(cand,key=busy.__getitem__)
                card=cards[g]
                if len(card)==CAP:
                    old=next((k for k in card if k%G!=g and card[k]<=now),None)
                    if old is None:
                        break
                    del card[old]
                card[b]=now+cal.load_ms
                copies+=1
        for t in range(n):
            due=(s+t/n)*1000./60.
            b,state=map(int,tr[t,s])
            recent.append(b)
            g=min((g for g in range(G) if cards[g].get(b,np.inf)<=due),key=busy.__getitem__)
            cards[g][b]=cards[g].pop(b)
            mu=cal.draw_ms[state]
            busy[g]=max(busy[g],due)+max(0.,rng.normal(mu,max(1e-3,mu*cal.jitter)))
            lat[t,s]=busy[g]-due
    p=np.percentile(lat,95,axis=1)
    passed=(p<=1000/30)&((lat>1000/30).mean(axis=1)<=.05)
    result=round(max(p),3),int(passed.sum()),copies
    if method=='online_wait':
        assert result==delayed(tr,cal,cal.load_ms)[:3]
    return result


def main(out):
    cal=capacity.calibrate(capacity.load_rows(ROOT/'data/m00'))
    methods=['original','online_wait','pair','frey','jaros','pair_window','pair_burst']
    rows=[]
    for name in ['xor','natural','hotspot_move','sync_recovery','phase_switch',
                 'tenant_leave','hot4','hot6','hot8']:
        stop=1 if name[-1].isdigit() else 20
        results={m:[] for m in methods}
        for seed in range(stop):
            tr,pilot=traces(name,seed)
            for m in methods:
                p,n,c=run_one(m,cal,tr,pilot,seed)
                results[m].append(p)
                rows.append(dict(scenario=name,seed=seed,tenants=len(tr),method=m,
                                 worst_ms=p,passed=n,copies=c))
        print(name, *(f'{m}={np.median(results[m]):.2f}' for m in methods))
    write_csv(out,'sim.csv',rows)
    summary=[]
    for name in dict.fromkeys(r['scenario'] for r in rows):
        a=[r for r in rows if r['scenario']==name]
        for m in methods:
            b=[r for r in a if r['method']==m]
            x=np.array([r['worst_ms'] for r in b])
            won=[sum(x>np.array([r['worst_ms'] for r in a if r['method']==v]))
                 for v in methods[:2]]
            summary.append(dict(scenario=name,method=m,runs=len(x),median_ms=round(np.median(x),4),
                                all_pass=sum(r['passed']==r['tenants'] for r in b),
                                original_beats_method=won[0],wait_beats_method=won[1]))
    write_csv(out,'sim_summary.csv',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]))
