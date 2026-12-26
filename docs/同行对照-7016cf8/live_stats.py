"""Audit every block read against slot contents, concurrent writes and queue starts."""
import csv
import gzip
from collections import defaultdict
from layouts import SCENARIOS,METHODS,CAP,G,T,layout,traces,write_csv,np,sys,Path


def check(base):
    def group(stream):
        data=defaultdict(list)
        for r in csv.DictReader(stream):
            data[r['scenario'],int(r['seed']),r['method']].append(r)
        return data
    with gzip.open(base/'live.csv.gz','rt') as f:
        reads=group(f)
    with (base/'copies.csv').open() as f:
        copies=group(f)
    with (base/'live_rounds.csv').open() as f:
        reports=group(f)
    assert set(reports)==set(reads) and set(copies)<=set(reads)
    rows=[]
    for name in SCENARIOS:
        for seed in range(41,45):
            tr,pilot=traces(name,seed)
            for method in METHODS:
                k=(name,seed,method)
                requests=reads[k]
                moves=copies[k]
                assert len(requests)==T*224 and len(reports[k])==1
                slots=defaultdict(list)
                for read,events in [(True,requests),(False,moves)]:
                    for i,r in enumerate(events):
                        if read:
                            s,t=divmod(i,T)
                            assert (int(r['frame']),int(r['tenant']))==(s,t)
                            assert (int(r['block']),int(r['state']))==tuple(tr[t,s])
                            assert int(r['due'])==round((s+t/T)*1e9/60)
                            assert int(r['due'])<=int(r['submit'])<=int(r['start'])
                        g,slot=int(r['gpu']),int(r['slot'])
                        assert 0<=g<G and 0<=slot<CAP
                        slots[g,slot].append((int(r['start']),int(r['end']),read,r))
                initial=layout(method,pilot,seed)
                for (g,i),seq in slots.items():
                    b=initial[g][i] if i<len(initial[g]) else -1
                    end=0
                    for start,finish,read,r in sorted(seq):
                        assert end<=start<=finish
                        if read:
                            assert b==int(r['block'])
                        else:
                            assert b==int(r['evicted'])
                            b=int(r['block'])
                        end=finish
                def diff(seq,a,b):
                    return np.array([int(r[b])-int(r[a]) for r in seq])*1e-6
                def worst(a):
                    return max(np.percentile(a.reshape(-1,T),95,axis=0))
                lat=diff(requests,'due','end')
                lt=lat.reshape(-1,T)
                passed=sum((np.percentile(lt,95,axis=0)<=1000/30)&((lt>1000/30).mean(axis=0)<=.05))
                report=reports[k][0]
                assert passed==int(report['passed']) and len(moves)==int(report['copies'])
                assert abs(float(report['p95_ms'])-worst(lat))<1e-5
                rows.append(dict(scenario=name,seed=seed,method=method,p95=worst(lat),passed=passed,
                                 copies=len(moves),dispatch=worst(diff(requests,'due','submit')),
                                 queue=worst(diff(requests,'submit','start')),
                                 service=worst(diff(requests,'start','end')),
                                 copy_wait=np.median(diff(moves,'due','end')) if moves else 0,
                                 baseline=int(report['preloaded'])))
    assert len(rows)==len(reports)==48
    output=[]
    for name in SCENARIOS:
        for m in METHODS:
            r=[x for x in rows if x['scenario']==name and x['method']==m]
            ms=np.array([x['p95'] for x in r])
            vals={k:round(np.median([x[k] for x in r]),4) for k in r[0] if k not in ['scenario','seed','method']}
            our=np.array([x['p95'] for x in rows if x['scenario']==name and x['method']=='online_wait'])
            output.append(dict(scenario=name,method=m,**vals,allpass=sum(x['passed']==T for x in r),
                               min_ms=round(min(ms),4),max_ms=round(max(ms),4),
                               online_wins=int((our<ms).sum())))
    write_csv(base,'live_summary.csv',output)
    print(sum(map(len,reads.values())),'requests;',sum(map(len,copies.values())),'copies')


if __name__=='__main__':
    check(Path(sys.argv[1]))
