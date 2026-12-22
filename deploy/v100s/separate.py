"""Exact finite policy synthesis by eliminating reachable prefix + cycle witnesses.
Minimizes rho only. A stopped search returns a feasible upper bound, no exact claim.
"""
from pathlib import Path
import argparse, json, time
from policy import read_costs, build_graph, worst_cycle

def search(C, seed, n=4, m=8, seconds=60):
    start=time.monotonic()
    def clock():
        if seconds and time.monotonic()-start>=seconds:
            raise TimeoutError
    def evaluate(pi):
        return worst_cycle(build_graph(C,pi,n,m))
    def literals(prefix,cycle):
        # A matching prefix reaches the same online layout. The offline layout
        # can take the same choices throughout the prefix and the cycle.
        a=0
        out=set()
        for s in prefix:
            i=a*m+s
            a=pi[i]
            out.add((i,a))
        assert a==cycle[0][0][0]
        for (u,s,v,w) in cycle:
            assert pi[u[0]*m+s]==v[0]
            out.add((u[0]*m+s,v[0]))
        return frozenset(out)
    def candidate(dom):
        clock()
        while True:
            changed=False
            freq={}
            for clause in clauses:
                if any(val not in dom[i] for i,val in clause):
                    continue
                left=[(i,val) for i,val in clause if len(dom[i])>1]
                if not left:return None
                if len(left)==1:
                    i,val=left[0]; dom[i]=dom[i]-{val}
                    changed=True
                else:
                    for i,val in left:freq[i]=freq.get(i,0)+1
            if not changed:break
            clock()
        if not freq:
            return tuple(best[i] if best[i] in vals else min(vals) for i,vals in enumerate(dom))
        i=min(freq,key=lambda i:(len(dom[i]),-freq[i],i))
        for v in sorted(dom[i],key=lambda v:(v!=best[i],v)):
            d=dom.copy();d[i]={v}
            p=candidate(d)
            if p is not None:return p
        return None
    pi=tuple(seed)
    assert len(pi)==m*n and all(0<=q<n for q in pi)
    best=pi; initial=evaluate(pi)
    opt=initial;tested=0;clauses=[];exact=False
    try:
        while True:
            result=initial if tested==0 else evaluate(pi)
            tested+=1
            if result[:2]<opt[:2]:opt,best=result,pi
            if opt[0]==0:
                exact=True;break
            cut=literals(result[3],result[2])
            clauses=[c for c in clauses if not cut<=c]
            clauses.append(cut)
            pi=candidate([set(range(n)) for _ in range(m*n)])
            if pi is None:
                exact=True;break
    except TimeoutError:
        pass
    return dict(status='optimal_rho' if exact else 'upper_bound_only',
                seed_rho_ns=str(initial[0]),rho_ns=str(opt[0]),policy=best,
                transient_ns=str(opt[1]),prefix=opt[3],cycle=opt[2],tables_evaluated=tested,
                active_cuts=len(clauses),elapsed_s=time.monotonic()-start)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('--seconds',type=int,default=60)
    p=a.parse_args()
    if p.seconds<=0:a.error('positive seconds required')
    tables={row.split()[0]:tuple(map(int,row.split()[1:])) for row in (p.folder/'policies.txt').read_text().splitlines()}
    result=search(read_costs(p.folder),tables['cycle'],seconds=p.seconds)
    report=json.dumps(result,indent=2)
    (p.folder/'separation.json').write_text(report+'\n')
    print(report)
