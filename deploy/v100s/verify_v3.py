"""Exact discrete tests for graph bounds, tile stability, and multiscenario cuts."""
import random
from pathlib import Path
import csv
from collections import Counter
from fractions import Fraction
from itertools import product,combinations
from policy import build_graph,worst_cycle
from tree import cuts,best
from separate import search
rng=random.Random(31042026)
def manifests():
    here=Path(__file__).resolve().parent
    root=here.parents[1]/'outputs'/'geo-matrix-20261222'
    def read(en,zh):
        src=here/en if (here/en).is_file() else root/zh
        with src.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    runs=read('runs.csv','GPU回放清单.csv')
    trace=read('trace.csv','交互状态序列.csv')
    assert len(set(r['run_id'] for r in runs))==len(runs)==490
    assert sum(int(r['frame_count']) for r in runs)==290560
    assert Counter(r['phase'] for r in runs)==dict(time=400,check=80,fit=10)
    frames={}
    keys=['azimuth_deg','elevation_deg','normal_xyz','d_fraction','hidden_ids']
    for r in trace:
        rows=frames.setdefault((r['dataset'],r['trace']),[])
        assert int(r['frame'])==len(rows)
        rows.append(tuple(r[k] for k in keys))
    for ds in ('R1','R2'):
        assert len(set(frames[ds,'W8']))==8
        assert set(frames[ds,'W7'])==set(frames[ds,'W8'])
        labels=['fixed0','fixed1','fixed2','fixed3','steady','greedy','hold250','cycle']
        for rep in range(6):
            names=[r['variant'] for r in runs if r['batch']=='V04' and r['dataset']==ds and int(r['repeat_id'])==rep]
            assert names==labels[rep:]+labels[:rep]
    for r in runs:
        n=len(frames[r['dataset'],r['trace']])
        assert int(r['frame_count'])==(32*n if r['phase']=='fit' else n)
    print('manifest and input traces:',len(runs),len(trace))
def cycles():
    checked=0
    for _ in range(10):
        C={u:rng.randrange(1,100) for u in product(range(2),repeat=3)}
        for pi in product(range(2),repeat=4):
            graph=build_graph(C,pi,2,2)
            rho,bound,cycle,prefix=worst_cycle(graph)
            assert cycle[0][0]==cycle[-1][2]
            assert rho==Fraction(sum(e[3] for e in cycle),len(cycle))
            # Independently enumerate every simple cycle.
            def visit(start,u,seen,cost):
                for v,(w,s) in graph[u].items():
                    if v==start: yield Fraction(cost+w,len(seen))
                    elif v not in seen: yield from visit(start,v,seen|{v},cost+w)
            assert rho==max(r for u in graph for r in visit(u,u,{u},0))
            front={(0,0):0}
            for h in range(1,6):
                nxt={}
                for u,val in front.items():
                    for v,(w,_) in graph[u].items():nxt[v]=max(nxt.get(v,-10**10),val+w)
                front=nxt
                brute=-10**10
                for seq in product(range(2),repeat=h):
                    a=0;online=0;opt={0:0}
                    for s in seq:
                        q=pi[2*a+s];online+=C[a,s,q];a=q
                        opt={r:min(c+C[b,s,r] for b,c in opt.items()) for r in range(2)}
                    brute=max(brute,online-min(opt.values()))
                assert brute==max(nxt.values()) and brute<=rho*h+bound
                checked+=1
    print('graph vs all input strings and offline DP:',checked)

def synthesis():
    r=random.Random(31042027)
    for t in range(50):
        n,m=(2,3) if t<45 else (3,2)
        C={u:r.randrange(1,13) for u in product(range(n),range(m),range(n))}
        res=search(C,[0]*(m*n),n,m,0)
        target=min(worst_cycle(build_graph(C,p,n,m))[0] for p in product(range(n),repeat=m*n))
        assert res['status']=='optimal_rho' and target==Fraction(res['rho_ns'])
        assert worst_cycle(build_graph(C,res['policy'],n,m))[0]==target
    print('policy synthesis vs all deterministic policies: 50')

def tiles():
    n=0
    for k in (0,1,2,3):
        for trial in range(80):
            groups=range(5)
            # ID breaks equal-depth ties. Thresholds include ties and negative elevations.
            points=[[(rng.randrange(4),p*100+i,rng.choice(groups),rng.randint(-3,3))
                     for i in range(rng.randrange(12))] for p in range(6)]
            def winners(d,H):
                return [min((q for q in ray if q[2] not in H and q[3]<=d),default=(99,99,-1,-99)) for ray in points]
            old=winners(rng.randrange(-4,5),set(rng.sample(list(groups),2)))
            W={q[2] for q in old}; a=max(q[3] for q in old)
            def trunc(pairs):
                table={}
                for t,g in pairs:table[g]=min(t,table.get(g,99))
                return sorted((t,g) for g,t in table.items())[:k+1]
            allpairs=[];partial=[]
            for ray,w in zip(points,old):
                pairs=[(q[3],q[2]) for q in ray if q[:2]<w[:2]]
                allpairs+=pairs;partial=trunc(partial+trunc(pairs))
            assert partial==trunc(allpairs)
            for d in range(-4,5):
                for size in range(k+1):
                    for H in combinations(groups,size):
                        v=a<=d and not W.intersection(H) and all(t>d or g in H for t,g in partial)
                        assert v==(old==winners(d,H))
                        n+=1
    print('tile iff and truncated merges:',n)

def quad():
    for trial in range(60):
        def node(name,depth):
            raw=[rng.randrange(12,21) for _ in range(3)]
            item=dict(name=name,meta=rng.randint(1,5),cost=[rng.choice([0,x]) for x in raw],raw=raw)
            if depth:item['children']=[node(name+str(i),int(i==0 and depth==2)) for i in range(4)]
            return item
        root=node('r',2);budget=rng.randint(0,14)
        metric=lambda z:(max(z[1]),sum(z[1]),z[0])
        assert metric(best(root,budget))==min(map(metric,cuts(root,budget,False)))
    print('quadtree fronts vs exhaustive cuts: 60')
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    manifests();cycles();tiles();quad();synthesis()
