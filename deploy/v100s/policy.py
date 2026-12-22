"""Finite surrogate in integer nanoseconds. No test frame or oracle state is a policy input."""
from collections import defaultdict, deque
from fractions import Fraction
from statistics import median
import csv, json, math, sys, time
from pathlib import Path
from itertools import product

def read_costs(root):
    data = defaultdict(list)
    with (root/'pair_times.csv').open() as f:
        for x in csv.DictReader(f):
            v=float(x['ms'])
            if not math.isfinite(v) or v<0: raise ValueError('bad timing')
            data[int(x['previous']),int(x['state']),int(x['layout'])].append(v)
    if set(data)!=set(product(range(4),range(8),range(4))) or len(set(map(len,data.values())))!=1:
        raise ValueError('incomplete calibration')
    return {k:round(median(v)*1e6) for k,v in data.items()}

def build_graph(C,pi,n=4,m=8):
    # The comparator's previous state is NOT observable by the layout selector.
    graph={}; todo=deque([(0,0)])
    while todo:
        a,b = u = todo.popleft()
        if u in graph:continue
        row={}
        for s in range(m):
            q=pi[a*m+s]
            for r in range(n):
                v=(q,r); w=C[a,s,q]-C[b,s,r]
                if v not in row or w>row[v][0]:row[v]=(w,s)
        graph[u]=row
        todo.extend(v for v in row if v not in graph)
    return graph

def worst_cycle(graph):
    # Maximal average closed walk of length <= |V|; a maximizing simple cycle exists.
    best=None; witness=[]
    for start in graph:
        prev={start:(0,[])}
        for k in range(1,len(graph)+1):
            nxt={}
            for u,(value,path) in prev.items():
                for v,(cost,s) in graph[u].items():
                    total=value+cost
                    if v not in nxt or total>nxt[v][0]:
                        nxt[v]=(total,path+[(u,s,v,cost)])
            if start in nxt:
                ratio=Fraction(nxt[start][0],k)
                if best is None or ratio>best:best,witness=ratio,nxt[start][1]
            prev=nxt
    if best is None:raise ValueError('graph needs a cycle')
    # A finite transient from (0,0) guarantees regret(T)<=T*best+transient.
    dp={(0,0):Fraction(0)};transient=Fraction(0)
    for _ in range(len(graph)-1):
        more=dict(dp)
        for u,w in dp.items():
            for v,(cost,_) in graph[u].items():
                val=w+cost-best
                if v not in more or val>more[v]:more[v]=val
        dp=more;transient=max(transient,max(dp.values()))
    assert len(dp)==len(graph)
    assert all(dp[v]>=dp[u]+cost-best for u in graph for v,(cost,s) in graph[u].items())
    def prefix(target):
        todo=deque([((0,0),[])]);seen=set()
        while todo:
            u,path=todo.popleft()
            if u==target:return path
            if u in seen:continue
            seen.add(u)
            for v,(cost,s) in graph[u].items():todo.append((v,path+[s]))
    return best,transient,witness,prefix(witness[0][0])

def synth(root):
    t=time.monotonic(); C=read_costs(root)
    tables={f'fixed{j}':(j,)*32 for j in range(4)}
    # Score in doubled nanoseconds. The row ordering resolves ties.
    def table(lam,margin):
        def choose(a,s):
            def score(q):
                steady=C[q,s,q]
                return (2*steady+lam*(C[a,s,q]-steady)+2*margin*(a!=q),int(a!=q),q)
            return min(range(4),key=score)
        return tuple(choose(a,s) for a in range(4) for s in range(8))
    tables['steady']=table(0,0);tables['greedy']=table(2,0)
    tables['hold250']=table(2,250000)
    grid=set(tables.values())
    for lam,margin in product([0,1,2,3,4,6,8],[0,50000,100000,250000,500000,1000000,2000000]):
        grid.add(table(lam,margin))
    solved={}
    for pi in sorted(grid):
        graph=build_graph(C,pi)
        rho,b,wit,prefix=worst_cycle(graph)
        solved[pi]=(rho,b,wit,prefix)
    tables['cycle']=min(solved,key=lambda x:(solved[x][0],solved[x][1],x))
    report={'unit':'ns','tables':len(grid),'policies':{},'fit_s':time.monotonic()-t}
    with (root/'policies.txt').open('w') as f:
        for name,pi in tables.items():
            print(name,*pi,file=f)
            r,b,cycle,prefix=solved[pi]
            report['policies'][name]={'rho':float(r),'rho_rational':str(r),'transient':float(b),
                                     'prefix_states':prefix,'cycle_edges':cycle}
    (root/'model.json').write_text(json.dumps(report,indent=2))
    print('distinct policies',len(grid),'cycle model ns/frame', report['policies']['cycle']['rho'])

def score(root):
    C=read_costs(root)
    stats=json.loads((root/'model.json').read_text())
    rows=defaultdict(list)
    with (root/'time_online.csv').open() as f:
        for r in csv.DictReader(f):rows[r['policy'],int(r['rep'])].append(r)
    if not rows:raise ValueError('empty run')
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['policy','rep','frames','switches','observed_p95_ms','observed_total_ms','model_regret_ms','model_bound_ms'])
        for (name,rep),rs in rows.items():
            costs={0:0};own=0;sw=0;times=[]
            for row in rs:
                a,s,q=[int(row[k]) for k in ['previous','state','layout']]
                own+=C[a,s,q];sw+=int(a!=q);times.append(float(row['ms']))
                costs={r:min(c+C[b,s,r] for b,c in costs.items()) for r in range(4)}
            gap=own-min(costs.values())
            p=stats['policies'][name];bound=len(rs)*p['rho']+p['transient']
            if gap>bound+1e-4 or gap<0:raise ValueError('model bound violated')
            w.writerow([name,rep,len(rs),sw,sorted(times)[math.ceil(.95*len(times))-1],sum(times),gap/1e6,bound/1e6])
    print('W7 observations and W8 surrogate diagnostics:',root/'comparison.csv')
if __name__=='__main__':
    {'fit':synth,'score':score}[sys.argv[1]](Path(sys.argv[2]))
