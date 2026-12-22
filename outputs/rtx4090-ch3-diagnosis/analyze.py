"""Recompute W5 timing breakdown and W8 scale sweep (Python 3.10+)."""
import csv
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median, mean
from math import ceil, isclose
import sys

raw, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)

def read(name):
    with (raw/name).open() as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(x,7) if isinstance(x,float) else x for k,x in row.items()})

def p95(t):
    return sorted(t)[ceil(.95*len(t))-1]

def by_method(data, methods, reps, frames):
    assert len(data)==len(methods)*reps*frames
    grouped=defaultdict(lambda:defaultdict(list))
    for x in data:
        grouped[x['method']][int(x['rep'])].append(x)
    assert set(grouped)==set(methods)
    for m in methods:
        assert set(grouped[m])==set(range(1,reps+1))
        for seq in grouped[m].values():
            assert [int(r['frame']) for r in seq]==list(range(frames))
        yield m, [grouped[m][i] for i in range(1,reps+1)]

stages=[]
diag_log=(raw/'diagnostic.log').read_text().splitlines()
for d in ['R1','R2']:
    data=read(d+'.csv')
    for m,blocks in by_method(data,['single','dual','data4','island22','screen4','km1'],3,600):
        assert all(f"{d} {m} {i} OK" in diag_log for i in range(4))
        seq=sum(blocks,[])
        cols=['draw_sync_ms','transfer_ms','merge_sync_ms','total_ms']
        assert all(r['dataset']==d and isclose(sum(float(r[c]) for c in cols[:3]),float(r['total_ms']),abs_tol=.000003) for r in seq)
        means={c:mean(float(x[c]) for x in seq) for c in cols}
        if m=='single':
            base=means['total_ms']
        stages.append(dict(dataset=d,method=m,**means,transfer_pct=100*means['transfer_ms']/means['total_ms'],
                           draw_saving_ms=base-means['draw_sync_ms'],budget_after_merge_ms=base-means['draw_sync_ms']-means['merge_sync_ms'],
                           median_p95_ms=median(p95([float(x['total_ms']) for x in b]) for b in blocks)))
write('stages.csv',stages)
summary=[]
states=[]
methods=['single','dual','data4','screen4','H1']
for level,tag,mult in [(0,'level0',1),(1,'bisect',2),(1,'level1',4),(2,'level2',16)]:
    log=(raw/('bisect.log' if tag=='bisect' else 'scale.log')).read_text().splitlines()
    data=read(tag+'.csv')
    count=5644546*mult
    assert all(int(x['triangles'])==count and int(x['level'])==level and int(x['frame'])%8==int(x['state']) and float(x['ms'])>0 for x in data)
    by_state=defaultdict(dict)
    for m,blocks in by_method(data,methods,5,160):
        assert all(f"level={level} {m} rep={i} OK" in log for i in range(6))
        ms=[[float(r['ms']) for r in b] for b in blocks]
        if m=='single':
            base=ms
        stats=dict(mesh=tag,triangles=count,method=m,mean_B=mean(int(r['remote_B']) for r in sum(blocks,[])),
                   p95_ms=median(map(p95,ms)),mean_ms=median(map(mean,ms)),
                   speedup_total=median(sum(a)/sum(b) for a,b in zip(base,ms)),
                   wins_p95=sum(p95(b)<p95(a) for a,b in zip(base,ms)),
                   wins_total=sum(sum(b)<sum(a) for a,b in zip(base,ms)))
        summary.append(stats)
        for i in range(8):
            by_state[i][m]=median(median(t[i::8]) for t in ms)
    for i,vals in by_state.items():
        states.append(dict(mesh=tag,triangles=count,state=i,**vals,winner=min(vals,key=vals.get)))
write('scale.csv',summary)
write('state_ms.csv',states)

# H1 replaces island22 (layout index 2) in this diagnostic only.
cal = read("sw/pair_times.csv")
keys = [tuple(int(x[k]) for k in ('rep','previous','state','layout')) for x in cal]
assert len(keys)==640 and set(keys)==set(product(range(5),range(4),range(8),range(4)))
policies = {}
for line in (raw/'sw/policies.txt').read_text().splitlines():
    name,*values=line.split()
    policies[name]=list(map(int,values))
score=read('sw/comparison.csv')
assert len(score)==40 and len(policies)==8
blocks=defaultdict(list)
for tag,reps in [('check',[0]),('time',list(range(1,6)))]:
    rows=read(f'sw/{tag}_online.csv')
    assert len(rows)==len(reps)*600*8
    for x in rows:
        k=x['policy'],int(x['rep'])
        assert k[0] in policies and k[1] in reps
        prev=int(x['previous'])
        assert int(x['frame'])==len(blocks[k])
        assert prev==(int(blocks[k][-1]['layout']) if blocks[k] else 0)
        assert int(x['layout'])==policies[k[0]][prev*8+int(x['state'])]
        assert x['wrong_pixels']==('0' if tag=='check' else 'NA')
        blocks[k].append(x)
assert all(len(blocks[m,i])==600 for m in policies for i in range(6))
for row in score:
    block=blocks[row['policy'],int(row['rep'])]
    times=[float(x['ms']) for x in block]
    assert isclose(sum(times),float(row['observed_total_ms']))
    assert isclose(p95(times),float(row['observed_p95_ms']))
    assert float(row['model_regret_ms'])<=float(row['model_bound_ms'])+1e-8
model=json.loads((raw/'sw/model.json').read_text())
summary=[]
for m in policies:
    def values(policy,field):
        return [float(x[field]) for x in sorted(score,key=lambda r:int(r['rep'])) if x['policy']==policy]
    stats=dict(policy=m,rho_ns=model['policies'][m]['rho'],switches=median(values(m,'switches')),
               h1_frames=sum(x['layout']=='2' for x in blocks[m,0]))
    for field in ['observed_p95_ms','observed_total_ms']:
        vs=values(m,field)
        assert len(vs)==5
        stats[field]=median(vs)
        for ref in ['fixed0','greedy']:
            diffs=[v-u for v,u in zip(vs,values(ref,field))]
            stats[field+'_delta_'+ref]=median(diffs)
            stats[field+'_wins_'+ref]=sum(x<0 for x in diffs)
    summary.append(stats)
write('switch.csv',summary)

# Post-hoc diagnostic. Select the slowest 30 frames within each replay.
tail=[]
for m in policies:
    for i in range(1,6):
        group=sorted(blocks[m,i],key=lambda r:float(r['ms']),reverse=True)[:30]
        tail.extend(group)
write('slowest.csv',tail)
