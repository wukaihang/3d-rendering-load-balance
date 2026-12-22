"""Aggregate completed GPU batches into per-replay and paired measurements."""
import argparse,csv,math
from pathlib import Path
from statistics import median,quantiles
from collections import defaultdict

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def check(ok,why):
    if not ok:raise ValueError(why)

def stats(rows):
    t=[float(r['ms'] if 'ms' in r else r['draw_to_ready_ms']) for r in rows]
    check(t and all(math.isfinite(x) and x>=0 for x in t),'invalid frame time')
    z=sorted(t)
    def pct(q):return z[math.ceil(q*len(t))-1]
    result=dict(frames=len(t),p50_ms=pct(.5),p95_ms=pct(.95),max_ms=z[-1],
                first_ms=t[0],total_ms=sum(t),over30_pct=100*sum(x>1000/30 for x in t)/len(t),
                over60_pct=100*sum(x>1000/60 for x in t)/len(t))
    def total(field):return sum(int(r[field]) for r in rows)
    if 'payload_B' in rows[0]:
        result.update(logical_B=total('payload_B')+total('control_B'),
                      root_metadata_B=total('root_metadata_B'),
                      build_ms=sum(float(r['build_ms']) for r in rows),reused=total('reused'))
    if 'planned_remote_bytes' in rows[0]:
        result.update(planned_B=total('planned_remote_bytes'))
    return result

def write(path,rows):
    check(rows,'no results')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=keys,restval='NA');out.writeheader();out.writerows(rows)
    temp.replace(path)

def aggregate(root):
    done=read(root/'completed.csv')
    check(root.name.startswith('gpu_') and done and 'run_id' in done[0],
          'Need a completed GPU batch directory. CPU previews and short tests are excluded.')
    here=Path(__file__).resolve().parent
    template=here/'runs.csv'
    if not template.exists():template=here.parents[1]/'outputs'/'geo-matrix-20261222'/'GPU回放清单.csv'
    chosen={(r['batch'],r['dataset']) for r in done}
    check(done==[r for r in read(template) if (r['batch'],r['dataset']) in chosen],
          'partial or different manifest')
    checks=set();out=[];switch={};groups=defaultdict(dict)
    for r in done:
        name=r['run_id'];ds=r['dataset'];base=root/ds
        b=r['batch'];m=r['variant'];rep=int(r['repeat_id']);phase=r['phase']
        key=(b,ds,r['trace'],r['tile_px'],r['zoom'])
        if phase=='fit':continue
        model={}
        if b=='V04':
            if ds not in switch:
                seq=defaultdict(list)
                for tag in ['check','time']:
                    for x in read(base/(tag+'_online.csv')):
                        check(x['phase']==tag,'wrong switch phase')
                        seq[x['policy'],int(x['rep'])].append(x)
                comp={(x['policy'],int(x['rep'])):x for x in read(base/'comparison.csv')}
                switch[ds]=(seq,comp)
            seq,comp=switch[ds];rows=seq[m,rep]
            if rep:
                q=comp[m,rep]
                model={k:q[k] for k in ('switches','model_regret_ms','model_bound_ms')}
        else:
            rows=read(base/(name+'.csv'))
            check(all(x['backend']=='cuda' and x['mode']==phase and x['dataset']==ds and
                      x['trace']==r['trace'] and x['width']==r['width'] and x['height']==r['height']
                      and x.get('method',m)==m and x.get('tile',r['tile_px'])==r['tile_px'] for x in rows),name)
        check([int(x['frame']) for x in rows]==list(range(int(r['frame_count']))),name+' frame sequence')
        if phase=='check':
            check(all(x['wrong_pixels']==('NA' if m=='single' else '0') for x in rows),name+' image mismatch')
            check(all(x.get('false_accept','NA') in ('NA','0') and
                      (m!='C1' or x.get('false_reject') in ('NA','0')) for x in rows),name+' tile mismatch')
            checks.add((*key,m));continue
        check((*key,m) in checks,'missing correctness run for '+name)
        values=stats(rows)
        groups[(*key,m)][rep]=values
        out.append(dict(run_id=name,batch=b,dataset=ds,trace=r['trace'],tile_px=r['tile_px'],
                        zoom=r['zoom'],method=m,rep=rep,**values,**model))
    summary=[]
    for key,byrep in groups.items():
        b,ds,tr,tile,zoom,m=key
        ref='single' if b in ('V01','V02') else 'greedy' if b=='V04' else 'H1'
        other=groups[(*key[:-1],ref)]
        check(set(byrep)==set(other)==set(range(1,6)),str(key))
        diffs=[byrep[i]['p95_ms']-other[i]['p95_ms'] for i in byrep]
        lo,_,hi=quantiles(diffs,n=4,method='inclusive')
        times=[r['p95_ms'] for r in byrep.values()]
        total=[byrep[i]['total_ms']-other[i]['total_ms'] for i in byrep]
        summary.append(dict(batch=b,dataset=ds,trace=tr,tile_px=tile,zoom=zoom,method=m,reference=ref,
                             median_p95_ms=median(times),delta_p95_ms=median(diffs),
                             delta_p95_q1_ms=lo,delta_p95_q3_ms=hi,delta_total_ms=median(total)))
    write(root/'replays.csv',out);write(root/'paired.csv',summary)
    print(root,'timed replays',len(out),'paired rows',len(summary))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folders',type=Path,nargs='+')
    for folder in a.parse_args().folders:aggregate(folder)

