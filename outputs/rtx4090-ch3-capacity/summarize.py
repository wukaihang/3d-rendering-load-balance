"""Recompute 5-round paired measurements. Uses only Python's standard library."""
import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import median, mean
import sys

base = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv)>2 else 'pressure'
variant,flag = {'pressure':('H1','multi'),'direct':('direct','direct')}[mode]
log = (base / (mode+'.log')).read_text()
rows = list(csv.DictReader((base / (mode+'.csv')).open()))
assert len(rows) == 3200
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['zoom','method','p95_ms','min_round_p95_ms','max_round_p95_ms',
                 'mean_ms','miss60_pct_all','miss30_pct_all','mean_remote_B','paired_total_speedup','wins_p95','wins_total'])
for zoom in (1, 2):
    assert f'zoom={zoom} checks=8 match' in log
    for m in ['single',variant]:
        p95, total, remote, times = [], [], [], []
        for rep in range(1,6):
            assert f'zoom={zoom} rep={rep} {flag}={int(m==variant)} OK' in log
            group = [r for r in rows if (int(r['zoom']),r['method'],int(r['rep']))==(zoom,m,rep)]
            assert len(group)==160
            for i,r in enumerate(group):
                assert int(r['frame'])==i and int(r['state'])==i%8 and int(r['triangles'])==361250944
                assert (int(r['remote_B'])>0)==(m=='H1')
                remote.append(int(r['remote_B']))
            t = [float(r['ms']) for r in group]
            assert all(x>0 and isfinite(x) for x in t)
            p95.append(sorted(t)[ceil(.95*len(t))-1])
            total.append(sum(t))
            times.extend(t)
        if m=='single':
            ref95,refsum=p95,total
        writer.writerow([zoom,m,median(p95),min(p95),max(p95),round(median(total)/160,6),
                         *(round(100*mean(x>1000/hz for x in times),5) for hz in (60,30)),
                         round(mean(remote)),round(median(a/b for a,b in zip(refsum,total)),4),
                         sum(a>b for a,b in zip(ref95,p95)),sum(a>b for a,b in zip(refsum,total))])
