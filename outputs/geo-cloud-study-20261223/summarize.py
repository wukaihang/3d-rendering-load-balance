"""Aggregate sums across a sign/model. Segment maxima are computed before aggregation."""
from pathlib import Path
import csv
root = Path(__file__).resolve().parent
with (root/'segments.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 20
out = []
for scene in ['R1','R2']:
    sub = [r for r in rows if r['scene']==scene]
    assert [int(r['segment']) for r in sub] == list(range(10))
    for sign in ['+','-','both']:
        view = [r for r in sub if sign=='both' or (float(r['eye_dot_normal'])>0)==(sign=='+')]
        def total(key):
            return sum(int(r[key]) for r in view)
        n = total('fragments')
        cand = total('range_k2')
        result = dict(scene=scene, sign=sign, segments=len(view), fragments=n)
        for key in ['all_k2','range_k0','range_k1','range_k2']:
            result[key+'_pct'] = round(100*total(key)/n,6)
        for key in ['range_k2','simple_k2','full_layers_B','range_k2_B','delta_rgba_B','mismatches']:
            result[key] = total(key)
        result['layers_over_color'] = round(total('range_k2_B')/total('delta_rgba_B'),5)
        for mode in ['contig','stripe']:
            channels = [(int(r[f'{mode}_{j}_layers_B']),int(r[f'{mode}_{j}_keys_B'])) for r in view for j in range(4)]
            peak = sum(max(int(r[f'{mode}_{j}']) for j in range(4)) for r in view)
            assert all(sum(int(r[f'{mode}_{j}']) for j in range(4)) == int(r['fragments']) for r in view)
            assert all(int(r[f'{mode}_k2'])>=int(r['range_k2']) for r in view)
            result[mode+'_peak_over_mean'] = round(4*peak/n,5)
            result[mode+'_local_over_global'] = round(total(mode+'_k2')/cand,5)
            result[mode+'_layers_B'] = sum(a for a,b in channels)
            result[mode+'_keys_B'] = sum(b for a,b in channels)
            result[mode+'_oracle_B'] = sum(min(a,b) for a,b in channels)
            result[mode+'_layers_win'] = sum(a<b for a,b in channels)
            # Hindsight control: a separate constant action per shard and direction.
            groups = {}
            for idx, (a,b) in enumerate(channels):
                group = idx%4, float(view[idx//4]['eye_dot_normal'])>0
                x,y = groups.get(group,(0,0))
                groups[group] = x+a,y+b
            result[mode+'_sign_shard_B'] = sum(min(a,b) for a,b in groups.values())
            result[mode+'_sign_rule_B'] = sum(a if plus else b for (_,plus),(a,b) in groups.items())
        out.append(result)
with (root/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f, fieldnames=out[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(out)
