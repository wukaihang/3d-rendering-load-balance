"""Verify frame logs and summarize per-round nearest-rank P95 per GPU count."""
import csv
import gzip
from pathlib import Path
from statistics import median
import sys


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
        return list(csv.DictReader(f))


def verify(folder):
    frames = read(folder / 'regis_frames.csv.gz')
    rounds = read(folder / 'regis_rounds.csv')
    buckets = {}
    for f in frames:
        key = tuple(f[k] for k in ('trace','zoom','round','method'))
        buckets.setdefault(key, []).append(f)
    assert len(rounds) == len(buckets)
    expected = {}
    for r in rounds:
        key = tuple(r[k] for k in ('trace','zoom','round','method'))
        rows = buckets.pop(key)
        assert [int(f['frame']) for f in rows] == list(range(120))
        times = sorted(float(f['ms']) for f in rows)
        controls = [(f['remote_B'],f['rebuild']) for f in rows]
        assert int(r['remote_B']) == sum(int(f['remote_B']) for f in rows)
        test = (key[0], key[1], key[3])
        if key[2] == '0':
            assert all(f['wrong_pixels'] == ('NA' if key[3] == ('reference' if folder.name == 'culled' else 'single')
                                             else '0') for f in rows)
            expected[test] = controls
        else:
            assert times[113] == float(r['p95_ms'])
            assert abs(sum(times) - float(r['total_ms'])) < 1.e-5
            assert expected[test] == controls
    assert not buckets
    return rounds


def summarize(root):
    layers = read(root / 'layers.csv')
    with (root / 'regis_summary.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['subset','triangles','trace','zoom','single_ms','H1x2_ms','H1x4_ms','C1x4_ms',
                    'speedup_2','speedup_4','wins_2','wins_4','C1_byte_reduction_pct',
                    'C1_minus_H1x4_ms','C1_wins_vs_H1x4','total_speedup_4','rho_2','rho_4'])
        for subset, end in [('first8',8),('first32',32),('first64',64),('full',132),('culled',132)]:
            triangles = 2 * sum(int(r['quads']) for r in layers[:end])
            rounds = verify(root if subset == 'full' else root / subset)
            for tr in ['W6','W5']:
                for zoom in ['1','2']:
                    a = [r for r in rounds if r['trace']==tr and r['zoom']==zoom and r['round']!='0']
                    def values(m,k='p95_ms'):
                        x = [r for r in a if r['method']==m]
                        assert [r['round'] for r in x] == list('123456')
                        return [float(r[k]) for r in x]
                    s,t,q,c = [values(m) for m in ['single','H1x2','H1x4','C1x4']]
                    def gain(x,y):
                        return round(median(i/j for i,j in zip(x,y)),4)
                    def wins(x,y):
                        return sum(i<j for i,j in zip(x,y))
                    def rho(g):
                        # Same approximation as chapter4.benefit, applied to mean
                        # remote bytes and single-card P95 on this new dataset.
                        b = values(f'H1x{g}','remote_B')[0] / 120
                        return round(b / (10*1024*1024) / (median(s) * (1-1/g)), 6)
                    reduction = 100*(1-values('C1x4','remote_B')[0]/values('H1x4','remote_B')[0])
                    w.writerow([subset,triangles,tr,zoom,*(round(median(v),6) for v in (s,t,q,c)),
                                gain(s,t),gain(s,q),wins(t,s),wins(q,s),round(reduction,3),
                                round(median(i-j for i,j in zip(c,q)),6),wins(c,q),
                                gain(values('single','total_ms'),values('H1x4','total_ms')),rho(2),rho(4)])


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
