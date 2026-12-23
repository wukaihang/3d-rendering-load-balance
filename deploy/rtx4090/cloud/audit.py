"""Recompute the admission evidence from a full run. Only uses the standard library."""
import argparse
import csv
import gzip
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from replay import FRAMES, HOLD, TENANTS, request


def check(ok, message):
    if not ok:
        raise ValueError(message)


def percentile(values, p=95):
    return sorted(values)[math.ceil(len(values)*p/100)-1]


def verify_images(root, cards):
    with (root/'checks.csv').open() as stream:
        hashes = {}
        for r in csv.DictReader(stream):
            n, block = int(r['gpus']), int(r['block'])
            key = n, block
            check(n in cards and 0 <= block < 56, f'invalid block {key}')
            check(key not in hashes and re.fullmatch('[0-9a-f]{64}', r['sha256']), f'invalid digest {key}')
            tenant = 2 * (block % 4) + block // 28
            check(int(r['gpu']) == tenant % n, f'invalid check GPU {key}')
            hashes[key] = r['sha256']
        check(len(hashes) == len(cards)*56, 'missing checks')
        for block in range(56):
            for n in cards:
                check(hashes[n, block] == hashes[cards[0], block], f'block {block} mismatch')
        check(len(set(hashes.values())) == 56, 'indistinguishable blocks')
        return [hashes[cards[0], b] for b in range(56)]


def read_requests(root, cards):
    groups = defaultdict(list)
    raw = root/'requests.csv'
    with (raw.open() if raw.exists() else gzip.open(root/'requests.csv.gz', 'rt')) as stream:
        for record in csv.DictReader(stream):
            mode = record.pop('mode')
            gpu_ms = float(record.pop('gpu_ms'))
            r = {k: int(v) for k, v in record.items()}
            t, f, hz, n = (r[k] for k in ('tenant', 'frame', 'hz', 'gpus'))
            check(n in cards and hz in (30, 60), 'bad configuration')
            check((f, r['block'], r['state']) == request(t, f, mode), 'bad request')
            check(0 <= t < TENANTS and r['gpu'] == t % n, 'routing mismatch')
            check(r['due'] == round((f+t/TENANTS)*1e9/hz), 'schedule changed')
            times = [r[k] for k in ('due', 'sent', 'arrived', 'start', 'loaded', 'ready', 'received')]
            check(sorted(times) == times and math.isfinite(gpu_ms) and gpu_ms > 0, 'bad timestamp')
            check(r['miss'] in (0, 1), 'invalid cache event')
            groups[mode, hz, n, r['rep']].append(dict(r, gpu_ms=gpu_ms))
    expected = {(mode, hz, n, rep) for mode, hz in [('hot', 30), ('hot', 60), ('wide', 60)]
                for n in cards for rep in range(1, 2 if hz == 30 else 4)}
    check(set(groups) == expected, 'missing or unexpected runs')
    return groups


def summarize(root, out, three):
    reference = verify_images(root, (2, 4))
    groups = read_requests(root, (2, 4))
    if three:
        check(verify_images(three, (3,)) == reference, 'three-card control differs')
        groups.update(read_requests(three, (3,)))
    out.mkdir(exist_ok=True, parents=True)
    with (out/'rounds.csv').open('w') as runs, (out/'tenants.csv').open('w') as detail:
        summary, tenants = csv.writer(runs, lineterminator='\n'), csv.writer(detail, lineterminator='\n')
        common = ['mode', 'hz', 'gpus', 'rep']
        summary.writerow(common + ['requests', 'touched_GiB', 'upload_GiB', 'gpu_equiv',
                                   'worst_p95_ms', 'worst_p99_ms', 'worst_late_pct',
                                   'worst_tcp_p95_ms', 'pass_tenants', 'drain_ms'])
        tenants.writerow(common + ['tenant', 'requests', 'queue_p95_ms', 'ready_p95_ms',
                                   'ready_p99_ms', 'late_pct', 'tcp_p95_ms', 'pass'])
        for key, rows in sorted(groups.items()):
            mode, hz, n, rep = key
            count = FRAMES*TENANTS
            check(len(rows) == count, 'bad request count')
            touched = len({r['block'] for r in rows})
            check(touched == (8 if mode == 'hot' else 56), 'bad working set')
            missing = sum(r['miss'] for r in rows)
            # The two-card cache preloads blocks 0..22 per project. The sweep
            # never revisits an earlier region. All other runs fit in memory.
            for r in rows:
                miss = n == 2 and r['block'] % 28 >= 23 and r['frame'] % HOLD == 0
                check(r['miss'] == miss, 'unexpected block upload')
            stats = []
            for t in range(TENANTS):
                batch = sorted((r for r in rows if r['tenant'] == t), key=lambda r:r['frame'])
                check([r['frame'] for r in batch] == list(range(FRAMES)), 'gap or duplicate')
                ready = [r['ready']-r['due'] for r in batch]
                wait = [r['start']-r['arrived'] for r in batch]
                tcp = [r['received']-r['due'] for r in batch]
                late = sum(ns*30 > 1e9 for ns in ready)
                passed = int(percentile(ready)*30 <= 1e9 and 20*late <= FRAMES)
                values = [percentile(ready)/1e6, percentile(ready, 99)/1e6,
                          100*late/FRAMES, percentile(tcp)/1e6, passed]
                tenants.writerow([*key, t, FRAMES, round(percentile(wait)/1e6, 4),
                                  *(round(v, 4) for v in values)])
                stats.append(values)
            # Offered work uses the injection window, independent of backlog drain.
            demand = mean(r['gpu_ms'] for r in rows) * hz*TENANTS/1000
            worst = [round(max(col), 4) for col in list(zip(*stats))[:4]]
            drain = max(0, max(r['ready'] for r in rows)/1e6 - 1000*FRAMES/hz)
            summary.writerow([*key, count, touched, missing, round(demand, 4), *worst,
                              sum(v[-1] for v in stats), round(drain, 4)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--three', type=Path, help='include independent three-card run')
    args = parser.parse_args()
    summarize(args.input, args.output, args.three)
