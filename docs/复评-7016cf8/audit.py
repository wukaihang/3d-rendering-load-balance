"""Reproduce the additional CPU checks. No change to src, data or results."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.chapter4 import baselines, capacity, online, workpoint
from src.chapter3 import certificate
from src.common import io


def write_csv(out, name, rows):
    with (out / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def fixed_two(trace, cal, offset):
    """Fixed two copies, dispatch to the earliest available host, same draw noise.

    Every GPU holds exactly 14 of the 28 blocks. No timed warmup or transfers.
    This is an extra control, not a reproduction of any published scheduler.
    """
    hosts = [[g for g in range(4) if g in (b % 4, (b + offset) % 4)] for b in range(28)]
    assert [sum(g in pair for pair in hosts) for g in range(4)] == [14] * 4
    rng = np.random.default_rng(0)
    busy = [0.] * 4
    n, slots, _ = trace.shape
    times = np.zeros((n, slots))
    for s in range(slots):
        for t in range(n):
            block, state = trace[t, s]
            g = min(hosts[block], key=busy.__getitem__)
            due = (s + t / n) * 1000. / 60.
            mu = cal.draw_ms[state]
            draw = max(0., rng.normal(mu, max(1e-3, mu * cal.jitter)))
            busy[g] = max(due, busy[g]) + draw
            times[t, s] = busy[g] - due
    p95 = np.percentile(times, 95, axis=1)
    passed = (p95 <= capacity.DEADLINE_MS) & ((times > capacity.DEADLINE_MS).mean(axis=1) <= .05)
    return round(max(p95), 3), int(passed.sum())


def scan_placements(out, cal):
    results = []
    for seed in range(20):
        base = workpoint.trace(seed=seed)
        samples = {'xor': base, 'natural': workpoint.trace(xor=False, seed=seed)}
        for name in ['hotspot_move', 'sync_recovery', 'phase_switch', 'tenant_leave']:
            samples[name] = baselines._scenario(base, name)
        for k in (4, 6, 8):
            samples[f'hot{k}'] = workpoint.shared_hotspot(hot_tenants=k, seed=seed)
        for name, tr in samples.items():
            counts, pairs = baselines._stats(tr)
            assert all(i == j for i, j in pairs)
            def placement(method):
                return baselines._shard(counts, pairs, 4, method)
            assert placement('affinity') == placement('heat')
            heat = baselines.evaluate_fixed(tr, cal, placement('heat'))
            equal = baselines.evaluate_fixed(tr, cal, placement('equal'))
            adapt = online.evaluate(tr, cal)
            near, n_pass = fixed_two(tr, cal, 1)
            opposite, o_pass = fixed_two(tr, cal, 2)
            results.append(dict(scenario=name, trace_seed=seed, tenants=tr.shape[0],
                                equal=equal['worst_p95_ms'], heat=heat['worst_p95_ms'],
                                online=adapt['worst_p95_ms'], online_pass=adapt['pass_tenants'],
                                online_copy_ms=adapt['replication_ms'],
                                fixed_next=near, next_pass=n_pass, fixed_opposite=opposite,
                                opposite_pass=o_pass))
    for k in (4, 6, 8):
        variants = {workpoint.shared_hotspot(hot_tenants=k, seed=i).tobytes() for i in range(20)}
        assert len(variants) == 1
    write_csv(out, 'placement.csv', results)
    for name in samples:
        rows = [r for r in results if r['scenario'] == name]
        print(name, 'medians', *(round(np.median([r[k] for r in rows]), 3)
                                  for k in ['equal', 'heat', 'online', 'fixed_next', 'fixed_opposite']),
              'online wins vs equal, heat, next, opposite',
              *(sum(r['online'] < r[k] for r in rows) for k in ['equal', 'heat', 'fixed_next', 'fixed_opposite']))


def observations(out, rows):
    assert len(rows) == 37632
    assert all(capacity.request(x['tenant'], x['frame'], x['mode']) ==
               (x['frame'], x['block'], x['state']) and x['gpu'] == x['tenant'] % x['gpus']
               for x in rows)
    print('misses by GPU count', Counter(r['gpus'] for r in rows if r['miss']))
    reported = capacity.heldout(rows)
    cross = []
    for fit, results in reported.items():
        for test, (pred, passed) in results['predict'].items():
            if fit == test:
                continue
            actual, observed_pass = results['observed'][test]
            cross.append(dict(fit=fit, test=test, predicted_ms=pred, pooled_observed_ms=actual,
                              absolute_relative_error_pct=round(100 * abs(pred / actual - 1), 2),
                              predicted_pass=passed, observed_pass=observed_pass))
    write_csv(out, 'cross_card.csv', cross)
    rounds = []
    for gpu, mode, hz, rep in sorted(set((r['gpus'], r['mode'], r['hz'], r['rep']) for r in rows)):
        selected = [r for r in rows if (r['gpus'], r['mode'], r['hz'], r['rep']) == (gpu, mode, hz, rep)]
        assert len({(r['tenant'], r['frame']) for r in selected}) == len(selected) == 8 * 224
        t = np.array([[(r['ready'] - r['due']) / 1e6 for r in selected if r['tenant'] == i]
                      for i in range(8)])
        p95, p99 = np.percentile(t, [95, 99], axis=1, method='inverted_cdf')
        late = (t > capacity.DEADLINE_MS).mean(axis=1)
        rounds.append(dict(gpus=gpu, mode=mode, hz=hz, rep=rep, requests=t.size,
                           misses=sum(r['miss'] for r in selected),
                           worst_p95=round(max(p95), 5), worst_p99=round(max(p99), 5),
                           passed=sum((p95 <= capacity.DEADLINE_MS) & (late <= .05))))
    write_csv(out, 'm00_rounds.csv', rounds)


def check_masks(out, render):
    """Check all four bytes against anchor truth, including all-background tiles."""
    rows = []
    for ds in ['R1', 'R2']:
        for tr in io.SCRIPTS:
            for w in [960, 1920]:
                anchor, mask, nx, ny = certificate.read_cert(render, ds, tr, w)
                _, _, tile, _, groups, dmin, dmax = io.read_tiles(render, ds, tr, w)
                assert tile == 32 and not mask[0].any()
                truth = io.load_rgba(render, ds, tr, w).view('<u4')[..., 0]
                frames = io.read_frames(render, ds, tr, w)
                active = (dmin != 0xffffffff)
                nonempty = active | active[anchor]
                changed = np.zeros((ny * 32, nx * 32), bool)
                def differences(i, j):
                    np.not_equal(truth[i], truth[j], out=changed[:truth.shape[1], :w])
                    return changed.reshape(ny, 32, nx, 32).any(axis=(1, 3))
                false = weak = weak_false = 0
                for f in range(1, 120):
                    assert 0 <= anchor[f] < f
                    false += (mask[f] & differences(f, anchor[f])).sum()
                    same = ((groups[f] == groups[f-1]).all(axis=-1)
                            & (dmin[f] == dmin[f-1]) & (dmax[f] == dmax[f-1]))
                    weak += same.sum()
                    weak_false += (same & differences(f, f - 1)).sum()
                moving = [i for i in range(1, 120)
                          if any(frames[i][k] != frames[i-1][k] for k in ('az', 'el', 'zoom'))]
                rows.append(dict(ds=ds, script=tr, width=w, trials=mask[1:].size,
                                 weak=weak, weak_false=weak_false, certified=mask.sum(), false=false,
                                 nonempty_trials=nonempty[1:].sum(), nonempty_certified=(mask & nonempty).sum(),
                                 moving_frames=len(moving), moving_certified=mask[moving].sum()))
    write_csv(out, 'tiles.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', type=Path, help='optional directory with retained RGBA, tiles and certs')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = capacity.load_rows(ROOT / 'data/m00')
    observations(args.out, records)
    scan_placements(args.out, capacity.calibrate(records))
    if args.render:
        check_masks(args.out, args.render)
