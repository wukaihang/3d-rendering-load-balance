"""Recheck W6 on four 4090s, with the current C1 and the archived sparse compositor.

Run from repository root. Read only the original files. Keep generated CUDA,
binaries and per-frame logs in an output directory supplied by the caller.
"""
import csv
import gzip
import os
from pathlib import Path
import subprocess
import sys

ARCHIVE = '9168e15045a291fb755ce8d509f41046e68e0beb'
METHODS = ['H1', 'Cfast', 'C1', 'single']


def pack_logs(out):
    """Keep the per-frame timings and correctness fields for later audits."""
    with gzip.open(out / 'gpu_frames.csv.gz', 'wt') as stream:
        writer = None
        files = sorted(out.glob('R[12]_[0-5]_*.csv'))
        assert len(files) == 46
        for path in files:
            ds, rep, method = path.stem.split('_')
            with path.open() as f:
                reader = csv.DictReader(f)
                if writer is None:
                    fields = ['round', *reader.fieldnames, 'gpus', 'bands', 'planned_remote_bytes']
                    assert 'method' in fields
                    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
                    writer.writeheader()
                for row in reader:
                    assert row['dataset'] == ds and row.get('method', method) == method
                    writer.writerow(dict(row, round=rep, method=method))


def build(out):
    def archived(name):
        return subprocess.check_output(['git', 'show', f'{ARCHIVE}:deploy/rtx4090/{name}'])

    src = Path('src/renderer')
    for name in ['render.cu', 'geometry.hpp', 'transfer.cuh']:
        assert archived(name) == (src / name).read_bytes(), name

    old = archived('cache.cu').decode()
    # Keep the original packet layout, winner-only construction, transport,
    # full draw, reset policy, validation and timers. Use the HEAD certificate.
    # The conservative Cfast arm needs extra guards against adding geometry.
    adapter = old[:old.index('struct Record')] + """
#include "certificate.hpp"
using Record = CertRecord;
static bool valid(const Record& r, Camera base, Camera c, bool exact) {
    if (!exact) {
        if (c.d > base.d) return false;
        for (int g : base.hidden) if (g && !hidesCert(c, g)) return false;
    }
    return validCert(r, c, exact);
}
"""
    adapter += old[old.index('struct Packet'):old.index('BOTH inline void summarize')]
    adapter += old[old.index('static int tileOf'):old.index('__global__ void certificateKernel')]
    adapter += old[old.index('__global__ void packKernel'):]
    adapter = adapter.replace('sameView(', 'sameViewCert(').replace('summarize(', 'summarizeCert(')
    (out / 'cache.cu').write_text(adapter)
    flags = ['nvcc', '-O3', '-arch=sm_89', '-std=c++17', '--fmad=false', '-I', src]
    for name, file in [('cache', out / 'cache.cu'), ('single', src / 'render.cu')]:
        subprocess.run([*flags, file, '-o', out / name], check=True)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    build(out)
    with (out / 'gpu_rounds.csv').open('w', newline='') as summary:
        table = csv.writer(summary, lineterminator='\n')
        table.writerow(['dataset', 'round', 'method', 'frames', 'p95_ms', 'total_ms',
                        'remote_B', 'root_metadata_B', 'rebuilds', 'reuse', 'wrong_pixels',
                        'false_accept', 'false_reject'])
        for ds in ['R1', 'R2']:
            checks = {}
            for rep in range(6):
                mode = 'check' if rep == 0 else 'time'
                shift = (rep - 1) % len(METHODS)
                order = METHODS[:-1] if rep == 0 else METHODS[shift:] + METHODS[:shift]
                for method in order:
                    tag = f'{ds}_{rep}_{method}'
                    print(tag, flush=True)
                    common = ['data', ds, 'data/交互状态序列.csv', 'W6', '600', '1920', '1080']
                    if method == 'single':
                        cmd = [out / 'single', *common, '1', '1', '-']
                    else:
                        cmd = [out / 'cache', *common, '-', method]
                    path = out / (tag + '.csv')
                    with path.open('w') as stream:
                        subprocess.run([*cmd, mode, out / 'preview', 'host'], stdout=stream,
                                       env=dict(os.environ, ZOOM='1'), check=True)
                    with path.open() as stream:
                        rows = list(csv.DictReader(stream))
                    assert [int(r['frame']) for r in rows] == list(range(600))
                    if method != 'single':
                        fields = ['anchor', 'reused', 'packets', 'payload_B', 'control_B']
                        stats = [tuple(r[k] for k in fields) for r in rows]
                        if rep == 0:
                            checks[method] = stats
                        assert checks[method] == stats
                    def count(k):
                        return sum(int(r[k]) for r in rows if r.get(k, 'NA') != 'NA')
                    times = sorted(float(r['draw_to_ready_ms']) for r in rows)
                    errors = [count('wrong_pixels')] if not rep else ['NA']
                    errors += ([count('false_accept'), count('false_reject')]
                               if not rep and method != 'H1' else ['NA', 'NA'])
                    table.writerow([ds, rep, method, len(rows), times[569] if rep else 'NA',
                                    round(sum(times), 5) if rep else 'NA',
                                    count('payload_B') + count('control_B'), count('root_metadata_B'),
                                    count('anchor'), count('reused'), *errors])
                    summary.flush()


if __name__ == '__main__':
    directory = Path(sys.argv[1]).resolve()
    run(directory)
    pack_logs(directory)
