"""Fresh four-GPU hot-resident test, with predictions frozen before execution.

Requires four idle 4090s, CUDA, and 56 GiB of free RAM plus runtime overhead.
No modification to the archived GPU kernel or the TCP send/serve/receive loop.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np

from audit import ROOT, capacity, write_csv
from gpu_probe import ARCHIVE

SIZES = list(range(8, 17))
FIELDS = 'mode hz gpus rep tenant frame gpu block state due sent arrived start loaded gpu_ms ready received miss'.split()


def forecast(out):
    cal = capacity.calibrate(capacity.load_rows(ROOT / 'data/m00'))
    preds = []
    for n in SIZES:
        pred = capacity.capacity(cal, n, 60, 4, 'hot')
        preds.append(dict(tenants=n, predicted_pass=pred['pass_tenants'],
                          predicted_worst_p95_ms=round(pred['worst_p95_ms'], 5)))
    write_csv(out, 'forecast.csv', preds)


def load_backend(out):
    for name in ['blocks.cu', 'replay.py']:
        source = subprocess.check_output(['git', 'show', f'{ARCHIVE}:deploy/rtx4090/cloud/{name}'])
        (out / name).write_bytes(source)
    subprocess.run(['nvcc', '-O3', '-std=c++17', '-arch=sm_89', '--fmad=false', '-Xcompiler', '-fPIC',
                    '-shared', '-I', ROOT / 'src/renderer', out / 'blocks.cu', '-o', out / 'blocks.so'],
                   check=True)
    spec = importlib.util.spec_from_file_location('replay', out / 'replay.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    forecast(out)
    m = load_backend(out)
    lib = m.api(out / 'blocks.so')
    lib.build()

    class HotWorker(m.Worker):
        def __init__(self, gpu):
            # One block per tenant. Do not initialize the unused wide trace,
            # whose project numbering is only defined for eight tenants.
            self.lib, self.gpu = lib, gpu
            self.tenants = list(range(gpu, m.TENANTS, 4))
            self.owned = [m.request(t, 0, 'hot')[1] for t in self.tenants]
            self.slots = len(self.owned)
            lib.setup(gpu, self.slots)
            self.available = m.queue.Queue()
            for i in range(3):
                self.available.put(i)

    rng = np.random.default_rng(7016)
    with ThreadPoolExecutor(4) as pool:
        for rep in [1, 2, 3]:
            for n in rng.permutation(SIZES).tolist():
                m.TENANTS = n
                print('tenants', n, flush=True)
                workers = [HotWorker(g) for g in range(4)]
                try:
                    list(pool.map(HotWorker.reset, workers))
                    with (out / f'hot_{n}_{rep}.csv').open('x') as raw:
                        writer = csv.DictWriter(raw, fieldnames=FIELDS, lineterminator='\n')
                        writer.writeheader()
                        m.replay(workers, 'hot', 60, rep, writer)
                finally:
                    for w in workers:
                        lib.release(w.gpu)
    summarize(out)


def summarize(out):
    summary = []
    with gzip.open(out / 'hot_requests.csv.gz', 'wt') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['tenants', *FIELDS])
        for n in SIZES:
            for rep in [1, 2, 3]:
                with (out / f'hot_{n}_{rep}.csv').open() as raw:
                    rows = list(csv.DictReader(raw))
                assert len(rows) == n * 224
                lat = np.zeros((n, 224))
                for i, row in enumerate(rows):
                    t, frame = divmod(i, 224)
                    assert (t, frame, t % 4, *capacity.request(t, frame, 'hot')[1:]) == tuple(
                        int(row[k]) for k in ('tenant', 'frame', 'gpu', 'block', 'state'))
                    assert row['miss'] == '0'
                    assert int(row['due']) <= int(row['ready']) <= int(row['received'])
                    lat[t, frame] = (int(row['ready']) - int(row['due'])) / 1e6
                    writer.writerow([n, *(row[k] for k in FIELDS)])
                p95, p99 = np.percentile(lat, [95, 99], axis=1)
                late = (lat > capacity.DEADLINE_MS).mean(axis=1)
                passed = (p95 <= capacity.DEADLINE_MS) & (late <= .05)
                summary.append(dict(tenants=n, rep=rep, requests=len(rows),
                                    worst_p95_ms=round(max(p95), 5), worst_p99_ms=round(max(p99), 5),
                                    worst_late_fraction=round(max(late), 5), passed=passed.sum()))
    write_csv(out, 'hot_rounds.csv', summary)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
