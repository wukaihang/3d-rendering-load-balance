"""Download the original REGIS II model, export valid top cells and run the paired test."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
import urllib.request

import h5py
import numpy as np

from gpu_probe import ARCHIVE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / 'data/REGIS/REGIS.nc'
URL = 'https://www.dinodata.nl/opendap/REGIS/REGIS.nc'
SHA256 = 'cb768d6d6d8313052f661fa73e919440dec5e99c6220f29d12a3a5e2cd0792cd'


def verify(path):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != SHA256:
        raise ValueError(f'Check REGIS version before re-running, got {digest}')


def get_file():
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    if not MODEL.exists():
        part = MODEL.with_suffix('.nc.part')
        with urllib.request.urlopen(URL, timeout=180) as src, part.open('xb') as f:
            shutil.copyfileobj(src, f)
        verify(part)
        part.rename(MODEL)
    verify(MODEL)


def export(out):
    # Keep one top per mapped unit. Use a quad iff all four native samples exist.
    # Row bins permit spatial partitioning without reordering cells between arms.
    rows = [[] for _ in range(3250)]
    with h5py.File(MODEL) as model, (out/'layers.csv').open('w') as f:
        assert model['top'].shape == (132, 3250, 2800)
        assert np.array_equal(model['x'][:], 100*np.arange(2800))
        assert np.array_equal(model['y'][:], 300000+100*np.arange(3250))
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['group', 'layer', 'samples', 'quads', 'min_z_m', 'max_z_m'])
        for layer in range(132):
            z = model['top'][layer]
            valid = np.isfinite(z) & (z != -9999)
            assert np.all((z[valid] > -1400) & (z[valid] < 400))
            mask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
            y, x = np.nonzero(mask)
            cells = np.empty((len(x), 5), dtype='<f4')
            cells.view('<u4')[:, 0] = (layer * 3250 + y) * 2800 + x
            for i, (dx, dy) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)], 1):
                cells[:, i] = z[y + dy, x + dx]
            ends = np.cumsum(mask.sum(axis=1))
            for j in np.flatnonzero(mask.any(axis=1)):
                rows[j].append(cells[ends[j-1] if j else 0:ends[j]])
            value = model['layer'][layer]
            label = (value if isinstance(value, bytes) else value.tobytes()).decode().strip('\x00 ')
            writer.writerow([layer+1, label, valid.sum(), len(x),
                             z[valid].min() if valid.any() else '', z[valid].max() if valid.any() else ''])
    with (out / 'cells.bin').open('wb') as stream:
        for row in rows:
            if row:
                np.concatenate(row).tofile(stream)
    print('Triangles', (out/'cells.bin').stat().st_size // 10, flush=True)


def build(out, cull=False):
    # Use the same nonempty tile packets and pinned host transfer as W6.
    old = subprocess.check_output(['git', 'show', f'{ARCHIVE}:deploy/rtx4090/cache.cu'],
                                  cwd=ROOT, text=True)
    packet = old[old.index('struct Packet'):old.index('BOTH inline void summarize')]
    pack = old[old.index('__global__ void packKernel'):old.index('#endif\n\nstruct Cache')]
    (out / 'pack.cuh').write_text(packet + pack)
    subprocess.run(['nvcc', '-O3', '-arch=sm_89', '-std=c++17', '--fmad=false',
                    *(['-DREGIS_CULL'] if cull else []),
                    '-I', ROOT / 'src/renderer', '-I', out, HERE / 'regis.cu',
                    '-o', out / 'regis'], check=True)


def measure(out):
    cmd = [out / 'regis', out / 'cells.bin', ROOT/'data/交互状态序列.csv']
    with (out/'regis_frames.csv').open('w') as log:
        subprocess.run(cmd, stdout=log, check=True)
    with (out/'regis_frames.csv').open('rb') as src, gzip.open(out/'regis_frames.csv.gz', 'wb') as dst:
        shutil.copyfileobj(src, dst)
    with (out/'regis_frames.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (out/'regis_rounds.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['trace','zoom','round','method','p95_ms','total_ms','remote_B','wrong_pixels'])
        for tr, z, rep, method in dict.fromkeys((r['trace'],r['zoom'],r['round'],r['method']) for r in rows):
            a = [r for r in rows if (r['trace'],r['zoom'],r['round'],r['method']) == (tr,z,rep,method)]
            assert [int(r['frame']) for r in a] == list(range(120))
            times = [float(r['ms']) for r in a]
            w.writerow([tr,z,rep,method,round(np.percentile(times,95,method='inverted_cdf'),6) if rep!='0' else 'NA',
                        round(sum(times),6) if rep!='0' else 'NA',sum(int(r['remote_B']) for r in a),
                        sum(int(r['wrong_pixels']) for r in a) if a[0]['wrong_pixels']!='NA' else 'NA'])


def cull_test(out):
    test = out / 'culled'
    test.mkdir(exist_ok=True)
    if not (test / 'cells.bin').exists():
        (test / 'cells.bin').symlink_to(out / 'cells.bin')
    build(test, cull=True)
    measure(test)


def scale_test(out):
    """Keep the original grid, camera, scale and mapped visibility groups fixed.

    Vary only the number of source layer entries included, in file order.
    """
    cells = np.memmap(out / 'cells.bin', dtype='<u4', mode='r').reshape(-1, 5)
    for layers in (8, 32, 64):
        test = out / f'first{layers}'
        test.mkdir(exist_ok=True)
        shutil.copy2(out / 'regis', test / 'regis')
        with (test / 'cells.bin').open('wb') as stream:
            for block in np.array_split(cells, 50):
                block[block[:, 0] < layers * 2800 * 3250].tofile(stream)
        measure(test)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--stage', choices=['all', 'export', 'build', 'measure', 'scales', 'cull'], default='all')
    args = ap.parse_args()
    directory = args.out.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    if args.stage in ('all','export'):
        get_file()
        export(directory)
    if args.stage in ('all','build'):
        build(directory)
    if args.stage in ('all','measure'):
        measure(directory)
    if args.stage in ('all','scales'):
        scale_test(directory)
    if args.stage in ('all','cull'):
        cull_test(directory)
