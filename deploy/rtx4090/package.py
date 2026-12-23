"""Create a self-contained, whitelist-only SSH kit. Uses Python 3.9+ on the packing machine."""
import argparse
from pathlib import Path
import os
import hashlib
import re
import tarfile
import tempfile
from prepare import prepare, digest, SOURCES

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = PROJECT / 'outputs' / 'rtx4090-pilot'
MATRIX = PROJECT / 'outputs' / 'geo-matrix-20261222'
FILES = ('run.sh', 'probe.cu', 'render.cu', 'geometry.hpp', 'transfer.cuh',
         'partition.py', 'prepare.py', 'report.py', 'Dockerfile', 'README.md',
         'partitions/R1.part', 'partitions/R2.part', 'cpu_checks.csv',
         'cache.cu','switch.cu','feedback.cu','policy.py','research.sh','verify_v3.py',
         'batch.py','tree.py','separate.py','summarize.py','v3_cpu_checks.csv',
         'cloud/run.sh', 'cloud/blocks.cu', 'cloud/replay.py', 'cloud/audit.py')

def main():
    args = argparse.ArgumentParser()
    args.add_argument('--r1-zip', type=Path, help='previously downloaded official R1 archive')
    opt = args.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / 'geo-rtx4090.tar.gz'
    paths = {f: HERE/f for f in FILES}
    paths['trace.csv'] = MATRIX/'交互状态序列.csv'
    paths['object_keys.csv'] = MATRIX/'真实模型分组清单.csv'
    paths['baselines.md'] = PROJECT/'refine-logs'/'RECENT_BASELINES.md'
    paths['protocol.md'] = PROJECT/'refine-logs'/'EXPERIMENT_PLAN.md'
    paths['tracker.md'] = PROJECT/'refine-logs'/'EXPERIMENT_TRACKER.md'
    paths['theory.md'] = PROJECT/'四卡地质渲染创新点建议.md'
    paths['runs.csv'] = MATRIX/'GPU回放清单.csv'
    paths['matrix.xlsx'] = MATRIX/'四卡地质渲染实验矩阵.xlsx'
    paths['review.md'] = PROJECT/'文献综述/地质三角网交互渲染文献综述.md'
    paths['audit.md'] = PROJECT/'地质渲染审稿复核.md'
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        # Map project-relative links to the portable names on the server.
        for alias,src in list(paths.items()):
            if not alias.endswith('.md'):
                continue
            doc = src.read_text(encoding='utf-8')
            for dest,original in paths.items():
                target = os.path.relpath(original,src.parent)
                doc = doc.replace(']('+target+')',']('+dest+')')
            # Experiment results stay in the repository, outside the portable kit.
            if alias == 'tracker.md':
                doc = re.sub(r'\[([^\]]+)\]\(\.\./(outputs/rtx4090-[^)]+)\)',
                             r'\1（仓库 `\2`）', doc)
                doc = doc.replace('在仓库根目录运行 `python3 deploy/rtx4090/verify_v3.py`',
                                  '在解压目录运行 `python3 verify_v3.py`')
            (work/alias).write_text(doc,encoding='utf-8')
        for k in paths:
            if k.endswith('.md'): paths[k]=work/k
        archive = opt.r1_zip
        if archive is None:
            prepare('R1',None,work)
            archive=work/'R1'/'source.zip'
        if digest(archive) != SOURCES['R1'][1]:
            raise SystemExit('R1 ZIP failed verification')
        paths['data/R1/source.zip'] = archive
        sums=work/'SHA256SUMS'
        sums.write_text(''.join(f'{digest(p)}  {k}\n' for k,p in paths.items()))
        paths['SHA256SUMS']=sums
        with tarfile.open(file,'w:gz') as f:
            for k,p in paths.items():
                if p.is_symlink() or not p.is_file():
                    raise RuntimeError(f'not a regular file: {p}')
                info=f.gettarinfo(str(p),'geo-rtx4090/'+k)
                info.uid=info.gid=0
                info.uname=info.gname=''
                with p.open('rb') as src:
                    f.addfile(info,src)
    print(file, digest(file))

if __name__ == '__main__':
    main()
