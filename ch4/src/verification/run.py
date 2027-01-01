"""Run the four-worker pilot. The only output is a new, user-named directory."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE = ROOT / "ch3/results/validation/design/E5_REGIS.trace.csv"
FLAGS = ["-O3", "-std=c++17", "-arch=sm_89", "--fmad=false", "-Xcompiler=-ffp-contract=off",
         "-Isrc/renderer", "-Isrc/clipping", "-Isrc/reset"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("inputs", nargs=3, type=Path, metavar="cells.bin", help="REGIS, DGM, G0 in order")
    args = cli.parse_args()
    expected = (ROOT / "ch3/results/validation/freeze/models.sha256").read_text().splitlines()[:2]
    expected.append((ROOT / "ch3/data/GeoMol17/geometry.sha256").read_text().splitlines()[0])
    for path, digest in zip(args.inputs, expected, strict=True):
        if sha(path) != digest.split()[0]:
            raise ValueError(f"Geometry mismatch: {path}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "coexist"
        subprocess.run(["nvcc", *FLAGS, HERE / "coexist.cu", "-o", binary], cwd=ROOT, check=True)
        version = subprocess.check_output(["nvcc", "--version"], text=True)
        query = "index,name,memory.total,memory.used,utilization.gpu,driver_version"
        gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=" + query, "--format=csv"], text=True)
        info = [gpus, version, " ".join(FLAGS), *expected, f"{sha(TRACE)}  {TRACE.name}",
                f"{sha(HERE / 'coexist.cu')}  coexist.cu", f"{sha(Path(__file__))}  run.py"]
        (out / "environment.txt").write_text("\n".join(info) + "\n")
        workers = []
        try:
            for rank in range(4):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PARALLEL_LISTS="1")
                workers.append(subprocess.Popen(
                    [binary, str(rank), out / str(rank), *args.inputs, TRACE],
                    env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                ))
            for step in range(-2, 16):
                for worker in workers:
                    if worker.stdout.readline().strip() != str(step):
                        raise RuntimeError(f"worker failed before block {step}")
                t0 = time.monotonic_ns() + 200_000_000
                for worker in workers:
                    print(t0, file=worker.stdin, flush=True)
                print("Released block", step, flush=True)
            for worker in workers:
                if worker.wait() != 0:
                    raise RuntimeError("incomplete run")
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait()
    for rank in range(4):
        path = out / f"{rank}.frames.csv"
        path.with_suffix(".csv.gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))
        path.unlink()
    print("Completed", out)


if __name__ == "__main__":
    run()
