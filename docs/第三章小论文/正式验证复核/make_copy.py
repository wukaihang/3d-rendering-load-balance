"""Reconstruct the proposed edition in a fresh directory, without modifying its source."""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DOC = Path("docs/第三章小论文")
R = DOC / "修订复核"
F = DOC / "正式验证复核"


def check_files(base, manifest):
    for line in (HERE / manifest).read_text().splitlines():
        sha, name = line.split("  ", 1)
        p = base / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{manifest} differs at {name}")


def python(root, *args):
    subprocess.run([sys.executable, "-B", *args], check=True, cwd=root)


def make_copy(dst):
    source = PROJECT / DOC
    revised = "<!-- auto R3_CHOICES -->" in (source / "中文稿.md").read_text()
    if not revised:
        check_files(PROJECT, "原稿.sha256")
    if dst:
        dst = dst.resolve()
        if dst.is_relative_to(source.resolve()):
            raise ValueError("Use a new folder outside the source document tree")
        dst.mkdir(parents=True, exist_ok=False)
    else:
        dst = Path(tempfile.mkdtemp(prefix="chapter3-"))
    print("Working copy", dst, flush=True)
    shutil.copytree(source, dst / DOC, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dst / "src/reset").mkdir(parents=True, exist_ok=True)
    for name in ["major_publish.py", "major_paper.typ", "major_paper.css"]:
        shutil.copy2(PROJECT / "src/reset" / name, dst / "src/reset" / name)
    if not revised:
        cmd = ["git", "apply", "--no-index", "--whitespace=error"]
        path = HERE / "建议修改.patch"
        subprocess.run([*cmd, "--check", path], check=True, cwd=dst)
        subprocess.run([*cmd, path], check=True, cwd=dst)
    for path in (HERE / "figures").glob("r3_*.png"):
        shutil.copyfile(path, dst / DOC / "figures" / path.name)
    python(dst, "src/reset/major_publish.py", "--write-chapter", "--check")
    check_files(dst, "建议稿.sha256")
    for test in (
        R / "audit_compact.py",
        R / "paper_tables.py",
        R / "english_tables.py",
        F / "audit_tables.py",
        F / "results_tables.py",
    ):
        python(dst, test)
    print("Verified proposed edition in", dst / DOC)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="A new destination (default is a temporary folder)")
    make_copy(p.parse_args().out)
