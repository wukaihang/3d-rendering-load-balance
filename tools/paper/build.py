"""Rebuild the release from measurements, figures and Markdown, outside the source tree."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def call(program, *args):
    print(f"Running {program}", flush=True)
    subprocess.run([sys.executable, "-B", program, *args], cwd=ROOT, check=True)


def build(out, fonts):
    out = out.resolve()
    fonts = fonts.resolve()
    allowed = ROOT / "ch3" / "build"
    if out == ROOT or (
        any(out.is_relative_to(ROOT / d) for d in ("ch3", "ch4", "tools"))
        and not out.is_relative_to(allowed)
    ):
        raise ValueError("Choose a separate build directory")
    for font in ["sans.otf", "serif.otf"]:
        if not (fonts / font).is_file():
            raise FileNotFoundError(fonts / font)
    os.environ.setdefault("MPLBACKEND", "Agg")
    html = out / "exports"
    figures = out / "ch3/paper/figures"
    output = out / "ch3/paper/release"
    vector = out / "svg"
    for folder in (figures, output, out / "ch3/results"):
        folder.mkdir(parents=True, exist_ok=True)
    call(
        "ch3/analysis/baselines/major_figures.py",
        "--font",
        fonts / "sans.otf",
        "--out",
        figures,
    )
    call(
        "ch3/analysis/diagnostics/draw.py",
        "--font",
        fonts / "sans.otf",
        "--output",
        figures,
        "--vector",
        vector,
        "--language",
        "zh",
    )
    call(
        "ch3/analysis/validation/plot_results.py",
        "--font",
        fonts / "sans.otf",
        "--out",
        figures,
    )
    call(
        "tools/paper/publish.py",
        "--out",
        html,
        "--font-dir",
        fonts,
        "--vector",
        vector,
        "--figures",
        figures,
    )
    call("tools/paper/bind.py", html, html)
    for source, target in {
        "第三章含附录.pdf": "chapter3-with-appendix.pdf",
        "调研与创新性评价.pdf": "innovation.pdf",
        "第三章.docx": "chapter3.docx",
        "第三章配套附录.docx": "appendix.docx",
        "调研与创新性评价.docx": "innovation.docx",
    }.items():
        shutil.copyfile(html / source, output / target)
    call("ch3/analysis/validation/workbook.py", out / "ch3/results/results.xlsx")
    call("tools/check_release.py", "--root", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build"))
    parser.add_argument("--fonts", type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.fonts)
