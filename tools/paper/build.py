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
    if any(
        out == ROOT or out.is_relative_to(ROOT / d)
        for d in ("paper", "results", "src", "docs", "data")
    ):
        raise ValueError("Choose a separate build directory")
    for font in ["sans.otf", "serif.otf"]:
        if not (fonts / font).is_file():
            raise FileNotFoundError(fonts / font)
    os.environ.setdefault("MPLBACKEND", "Agg")
    html = out / "exports"
    figures = out / "paper/figures"
    output = out / "paper/release"
    vector = out / "svg"
    for folder in (figures, output, out / "results"):
        folder.mkdir(parents=True, exist_ok=True)
    call(
        "analysis/baselines/major_figures.py",
        "--font",
        fonts / "sans.otf",
        "--out",
        figures,
    )
    call(
        "analysis/diagnostics/draw.py",
        "--font",
        fonts / "sans.otf",
        "--output",
        figures,
        "--vector",
        vector,
    )
    call(
        "analysis/validation/plot_results.py",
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
        "中文稿含补充材料.pdf": "paper-zh.pdf",
        "English-paper-and-guide.pdf": "paper-en.pdf",
        "调研与创新性评价.pdf": "innovation.pdf",
        "第三章.docx": "chapter3.docx",
        "第三章配套附录.docx": "appendix.docx",
        "中文稿.docx": "paper-zh.docx",
        "补充材料.docx": "supplement-zh.docx",
        "英文稿.docx": "paper-en.docx",
        "英文复核指南.docx": "guide-en.docx",
        "调研与创新性评价.docx": "innovation.docx",
    }.items():
        shutil.copyfile(html / source, output / target)
    call("analysis/validation/workbook.py", out / "results/results.xlsx")
    call("tools/check_release.py", "--root", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build"))
    parser.add_argument("--fonts", type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.fonts)
