"""Standard-library checks for the paper tree, references and tracked release files."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import csv
import hashlib
import re
from urllib.parse import unquote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = R("paper")
TABLES = R("results/tables")


def markdown():
    files = [ROOT.parent / "README.md", ROOT / "README.md"]
    files.extend(f for f in ROOT.rglob("*.md") if ".venv" not in f.parts)
    images = set()
    links = 0
    for p in files:
        text = p.read_text()
        assert text.count("```") % 2 == 0, p
        for match in re.finditer(r"(!?)\[[^\]\n]*\]\(([^)\n]+)\)", text):
            path = unquote(match[2].split("#")[0])
            if not path or path.startswith(("https://", "http://", "mailto:")):
                continue
            target = (p.parent / path).resolve()
            assert target.is_relative_to(ROOT.parent) and target.exists(), (p, path)
            if match[1] and p.is_relative_to(PAPER):
                images.add(target)
            links += 1
    assert len(images) == 17 and images == set((PAPER / "figures").rglob("*.png"))
    print(
        f"{links} local links, {len(files)} Markdown files and {len(images)} thesis figures verified"
    )


def references():
    bib = (PAPER / "references.bib").read_text()
    keys = re.findall(r"^@\w+\{(.*?),", bib, re.M)
    with (R("docs/literature/文献编号对照.csv")).open(encoding="utf-8-sig") as file:
        mapping = list(csv.DictReader(file))
    assert len(set(keys)) == 41 and keys == [r["BibTeX键"] for r in mapping]
    numbers = [str(n) for n in range(1, 42)]
    assert [r["编号"] for r in mapping] == numbers
    text = (PAPER / "第三章.md").read_text()
    assert re.findall(r"^\[(\d+)\] ", text, re.M) == numbers
    print("41 references in the thesis chapter and the bibliography agree")


def measurements():
    for key, n in {"validation": 50, "diagnostics": 31}.items():
        assert len(list((TABLES / key).glob("*.csv"))) == n
    for name in ("forecast", "predictions", "same_path", "training", "residual15"):
        src = R("results/validation/prediction") / f"{name}.csv"
        assert (
            src.read_bytes() == (TABLES / f"validation/locked_{name}.csv").read_bytes()
        )
    with (TABLES / "diagnostics/sources.csv").open() as file:
        for record in csv.DictReader(file):
            path = ROOT / record["record"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], (
                path
            )
    with (R("results/baselines/major/manifest.csv")).open() as file:
        for row in csv.DictReader(file):
            for field in ("record", "sources", "snapshot", "envelope", "model_hashes"):
                if row[field]:
                    assert (ROOT / row[field]).is_file(), (row["batch"], row[field])
    print("Derived datasets, prediction copies and published evidence paths verified")


def artifacts():
    paths = {
        R("results/results.xlsx"),
        *(PAPER / "release").glob("*.docx"),
        *(PAPER / "release").glob("*.pdf"),
    }
    assert len(paths) == 6
    for target in paths:
        if target.suffix == ".pdf":
            assert target.read_bytes().startswith(b"%PDF-"), target
        else:
            with ZipFile(target) as z:
                assert z.testzip() is None, target
                assert not any(name.endswith("vbaProject.bin") for name in z.namelist())
    saved = set()
    for line in (PAPER / "release/SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        item = (ROOT / name) if (ROOT / name).exists() else (ROOT.parent / name)
        assert item in paths and item not in saved, item
        assert hashlib.sha256(item.read_bytes()).hexdigest() == value, item
        saved.add(item)
    assert paths == saved
    print("All 6 release artifacts verified")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    markdown()
    references()
    measurements()
    artifacts()
