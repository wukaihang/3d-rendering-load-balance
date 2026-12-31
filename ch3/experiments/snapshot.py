"""Verify the stored campaign and the relocated research code without Git or CUDA."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import hashlib
import tarfile
from sources import ORIGINAL, PUBLISHED, read_sources

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = R("results/validation")
INDEX_SHA256 = "6dc4006bda857a22f187e8c77dda2b439dd17ac16b0d9f824cfe9aa788a8de30"


def require(ok, label):
    if not ok:
        raise ValueError(f"Archive verification failed: {label}")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def entries(file):
    values = {}
    for line in file.read_text().splitlines():
        digest, raw = line.split("  ", 1)
        name = Path(raw)
        require(
            len(digest) == 64
            and not name.is_absolute()
            and ".." not in name.parts
            and name.parts
            and name not in values,
            (file, raw),
        )
        values[name] = digest
    require(values, file)
    return values


def archive(folder, name="sources"):
    """Read regular members only, against the independently sealed member list."""
    expected = entries(folder / f"{name}.sha256")
    found = {}
    with tarfile.open(folder / f"{name}.tar.gz", "r:gz") as tar:
        for member in tar:
            key = Path(member.name)
            require(member.isfile() and key in expected and key not in found, key)
            data = tar.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == expected[key], key)
            found[key] = data
    require(found.keys() == expected.keys(), folder)
    return found


def baseline(original):
    """The hashes embedded in historical archives use their original relative names."""
    original = Path(original)
    require(
        original.parts[:2] in {("results", "major"), ("results", "revision")}, original
    )
    return R("results/baselines") / original.relative_to("results")


def source_map():
    """Only runnable code and inputs are mirrored. The tar preserves the entire build context."""
    mapping = {
        R("experiments/cag_checks.sh"): "scripts/cag_checks.sh",
        R("experiments/environment.sh"): "scripts/reset_env.sh",
        R("experiments/plan_inputs.py"): "docs/第三章小论文/预审/实验设计/plan_inputs.py",
        R("data/GeoMol17/留出窗口预检.csv"): "docs/第三章小论文/预审/留出窗口预检.csv",
        R("data/GeoMol17/sources.csv"): "data/GeoMol17/sources.csv",
        R("data/GeoMol17/geometry.sha256"): "data/GeoMol17/geometry.sha256",
        R("results/baselines/major/m4/models.sha256"): "results/major/m4/models.sha256",
        R("src/datasets/major_geomol.py"): "src/reset/major_geomol.py",
        R("src/datasets/regis.py"): "src/reset/regis.py",
        R("requirements.txt"): "requirements-major.txt",
    }
    for directory in ("clipping", "renderer"):
        for f in (R("src") / directory).iterdir():
            if f.suffix not in {".py", ".cu", ".cuh", ".hpp"}:
                continue
            original = (
                "renderer"
                if f.name in {"certificate.hpp", "geometry.hpp", "transfer.cuh"}
                else "reset"
            )
            mapping[f] = f"src/{original}/{f.name}"
    return mapping


def verify_campaign():
    """Verify all 13 units recursively, including the absence of stray runs."""
    index = CAMPAIGN / "SHA256SUMS"
    require(sha(index) == INDEX_SHA256, index)
    roots = entries(index)
    require(len(roots) == 13, index)
    known = {index}

    def visit(folder, members):
        for rel, expected in members.items():
            f = folder / rel
            require(not f.is_symlink() and f.resolve().is_relative_to(CAMPAIGN), f)
            if f.name == ORIGINAL and f.parent.name in {"freeze", "checks"}:
                read_sources(f.parent, expected)
                f = f.with_name(PUBLISHED)
            else:
                require(sha(f) == expected, f)
            known.add(f)
            if f.name == "checksums.sha256":
                visit(f.parent, entries(f))

    visit(CAMPAIGN, roots)
    disk = {p for p in CAMPAIGN.rglob("*") if p.is_file() or p.is_symlink()}
    require(disk == known, sorted(disk ^ known)[:5])
    freeze = CAMPAIGN / "freeze"
    mirror = read_sources(freeze, entries(freeze / "checksums.sha256")[Path(ORIGINAL)])
    archive(freeze, "binaries")
    archive(CAMPAIGN / "pilot")
    for live, original in source_map().items():
        require(Path(live).read_bytes() == mirror[original], live)
    for name, digest in entries(CAMPAIGN / "design/source_inputs.sha256").items():
        require(sha(baseline(name)) == digest, name)
    print(
        f"{len(known) - 1} records in {len(roots)} sealed units, {len(mirror)} published source entries and live implementation verified"
    )
    return {CAMPAIGN / p: checksum for p, checksum in roots.items()}


if __name__ == "__main__":
    verify_campaign()
