"""Package a clean chapter-only source tree and separate, portable manuscript files."""

import argparse
import hashlib
from pathlib import Path
import posixpath
import re
import zipfile
from major_publish import DOC, MANUSCRIPTS, verify_text, no_relative_links
from major_archive import sha


def files():
    # Do not include external model binaries, other chapters, Git or private working files.
    include = [
        "requirements-major*.txt",
        "requirements.txt",
        "scripts/major*.sh",
        "scripts/revision*.sh",
        "scripts/coord.sh",
        "scripts/reset_env.sh",
        "src/renderer/*.cuh",
        "src/renderer/*.hpp",
        "src/reset/major*",
        "src/reset/revision*",
        "src/reset/coord*",
        "src/reset/whole.*",
        "src/reset/pack.cuh",
        "src/reset/incremental.cuh",
        "src/reset/affected.cuh",
        "src/reset/regis.py",
        "data/REGIS/layers.csv",
        "data/GeoMol17/*.csv",
        "data/GeoMol17/*.md",
        "data/GeoMol17/*.sha256",
        str(DOC / "*.md"),
        str(DOC / "figures/*.png"),
        "results/major/**/*",
        "results/revision/**/*",
        "results/coord/**/*",
    ]
    paths = {}
    for pattern in include:
        for p in Path(".").glob(pattern):
            if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts:
                assert not p.is_symlink() and p.suffix not in (".nc", ".bin", ".tif", ".pyc")
                paths[p.as_posix()] = p
    paths["README.md"] = Path("src/reset/major_package.md.in")
    return paths


def references(paths):
    count = 0
    for name, path in paths.items():
        if not name.endswith(".md"):
            continue
        for ref in re.findall(r"\]\(([^)\n]+)\)", path.read_text()):
            if ref.startswith(("https://", "http://", "#")):
                continue
            ref = ref.split("#")[0]
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), ref))
            assert target in paths or any(s.startswith(target + "/") for s in paths), (name, target)
            count += 1
    print(count, "local links resolve in package")


def package(paths, target):
    sums = "".join(f"{sha(p)}  {s}\n" for s, p in sorted(paths.items())).encode()

    def add(f, name, data):
        info = zipfile.ZipInfo(name, date_time=(2026, 12, 27, 0, 0, 0))
        info.create_system = 3
        info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
        f.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    with zipfile.ZipFile(target, "x") as f:
        add(f, "SHA256SUMS", sums)
        for name, p in sorted(paths.items()):
            add(f, name, p.read_bytes())
    with zipfile.ZipFile(target) as f:
        assert len(f.infolist()) == len(paths) + 1
        for line in f.read("SHA256SUMS").decode().splitlines():
            value, member = line.split("  ", 1)
            assert hashlib.sha256(f.read(member)).hexdigest() == value, member
    print(target, len(paths), "files", sha(target))


def main(exports, out):
    if not __debug__:
        raise SystemExit("run Python without -O")
    verify_text()
    docs = {name + ext: exports / (name + ext) for name in MANUSCRIPTS for ext in (".docx", ".pdf", ".html")}
    assert all(f.stat().st_size > 1000 for f in docs.values())
    src = files()
    references(src)
    out.mkdir(parents=True, exist_ok=True)
    # Add portable Markdown next to the typeset copies. Only the reproducibility
    # archive retains the original relative links and editable table markers.
    portable = out / "Markdown"
    portable.mkdir(exist_ok=False)
    for name in MANUSCRIPTS:
        path = portable / (name + ".md")
        text = no_relative_links((DOC / path.name).read_text())
        path.write_text(re.sub(r"<!-- (?:auto|end) \w+ -->\n\n?", "", text))
        docs["Markdown/" + path.name] = path
    figures = portable / "figures"
    figures.mkdir()
    for p in sorted((DOC / "figures").glob("*.png")):
        copy = figures / p.name
        copy.write_bytes(p.read_bytes())
        docs["Markdown/figures/" + p.name] = copy
    references(docs)
    jobs = {"manuscripts.zip": docs, "reproduction.zip": src}
    for name, paths in jobs.items():
        package(paths, out / name)
    with (out / "SHA256SUMS").open("x") as s:
        for name in jobs:
            print(sha(out / name) + "  " + name, file=s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.exports, args.out)
