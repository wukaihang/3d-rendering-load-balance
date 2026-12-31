"""Verify experiment envelopes and export a frozen source tree without using Git."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, csv, hashlib, io, shlex, sys, zipfile
from _root import R
from major_freeze import verify as historical

sys.path.insert(0, str(R("experiments")))
from sources import ORIGINAL, PUBLISHED, read_sources, prepare_nested

BASE = Path(R("results/baselines/major"))
OLD = Path(R("results/baselines/revision"))
ARCHIVES = {
    "revision": "historical/revision",
    "parallel": "historical/parallel",
    "m4": "M4 controls",
    "direct": "M4 non-delta",
    "m2": "M2 sorted lists",
    "m5": "M5 holdout",
    "transfer": "M5 transfer",
    "m6": "M6 resolution",
    "m7": "M7 boundary",
    "near": "M7 nonempty",
    "m8": "M8 stable IDs",
    "sens": "sensitivity",
    "arch": "M3 partition",
    "top": "M2 bounded",
    "policy": "M5 causal policy",
    "isolate": "M8 exposure order",
    "bounds": "M2 height and compaction",
    "geo": "M8 GeoMol17",
    "height": "M2 sorted list height bound",
    "unseen": "M5 extended holdout",
    "normals": "M5 matched projections",
    "query": "M2/M6 cache factorial",
    "query4k": "M6 UHD cache factorial",
    "geoseq": "M8 six-trace timing replication",
    "georepeat": "M8 timing replication",
    "geoquery": "M2/M8 cross-region cache factorial",
    "equality": "M7 synthetic equivalence",
    "reset": "M7/M10 warm-up synchronization regression",
}
PAPER = {
    "revision": "1b,4b,5a,7b,8; supplement B",
    "parallel": "5b; supplement D2",
    "m4": "1,4c; supplement C,J1",
    "direct": "4d; supplement J2",
    "m2": "5c,5d,6a,6b; supplement D1",
    "m5": "6a,6b",
    "transfer": "RQ4 transfer",
    "m6": "6c; supplement F1",
    "m7": "D, RQ1",
    "near": "D, RQ1",
    "m8": "RQ5; supplement G",
    "sens": "RQ2; supplement E",
    "arch": "7a; supplement H",
    "top": "RQ4; supplement I",
    "policy": "RQ4; supplement K",
    "isolate": "RQ3; supplement L",
    "bounds": "RQ4; supplement M",
    "geo": "RQ3/RQ4; supplement N",
    "height": "RQ4, Fig.7; supplement O1",
    "unseen": "RQ4; supplement O",
    "normals": "RQ4; supplement P",
    "query": "RQ4; supplement Q",
    "query4k": "RQ4; supplement Q",
    "geoseq": "RQ4; supplement Q3,Q4",
    "georepeat": "RQ4; supplement Q3",
    "geoquery": "RQ4; supplement Q",
    "equality": "RQ1; supplement R",
    "reset": "RQ1; supplement S",
}

LEGACY = {
    "regis": "4b,8; supplement B",
    "dgm": "4b,8; supplement B",
    "balance": "1b; RQ2",
    "dwell": "5a; RQ4",
    "row": "7b, Fig.8; RQ5",
    "layer": "Fig.8; RQ5",
    "one": "7b",
    "two": "7b",
    "parallel/parallel": "5b; supplement D2",
}


def location(batch, f):
    if batch == "m4":
        return (
            "1 independent control; supplement C"
            if f.name.startswith("control_")
            else "4c; supplement J1"
        )
    if batch == "geo":
        return (
            "RQ3; supplement N1"
            if f.name.startswith("fresh.")
            else "RQ4; supplement N2"
        )
    if batch == "m6" and f.name.startswith("hd."):
        return "RQ4; supplement F1"
    return PAPER[batch]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(file):
    rows = {}
    for line in file.read_text().splitlines():
        checksum, path = line.split(maxsplit=1)
        path = str(Path(path))
        assert path not in rows and len(checksum) == 64
        rows[path] = checksum
    return rows


def source_files(directory):
    hashes = records(directory / "checksums.sha256")
    assert sha(directory / "sources.sha256") == hashes["sources.sha256"]
    return read_sources(directory, hashes[ORIGINAL])


def verify(batch, dest=None):
    if batch not in ARCHIVES:
        raise ValueError(batch)
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
    if batch in ["parallel", "revision"]:
        historical()
        with zipfile.ZipFile(BASE / "history" / (batch + ".zip")) as z:
            contents = {p: z.read(p) for p in z.namelist()}
    else:
        directory = BASE / batch
        envelope = records(directory / "checksums.sha256")
        local = {p.name for p in directory.iterdir() if p.is_file()} - {
            "checksums.sha256"
        }
        local.remove(PUBLISHED)
        local.add(ORIGINAL)
        assert set(envelope) == local, (
            batch,
            local - set(envelope),
            set(envelope) - local,
        )
        for p, value in envelope.items():
            if p != ORIGINAL:
                assert sha(directory / p) == value, (batch, p)
        manifest = records(directory / "sources.sha256")
        contents = source_files(directory)
        programs = shlex.split((directory / "command.txt").read_text())
        assert (
            programs[0] == "bash"
            and programs[1] in contents
            and programs[1].startswith("scripts/major_")
        )
        if batch in ("geo", "geoquery", "georepeat", "geoseq"):
            assert records(directory / "models.sha256") == records(
                Path(R("data/GeoMol17/geometry.sha256"))
            )
        elif batch == "equality":
            assert (directory / "models.sha256").read_text() == ""
        else:
            assert (
                list(records(directory / "models.sha256").values())
                == list(records(OLD / "sources.sha256").values())[-2:]
            )

        def alias_inputs(tag, folder, ref):
            for extension in ("trace.csv", "cases.txt"):
                original = folder / (ref + "." + extension if ref else extension)
                assert sha(directory / (tag + "." + extension)) == sha(original), (
                    batch,
                    tag,
                    extension,
                )

        if batch == "reset":
            assert (
                sha(BASE / "equality/sources.sha256")
                == manifest["results/major/equality/sources.sha256"]
            )
        if batch == "geoseq":
            alias_inputs("hd", BASE / "geoquery", "hd")
            reference = records(BASE / "geoquery/sources.sha256")
            assert {path: manifest[path] for path in reference} == reference
            assert set(manifest) - set(reference) == {"scripts/major_geoseq.sh"}
            assert (directory / "plan.txt").read_text() == (
                BASE / "geoquery/plan.txt"
            ).read_text().replace(" 6 ", " 30 ")
        if batch == "georepeat":
            for ext, delim in (("trace.csv", b","), ("cases.txt", b" ")):
                name = "hd." + ext
                raw = (BASE / "geoquery" / name).read_bytes().splitlines(keepends=True)
                assert (directory / name).read_bytes() == b"".join(
                    r for r in raw if r.startswith(b"s4d180" + delim)
                )
            initial = records(BASE / "geoquery/sources.sha256")
            for path, value in initial.items():
                if path.endswith((".cu", ".cuh", ".hpp", "major_cases.py")):
                    assert manifest[path] == value, path
            assert (directory / "plan.txt").read_text() == (
                BASE / "geoquery/plan.txt"
            ).read_text().replace(" 6 ", " 30 ")
        if batch in ("query", "query4k", "geoquery"):
            tag = "uhd" if batch == "query4k" else "hd"
            alias_inputs(tag, BASE / "m6", tag)
            assert (
                "-DSCREEN_W=3840 -DSCREEN_H=2160"
                if tag == "uhd"
                else "-DSCREEN_W=1920 -DSCREEN_H=1080"
            ) in (directory / "commands.log").read_text()
        if batch in ("m2", "height", "top", "bounds"):
            alias_inputs("parallel", OLD / "parallel", "")
        if batch in ["m5", "transfer", "geo"]:
            assert (directory / "forecast.csv").read_bytes() == (
                BASE / "m5/forecast.csv"
            ).read_bytes()
        if batch == "unseen":
            assert (directory / "forecast.csv").read_bytes() == (
                BASE / "derived/height/forecast.csv"
            ).read_bytes()
        if batch == "policy":
            assert (directory / "training.csv").read_bytes() == (
                BASE / "derived/state/training.csv"
            ).read_bytes()
        print(
            batch,
            len(manifest),
            "source/input entries,",
            len(envelope),
            "output entries verified",
        )
    if dest is not None:
        prepare_nested(contents)
        for name, value in contents.items():
            p = Path(name)
            assert not p.is_absolute() and ".." not in p.parts
            target = dest / p
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(value)
        print("Restored", batch, "to", dest)


def manifest():
    rows = []
    root = Path(__file__).resolve().parents[2]

    def shown(path):
        return "" if not path else str(path.relative_to(root))

    def add(
        batch,
        role,
        raw,
        table,
        sources=None,
        archive=None,
        env=None,
        model=None,
        start="",
        stop="",
        cmd="",
        spec="",
    ):
        raw = Path(raw)
        assert raw.is_file()
        rows.append(
            dict(
                batch=batch,
                kind=role,
                tables=table,
                record=shown(raw),
                record_sha256=sha(raw),
                sources=shown(sources),
                source_manifest_sha256=sha(sources) if sources else "",
                snapshot=shown(archive),
                snapshot_sha256=sha(archive) if archive else "",
                envelope=shown(env),
                envelope_sha256=sha(env) if env else "",
                model_hashes=shown(model),
                model_manifest_sha256=sha(model) if model else "",
                start_utc=start,
                end_utc=stop,
                command=cmd,
                plan=spec,
            )
        )

    coord = Path(R("results/baselines/coord"))
    for s in (coord / "plan.txt").read_text().splitlines():
        tag = s.split()[0]
        loc = (
            "1,2,8, Fig.6; supplement F2"
            if tag in ["fresh", "cross"]
            else "3, RQ3"
            if tag == "replay"
            else "RQ3 pressure"
            if tag == "pressure"
            else "supplement A"
        )
        add("coord/" + tag, "history-record", coord / (tag + ".csv.gz"), loc, spec=s)
    for batch, names in [
        (
            "revision",
            ["regis", "dgm", "balance", "dwell", "row", "layer", "one", "two"],
        ),
        ("parallel", ["parallel/parallel"]),
    ]:
        src = (OLD if batch == "revision" else OLD / "parallel") / "sources.sha256"
        for name in names:
            for ext in (".csv.gz", ".audit.gz", ".wall"):
                add(
                    batch,
                    "history-recovered",
                    OLD / (name + ext),
                    LEGACY[name],
                    src,
                    BASE / "history" / (batch + ".zip"),
                    model=OLD / "sources.sha256",
                    cmd="bash experiments/baseline.sh " + batch + " MODELS NEW_OUTPUT",
                )
    for name in ["tiles/tiles", "tiles/cold"]:
        for ext in (".csv.gz", ".audit.gz", ".wall"):
            add(name, "history-record", OLD / (name + ext), "1b follow-up, Fig.5, RQ3")
    for name, legacy_section in [
        ("exhaustive.txt", "RQ1"),
        ("edges.txt", "RQ1"),
        ("admissions.csv", "1b"),
        ("layers.csv", "4.1"),
        ("memory.csv", "RQ4"),
        ("tiles/copy.csv", "RQ3"),
        ("tiles/final.mask", "Fig.5"),
        ("tiles/tiles.mask", "Fig.5"),
        ("tiles/final.pixels", "Fig.5"),
        ("z2e420.rgba.gz", "Fig.1"),
        ("z2e4210.rgba.gz", "Fig.1"),
        ("z2e4220.rgba.gz", "Fig.1"),
    ]:
        add("revision/" + name, "history-record", OLD / name, legacy_section)
    for name in ("revision", "parallel"):
        dest = BASE / "replay" / name
        for f in sorted(dest.iterdir()):
            if f.name.endswith((".audit.gz", ".csv.gz", ".wall", ".rgba.gz")):
                src = (
                    OLD if name == "revision" else OLD / "parallel"
                ) / "sources.sha256"
                add(
                    "recheck/" + name,
                    "validation-only",
                    f,
                    "M10 reproduction",
                    src,
                    BASE / "history" / (name + ".zip"),
                    BASE / "replay/checksums.sha256",
                    BASE / "m4/models.sha256",
                    cmd=(BASE / "replay" / (name + ".command")).read_text().strip(),
                )
    add(
        "recheck/near",
        "validation-only",
        BASE / "replay/near/stress.csv",
        "M10 reproduction",
        BASE / "near/sources.sha256",
        BASE / "near" / PUBLISHED,
        BASE / "replay/checksums.sha256",
        BASE / "near/models.sha256",
        cmd=(BASE / "replay/near/command.txt").read_text().strip(),
    )
    for batch in ARCHIVES:
        if batch in ["parallel", "revision"]:
            continue
        d = BASE / batch
        plan = (
            (d / "plan.txt").read_text().strip().splitlines()
            if (d / "plan.txt").exists()
            else []
        )
        for f in sorted(d.iterdir()):
            if not (
                f.name.endswith(
                    (
                        ".csv.gz",
                        ".audit.gz",
                        ".wall",
                        ".queries.csv",
                        ".bounded.csv",
                        ".linear.csv",
                        ".profile.csv",
                        ".pixels.csv",
                        "edges.txt",
                    )
                )
                or f.name
                in {
                    "stress.csv",
                    "stress.log",
                    "memory.csv",
                    "training.csv",
                    "forecast.csv",
                    "prices.txt",
                    "equivalence.csv",
                    "intervals.csv",
                }
            ):
                continue
            spec = next((x for x in plan if f.name.startswith(x.split()[0] + ".")), "")
            add(
                batch,
                "gpu-run",
                f,
                location(batch, f),
                d / "sources.sha256",
                d / PUBLISHED,
                d / "checksums.sha256",
                d / "models.sha256",
                (d / "start.utc").read_text().strip(),
                (d / "end.utc").read_text().strip(),
                (d / "command.txt").read_text().strip(),
                spec,
            )
    assert len({r["record"] for r in rows}) == len(rows)
    assert {r["batch"] for r in rows if r["kind"] == "gpu-run"} == set(ARCHIVES) - {
        "revision",
        "parallel",
    }
    output = io.StringIO()
    w = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return output.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--batch", choices=list(ARCHIVES))
    p.add_argument("--restore", type=Path)
    p.add_argument("--write-manifest", action="store_true")
    opt = p.parse_args()
    if opt.batch:
        verify(opt.batch, opt.restore)
    else:
        assert opt.restore is None
        for key in ARCHIVES:
            verify(key)
        import major_replay

        major_replay.run()
        new = manifest()
        if opt.write_manifest:
            (BASE / "manifest.csv").write_text(new)
        assert new == (BASE / "manifest.csv").read_text()
        print("verified results/baselines/major/manifest.csv")
