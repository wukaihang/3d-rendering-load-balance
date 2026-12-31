"""Compile the real host-only Plan constructors. This check needs g++ but no CUDA."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse, csv, hashlib, io, re, subprocess, tempfile, zipfile
from major_archive import source_files

BASE = Path(R("results/baselines/major"))
SRC = Path("src/reset/coord.cu")
FILE = BASE / "history/plan_flags.csv"
DOC = Path(R("docs/方法与构造标志.md"))
PRE = "tiles copyID list final fullID joint idDU matched dense sparse sDU inc incV V DU 00 01 10 11 costV3".split()
EXTRA = "K11 direct sorted top2 top4 finalC top4C top4H top4HC sortedH listH".split()


def sources():
    for name in ("revision", "parallel"):
        with zipfile.ZipFile(BASE / "history" / (name + ".zip")) as z:
            yield name, z.read(str(SRC)), PRE[1:]
    body = (BASE / "history/coord.before.cu").read_bytes()
    old = {
        r["working_tree_before_major_sha256"]
        for r in csv.DictReader((BASE / "history/snapshot.csv").open())
        if r["path"] == str(SRC)
    }
    assert old == {hashlib.sha256(body).hexdigest()}
    yield "before", body, PRE
    yield "m4", source_files(BASE / "m4")[str(SRC)], PRE + ["K11"]
    yield "current", source_files(BASE / "reset")[str(SRC)], PRE + EXTRA


def build(versions=None):
    prelude = """#include <string>
#include <iostream>
using namespace std;
void require(bool b, const char* message){ if(!b) throw message; }
"""
    code = prelude
    commands = []
    for i, (tag, body, methods) in enumerate(
        sources() if versions is None else versions
    ):
        text = body.decode()
        definition = text[text.index("struct Plan {") : text.index("struct Stats {")]
        code += "namespace ns" + str(i) + " {\n" + definition + "}\n"
        for arm in methods:
            digest = hashlib.sha256(body).hexdigest()
            commands.append(
                """{ ns%d::Plan p("%s");
            cout<<"%s,%s,"<<p.fast<<","<<p.id<<","<<p.sparse<<","<<p.inc<<","<<p.delta<<","
                <<p.skip<<","<<p.cert<<",%s"<<endl;}"""
                % (i, arm, tag, arm, digest)
            )
    code += "int main(){\n" + "\n".join(commands) + "\n}"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "plans"
        subprocess.run(
            ["g++", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
            input=code.encode(),
            check=True,
        )
        return (
            "version,method,fast,id,sparse,inc,delta,skip,cert,coord_sha256\n"
            + subprocess.check_output([exe], text=True)
        )


def build_final():
    source = Path(R("src/clipping/coord.cu")).read_bytes()
    text = build([("final", source, PRE + EXTRA)])
    return [row.split(",")[1:-1] for row in text.splitlines()[1:]]


def verify(write=False):
    data = build()
    if write:
        FILE.write_text(data)
    assert FILE.read_text() == data
    # Compare flags independently for the final renderer, without relabelling baseline hashes.
    latest = build_final()
    reference = [
        row.split(",")[1:-1] for row in data.splitlines() if row.startswith("current,")
    ]
    assert latest == reference, "different live Plan flags"
    flags = {}
    for r in csv.DictReader(io.StringIO(data)):
        x = tuple(int(r[k]) for k in ("fast", "id", "sparse", "inc", "delta", "skip"))
        assert r["method"] not in flags or flags[r["method"]] == x
        flags[r["method"]] = x
        if r["version"] == "before":
            assert x[0] <= x[1] <= x[2]
        if r["version"] == "current":
            assert x[1] <= x[2]
    assert flags["joint"][3] == 1 and flags["idDU"][3] == 0
    assert flags["K11"] == (1, 0, 1, 1, 1, 1) and flags["fullID"] == (1, 1, 1, 0, 1, 1)
    for m in PRE:
        row = re.search(r"^\| " + m + r" \|((?: [01] \|){6})", DOC.read_text(), re.M)
        assert row and tuple(int(x) for x in re.findall("[01]", row[1])) == flags[m], m
    print(
        len(flags),
        "unique Plan names,",
        len(data.splitlines()) - 1,
        "compiled constructor checks",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    args = argparse.ArgumentParser()
    args.add_argument("--write", action="store_true")
    verify(args.parse_args().write)
