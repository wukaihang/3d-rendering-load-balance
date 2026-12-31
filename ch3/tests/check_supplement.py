"""Exercise the actual log verifier using short-lived, explicitly synthetic device records."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import csv
import sys
import tempfile
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R("experiments")), str(R("analysis"))]
from supplement_design import SLOTS, cases, design, provenance, save, write
from supplement_tables import (
    PIXELS,
    STAGES,
    read,
    summarize,
    verify_block,
    verify_memory,
)

import supplement as runner

ID = ["batch", "host", "model", "block", "trace", "round", "trace_order", "slot", "cards", "method"]


def timing(folder, d, c, pilot=False):
    prefix = [c.suite, "synthetic", c.model, c.block, c.trace]
    camera = read(d / (c.block + ".camera.csv"))
    write(folder / "run.input.csv", [ID[:5] + [f"word{i}" for i in range(18)]] + [prefix + r for r in camera])
    frames = [
        ID
        + [
            "frame",
            "event",
            "phase",
            "ms",
            "payload",
            "index_bytes",
            "control",
            "build",
            "grow",
            "fallback",
            "global_key",
            "color",
        ]
    ]
    wall = [ID + ["wall_ms", "global_key", "color"]]
    audit = [
        ID
        + [
            "frame",
            "gpu",
            "local",
            "remote",
            "global_key",
            "color",
            "live",
            "changed",
            "clusters",
            "fragments",
            "pool_capacity",
            "table_bytes",
            "compact_bytes",
            "F",
            "active",
            "pruned",
            "hidden",
            "found",
            "pruned_length",
            "hidden_length",
            "found_length",
            "inside",
            "eligible",
            "visits",
            "max_depth",
            "overflow",
            "missing",
            "recovered",
            "prefix_hit",
            "dirty_tiles",
            "unchanged_marked",
        ]
    ]
    stage = [ID + ["frame", "gpu", *STAGES]]
    for _, run, slot, m, cards in read(d / (c.suite + "_order.csv"))[1:]:
        if pilot and run != "1":
            break
        tag = [1, slot, cards, m]
        alt = m.endswith("H") or m == "final"
        wall.append(prefix + [run, *tag, 80 if alt else 100, 0, 0])
        for i, (_, event, *_) in enumerate(camera):
            start = event == "start"
            table = c.suite == "S2"
            tiles = not start and m == "tiles"
            phase = "wait" if m == "V" else "update" if tiles or (not start and m == "final") else "delta"
            ms = (3 if start else 1) if alt else 2
            frames.append(
                prefix
                + [
                    run,
                    *tag,
                    i,
                    event,
                    phase,
                    ms,
                    24 if m == "V" else 12,
                    24,
                    24,
                    int(start and table),
                    0,
                    0,
                    0,
                    0,
                ]
            )
            if run != "1":
                continue
            visits = (4 if m.startswith("sorted") else 6) - 2 * alt
            fields = [6, 3, 1, 1, 1, 2, 1, 3, 4, 2, visits, 3] if table else ["NA"] * 12
            for g in range(4):
                audit.append(
                    prefix
                    + [
                        0,
                        *tag,
                        i,
                        g,
                        0,
                        0 if g and m != "V" else "NA",
                        0,
                        0,
                        1,
                        1,
                        2,
                        3,
                        SLOTS if table else 0,
                        table_bytes(m) if table else 0,
                        0,
                        *fields,
                        *(["NA"] * 4),
                        2 if tiles else 0,
                        1 if tiles else "NA",
                    ]
                )
                stage.append(prefix + [-1, *tag, i, g, *([0] * len(STAGES))])
    for name, rows in zip(("frames", "wall", "audit", "stage"), (frames, wall, audit, stage)):
        write(folder / ("run." + name + ".csv"), rows)


def table_bytes(m):
    linked = m.startswith("PPLL")
    return (
        (20 if linked else 16) * SLOTS
        + (4 * PIXELS + 8 if linked else 8 * (PIXELS + 1) + 8 + 256)
        + 4 * PIXELS * m.endswith("H")
    )


def resource(path, job, m, camera):
    size = table_bytes(m)
    live = size + 123456
    minimum = 4 * PIXELS if m.endswith("H") else 0
    stride = 20 if m.startswith("PPLL") else 16
    with path.open("w", newline="") as stream:
        put = csv.writer(stream, lineterminator="\n").writerow

        def snapshot(phase, part, index, slots):
            active = phase not in ("context", "released")
            peak = live if phase != "context" else 0
            for g in range(4):
                put(
                    [
                        "R",
                        job,
                        part,
                        index,
                        phase,
                        g,
                        1,
                        live * active,
                        peak,
                        live * active,
                        peak,
                        4 * peak,
                        0,
                        0,
                        123456 * active,
                        0,
                        (size - minimum) * active,
                        0 if stride == 20 else 256,
                        slots,
                        SLOTS * active,
                        minimum * active,
                        0,
                        0,
                        (live - (SLOTS - slots) * stride) * active,
                    ]
                )

        snapshot("context", -1, -1, 0)
        for g in range(4):
            put(["A", job, -1, -1, g, 0, 1, live, 0.1, "test", 1, live, 0, live])
        snapshot("setup", -1, -1, 0)
        for i, event, *_ in camera:
            put(["F", job, 0, i, job.split("_")[2], event, 1, 0, 0, 60])
            if i in ("0", "179"):
                snapshot("first" if i == "0" else "last", 0, i, 6)
        for g in range(4):
            put(["A", job, -1, -1, g, 0, 0, live, 0.1, "release", 0, 0, 0, 0])
        snapshot("released", -1, -1, 0)


def reject(call, label):
    try:
        call()
    except ValueError:
        return
    raise AssertionError(f"accepted corrupted {label}")


def synthetic_counts(d):
    # Each synthetic device processes 6 candidates per frame, 2 of which can be skipped.
    path = d / "expected_visits.csv"
    rows = read(path)
    assert len(rows) == 9 and max(int(r[3]) for r in rows[1:]) == 11981515
    assert any(int(r[5]) > 2**32 for r in rows[1:])
    path.unlink()
    write(path, [rows[0]] + [[r[0], "synthetic", 1, 6, 1440, 4320, 2880, 2880, 1440] for r in rows[1:]])
    for suite, n, values in (
        ("S1", 5, [1, 1, 2, 3, 0, 2, 3, 0]),
        ("S2", 8, [6, 3, 1, 1, 1, 2, 1, 3, 4, 2, 3, 6, 4, 4, 2]),
    ):
        path = d / (suite + "_reference.csv")
        header, *original = read(path)
        assert len(original) == n * 180 * 4 and len(header) == 4 + len(values)
        if suite == "S1":
            updates = [r for r in original if r[0] == "S1_REGIS_slow" and int(r[2]) % 60]
            assert sum(int(r[header.index("final_fragments")]) for r in updates) == 81192837
        path.unlink()
        write(path, [header] + [[r[0], "synthetic", *r[2:4], *values] for r in original])


def compensated_error(folder, suite, verify):
    """Keep the per-method total and all within-frame identities intact."""
    path = folder / "run.audit.csv"
    header, *rows = read(path)
    m = header.index("method")
    field = "clusters" if suite == "S1" else "visits"
    col = header.index(field)
    methods = {"final"} if suite == "S1" else {"sorted", "sortedH"}
    gpu = header.index("gpu")
    frame = header.index("frame")
    for r in rows:
        if r[m] in methods and r[gpu] == "0" and r[frame] in ("1", "2"):
            r[col] = str(int(r[col]) + (1 if r[frame] == "1" else -1))
    original = path.read_bytes()
    path.unlink()
    write(path, [header, *rows])
    try:
        verify()
    except ValueError as e:
        assert "frame 1 GPU 0 " + field in str(e), e
    else:
        raise AssertionError("accepted offsetting errors")
    path.write_bytes(original)


def rehearse(out):
    """Run the actual scheduler and reporter in a disposable tree with simulated devices."""
    runner.prepare(out)
    d = out / "design"
    synthetic_counts(d)
    save(out / "manifest.json", provenance(out))
    fake = runner.fresh(out, "simulation")
    (fake / "SIMULATED").write_text("CPU test only")
    runner.finish(fake, out / "bin", runner.sha(out / "manifest.json"))
    build = runner.sha(out / "bin/complete.json")
    platform = {"host": "synthetic", "devices": [0, 1, 2, 3], "mask": "0,1,2,3", "topology": "synthetic"}
    paths = dict.fromkeys(["REGIS", "DGM", "G1"], Path("simulated-cells"))
    blocks = {c.block: c for c in cases()}
    completed = set()
    failed = None

    def simulate(cmd, env, tmp, name):
        nonlocal failed
        assert env["CUDA_VISIBLE_DEVICES"] == platform["mask"]
        if name == "bench":
            c = blocks[cmd[9]]
            assert len(cmd) == 13 and all(p.is_file() for p in cmd[2:5])
            assert cmd[12] == c.trace and cmd[8] == c.model and cmd[7] == "synthetic"
            if not failed and tmp.parent.name == "measure" and c.block == "S1_REGIS_medium":
                failed = tmp / "bench.log"
                failed.write_text("simulated interruption")
                raise InterruptedError
            timing(tmp, d, c, cmd[11] == "1")
            name = c.block
        else:
            assert len(cmd) == 9 and name == cmd[7] and cmd[6] == "4"
            c = blocks[name.rsplit("_", 2)[0]]
            resource(tmp / (name + ".csv"), name, cmd[5], read(d / (c.block + ".camera.csv")))
        item = tmp.parent.name, name
        assert item not in completed, f"reran accepted job {item}"
        completed.add(item)

    def execute(action, suite):
        args = SimpleNamespace(action=action, suite=suite, devices="", models=None, g1=None)
        runner.measure(out, args)

    with (
        patch.object(runner, "geometry", return_value=paths),
        patch.object(runner, "hardware", return_value=platform),
        patch.object(runner, "idle"),
        patch.object(runner, "telemetry"),
        patch.object(runner, "process", side_effect=simulate),
        patch.object(runner, "compile_cuda", return_value=build),
        patch.object(runner, "subprocess") as commands,
    ):
        execute("pilot", "all")
        assert len(completed) == 4 + 12 and not (out / "measure").exists()
        try:
            execute("measure", "S1")
        except InterruptedError:
            assert failed.is_file() and not (out / "summary_S1").exists()
        else:
            raise AssertionError("interruption not exercised")
        execute("measure", "S1")
        assert failed.is_file() and len(read(out / "summary_S1/rounds.csv")) == 161
        execute("measure", "all")
        execute("measure", "all")
        assert all(call.args[0][1] == "prepare" for call in commands.run.call_args_list)
        platform["mask"] = "1,0,2,3"
        reject(partial(execute, "measure", "all"), "device reordering")
    assert len(completed) == 4 + 12 + 13 + 144
    sizes = {p.stem: len(read(p)) - 1 for p in (out / "summary_all").glob("*.csv")}
    assert sizes == {"methods": 68, "rounds": 448, "pairs": 44, "paired_rounds": 304, "memory": 576}
    original = out / "measure/S1_REGIS_slow/run.frames.csv"
    original.write_bytes(original.read_bytes()[:-5])
    reject(partial(runner.report, out, "all"), "tampered completed block")
    print("Synthetic rehearsal passed. All simulated records are temporary.")


def main():
    if not __debug__:
        raise RuntimeError("Run these tests with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearse", action="store_true", help="also simulate all blocks and a restart")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        d = root / "design"
        design(d)
        synthetic_counts(d)
        for c in (cases()[0], cases()[-1]):
            folder = root / c.block
            folder.mkdir()
            timing(folder, d, c)

            verify = partial(verify_block, folder, d, c, "synthetic")

            rounds, diagnostics = verify()
            compensated_error(folder, c.suite, verify)
            methods, pairs, deltas = summarize(c, rounds, diagnostics)
            first = pairs[0]
            starts = 3 if c.suite == "S1" else 1
            assert first["wins"] == first["rounds"] and first["continuous_pct"] == 20
            assert first["saved_ms"] == 180 - 2 * starts and first["extra_start_ms"] == starts
            assert first["saved_update_ms"] == 180 - starts
            assert len(deltas) == len(pairs) * first["rounds"]
            if c.suite == "S1":
                assert next(x for x in methods if x["method"] == "tiles")["unchanged_marked_pct"] == 50
                assert next(x for x in methods if x["method"] == "final")["update_wire_bytes"] == 177 * 60
                assert pairs[1]["ties"] == 8 and pairs[1]["wins"] == 0
                # The median of paired percentages can differ from a ratio of two medians.
                varied = [r.copy() for r in rounds]
                for r in varied:
                    if r["method"] in ("tiles", "final"):
                        r["total_ms"] = (100 if r["round"] <= 4 else 200) if r["method"] == "tiles" else 110
                        r["update_ms"] = r["total_ms"] - r["start_ms"]
                _, contrasts, _ = summarize(c, varied, diagnostics)
                assert contrasts[0]["saving_pct"] == 17.5 and contrasts[0]["wins"] == 4
                assert contrasts[0]["q1_pct"] == -10 and contrasts[0]["q3_pct"] == 45
            else:
                assert abs(first["visit_reduction_pct"] - 100 / 3) < 1e-10
                for m in ("PPLL-H", "list"):
                    job = c.block + "_" + m + "_1"
                    path = folder / (job + ".csv")
                    resource(path, job, m, read(d / (c.block + ".camera.csv")))
                    args = path, job, c, m, 1, d, 10800, diagnostics[m]
                    assert len(verify_memory(*args)) == 4
                    path.write_text(path.read_text().rsplit("\n", 2)[0] + "\n")
                    reject(partial(verify_memory, *args), "incomplete resource log")
            for file, field, value in (
                ("frames", "global_key", "1"),
                ("frames", "ms", "nan"),
                ("wall", "slot", "9"),
                ("audit", "local", "NA"),
                ("input", "word14", "0"),
                ("audit", "visits" if c.suite == "S2" else "changed", "999"),
            ):
                path = folder / ("run." + file + ".csv")
                rows = read(path)
                col = rows[0].index(field)
                original = rows[1][col]
                rows[1][col] = value
                path.unlink()
                write(path, rows)
                reject(verify, field)
                rows[1][col] = original
                path.unlink()
                write(path, rows)
        if options.rehearse:
            rehearse(root / "simulated")
    print("Paired estimates, memory accounting and negative log controls passed.")


if __name__ == "__main__":
    main()
