"""第四章四卡上机入口。每个区组在独立临时目录验收，通过后再发布。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAPTER = HERE.parent
ROOT = CHAPTER.parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(CHAPTER / "预检")]
from design import COLD, HOT, SCENARIOS, costs_from_samples, write_plan
from rehearse import CONTROL, PROJECTION, TRACE_SET, read_inputs
from supplement_design import FLAGS, model_hashes, save, sealed_manifest, sha

from supplement import (
    completed,
    finish,
    fresh,
    hardware,
    idle,
    load,
    output,
    telemetry,
    utc,
)

MODELS = ("REGIS", "G1", "G2")
FLAGS4 = [*FLAGS, "-Xcompiler=-pthread", "-Isrc/renderer", "-Isrc/clipping"]


def require(ok, message):
    if not ok:
        raise ValueError(f"第四章四卡实验 {message}")


def inputs():
    traces, hashes = read_inputs(ROOT / "results/validation/E2")
    require(hashes == load(CHAPTER / "预检/results/inputs.json"), "E2 输入已变化")
    return traces


def write_traces(traces, model, path):
    groups = {0: 0, 1: 1, 2: 2, 5: 3, 7: 4}
    with path.open("x") as f:
        for name, rows in sorted(traces.items()):
            for row in rows:
                mask = [int(row[k]) for k in CONTROL[1:]]
                if model != "REGIS":
                    mask = [groups[g] for g in mask]
                print(
                    name,
                    TRACE_SET[name],
                    row["frame"],
                    row["epoch"],
                    *(row[k] for k in PROJECTION),
                    row["d"],
                    *mask,
                    file=f,
                )


def build(root):
    paths = [
        HERE / "four.cu",
        *HERE.glob("*.cuh"),
        *HERE.glob("*.hpp"),
        *ROOT.glob("src/renderer/*"),
        *ROOT.glob("src/clipping/*.cuh"),
    ]
    identity = {
        "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        "nvcc": output("nvcc", "--version"),
        "host": output("g++", "--version"),
        "flags": FLAGS4,
    }
    dest = root / "bin"
    if not completed(dest, identity):
        tmp = fresh(root, "bin")
        cmd = ["nvcc", *FLAGS4, HERE / "four.cu", "-o", tmp / "four"]
        with (tmp / "compile.log").open("w") as log:
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        finish(tmp, dest, identity)
    return dest / "four"


def geometry(args):
    expected = model_hashes()
    expected["G2"] = sealed_manifest("windows", "G2/geometry.sha256")[Path("cells.bin")]
    result = {}
    for model in MODELS:
        path = getattr(args, model.lower())
        if path:
            if path.is_dir():
                path = path / "cells.bin"
            require(path.is_file() and sha(path) == expected[model], f"模型校验失败 {path}")
            result[model] = (path.resolve(), expected[model])
    require(result, "请指定几何目录 --regis、--g1 或 --g2")
    return result


def launch(binary, model, hw, tmp, mode, *extra):
    cmd = [binary, mode, model, tmp / "traces.txt", tmp, *extra]
    idle(hw["mask"])
    save(tmp / "command.json", {"argv": list(map(str, cmd)), "start": utc()})
    telemetry(tmp / "before.csv")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=hw["mask"])
    subprocess.run(cmd, check=True, env=env)
    telemetry(tmp / "after.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["audit", "calibrate", "online"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--calibration", type=Path, help="已通过校验的四卡标定目录")
    parser.add_argument("--users", type=int, default=32)
    parser.add_argument("--cases", nargs="+", choices=SCENARIOS, default=["heavy", "aligned"])
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--budget", type=int, choices=[1, 2], default=1, help="1 为整周期，2 为半周期")
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=sorted(set(HOT + COLD + ["guarded", "round", "mapped", "shortest"])),
    )
    for model in MODELS:
        parser.add_argument("--" + model.lower(), type=Path)
    args = parser.parse_args()
    require(len(set(args.cases)) == len(args.cases), "重复场景")
    require(not args.policies or len(set(args.policies)) == len(args.policies), "重复策略")
    require(0 < args.users <= 176 and args.users % 8 == 0, "用户数取 8 的倍数，最多 176")
    traces = inputs()
    root = args.out.resolve()
    hw = hardware(args.devices)
    models = geometry(args)
    binary = build(root)
    for model, (path, digest) in models.items():
        dest = root / args.mode / model
        identity = {
            "platform": hw,
            "binary": sha(binary),
            "geometry": digest,
            "model": model,
            "mode": args.mode,
            "inputs": sha(CHAPTER / "预检/results/inputs.json"),
        }
        if args.mode == "online":
            calibration = (args.calibration or root / "calibrate") / model
            meta = load(calibration / "complete.json")["identity"]
            require(
                completed(calibration, meta)
                and meta["mode"] == "calibrate"
                and all(meta[k] == identity[k] for k in ("geometry", "model", "platform", "inputs")),
                "标定环境或输入不匹配",
            )
            costs = costs_from_samples(calibration / "samples.csv")
            identity.update(
                calibration=sha(calibration / "complete.json"),
                users=args.users,
                seed=args.seed,
                cases=args.cases,
                policies=args.policies,
                budget=args.budget,
                design=sha(HERE / "design.py"),
            )
            dest /= f"u{args.users}_s{args.seed}_b{args.budget}_" + "_".join(args.cases)
        if completed(dest, identity):
            print(f"已复核 {dest}", flush=True)
            continue
        tmp = fresh(dest.parent, model)
        print(f"{model} {args.mode} {tmp}", flush=True)
        write_traces(traces, model, tmp / "traces.txt")
        if args.mode == "online":
            write_plan(tmp, args, traces, costs)
            require(sha(tmp / "traces.txt") == sha(calibration / "traces.txt"), "相机输入不匹配")
        launch(binary, path, hw, tmp, args.mode)
        finish(tmp, dest, identity)


if __name__ == "__main__":
    main()
