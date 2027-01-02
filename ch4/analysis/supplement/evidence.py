"""Audit completed studies and save portable CPU evidence and separate raw logs."""

import argparse
import os
import sys
import tarfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import payback
import report
from replay import check, d

sys.path.insert(0, str(d.CH4 / "experiments"))
from supplement import ORDER

STUDIES = (report.FEEDBACK, *ORDER)
BASE = (
    "ch3/src/clipping",
    "ch3/src/renderer",
    "ch3/results/validation/design/E5_REGIS.trace.csv",
    "ch3/results/validation/freeze/models.sha256",
    "ch3/data/GeoMol17/geometry.sha256",
    "ch4/README.md",
    "ch4/Makefile",
    "ch4/requirements.txt",
    "ch4/src",
    "ch4/analysis",
    "ch4/experiments",
    "ch4/tests",
    "ch4/docs",
    "ch4/paper/figures",
    "ch4/results",
)


def archive(target, files, exclude=()):
    def keep(info):
        if info.name in exclude or Path(info.name).name in (
            "__pycache__",
            ".ruff_cache",
        ):
            return None
        return info

    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        with tarfile.open(path, "w:gz", compresslevel=1) as bundle:
            for src, name in files:
                bundle.add(src, arcname=name, filter=keep)
        digest = d.digest(path)
        path.replace(target)
        sums = Path(tmp) / "hash"
        sums.write_text(f"{digest}  {target.name}\n")
        sums.replace(target.with_name(target.name + ".sha256"))


def raw_files(folder):
    for file in sorted(folder.iterdir()):
        if file.is_file() and not file.name.endswith(
            (".frames.csv", ".ticks.csv", ".events.csv")
        ):
            yield file, str(Path(folder.name) / file.name)
    for row in d.read(folder / "blocks.csv"):
        log = folder / f"{int(row['block']):04d}.zip"
        check(d.digest(log) == row["sha256"], f"changed raw log {log}")


def audit(root, study, out, feedback):
    rows = report.load(study)
    tables = report.tables(study, rows)
    for label, records in tables.items():
        path = root / f"{study}-tables" / f"{label}.csv"
        check(
            path.read_bytes() == report.v.csv_bytes(records), f"different table {path}"
        )
    if study == report.FEEDBACK:
        # Keep the actual attempts. The joined run can be recreated with --parts.
        joined = root / "feedback75-joined"
        folder = joined if joined.is_dir() else feedback
        check(folder is not None, "provide original --feedback directory")
        compact = report.original.ROOT / study
        if folder == joined:
            index = d.read(folder / "blocks.csv")
            attempts = d.read(folder / "attempts.csv")
            parts = {r["source_run"] for r in index + attempts}
            folders = [
                feedback if feedback and name == feedback.name else root / name
                for name in sorted(parts)
            ]
            sources = {p.name: d.read(p / "blocks.csv") for p in folders}
            for r in index:
                old = sources[r["source_run"]][int(r["source_block"])]
                check(old["sha256"] == r["sha256"], "changed source attempt")
            for r in attempts:
                source = next(p for p in folders if p.name == r["source_run"])
                check(
                    d.digest(source / "blocks.csv") == r["source_index"],
                    "attempt index",
                )
        else:
            folders = [folder]
    else:
        folder = root / study
        folders = [folder]
        compact = d.RESULTS / study
    for name in ("config.json", "blocks.csv", "summary.csv"):
        check(d.digest(folder / name) == d.digest(compact / name), f"{study} {name}")
    if study == "duration":
        payback.run(folder, root / "duration-payback")
    for raw in folders:
        # Exhaust the iterator and validate every block before replacing a bundle.
        files = list(raw_files(raw))
        archive(out / f"raw-{raw.name}.tar.gz", files)
    return tables


def write_report(dest, results, errors, pending):
    lines = [
        "# 第四章补充实验复核记录",
        "",
        f"生成于 {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}。正式批次通过数据核验 {len(results)}/{len(STUDIES)}。",
        "",
        "每批核对紧凑归档、逐轮原始文件的 SHA-256 及统计表。达标按逐轮所有会话的迟到率均不超过 1% 计算。未达标轮仍纳入统计。",
        "常规条件依次为同步方式、视图负载、人数、余量（ms）。key 表示单键，immediate 表示仅段首，rolling 表示逐周期，no_feedback 表示关闭反馈。",
        "",
        "解压 evidence.tar.gz 后运行 `make -C ch4 check` 复查现有结果。全批验收另运行 `python3 -B ch4/tests/supplement/check_design.py --require-complete`。",
        "复算使用 Python 3.12。配对差、置信区间和逐模型明细在 tables/ 下。逐帧复核另需对应的 raw-*.tar.gz。原始几何及可执行文件需在重新测量时另备。",
    ]
    if pending:
        lines.extend(["", "尚待核验的批次有 " + "、".join(pending) + "。"])
    for study, message in errors.items():
        lines.extend(["", f"**{study} 核验异常**  {message}"])
    for study, tables in results.items():
        lines.extend(
            [
                "",
                f"## {study}",
                "",
                "| 条件 | 策略 | 全员达标 | 迟到帧 | 单人最多迟到帧 | 服务时间中位数 / ms | 响应 P99 中位数 / ms |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["conditions"]:
            label = " / ".join(
                str(r[k]) for k in ("mode", "workload", "users", "margin") if k in r
            )
            if study == "migration":
                label = str(r["duration"]) + " 帧"
            lines.append(
                f"| {label} | {r['policy']} | {r['passed']}/{r['runs']} | {r['late']} | "
                f"{r['worst_late']} | {r['service_ms']:.2f} | {r['p99_ms']:.3f} |"
            )
        if study == "capacity":
            row = next(r for r in tables["conditions"] if r["policy"] == "rolling")
            outcome = "达到" if row["lower_95"] >= 0.95 else "未达到"
            lines.extend(
                [
                    "",
                    f"预先锁定 {row['users']} 人。逐周期策略的单侧 95% 精确下限为 {row['lower_95']:.2%}，{outcome} 95% 判据。",
                ]
            )
        if "first_attempts" in tables:
            lines.extend(
                [
                    "",
                    "首次尝试计分中，未完成轮计失败。"
                    + "，".join(
                        f"{r['policy']} 通过 {r['passed']}/{r['runs']}"
                        for r in tables["first_attempts"]
                    )
                    + "。",
                ]
            )
    dest.write_text("\n".join(lines) + "\n")


def snapshot(root, out, results, errors):
    pending = [s for s in STUDIES if s not in results and s not in errors]
    excluded = set()
    for study in STUDIES:
        if study not in results:
            subdir = "model-library-31" if study == report.FEEDBACK else "supplement"
            excluded.add(f"ch4/results/{subdir}/{study}")
    # A study in the process of atomic export may also have a staging directory.
    for p in d.RESULTS.iterdir():
        if p.name.startswith("tmp"):
            excluded.add(str(p.relative_to(d.ROOT)))
    with TemporaryDirectory(dir=out) as tmp:
        status = Path(tmp) / "status.md"
        write_report(status, results, errors, pending)
        files = [(d.ROOT / name, name) for name in BASE] + [(status, status.name)]
        for study in results:
            files.append((root / f"{study}-tables", f"tables/{study}"))
        if "duration" in results:
            files.append((root / "duration-payback", "tables/duration-payback"))
        archive(out / "evidence.tar.gz", files, excluded)
        status.replace(out / status.name)
    print(
        "Saved",
        len(results),
        "studies. Outstanding",
        pending,
        "errors",
        errors,
        flush=True,
    )


def watch(args):
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    check(
        root != out and d.CH4 not in (out, *out.parents), "output must be outside ch4"
    )
    log = root.with_name(root.name + ".log")
    proc = Path(f"/proc/{args.pid}/cmdline")
    command = proc.read_bytes() if args.pid else None
    if args.pid:
        argv = command.split(b"\0")
        check(
            any(a.endswith(b"experiments/supplement.py") for a in argv)
            and any(Path(os.fsdecode(a)).resolve() == root for a in argv),
            "unexpected producer",
        )
    results, errors = {}, {}
    previous = None
    while True:
        try:
            active = args.pid and proc.read_bytes() == command
        except FileNotFoundError:
            active = False
        lines = log.read_text().splitlines()
        done = {line.split()[-1] for line in lines if " Verified " in line}
        failed = {line.split()[-1] for line in lines if " Failed " in line}
        if (
            args.feedback
            and report.FEEDBACK not in done
            and any(" Starting " in line for line in lines)
        ):
            failed.add(report.FEEDBACK)
        for study in STUDIES:
            if study in results or study in errors:
                continue
            if study in failed:
                errors[study] = "测量或导出异常，请核对批次日志。"
            elif study in done:
                try:
                    results[study] = audit(root, study, out, args.feedback)
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    IndexError,
                    tarfile.TarError,
                ) as exc:
                    traceback.print_exc()
                    errors[study] = str(exc)
        state = (len(results), len(errors), active)
        if previous != state:
            snapshot(root, out, results, errors)
            previous = state
        if not active:
            return int(len(results) != len(STUDIES))
        time.sleep(20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--feedback",
        type=Path,
        help="original raw feedback directory before any restart",
    )
    cli.add_argument(
        "--pid", type=int, help="follow a running supplement.py until it exits"
    )
    sys.exit(watch(cli.parse_args()))
