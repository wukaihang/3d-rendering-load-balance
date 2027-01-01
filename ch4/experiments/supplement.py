"""Run one sequential four-GPU campaign. Each study has its own fresh raw directory."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

CH4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CH4 / "analysis" / "supplement"))

import capacity
from replay import check, d

ORDER = (
    "duration",
    "coarse",
    "margin",
    "cross",
    "basin",
    "catalog",
    "migration",
    "fine",
    "boundary",
    "capacity",
    "margin-long",
)
PILOTS = {"duration", "coarse", "catalog", "migration"}
SRC = CH4 / "src" / "supplement"
TEST = CH4 / "tests" / "supplement"
ANALYSIS = CH4 / "analysis" / "supplement"


def status(*msg):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *msg, flush=True)


def call(log, *args):
    with log.open("a") as out:
        print(*args, file=out, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", *args],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )


def wait_for_feedback(pid, folder):
    proc = Path(f"/proc/{pid}/cmdline")
    try:
        original = proc.read_bytes()
    except FileNotFoundError:
        return
    if not original:
        return
    command = original.split(b"\0")
    check(
        any(x.endswith(b"model-library-31/rolling.py") for x in command)
        and any(Path(os.fsdecode(x)).resolve() == folder.resolve() for x in command),
        "unexpected producer",
    )
    status("Waiting for the active four-GPU run", pid, folder)
    while True:
        try:
            if proc.read_bytes() != original:
                return
        except FileNotFoundError:
            return
        time.sleep(10)


def feedback(root, folder, worker):
    log = root / "feedback75.log"
    parts = []
    config = json.loads((folder / "config.json").read_text())
    completed = len(d.read(folder / "blocks.csv"))
    if completed < 180:
        check(
            worker and d.digest(worker) == config["binary"],
            "need the original --feedback-worker",
        )
        check(
            config["policies"] == ["immediate", "rolling", "no_feedback"]
            and config["modes"] == ["sync75"]
            and config["steps"] == 3600
            and config["layout"] == "balanced"
            and config["first_seed"] == 87001
            and config["seeds"] == 60
            and config["sources"] == d.sources(),
            "unexpected feedback protocol",
        )
        first = config["first_seed"] + completed // 3
        restart = root / f"feedback75-restart-{first}"
        status("Restarting feedback75 from seed", first, log)
        call(
            log,
            CH4 / "src/model-library-31/rolling.py",
            restart,
            "--worker",
            worker,
            "--layout",
            "balanced",
            "--steps",
            "3600",
            "--first-seed",
            str(first),
            "--seeds",
            str(87061 - first),
            "--modes",
            "sync75",
            "--policies",
            *config["policies"],
        )
        parts = ["--parts", folder, restart]
        folder = root / "feedback75-joined"
    status("Verifying feedback75", log)
    call(log, CH4 / "tests/model-library-31/verify_rolling.py", folder, *parts)
    call(
        log,
        CH4 / "analysis/model-library-31/rolling_report.py",
        "--case",
        "feedback75",
        "--export",
        folder,
    )
    call(log, ANALYSIS / "report.py", "feedback75", "--out", root / "feedback75-tables")


def run(root, study, pilot):
    label = study + ("-pilot" if pilot else "")
    output = root / label
    log = root / f"{label}.log"
    sizes = capacity.select(study) if study in ("fine", "boundary", "capacity") else []
    status("Starting", label, sizes or "", log)
    if study == "migration":
        measure = [SRC / "migration.py", output]
        verify = TEST / "verify_migration.py"
    else:
        measure = [SRC / "measure.py", study, output]
        if sizes:
            measure.extend(["--sizes", *map(str, sizes)])
        verify = TEST / "verify_study.py"
    if pilot:
        call(log, *measure, "--pilot")
        call(log, verify, output)
    else:
        call(log, *measure)
        call(log, verify, output, "--export")
        call(log, ANALYSIS / "report.py", study, "--out", root / f"{study}-tables")
    status("Verified", label)


def main(args):
    check(not args.after_pid or args.feedback, "--after-pid needs --feedback")
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    if args.after_pid:
        wait_for_feedback(args.after_pid, args.feedback)
    failed = []
    if args.feedback:
        try:
            feedback(root, args.feedback, args.feedback_worker)
            status("Verified feedback75")
        except (ValueError, OSError, subprocess.CalledProcessError):
            failed.append("feedback75")
            traceback.print_exc()
    for study in ORDER:
        if study not in args.only:
            continue
        try:
            if study in PILOTS:
                run(root, study, True)
            run(root, study, False)
        except (ValueError, OSError, subprocess.CalledProcessError):
            # Keep all evidence. An independent experiment can still proceed.
            # Dependent capacity points require verified, complete input archives.
            failed.append(study)
            status("Failed", study)
            traceback.print_exc()
    status("Campaign ended. Failed studies", failed)
    return int(bool(failed))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--feedback", type=Path, help="verify a measured 62-user long run first"
    )
    cli.add_argument(
        "--feedback-worker",
        type=Path,
        help="resume an interrupted feedback run using the original binary",
    )
    cli.add_argument(
        "--after-pid", type=int, help="wait for the existing producer to exit"
    )
    cli.add_argument("--only", nargs="+", choices=ORDER, default=ORDER)
    sys.exit(main(cli.parse_args()))
