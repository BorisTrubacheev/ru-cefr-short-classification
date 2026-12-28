"""Продолжение существующей очереди QLoRA. Не запускает две модели одновременно."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
RESULTS = ROOT / "results"
JOBS = ("qwen4_ce", "qwen8_ce", "qwen4_ordinal")


def log(message):
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


def complete(name):
    folder = RESULTS / name
    files = ["metrics.csv", "predictions.csv", *(f"fold_{k}.npz" for k in range(5))]
    return all((folder / f).is_file() and (folder / f).stat().st_size for f in files)


def update():
    code = subprocess.call([sys.executable, "-u", SCRIPTS / "analyse.py"], cwd=ROOT)
    log(f"Analysis exit={code}")
    return code


def run(name):
    model, head = name.split("_")
    args = [sys.executable, "-u", SCRIPTS / "train.py", model]
    if head == "ordinal":
        args.append("--ordinal")
    log(f"Starting {name}")
    with (RESULTS / f"{name}.log").open("a", encoding="utf-8") as out:
        for flag in ("--smoke", "--resume"):
            code = subprocess.call([*args, flag], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            if code:
                break
    (RESULTS / f"{name}_night_exit_code.txt").write_text(str(code))
    log(f"{name} exit={code}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int, help="PID активной очереди run_qlora.py")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    if args.wait_pid and psutil.pid_exists(args.wait_pid):
        proc = psutil.Process(args.wait_pid)
        if not any(Path(s).name == "run_qlora.py" for s in proc.cmdline()):
            raise RuntimeError("Указанный PID не принадлежит run_qlora.py")
        log(f"Waiting for run_qlora.py PID={proc.pid}")
        previous = {name for name in JOBS if complete(name)}
        while proc.is_running():
            time.sleep(30)
            done = {name for name in JOBS if complete(name)}
            if done != previous:
                log(f"Finished: {sorted(done - previous)}")
                update()
                previous = done
    # При сбое исходного запуска восстанавливаем только незавершённые задания.
    for name in JOBS:
        if not complete(name):
            run(name)
            update()
    missing = [name for name in JOBS if not complete(name)]
    code = update()
    log(f"Queue finished. Incomplete: {missing}")
    sys.exit(int(bool(missing or code)))
