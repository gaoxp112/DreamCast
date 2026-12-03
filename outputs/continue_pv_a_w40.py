"""Queue the approved test extension behind the in-progress validation replay."""

import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

import yaml


OUT = Path(__file__).resolve().parent
RUNS = [OUT / f"deepseek_v41_flash_A_context{suffix}" for suffix in ("14", "4_control")]


def finished(run):
    return json.loads((run / "final_summary.json").read_text())["completed_windows"]


def start(run, count):
    env = {**os.environ, "DREAMCAST_REPLAY_TARGET_WINDOWS": str(count)}
    with (run / "supervisor.log").open("a") as log:
        process = subprocess.Popen([sys.executable, "-B", str(run / "supervise.py")],
                                   cwd=run, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
    (run / "supervisor.pid").write_text(f"{process.pid}\n")
    print(f"{run.name} started through W{count}: {process.pid}", flush=True)
    return process


def prepare():
    previous = None
    for run in RUNS:
        runtime = run / "runtime"
        sys.path.insert(0, str(runtime))
        from dreamcast.data_loader import PVData
        with (runtime / "windows_w01_w34.csv").open() as stream:
            windows = list(csv.DictReader(stream))
        assert len(windows) == 34 and (previous is None or windows == previous)
        previous = windows.copy()
        start = datetime.fromisoformat(windows[-1]["target_start"])
        for i in range(35, 41):
            start += timedelta(days=1)
            values = [start-timedelta(days=1), start-timedelta(minutes=15), start,
                      start+timedelta(hours=23, minutes=45)]
            windows.append(dict(window_id=f"W{i:02d}", **dict(zip(
                ("history_start", "forecast_origin", "target_start", "target_end"),
                (v.isoformat(sep=" ", timespec="minutes") for v in values)))))
        roster = runtime / "windows_w01_w40.csv"
        with roster.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(windows[0]))
            writer.writeheader()
            writer.writerows(windows)
        spec = yaml.safe_load((runtime / "config.yaml").read_text())["experiment"]
        data = PVData({**spec, "window_manifest": roster.name}, runtime)
        assert data.windows == windows
        for w in windows[34:]:
            history, future = data.inputs(w, "A")
            assert len(history["rows"]) == len(future["rows"]) == len(data.reveal(w, "A")["rows"]) == 96
    print("Validated both W35–W40 rosters and input tables", flush=True)


def finish_through(count):
    for _ in range(3):
        pending = [run for run in RUNS if finished(run) < count]
        if not pending:
            return
        workers = [start(run, count) for run in pending]
        for worker in workers:
            worker.wait()
    assert all(finished(run) >= count for run in RUNS), f"Replay did not finish through W{count}"


def main():
    with (OUT / ".continue_pv_a_w40.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        with ExitStack() as pending:
            for run in RUNS:
                current = pending.enter_context((run / ".supervisor.lock").open("a"))
                fcntl.flock(current, fcntl.LOCK_EX)
        finish_through(34)
        for run in RUNS:
            archive = run / "first_34"
            archive.mkdir(exist_ok=True)
            for name in ("A_manifest.json", "final_summary.json", "sample_usage.csv",
                         "paired_summary.json", "paired_window_metrics.csv"):
                source, dest = run / name, archive / name
                if source.exists() and not dest.exists():
                    shutil.copy2(source, dest)
        finish_through(40)
        subprocess.run([sys.executable, "-B", str(RUNS[1] / "compare_runs.py")], check=True)
        print("Both arms complete through W40; paired results regenerated", flush=True)


if __name__ == "__main__":
    main()
