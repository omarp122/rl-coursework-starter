"""Run one condition of an experiment for one seed, and keep everything about the run.

    python src/run_experiment.py --config configs/baseline.yaml --seed 0

Each run gets its own folder, results/raw/<name>-seed<k>/, holding:
  config.yaml     the configuration used, copied unchanged
  metadata.json   seed, start and end times, wall-clock time, software versions, hardware, git commit, status
  progress.csv    the values the training code logs, one row per call to log(...)
  error.txt       the traceback, if the run failed

The training code is named in the configuration (entry: module:function). It is called as
function(params, seed, log), where log(name=value, ...) adds one row to progress.csv.
"""
import argparse
import csv
import datetime
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def set_seeds(seed):
    """Seed every random number generator the run might use."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + (" (with uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "not a git repository"


def versions(extra):
    found = {"python": platform.python_version()}
    for name in ["numpy", "yaml"] + list(extra):
        try:
            found[name] = importlib.import_module(name).__version__
        except Exception:
            found[name] = "not installed"
    return found


def _cpu_model():
    """CPU model name: /proc/cpuinfo on Linux (e.g. the HPC), platform.processor() elsewhere."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _total_ram_gb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        pass
    try:  # Windows
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ae")]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.total / 1024 ** 3, 1)
    except Exception:
        return None


def _gpus():
    """GPU model and memory from nvidia-smi, if there is an NVIDIA GPU; otherwise an empty list."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def hardware():
    """Machine the run used. On the HPC, also the PBS job ID and the resources the job was given."""
    info = {"host": platform.node(), "platform": platform.platform(), "cpu_model": _cpu_model(),
            "cpu_count_node": os.cpu_count(), "ram_gb_node": _total_ram_gb(), "gpus": _gpus()}
    if hasattr(os, "sched_getaffinity"):
        info["cpu_count_usable"] = len(os.sched_getaffinity(0))
    pbs = {k: os.environ[v] for k, v in (("job_id", "PBS_JOBID"), ("job_name", "PBS_JOBNAME"),
                                         ("ncpus", "NCPUS"), ("queue", "PBS_QUEUE")) if v in os.environ}
    if pbs:
        info["pbs"] = pbs
    return info


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class CsvLog:
    """log(episode=3, train_return=-25.0) adds a row to progress.csv. A new name adds a column."""

    def __init__(self, path):
        self.path, self.rows, self.names = path, [], []

    def __call__(self, **values):
        for name in values:
            if name not in self.names:
                self.names.append(name)
        self.rows.append(values)
        if len(self.rows) % 200 == 0:
            self.flush()

    def load(self):
        """Read the rows of an earlier, interrupted part of the same run."""
        with open(self.path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.names = list(reader.fieldnames or [])
            self.rows = list(reader)

    def flush(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.names, restval="")
            writer.writeheader()
            writer.writerows(self.rows)


def main():
    parser = argparse.ArgumentParser(description="Run one condition of an experiment for one seed.")
    parser.add_argument("--config", required=True, help="a configuration file in configs/")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", default=str(ROOT / "results" / "raw"), help="where run folders go")
    parser.add_argument("--resume", action="store_true",
                        help="continue an unfinished run from its checkpoint (training code must support it)")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_id = f"{config['name']}-seed{args.seed}"
    out = Path(args.out) / run_id
    resuming = args.resume and (out / "checkpoint" / "state.json").exists()
    if out.exists() and not resuming:
        sys.exit(f"{out} already exists. Rename or remove it to run again (scripts/run_all.py does this for you).")
    out.mkdir(parents=True, exist_ok=True)
    if not resuming:
        (out / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    elif (out / "config.yaml").read_text(encoding="utf-8") != config_path.read_text(encoding="utf-8"):
        sys.exit(f"{config_path.name} has changed since {run_id} started: a resumed run must use the same settings.")

    try:
        config_file = config_path.relative_to(ROOT).as_posix()
    except ValueError:
        config_file = config_path.as_posix()
    if resuming:
        meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        meta.setdefault("resumed", []).append({"at": now(), "git_commit": git_commit(),
                                               "versions": versions(config.get("record_versions", [])),
                                               "hardware": hardware()})
        meta["status"] = "running"
    else:
        meta = {"run_id": run_id, "name": config["name"], "label": config.get("label", config["name"]),
                "seed": args.seed, "config_file": config_file, "started": now(), "git_commit": git_commit(),
                "versions": versions(config.get("record_versions", [])), "hardware": hardware(),
                "status": "running"}

    def save_meta():
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    save_meta()
    log = CsvLog(out / "progress.csv")
    if resuming and (out / "progress.csv").exists():
        log.load()
    start = time.perf_counter()
    try:
        module_name, function_name = config["entry"].split(":")
        train = getattr(importlib.import_module(module_name), function_name)
        set_seeds(args.seed)
        params = dict(config.get("params", {}))
        params["run_dir"] = str(out)  # so the training code can save files (weights, logs) in the run folder
        result = train(params, args.seed, log)
        if result:
            meta["result"] = result
        meta["status"] = "completed"
    except BaseException:
        meta["status"] = "failed"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        log.flush()
        meta["finished"] = now()
        meta["wall_clock_seconds"] = round(time.perf_counter() - start, 1)
        save_meta()
    print(f"{run_id}: completed in {meta['wall_clock_seconds']} s -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
