"""Run the authors' data preparation script, unchanged, on the datasets in data/raw, then check the result.

    python scripts/prepare_data.py

The authors' script (third_party/AdaptiveSampling-DRL/data_prep_MIT-BIH_beat.py) expects to be run from a folder
that holds the MIT-BIH files and a RECORDS.txt listing the records to use. This runner:
  1. writes data/processed/RECORDS.txt: the 44 MIT-BIH records without the paced ones (102, 104, 107, 217),
     as in Sec. 4.1 of the paper;
  2. points wfdb at data/raw/mitdb/... and runs the authors' script from data/processed/, which writes
     data/processed/all_data.pickle ([train, valid, test], one [beats, labels] entry per record);
  3. prints the beat counts per class and checks that the NSTDB noise records load.
The counts are saved to results/data_check/beat_counts.csv.
"""
import csv
import os
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ROOT / "third_party" / "AdaptiveSampling-DRL"
MITDB = ROOT / "data" / "raw" / "mitdb" / "mitdb-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
NSTDB = ROOT / "data" / "raw" / "nstdb" / "mit-bih-noise-stress-test-database-1.0.0" / \
    "mit-bih-noise-stress-test-database-1.0.0"
OUT = ROOT / "data" / "processed"
PACED = {"102", "104", "107", "217"}


def run_authors_script():
    OUT.mkdir(parents=True, exist_ok=True)
    records = [r for r in (MITDB / "RECORDS").read_text().split() if r not in PACED]
    (OUT / "RECORDS.txt").write_text("\n".join(records) + "\n")

    # The authors call wfdb.rdsamp('100') and wfdb.rdann('100', ...) with bare record names.
    # Point those calls at our data folder instead of copying 100 MB of files next to the script.
    rdsamp, rdann = wfdb.rdsamp, wfdb.rdann
    wfdb.rdsamp = lambda name, *a, **k: rdsamp(str(MITDB / name), *a, **k)
    wfdb.rdann = lambda name, *a, **k: rdann(str(MITDB / name), *a, **k)
    cwd = os.getcwd()
    try:
        os.chdir(OUT)
        runpy.run_path(str(AUTHORS / "data_prep_MIT-BIH_beat.py"), run_name="__main__")
    finally:
        os.chdir(cwd)
        wfdb.rdsamp, wfdb.rdann = rdsamp, rdann


def report():
    with open(OUT / "all_data.pickle", "rb") as f:
        train, valid, test = pickle.load(f)
    rows = []
    print("\nBeats per split (authors' script), N / S / V / total:")
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        labels = np.concatenate([p[1] for p in part])
        c = np.bincount(labels, minlength=3)
        print(f"  {name:5s}  {c[0]:6d} {c[1]:5d} {c[2]:5d}  {c.sum():6d}   ({len(part)} records)")
        rows.append({"split": name, "records": len(part), "N": c[0], "S": c[1], "V": c[2], "total": c.sum()})
        assert all(p[0].shape[1] == 256 for p in part)
    out = ROOT / "results" / "data_check"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "beat_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nNSTDB:")
    for name in ("em", "ma", "bw", "118e18", "118e06", "119e18", "119e06"):
        sig, fields = wfdb.rdsamp(str(NSTDB / name))
        print(f"  {name}: {sig.shape[0]} samples at {fields['fs']} Hz")


if __name__ == "__main__":
    if not (AUTHORS / "data_prep_MIT-BIH_beat.py").exists():
        sys.exit("third_party/AdaptiveSampling-DRL is missing")
    run_authors_script()
    report()
    print(f"\nDone. Beats saved to {(OUT / 'all_data.pickle').relative_to(ROOT)}")
