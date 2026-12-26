"""Facts about the data, the agent's training loop and the trained classifiers, quoted in the report.

    python scripts/data_checks.py      (needs data/processed/ from prepare_data.py)

Writes to results/data_check/:
  noise_spectrum.csv       share of the power of NSTDB `em` channel 0 (mean removed; Welch, nperseg 8192, fs 360 Hz)
                           below 5, 10 and 22.5 Hz (22.5 Hz = Nyquist frequency of the lowest rate, 45 Hz)
  beat_spectrum.csv        share of each clean test beat's power above 22.5 Hz (beats as the classifier gets them:
                           authors' max normalisation; mean removed per beat; periodogram of 256 samples), median
                           and quartiles by class N, SVEB, VEB
  validation_beats.csv     beats per record in the agent's training data (the validation part). DQL_trainer.py resets
                           its step counter at each record and copies the target network when (counter+1) % 100 == 0,
                           so a record with fewer than 100 beats never triggers a target update
  batchnorm_check.csv      BatchNorm moving mean/variance in each results/raw/adaptive-seed*/best.weights.h5.
                           The authors' training loop (evaluate_RL.py, dimension_adaptive_training) calls model(X)
                           without training=True, so BatchNorm and Dropout run in inference mode while training
                           (moving statistics never update from 0 and 1) and model.losses (the L2 terms) are not added.
"""
import pickle
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import wfdb
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "data_check"
NSTDB = ROOT / "data" / "raw" / "nstdb" / "mit-bih-noise-stress-test-database-1.0.0" / \
    "mit-bih-noise-stress-test-database-1.0.0"
FS = 360.0
DS100 = ['100', '101', '103', '105', '106', '108', '109', '111', '112', '113', '114', '115', '116', '117', '118',
         '119', '121', '122', '123', '124']  # authors' training_dataset (data_prep_MIT-BIH_beat.py)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. noise spectrum
    em = wfdb.rdrecord(str(NSTDB / "em")).p_signal[:, 0]
    f, p = signal.welch(em - em.mean(), fs=FS, nperseg=8192)
    rows = [{"below_hz": c, "share_of_power": p[f < c].sum() / p.sum()} for c in (5, 10, 22.5)]
    pd.DataFrame(rows).to_csv(OUT / "noise_spectrum.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 2. clean test beats: share of power above 22.5 Hz
    with open(ROOT / "data" / "processed" / "all_data.pickle", "rb") as fh:
        _, valid, test = pickle.load(fh)
    x = np.concatenate([r[0] for r in test]).astype(float)
    y = np.concatenate([r[1] for r in test])
    fb, pb = signal.periodogram(x - x.mean(axis=1, keepdims=True), fs=FS, axis=1)
    share = pb[:, fb > 22.5].sum(axis=1) / pb.sum(axis=1)
    rows = []
    for name, k in (("N", 0), ("SVEB", 1), ("VEB", 2)):
        s = share[y == k]
        rows.append({"class": name, "beats": len(s), "median_share_above_22_5hz": np.median(s),
                     "q25": np.percentile(s, 25), "q75": np.percentile(s, 75)})
    pd.DataFrame(rows).to_csv(OUT / "beat_spectrum.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # 3. validation beats per record (the agent's training data), in the authors' record order
    records = (ROOT / "data" / "processed" / "RECORDS.txt").read_text().split()
    rows = [{"record": r, "set": "DS100" if r in DS100 else "DS200", "beats": len(v[1]),
             "target_updates_in_one_pass": len(v[1]) // 100} for r, v in zip(records, valid)]
    vb = pd.DataFrame(rows)
    vb.to_csv(OUT / "validation_beats.csv", index=False)
    for s, g in vb.groupby("set"):
        print(f"{s}: {len(g)} records, {g.beats.sum()} beats, {(g.beats >= 100).sum()} with >= 100 beats")
    print(f"total validation beats: {vb.beats.sum()}")

    # 4. BatchNorm moving statistics in the trained classifiers
    rows = []
    for fpath in sorted((ROOT / "results" / "raw").glob("adaptive-seed*/best.weights.h5")):
        stats = {"mean": [], "var": []}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and "batch_normalization" in name:
                if name.endswith("vars/2"):
                    stats["mean"].append(np.array(obj))
                elif name.endswith("vars/3"):
                    stats["var"].append(np.array(obj))
        with h5py.File(fpath, "r") as h:
            h.visititems(visit)
        m, v = np.concatenate(stats["mean"]), np.concatenate(stats["var"])
        rows.append({"run": fpath.parent.name, "bn_layers": len(stats["mean"]),
                     "moving_mean_all_zero": bool(np.all(m == 0)), "moving_var_all_one": bool(np.all(v == 1))})
    pd.DataFrame(rows).to_csv(OUT / "batchnorm_check.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
