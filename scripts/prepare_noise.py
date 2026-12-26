"""Make the noisy test sets for the contribution: MIT-BIH test beats with NSTDB electrode-motion ('em') noise added.

    Right-click -> Run (about 1 minute per noise level), or on CX3: qsub scripts/hpc/prepare_noise.pbs

Method (our contribution; settings in configs/noise.yaml):
  1. SNR definition, as in PhysioNet's `nst` program used to build the NSTDB: signal power S = (median peak-to-peak
     amplitude of normal QRS complexes)^2 / 8, and SNR = 10 log10(S / N). `nst` measures the noise power N in its own
     way, which is not documented in the database files, so we calibrate it: on the premade records 118e** and 119e**
     (the em noise added to records 118 and 119 at 24 ... -6 dB) we compare the noise power of `em` with the power
     the labelled SNR implies. The offset is the same for both records and all levels (it is a property of the noise
     record), and is saved to results/data_check/snr_calibration.csv.
  2. For each record and SNR, the `em` noise (channel 0, mean removed, aligned sample by sample) is scaled so the
     whole record has that SNR, and added to the ECG lead the authors use (channel 0).
  3. The authors' data_prep_MIT-BIH_beat.py is then run unchanged on the noisy signals, so beats are cut, labelled
     and normalised exactly as in the baseline, in the same order. Only the test part is kept:
     data/processed/noisy/em_<snr>dB.pickle, in the authors' format [train, valid, test] with train/valid empty.
"""
import csv
import os
import pickle
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import wfdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ROOT / "third_party" / "AdaptiveSampling-DRL"
MITDB = ROOT / "data" / "raw" / "mitdb" / "mitdb-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
NSTDB = ROOT / "data" / "raw" / "nstdb" / "mit-bih-noise-stress-test-database-1.0.0" / \
    "mit-bih-noise-stress-test-database-1.0.0"
OUT = ROOT / "data" / "processed" / "noisy"
CHECK = ROOT / "results" / "data_check"
FS = 360
PACED = {"102", "104", "107", "217"}
NORMAL = set("NLRej")  # the authors' N class
PREMADE_MINUTES = (5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29)  # where nst added noise (nstdb.txt)


def qrs_signal_power(signal, ann_samples, ann_symbols):
    """nst's signal power: (median peak-to-peak amplitude of normal QRS complexes)^2 / 8."""
    w = int(0.05 * FS)  # +-50 ms around each annotated R peak
    pp = [np.ptp(signal[p - w:p + w]) for p, s in zip(ann_samples, ann_symbols)
          if s in NORMAL and w <= p < len(signal) - w]
    return float(np.median(pp)) ** 2 / 8


def calibrate(noise):
    """Offset (dB) between nst's noise-power measure and the plain mean square of the em record."""
    rows, offsets = [], []
    for rec in ("118", "119"):
        clean, _ = wfdb.rdsamp(str(MITDB / rec))
        ann = wfdb.rdann(str(MITDB / rec), "atr")
        S = qrs_signal_power(clean[:, 0], ann.sample, ann.symbol)
        for label in ("24", "18", "12", "06", "00", "_6"):
            snr = -6 if label == "_6" else int(label)
            noisy, _ = wfdb.rdsamp(str(NSTDB / f"{rec}e{label}"))
            diff = noisy[:, 0] - clean[:, 0]
            d = np.concatenate([diff[m * 60 * FS:(m + 1) * 60 * FS] for m in PREMADE_MINUTES])
            e = np.concatenate([noise[m * 60 * FS:(m + 1) * 60 * FS] for m in PREMADE_MINUTES])
            d, e = d - d.mean(), e - e.mean()
            gain = float(np.dot(d, e) / np.dot(e, e))  # least-squares gain nst applied
            snr_plain = 10 * np.log10(S / (gain ** 2 * np.mean(e ** 2)))
            offsets.append(snr - snr_plain)
            rows.append({"record": rec, "labelled_snr_db": snr, "nst_gain": round(gain, 5),
                         "snr_plain_mean_square_db": round(snr_plain, 3), "offset_db": round(snr - snr_plain, 3),
                         "fit_correlation": round(float(np.corrcoef(d, e)[0, 1]), 5)})
    return float(np.mean(offsets)), rows


def noisy_rdsamp_factory(noise, snr_db, offset_db, rdsamp, rdann):
    """wfdb.rdsamp replacement for the authors' script: returns the record with scaled em noise on channel 0."""
    noise_power_nst = np.mean(noise ** 2) / 10 ** (offset_db / 10)

    def noisy_rdsamp(name, *args, **kwargs):
        sig, fields = rdsamp(str(MITDB / name), *args, **kwargs)
        ann = rdann(str(MITDB / name), "atr")
        S = qrs_signal_power(sig[:, 0], ann.sample, ann.symbol)
        gain = np.sqrt(S / (noise_power_nst * 10 ** (snr_db / 10)))
        sig = sig.copy()
        sig[:, 0] = sig[:, 0] + gain * noise[:len(sig)]
        GAINS.append({"record": name, "snr_db": snr_db, "gain": round(float(gain), 5)})
        return sig, fields

    return noisy_rdsamp


GAINS = []


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "noise.yaml").read_text(encoding="utf-8"))
    noise_rec, _ = wfdb.rdsamp(str(NSTDB / cfg["noise_record"]))
    noise = noise_rec[:, 0] - noise_rec[:, 0].mean()
    CHECK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    offset, rows = calibrate(noise)
    for r in rows:  # our gain for these records, using the single calibrated offset
        clean, _ = wfdb.rdsamp(str(MITDB / r["record"]))
        ann = wfdb.rdann(str(MITDB / r["record"]), "atr")
        S = qrs_signal_power(clean[:, 0], ann.sample, ann.symbol)
        e = np.concatenate([noise[m * 60 * FS:(m + 1) * 60 * FS] for m in PREMADE_MINUTES])
        e = e - e.mean()
        ours = np.sqrt(S / (np.mean(e ** 2) / 10 ** (offset / 10) * 10 ** (r["labelled_snr_db"] / 10)))
        r["our_gain_over_nst_gain"] = round(float(ours / r["nst_gain"]), 4)
    with open(CHECK / "snr_calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"nst noise-power offset: {offset:.2f} dB (from {len(rows)} premade records)")
    print("our gain / nst gain on the premade records: "
          + ", ".join(f"{r['record']}@{r['labelled_snr_db']}dB {r['our_gain_over_nst_gain']}" for r in rows))

    records = [r for r in (MITDB / "RECORDS").read_text().split() if r not in PACED]
    rdsamp, rdann = wfdb.rdsamp, wfdb.rdann
    for snr in cfg["snr_db"]:
        target = OUT / f"{cfg['noise_record']}_{snr}dB.pickle"
        if target.exists():
            print(f"{target.name} already exists, skipped")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "RECORDS.txt").write_text("\n".join(records) + "\n")
            # The authors' script reads records by bare name: serve the noisy signal and the annotations from data/raw.
            wfdb.rdsamp = noisy_rdsamp_factory(noise, snr, offset, rdsamp, rdann)
            wfdb.rdann = lambda name, *a, **k: rdann(str(MITDB / name), *a, **k)
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                runpy.run_path(str(AUTHORS / "data_prep_MIT-BIH_beat.py"), run_name="__main__")
            finally:
                os.chdir(cwd)
                wfdb.rdsamp, wfdb.rdann = rdsamp, rdann
            with open(Path(tmp) / "all_data.pickle", "rb") as f:
                _, _, test = pickle.load(f)
        with open(target, "wb") as f:
            pickle.dump([[], [], test], f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"wrote {target.relative_to(ROOT)}: {sum(len(p[1]) for p in test)} test beats at {snr} dB")
    with open(CHECK / "noise_gains.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["record", "snr_db", "gain"])
        w.writeheader()
        w.writerows(GAINS)


if __name__ == "__main__":
    main()
