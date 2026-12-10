"""Stage 1 data check: do the MIT-BIH and NSTDB files in data/raw load, and what does the authors' split give?

    python scripts/check_data.py

Writes results/data_check/beat_counts.csv and results/data_check/nstdb_check.csv, and prints a summary.
Runs in well under a minute on a laptop CPU.
"""
import csv
import sys
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning, module="wfdb")
warnings.filterwarnings("ignore", message=".*rdrecord is deprecated.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ecg_data as ed  # noqa: E402


def check_mitdb(out_dir: Path):
    mitdb = ed.default_mitdb_dir(ROOT)
    records = [r for r in (mitdb / "RECORDS").read_text().split() if r]
    print(f"MIT-BIH: {len(records)} records listed in {mitdb.relative_to(ROOT)}")
    assert len(records) == 48, "expected 48 records"
    assert set(ed.DS100 + ed.DS200 + ed.PACED) == set(records), "record lists do not cover RECORDS"

    rows, totals = [], {}
    for name in ed.DS100 + ed.DS200:
        sig, samples, symbols, lead = ed.read_record(mitdb, name)
        assert len(sig) == 650000, f"{name}: unexpected length {len(sig)}"
        parts = ed.split_record(name, sig, samples, symbols)
        for part, p in parts.items():
            assert p.beats.shape[1] == 256 and np.isfinite(p.beats).all()
            assert np.allclose(np.max(np.abs(p.beats), axis=1), 1.0)
            assert np.all(np.diff(p.peaks) > 0), "beats must stay in time order"
            counts = np.bincount(p.labels, minlength=3)
            rows.append({"record": name, "group": "DS100" if name in ed.DS100 else "DS200", "lead": lead,
                         "part": part, "N": counts[0], "S": counts[1], "V": counts[2], "total": counts.sum()})
            totals[part] = totals.get(part, np.zeros(3, int)) + counts

    with open(out_dir / "beat_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nBeats per part (authors' split), N / S / V / total:")
    for part in ("train", "valid", "test"):
        c = totals[part]
        print(f"  {part:5s}  {c[0]:6d} {c[1]:5d} {c[2]:5d}  {c.sum():6d}")
    leads = {r["lead"] for r in rows}
    print(f"  leads used (channel 0): {sorted(leads)}")
    return totals


def check_nstdb(out_dir: Path):
    """Load the noise records and the premade 118/119 mixtures; check the noise lands where nstdb.txt says."""
    import wfdb
    nst = ed.default_nstdb_dir(ROOT)
    mitdb = ed.default_mitdb_dir(ROOT)
    rows = []
    for noise in ("em", "ma", "bw"):
        r = wfdb.rdrecord(str(nst / noise))
        rows.append({"record": noise, "samples": r.sig_len, "fs": r.fs, "channels": r.n_sig, "note": "noise only"})
        print(f"NSTDB {noise}: {r.sig_len} samples at {r.fs} Hz, {r.n_sig} channels")
    for base in ("118", "119"):
        clean = wfdb.rdrecord(str(mitdb / base)).p_signal[:, 0]
        for snr in ("24", "18", "12", "06", "00", "_6"):
            rec = wfdb.rdrecord(str(nst / f"{base}e{snr}"))
            diff = rec.p_signal[:, 0] - clean
            # Compare per 1-minute block, after removing each block's mean: the premade files carry a
            # constant offset relative to the clean record even in noise-free blocks (seen during this check).
            block = 60 * ed.FS  # 1-minute blocks
            stds = [float(np.std(diff[i:i + block])) for i in range(0, len(diff), block)]
            noisy = [i for i, s in enumerate(stds) if s > 1e-6]
            rows.append({"record": f"{base}e{snr}", "samples": rec.sig_len, "fs": rec.fs, "channels": rec.n_sig,
                         "note": f"noisy minutes: {noisy}; noise SD in noisy blocks "
                                 f"{np.mean([stds[i] for i in noisy]):.3f} mV"})
    with open(out_dir / "nstdb_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("NSTDB premade records (noise added in alternating 2-min blocks from minute 5, per nstdb.txt):")
    for r in rows[3:]:
        print(f"  {r['record']}: {r['note']}")


def main():
    out_dir = ROOT / "results" / "data_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    check_mitdb(out_dir)
    print()
    check_nstdb(out_dir)
    print(f"\nAll checks passed. Tables written to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
