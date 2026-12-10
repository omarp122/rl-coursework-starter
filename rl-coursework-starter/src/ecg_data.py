"""Loading and beat segmentation for the MIT-BIH Arrhythmia Database and the MIT-BIH Noise Stress Test Database.

This is my own re-implementation of the data preparation in data_prep_MIT-BIH_beat.py of
Demirel et al.'s repository (https://github.com/Berken-demirel/AdaptiveSampling-DRL, commit ef5c35c).
That repository has no licence file, so its code is not copied here. The rules below follow it exactly,
and every place where the code and the paper (Demirel et al., ACM Trans. Comput. Healthcare 4(3), 2023)
disagree is marked "NOTE".

Rules inherited from the authors' code:
  * lead: channel 0 of each record (MLII in all but records 102 and 104, which are excluded anyway)
  * beat window: 110 samples before the annotated R peak and 146 after (256 samples, R peak at index 110).
    NOTE: the paper (Sec. 3.1.3) says 110 before and 145 after; the code takes 146.
  * labels (AAMI classes, 3 of the 5): N = {N, L, R, e, j}, S = {A, a, J, S}, V = {V, E};
    every other annotation (F, Q, rhythm and non-beat symbols) is dropped.
  * normalisation: each beat divided by its maximum absolute value (sklearn normalize, norm='max').
  * records: 100-series (DS100) are "common" training records; 200-series (DS200) are test patients.
    Paced records 102, 104, 107 and 217 are excluded (paper Sec. 4.1).
  * split, per record, in time order (no shuffling):
      DS100 record:  first 20% of its beats -> validation, remaining 80% -> training
      DS200 record:  beats in the first 5 min (R peak at sample <= 108000) -> patient-specific part,
                     of which the first 20% -> validation and the rest -> training;
                     beats after 5 min (R peak >= 108000) -> test.
    NOTE: the paper (Sec. 4.1) describes the validation part as "the first six minutes" of DS100 and
    "the first minute" of DS200; 20% of beats is approximately that. The code's limits include a beat at
    exactly sample 108000 in both parts; we reproduce that.
    NOTE: the paper says "ECG beats in 22 recordings ... are included in the training set"; the code's
    DS100 list holds 20 records.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FS = 360  # Hz, MIT-BIH sampling rate
BEFORE, AFTER = 110, 146
BEAT_LEN = BEFORE + AFTER  # 256
FIVE_MIN = FS * 60 * 5  # 108000 samples

CLASS_NAMES = ("N", "S", "V")
SYMBOL_TO_CLASS = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "aJSA"}, **{s: 2 for s in "VE"}}

PACED = ("102", "104", "107", "217")
# Exactly the list in the authors' data_prep_MIT-BIH_beat.py
DS100 = ("100", "101", "103", "105", "106", "108", "109", "111", "112", "113", "114", "115", "116", "117",
         "118", "119", "121", "122", "123", "124")
DS200 = ("200", "201", "202", "203", "205", "207", "208", "209", "210", "212", "213", "214", "215", "219",
         "220", "221", "222", "223", "228", "230", "231", "232", "233", "234")


def default_mitdb_dir(root: Path) -> Path:
    return root / "data" / "raw" / "mitdb" / "mitdb-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"


def default_nstdb_dir(root: Path) -> Path:
    return root / "data" / "raw" / "nstdb" / "mit-bih-noise-stress-test-database-1.0.0" / \
        "mit-bih-noise-stress-test-database-1.0.0"


def read_record(directory: Path, name: str, channel: int = 0):
    """Return (signal in mV as float64, annotation sample indices, annotation symbols, lead name)."""
    import wfdb
    rec = wfdb.rdrecord(str(directory / name))
    ann = wfdb.rdann(str(directory / name), "atr")
    return rec.p_signal[:, channel].astype(np.float64), np.asarray(ann.sample), list(ann.symbol), rec.sig_name[channel]


def segment_beats(signal: np.ndarray, samples: np.ndarray, symbols: list[str], lo: float = 0, hi: float = np.inf):
    """Cut 256-sample beats around annotated R peaks with lo <= peak <= hi.

    Returns raw (unnormalised) beats [n, 256], labels [n], R-peak sample indices [n].
    """
    beats, labels, peaks = [], [], []
    for s, sym in zip(samples, symbols):
        if s < BEFORE or s + AFTER > len(signal) or s > hi or s < lo:
            continue
        if sym not in SYMBOL_TO_CLASS:
            continue
        beats.append(signal[s - BEFORE:s + AFTER])
        labels.append(SYMBOL_TO_CLASS[sym])
        peaks.append(s)
    if not beats:
        return np.zeros((0, BEAT_LEN)), np.zeros(0, int), np.zeros(0, int)
    return np.stack(beats), np.asarray(labels, int), np.asarray(peaks, int)


def normalise_max(beats: np.ndarray) -> np.ndarray:
    """Divide each beat by its maximum absolute value (as sklearn.preprocessing.normalize(norm='max'))."""
    scale = np.max(np.abs(beats), axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    return beats / scale


@dataclass
class Part:
    beats: np.ndarray = field(default_factory=lambda: np.zeros((0, BEAT_LEN)))
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    peaks: np.ndarray = field(default_factory=lambda: np.zeros(0, int))


def _take(beats, labels, peaks, idx) -> Part:
    return Part(normalise_max(beats[idx]), labels[idx], peaks[idx])


def split_record(name: str, signal: np.ndarray, samples: np.ndarray, symbols: list[str]) -> dict[str, Part]:
    """Split one record into train / valid (/ test for DS200), following the authors' code."""
    if name in DS100:
        b, y, p = segment_beats(signal, samples, symbols)
        k = len(b) // 5
        return {"train": _take(b, y, p, slice(k, None)), "valid": _take(b, y, p, slice(0, k))}
    if name in DS200:
        bt, yt, pt = segment_beats(signal, samples, symbols, lo=FIVE_MIN)
        b, y, p = segment_beats(signal, samples, symbols, lo=0, hi=FIVE_MIN)
        k = len(b) // 5
        return {"train": _take(b, y, p, slice(k, None)), "valid": _take(b, y, p, slice(0, k)),
                "test": _take(bt, yt, pt, slice(None))}
    raise ValueError(f"record {name} is not in DS100 or DS200 (paced records are excluded)")


def load_mitdb_splits(directory: Path, records=DS100 + DS200) -> dict[str, dict[str, Part]]:
    """{record: {"train"|"valid"|"test": Part}} for every record, in time order within each record."""
    out = {}
    for name in records:
        sig, samples, symbols, _ = read_record(directory, name)
        out[name] = split_record(name, sig, samples, symbols)
    return out
