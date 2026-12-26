"""Example heartbeats as the classifier sees them: Figure "example beats" of the report.

    python scripts/example_beats.py      (needs data/processed/ from prepare_data.py and prepare_noise.py)

Fixed rule: the first normal (N) beat and the first VEB (V) beat of the test set, in the authors' record order
(test part of all_data.pickle). The same beats are taken from the 12 dB test set (the noisy sets keep the beat
order). Each beat is shown after the authors' per-beat max normalisation (data_prep_MIT-BIH_beat.py), at 360 Hz
(256 samples) and at 45 Hz (32 samples), made with the classifier's own resize, tf.image.resize (bilinear).
The 45 Hz samples are drawn at the times their pixel centres map back to.
Writes figures/fig_example_beats.{pdf,png}.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import COL, INK, _save, plt, style  # noqa: E402  (same print size and style)

ROOT = Path(__file__).resolve().parents[1]
FS, N_FULL, N_LOW = 360.0, 256, 32
CLASS = {"N": 0, "V": 2}  # labels in the authors' data (0 N, 1 S, 2 V)


def test_part(path):
    with open(path, "rb") as f:
        part = pickle.load(f)[2]
    return np.concatenate([p[0] for p in part]), np.concatenate([p[1] for p in part])


def main():
    import tensorflow as tf
    clean_x, clean_y = test_part(ROOT / "data" / "processed" / "all_data.pickle")
    noisy_x, noisy_y = test_part(ROOT / "data" / "processed" / "noisy" / "em_12dB.pickle")
    assert np.array_equal(clean_y, noisy_y), "noisy test set is not in the same beat order"
    t_full = np.arange(N_FULL) / FS * 1000
    t_low = ((np.arange(N_LOW) + 0.5) * (N_FULL / N_LOW) - 0.5) / FS * 1000  # half-pixel centres (bilinear resize)
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.6), sharex=True, sharey=True)
    for r, (name, k) in enumerate(CLASS.items()):
        i = int(np.argmax(clean_y == k))
        print(f"{name}: test beat index {i}")
        for c, (cond, x) in enumerate((("clean", clean_x), ("12 dB", noisy_x))):
            beat = x[i].astype("float32")
            low = tf.image.resize(beat[None, :, None, None], (N_LOW, 1)).numpy().ravel()
            ax = axes[r, c]
            ax.plot(t_full, beat, color="#9a9a9a", linewidth=0.7, label="360 Hz")
            ax.plot(t_low, low, color="#257de0", linewidth=0.9, marker="o", markersize=1.8, label="45 Hz")
            style(ax, f"{name} beat" if c == 0 else "")
            ax.text(0.98, 0.95, cond, transform=ax.transAxes, ha="right", va="top", color=INK)
    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper center", ncol=2, handlelength=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4, w_pad=0.6)
    _save(fig, ROOT / "figures" / "fig_example_beats")


if __name__ == "__main__":
    main()
