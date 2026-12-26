"""Paired, per-seed analyses for the report, from the saved per-beat outputs (no retraining).

    python scripts/paired_analysis.py

Reads results/raw/agent-seed<k>/per_beat_<condition>.npz (true labels, the classifier's prediction at each of the four
rates, the agent's chosen rate per beat) and writes results/paired_analysis.csv: for each quantity and condition, the
mean over seeds, the 95% Student-t half-width (n = number of seeds) and the per-seed values.

  shuffled_*     agent minus a shuffled agent: the agent's own actions permuted at random across the test beats
                 (same rate shares, 200 permutations with a fixed seed, averaged per seed). Tests whether the agent
                 puts its rates on the right beats, beyond how often it uses each rate.
  extra_drop_*   (agent F1 clean - noisy) - (full-rate F1 clean - noisy), in F1 points: does the agent lose more
                 than the fixed full rate as noise increases?
  reward_vs_dec8 agent minus always-lowest-rate (45 Hz, decimation 8), mean normalised reward per beat.
  flops_change   agent's FLOPs saving at this condition minus its saving on clean beats.
  vs_clean_decisions_*  agent minus "clean decisions" (the noisy beats scored at the rates the agent chose for the
                 same beats when clean): VEB F1, SVEB F1, reward. Zero means noise does not hurt through the choices.
  extra_drop_<rate>_*   (fixed <rate> F1 clean - noisy) - (fixed 360 Hz F1 clean - noisy), for 180, 90 and 45 Hz.
  vs_45Hz_*      agent minus fixed 45 Hz: VEB F1, SVEB F1.

F1 and reward follow the authors' definitions (evaluate_me.py F-measure from Sen and Ppr; prepare_RL.py reward
mapped by the environment's normalisation: correct at decimation 8/4/2/1 -> 1/0.5/0/-0.5, wrong -> -1). They match
the per-policy values in each run's progress.csv.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
RATE = {0: "45Hz", 1: "90Hz", 2: "180Hz", 3: "360Hz"}           # action -> sampling rate (360 Hz / decimation)
FLOPS = np.array([3777792, 7555584, 15111168, 30222336], float)  # conv FLOPs at widths 32, 64, 128, 256
REWARD_OK = np.array([1.0, 0.5, 0.0, -0.5])                      # actions 0..3 = decimation 8, 4, 2, 1
N_PERM, PERM_SEED = 200, 12345


def f1(pred, labels, k):
    tp = np.sum((pred == k) & (labels == k))
    sen = tp / max(np.sum(labels == k), 1)
    ppr = tp / max(np.sum(pred == k), 1)
    return 100 * (2 * sen * ppr / (sen + ppr) if sen + ppr else 0.0)


def scores(actions, preds, labels):
    pred = preds[np.arange(len(labels)), actions]
    correct = pred == labels
    return {"VEB_f1": f1(pred, labels, 2), "SVEB_f1": f1(pred, labels, 1),
            "reward": float(np.mean(np.where(correct, REWARD_OK[actions], -1.0))),
            "flops_saving": FLOPS[-1] / FLOPS[actions].mean()}


def ci95(x):
    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def main():
    rng = np.random.default_rng(PERM_SEED)
    per_seed = {}  # (quantity, condition) -> {seed: value}
    for run in sorted(RAW.glob("agent-seed*")):
        seed = int(re.findall(r"seed(\d+)", run.name)[0])
        res = {}
        clean_acts = np.load(run / "per_beat_clean.npz")["agent_actions"].astype(int)
        for f in sorted(run.glob("per_beat_*.npz")):
            cond = f.stem.replace("per_beat_", "")
            z = np.load(f)
            labels, preds, acts = z["labels"].astype(int), z["preds"].astype(int), z["agent_actions"].astype(int)
            agent = scores(acts, preds, labels)
            fixed = {a: scores(np.full_like(acts, a), preds, labels) for a in range(4)}
            dec1, dec8 = fixed[3], fixed[0]
            if cond != "clean":
                cd = scores(clean_acts, preds, labels)
                for k in ("VEB_f1", "SVEB_f1", "reward"):
                    per_seed.setdefault((f"vs_clean_decisions_{k}", cond), {})[seed] = agent[k] - cd[k]
            for k in ("VEB_f1", "SVEB_f1"):
                per_seed.setdefault((f"vs_45Hz_{k}", cond), {})[seed] = agent[k] - dec8[k]
            shuf = [scores(rng.permutation(acts), preds, labels) for _ in range(N_PERM)]
            shuf = {k: np.mean([s[k] for s in shuf]) for k in ("VEB_f1", "SVEB_f1", "reward")}
            res[cond] = (agent, dec1, fixed)
            for k in ("VEB_f1", "SVEB_f1", "reward"):
                per_seed.setdefault((f"shuffled_{k}", cond), {})[seed] = agent[k] - shuf[k]
            per_seed.setdefault(("reward_vs_dec8", cond), {})[seed] = agent["reward"] - dec8["reward"]
        a0, d0, fx0 = res["clean"]
        for cond, (a, d, fx) in res.items():
            if cond == "clean":
                continue
            for k in ("VEB_f1", "SVEB_f1"):
                per_seed.setdefault((f"extra_drop_{k}", cond), {})[seed] = (a0[k] - a[k]) - (d0[k] - d[k])
                for r in (2, 1, 0):  # fixed 180, 90, 45 Hz against fixed 360 Hz
                    per_seed.setdefault((f"extra_drop_{RATE[r]}_{k}", cond), {})[seed] = \
                        (fx0[r][k] - fx[r][k]) - (d0[k] - d[k])
            per_seed.setdefault(("flops_change", cond), {})[seed] = a["flops_saving"] - a0["flops_saving"]

    order = {"clean": 0, **{f"em_{s}dB": i + 1 for i, s in enumerate([24, 18, 12, 6, 0])}}
    rows = []
    for (q, cond), vals in per_seed.items():
        v = [vals[s] for s in sorted(vals)]
        rows.append({"quantity": q, "condition": cond, "mean": np.mean(v), "ci95": ci95(v), "n_seeds": len(v),
                     **{f"seed{s}": vals[s] for s in sorted(vals)}})
    out = pd.DataFrame(rows).sort_values(["quantity", "condition"], key=lambda c: c.map(order) if c.name == "condition" else c)
    out.to_csv(ROOT / "results" / "paired_analysis.csv", index=False, float_format="%.4f")
    print(out[["quantity", "condition", "mean", "ci95"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
