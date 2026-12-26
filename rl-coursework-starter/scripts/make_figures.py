"""Tables and figures for the report, built only from the run folders in results/raw/.

    python scripts/make_figures.py            (right-click -> Run also works)

Reads (whatever exists; missing parts are skipped with a note):
  constant-seed*/256constant_new_weight.csv   fixed-rate baseline test results (authors' AAMI output)
  agent-seed*/progress.csv                    agent, fixed rates, random, oracle on clean and noisy test sets
  pilot-adaptive-seed0/progress.csv           pilot validation F1 per epoch
Writes the tables to results/ (CSV, Markdown, LaTeX) and the figures to figures/ (PNG, PDF). Means are over seeds;
"ci95" is the half-width of the 95% Student-t interval, t(0.975, n-1)*s/sqrt(n) (empty with one seed). With only
5 seeds a t-interval is used rather than a bootstrap, which is unreliable at such small n.
Paper values are copied from Demirel et al. 2023, Table 1.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["acc", "sen", "spe", "ppr"]
PAPER = {  # Demirel et al. 2023, Table 1 (percent): VEB then SVEB, each Acc, Sen, Spe, Ppr; FLOPs reduction
    "Baseline-Fs": {"VEB": [98.9, 96.1, 99.2, 93.2], "SVEB": [96.5, 66.5, 98.1, 61.1], "flops_reduction": 1.0},
    "Adaptive": {"VEB": [97.6, 92.1, 98.2, 85.2], "SVEB": [97.2, 62.1, 98.9, 75.2], "flops_reduction": 7.3},
}
# fixed categorical order (colour follows the policy, never its rank)
POLICIES = {"agent": ("DRL agent", "#257de0"), "fixed_dec1": ("Full rate (360 Hz)", "#f47230"),
            "fixed_dec8": ("Lowest rate (45 Hz)", "#00b894"), "random": ("Random rate", "#f2a600"),
            "oracle": ("Oracle (best possible)", "#6a4ce2")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _save(fig, stem):
    """PNG for viewing, PDF (vector) for the report."""
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    fig.savefig(stem.with_suffix(".pdf"))


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def fmt(mean, ci):
    return f"{mean:.1f}" if np.isnan(ci) else f"{mean:.1f} ± {ci:.1f}"


def parse_aami(path):
    """Read the authors' write_AAMI_results text file -> {'VEB': {'acc':..}, 'SVEB': {...}} in percent."""
    out, cls = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line in ("N:", "SVEB:", "VEB:"):
            cls = line[:-1]
            out[cls] = {}
        m = re.match(r"(Sens|Ppr|Spe|Acc): ([\d.]+)", line)
        if cls and m:
            key = {"Sens": "sen", "Ppr": "ppr", "Spe": "spe", "Acc": "acc"}[m.group(1)]
            out[cls][key] = 100 * float(m.group(2))
    return out


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=8, color=INK)
    ax.set_ylabel(ylabel, fontsize=7, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=6.5)


def condition_order(conds):
    noisy = sorted((c for c in conds if c != "clean"), key=lambda c: -float(re.findall(r"(-?\d+)dB", c)[0]))
    return (["clean"] if "clean" in conds else []) + noisy


def label(cond):
    return "clean" if cond == "clean" else re.findall(r"(-?\d+)dB", cond)[0] + " dB"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    p.add_argument("--out", default=str(ROOT / "results"), help="where the tables go")
    p.add_argument("--figures", default=str(ROOT / "figures"), help="where the figures go")
    args = p.parse_args()
    raw, tables = Path(args.raw), Path(args.out)
    figs = Path(args.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    # ---- agent runs: every condition x policy x seed
    frames = []
    for f in sorted(raw.glob("agent-seed*/progress.csv")):
        d = pd.read_csv(f)
        d["seed"] = int(re.findall(r"seed(\d+)", f.parent.name)[0])
        frames.append(d)
    agent = pd.concat(frames, ignore_index=True) if frames else None
    if agent is not None:
        num = [c for c in agent.columns if c not in ("condition", "policy", "seed")]
        g = agent.groupby(["condition", "policy"])[num]
        summary = g.mean().add_suffix("_mean").join(g.agg(ci95).add_suffix("_ci95")).join(
            agent.groupby(["condition", "policy"]).seed.nunique().rename("n_seeds"))
        summary.reset_index().to_csv(tables / "noise_summary.csv", index=False)
        print(f"agent runs: seeds {sorted(agent.seed.unique())}")

        # ---- Table 2: agent vs the same adaptive classifier at the full rate, at every noise level
        rows2 = []
        for cond in condition_order(agent.condition.unique()):
            for pol, name in (("agent", "Adaptive (agent)"), ("fixed_dec1", "Adaptive classifier, full rate")):
                a = agent[(agent.condition == cond) & (agent.policy == pol)]
                row = {"noise": "Clean" if cond == "clean" else label(cond), "policy": name}
                for cls in ("VEB", "SVEB"):
                    for m in METRICS:
                        v = 100 * a[f"{cls}_{m}"]
                        row[f"{cls}_{m}"] = fmt(v.mean(), ci95(v))
                row["n_seeds"] = int(a.seed.nunique())
                rows2.append(row)
        t2 = pd.DataFrame(rows2)
        t2.to_csv(tables / "table2_noise.csv", index=False)
        (tables / "table2_noise.md").write_text(
            "Table 2: classification under electrode-motion noise (test set, %, mean ± 95% CI over seeds). Both rows "
            "use the same adaptive classifier; they differ only in the sampling rate.\n\n"
            + t2.to_markdown(index=False) + "\n")
        t2.to_latex(tables / "table2_noise.tex", index=False)
    else:
        print("no agent runs yet (results/raw/agent-seed*/)")

    # ---- Table 1: reproduction vs paper
    rows = []
    const = [parse_aami(f) for f in sorted(raw.glob("constant-seed*/256constant_new_weight.csv"))]
    for name, paper in PAPER.items():
        row = {"method": name, "source": "paper"}
        for cls in ("VEB", "SVEB"):
            row.update({f"{cls}_{m}": f"{v:.1f}" for m, v in zip(METRICS, paper[cls])})
        row["flops_reduction"] = f"{paper['flops_reduction']:.1f}x"
        rows.append(row)
        ours = {"method": name, "source": "ours"}
        if name == "Baseline-Fs" and const:
            for cls in ("VEB", "SVEB"):
                for m in METRICS:
                    v = [c[cls][m] for c in const]
                    ours[f"{cls}_{m}"] = fmt(np.mean(v), ci95(v))
            ours["flops_reduction"] = "1.0x"
            ours["n_seeds"] = int(len(const))
        elif name == "Adaptive" and agent is not None:
            a = agent[(agent.condition == "clean") & (agent.policy == "agent")]
            for cls in ("VEB", "SVEB"):
                for m in METRICS:
                    v = 100 * a[f"{cls}_{m}"]
                    ours[f"{cls}_{m}"] = fmt(v.mean(), ci95(v))
            ours["flops_reduction"] = fmt(a.flops_reduction_vs_fs.mean(), ci95(a.flops_reduction_vs_fs)) + "x"
            ours["n_seeds"] = int(a.seed.nunique())
        else:
            continue
        rows.append(ours)
    t1 = pd.DataFrame(rows).astype(object).fillna("")
    t1.to_csv(tables / "table1_reproduction.csv", index=False)
    (tables / "table1_reproduction.md").write_text(
        "Table 1 reproduction (test set, %, mean ± 95% CI over seeds). Paper: Demirel et al. 2023, Table 1.\n\n"
        + t1.to_markdown(index=False) + "\n")
    t1.to_latex(tables / "table1_reproduction.tex", index=False)
    print(t1.to_string(index=False))

    if agent is not None:
        conds = condition_order(agent.condition.unique())
        x = np.arange(len(conds))

        # ---- Fig 1: performance vs noise level (small multiples, one y-axis each)
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), sharex=True)
        for ax, (col, title) in zip(axes, [("overall_acc", "Overall accuracy"), ("VEB_f1", "VEB F1"),
                                           ("SVEB_f1", "SVEB F1")]):
            for pol, (name, colour) in POLICIES.items():
                d = agent[agent.policy == pol].groupby("condition")[col]
                m = 100 * d.mean().reindex(conds).values
                e = 100 * d.agg(ci95).reindex(conds).values
                for _, run in agent[agent.policy == pol].groupby("seed"):  # each seed, faint
                    ax.plot(x, 100 * run.set_index("condition")[col].reindex(conds).values, color=colour,
                            linewidth=0.8, alpha=0.3)
                ax.plot(x, m, color=colour, linewidth=1.5, marker="o", markersize=3.5, label=name)
                if not np.all(np.isnan(e)):
                    ax.fill_between(x, m - e, m + e, color=colour, alpha=0.15, linewidth=0)
            style(ax, title, "%")
            ax.set_xticks(x, [label(c) for c in conds])
            ax.set_xlabel("noise level (SNR)", fontsize=7, color=MUTED)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, fontsize=6.5, frameon=False, loc="lower center", ncol=len(names))
        # thin lines: each seed; bold: mean over seeds; band: 95% CI (stated in the paper's caption)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        _save(fig, figs / "fig_performance_vs_snr")
        plt.close(fig)

        # ---- Fig 2: what the agent chooses, and what it costs
        a = agent[agent.policy == "agent"].groupby("condition")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.4))
        shares = [("share_dec8", "45 Hz (lowest)", "#a8cdf5"), ("share_dec4", "90 Hz", "#6aa7ec"),
                  ("share_dec2", "180 Hz", "#257de0"), ("share_dec1", "360 Hz (full)", "#0d4a94")]
        bottom = np.zeros(len(conds))
        for col, name, colour in shares:
            v = 100 * a[col].mean().reindex(conds).values
            ax1.bar(x, v, bottom=bottom, width=0.6, color=colour, edgecolor="white", linewidth=1, label=name)
            bottom += v
        style(ax1, "Sampling rates chosen by the agent", "% of beats")
        ax1.set_xticks(x, [label(c) for c in conds])
        ax1.legend(fontsize=6.5, frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
        m, e = a.flops_reduction_vs_fs.mean().reindex(conds).values, a.flops_reduction_vs_fs.agg(ci95).reindex(conds).values
        ax2.errorbar(x, m, yerr=None if np.all(np.isnan(e)) else e, color="#257de0", linewidth=1.3, marker="o",
                     markersize=3.5, capsize=2)
        ax2.axhline(PAPER["Adaptive"]["flops_reduction"], color=MUTED, linestyle="--", linewidth=1)
        ax2.text(x[0] + 0.15, PAPER["Adaptive"]["flops_reduction"] + 0.1, "paper (clean)", va="bottom", ha="left",
                 fontsize=6.5, color=MUTED)
        style(ax2, "Computation saved vs full rate", "FLOPs reduction (x)")
        ax2.set_xticks(x, [label(c) for c in conds])
        ax2.set_ylim(bottom=0)
        fig.tight_layout()
        _save(fig, figs / "fig_agent_actions_and_flops")
        plt.close(fig)

        # ---- Fig 3: control - does noise hurt through the agent's choices or through the classifier?
        noisy = [c for c in conds if c != "clean"]
        if noisy and (agent.policy == "agent_clean_decisions").any():
            xn = np.arange(len(noisy))
            fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharex=True)
            for ax, (col, title) in zip(axes, [("VEB_f1", "VEB F1"), ("SVEB_f1", "SVEB F1")]):
                for pol, name, colour in [("agent", "agent decides on noisy beats", "#257de0"),
                                          ("agent_clean_decisions", "rates it chose on the clean beats", "#f47230")]:
                    d = agent[agent.policy == pol].groupby("condition")[col]
                    m, e = 100 * d.mean().reindex(noisy).values, 100 * d.agg(ci95).reindex(noisy).values
                    ax.errorbar(xn, m, yerr=None if np.all(np.isnan(e)) else e, color=colour, linewidth=1.3,
                                marker="o", markersize=3.5, capsize=2, label=name)
                style(ax, title, "%")
                ax.set_xticks(xn, [label(c) for c in noisy])
                ax.set_xlabel("noise level (SNR)", fontsize=7, color=MUTED)
            axes[0].legend(fontsize=6.5, frameon=False)
            fig.tight_layout()
            _save(fig, figs / "fig_clean_decision_control")
            plt.close(fig)

    # ---- Fig 4: training curves of the adaptive classifier, every seed (faint), mean (bold), 95% CI (band)
    curves = {}
    for f in sorted(raw.glob("adaptive-seed*/progress.csv")):
        d = pd.read_csv(f).pivot(index="epoch", columns="width", values="f1_mean").mean(axis=1)
        curves[int(re.findall(r"seed(\d+)", f.parent.name)[0])] = d
    if curves:
        c = pd.DataFrame(curves)  # epochs x seeds
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for seed in c.columns:
            ax.plot(c.index, c[seed].rolling(10, min_periods=1).mean(), color="#257de0", linewidth=0.8, alpha=0.3)
        sm = c.rolling(10, min_periods=1).mean()
        m, e = sm.mean(axis=1), sm.apply(ci95, axis=1)
        ax.plot(c.index, m, color="#257de0", linewidth=1.5, label=f"mean of {c.shape[1]} seeds")
        if not e.isna().all():
            ax.fill_between(c.index, m - e, m + e, color="#257de0", alpha=0.15, linewidth=0, label="95% CI")
        style(ax, "Adaptive classifier, validation F1", "mean F1, 4 rates")
        ax.set_xlabel("epoch", fontsize=7, color=MUTED)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        fig.tight_layout()
        _save(fig, figs / "fig_classifier_training")
        plt.close(fig)

    # ---- Fig 5: pilot learning curves (justifies the epoch cap)
    pilot = raw / "pilot-adaptive-seed0" / "progress.csv"
    if pilot.exists():
        d = pd.read_csv(pilot).pivot(index="epoch", columns="width", values="f1_mean").mean(axis=1)
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        ax.plot(d.index, d.values, color="#c9c9c9", linewidth=1, label="each epoch")
        ax.plot(d.index, d.rolling(10).mean().values, color="#257de0", linewidth=1.3, label="10-epoch average")
        ax.plot(d.index, d.cummax().values, color="#f47230", linewidth=1.3, label="best so far (the model kept)")
        style(ax, "Pilot (seed 0), validation F1", "mean F1, 4 rates")
        ax.set_xlabel("epoch", fontsize=7, color=MUTED)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        fig.tight_layout()
        _save(fig, figs / "fig_pilot_validation_f1")
        plt.close(fig)
    print(f"tables -> {tables}\nfigures -> {figs}")


if __name__ == "__main__":
    main()
