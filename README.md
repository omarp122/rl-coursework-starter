# Adaptive ECG Sampling with Deep RL: Robustness to Electrode-Motion Noise

## Coursework task

Demirel et al. (2023) trained a Double DQN agent to choose how finely to sample the ECG (decimation 8, 4,
2 or 1), balancing the cost of arrhythmia-classification accuracy and computation. This project reproduces their clean-data
result (Table 1) and then asks: **does the clean-trained policy stay accurate and efficient when the test ECG contains
electrode-motion noise?** Hypothesis: as SNR falls, the agent's VEB/SVEB F1 drops faster than at the fixed full rate
and its choice of rates. This may cause the FLOPs saving to shift.

## Source paper and repository

- Paper: B. U. Demirel, L. Chen and M. A. Al Faruque, "Data-driven Energy-efficient Adaptive Sampling Using Deep
  Reinforcement Learning", ACM Trans. Comput. Healthcare 4(3), article 19, 2023. https://doi.org/10.1145/3598301
- Repository: https://github.com/Berken-demirel/AdaptiveSampling-DRL
- Version you built from: commit `ef5c35c97e3470705cb898125082e0ee00e9e277` (21 January 2023)
- Licence: none stated; use for this coursework confirmed acceptable by the module supervisor

## My contribution

The authors only tested on clean ECG. I take the same clean-trained agent and test it, without retraining or changing the architecture, on MIT-BIH beats with electrode-motion noise from NSTDB added at 0 - 24DB. 

Everything in `third_party/AdaptiveSampling-DRL/` is unchanged from the repository above. Their scripts are run as
written. My code calls them and adds shims only for libraries that changed since 2023 (`tensorflow_addons` →
`keras.metrics.F1Score`, `pickle5` → `pickle`, Keras 3 file names), as listed at the top of each file.

- **Reproduction wrappers:**
  - `scripts/prepare_data.py` runs their data preparation.
  - `src/adaptive_classifier.py` runs their adaptive CNN training, with per-epoch logging and checkpoint/resume.
  - `src/constant_baseline.py` runs their fixed-rate CNNs.
  - `src/agent_pipeline.py` runs their reward tables, DQN training and evaluation.
- **Contribution (my own):**
  - `scripts/prepare_noise.py` adds NSTDB electrode-motion noise at 24, 18, 12, 6 and 0 dB, using NSTDB's SNR
    definition, checked against its premade records (`results/data_check/snr_calibration.csv`).
  - In `src/agent_pipeline.py`: the noisy test conditions, the comparison policies (fixed rates, random, oracle) and
    the clean-decision control (noisy beats scored at the rates chosen on the clean beats).
  - `configs/noise.yaml` and `configs/agent.yaml`.
- **Infrastructure:**
  - `src/run_experiment.py` and `scripts/run_all.py`, adapted from the starter.
  - `scripts/make_figures.py`.
  - `scripts/hpc/`: Imperial CX3 PBS jobs.

## Installation

```
conda create -n ecgrl python=3.11
conda activate ecgrl
pip install -r requirements.txt
```

The reported runs used Python 3.11.18, numpy 2.4.6, tensorflow 2.22.0, keras 3.16.0, torch 2.15.0, scikit-learn
1.9.1 and wfdb 6.3.0. Each run records its versions in `results/raw/<run>/metadata.json`. On CX3,
`bash scripts/hpc/setup.sh` does the same.

## Data and environment setup

- MIT-BIH Arrhythmia Database v1.0.0, https://physionet.org/content/mitdb/1.0.0/, in `data/raw/mitdb/`
- MIT-BIH Noise Stress Test Database v1.0.0 (record `em`), https://physionet.org/content/nstdb/1.0.0/, in `data/raw/nstdb/`

```
python scripts/prepare_data.py     # authors' beat extraction and DS100/DS200 split -> data/processed/all_data.pickle
python scripts/prepare_noise.py    # noisy test sets -> data/processed/noisy/em_<snr>dB.pickle
```

The environment is the authors' offline one. Each step is one heartbeat, and the reward is set by whether the
classifier is correct at the chosen rate.

## Running the experiments

| Experiment | Command | Seeds |
|---|---|---|
| Pilot (epoch budget) | `python src/run_experiment.py --config configs/pilot_adaptive.yaml --seed 0` | 0 |
| Baseline: fixed-rate CNNs | `python src/run_experiment.py --config configs/constant.yaml --seed 0` | 0, 1, 2, 3, 4 |
| Baseline: adaptive classifier | `python src/run_experiment.py --config configs/adaptive.yaml --seed 0` | 0, 1, 2, 3, 4 |
| Agent, clean + noisy tests | `python src/run_experiment.py --config configs/agent.yaml --seed 0` | 0, 1, 2, 3, 4 |
| Everything | `python scripts/run_all.py --seeds 0 1 2 3 4 --configs configs/constant.yaml configs/adaptive.yaml configs/agent.yaml` | |

On CX3, `bash scripts/hpc/submit_main.sh` queues all of these, with the agent waiting for the classifiers. A run that
stops resumes from its last epoch. The hyperparameters of each condition are in its configuration file in `configs/`.
The paper's 500 epochs were kept, because the pilot was still improving at epoch 150 (`figures/fig_pilot_validation_f1`).

## Expected runtime and hardware

Imperial CX3, AMD EPYC 7742 CPU nodes, no GPU.

| Run | Cores | Time per seed |
|---|---|---|
| Adaptive classifier, 500 epochs | 8 | 7.9–10.1 h |
| Fixed-rate CNNs | 4–8 | 3.9–7.9 h |
| Agent | 4 | about 6 min |
| Data and noise preparation | 1 | a few minutes |

Seeds ran in parallel when CX3 had space. Core counts were chosen from `results/benchmark/`. Each run records its
wall-clock time, hardware and PBS job ID in `results/raw/<run>/metadata.json`.

## Regenerating the figures and tables

```
python scripts/make_figures.py
```

reads every completed run in `results/raw/` and writes:

| Output | File |
|---|---|
| Table 1 reproduction vs paper (mean ± 95% t-interval, 5 seeds) | `results/table1_reproduction.{md,tex,csv}` |
| Table 2: agent vs adaptive classifier at full rate, every noise level | `results/table2_noise.{md,tex,csv}` |
| Every condition × policy × metric | `results/noise_summary.csv` |
| Paired per-seed analyses (shuffled-agent control, clean-decision control, extra drop vs 360 Hz, agent vs 45 Hz, reward, FLOPs change); `python scripts/paired_analysis.py` | `results/paired_analysis.csv` |
| Performance vs SNR (each seed, mean, 95% CI) | `figures/fig_performance_vs_snr.{pdf,png}` |
| Agent's rate choices and FLOPs saving vs SNR | `figures/fig_agent_actions_and_flops.{pdf,png}` |
| Clean-decision control | `figures/fig_clean_decision_control.{pdf,png}` |
| Classifier training curves, 5 seeds | `figures/fig_classifier_training.{pdf,png}` |
| Pilot learning curve | `figures/fig_pilot_validation_f1.{pdf,png}` |
| Example beats at 360 and 45 Hz, clean and 12 dB; `python scripts/example_beats.py` | `figures/fig_example_beats.{pdf,png}` |
| Data and code checks (noise and beat spectra, validation beats per record, BatchNorm statistics); `python scripts/data_checks.py` | `results/data_check/*.csv` |

## Known limitations

- **One noise type.** Only electrode-motion noise from a single NSTDB recording was added, and only to test beats.
  The classifier and agent never see noise in training, by design.
- **Five seeds.** One seed's agent (seed 3) chose decimation 4 almost everywhere (4.1× FLOPs saving, against 7.1–8.0×
  for the others), so the FLOPs interval is wide.
- **Paper text vs released code.** The released code was used unchanged: PyTorch default weight initialisation rather
  than "unit standard deviation", and 6 exploring passes plus a 7th greedy pass that still updates the network.
- **Library versions.** Newer libraries than the authors' required the compatibility shims listed above.
- **Thread count in early runs.** The pilot and first benchmark ran single-threaded, because CX3 presets
  `OMP_NUM_THREADS=1`. This changed their run time, not their results.
- **Copies of incomplete runs are kept.** Folders ending `-incomplete-<time>` in `results/raw/` are runs that stopped
  and were restarted. They are not used in the results.

## Generative AI acknowledgement and collaboration

I used ChatGPT GPT-6 (OpenAI, https://chatgpt.com) for idea support (brainstorming, outlining, concept breakdown).
I used Claude Code (Claude Opus 5.5 and 5.6, Anthropic, https://claude.com/product/claude-code) for coding, drafting and
assisting with written descriptions. I used Paperpal (web version, Cactus Communications, https://paperpal.com/) for
research support (citations, references, summaries). I confirm that the submitted work is my own and that every
reported result comes from logged runs: my own runs.

## Citation and licence

Demirel, Chen and Al Faruque (2023), above. The authors' repository has no licence; it is used with the supervisor's
confirmation. MIT-BIH Arrhythmia and Noise Stress Test Databases: Moody and Mark (2001), Moody, Muldrow and Mark
(1984), and Goldberger et al. (2000), PhysioNet, ODC-By 1.0. See LICENSE_NOTES.md.

## Folder structure

```
configs/          one configuration file per experimental condition (plus pilot, smoke test and benchmark)
src/              run_experiment.py runs one condition for one seed; wrappers around the authors' code
scripts/          prepare_data.py, prepare_noise.py, run_all.py, make_figures.py; hpc/ holds the CX3 PBS jobs
results/raw/      one folder per run: config.yaml, metadata.json, progress.csv, weights and outputs
results/          tables made from the raw results; data_check/ and benchmark/
figures/          the figures as they appear in the paper
data/raw/         MIT-BIH Arrhythmia and Noise Stress Test databases (PhysioNet)
third_party/      the authors' repository, unchanged
```
