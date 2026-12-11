# Robustness of Deep RL-Based Adaptive ECG Sampling Under Measurement Noise

BIOE70077 coursework. It reproduces the adaptive-sampling result of Demirel et al. (2023) on MIT-BIH, then tests
whether the clean-trained policy still works when the test ECG contains electrode-motion noise.

## Question and design (fixed before the main runs)

- **Question.** The DRL agent picks a sampling rate per heartbeat (decimation 8, 4, 2 or 1). It was trained on
  clean beats. How do its accuracy and its savings change when the test beats are noisy?
- **Hypothesis.** As noise increases, the agent's VEB and SVEB F1 fall faster than at the full fixed rate, and
  its share of low rates changes, so its FLOPs saving changes too.
- **Independent variable.** SNR of NSTDB electrode-motion (`em`) noise added to the test beats: 24, 18, 12, 6,
  0 dB. The clean test set is the control.
- **Dependent variables.** Overall accuracy and AAMI VEB/SVEB accuracy, sensitivity, specificity, PPV and F1;
  the share of beats at each rate; FLOPs reduction versus the full rate.
- **Comparators.** The same classifier at fixed rates (dec 1 and dec 8), a random rate, and an oracle (the best
  rate per beat, an upper bound).
- **Control.** "Clean decisions" scores the noisy beats at the rates the agent chose on the clean beats. It
  separates harm caused by the agent's choices from harm caused by the classifier.
- **Seeds.** 0–4 for every model. Tables give the mean ± 95% t-interval over seeds.
- **Unchanged from the paper.** Architectures, hyperparameters, data split and reward. The policy is never
  retrained on noise.
- **Reduced scale.** The adaptive classifier trains for a capped number of epochs (the paper uses 500), chosen
  from the pilot run (see "Epoch cap"). The fixed-rate baselines keep the authors' 500 epochs with early stopping.

## Source paper and repository

- **Paper.** B. U. Demirel, L. Chen and M. A. Al Faruque, "Data-driven Energy-efficient Adaptive Sampling Using
  Deep Reinforcement Learning", ACM Trans. Comput. Healthcare 4(3), 19, 2023. https://doi.org/10.1145/3598301
- **Code.** https://github.com/Berken-demirel/AdaptiveSampling-DRL at commit
  `ef5c35c97e3470705cb898125082e0ee00e9e277`, included unchanged in `third_party/AdaptiveSampling-DRL/`.
- **Licence.** None is stated. The module supervisor confirmed that use for this coursework is acceptable.

## What is mine and what is theirs

Everything in `third_party/` is the authors' code and is not modified. Their scripts run as written, and our
code only calls them.

| File | What it does |
|---|---|
| `scripts/prepare_data.py` | runs their `data_prep_MIT-BIH_beat.py` on the local PhysioNet files |
| `scripts/prepare_noise.py` (mine) | adds NSTDB `em` noise at a set SNR, using NSTDB's own SNR definition, checked against NSTDB's premade records, then runs their data prep |
| `src/adaptive_classifier.py` | runs their `dimension_adaptive_training` (adaptive CNN), adds per-epoch logging and checkpoint/resume |
| `src/constant_baseline.py` | runs their `dana_MIT_constant.py` (fixed-rate CNNs) with compatibility shims for current libraries |
| `src/agent_pipeline.py` | builds their reward tables, trains their DQN (`DQL_trainer.py`), runs their `experiment.py`; the noisy test sets, comparator policies and clean-decision control are mine |
| `src/run_experiment.py`, `scripts/run_all.py`, `scripts/make_figures.py`, `hpc/` | run logging, resuming, figures and cluster jobs |

The compatibility shims cover libraries that changed after 2023: `tensorflow_addons` is replaced by
`keras.metrics.F1Score`, `pickle5` by `pickle`, and the Keras 3 file names. Each one is documented at the top of
the file that uses it.

## Data

- MIT-BIH Arrhythmia Database v1.0.0, https://physionet.org/content/mitdb/1.0.0/ (ODC-By 1.0), in `data/raw/mitdb/`.
- MIT-BIH Noise Stress Test Database v1.0.0, https://physionet.org/content/nstdb/1.0.0/ (ODC-By 1.0), in `data/raw/nstdb/`.

Processed beats go to `data/processed/` and are not committed, because they are rebuilt by the prepare scripts.

## Running it (Imperial CX3)

Log in with `ssh <user>@login.cx3.hpc.imperial.ac.uk` and go to the project folder. The login node only queues
jobs; all training runs on compute nodes through PBS.

| Step | Command | What it runs | Time |
|---|---|---|---|
| 1. One-time setup | `bash hpc/setup.sh` | conda env `ecgrl` (Python 3.11) + `requirements.txt` | ~15 min |
| 2. Pilot | `bash hpc/submit_pilot.sh` | data prep → smoke test + pilot (seed 0, 150 epochs) | 5–10 h |
| 3. Main runs | `bash hpc/submit_main.sh` | noisy test sets; adaptive classifier and fixed-rate baselines, seeds 0–4 in parallel; then the agent | see below |
| 4. Results to GitHub | `bash hpc/push_results.sh` | commits `results/` only | seconds |
| 5. Tables and figures | `python scripts/make_figures.py` | reads `results/raw/`, writes `results/tables/` and `results/figures/` | seconds |

Check jobs with `qstat -u $USER` (Q = waiting, R = running). Each run writes to `results/raw/<name>-seed<k>/`:
- `config.yaml`;
- `metadata.json` (versions, CPU/GPU, RAM, cores, PBS job ID, wall-clock time);
- `progress.csv`;
- weights.

A job that hits its time limit can be submitted again, and it resumes from its last finished epoch.

Locally (PyCharm), the same steps are available by right-clicking `scripts/run_smoke_test.py`, `scripts/run_pilot.py`
or `scripts/run_all.py`.

## Epoch cap

_To be filled in from the pilot (`results/figures/fig_pilot_validation_f1.png`): the epoch at which validation F1
stops improving, and the cap chosen._

## Outputs

| Output | File |
|---|---|
| Table 1 reproduction vs paper | `results/tables/table1_reproduction.md` |
| All conditions × policies (mean, CI) | `results/tables/noise_summary.csv` |
| Performance vs SNR | `results/figures/fig_performance_vs_snr.png` |
| Agent's chosen rates and FLOPs saving vs SNR | `results/figures/fig_agent_actions_and_flops.png` |
| Clean-decision control | `results/figures/fig_clean_decision_control.png` |
| Pilot learning curves | `results/figures/fig_pilot_validation_f1.png` |
| SNR calibration check against NSTDB | `results/data_check/snr_calibration.csv` |

## Generative AI acknowledgement

_To be completed by the author: tools and versions used (including Claude Code, Anthropic), what they were used
for, and a statement that all reported results come from the logged runs in `results/raw/`._

## Licences

See `LICENSE_NOTES.md`.
