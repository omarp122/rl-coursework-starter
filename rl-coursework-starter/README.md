# Robustness of Deep RL-Based Adaptive ECG Sampling Under Measurement Noise

Work in progress (BIOE70077 coursework). Current stage: reproducing the baseline of Demirel et al. (2023).

**Quick start**

```
pip install -r requirements.txt
python scripts/prepare_data.py
```

## Coursework task

_The question your project answers, in one or two sentences, and your hypothesis._

## Source paper and repository

- Paper: B. U. Demirel, L. Chen and M. A. Al Faruque, "Data-driven Energy-efficient Adaptive Sampling Using Deep
  Reinforcement Learning," ACM Transactions on Computing for Healthcare, vol. 4, no. 3, article 19, 2023.
  https://doi.org/10.1145/3598301
- Repository: https://github.com/Berken-demirel/AdaptiveSampling-DRL
- Version built from: commit `ef5c35c97e3470705cb898125082e0ee00e9e277` (21 January 2023)
- Licence: none stated in the repository. The module supervisor confirmed that using it for this coursework is
  acceptable. It is included unchanged in `third_party/AdaptiveSampling-DRL/` (the commit above, without its `.git` folder).

## My contribution

_What is yours, separated from inherited code. For example: "src/noisy_observations.py and the noise levels in
configs/ are my own. Everything in third_party/ is unchanged from [repository] at commit abc1234, except
third_party/ppo.py, where I changed lines 80 to 95 to ..."_

## Installation

_Exact package versions and the commands to install them, for example:_

```
conda create -n coursework python=3.11
conda activate coursework
pip install -r requirements-lock.txt
```

_Record the versions you used with `pip freeze > requirements-lock.txt`._

## Data and environment setup

- MIT-BIH Arrhythmia Database v1.0.0, https://physionet.org/content/mitdb/1.0.0/ (ODC-By 1.0), unpacked to
  `data/raw/mitdb/mitdb-1.0.0/mit-bih-arrhythmia-database-1.0.0/`
- MIT-BIH Noise Stress Test Database v1.0.0, https://physionet.org/content/nstdb/1.0.0/ (ODC-By 1.0), unpacked to
  `data/raw/nstdb/mit-bih-noise-stress-test-database-1.0.0/mit-bih-noise-stress-test-database-1.0.0/`

`python scripts/prepare_data.py` runs the authors' `data_prep_MIT-BIH_beat.py` unchanged on these files and writes
`data/processed/all_data.pickle` (about 40 s on a CPU). It also prints the beat counts and checks the NSTDB records load.

## Running the experiments

In PyCharm, right-click a script and choose Run. Every run is saved in `results/raw/<name>-seed<k>/`
(config, metadata with versions, hardware and run time, `progress.csv`, and weights). A run that stops
part-way saves a checkpoint after every epoch; running the same script again continues it.

| Step | Script | Config | Seeds |
|---|---|---|---|
| Prepare data (authors' script) | `scripts/prepare_data.py` | | |
| Check the pipeline works (1 min) | `scripts/run_smoke_test.py` | `configs/smoke_adaptive.yaml` | 0 |
| Pilot: epochs needed by the adaptive classifier | `scripts/run_pilot.py` | `configs/pilot_adaptive.yaml` | 0 |

The hyperparameters of each condition are in its configuration file in `configs/`.

### On Imperial's CX3 cluster

From the project folder (`~/rl-coursework-starter/rl-coursework-starter`), submit a job with `qsub`, for example
`qsub hpc/pilot.pbs`, and check it with `qstat -u $USER`. Each job loads the `ecgrl` conda environment
(`hpc/env.sh`) and runs the same script as the PyCharm right-click. The job scripts are `hpc/prepare_data.pbs`,
`hpc/smoke_test.pbs` and `hpc/pilot.pbs`. A job that hits its time limit can be submitted again, and it
continues from its checkpoint.

## Expected runtime and hardware

_For example: each run takes about 20 minutes on a Colab T4 GPU, and the full set of 10 runs about 3.5 hours.
Each run records its wall-clock time and hardware in results/raw/<run>/metadata.json._

## Regenerating the figures and tables

```
python scripts/make_figures.py
```

reads every completed run in `results/raw/` and writes `figures/learning_curves.pdf` (and `.png`),
`results/summary.csv` and `results/summary.tex`.

_List every figure and table in the paper and the command that makes it._

## Known limitations

_What this study does not establish, and anything that did not work._

## Generative AI acknowledgement and collaboration

_Each tool's name and version, its publisher, its URL or access route, and what you used it for, followed by a
statement that the submitted work is your own and that every reported result comes from your own logged runs
(Section 14 of the brief). Name any agent, plugin or MCP server you used. Say who you collaborated with, what was
shared and what you each did independently._

## Citation and licence

_Citations for the paper, repository, environments and data you reused, and their licences. See LICENSE_NOTES.md._

## Folder structure

```
configs/          one configuration file per experimental condition
src/              training code (run_experiment.py runs one condition for one seed)
scripts/          run_all.py runs every condition and seed; make_figures.py makes the figures and tables
results/raw/      one folder per run: config.yaml, metadata.json, progress.csv
results/          summary.csv and summary.tex, made from the raw results
figures/          the figures as they appear in the paper
```
