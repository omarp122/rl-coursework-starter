# Stage 0 review: requirements, gaps and the reproduction target

Written 10 December 2026, before any experiment. Sources read in full: the coursework brief (v1.0), report_structure.pdf,
BIOE70077 checklists.pdf, BIOE70077 research workflow.pdf, Demirel et al. (2023), lab8_supplementary.zip, and every file
of github.com/Berken-demirel/AdaptiveSampling-DRL at commit `ef5c35c` (including its saved model weights).
The Coursework support website could not be read from the cloud environment (see gap 9).

## 1. Requirements mapped to the five marking criteria

Items marked **M** are mandatory under Section 4 of the brief: if one is missing, its criterion is marked in the lowest band.

| Criterion (20 marks each) | What it needs in this project | Where it is handled |
|---|---|---|
| 1. Task and contribution | **M** a stated, falsifiable task/hypothesis; **M** a contribution distinct from the original work; motivated by literature or by something seen while reproducing. "Comparing a method against itself under noisy sensing" and "robustness" are explicitly listed as acceptable (brief §5). | Stage 2 design doc, written before the noise runs |
| 2. Method and literature | Full POMDP formulation (s_t, a_t, r_t, G_t, γ), DDQN update, exploration, assumptions; related work by theme in a comparison table; accurate citations. | Report thread; this file lists code-level facts it needs |
| 3. Baseline and design | **M** a working baseline; **M** reproduction (or justified scaled reproduction) of a published result, differences explained; matched budgets; ≥3 seeds; compute and hardware reported. | Stage 1 (this stage) |
| 4. Results and discussion | **M** controlled comparison; **M** quantitative evidence; **M** critical discussion; uncertainty on every comparison; alternative explanations; comparison with literature. | Stage 2–3 |
| 5. Writing and reproducibility | **M** complete paper, 6–12 pages, the 15 elements in order; **M** supplementary zip + public repo at a named commit; every number traceable to raw logs; GenAI acknowledgement in paper and README. | Throughout; `results/raw/`, configs, scripts |

Other "must"s: source paper and repo cited **with the starting commit** (`ef5c35c97e3470705cb898125082e0ee00e9e277`);
open-access data only (MIT-BIH and NSTDB are open, ODC-By); no large datasets in the zip; paper kept out of the public repo
until marked; name, CID and repo link on page 1. The Lab 8 folder is a good model of the expected supplementary
layout and statistics (bootstrap 95% CIs, IQM, per-seed results, a reproducibility table of versions and run times).

## 2. What the authors' code actually does (facts the paper does not state)

1. **The RL environment is offline.** For every beat, the classifier is run once at each of the four rates and a reward
   table is stored (correct at decimation 8, 4, 2, 1 → +1.0, +0.5, 0.0, −0.5; wrong → −1). The agent then steps through
   beats in time order. The next state is the next beat whatever the action, so actions only influence the future through
   the previous action, which is part of the observation. The task is therefore close to a contextual bandit, which fits
   the paper's Table 3 (contextual bandit about as good as DDQN).
2. **"Decimation" is a resize.** The code uses `tf.image.resize` (bilinear interpolation) from 256 to 128/64/32 samples,
   not "keep every Nth sample" as in Sec. 3.2 of the paper.
3. **The released classifier weights do not match the paper's model.** The only checkpoint shipped
   (`saved_models/dana/new_model_true_3`) has the larger `define_my_model_dense` architecture (first conv width 5, 64
   filters, three residual blocks, 1024→256 dense). The scripts and the paper use `define_my_model_dense_2` (first conv
   width 9, stride 2), whose weights (`new_model7_1`) are not in the repository. The two agent weight files load cleanly
   into the authors' DQN (256→128→16(+1)→4).
4. **Pieces are missing or broken.** The dimension-adaptive training function is defined but never called; the script
   that builds the agent's training file from the validation beats is absent; `prepare_RL.py` uses an undefined
   `X_train`; `evaluate_RL.py` scores only the last test beat (`prediction` instead of `predictions`); no random seed is
   set anywhere; `tensorflow_addons` and `pickle5` are discontinued. So the baseline needs a small driver of our own that
   imports the authors' model, agent and replay-buffer classes and reproduces their training loops.
5. **Small paper/code differences.** 146 samples after the R peak (paper: 145); 20 DS100 training records (paper: 22);
   validation = first 20% of beats per record (paper: first 6 min / first 1 min, about the same).
6. **Split.** One classifier is trained once on all DS100 records plus the first 5 min of each DS200 record, and tested on
   the remaining 25 min of each DS200 record. It is a "patient-specific" scheme but **not one model per patient**. The agent
   is trained on the validation beats, which the classifier did not see.

## 3. Gaps and conflicts with the handover plan

1. **Licence (biggest risk).** The authors' repository has no licence file. Brief §6 and the "Before you start" checklist ask
   for a licence that permits academic reuse. Mitigation already in place: we never copy their code;
   `scripts/setup_third_party.py` fetches it at the pinned commit into `third_party/` (git-ignored). Recommended: email
   the authors asking for permission or a licence, and ask Dr Janan whether a pinned, non-redistributed dependency is
   acceptable. State the situation in the paper and README.
2. **No published classifier to evaluate.** Because of fact 3, reproduction means retraining the classifier and the agent.
   This is affordable (see §4) and gives seed variation, which the paper does not report.
3. **Very few S beats.** The authors' split gives 341 S beats for classifier training and 100 for validation/agent
   training (test: 2,340). SVEB sensitivity will vary a lot between seeds. Report per-seed values and bootstrap CIs, and
   do not chase the paper's SVEB numbers exactly.
4. **Noise enters the policy as well as the classifier.** The agent observes the noisy beat. Logging the chosen action per
   beat, plus the oracle best action from the reward table, separates "the policy chose differently" from "the classifier
   got worse at the same rate" (evaluate the clean policy's actions on noisy beats as a control). This is cheap here
   because of fact 1.
5. **Normalisation is not offset-invariant.** Beats are divided by their maximum absolute value, with no filtering or
   baseline removal in the code. The premade NSTDB files also carry a constant offset relative to the clean record
   (−5.12 mV in record 118e06 even in noise-free minutes). How noise is mixed and whether the beat mean is removed must be
   decided explicitly in Stage 2, and the same rule applied to every condition.
6. **SNR definition.** NSTDB defines SNR from the QRS amplitude of the clean signal and the RMS of the noise, not the
   signal power. Our 18 dB and 6 dB mixtures will be checked against 118e18/118e06/119e18/119e06: the data check
   already confirms noise in minutes 5–6, 9–10, … and noise SD doubling per 6 dB (0.276 → 1.095 mV for 118).
7. **Fixed-rate baselines come free.** The adaptive classifier accepts all four rates, so "always 1, 2, 4 or 8", "random
   rate" and "oracle rate" use exactly the same classifier and test beats as the agent: matched budgets by construction.
   The paper's separate fixed-rate CNNs (`dana_MIT_constant.py`) are a second, optional baseline.
8. **Contribution strength.** An evaluation-only robustness study is acceptable (brief §5, and the brief's own worked
   example), but the top band asks for "originality within scope". If time allows after the main results, one simple,
   controlled mitigation (for example a band-pass filter before the beat, as in the brief's example, applied identically to
   every condition) would strengthen Criterion 1. Optional; decide after Stage 2.
9. **Coursework support website.** It is a Google Apps Script page that builds its content in the browser. This
   environment's network policy blocks `script.google.com`, and a text fetch returns an empty page shell, so I could not
   read it. The checklists and workflow PDFs appear to be exports of that site. The brief says it takes precedence where
   they differ. If the site has anything not in the PDFs (band descriptors per criterion, FAQ), paste or upload it.
10. **Repository.** The datasets are committed (≈290 MB). That is fine for GitHub but they must not go in the zip. Only the
    text `.hea` headers differ from PhysioNet's SHA256SUMS (line endings changed on Windows); every `.dat` and `.atr`
    signal/annotation file matches. A `.gitattributes` now stops Git touching them. The starter sits in a sub-folder, so the
    GitHub front page shows no README; flattening it can be done at submission time.
11. **Time.** The workflow's suggested dates put experiments by 11 Dec; we are starting Stage 1 now, so runs must stay small.

## 4. Proposed Stage 1 reproduction target (for the 16 Dec feasibility check)

**Target: Table 1 of Demirel et al., rows "Ours (Baseline–Fs)" and "Ours (Adaptive)"** (VEB and SVEB Acc / Sen / Spe / Ppr
on the 24 DS200 test records), **plus the FLOPs reduction of the adaptive system (7.3× in Fig. 6)**, computed from the
action distribution with the paper's Eq. (4)–(5).

Steps, each with seeds 0–4:
1. Train the adaptive classifier (`define_my_model_dense_2` with the DAP layer, dimension-adaptive training over widths
   32/64/128/256) on the authors' split.
2. Evaluate it at each fixed rate (decimation 1, 2, 4, 8) on the test beats.
3. Build reward tables on the validation beats and train the DDQN agent with the paper's settings (Adam 1e-4, batch 8,
   replay 10^6, ε 1→0.01 over 6 passes, γ = 0.99, hard target update every 100 steps).
4. Evaluate the greedy policy on the test beats: AAMI metrics, action shares, mean FLOPs ratio, and comparison with random
   and oracle rate selection.

**Pass on 16 Dec (qualitative, per brief §7–8):** (a) the classifier at full rate is within a few points of Table 1's
Baseline–Fs accuracy for VEB and SVEB; (b) the agent picks mostly low rates (FLOPs reduction several-fold) while VEB and
SVEB accuracy stay within a few points of full rate; (c) the agent beats random rate selection on reward. Any shortfall is
documented with its likely cause (fact 2–5 above), not tuned away.

**Compute estimate:** classifier ≈ 40k training beats, small 1-D CNN; expected tens of minutes to ~1 h per seed on a laptop
CPU (to be measured), so 5 seeds fit overnight or on Imperial HPC. Agent training is ≈ 6 × 10k steps with batch 8:
minutes per seed.

## 5. Data check (done)

`python scripts/check_data.py` (2.7 s on the cloud CPU) loads all 48 MIT-BIH records and the NSTDB noise and premade
records. Beats in the authors' split (N / S / V): training 38,590 / 341 / 1,788; validation 9,646 / 100 / 412;
test 41,850 / 2,340 / 4,808. Channel 0 is MLII for every record except 114 (V5), as in the authors' code.
Tables: `results/data_check/`.
