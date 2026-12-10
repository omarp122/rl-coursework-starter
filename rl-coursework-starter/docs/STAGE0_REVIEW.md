# Stage 0 review

*10 December 2026. Read in full: the brief, report structure, checklists, workflow, Demirel et al. (2023), the Lab 8 zip,
and the authors' repository at commit `ef5c35c`. The Coursework support website could not be opened from the cloud.*

---

## 1. What the marker needs

**M** = mandatory. If one is missing, that criterion drops to the lowest band.

| Criterion | What we must show |
|---|---|
| **1. Task & contribution** | **M** A falsifiable hypothesis. **M** A contribution clearly separate from the authors' work. |
| **2. Method & literature** | The full RL formulation (states, actions, reward, γ, Double DQN update) and related work grouped by theme. |
| **3. Baseline & design** | **M** A working baseline. **M** A reproduced published result, with differences explained. Five seeds and matched budgets. |
| **4. Results & discussion** | **M** A controlled comparison. **M** Numbers with uncertainty. **M** An honest discussion of what they show. |
| **5. Writing & reproducibility** | **M** A 6–12 page paper. **M** The zip plus a public repo at a named commit. Every number traceable to a log. GenAI use acknowledged. |

---

## 2. What the authors' code really does

| # | Finding | Why it matters |
|---|---|---|
| 1 | The saved classifier is a **bigger network than the paper's**. The paper's weights are not included. | We retrain the classifier and the agent ourselves, with seeds 0–4. |
| 2 | Some code is **missing or broken**: classifier training is never called, the agent's data builder is missing, and evaluation scores one beat. | We write small driver scripts that **import** their classes and never copy them. |
| 3 | The agent's choice **never changes which beat comes next**. | The task is close to a bandit. Logging each choice against the best possible choice is cheap. |
| 4 | "Decimation" is a **bilinear resize**, not "keep every Nth sample". | Report this as a paper/code difference. |
| 5 | **One classifier** is trained on the 100-series records plus the first 5 min of each test patient. | It is not one model per patient. |
| 6 | **No random seeds** are set anywhere. | We set and record them. |

---

## 3. Risks and decisions

| Risk | Plan |
|---|---|
| **No licence** on the authors' repo | Fetch it at a pinned commit and never redistribute it. Omar emails the authors and asks Dr Janan whether this is acceptable. |
| **Few S beats** (341 for training) | SVEB scores will vary between seeds. Report per-seed values and confidence intervals. |
| **Noise affects the agent and the classifier** | Log every action, so the two effects can be separated. |
| **Beat normalisation is not offset-proof** | Fix one noise-mixing rule in Stage 2 and use it for every condition. |
| **SNR definition** | Check our 18 dB and 6 dB mixes against PhysioNet's premade 118/119 records. |

---

## 4. Stage 1 target (for 16 Dec)

**Reproduce Table 1 of the paper (rows *Baseline–Fs* and *Adaptive*) and the 7.3× FLOPs reduction, with 5 seeds.**

1. Train the adaptive classifier.
2. Test it at each fixed rate (×1, ×2, ×4, ×8). These give the fixed-rate baselines for free.
3. Train the DQN agent with the paper's settings.
4. Test the agent: accuracy, the rates it picks, the FLOPs saved, and comparisons with random and best-possible choices.

**It passes if:**
- ✅ the full-rate classifier is within a few points of the paper, and
- ✅ the agent mostly picks low rates while VEB/SVEB accuracy stays close, and
- ✅ the agent beats random rate choice.

**Compute:** each classifier should take under about an hour on a CPU. Each agent should take minutes.

---

## 5. Data check ✅

`python scripts/check_data.py` loads every record in about 3 s.

| Split | N | S | V | Total |
|---|---:|---:|---:|---:|
| Train | 38,590 | 341 | 1,788 | 40,719 |
| Validation | 9,646 | 100 | 412 | 10,158 |
| Test | 41,850 | 2,340 | 4,808 | 48,998 |

- All signal and annotation files match PhysioNet's checksums.
- The noise in the premade records sits in the expected minutes and doubles with every 6 dB.
