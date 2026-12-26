"""RL agent for one seed: reward tables, the authors' DQN training, and evaluation on clean and noisy test beats.

Called by src/run_experiment.py as train(params, seed, log), after the adaptive classifier of the same seed
(results/raw/<classifier_run>-seed<k>/best.weights.h5) has been trained.

What is the authors' code (third_party/AdaptiveSampling-DRL), used unchanged:
  * the classifier (models.define_my_model_dense_2) and the reward rule give_me_reward (prepare_RL.py):
    decimation 8/4/2/1 if the beat is classified correctly at that rate, -10 otherwise;
  * DRL/src/DQL_trainer.py (Double DQN training on the validation beats, settings from DRL/configs/DQL.yaml);
  * DRL/src/experiment.py (greedy policy on the test beats; it writes the chosen action for every beat);
  * evaluate_me.compute_AAMI_performance_measures (Acc, Sen, Spe, Ppr per class).
What is ours:
  * building the reward-table files the trainer expects ([beats, labels, rewards] per record), which the
    repository's prepare_RL.py does only for the test set and then fails (it uses an undefined X_train);
  * running experiment.py once per noise condition, and scoring every policy with the same predictions:
    the agent, fixed rates (1, 2, 4, 8), random rates, the best possible rate per beat ("oracle"), and a control that
    applies the rates the agent chose on the clean beats to the noisy beats (separates "the agent chose differently"
    from "the classifier got worse at the same rate");
  * FLOPs per beat (paper Eq. 4).
"""
import contextlib
import io
import json
import pickle
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import authors  # noqa: E402

ROOT = authors.ROOT
WIDTHS = [32, 64, 128, 256]          # action 0..3 -> decimation 8, 4, 2, 1 (authors' Environment.decimation_reward)
DECIMATION = [256 // w for w in WIDTHS]
NORM_REWARD = {8: 1.0, 4: 0.5, 2: 0.0, 1: -0.5, -10: -1.0}  # authors' Environment.norm_reward


def _seed_everything(seed):
    import tensorflow as tf
    import torch
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    torch.manual_seed(seed)


def _classify_all_widths(model, beats, tf):
    """Predicted class of every beat at each of the 4 widths: array [n_beats, 4] (column = action)."""
    preds = np.zeros((len(beats), len(WIDTHS)), dtype=np.int8)
    X = beats.astype("float32")[:, :, None, None]
    for a, w in enumerate(WIDTHS):
        Xw = tf.image.resize(X, (w, 1))  # the authors' "decimation" (prepare_RL.py, evaluate_RL.py)
        logits = np.concatenate([model(chunk, training=False).numpy()
                                 for chunk in np.array_split(Xw, max(1, len(X) // 2000))])
        preds[:, a] = np.argmax(logits, 1)
    return preds


def _reward_table_part(model, part, give_me_reward, tf):
    """Authors' format for the RL environment: per record [beats, labels, rewards[n, 4]]; plus predictions."""
    out, all_preds = [], []
    for beats, labels in ((p[0], p[1]) for p in part):
        preds = _classify_all_widths(model, beats, tf)
        rewards = np.stack([give_me_reward(256 / w, labels, preds[:, a]) for a, w in enumerate(WIDTHS)], axis=1)
        out.append([beats, labels, rewards])
        all_preds.append(preds)
    return out, np.concatenate(all_preds)


def _write_dql_config(work, train_path, eval_path, seed):
    cfg = yaml.safe_load((authors.DRL_SRC.parent / "configs" / "DQL.yaml").read_text(encoding="utf-8"))
    cfg.update(data_train_path=str(train_path), data_eval_path=str(eval_path),
               policy_model_save_path=str(work / "model") + "/", experiments_save_path=str(work / "eval") + "/",
               seed=seed)
    (work / "configs").mkdir(parents=True, exist_ok=True)
    (work / "configs" / "DQL.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def _run_authors(script, work, stdout_file):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        authors.run_script(authors.DRL_SRC / script, cwd=work)
    with open(stdout_file, "a", encoding="utf-8") as f:
        f.write(f"===== {script}\n{buf.getvalue()}\n")


def _score(policy, condition, actions, preds, labels, rewards_table, flops, compute_aami, log, summary):
    pred = preds[np.arange(len(labels)), actions]
    pm = compute_aami(pred, labels)
    shares = np.bincount(actions, minlength=4) / len(actions)
    mean_flops = float(np.mean(np.asarray(flops)[actions]))
    reward = float(np.mean([NORM_REWARD[int(r)] for r in rewards_table[np.arange(len(labels)), actions]]))
    row = {"condition": condition, "policy": policy, "beats": len(labels), "overall_acc": pm.Overall_Acc,
           "mean_reward": reward, "mean_flops": mean_flops, "flops_reduction_vs_fs": flops[-1] / mean_flops,
           **{f"share_dec{d}": s for d, s in zip(DECIMATION, shares)}}
    for name, k in (("N", 0), ("SVEB", 1), ("VEB", 2)):
        row.update({f"{name}_acc": pm.Acc[k], f"{name}_sen": pm.Recall[k], f"{name}_spe": pm.Specificity[k],
                    f"{name}_ppr": pm.Precision[k], f"{name}_f1": pm.F_measure[k]})
    log(**row)
    summary.append(row)


def train(params, seed, log):
    import tensorflow as tf
    authors.install_pickle5_shim()
    _seed_everything(seed)
    out = Path(params["run_dir"])
    work = out / "work"                      # large intermediate files; deleted at the end
    work.mkdir(parents=True, exist_ok=True)
    stdout_file = out / "authors_stdout.txt"

    # --- the trained classifier of this seed (authors' model) ---
    sys.path.insert(0, str(authors.AUTHORS))
    from models import define_my_model_dense_2
    from evaluate_me import compute_AAMI_performance_measures
    weights = ROOT / "results" / "raw" / f"{params['classifier_run']}-seed{seed}" / "best.weights.h5"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found: train the classifier for seed {seed} first")
    model = define_my_model_dense_2((None, None, 1), 3)
    model.load_weights(str(weights))
    flops = [authors.conv_flops(model, w) for w in WIDTHS]

    ns = {"np": np}
    give_me_reward = authors.load_function(authors.AUTHORS / "prepare_RL.py", "give_me_reward", ns)

    # --- reward tables: validation beats train the agent (paper Sec. 4.2); test sets evaluate it ---
    with open(ROOT / "data" / "processed" / "all_data.pickle", "rb") as f:
        _, valid_part, test_part = pickle.load(f)
    conditions = {"clean": test_part}
    noise_dir = ROOT / "data" / "processed" / "noisy"
    for snr in params.get("snr_db", []):
        with open(noise_dir / f"{params['noise_record']}_{snr}dB.pickle", "rb") as f:
            conditions[f"{params['noise_record']}_{snr}dB"] = pickle.load(f)[2]

    train_tables, _ = _reward_table_part(model, valid_part, give_me_reward, tf)
    with open(work / "rl_train.pickle", "wb") as f:
        pickle.dump(train_tables, f, protocol=pickle.HIGHEST_PROTOCOL)
    eval_files, per_cond = {}, {}
    for cond, part in conditions.items():
        tables, preds = _reward_table_part(model, part, give_me_reward, tf)
        eval_files[cond] = work / f"rl_eval_{cond}.pickle"
        with open(eval_files[cond], "wb") as f:
            pickle.dump(tables, f, protocol=pickle.HIGHEST_PROTOCOL)
        per_cond[cond] = {"preds": preds, "labels": np.concatenate([t[1] for t in tables]),
                          "rewards": np.concatenate([t[2] for t in tables])}
        print(f"reward tables ready: {cond}")

    # --- authors' DQN training (DQL_trainer.py), then their greedy evaluation (experiment.py) per condition ---
    cfg = _write_dql_config(work, work / "rl_train.pickle", eval_files["clean"], seed)
    _seed_everything(seed)
    _run_authors("DQL_trainer.py", work, stdout_file)
    model_name = f"{cfg['name']}_lr{cfg['learning_rate_max']}_bs{cfg['replay_batch_size']}_trial{cfg['num_trials']}"
    model_name = model_name.replace(".", "_")
    shutil.copy(work / "model" / f"{model_name}.pkl", out / "agent.pkl")
    for png in (work / "results" / "train").glob("*.png"):
        shutil.copy(png, out / png.name)

    actions = {}
    for cond, path in eval_files.items():
        _write_dql_config(work, work / "rl_train.pickle", path, seed)
        (work / "results" / "eval").mkdir(parents=True, exist_ok=True)
        _run_authors("experiment.py", work, stdout_file)
        actions[cond] = np.load(work / "results" / "eval" / f"{model_name}_action_trajectory.npy").astype(int)

    # --- score every policy on every condition with the same predictions ---
    rng = np.random.default_rng(seed)
    summary = []
    for cond, d in per_cond.items():
        n = len(d["labels"])
        assert len(actions[cond]) == n, "the agent must act once per test beat"
        policies = {"agent": actions[cond],
                    **{f"fixed_dec{dec}": np.full(n, a) for a, dec in enumerate(DECIMATION)},
                    "random": rng.integers(0, 4, n),
                    "oracle": np.argmax(d["rewards"], axis=1)}  # authors' "optimal action"
        if cond != "clean":
            policies["agent_clean_decisions"] = actions["clean"]
        for policy, acts in policies.items():
            _score(policy, cond, acts, d["preds"], d["labels"], d["rewards"], flops,
                   compute_AAMI_performance_measures, log, summary)
        np.savez_compressed(out / f"per_beat_{cond}.npz", labels=d["labels"].astype(np.int8), preds=d["preds"],
                            agent_actions=actions[cond].astype(np.int8))

    (out / "flops.json").write_text(json.dumps(dict(zip(map(str, WIDTHS), flops)), indent=2), encoding="utf-8")
    if not params.get("keep_work_files"):
        shutil.rmtree(work)
    clean_agent = next(r for r in summary if r["condition"] == "clean" and r["policy"] == "agent")
    return {"clean_agent_flops_reduction": clean_agent["flops_reduction_vs_fs"],
            "clean_agent_VEB_acc": clean_agent["VEB_acc"], "clean_agent_SVEB_acc": clean_agent["SVEB_acc"]}
