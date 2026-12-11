"""Train the authors' adaptive (DAP) ECG classifier with the authors' own training function.

Called by src/run_experiment.py as train(params, seed, log). Nothing here re-implements the method:
  * the model is define_my_model_dense_2 from third_party/AdaptiveSampling-DRL/models.py (the paper's model);
  * the training loop is dimension_adaptive_training from third_party/AdaptiveSampling-DRL/evaluate_RL.py,
    taken from that file's source text unchanged. (That file cannot be imported as a whole: its top level
    runs an evaluation that needs files the repository does not include.)
  * the class weights are computed as in the authors' dana_MIT_constant.py ("balanced", rounded to 2 decimals).

Our additions are only:
  * seeding (the authors set no seed);
  * a stand-in for tensorflow_addons.metrics.F1Score (the package is discontinued), using keras.metrics.F1Score,
    which computes the same per-class F1. It also records each validation F1 the training function computes, so
    we can log the validation curve per epoch without editing the authors' loop;
  * checkpoints, so an interrupted run can continue (see _Checkpoint). The authors' loop is still run unchanged:
    we only hand it (a) an Adam optimiser restored from the checkpoint, (b) a `range` that starts at the next
    unfinished epoch, and (c) a best-model save that compares against the best score of the whole run, not just
    of the resumed part. A resumed run is not bit-identical to an uninterrupted one (the data shuffling order
    after the restart differs), which is recorded in metadata.json.
"""
import ast
import contextlib
import io
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ROOT / "third_party" / "AdaptiveSampling-DRL"
DATA = ROOT / "data" / "processed" / "all_data.pickle"


class _F1Record:
    """Logs every validation F1 vector the authors' loop computes (one per width, each epoch), as it happens."""

    def __init__(self, log, widths, first_epoch=0, elapsed_before=0.0, on_epoch_end=None):
        self.log, self.widths, self.n = log, widths, first_epoch * len(widths)
        self.start = time.perf_counter() - elapsed_before
        self.on_epoch_end = on_epoch_end
        self.epoch_scores = []

    def elapsed(self):
        return round(time.perf_counter() - self.start, 1)

    def add(self, f1):
        epoch, w = divmod(self.n, len(self.widths))
        self.n += 1
        self.log(epoch=epoch, width=self.widths[w], decimation=256 // self.widths[w], f1_N=f1[0], f1_S=f1[1],
                 f1_V=f1[2], f1_mean=float(np.mean(f1)),
                 elapsed_s=self.elapsed())
        self.epoch_scores.append(float(np.mean(f1)))
        if w == len(self.widths) - 1:
            self.log.flush()  # keep progress.csv current, so a long run can be inspected while it trains
            self.current_epoch, self.current_score = epoch, float(np.mean(self.epoch_scores))
            self.epoch_scores = []
            if self.on_epoch_end:
                self.on_epoch_end(epoch)


class _Checkpoint:
    """Everything needed to continue a run after the last finished epoch, kept in <run>/checkpoint/."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir) / "checkpoint"
        self.state_file = self.dir / "state.json"

    def load(self):
        if not self.state_file.exists():
            return None
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def save_state(self, state):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)

    def save(self, model, optimizer, state):
        self.dir.mkdir(parents=True, exist_ok=True)
        # Call the class method directly: the instance's save_weights is wrapped by save_if_best below.
        type(model).save_weights(model, str(self.dir / "last.weights.h5.tmp.weights.h5"))
        os.replace(self.dir / "last.weights.h5.tmp.weights.h5", self.dir / "last.weights.h5")
        np.savez(self.dir / "optimizer.tmp.npz", *[v.numpy() for v in optimizer.variables])
        os.replace(self.dir / "optimizer.tmp.npz", self.dir / "optimizer.npz")
        self.save_state(state)

    def restore(self, model, optimizer):
        model.load_weights(str(self.dir / "last.weights.h5"))
        optimizer.build(model.trainable_variables)
        saved = np.load(self.dir / "optimizer.npz")
        values = [saved[f"arr_{i}"] for i in range(len(saved.files))]
        assert len(values) == len(optimizer.variables), "optimizer checkpoint does not match the model"
        for var, value in zip(optimizer.variables, values):
            var.assign(value)


class _Proxy:
    """Behaves like the wrapped module, except for the attributes given as overrides."""

    def __init__(self, wrapped, **overrides):
        self._wrapped, self._overrides = wrapped, overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._wrapped, name)


def _make_tfa_shim(record):
    import keras

    class F1Score(keras.metrics.F1Score):
        def __init__(self, num_classes=None, threshold=None, average=None, **kwargs):
            super().__init__(average=average, threshold=threshold, **kwargs)
            self._n_calls = 0

        def __call__(self, y_true, y_pred, *args, **kwargs):
            # The authors call the metric twice per width on the same data: count each width once.
            out = super().__call__(np.asarray(y_true, dtype="float32"), np.asarray(y_pred, dtype="float32"),
                                   *args, **kwargs)
            self._n_calls += 1
            if self._n_calls == 1:
                record.add(np.asarray(out, dtype=float))
            return out

    return types.SimpleNamespace(metrics=types.SimpleNamespace(F1Score=F1Score))


def _load_authors_function(path, name, namespace):
    """Execute one function definition from the authors' file, verbatim, in the given namespace."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def _list_to_array(part):
    """[[beats, labels], ...] per record -> X [n, 256, 1, 1], y [n] (as the authors' list_to_array + expand_dims)."""
    X = np.concatenate([p[0] for p in part]).astype("float32")[:, :, None, None]
    y = np.concatenate([p[1] for p in part]).astype(int)
    return X, y


def train(params, seed, log):
    import pickle

    import tensorflow as tf
    from sklearn.utils import class_weight

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    sys.path.insert(0, str(AUTHORS))
    from models import define_my_model_dense_2  # authors' model

    with open(DATA, "rb") as f:
        train_part, valid_part, _ = pickle.load(f)
    X_train, Y_train = _list_to_array(train_part)
    X_valid, Y_valid = _list_to_array(valid_part)
    if params.get("max_beats"):  # smoke tests only
        X_train, Y_train = X_train[:params["max_beats"]], Y_train[:params["max_beats"]]
        X_valid, Y_valid = X_valid[:params["max_beats"]], Y_valid[:params["max_beats"]]

    weights = class_weight.compute_class_weight(class_weight="balanced", classes=np.arange(3), y=Y_train)
    data_class_weights = dict(zip(range(3), weights.round(2)))

    widths = list(params["widths"])
    num_epochs = params["num_epochs"]
    out_dir = Path(params["run_dir"])
    best_path = out_dir / "best.weights.h5"
    ckpt = _Checkpoint(out_dir)
    state = ckpt.load() or {"next_epoch": 0, "best_score": None, "elapsed_s": 0.0, "resumed_at_epochs": []}
    start_epoch = state["next_epoch"]
    if start_epoch >= num_epochs:
        print(f"already trained for {num_epochs} epochs")
        return
    if start_epoch > 0:
        # Fresh but reproducible randomness for the remaining epochs.
        tf.keras.utils.set_random_seed(seed * 100003 + start_epoch)
        random.seed(seed * 100003 + start_epoch)
        state["resumed_at_epochs"].append(start_epoch)

    model = define_my_model_dense_2((None, None, 1), 3)
    optimizer = tf.keras.optimizers.Adam()  # the authors' loop uses Adam() with default settings
    if start_epoch > 0:
        ckpt.restore(model, optimizer)
        print(f"resuming from the checkpoint after epoch {start_epoch - 1} "
              f"(best mean validation F1 so far {state['best_score']:.4f})")

    def on_epoch_end(epoch):
        state.update(next_epoch=epoch + 1, elapsed_s=record.elapsed())
        ckpt.save(model, optimizer, state)

    record = _F1Record(log, widths, first_epoch=start_epoch, elapsed_before=state["elapsed_s"],
                       on_epoch_end=on_epoch_end)

    # (c) best-model save: the authors save whenever this epoch beats the best of the current call; we only let the
    # save through if it also beats the best of the whole run (identical to theirs when the run is not resumed).
    original_save = model.save_weights

    def save_if_best(path, *args, **kwargs):
        score = record.current_score
        if state["best_score"] is None or score > state["best_score"]:
            state.update(best_score=score, best_epoch=record.current_epoch)
            original_save(path, *args, **kwargs)
            ckpt.save_state(state)

    model.save_weights = save_if_best

    # (b) the authors' first call to range() is range(num_epochs): start it at the next unfinished epoch.
    first_call = [True]

    def resumable_range(*args):
        if first_call[0] and args == (num_epochs,):
            first_call[0] = False
            return range(start_epoch, num_epochs)
        return range(*args)

    # (a) the authors' loop builds tf.keras.optimizers.Adam(): hand it the (restored) optimiser instead.
    keras_proxy = _Proxy(tf.keras, optimizers=_Proxy(tf.keras.optimizers, Adam=lambda *a, **k: optimizer))
    namespace = {"np": np, "tf": _Proxy(tf, keras=keras_proxy), "tfa": _make_tfa_shim(record),
                 "range": resumable_range}
    label_encoding = _load_authors_function(AUTHORS / "evaluate_RL.py", "label_encoding", namespace)
    namespace["label_encoding"] = label_encoding
    dimension_adaptive_training = _load_authors_function(AUTHORS / "evaluate_RL.py", "dimension_adaptive_training",
                                                         namespace)

    stdout = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, stdout)):
        print(f"train beats {len(Y_train)}, valid beats {len(Y_valid)}, class weights {data_class_weights}")
        dimension_adaptive_training(model, X_train, Y_train, X_valid, Y_valid, data_class_weights,
                                    batch_size=params["batch_size"], num_epochs=num_epochs,
                                    save_dir=str(best_path), W_combinations=widths, H_combinations=[[0]],
                                    n_batch_per_train_setp=params["n_batch_per_train_step"])
    with open(out_dir / "train_stdout.txt", "a", encoding="utf-8") as f:
        f.write(stdout.getvalue())
    print(f"best mean validation F1 {state['best_score']:.4f} at epoch {state.get('best_epoch')}")
    return {"best_epoch": state.get("best_epoch"), "best_val_f1_mean": state["best_score"],
            "resumed_at_epochs": state["resumed_at_epochs"]}


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()
