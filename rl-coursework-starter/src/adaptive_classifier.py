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
    we can log the validation curve per epoch without editing the authors' loop.
"""
import ast
import contextlib
import io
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

    def __init__(self, log, widths):
        self.log, self.widths, self.n = log, widths, 0
        self.start = time.perf_counter()

    def add(self, f1):
        epoch, w = divmod(self.n, len(self.widths))
        self.n += 1
        self.log(epoch=epoch, width=self.widths[w], decimation=256 // self.widths[w], f1_N=f1[0], f1_S=f1[1],
                 f1_V=f1[2], f1_mean=float(np.mean(f1)),
                 elapsed_s=round(time.perf_counter() - self.start, 1))
        if w == len(self.widths) - 1:
            self.log.flush()  # keep progress.csv current, so a long run can be inspected while it trains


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
    record = _F1Record(log, widths)
    namespace = {"np": np, "tf": tf, "tfa": _make_tfa_shim(record)}
    label_encoding = _load_authors_function(AUTHORS / "evaluate_RL.py", "label_encoding", namespace)
    namespace["label_encoding"] = label_encoding
    dimension_adaptive_training = _load_authors_function(AUTHORS / "evaluate_RL.py", "dimension_adaptive_training",
                                                         namespace)

    out_dir = Path(params["run_dir"])
    weights_path = out_dir / "best.weights.h5"
    model = define_my_model_dense_2((None, None, 1), 3)

    stdout = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, stdout)):
        print(f"train beats {len(Y_train)}, valid beats {len(Y_valid)}, class weights {data_class_weights}")
        dimension_adaptive_training(model, X_train, Y_train, X_valid, Y_valid, data_class_weights,
                                    batch_size=params["batch_size"], num_epochs=params["num_epochs"],
                                    save_dir=str(weights_path), W_combinations=widths, H_combinations=[[0]],
                                    n_batch_per_train_setp=params["n_batch_per_train_step"])
    (out_dir / "train_stdout.txt").write_text(stdout.getvalue(), encoding="utf-8")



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
