"""Fixed-rate baseline CNNs (paper Table 1, "Ours (Baseline-Fs/x)" rows): the authors' dana_MIT_constant.py, unchanged.

Called by src/run_experiment.py as train(params, seed, log). The authors' script trains one CNN per input width
(256, 128, 64, 32 = decimation 1, 2, 4, 8) with Keras model.fit, early stopping on validation F1 (patience 100),
and writes the test-set AAMI results of each to <width>constant_new_weight.csv in the folder it runs from.

The script runs as written, from the run folder. Our additions are compatibility shims and logging only:
  * `tensorflow_addons` (discontinued) -> keras.metrics.F1Score with the same arguments; `pickle5` -> pickle;
  * newer scikit-learn rejects `classes=range(3)` in compute_class_weight: the range is passed on as an array;
  * Keras 3's to_categorical has no `dtype` argument: the result is cast to the requested dtype instead;
  * Keras 3 needs a ".keras" ending for full-model checkpoints: ModelCheckpoint and load_model get it appended;
  * Model.fit: a callback logs each epoch's validation F1 to progress.csv. If params["max_epochs"] is set, `epochs`
    is capped at it (used only for quick tests; the main runs keep the script's 500 epochs with early stopping).
"""
import os
import random
import shutil
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import authors  # noqa: E402


def _swap(original, replacement):
    """Replace `original` by `replacement` wherever a loaded module exposes it; return what to restore."""
    done = []
    for module in list(sys.modules.values()):
        for name in ("ModelCheckpoint", "load_model"):
            if getattr(module, name, None) is original:
                setattr(module, name, replacement)
                done.append((module, name, original))
    return done


def train(params, seed, log):
    import keras
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    authors.install_pickle5_shim()
    out = Path(params["run_dir"])

    class F1Score(keras.metrics.F1Score):  # tfa.metrics.F1Score(num_classes=..., threshold=..., average=...)
        def __init__(self, num_classes=None, threshold=None, average=None, **kwargs):
            super().__init__(average=average, threshold=threshold, **kwargs)

    sys.modules["tensorflow_addons"] = types.SimpleNamespace(metrics=types.SimpleNamespace(F1Score=F1Score))

    def keras_path(p):
        p = str(p)
        return p if p.endswith(".keras") else p + ".keras"

    from sklearn.utils import class_weight as cw
    orig_ccw = cw.compute_class_weight
    cw.compute_class_weight = lambda class_weight, *, classes, y: orig_ccw(class_weight, classes=np.asarray(list(classes)),
                                                                          y=y)
    import tensorflow.keras.utils as tku
    orig_tocat = tku.to_categorical

    def to_categorical(y, num_classes=None, dtype="float32"):
        return np.asarray(orig_tocat(y, num_classes=num_classes)).astype(dtype)

    tku.to_categorical = to_categorical
    orig_ckpt, orig_load, orig_fit = tf.keras.callbacks.ModelCheckpoint, tf.keras.models.load_model, keras.Model.fit
    state = {"width": None}

    class EpochLogger(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            log(width=state["width"], decimation=256 // state["width"], epoch=epoch,
                loss=logs.get("loss"), val_loss=logs.get("val_loss"),
                f1_macro=logs.get("f1_score"), val_f1_macro=logs.get("val_f1_score"))
            log.flush()

    def fit(self, x=None, *args, epochs=1, callbacks=None, **kwargs):
        state["width"] = int(x.shape[1])
        cap = params.get("max_epochs")
        epochs = min(epochs, cap) if cap else epochs
        print(f"width {state['width']}: training for up to {epochs} epochs")
        return orig_fit(self, x, *args, epochs=epochs,
                        callbacks=list(callbacks or []) + [EpochLogger()], **kwargs)

    # tf.keras is a separate module tree (keras._tf_keras) that re-exports the same objects: patch every copy.
    import tensorflow.keras  # noqa: F401  (loads that tree so the scan below finds it)
    swapped = _swap(orig_ckpt, lambda filepath, *a, **k: orig_ckpt(keras_path(filepath), *a, **k))
    swapped += _swap(orig_load, lambda filepath, *a, **k: orig_load(keras_path(filepath), *a, **k))
    keras.Model.fit = fit

    # The script reads all_data.pickle from the folder it runs in: link the prepared data in (no copy).
    data = authors.ROOT / "data" / "processed" / "all_data.pickle"
    link = out / "all_data.pickle"
    try:
        os.link(data, link)
    except OSError:
        shutil.copy(data, link)
    try:
        authors.run_script(authors.AUTHORS / "dana_MIT_constant.py", cwd=out, extra_sys_path=[authors.AUTHORS])
    finally:
        for module, name, original in swapped:
            setattr(module, name, original)
        keras.Model.fit = orig_fit
        cw.compute_class_weight = orig_ccw
        tku.to_categorical = orig_tocat
        link.unlink(missing_ok=True)
        ckpt = out / "checkpoints_weight.keras"
        if ckpt.exists():  # the last width's best model; the test results are in the CSV files
            ckpt.unlink()
