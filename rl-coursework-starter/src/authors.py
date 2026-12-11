"""Helpers for calling the authors' code (third_party/AdaptiveSampling-DRL, commit ef5c35c) without editing it."""
import ast
import contextlib
import os
import pickle
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ROOT / "third_party" / "AdaptiveSampling-DRL"
DRL_SRC = AUTHORS / "DRL" / "src"


def load_function(path, name, namespace):
    """Execute one function definition from one of the authors' files, verbatim, in the given namespace.

    Used for functions that live in scripts which cannot be imported (their top level runs code that needs files
    the repository does not include)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def install_pickle5_shim():
    """The authors import `pickle5`, a backport for Python < 3.8. On Python 3.8+ it is the standard pickle."""
    sys.modules.setdefault("pickle5", pickle)


@contextlib.contextmanager
def working_dir(path):
    """Run the authors' scripts from a folder: they read and write files relative to the current directory."""
    cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)


def run_script(path, cwd, extra_sys_path=()):
    """Run one of the authors' scripts unchanged, as `python <script>` from folder `cwd`."""
    for p in [str(Path(path).parent), *map(str, extra_sys_path)]:
        if p not in sys.path:
            sys.path.insert(0, p)
    with working_dir(cwd):
        return runpy.run_path(str(path), run_name="__main__")


def conv_flops(model, width):
    """FLOPs of the convolution layers for one beat of `width` samples (paper Eq. 4, Molchanov et al. 2017).

    FLOPs = 2 * H * W * (C_in * K + 1) * C_out per Conv2D layer, with H = 1 (single lead) and W the layer's output
    width; non-linearities, pooling and batch normalisation count as free. The dense layers after the
    dimension-adaptive pooling layer have the same size for every width and are left out, as in the paper (Sec. 3.2).
    """
    import numpy as np
    import tensorflow as tf
    convs = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    probe = tf.keras.Model(model.inputs, [layer.output for layer in convs])
    outs = probe(np.zeros((1, width, 1, 1), dtype="float32"), training=False)
    total = 0
    for layer, out in zip(convs, outs):
        k, c_in, c_out = layer.kernel.shape[0], layer.kernel.shape[2], layer.kernel.shape[3]
        total += 2 * 1 * int(out.shape[1]) * (int(c_in) * int(k) + 1) * int(c_out)
    return total
