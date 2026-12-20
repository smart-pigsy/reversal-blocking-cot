"""Eager forward instrumentation and aligned, out-of-fold probe helpers."""

from contextlib import contextmanager
from functools import wraps

import numpy as np

from .prompt import SPACE_TOKEN, decode

SLOTS = ("colon_slot", "digit_slot")
PRIMARY_SLOT = "digit_slot"


@contextmanager
def wrap_forward(module, wrapper):
    """Temporarily wrap .forward. CustomOp may bypass register_forward_hook."""
    original = module.forward
    own = "forward" in vars(module)

    @wraps(original)
    def instrumented(*args, **kwargs):
        return wrapper(original, *args, **kwargs)

    module.forward = instrumented
    try:
        yield
    finally:
        if own:
            module.forward = original
        else:
            del module.forward


def full_topology(family, passes):
    """Physical-layer visits in execution order (zero-based layer indices)."""
    if passes < 1:
        raise ValueError("Pass count must be positive")
    if family == "inkling":
        start, stop, end = 6, 18, 24
    elif family == "qwen" and passes == 1:
        # Stock Qwen has one pass. L39 is the matched analysis boundary.
        start, stop, end = 24, 40, 64
    else:
        raise ValueError(f"Unsupported topology {family}/{passes}")
    return (
        *(("prelude", 0, layer) for layer in range(start)),
        *(
            ("core_exit" if layer == stop - 1 else "core", p, layer)
            for p in range(1, passes + 1)
            for layer in range(start, stop)
        ),
        *(("coda", passes, layer) for layer in range(stop, end)),
    )


def assert_full_topology_layers(visits, family, passes=1):
    actual, expected = tuple(visits), full_topology(family, passes)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        raise ValueError(f"Incomplete or misordered {family} layer visits; missing {missing[:16]}")


def assert_token_slots(tokenizer, actual_token_ids, expected_token_ids, *, space_token=SPACE_TOKEN):
    actual, expected = list(actual_token_ids), list(expected_token_ids)
    if actual != expected or len(actual) < 2:
        raise ValueError("Probe token IDs differ from the input prefix")
    if space_token is None:
        if decode(tokenizer, actual[-1:]) != ":":
            raise ValueError("Expected the colon at the letter prediction slot")
    elif (
        decode(tokenizer, actual[-2:-1]) != ":"
        or actual[-1] != space_token
        or decode(tokenizer, actual[-1:]) != " "
    ):
        raise ValueError("Expected the colon and space at the prediction slots")
    return dict(zip(SLOTS, (len(actual) - 2, len(actual) - 1), strict=True))


def select_slots(hidden, actual_token_ids, expected_token_ids, tokenizer, *, space_token=SPACE_TOKEN):
    slots = assert_token_slots(tokenizer, actual_token_ids, expected_token_ids, space_token=space_token)
    if len(hidden) != len(actual_token_ids):
        raise ValueError("Hidden states were already sliced or the token axis differs")
    return hidden[list(slots.values())]


def brauer_demean(hidden, reference=None):
    hidden = np.asarray(hidden, dtype=np.float64)
    reference = hidden if reference is None else np.asarray(reference, dtype=np.float64)
    if hidden.ndim < 2 or not len(reference) or hidden.shape[1:] != reference.shape[1:]:
        raise ValueError("Expected matching nonempty sample axes")
    return hidden - reference.mean(axis=0)


def ridge_oof(features, target, folds, *, alpha=0.01, rbf=False):
    """Train each fold with training-only centering, scale and fixed regularization."""
    features, target = np.asarray(features, dtype=float), np.asarray(target, dtype=float)
    if features.ndim != 2 or len(features) != len(target) or alpha <= 0:
        raise ValueError("Invalid ridge inputs")
    predictions, covered = np.empty_like(target), np.zeros(len(target), dtype=bool)
    for train, test in folds:
        train, test = np.asarray(train), np.asarray(test)
        if (
            not len(train)
            or not len(test)
            or np.intersect1d(train, test).size
            or covered[test].any()
            or len(np.unique(test)) != len(test)
        ):
            raise ValueError("Invalid out-of-fold split")
        x, z = brauer_demean(features[train]), brauer_demean(features[test], features[train])
        dot, cross = x @ x.T, z @ x.T
        if rbf:
            diag = np.diag(dot)
            d = np.maximum(diag[:, None] + diag - 2 * dot, 0)
            d_cross = np.maximum((z * z).sum(axis=1)[:, None] + diag - 2 * cross, 0)
            positive = d[d > 1e-12]
            scale = np.median(positive) if positive.size else 1.0
            dot, cross = np.exp(-d / scale), np.exp(-d_cross / scale)
        else:
            scale = max(float(np.trace(dot) / len(train)), 1e-12)
            dot, cross = dot / scale, cross / scale
        y = target[train]
        weights = np.linalg.solve(dot + alpha * np.eye(len(train)), y - y.mean(axis=0))
        predictions[test] = cross @ weights + y.mean(axis=0)
        covered[test] = True
    if not covered.all():
        raise ValueError("Each sample must receive an out-of-fold prediction")
    return predictions


def operand_variance_decomposition(target, input_only, hidden, folds):
    """Compare operand-only and residual predictions over the same held-out items."""
    target = np.asarray(target, dtype=float)
    folds = list(folds)
    total = np.square(target - target.mean(axis=0)).sum()
    if total == 0:
        return dict(r2_input_only=None, r2_input_only_rbf=None, r2_hidden=None, delta_r2=None)
    r2_in, r2_h = (
        float(1 - np.square(target - ridge_oof(x, target, folds, rbf=True)).sum() / total)
        for x in (input_only, hidden)
    )
    return {"r2_input_only": r2_in, "r2_input_only_rbf": r2_in, "r2_hidden": r2_h, "delta_r2": r2_h - r2_in}
