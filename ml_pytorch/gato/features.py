"""Inputs of the GATO head computed from columns of the events (usually classifier scores).

Three types, chosen with ``features: {type: ...}`` in the config:

``discriminant``
    ``signal``: score columns of the signal classes; ``background`` (optional): score columns of the background classes,
    otherwise the background is 1 - sum(signal) (softmax scores, or a single binary score). Features: the log-odds
    ``u = log10(sum signal / sum background)``, mapped from ``[u_min, u_max]`` (default [0, 4]) to [0, 1] and clipped,
    and for every signal after the first its fraction of the summed signal score. One signal gives 1 feature, two
    signals 2.

``scores``
    ``columns``: softmax scores of all classes of a classifier but one. The category centres live on the simplex.

``columns``
    ``columns``: any variables; ``ranges`` (optional): ``[low, high]`` per column, mapped to [0, 1] and clipped. Without
    ``ranges`` the columns are used as they are and should lie in [0, 1].
"""

import numpy as np

TYPES = {
    "discriminant": {"signal", "background", "u_min", "u_max"},
    "scores": {"columns"},
    "columns": {"columns", "ranges"},
}


def validate(spec):
    kind = spec.get("type")
    if kind not in TYPES:
        raise ValueError(f"features.type must be one of {sorted(TYPES)}, got {kind!r}")
    unknown = set(spec) - TYPES[kind] - {"type"}
    if unknown:
        raise ValueError(f"features: unknown keys {sorted(unknown)} for type {kind}")
    if kind == "discriminant":
        if not spec.get("signal"):
            raise ValueError("features.signal must list the score columns of the signal classes")
        if not spec.get("u_max", 4.0) > spec.get("u_min", 0.0):
            raise ValueError("features.u_max must be larger than features.u_min")
    elif not spec.get("columns"):
        raise ValueError(f"features.columns must list the columns of type {kind}")
    if kind == "columns" and spec.get("ranges") is not None and len(spec["ranges"]) != len(spec["columns"]):
        raise ValueError("features.ranges needs one [low, high] per column")


def required_columns(spec):
    if spec["type"] == "discriminant":
        return list(spec["signal"]) + list(spec.get("background") or [])
    return list(spec["columns"])


def is_simplex(spec):
    return spec["type"] == "scores"


def build(spec, columns):
    """(N, d) float32 array of the features from the dict ``columns`` (name -> 1D array)."""

    def get(name):
        return np.asarray(columns[name], dtype=np.float64)

    if spec["type"] in ("discriminant", "scores"):
        for name in required_columns(spec):
            values = get(name)
            if len(values) and not (values.min() >= -1e-6 and values.max() <= 1 + 1e-6):  # also false for NaN
                raise ValueError(
                    f"score column {name} has values outside [0, 1] (min {values.min()}, max {values.max()}): "
                    "remove padded events with the selection, or use features type 'columns' for other variables"
                )

    if spec["type"] == "discriminant":
        signal = [get(c) for c in spec["signal"]]
        total = np.clip(sum(signal), 1e-9, None)
        if spec.get("background"):
            background = sum(get(c) for c in spec["background"])
        else:
            total = np.clip(total, None, 1.0)
            background = 1.0 - total
        u = np.log10(total / np.clip(background, 1e-9, None))
        u_min, u_max = spec.get("u_min", 0.0), spec.get("u_max", 4.0)
        x = np.stack([(u - u_min) / (u_max - u_min)] + [s / total for s in signal[1:]], axis=1)
        x = np.clip(x, 0.0, 1.0)
    else:
        x = np.stack([get(c) for c in spec["columns"]], axis=1)
        if spec.get("ranges") is not None:
            low, high = np.array(spec["ranges"], dtype=np.float64).T
            x = np.clip((x - low) / (high - low), 0.0, 1.0)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite features from the columns {required_columns(spec)}")
    return x.astype(np.float32)
