"""Reading the events of a GATO categorisation from parquet or npz files.

Every column used must be flat (one number per event). The files of one process are concatenated in sorted order, so
the events are always read in the same order.
"""

import glob
import os

import numpy as np

from ml_pytorch.gato import features as feature_module


def expand_files(patterns, base_dir="."):
    """Sorted list of the files of ``patterns`` (a path or a list): files, glob patterns, or directories, which stand for
    all parquet files below them."""
    out = []
    for pattern in [patterns] if isinstance(patterns, str) else patterns:
        path = os.path.expandvars(os.path.expanduser(str(pattern)))
        if not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        matches = sorted(glob.glob(path, recursive=True))
        if not matches:
            raise FileNotFoundError(f"no file matches {pattern}")
        for match in matches:
            if os.path.isdir(match):
                found = sorted(glob.glob(os.path.join(match, "**", "*.parquet"), recursive=True))
                if not found:
                    raise FileNotFoundError(f"no parquet file below {match}")
                out += found
            else:
                out.append(match)
    return out


def read_file(path, columns, prefix=""):
    """dict column -> 1D array of one .parquet or .npz file. In an npz file the key of a column is prefix + name."""
    out = {}
    if path.endswith(".npz"):
        with np.load(path) as npz:
            missing = [c for c in columns if prefix + c not in npz.files]
            if missing:
                raise KeyError(f"{path}: missing keys {[prefix + c for c in missing]}; it has {sorted(npz.files)[:40]}")
            for name in columns:
                out[name] = npz[prefix + name]
    elif path.endswith(".parquet"):
        import pyarrow.parquet as pq

        names = pq.read_schema(path).names
        missing = [c for c in columns if c not in names]
        if missing:
            raise KeyError(f"{path}: missing columns {missing}; it has {names[:40]}")
        table = pq.read_table(path, columns=list(columns))
        for name in columns:
            column = table.column(name)
            if column.null_count:
                raise ValueError(f"{path}: column {name} has null values")
            out[name] = column.to_numpy()
    else:
        raise ValueError(f"{path}: only .parquet and .npz files are supported")
    lengths = {len(v) for v in out.values()}
    for name, values in out.items():
        if values.ndim != 1 or values.dtype == object:
            raise ValueError(f"{path}: column {name} is not flat (one number per event)")
    if len(lengths) > 1:
        raise ValueError(f"{path}: columns of different length {sorted(lengths)}")
    return out


def sum_genweights_of(coffea_files):
    """dict dataset -> sum of the generator weights from PocketCoffea output files."""
    from coffea.util import load

    out = {}
    for path in coffea_files:
        for dataset, value in load(path)["sum_genweights"].items():
            if dataset in out and not np.isclose(out[dataset], value):
                raise ValueError(f"different sum_genweights of {dataset} in the coffea files")
            out[dataset] = float(value)
    return out


def dataset_of(path, datasets):
    """The dataset of ``datasets`` named in ``path`` (the longest name if one contains another)."""
    matches = [d for d in datasets if d in path]
    matches = [d for d in matches if not any(d != other and d in other for other in matches)]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected exactly one dataset with sum_genweights in the path, found {matches}")
    return matches[0]


def read_process(name, spec, columns, base_dir="."):
    """Columns of all files of a process and the factor that turns the stored weight of every event into the expected
    yield: scale / sum_genweights (if ``sum_genweights`` lists coffea files)."""
    if not spec.get("files"):
        raise ValueError(f"processes.{name}.files is needed to read the events from files")
    files = expand_files(spec["files"], base_dir)
    sumw = None
    if spec.get("sum_genweights"):
        sumw = sum_genweights_of(expand_files(spec["sum_genweights"], base_dir))
    parts, factors = [], []
    for path in files:
        part = read_file(path, columns, spec.get("prefix") or "")
        factor = float(spec.get("scale", 1.0))
        if sumw is not None:
            factor /= sumw[dataset_of(path, sumw)]
        parts.append(part)
        factors.append(np.full(len(part[columns[0]]), factor))
    table = {c: np.concatenate([p[c] for p in parts]) for c in columns}
    return table, np.concatenate(factors)


def selection_mask(table, selection, n):
    keep = np.ones(n, dtype=bool)
    for column, operator, value in selection:
        values = table[column]
        keep &= {
            ">": values > value, ">=": values >= value, "<": values < value,
            "<=": values <= value, "==": values == value, "!=": values != value,
        }[operator]
    return keep


def folds_of(event, split):
    """Cross-fitting fold of every event: (event // divisor) % folds."""
    event = np.asarray(event)
    if event.dtype.kind not in "iu":
        raise ValueError(f"the split column must be an integer (event number), got dtype {event.dtype}")
    return (event.astype(np.int64) // int(split["divisor"])) % int(split["folds"])


def weight_columns(cfg, name):
    weight = cfg.data["processes"][name].get("weight") or cfg.data["weight"]
    return [weight] if isinstance(weight, str) else list(weight)


def needed_columns(cfg, name):
    """Columns to read for a process."""
    spec = cfg.data["processes"][name]
    columns = feature_module.required_columns(cfg.data["features"]) + weight_columns(cfg, name)
    columns.append(cfg.data["split"]["column"])
    if cfg.data["fit_variable"] is not None:
        columns.append(cfg.data["fit_variable"]["column"])
    columns += [cut[0] for cut in cfg.data["selection"] + list(spec.get("selection") or [])]
    return list(dict.fromkeys(columns))


def prepare_process(cfg, name, table, factor=1.0):
    """Events of one process from its columns (dict name -> array): selection, features, weight, fold, fine bin.
    ``factor`` (scalar or per event) multiplies the product of the weight columns."""
    spec = cfg.data["processes"][name]
    n = len(table[cfg.data["split"]["column"]])
    weight = np.ones(n) * factor
    for column in weight_columns(cfg, name):
        weight = weight * np.asarray(table[column], dtype=np.float64)
    keep = selection_mask(table, cfg.data["selection"] + list(spec.get("selection") or []), n)
    fine = np.zeros(n, dtype=np.int64)
    fit = cfg.data["fit_variable"]
    if fit is not None:
        value = np.asarray(table[fit["column"]], dtype=np.float64)
        edges = cfg.fine_edges
        if fit["outside"] == "drop":
            keep &= (value >= edges[0]) & (value < edges[-1])
        keep &= np.isfinite(value)
        fine = np.clip(np.searchsorted(edges, value, side="right") - 1, 0, len(edges) - 2)
    selected = {c: np.asarray(v)[keep] for c, v in table.items()}
    if not np.isfinite(weight[keep]).all():
        raise ValueError(f"{name}: non-finite weights")
    return dict(
        x=feature_module.build(cfg.data["features"], selected),
        w=weight[keep],
        fold=folds_of(selected[cfg.data["split"]["column"]], cfg.data["split"]),
        fine=fine[keep],
    )


def check_events(cfg, events, log=print):
    """Summary of the selected events; fails if a process is empty in a fold."""
    for name in cfg.processes:
        e = events[name]
        per_fold = np.bincount(e["fold"], minlength=cfg.n_folds)
        log(f"{name:>16s}: {len(e['w']):8d} events, expected yield {e['w'].sum():11.4f}, per fold {per_fold.tolist()}")
        if (per_fold == 0).any():
            raise ValueError(f"{name}: no selected event in fold(s) {np.flatnonzero(per_fold == 0).tolist()}")


def load_events(cfg, log=print):
    """dict process -> events (``prepare_process``) of all processes of the config."""
    events = {}
    for name in cfg.processes:
        table, factor = read_process(name, cfg.data["processes"][name], needed_columns(cfg, name), cfg.base_dir)
        events[name] = prepare_process(cfg, name, table, factor)
    check_events(cfg, events, log)
    return events
