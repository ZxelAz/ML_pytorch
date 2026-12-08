"""YAML configuration of a GATO categorisation (see docs/gato.md and configs/gato/)."""

import copy
import os

import numpy as np
from omegaconf import OmegaConf

from ml_pytorch.gato import features as feature_module
from ml_pytorch.gato.evaluate import Setup, edge_indices
from ml_pytorch.gato.loss import GatoLossConfig

PROCESS_KEYS = {"role", "files", "prefix", "scale", "weight", "selection", "sum_genweights"}
DEFAULTS = {
    "weight": "weight",
    "selection": [],
    "fit_variable": None,
    "split": {"column": "event", "folds": 2, "divisor": 1},
    "figure_of_merit": {"targets": None, "floating": False},
    "rule": {"min_yield": 1.0, "max_rel_unc": 0.30, "min_bins": 3, "check_on": "all"},
    "training": {
        "categories": [3],
        "seeds": [0, 1, 2, 3, 4],
        "epochs": 800,
        "lr": 0.05,
        "lr_final": 0.001,
        "t_initial": 1.0,
        "t_final": 0.05,
        "penalty_weight": 1.0,
        "target_unc": 0.27,
        "simplex_margin": 0.05,
        "init": "data",
        "chunk_size": None,
        "device": "cpu",
        "refine_eps": 0.01,
    },
}
SELECTION_OPERATORS = (">", ">=", "<", "<=", "==", "!=")


def _check_keys(section, given, allowed):
    unknown = set(given) - set(allowed)
    if unknown:
        raise ValueError(f"{section}: unknown keys {sorted(unknown)} (allowed: {sorted(allowed)})")


def _check_selection(section, selection):
    for cut in selection:
        if len(cut) != 3 or cut[1] not in SELECTION_OPERATORS:
            raise ValueError(f"{section}: a cut is [column, operator, value] with operator in {SELECTION_OPERATORS}, got {cut}")


def _as_list(value):
    return [value] if isinstance(value, str) else list(value)


class Config:
    """The validated configuration. ``data`` is the dict with all defaults filled in; ``base_dir`` is the directory
    relative paths refer to."""

    def __init__(self, data, base_dir="."):
        data = copy.deepcopy(dict(data))
        _check_keys("config", data, set(DEFAULTS) | {"processes", "features"})
        for required in ("processes", "features"):
            if not data.get(required):
                raise ValueError(f"the config needs a '{required}' section")
        for key, default in DEFAULTS.items():
            if isinstance(default, dict):
                given = data.get(key) or {}
                _check_keys(key, given, default)
                data[key] = {**default, **given}
            elif data.get(key) is None:
                data[key] = copy.deepcopy(default)

        self.signals, self.backgrounds = [], []
        for name, spec in data["processes"].items():
            _check_keys(f"processes.{name}", spec, PROCESS_KEYS)
            if spec.get("role") not in ("signal", "background"):
                raise ValueError(f"processes.{name}.role must be signal or background")
            (self.signals if spec["role"] == "signal" else self.backgrounds).append(name)
            _check_selection(f"processes.{name}.selection", spec.get("selection") or [])
        if not self.signals or not self.backgrounds:
            raise ValueError("at least one signal and one background process are needed")
        feature_module.validate(data["features"])
        _check_selection("selection", data["selection"])
        data["weight"] = _as_list(data["weight"])

        split = data["split"]
        if int(split["folds"]) < 2 or int(split["divisor"]) < 1:
            raise ValueError("split.folds must be at least 2 and split.divisor at least 1")

        fit = data["fit_variable"]
        if fit is None:  # one bin per category: a counting experiment
            self.fine_edges = np.array([0.0, 1.0])
            self.reference_edges = [0.0, 1.0]
            data["rule"]["min_bins"] = 1
        else:
            _check_keys("fit_variable", fit, {"column", "reference_edges", "fine_edges", "fine_step", "outside"})
            fit.setdefault("outside", "clip")
            if fit["outside"] not in ("clip", "drop"):
                raise ValueError("fit_variable.outside must be clip or drop")
            if not fit.get("column") or not fit.get("reference_edges"):
                raise ValueError("fit_variable needs 'column' and 'reference_edges'")
            self.reference_edges = [float(e) for e in fit["reference_edges"]]
            if fit.get("fine_edges"):
                self.fine_edges = np.array(fit["fine_edges"], dtype=float)
            elif fit.get("fine_step"):
                low, high, step = self.reference_edges[0], self.reference_edges[-1], float(fit["fine_step"])
                n = int(round((high - low) / step))
                if not np.isclose(low + n * step, high):
                    raise ValueError("fit_variable: the range is not a multiple of fine_step")
                self.fine_edges = low + step * np.arange(n + 1)
            else:
                self.fine_edges = np.array(self.reference_edges)
            edge_indices(self.fine_edges, self.reference_edges)

        targets = data["figure_of_merit"]["targets"]
        if targets is None:
            targets = {s: [s] for s in self.signals}
        elif not isinstance(targets, dict):
            targets = {s: [s] for s in targets}
        self.targets = {name: tuple(_as_list(m)) for name, m in targets.items()}
        reserved = {"inclusive", "geo", "B", "V"} & (set(self.targets) | set(data["processes"]))
        if reserved:
            raise ValueError(f"reserved names of targets / processes: {sorted(reserved)}")
        for name, members in self.targets.items():
            if name in data["processes"] and members != (name,):
                raise ValueError(f"target {name} has the name of a process but other members {list(members)}")
        data["figure_of_merit"]["targets"] = {name: list(m) for name, m in self.targets.items()}

        training = data["training"]
        if training["init"] not in ("data", "random"):
            raise ValueError("training.init must be data or random")
        if training["target_unc"] > data["rule"]["max_rel_unc"]:
            raise ValueError("training.target_unc must not exceed rule.max_rel_unc")

        self.data = data
        self.base_dir = base_dir
        self.loss_config()  # validates targets and floating
        self.setup()  # validates the rule against the binning

    @property
    def processes(self):
        return self.signals + self.backgrounds

    @property
    def n_folds(self):
        return int(self.data["split"]["folds"])

    def setup(self):
        rule = self.data["rule"]
        return Setup(
            signals=self.signals, backgrounds=self.backgrounds, fine_edges=self.fine_edges,
            reference_edges=self.reference_edges, n_folds=self.n_folds, targets=self.targets,
            floating=bool(self.data["figure_of_merit"]["floating"]), min_yield=float(rule["min_yield"]),
            max_rel_unc=float(rule["max_rel_unc"]), min_bins=int(rule["min_bins"]), check_on=rule["check_on"],
        )

    def loss_config(self, var_factor=1.0):
        training = self.data["training"]
        return GatoLossConfig(
            signals=self.signals, backgrounds=self.backgrounds, targets=self.targets,
            floating=bool(self.data["figure_of_merit"]["floating"]), lam=float(training["penalty_weight"]),
            target_unc=float(training["target_unc"]), min_yield=float(self.data["rule"]["min_yield"]),
            var_factor=var_factor,
        )


def load_config(path):
    """Reads a YAML config; relative file paths in it are taken relative to its directory."""
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return Config(data, base_dir=os.path.dirname(os.path.abspath(path)))
