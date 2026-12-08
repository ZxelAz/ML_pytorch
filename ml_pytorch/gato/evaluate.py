"""Evaluation of the hard categories with templates (NumPy only): expected limits, the rule on the background
statistics, merging of the categories that fail it and a finer binning of the fit variable.

Events are a dict process -> dict with the arrays ``x`` (features), ``w`` (weight), ``fold`` (cross-fitting fold) and
``fine`` (index of the fine bin of the fit variable). A ``Setup`` says which processes are signals and backgrounds and
how the fit variable is binned.
"""

from dataclasses import dataclass, field

import numpy as np

Z2_CL = 1.96**2  # expected exclusion limit at 95 % CL


@dataclass
class Setup:
    signals: tuple
    backgrounds: tuple
    fine_edges: np.ndarray  # edges of the fine bins of the fit variable
    reference_edges: list  # the bins used in the loss; a subset of the fine edges
    n_folds: int = 2
    targets: dict = field(default_factory=dict)  # figure of merit: name -> signals; empty: every signal on its own
    floating: bool = False
    min_yield: float = 1.0  # rule: background yield of every bin at least this
    max_rel_unc: float = 0.30  # rule: relative statistical uncertainty of the background at most this
    min_bins: int = 3  # rule: bins of every category at least this
    check_on: str = "all"  # events of the template the rule is checked on: "all" or "train"

    def __post_init__(self):
        self.signals, self.backgrounds = tuple(self.signals), tuple(self.backgrounds)
        self.fine_edges = np.asarray(self.fine_edges, dtype=float)
        self.reference_edges = [float(e) for e in self.reference_edges]
        if not self.targets:
            self.targets = {s: (s,) for s in self.signals}
        if self.check_on not in ("all", "train"):
            raise ValueError("check_on must be 'all' or 'train'")
        edge_indices(self.fine_edges, self.reference_edges)
        if len(self.reference_edges) - 1 < self.min_bins:
            raise ValueError(f"the reference binning has fewer than min_bins = {self.min_bins} bins")

    @property
    def processes(self):
        return self.signals + self.backgrounds

    @property
    def n_fine(self):
        return len(self.fine_edges) - 1

    def train_folds(self, fold):
        """Folds a head of ``fold`` is trained on (all but that one)."""
        return [f for f in range(self.n_folds) if f != fold]


def edge_indices(fine_edges, edges):
    """Positions of ``edges`` among ``fine_edges``; they must span the full range."""
    out = []
    for e in edges:
        i = int(np.argmin(np.abs(fine_edges - e)))
        if not np.isclose(fine_edges[i], e):
            raise ValueError(f"bin edge {e} is not one of the fine edges")
        out.append(i)
    if out[0] != 0 or out[-1] != len(fine_edges) - 1 or any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f"bin edges must increase from {fine_edges[0]} to {fine_edges[-1]}, got {list(edges)}")
    return out


def assign_components(x, params, allowed=None):
    """Most probable mixture component of every event, from the dict of ``GatoHead.parameters_dict`` (float64).
    ``allowed``: boolean mask of the components that may be chosen."""
    x = np.asarray(x, dtype=np.float64)
    means = np.array(params["means"])
    tril = np.array(params["scale_tril"])
    log_pi = np.array(params["log_mixture_weights"])
    log_p = np.full((len(x), len(means)), -np.inf)
    for k in range(len(means)):
        if allowed is not None and not allowed[k]:
            continue
        z = np.linalg.solve(tril[k], (x - means[k]).T).T
        log_p[:, k] = (-0.5 * (z**2).sum(1) - np.log(np.diag(tril[k])).sum()
                       - 0.5 * x.shape[1] * np.log(2 * np.pi) + log_pi[k])
    return log_p.argmax(1)


def z_exclusion(s, b, var):
    """Squared Asimov exclusion significance per bin with the uncertainty (variance) of the background."""
    s, b, var = np.broadcast_arrays(s, b, var)
    z2 = np.zeros(s.shape)
    ok = (b > 0) & (s > 0)
    no_unc = ok & (var <= 1e-12 * b**2)
    z2[no_unc] = 2 * (s[no_unc] - b[no_unc] * np.log1p(s[no_unc] / b[no_unc]))
    unc = ok & ~no_unc
    s_, b_, v_ = s[unc], b[unc], var[unc]
    x = np.sqrt((s_ + b_) ** 2 - 4 * s_ * b_ * v_ / (b_ + v_))
    b_minus_s_plus_x = b_ - s_ + x
    big = s_ > b_
    b_minus_s_plus_x[big] = 4 * s_[big] * b_[big] ** 2 / ((b_[big] + v_[big]) * (x[big] + s_[big] - b_[big]))
    b_plus_s_minus_x = 4 * s_ * b_ * v_ / ((b_ + v_) * (b_ + s_ + x))
    z2[unc] = (2 * (s_ - b_ * np.log((b_ + s_ + x) / (2 * b_)) - b_**2 / v_ * np.log(b_minus_s_plus_x / (2 * b_)))
               - b_plus_s_minus_x * (1 + b_ / v_))
    return np.clip(z2, 0, None)


def expected_limit(s, b, var):
    """Signal strength excluded at 95 % CL (Asimov, bisection)."""
    if np.sum(s) <= 0:
        return np.inf
    low, high = 0.0, 1.0
    while np.sum(z_exclusion(high * s, b, var)) < Z2_CL:
        low, high = high, 2 * high
        if high > 1e9:
            return np.inf
    while high - low > 1e-4 * high:
        mid = 0.5 * (low + high)
        low, high = (mid, high) if np.sum(z_exclusion(mid * s, b, var)) < Z2_CL else (low, mid)
    return float(high)


def templates(events, assign, n_cats, setup, folds=None):
    """Fine templates [n_cats, n_fine]: yield of every signal, background yield ``B`` and its variance ``V``, expected
    for the full sample. ``folds``: only the events of these folds (weights scaled up accordingly); None: all events.
    ``assign``: process -> category of every event (-1: not used)."""
    scale = 1.0 if folds is None else setup.n_folds / len(folds)
    sums = {}
    for p in setup.processes:
        e = events[p]
        keep = assign[p] >= 0
        if folds is not None:
            keep = keep & np.isin(e["fold"], folds)
        w = e["w"][keep] * scale
        index = assign[p][keep] * setup.n_fine + e["fine"][keep]
        size = n_cats * setup.n_fine
        sums[p] = [np.bincount(index, weights=v, minlength=size).reshape(n_cats, setup.n_fine) for v in (w, w**2)]
    out = {s: sums[s][0] for s in setup.signals}
    out["B"] = sum(sums[b][0] for b in setup.backgrounds)
    out["V"] = (1.0 / scale) * sum(sums[b][1] for b in setup.backgrounds)
    return out


def rebin(t, edges, setup):
    """Concatenates the categories, each with its own bin edges -> {key: 1D array over all bins}."""
    starts = [edge_indices(setup.fine_edges, cat)[:-1] for cat in edges]
    return {k: np.concatenate([np.add.reduceat(v[i], starts[i]) for i in range(len(edges))]) for k, v in t.items()}


def _target_signal(get, members):
    return sum(np.maximum(get(s), 0.0) for s in members)


def _floating_factors(signal_yields, b, var, min_yield):
    """Per signal the factor <= 1 by which Z^2 shrinks when the other signal strengths are free."""
    n = len(signal_yields)
    if n == 1:
        return np.ones(1)
    flat = np.stack([np.maximum(y, 0.0) for y in signal_yields])
    info = (flat / (np.maximum(b, min_yield) + var)) @ flat.T
    if np.any(np.diag(info) <= 0):
        return np.zeros(n)
    norm = np.sqrt(np.diag(info))
    corr = info / np.outer(norm, norm) + 1e-12 * np.eye(n)
    return np.clip(1.0 / np.diag(np.linalg.inv(corr)), 0.0, 1.0)


def figures(t, edges, setup, limits=True):
    """Figures of merit of the templates ``t`` with the bin edges ``edges`` (one list per category).

    Z_<name>: Asimov significance of every signal and every target; Z_geo: geometric mean over the targets (what the
    merging and the choice between trainings maximise). With ``limits``: r_<name> (expected limit, the other signals
    fixed), r_<signal>_float (approximation with the other signals free) and F, the geometric mean of the r of the
    signals (lower is better). With several signals also Z_inclusive / r_inclusive: their sum, scaled together."""
    bins = rebin(t, edges, setup)
    b, var = bins["B"], np.maximum(bins["V"], 0.0)
    members = {s: (s,) for s in setup.signals}
    members.update(setup.targets)
    if len(setup.signals) > 1:
        members["inclusive"] = setup.signals
    signal = {name: _target_signal(bins.__getitem__, m) for name, m in members.items()}
    out = {f"Z_{name}": float(np.sqrt(z_exclusion(s, b, var).sum())) for name, s in signal.items()}
    factors = _floating_factors([bins[s] for s in setup.signals], b, var, setup.min_yield)
    factor = {s: float(np.sqrt(max(f, 1e-12))) for s, f in zip(setup.signals, factors)}
    z = []
    for name, m in setup.targets.items():
        z.append(out[f"Z_{name}"] * (factor[m[0]] if setup.floating and len(m) == 1 else 1.0))
    out["Z_geo"] = float(np.prod(z) ** (1.0 / len(z)))
    if limits:
        out.update({f"r_{name}": expected_limit(s, b, var) for name, s in signal.items()})
        out["F"] = float(np.prod([out[f"r_{s}"] for s in setup.signals]) ** (1.0 / len(setup.signals)))
        if len(setup.signals) > 1:
            out.update({f"r_{s}_float": out[f"r_{s}"] / factor[s] for s in setup.signals})
    return out


def relative_uncertainty(b, var):
    return np.where(b > 0, np.sqrt(np.maximum(var, 0.0)) / np.where(b > 0, b, 1.0), np.inf)


def rule_check(t, edges, setup):
    """Per category: background yield, relative uncertainty and pass / fail of every bin."""
    out = []
    for i, cat in enumerate(edges):
        bins = rebin({k: v[i: i + 1] for k, v in t.items()}, [cat], setup)
        unc = relative_uncertainty(bins["B"], bins["V"])
        out.append(dict(yields=bins["B"], unc=unc, ok=(bins["B"] >= setup.min_yield) & (unc <= setup.max_rel_unc)))
    return out


def rule_folds(setup, fold):
    """Folds of the template the rule is checked on, for the head of ``fold``."""
    return None if setup.check_on == "all" else setup.train_folds(fold)


def relabel(components, mapping):
    return {p: np.where(c >= 0, mapping[np.maximum(c, 0)], -1) for p, c in components.items()}


def merge_failing(events, components, n_components, fold, setup):
    """Merges categories until every reference bin of every category passes the rule; the partner of a failing category
    is the one that keeps the largest Z_geo on the training folds.

    ``components``: process -> mixture component of every event. Returns (mapping component -> category, number of
    merges). Categories are numbered by decreasing purity (training folds); components without events get -1."""
    counts = sum(np.bincount(c[c >= 0], minlength=n_components) for c in components.values())
    mapping = np.where(counts > 0, np.arange(n_components), -1)
    train = setup.train_folds(fold)
    reference = setup.reference_edges
    n_merges = 0
    while True:
        groups = np.unique(mapping[mapping >= 0])
        compact = np.full(n_components, -1)
        for new, old in enumerate(groups):
            compact[mapping == old] = new
        mapping, n = compact, len(groups)
        assign = relabel(components, mapping)
        checks = rule_check(templates(events, assign, n, setup, rule_folds(setup, fold)), [reference] * n, setup)
        bad = [i for i, c in enumerate(checks) if not c["ok"].all()]
        if not bad:
            break
        if n == 1:
            raise RuntimeError(
                "all selected events in one category still fail the rule on the background statistics: loosen the "
                "selection, use coarser reference bins or relax min_yield / max_rel_unc"
            )
        worst = max(bad, key=lambda i: (checks[i]["unc"].max(), -checks[i]["yields"].min()))
        t_train = templates(events, assign, n, setup, train)
        scores = {}
        for other in range(n):
            if other == worst:
                continue
            merged = {k: v.copy() for k, v in t_train.items()}
            for k in merged:
                merged[k][other] += merged[k][worst]
                merged[k] = np.delete(merged[k], worst, axis=0)
            scores[other] = figures(merged, [reference] * (n - 1), setup, limits=False)["Z_geo"]
        mapping[mapping == worst] = max(scores, key=scores.get)
        n_merges += 1

    # number the categories by decreasing purity (signal fractions over background fraction)
    n = int(mapping.max()) + 1
    t = templates(events, relabel(components, mapping), n, setup, train)
    s = sum(t[sig].sum(axis=1) / t[sig].sum() for sig in setup.signals)
    order = np.argsort(-s / (t["B"].sum(axis=1) / t["B"].sum()))
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    return np.where(mapping >= 0, rank[np.maximum(mapping, 0)], -1), n_merges


def refine_edges(t_train, t_rule, setup, eps=0.01):
    """Finer edges of the fit variable per category: maximises the sum over the bins of (gain - n_targets * eps), gain
    the sum over the targets of Z^2 / Z^2(reference) on ``t_train``, among the bins that pass the rule on ``t_rule``,
    with at least ``min_bins`` bins (dynamic programming)."""
    n_cats = len(t_train["B"])
    n_fine, n_min = setup.n_fine, setup.min_bins
    total = figures(t_train, [setup.reference_edges] * n_cats, setup, limits=False)
    grid = np.arange(n_fine + 1)
    out = []
    for i in range(n_cats):
        cumulative = {name: {k: np.concatenate(([0.0], np.cumsum(v[i]))) for k, v in t.items()}
                      for name, t in (("train", t_train), ("rule", t_rule))}

        def block(name, k):  # sum of the fine bins [from, to)
            return cumulative[name][k][None, :] - cumulative[name][k][:, None]

        gain = sum(
            z_exclusion(_target_signal(lambda k: block("train", k), members), block("train", "B"),
                        np.maximum(block("train", "V"), 0.0))
            / max(total[f"Z_{name}"] ** 2, 1e-30)
            for name, members in setup.targets.items()
        )
        allowed = (block("rule", "B") >= setup.min_yield) & (
            relative_uncertainty(block("rule", "B"), block("rule", "V")) <= setup.max_rel_unc)
        gain = np.where(allowed & (grid[None, :] > grid[:, None]), gain - len(setup.targets) * eps, -np.inf)
        best = np.full((n_fine + 1, n_min + 1), -np.inf)  # [edge, number of bins capped at n_min]
        previous = {}
        best[0, 0] = 0.0
        for j in range(1, n_fine + 1):
            for count in range(n_min + 1):
                for before in range(j):
                    new = min(count + 1, n_min)
                    value = best[before, count] + gain[before, j]
                    if value > best[j, new]:
                        best[j, new], previous[(j, new)] = value, (before, count)
        if not np.isfinite(best[n_fine, n_min]):
            raise RuntimeError(f"category {i}: no binning with at least {n_min} bins passes the rule")
        path, state = [n_fine], (n_fine, n_min)
        while state[0] > 0:
            state = previous[state]
            path.append(state[0])
        out.append([float(setup.fine_edges[j]) for j in path[::-1]])
    return out
