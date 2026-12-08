"""Differentiable Asimov-significance loss of the GATO categories, for any set of signal and background processes.

The loss depends on the events only through sums: per process the soft yield and the sum of squared weights in every
(category, mass bin). "Mass" stands for whatever variable is fitted inside a category. The code is split accordingly,

    statistics(...)            events (chunk) -> sums           (additive: add the sums of the chunks)
    loss_from_statistics(...)  sums -> loss                     (small tensors, float64)

so a full-batch gradient can also be accumulated over chunks of events (``statistics_gradient`` and ``surrogate``).
``gato_loss`` is the two together for the case that all events fit into memory.

Definitions:

* ``b`` is the summed background yield and ``var`` is ``var_factor`` times its sum of squared weights. If the weights
  of a training sample are multiplied by s to give full-sample yields, ``var_factor = 1 / s`` gives the variance of the
  full-sample template.
* In the Asimov Z the signal yield is floored at 0 and the background at ``min_yield``.
* ``loss = -mean_t log Z_t + lam * penalty`` over the targets t (a target is one signal or a sum of signals). The
  penalty, per category and mass bin, grows when the relative statistical uncertainty of the background exceeds
  ``target_unc`` or its yield falls below ``min_yield``.
* With ``floating`` every target that is a single signal is multiplied by the factor that accounts for the other signal
  strengths being free (for two signals sqrt(1 - rho^2), rho their correlation).
"""

from dataclasses import dataclass, field

import torch


@dataclass
class GatoLossConfig:
    signals: tuple  # names of the signal processes
    backgrounds: tuple  # names of the background processes
    targets: dict = field(default_factory=dict)  # name -> tuple of signals; empty: every signal on its own
    floating: bool = False
    lam: float = 1.0  # weight of the penalty
    target_unc: float = 0.27  # relative uncertainty above which a bin is penalised
    min_yield: float = 1.0  # floor of the background in Z and yield below which a bin is penalised
    var_factor: float = 1.0  # variance = var_factor * sum of squared weights of the background (see module doc)
    var_rel_min: float = 1e-4  # below var / B^2 the Z without background uncertainty is used
    bkg_stat: bool = True  # Z with the statistical uncertainty of the background

    def __post_init__(self):
        self.signals, self.backgrounds = tuple(self.signals), tuple(self.backgrounds)
        if not self.signals or not self.backgrounds:
            raise ValueError("at least one signal and one background process are needed")
        if not self.targets:
            self.targets = {s: (s,) for s in self.signals}
        for name, members in self.targets.items():
            unknown = [m for m in members if m not in self.signals]
            if unknown or not members:
                raise ValueError(f"target {name}: members must be signals, got {list(members)}")
        if self.floating and len(self.signals) < 2:
            raise ValueError("floating needs at least two signals")

    @property
    def processes(self):
        return self.signals + self.backgrounds


def exclusion_z2(s, b, var, min_yield=1.0, bkg_stat=True, var_rel_min=1e-4):
    """Squared Asimov exclusion significance per bin (differentiable, float64).

    Z^2 = 2 (S - B ln(1 + S/B)), or with the uncertainty of the background (variance V) the corresponding
    profile-likelihood expression. S is floored at 0 and B at ``min_yield``.
    """
    s = torch.relu(s).to(torch.float64)
    b = torch.clamp(b.to(torch.float64), min=min_yield)
    plain = 2.0 * (s - b * torch.log1p(s / b))
    if not bkg_stat:
        return torch.clamp(plain, min=0.0)
    v = var.to(torch.float64)
    with_unc = v > var_rel_min * b**2
    v = torch.where(with_unc, v, b**2)  # finite inputs for the branch that is not used
    x = torch.sqrt(torch.clamp((s + b) ** 2 - 4.0 * s * b * v / (b + v), min=1e-18))
    # b - s + x in the rationalised form for s > b (no cancellation)
    big = s > b
    den = torch.where(big, x + s - b, torch.ones_like(s))
    b_minus = torch.where(big, 4.0 * s * b**2 / ((b + v) * den), b - s + x)
    b_plus = 4.0 * s * b * v / ((b + v) * (b + s + x))
    unc = 2.0 * (
        s - b * torch.log((b + s + x) / (2.0 * b)) - b**2 / v * torch.log(b_minus / (2.0 * b))
    ) - b_plus * (1.0 + b / v)
    return torch.clamp(torch.where(with_unc, unc, plain), min=0.0)


def statistics(gammas, weights, mass_bin, n_mass_bins):
    """Sums over events, per process: (yield, sum of squared weights), each (n_cats, n_mass_bins).

    gammas, weights, mass_bin: dicts process -> soft assignment (N, n_cats), event weight (N,) and mass-bin index
    (N, long). The result is additive over disjoint sets of events.
    """
    out = {}
    for p, gamma in gammas.items():
        w = weights[p].to(gamma.dtype)
        onehot = torch.nn.functional.one_hot(mass_bin[p], n_mass_bins).to(gamma.dtype)  # (N, M)
        out[p] = (gamma.T @ (w[:, None] * onehot), gamma.T @ ((w**2)[:, None] * onehot))
    return out


def add_statistics(a, b):
    """Sum of two statistics dicts (chunks of events)."""
    return {p: (a[p][0] + b[p][0], a[p][1] + b[p][1]) for p in a}


def floating_factors(signal_yields, variance):
    """For every signal s the factor 1 / ((C^-1)_ss) <= 1, C the correlation matrix of the signal strengths from the
    Fisher information of all bins. Z_s times its square root is the significance with the other strengths free."""
    flat = torch.stack([y.reshape(-1) for y in signal_yields])  # (n_signals, n_bins)
    info = (flat / variance.reshape(1, -1)) @ flat.T
    norm = torch.sqrt(torch.diagonal(info) + 1e-30)
    corr = info / (norm[:, None] * norm[None, :])
    corr = corr + 1e-12 * torch.eye(len(signal_yields), dtype=corr.dtype, device=corr.device)
    return torch.clamp(1.0 / torch.diagonal(torch.linalg.inv(corr)), min=1e-6, max=1.0)


def loss_from_statistics(stats, cfg):
    """Loss from the sums of ``statistics``. Returns (loss, info); info holds z (per target), penalty, n_eff and the
    floating factors per signal (None without ``floating``)."""
    yields = {p: stats[p][0].to(torch.float64) for p in cfg.processes}
    b = sum(yields[p] for p in cfg.backgrounds)
    var = cfg.var_factor * sum(stats[p][1].to(torch.float64) for p in cfg.backgrounds)

    z = [
        torch.sqrt(
            exclusion_z2(sum(yields[m] for m in members), b, var, cfg.min_yield, cfg.bkg_stat, cfg.var_rel_min).sum()
            + 1e-12
        )
        for members in cfg.targets.values()
    ]
    n_target = 1.0 / cfg.target_unc**2
    bp = torch.relu(b)
    n_eff = bp**2 / (torch.relu(var) + 1e-9)
    penalty = (
        torch.relu(1.0 - n_eff / n_target) ** 2 + torch.relu(1.0 - bp / cfg.min_yield) ** 2
    ).sum()
    loss = -sum(torch.log(v) for v in z) / len(z) + cfg.lam * penalty
    factors = None
    if cfg.floating:
        total = torch.clamp(b, min=cfg.min_yield) + torch.relu(var)
        factors = floating_factors([yields[s] for s in cfg.signals], total)
        for members in cfg.targets.values():
            if len(members) == 1:
                loss = loss - 0.5 * torch.log(factors[cfg.signals.index(members[0])]) / len(z)
    info = dict(z=torch.stack(z), penalty=penalty, n_eff=n_eff, floating_factors=factors)
    return loss, info


def statistics_gradient(stats, cfg):
    """First pass of a chunked full-batch step. ``stats``: summed statistics (computed without grad). Returns
    (loss value, info, grads) with grads[p] = (dL/d yield, dL/d sumw2), zeros where the loss does not depend on the
    sum (the squared weights of the signals)."""
    leaves = {p: (y.detach().clone().requires_grad_(), s2.detach().clone().requires_grad_()) for p, (y, s2) in stats.items()}
    loss, info = loss_from_statistics(leaves, cfg)
    flat = [t for pair in leaves.values() for t in pair]
    grads = torch.autograd.grad(loss, flat, allow_unused=True)
    out = {}
    for i, p in enumerate(leaves):
        out[p] = tuple(
            torch.zeros_like(t) if grads[2 * i + j] is None else grads[2 * i + j] for j, t in enumerate(leaves[p])
        )
    return loss.detach(), info, out


def surrogate(grads, part):
    """Second pass: the scalar whose gradient with respect to the parameters is the contribution of a chunk of events
    to the full-batch gradient, <dL/dS, S_chunk(theta)>. ``part`` is ``statistics`` of the chunk (with grad)."""
    return sum((grads[p][0] * part[p][0]).sum() + (grads[p][1] * part[p][1]).sum() for p in part)


def gato_loss(gammas, weights, mass_bin, n_mass_bins, cfg):
    """Loss from the soft assignments of all events (one call; see ``statistics`` for chunked use)."""
    return loss_from_statistics(statistics(gammas, weights, mass_bin, n_mass_bins), cfg)
