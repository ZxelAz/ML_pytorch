"""Training of the GATO head on fixed features (the scores of an already trained classifier).

Full batch, RMSprop with the update rule of Keras (``v = rho v + (1 - rho) g^2``, ``theta -= lr g / sqrt(v + eps)``,
eps inside the square root; ``torch.optim.RMSprop`` differs), cosine learning-rate schedule and exponential temperature
schedule, both updated at the start of every epoch.
"""

import math

import numpy as np
import torch

from ml_pytorch.gato.loss import add_statistics, gato_loss, statistics, statistics_gradient, surrogate


class KerasRMSprop(torch.optim.Optimizer):
    """RMSprop as in Keras (rho 0.9, epsilon 1e-7 inside the square root, no momentum, not centred)."""

    def __init__(self, params, lr=0.05, rho=0.9, epsilon=1e-7):
        super().__init__(params, dict(lr=lr, rho=rho, epsilon=epsilon))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(p)
                v = state["velocity"]
                v.mul_(group["rho"]).add_(p.grad.square(), alpha=1.0 - group["rho"])
                p.sub_(group["lr"] * p.grad / torch.sqrt(v + group["epsilon"]))


def schedule(mode, initial, final, epoch, total):
    """Value at ``epoch`` of an exponential or cosine schedule from ``initial`` to ``final``."""
    tau = epoch / max(1, total)
    if mode == "exponential":
        return initial * (final / initial) ** tau
    if mode == "cosine":
        return final + 0.5 * (initial - final) * (1.0 + math.cos(math.pi * tau))
    raise ValueError(f"unknown schedule {mode!r}")


def _chunked_gradient(head, features, weights, mass_bin, n_mass_bins, loss_cfg, chunk_size):
    """Full-batch gradient accumulated over chunks of events; returns (loss, info)."""

    def chunks():
        for p in loss_cfg.processes:
            for lo in range(0, len(features[p]), chunk_size):
                yield p, slice(lo, lo + chunk_size)

    def part(p, sl):
        return statistics({p: head.get_probs(features[p][sl])}, {p: weights[p][sl]}, {p: mass_bin[p][sl]}, n_mass_bins)

    total = {}
    with torch.no_grad():
        for p, sl in chunks():
            s = part(p, sl)
            total[p] = add_statistics({p: total[p]}, s)[p] if p in total else s[p]
    loss, info, grads = statistics_gradient(total, loss_cfg)
    for p, sl in chunks():
        surrogate(grads, part(p, sl)).backward()
    return loss, info


def fit_head(head, features, weights, mass_bin, n_mass_bins, loss_cfg, epochs=800, lr=0.05, lr_final=0.001,
             t_initial=1.0, t_final=0.05, chunk_size=None, callback=None):
    """Trains ``head`` in place on features / weights / mass_bin (dicts process -> tensors of the training events, on the
    device of the head; the weights scaled to the yields of the full sample). ``chunk_size``: accumulate the gradient
    over chunks of that many events, for samples that do not fit into memory. Returns [(loss, penalty)] per epoch."""
    optimizer = KerasRMSprop(head.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = schedule("cosine", lr, lr_final, epoch, epochs)
        head.set_temperature(schedule("exponential", t_initial, t_final, epoch, epochs))
        optimizer.zero_grad(set_to_none=True)
        if chunk_size:
            loss, info = _chunked_gradient(head, features, weights, mass_bin, n_mass_bins, loss_cfg, chunk_size)
        else:
            gammas = {p: head.get_probs(features[p]) for p in loss_cfg.processes}
            loss, info = gato_loss(gammas, weights, mass_bin, n_mass_bins, loss_cfg)
            loss.backward()
        optimizer.step()
        history.append((float(loss.detach()), float(info["penalty"].detach())))
        if callback is not None:
            callback(epoch, head, loss, info)
    if history and not np.isfinite(history[-1][0]):
        raise FloatingPointError(f"the loss is not finite after {epochs} epochs")
    return history


@torch.no_grad()
def initialise_on_data(head, features, signals, backgrounds, rng):
    """Puts the centres on training events (half of them drawn from the signals, half from the backgrounds), so that no
    component starts far from every event. ``features``: process -> (N, d) array of the training events, ``rng``: numpy
    Generator."""
    n_cats = head.n_cats
    points = []
    for group, n in ((signals, n_cats - n_cats // 2), (backgrounds, n_cats // 2)):
        for i in range(n):
            pool = features[group[i % len(group)]]
            if not len(pool):
                raise ValueError(f"no training event of process {group[i % len(group)]}")
            points.append(pool[rng.choice(len(pool))])
    q = np.array(points, dtype=np.float64)
    if not head.simplex:  # centres = sigmoid(means)
        q = np.clip(q, 0.01, 0.99)
        means = np.log(q / (1.0 - q))
    else:
        d, m = head.simplex_margin, head.dim
        p = np.concatenate([q, 1.0 - q.sum(1, keepdims=True)], axis=1)
        p = np.clip((np.clip(p, 0.0, 1.0) + d) / (1.0 + (m + 1) * d), 1e-4, None)
        means = np.log(p[:, :m] / p[:, m:])
    head.means.copy_(torch.as_tensor(means, dtype=head.means.dtype))
