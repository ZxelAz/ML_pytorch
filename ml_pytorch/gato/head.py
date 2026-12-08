"""Gaussian-mixture categorisation head, a PyTorch port of the GMM model of gato-hep (see LICENSE.gato-hep).

The head maps a feature vector x of every event to soft category weights

    gamma_ik = softmax_k( (log N(x_i | mu_k, Sigma_k) + log pi_k) / T )

with trainable centres mu_k, Cholesky factors of Sigma_k and mixture weights pi_k. The hard category is the argmax,
which does not depend on the temperature T.
"""

import math

import torch
from torch import nn


class GatoHead(nn.Module):
    """Gaussian-mixture categories.

    Parameters
    ----------
    n_cats, dim : number of categories (mixture components) and of features.
    temperature : softmax temperature T (a buffer: set it with ``set_temperature``, it is not trained).
    simplex : False: features in [0, 1], centres ``sigmoid(means)``. True: the features are ``dim`` softmax scores of
        a classifier with ``dim + 1`` classes (the last score is 1 - sum); the centres are ``(1 + (dim + 1) d) p - d``
        with ``p = softmax([means, 0])`` and margin ``d = simplex_margin``.
    simplex_margin : margin d above.
    cov_offdiag_damping : multiplies the off-diagonal entries of the Cholesky factors.
    """

    def __init__(self, n_cats, dim, temperature=1.0, simplex=False, simplex_margin=0.05, cov_offdiag_damping=0.1):
        super().__init__()
        self.n_cats, self.dim = int(n_cats), int(dim)
        self.simplex = bool(simplex)
        self.simplex_margin = float(simplex_margin)
        self.cov_offdiag_damping = float(cov_offdiag_damping)
        self.register_buffer("temperature", torch.tensor(float(temperature)))

        self.mixture_logits = nn.Parameter(0.1 * torch.randn(self.n_cats))
        self.means = nn.Parameter(2.0 * torch.randn(self.n_cats, self.dim))
        self.unconstrained_L = nn.Parameter(torch.zeros(self.n_cats, self.dim, self.dim))

        # base width: the volume of the simplex of the features divided among the components
        m = max(self.dim - 1, 1)
        v_simplex = math.sqrt(self.dim) / math.factorial(self.dim - 1)
        v_ball = math.pi ** (m / 2) / math.gamma(m / 2 + 1)
        self.sigma_base = (v_simplex / (self.n_cats * v_ball)) ** (1.0 / m)

    def set_temperature(self, value):
        self.temperature.fill_(float(value))

    def get_scale_tril(self):
        """Lower-triangular Cholesky factors, (n_cats, dim, dim)."""
        raw = torch.tril(self.unconstrained_L)
        diag = torch.diagonal(raw, dim1=-2, dim2=-1)
        off = self.cov_offdiag_damping * (raw - torch.diag_embed(diag))
        return off + torch.diag_embed(self.sigma_base * torch.exp(diag))

    def get_effective_means(self):
        """Centres in the feature space, (n_cats, dim)."""
        if not self.simplex:
            return torch.sigmoid(self.means)
        d = self.simplex_margin
        p = torch.softmax(torch.cat([self.means, torch.zeros_like(self.means[:, :1])], dim=1), dim=1)
        return ((1.0 + (self.dim + 1) * d) * p - d)[:, : self.dim]

    def get_mixture_weight(self):
        """log pi_k, (n_cats,)."""
        return torch.log_softmax(self.mixture_logits, dim=0)

    def component_log_prob(self, x):
        """log N(x_i | mu_k, Sigma_k) + log pi_k, (N, n_cats)."""
        x = torch.as_tensor(x, dtype=self.means.dtype, device=self.means.device)
        if x.ndim == 1:
            x = x[:, None]
        diff = (x[:, None, :] - self.get_effective_means()[None, :, :]).transpose(0, 1)  # (K, N, d)
        scale = self.get_scale_tril()
        z = torch.linalg.solve_triangular(scale, diff.transpose(1, 2), upper=False)  # (K, d, N)
        log_det = torch.log(torch.diagonal(scale, dim1=-2, dim2=-1)).sum(-1)  # (K,)
        log_pdf = -0.5 * (z**2).sum(1) - log_det[:, None] - 0.5 * self.dim * math.log(2.0 * math.pi)
        return log_pdf.T + self.get_mixture_weight()[None, :]

    def get_probs(self, x, temperature=None):
        """Soft assignment gamma, (N, n_cats); rows sum to 1."""
        t = self.temperature if temperature is None else temperature
        return torch.softmax(self.component_log_prob(x) / t, dim=-1)

    @torch.no_grad()
    def get_bin_indices(self, x):
        """Hard category (the most probable component) of every event, (N,)."""
        return self.component_log_prob(x).argmax(dim=-1)

    @torch.no_grad()
    def parameters_dict(self):
        """The parameters that define the categories, as plain lists (for JSON and ``evaluate.assign_components``)."""
        return dict(
            means=self.get_effective_means().cpu().numpy().tolist(),
            scale_tril=self.get_scale_tril().cpu().numpy().tolist(),
            log_mixture_weights=self.get_mixture_weight().cpu().numpy().tolist(),
        )

    def forward(self, x):
        return self.get_probs(x)
