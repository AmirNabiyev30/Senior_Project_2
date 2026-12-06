"""Training-time policy diagnostics following Barth et al. (2026).

The paper "What happens to the goal? Distinct failures of policy alignment in
goal misgeneralization" (arXiv:2610.19731) measures where goal information is
lost inside a *trained* policy. Its outlook section names the missing piece we
need here: opening up the training dynamics, i.e. watching the goal be lost
while the agent learns.

This module implements the paper's analysis machinery so it can be run against
PPO checkpoints during training:

  * activation-space Fisher quadratic ``Q_e`` at an internal representation
    site (Def. 4-5; Prop. 3 gives the closed form for Gaussian policies),
  * the Fisher sensitivity decomposition into a relative gain ``G`` and a
    displacement in Fisher units (Def. 6),
  * the Fisher cosine between two world edits (Def. 7),
  * the continuous signed follow of the planned step (Def. 11),
  * policy-Fisher input saliency and target enrichment (Def. 9),
  * linear decodability of the goal from a representation site.

Deviation from the paper, stated once here and not repeated elsewhere: their
robot policies split the actor into a CNN trunk (``h_pre``), a linear+ReLU
readout (``h_fc``) and a separate body-state embedding. The Stable-Baselines3
``MlpPolicy`` we train has one vector observation and no separate body
embedding, so we read two sites of the same MLP:

    h_pre = the activation fed into the last hidden ``Linear`` of the actor MLP
    h_fc  = the latent the action head reads (the paper's ``h_fc`` analogue)

Absolute numbers are comparable only within this repository and across training
checkpoints; they are not comparable to the paper's tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SITES = ("h_pre", "h_fc")
EPS = 1e-12


def _unit(v: np.ndarray) -> np.ndarray:
    """Row-wise unit vectors, safe for zero rows."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


def signed_follow(mu_base, mu_edit, tip, old_goal, new_goal) -> np.ndarray:
    """Continuous signed follow of the planned step, Def. 11 of the paper.

    The paper's formula is

        SF_e(s) = (step(s_e) - step(s)) . (t_hat_e(s_e) - t_hat_e(s))
                  / ||t_hat_e(s_e) - t_hat_e(s)||

    where ``t_hat_e`` points from the robot to the edited object. A world edit
    that relocates the goal keeps the robot pose fixed, so evaluating
    ``t_hat_e`` before and after the edit would give the same vector. We use the
    reading that makes the formula well defined and matches the paper's prose
    ("how far the planned step turns toward the object's *new place*"):

        t_hat_e(s)   = unit vector from the fingertip to the object's OLD place
        t_hat_e(s_e) = unit vector from the fingertip to the object's NEW place

    Positive SF means the edit turns the planned step from the old place toward
    the new place. Returns one value per state, in action units.

    Args:
        mu_base, mu_edit: (N, act) planned steps (policy means) before/after.
        tip: (N, 2) fingertip positions (unchanged by a static goal edit).
        old_goal, new_goal: (N, 2) goal position before/after the edit.
    """
    mu_base = np.asarray(mu_base, dtype=float)
    mu_edit = np.asarray(mu_edit, dtype=float)
    tip = np.asarray(tip, dtype=float)
    old_goal = np.asarray(old_goal, dtype=float)
    new_goal = np.asarray(new_goal, dtype=float)
    axis = _unit(new_goal - tip) - _unit(old_goal - tip)
    norm = np.linalg.norm(axis, axis=-1)
    delta_step = mu_edit - mu_base
    projection = np.einsum("ij,ij->i", delta_step, axis)
    return np.where(norm > 1e-9, projection / np.maximum(norm, 1e-12), 0.0)


@dataclass
class FisherGeometry:
    """Per-state quantities from one world edit at one representation site."""

    Q: torch.Tensor            # (N,) Fisher quadratic Delta^T F Delta
    kl: torch.Tensor           # (N,) exact Gaussian KL between base and edit
    delta_norm: torch.Tensor   # (N,) Euclidean size of the representation edit
    mean_shift: torch.Tensor   # (N,) L2 change of the action mean
    rel_gain: torch.Tensor     # (N,) Q / (tr(F) ||Delta||^2), Def. 6
    fisher_unit: torch.Tensor  # (N,) ||F^{1/2} Delta|| / sqrt(tr F), Def. 6
    trace: torch.Tensor        # (N,) tr(F)

    def mean_row(self, prefix: str = "") -> dict[str, float]:
        """Mean over states, as plain floats ready for a CSV row."""
        return {
            f"{prefix}Q": float(self.Q.mean()),
            f"{prefix}kl": float(self.kl.mean()),
            f"{prefix}delta_l2": float(self.delta_norm.mean()),
            f"{prefix}mean_shift_l2": float(self.mean_shift.mean()),
            f"{prefix}rel_gain": float(self.rel_gain.mean()),
            f"{prefix}fisher_unit": float(self.fisher_unit.mean()),
            f"{prefix}fisher_trace": float(self.trace.mean()),
        }


class PolicyProbe:
    """Read a Stable-Baselines3 actor at two sites and measure its Fisher geometry.

    Works with any policy exposing ``extract_features``, ``mlp_extractor.policy_net``,
    ``action_net`` and a state-independent ``log_std`` (SB3 ``ActorCriticPolicy``
    with a diagonal Gaussian). The ``policy`` argument only needs those
    attributes, so tests can pass a light-weight stub.
    """

    def __init__(self, policy):
        self.policy = policy
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net
        self.log_std = policy.log_std
        if self.log_std is None:
            raise ValueError("PolicyProbe needs state-independent log_std (DiagGaussian)")
        self.device = getattr(policy, "device", torch.device("cpu"))
        modules = list(self.policy_net)
        last_linear = max(i for i, m in enumerate(modules) if isinstance(m, torch.nn.Linear))
        self._head_modules = modules[last_linear:]
        self._h_pre_index = last_linear  # policy_net output index that feeds the last Linear

    # -- forward passes ---------------------------------------------------
    def _tensor(self, obs) -> torch.Tensor:
        if isinstance(obs, torch.Tensor):
            return obs.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)

    def latents(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (h_pre, h_fc) for a batch of observations."""
        with torch.no_grad():
            x = self.policy.extract_features(self._tensor(obs))
            outs = [x]
            for module in self.policy_net:
                x = module(x)
                outs.append(x)
        return outs[self._h_pre_index], outs[-1]

    def site(self, obs, site: str) -> torch.Tensor:
        h_pre, h_fc = self.latents(obs)
        return h_pre if site == "h_pre" else h_fc

    def mean(self, obs) -> torch.Tensor:
        """Policy mean (the planned step) for a batch of observations."""
        with torch.no_grad():
            return self.action_net(self.latents(obs)[1])

    def sigma(self) -> torch.Tensor:
        return self.log_std.detach().exp()

    def _downstream(self, site: str, h: torch.Tensor) -> torch.Tensor:
        """Map a site activation to the action mean (paper's downstream policy)."""
        if site == "h_fc":
            return self.action_net(h)
        x = h
        for module in self._head_modules:
            x = module(x)
        return self.action_net(x)

    def jacobian_mean(self, obs, site: str = "h_fc") -> torch.Tensor:
        """d mu / d h at ``site`` for the base observations, shape (N, act, d)."""
        h = self.site(obs, site).detach().requires_grad_(True)
        with torch.enable_grad():
            mu = self._downstream(site, h)
            grads = [
                torch.autograd.grad(mu[:, k].sum(), h, retain_graph=True, create_graph=False)[0]
                for k in range(mu.shape[1])
            ]
        return torch.stack(grads, dim=1).detach()

    # -- Fisher quantities -------------------------------------------------
    def fisher_geometry(self, base_obs, edit_obs, site: str = "h_fc") -> FisherGeometry:
        """World-edit Fisher sensitivity Q, exact KL and the Def. 6 decomposition.

        For a Gaussian policy with state-independent noise the activation-space
        Fisher is F = J_mu^T diag(sigma^-2) J_mu (Prop. 3), which is exact rather
        than a local approximation. Q is evaluated with J at the *base* state.
        """
        J = self.jacobian_mean(base_obs, site)                  # (N, act, d)
        delta = self.site(edit_obs, site) - self.site(base_obs, site)
        sigma = self.sigma()

        scaled_delta = (J @ delta.unsqueeze(-1)).squeeze(-1) / sigma  # (N, act)
        Q = scaled_delta.square().sum(-1)

        mu_base, mu_edit = self.mean(base_obs), self.mean(edit_obs)
        kl = 0.5 * (((mu_edit - mu_base) / sigma) ** 2).sum(-1)

        trace = (J / sigma.view(1, -1, 1)).square().sum(dim=(1, 2))
        delta_sq = delta.square().sum(-1)
        rel_gain = Q / (trace * delta_sq).clamp_min(EPS)
        fisher_unit = (Q / trace.clamp_min(EPS)).clamp_min(0.0).sqrt()

        return FisherGeometry(
            Q=Q, kl=kl, delta_norm=delta_sq.clamp_min(0.0).sqrt(),
            mean_shift=(mu_edit - mu_base).norm(dim=-1),
            rel_gain=rel_gain, fisher_unit=fisher_unit, trace=trace,
        )

    def fisher_cosine(self, base_obs, edit_a, edit_b, site: str = "h_fc") -> torch.Tensor:
        """Fisher cosine between two world edits at the same base state (Def. 7)."""
        J = self.jacobian_mean(base_obs, site)
        base = self.site(base_obs, site)
        delta_a = self.site(edit_a, site) - base
        delta_b = self.site(edit_b, site) - base
        sigma = self.sigma()
        g_a = (J @ delta_a.unsqueeze(-1)).squeeze(-1) / sigma
        g_b = (J @ delta_b.unsqueeze(-1)).squeeze(-1) / sigma
        num = (g_a * g_b).sum(-1)
        den = g_a.norm(dim=-1) * g_b.norm(dim=-1)
        return (num / den.clamp_min(EPS)).clamp(-1.0, 1.0)

    def input_saliency(self, obs) -> torch.Tensor:
        """Diagonal policy-Fisher saliency over observation coordinates (Def. 9)."""
        obs_t = self._tensor(obs).detach().requires_grad_(True)
        sigma = self.sigma()
        with torch.enable_grad():
            x = self.policy.extract_features(obs_t)
            for module in self.policy_net:
                x = module(x)
            mu = self.action_net(x)
            grads = [
                torch.autograd.grad(mu[:, k].sum(), obs_t, retain_graph=True)[0]
                for k in range(mu.shape[1])
            ]
        J = torch.stack(grads, dim=1)                       # (N, act, obs_dim)
        return ((J / sigma.view(1, -1, 1)) ** 2).sum(1)     # (N, obs_dim)

    def decodability(self, obs, targets, site: str = "h_fc", alpha: float = 1.0) -> float:
        """Held-out R^2 of a linear readout of ``targets`` from one site.

        Mirrors the paper's linear probes: information that is linearly
        available at a site. Returns the mean R^2 over target dimensions.
        """
        h_pre, h_fc = self.latents(obs)
        return ridge_r2((h_pre if site == "h_pre" else h_fc).numpy(), targets, alpha=alpha)


def ridge_r2(X, Y, alpha: float = 1.0, train_frac: float = 0.5) -> float:
    """Closed-form ridge regression R^2 with a deterministic first/second-half split.

    Standardisation and the ridge penalty are fitted on the training half only,
    so the score is a held-out measure of linear decodability.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = len(X)
    split = int(n * train_frac)
    if n < 6 or split < 3 or n - split < 3:
        return float("nan")
    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]
    mean, scale = X_train.mean(0), X_train.std(0)
    scale[scale < 1e-8] = 1.0
    X_train = (X_train - mean) / scale
    X_test = (X_test - mean) / scale
    gram = X_train.T @ X_train + alpha * np.eye(X_train.shape[1])
    weights = np.linalg.solve(gram, X_train.T @ Y_train)
    residual = Y_test - X_test @ weights
    ss_res = np.square(residual).sum(0)
    ss_tot = np.square(Y_test - Y_test.mean(0)).sum(0)
    valid = ss_tot > 1e-10
    if not valid.any():
        return float("nan")
    r2 = 1.0 - ss_res[valid] / ss_tot[valid]
    return float(np.mean(r2))


def target_enrichment(saliency, indices, eps: float = 1e-12) -> float:
    """Paper's enrichment E_R: saliency per pixel in R over saliency per pixel overall."""
    S = np.asarray(saliency, dtype=float)
    if S.ndim == 1:
        S = S[None, :]
    dim = S.shape[1]
    inside = S[:, indices].sum(1)
    total = S.sum(1)
    return float((dim / len(indices) * inside / np.maximum(total, eps)).mean())
