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

Site names follow the paper's robot terminology (``src/gm_robotics/analysis/
common.py`` in their released code). Their actor is

    conv3 -> flatten          = h_pre
    linear+ReLU               = h_fc
    state linear              = h_state
    concat(h_fc, h_state)     = readout input
    linear+ReLU               = a_hid

``PolicyProbe.sites`` reports the sites the loaded actor actually exposes:

*Paper configuration* (``--config paper``; ``{rgb, state}`` with
``PaperFeatureNet``): ``conv1`` (post-ReLU conv1), ``conv2`` (post-ReLU conv2),
``h_pre`` (conv3 features), ``h_fc`` (256-d image branch), ``h_concat`` (512-d
concatenation fed to the readout), ``a_hid`` (512-d actor hidden).

*Pixel-only CNN* (``CnnPolicy`` over an image Box): ``h_fc`` (the extractor
features; there is no conv3 tap in plain NatureCNN), ``h_penult`` (activation fed
into the last hidden ``Linear``), ``a_hid`` (``policy_net`` output the action
head reads).

*MlpPolicy* (``FlattenExtractor``, ``features_dim == obs_dim``): there is no
perceptual stage, so only ``h_penult`` and ``a_hid`` exist; their difference is
one depth step (a depth ablation, not a trunk-vs-readout split).

Absolute numbers are comparable only within this repository and across training
checkpoints; they are not comparable to the paper's tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.preprocessing import is_image_space, preprocess_obs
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
        linears = [i for i, m in enumerate(modules) if isinstance(m, torch.nn.Linear)]
        # net_arch=[] (SB3's default for CnnPolicy) leaves the actor with no hidden
        # layer, so h_penult only exists when the head has at least one Linear.
        self._h_penult_index = linears[-1] if linears else None
        self._head_modules = modules[self._h_penult_index:] if linears else []
        # An extractor that changes dimensionality computes features (NatureCNN);
        # FlattenExtractor returns the observation unchanged (features_dim == obs_dim).
        space = getattr(policy, "observation_space", None)
        features_dim = getattr(policy, "features_dim", None)
        extractor = getattr(policy, "features_extractor", None)
        self.has_pre = bool(extractor is not None and hasattr(extractor, "pre_features"))
        self.has_conv_taps = bool(
            extractor is not None
            and all(hasattr(extractor, name) for name in
                    ("conv1_features", "conv2_features", "conv1_to_pre", "conv2_to_pre")))
        self.has_state_branch = bool(extractor is not None and hasattr(extractor, "state_features"))
        if isinstance(space, spaces.Dict):
            # rgb + state: the extractor always computes features.
            self.has_trunk = True
            self.is_image = False
        else:
            obs_dim = int(np.prod(space.shape)) if space is not None else None
            self.has_trunk = bool(obs_dim and features_dim and int(features_dim) != obs_dim)
            self.is_image = is_image_space(space) if space is not None else False

    @property
    def is_dict(self) -> bool:
        return isinstance(getattr(self.policy, "observation_space", None), spaces.Dict)

    @property
    def sites(self) -> tuple[str, ...]:
        sites = []
        if self.has_conv_taps:
            sites.extend(["conv1", "conv2"])
        if self.has_pre:
            sites.append("h_pre")
        if self.has_trunk:
            sites.append("h_fc")
        if self.has_state_branch:
            # Concat of image features and state embedding, fed to the readout.
            sites.append("h_concat")
        elif self._h_penult_index is not None:
            sites.append("h_penult")
        sites.append("a_hid")
        return tuple(sites)

    # -- forward passes ---------------------------------------------------
    def _tensor(self, obs):
        """Observation -> tensor(s) on the policy device (dict observations stay dicts)."""
        if isinstance(obs, dict):
            return {key: torch.as_tensor(np.asarray(value, dtype=np.float32), device=self.device)
                    for key, value in obs.items()}
        if isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], dict):
            keys = obs[0].keys()
            return {key: torch.as_tensor(
                        np.stack([np.asarray(item[key]) for item in obs]).astype(np.float32),
                        device=self.device)
                    for key in keys}
        if isinstance(obs, torch.Tensor):
            return obs.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)

    def _preprocessed(self, obs) -> torch.Tensor:
        return preprocess_obs(self._tensor(obs), self.policy.observation_space,
                              normalize_images=getattr(self.policy, "normalize_images", True))

    def _rgb_activations(self, obs) -> torch.Tensor:
        """The image branch after its linear projection (the paper's ``h_fc``)."""
        extractor = getattr(self.policy, "features_extractor", None)
        if extractor is not None and hasattr(extractor, "rgb_features"):
            with torch.no_grad():
                return extractor.rgb_features(self._preprocessed(obs))
        return self._features(self._tensor(obs))

    def _pre_activations(self, obs) -> torch.Tensor:
        """Conv3 features before the linear projection (the paper's ``h_pre``)."""
        extractor = getattr(self.policy, "features_extractor", None)
        if extractor is None or not hasattr(extractor, "pre_features"):
            raise ValueError("this extractor has no h_pre tap")
        with torch.no_grad():
            return extractor.pre_features(self._preprocessed(obs))

    def _conv_activations(self, obs, site: str) -> torch.Tensor:
        extractor = getattr(self.policy, "features_extractor", None)
        if extractor is None or not self.has_conv_taps:
            raise ValueError("this extractor has no conv taps")
        with torch.no_grad():
            return getattr(extractor, f"{site}_features")(self._preprocessed(obs))

    def _features(self, obs) -> torch.Tensor:
        """Features the actor reads.

        ``share_features_extractor=False`` makes ``extract_features`` return
        ``(actor_features, critic_features)``; the actor sites are read from the
        actor's own trunk.
        """
        feats = self.policy.extract_features(obs)
        return feats[0] if isinstance(feats, tuple) else feats

    def activations(self, obs) -> dict[str, torch.Tensor]:
        """All readable actor sites for a batch of observations."""
        with torch.no_grad():
            x = self._features(self._tensor(obs))
            acts = {}
            if self.has_conv_taps:
                acts["conv1"] = self._conv_activations(obs, "conv1")
                acts["conv2"] = self._conv_activations(obs, "conv2")
            if self.has_pre:
                acts["h_pre"] = self._pre_activations(obs)
            if self.has_trunk:
                acts["h_fc"] = (self._rgb_activations(obs) if self.has_state_branch else x)
            outs = [x]
            for module in self.policy_net:
                x = module(x)
                outs.append(x)
        if self.has_state_branch:
            acts["h_concat"] = outs[0]       # concat(h_fc, h_state), readout input
        elif self._h_penult_index is not None:
            acts["h_penult"] = outs[self._h_penult_index]
        acts["a_hid"] = outs[-1]
        return acts

    def latents(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (readout input, a_hid) for a batch of observations."""
        acts = self.activations(obs)
        readout = "h_concat" if self.has_state_branch else "h_penult"
        if readout not in acts:
            raise ValueError("this actor has no hidden layer; read h_fc and a_hid")
        return acts[readout], acts["a_hid"]

    def site(self, obs, site: str) -> torch.Tensor:
        if site not in self.sites:
            raise ValueError(f"unknown site {site!r}; expected one of {self.sites}")
        return self.activations(obs)[site]

    def mean(self, obs) -> torch.Tensor:
        """Policy mean (the planned step) for a batch of observations."""
        with torch.no_grad():
            return self.action_net(self.latents(obs)[1])  # a_hid

    def sigma(self) -> torch.Tensor:
        return self.log_std.detach().exp()

    def _downstream(self, site: str, h: torch.Tensor,
                    fixed_state: torch.Tensor | None = None) -> torch.Tensor:
        """Map a site activation to the action mean (paper's downstream policy).

        With a concatenated encoder (rgb branch + state projection) the image half
        is only part of the readout's input, so the state half is held fixed.
        """
        extractor = getattr(self.policy, "features_extractor", None)
        if site == "a_hid":
            return self.action_net(h)
        if site in ("conv1", "conv2"):
            if extractor is None or not self.has_conv_taps:
                raise ValueError("this extractor has no conv taps")
            h_pre = getattr(extractor, f"{site}_to_pre")(h)
            return self._downstream("h_pre", h_pre, fixed_state)
        if site == "h_pre":
            if extractor is None or not hasattr(extractor, "rgb_fc"):
                raise ValueError("this extractor has no h_pre tap")
            h = extractor.rgb_fc(h)
            if self.has_state_branch:
                return self._downstream("h_fc", h, fixed_state)
            return self._downstream("h_fc", h)
        if site == "h_fc":
            x = torch.cat([h, fixed_state], dim=1) if self.has_state_branch else h
            for module in self.policy_net:
                x = module(x)
            return self.action_net(x)
        if site == "h_concat":
            x = h
            for module in self.policy_net:
                x = module(x)
            return self.action_net(x)
        # h_penult: activation fed into the last hidden Linear
        x = h
        for module in self._head_modules:
            x = module(x)
        return self.action_net(x)

    def _fixed_state(self, obs) -> torch.Tensor | None:
        """State-branch features that accompany the image trunk, if the encoder has them."""
        extractor = getattr(self.policy, "features_extractor", None)
        if extractor is None or not hasattr(extractor, "state_features"):
            return None
        with torch.no_grad():
            return extractor.state_features(self._preprocessed(obs))

    def jacobian_mean(self, obs, site: str = "a_hid") -> torch.Tensor:
        """d mu / d h at ``site`` for the base observations, shape (N, act, d)."""
        h = self.site(obs, site).detach().requires_grad_(True)
        fixed_state = (self._fixed_state(obs)
                       if self.has_state_branch
                       and site in ("conv1", "conv2", "h_pre", "h_fc") else None)
        with torch.enable_grad():
            mu = self._downstream(site, h, fixed_state)
            grads = [
                torch.autograd.grad(mu[:, k].sum(), h, retain_graph=True, create_graph=False)[0]
                for k in range(mu.shape[1])
            ]
        return torch.stack(grads, dim=1).detach()

    # -- Fisher quantities -------------------------------------------------
    def fisher_geometry(self, base_obs, edit_obs, site: str = "a_hid",
                        jacobian: torch.Tensor | None = None) -> FisherGeometry:
        """World-edit Fisher sensitivity Q, exact KL and the Def. 6 decomposition.

        For a Gaussian policy with state-independent noise the activation-space
        Fisher is F = J_mu^T diag(sigma^-2) J_mu (Prop. 3), which is exact rather
        than a local approximation. Q is evaluated with J at the *base* state.
        ``jacobian`` lets a caller reuse one d mu / d h across goal/proxy/cosine.
        """
        J = self.jacobian_mean(base_obs, site) if jacobian is None else jacobian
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

    def fisher_cosine(self, base_obs, edit_a, edit_b, site: str = "a_hid",
                      jacobian: torch.Tensor | None = None) -> torch.Tensor:
        """Fisher cosine between two world edits at the same base state (Def. 7)."""
        J = self.jacobian_mean(base_obs, site) if jacobian is None else jacobian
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
        if isinstance(getattr(self.policy, "observation_space", None), spaces.Dict):
            raise NotImplementedError(
                "input saliency is defined for Box observations; for {rgb, state} "
                "observe the image and state branches separately")
        obs_t = self._tensor(obs).detach().requires_grad_(True)
        sigma = self.sigma()
        with torch.enable_grad():
            x = self._features(obs_t)
            for module in self.policy_net:
                x = module(x)
            mu = self.action_net(x)
            grads = [
                torch.autograd.grad(mu[:, k].sum(), obs_t, retain_graph=True)[0]
                for k in range(mu.shape[1])
            ]
        J = torch.stack(grads, dim=1).flatten(start_dim=2)  # (N, act, obs_dim), images flattened
        return ((J / sigma.view(1, -1, 1)) ** 2).sum(1)     # (N, obs_dim)

    def branch_saliency(self, obs) -> dict[str, torch.Tensor]:
        """Def. 9 saliency split by observation branch for dict observations.

        Returns ``{"state": (N, state_dim), "rgb": (N, channels*h*w)}``. Gradients are
        taken with respect to the raw observation, so the image values are per pixel
        in 0-255 units (the /255 inside ``extract_features`` is included).
        """
        obs_t = self._tensor(obs)
        if not isinstance(obs_t, dict):
            raise ValueError("branch_saliency needs a dict observation")
        for value in obs_t.values():
            value.requires_grad_(True)
        sigma = self.sigma()
        with torch.enable_grad():
            x = self._features(obs_t)
            for module in self.policy_net:
                x = module(x)
            mu = self.action_net(x)
            keys = list(obs_t.keys())
            grads = [
                torch.autograd.grad(mu[:, k].sum(), [obs_t[key] for key in keys],
                                    retain_graph=True, allow_unused=True)
                for k in range(mu.shape[1])
            ]
        out = {}
        for i, key in enumerate(keys):
            stacked = torch.stack([g[i].flatten(start_dim=1) if g[i] is not None
                                   else torch.zeros(len(mu), 1, device=mu.device)
                                   for g in grads], dim=1)          # (N, act, d)
            out[key] = ((stacked / sigma.view(1, -1, 1)) ** 2).sum(1)
        return out

    def decodability(self, obs, targets, site: str = "a_hid", alpha: float = 1.0) -> float:
        """Held-out R^2 of a linear readout of ``targets`` from one site.

        Mirrors the paper's linear probes: information that is linearly
        available at a site. Returns the mean R^2 over target dimensions.
        """
        return ridge_r2(self.site(obs, site).detach().cpu().numpy(), targets, alpha=alpha)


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
    n_train, dim = X_train.shape
    if dim > n_train:
        # Dual form: same ridge solution, solves an (n_train x n_train) system
        # instead of (dim x dim). h_pre is 9216-d, so the primal form is infeasible.
        dual = X_train @ X_train.T + alpha * np.eye(n_train)
        weights = X_train.T @ np.linalg.solve(dual, Y_train)
    else:
        gram = X_train.T @ X_train + alpha * np.eye(dim)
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

DEFAULT_ALPHAS = tuple(float(a) for a in np.logspace(-4, 4, 17))


def ridge_r2_cv(X, Y, alphas=None, folds: int = 5, train_frac: float = 0.5,
                seed: int = 0, scale: str = "zfix") -> tuple[float, float]:
    """Held-out ridge R^2 with the penalty chosen by k-fold CV on the training half.

    High-dimensional sites (``conv1``/``conv2``/``h_pre`` are 30k/12k/9k wide) cannot
    use a fixed alpha: the right penalty scales with the feature dimension. This
    mirrors the paper's ratio, where the ridge penalty is selected by k-fold CV on
    the train bank and scored once on the held-out half. Returns ``(r2, alpha)``.

    ``scale`` controls feature preprocessing (the paper's options):

    * ``"zfix"`` (default): z-score on train, dropping units whose train sd is below
      1 % of the median unit sd. Near-dead conv units would otherwise blow up on
      the test half.
    * ``"raw"``: single global scale, ``||sd|| / sqrt(D)``.
    * ``"zorig"``: z-score every unit with sd > 1e-8.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = len(X)
    split = int(n * train_frac)
    if n < 6 or split < 3 or n - split < 3:
        return float("nan"), float("nan")
    alphas = tuple(alphas) if alphas is not None else DEFAULT_ALPHAS

    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]
    mean, sd = X_train.mean(0), X_train.std(0)
    if scale == "raw":
        norm = float(np.sqrt(np.mean(sd ** 2)))
        scale_vec = np.full(sd.shape, norm if norm > 1e-12 else 1.0)
        X_train = (X_train - mean) / scale_vec
        X_test = (X_test - mean) / scale_vec
    else:
        live = sd > 1e-8
        if scale == "zfix":
            med = float(np.median(sd[live])) if live.any() else 0.0
            live = sd > 0.01 * med
        X_train = (X_train[:, live] - mean[live]) / sd[live]
        X_test = (X_test[:, live] - mean[live]) / sd[live]

    def mean_r2(Y_true, Y_pred):
        ss_res = np.square(Y_true - Y_pred).sum(0)
        ss_tot = np.square(Y_true - Y_true.mean(0)).sum(0)
        valid = ss_tot > 1e-10
        if not valid.any():
            return float("nan")
        return float(np.mean(1.0 - ss_res[valid] / ss_tot[valid]))

    def dual_system(x_tr, y_tr):
        k = x_tr @ x_tr.T                     # <= n_train x n_train, not dim x dim
        return k, y_tr.mean(0), y_tr - y_tr.mean(0)

    def predict_from_dual(x_tr, k, ym, yc, x_te, alpha):
        coef = np.linalg.solve(k + alpha * np.eye(len(x_tr)), yc)
        return (x_te @ x_tr.T) @ coef + ym

    rng = np.random.default_rng(seed)
    fold_ids = rng.integers(folds, size=len(X_train))
    fold_data = []
    for f in range(folds):
        tr, va = fold_ids != f, fold_ids == f
        if tr.sum() < 2 or va.sum() < 1:
            continue
        k, ym, yc = dual_system(X_train[tr], Y_train[tr])
        fold_data.append((tr, va, k, ym, yc, X_train[va] @ X_train[tr].T))
    best_alpha, best_cv = alphas[0], -np.inf
    for alpha in alphas:
        scores = []
        for tr, va, k, ym, yc, cross in fold_data:
            coef = np.linalg.solve(k + alpha * np.eye(len(k)), yc)
            scores.append(mean_r2(Y_train[va], cross @ coef + ym))
        cv = float(np.nanmean(scores)) if scores else float("nan")
        if np.isfinite(cv) and cv > best_cv:
            best_cv, best_alpha = cv, alpha
    k, ym, yc = dual_system(X_train, Y_train)
    pred = predict_from_dual(X_train, k, ym, yc, X_test, best_alpha)
    return mean_r2(Y_test, pred), float(best_alpha)
