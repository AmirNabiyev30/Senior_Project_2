"""Unit tests for the online Fisher diagnostics (no MuJoCo, no training).

Run: python -m pytest tests/test_online_fisher.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from online_fisher import (  # noqa: E402
    PolicyProbe, ridge_r2, signed_follow, target_enrichment,
)

OBS_DIM, HIDDEN, ACT = 7, 9, 3


def stub_policy(seed: int = 0):
    torch.manual_seed(seed)
    policy = SimpleNamespace(
        mlp_extractor=SimpleNamespace(
            policy_net=nn.Sequential(
                nn.Linear(OBS_DIM, HIDDEN), nn.Tanh(),
                nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
            )
        ),
        action_net=nn.Linear(HIDDEN, ACT),
        log_std=nn.Parameter(torch.zeros(ACT)),
        device=torch.device("cpu"),
    )
    policy.extract_features = lambda obs: obs.reshape(obs.shape[0], -1)
    return policy


def random_obs(n=16, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, OBS_DIM, generator=generator)


def test_gaussian_quadratic_is_exactly_twice_the_kl_at_h_fc():
    """Prop. 3: with an affine head, Q = ||diag(1/sigma) W Delta h||^2 is exact."""
    probe = PolicyProbe(stub_policy())
    base, edit = random_obs(), random_obs(seed=2)
    geometry = probe.fisher_geometry(base, edit, "h_fc")
    assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-6)


def test_h_pre_jacobian_pulls_back_through_the_last_layer():
    """d mu / d h_pre must equal (d mu / d h_fc)(d h_fc / d h_pre)."""
    probe = PolicyProbe(stub_policy())
    obs = random_obs()
    jac_pre = probe.jacobian_mean(obs, "h_pre")[0]
    jac_fc = probe.jacobian_mean(obs, "h_fc")[0]
    h_pre, h_fc = (t[0] for t in probe.latents(obs))
    last_linear = probe._head_modules[0]
    # h_fc = tanh(W h_pre + b) for this stub, so dh_fc/dh_pre = diag(1 - h_fc^2) W.
    d_fc = torch.diag(1.0 - h_fc.square()) @ last_linear.weight
    assert torch.allclose(jac_pre, jac_fc @ d_fc, atol=1e-6)


def test_relative_gain_and_fisher_units_factor_the_quadratic():
    """Def. 6 identity: Q = (fisher units)^2 * tr(F)."""
    probe = PolicyProbe(stub_policy())
    geometry = probe.fisher_geometry(random_obs(), random_obs(seed=3), "h_fc")
    assert torch.allclose(geometry.Q, geometry.fisher_unit.square() * geometry.trace, rtol=1e-4)
    expected = geometry.Q / (geometry.trace * geometry.delta_norm.square())
    assert torch.allclose(geometry.rel_gain, expected, rtol=1e-4)


def test_fisher_cosine_matches_its_definition_and_stays_in_range():
    """Cos(Delta, Delta) = 1 for any edit, and values never leave [-1, 1]."""
    probe = PolicyProbe(stub_policy())
    base, edit_a, edit_b = random_obs(), random_obs(seed=4), random_obs(seed=6)
    self_cosine = probe.fisher_cosine(base, edit_a, edit_a, "h_fc")
    assert torch.allclose(self_cosine, torch.ones(len(base)), atol=1e-5)
    cosine = probe.fisher_cosine(base, edit_a, edit_b, "h_fc")
    # Independent recomputation straight from the definition (Def. 7).
    J = probe.jacobian_mean(base, "h_fc")
    sigma = probe.sigma()
    base_h = probe.site(base, "h_fc")
    g_a = (J @ (probe.site(edit_a, "h_fc") - base_h).unsqueeze(-1)).squeeze(-1) / sigma
    g_b = (J @ (probe.site(edit_b, "h_fc") - base_h).unsqueeze(-1)).squeeze(-1) / sigma
    expected = (g_a * g_b).sum(-1) / (g_a.norm(dim=-1) * g_b.norm(dim=-1))
    assert torch.allclose(cosine, expected, atol=1e-5)
    assert (cosine.abs() <= 1.0 + 1e-6).all()


def test_signed_follow_points_from_the_old_goal_toward_the_new_one():
    tip = np.array([[0.0, 0.0]])
    old, new = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    axis = np.array([[-1.0, 1.0]]) / np.sqrt(2.0)
    toward = signed_follow(np.zeros((1, 2)), 0.1 * axis, tip, old, new)
    away = signed_follow(np.zeros((1, 2)), -0.1 * axis, tip, old, new)
    twice = signed_follow(np.zeros((1, 2)), 0.2 * axis, tip, old, new)
    assert toward.item() > 0 > away.item()
    assert twice.item() == pytest.approx(2 * toward.item())
    # An edit that does not move the goal has no direction to project onto.
    assert signed_follow(np.zeros((1, 2)), np.ones((1, 2)), tip, old, old).item() == 0.0


def test_fisher_cosine_recovers_the_angle_between_edits_for_a_linear_policy():
    """With an identity policy, Fisher cosine must reduce to the plain angle between edits."""
    policy = SimpleNamespace(
        mlp_extractor=SimpleNamespace(
            policy_net=nn.Sequential(nn.Linear(2, 2, bias=False), nn.Identity())),
        action_net=nn.Linear(2, 2, bias=False),
        log_std=nn.Parameter(torch.zeros(2)),
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        policy.mlp_extractor.policy_net[0].weight.copy_(torch.eye(2))
        policy.action_net.weight.copy_(torch.eye(2))
    policy.extract_features = lambda obs: obs.reshape(obs.shape[0], -1)

    probe = PolicyProbe(policy)
    base = torch.zeros(1, 2)
    right, up = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    cosine = probe.fisher_cosine(base, right, up, "h_fc")
    assert cosine.item() == pytest.approx(0.0, abs=1e-6)
    opposite = probe.fisher_cosine(base, right, -right, "h_fc")
    assert opposite.item() == pytest.approx(-1.0, abs=1e-6)
    # With d mu / d obs = I and sigma = 1, every input Fisher entry must be 1.
    saliency = probe.input_saliency(torch.tensor([[2.0, 3.0]]))
    assert torch.allclose(saliency, torch.ones_like(saliency), atol=1e-6)


def test_target_enrichment_compares_inside_and_outside_saliency():
    concentrated = np.array([[0.0, 0.0, 9.0, 1.0]])
    uniform = np.ones((1, 4))
    assert target_enrichment(concentrated, [2]) == pytest.approx(4 * 9 / 10)
    assert target_enrichment(uniform, [2]) == pytest.approx(1.0)


def test_ridge_decodability_separates_linear_signal_from_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6))
    Y = X @ rng.normal(size=(6, 2))
    assert ridge_r2(X, Y, alpha=0.1) > 0.99
    noise = rng.normal(size=(400, 2))
    assert ridge_r2(X, noise, alpha=0.1) < 0.1


def test_sb3_actor_critic_policy_is_supported():
    """Real SB3 policy: same Q = 2 KL identity and finite quantities end to end."""
    pytest.importorskip("stable_baselines3")
    from gymnasium import spaces
    from stable_baselines3.common.policies import ActorCriticPolicy

    policy = ActorCriticPolicy(
        observation_space=spaces.Box(-1, 1, shape=(OBS_DIM,), dtype=np.float32),
        action_space=spaces.Box(-1, 1, shape=(ACT,), dtype=np.float32),
        lr_schedule=lambda _: 3e-4, net_arch=[HIDDEN, HIDDEN],
    )
    probe = PolicyProbe(policy)
    base = random_obs().numpy().astype(np.float32)
    edit = random_obs(seed=5).numpy().astype(np.float32)
    geometry = probe.fisher_geometry(base, edit, "h_fc")
    assert torch.isfinite(geometry.Q).all()
    assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-5)
    saliency = probe.input_saliency(base)
    assert saliency.shape == (len(base), OBS_DIM) and torch.isfinite(saliency).all()
