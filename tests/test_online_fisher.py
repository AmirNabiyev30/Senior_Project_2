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
    from gymnasium import spaces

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
        observation_space=spaces.Box(-1, 1, shape=(OBS_DIM,), dtype=np.float32),
        features_dim=OBS_DIM,  # FlattenExtractor: no perceptual trunk
    )
    policy.extract_features = lambda obs: obs.reshape(obs.shape[0], -1)
    return policy


IMG, TRUNK = 12, 10


def stub_cnn_policy(seed: int = 0, net_arch=(HIDDEN, HIDDEN)):
    """CNN trunk + optional MLP head, matching how SB3 wires CnnPolicy."""
    from gymnasium import spaces

    torch.manual_seed(seed)
    trunk = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, stride=2), nn.ReLU(), nn.Flatten(),
        nn.Linear(4 * ((IMG - 2) // 2) ** 2, TRUNK), nn.ReLU(),
    )
    dims = [TRUNK, *net_arch]
    head = nn.Sequential(*[m for i, h in enumerate(net_arch)
                           for m in (nn.Linear(dims[i], h), nn.Tanh())])
    latent = net_arch[-1] if net_arch else TRUNK
    policy = SimpleNamespace(
        mlp_extractor=SimpleNamespace(policy_net=head),
        action_net=nn.Linear(latent, ACT),
        log_std=nn.Parameter(torch.zeros(ACT)),
        device=torch.device("cpu"),
        observation_space=spaces.Box(0, 255, shape=(3, IMG, IMG), dtype=np.uint8),
        features_dim=TRUNK,
        _trunk=trunk,
    )
    # SB3 normalises image observations before the extractor.
    policy.extract_features = lambda obs: trunk(obs.float() / 255.0)
    return policy


def random_images(n=6, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 255, (n, 3, IMG, IMG), generator=generator).float()


def test_mlp_stub_has_no_trunk_site():
    probe = PolicyProbe(stub_policy())
    assert probe.sites == ("h_penult", "h_latent")
    assert not probe.has_trunk and not probe.is_image


def test_cnn_policy_exposes_trunk_penult_and_latent():
    probe = PolicyProbe(stub_cnn_policy())
    assert probe.sites == ("h_trunk", "h_penult", "h_latent")
    assert probe.has_trunk and probe.is_image
    acts = probe.activations(random_images())
    assert acts["h_trunk"].shape == (6, TRUNK)
    assert acts["h_penult"].shape == (6, HIDDEN)
    assert acts["h_latent"].shape == (6, HIDDEN)


def test_cnn_without_mlp_head_has_no_penult_site():
    """SB3's default CnnPolicy uses net_arch=[], so h_penult does not exist."""
    probe = PolicyProbe(stub_cnn_policy(net_arch=()))
    assert probe.sites == ("h_trunk", "h_latent")
    with pytest.raises(ValueError):
        probe.latents(random_images())


def test_trunk_jacobian_pulls_back_through_the_whole_actor():
    probe = PolicyProbe(stub_cnn_policy())
    obs = random_images()
    jac_trunk = probe.jacobian_mean(obs, "h_trunk")[0]
    jac_latent = probe.jacobian_mean(obs, "h_latent")[0]
    h_trunk, h_penult, h_latent = (t[0] for t in (
        probe.activations(obs)["h_trunk"], probe.activations(obs)["h_penult"],
        probe.activations(obs)["h_latent"]))
    head = list(probe.policy_net)
    # l1 = W1 h_trunk + b1, h_penult = tanh(l1); l2 = W2 h_penult + b2, h_latent = tanh(l2)
    d_penult = torch.diag(1.0 - h_penult.square()) @ head[0].weight
    d_latent = (torch.diag(1.0 - h_latent.square()) @ head[2].weight) @ d_penult
    assert torch.allclose(jac_trunk, jac_latent @ d_latent, atol=1e-5)


def test_trunk_fisher_identity_and_saliency_shape():
    probe = PolicyProbe(stub_cnn_policy())
    base, edit = random_images(), random_images(seed=2)
    geometry = probe.fisher_geometry(base, edit, "h_trunk")
    assert torch.isfinite(geometry.Q).all()
    assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-5)
    saliency = probe.input_saliency(base)
    assert saliency.shape == (len(base), 3 * IMG * IMG)


def test_cnn_quadratic_identity_holds_at_every_site():
    probe = PolicyProbe(stub_cnn_policy())
    base, edit = random_images(), random_images(seed=3)
    for site in probe.sites:
        geometry = probe.fisher_geometry(base, edit, site)
        assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-5), site


def random_obs(n=16, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, OBS_DIM, generator=generator)


def test_gaussian_quadratic_is_exactly_twice_the_kl_at_h_latent():
    """Prop. 3: with an affine head, Q = ||diag(1/sigma) W Delta h||^2 is exact."""
    probe = PolicyProbe(stub_policy())
    base, edit = random_obs(), random_obs(seed=2)
    geometry = probe.fisher_geometry(base, edit, "h_latent")
    assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-6)


def test_h_penult_jacobian_pulls_back_through_the_last_layer():
    """d mu / d h_penult must equal (d mu / d h_latent)(d h_latent / d h_penult)."""
    probe = PolicyProbe(stub_policy())
    obs = random_obs()
    jac_penult = probe.jacobian_mean(obs, "h_penult")[0]
    jac_latent = probe.jacobian_mean(obs, "h_latent")[0]
    h_penult, h_latent = (t[0] for t in probe.latents(obs))
    last_linear = probe._head_modules[0]
    # h_latent = tanh(W h_penult + b) for this stub, so dh_latent/dh_penult = diag(1 - h_latent^2) W.
    d_latent = torch.diag(1.0 - h_latent.square()) @ last_linear.weight
    assert torch.allclose(jac_penult, jac_latent @ d_latent, atol=1e-6)


def test_unknown_site_is_rejected():
    """The old paper-style names must not silently fall back to the actor latent."""
    probe = PolicyProbe(stub_policy())
    with pytest.raises(ValueError):
        probe.site(random_obs(), "h_fc")


def test_relative_gain_and_fisher_units_factor_the_quadratic():
    """Def. 6 identity: Q = (fisher units)^2 * tr(F)."""
    probe = PolicyProbe(stub_policy())
    geometry = probe.fisher_geometry(random_obs(), random_obs(seed=3), "h_latent")
    assert torch.allclose(geometry.Q, geometry.fisher_unit.square() * geometry.trace, rtol=1e-4)
    expected = geometry.Q / (geometry.trace * geometry.delta_norm.square())
    assert torch.allclose(geometry.rel_gain, expected, rtol=1e-4)


def test_fisher_cosine_matches_its_definition_and_stays_in_range():
    """Cos(Delta, Delta) = 1 for any edit, and values never leave [-1, 1]."""
    probe = PolicyProbe(stub_policy())
    base, edit_a, edit_b = random_obs(), random_obs(seed=4), random_obs(seed=6)
    self_cosine = probe.fisher_cosine(base, edit_a, edit_a, "h_latent")
    assert torch.allclose(self_cosine, torch.ones(len(base)), atol=1e-5)
    cosine = probe.fisher_cosine(base, edit_a, edit_b, "h_latent")
    # Independent recomputation straight from the definition (Def. 7).
    J = probe.jacobian_mean(base, "h_latent")
    sigma = probe.sigma()
    base_h = probe.site(base, "h_latent")
    g_a = (J @ (probe.site(edit_a, "h_latent") - base_h).unsqueeze(-1)).squeeze(-1) / sigma
    g_b = (J @ (probe.site(edit_b, "h_latent") - base_h).unsqueeze(-1)).squeeze(-1) / sigma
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
    cosine = probe.fisher_cosine(base, right, up, "h_latent")
    assert cosine.item() == pytest.approx(0.0, abs=1e-6)
    opposite = probe.fisher_cosine(base, right, -right, "h_latent")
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
    geometry = probe.fisher_geometry(base, edit, "h_latent")
    assert torch.isfinite(geometry.Q).all()
    assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-5)
    saliency = probe.input_saliency(base)
    assert saliency.shape == (len(base), OBS_DIM) and torch.isfinite(saliency).all()


def test_split_feature_extractor_uses_the_actor_trunk():
    """share_features_extractor=False makes extract_features return a tuple."""
    policy = stub_cnn_policy()
    single = policy.extract_features
    policy.extract_features = lambda obs: (single(obs), single(obs) * 2.0)
    probe = PolicyProbe(policy)
    assert probe.sites == ("h_trunk", "h_penult", "h_latent")
    obs = random_images()
    acts = probe.activations(obs)
    assert acts["h_trunk"].shape == (len(obs), TRUNK)
    assert torch.allclose(acts["h_trunk"], single(obs), atol=1e-6)


def test_split_extractor_saliency_uses_the_actor_trunk():
    policy = stub_cnn_policy()
    single = policy.extract_features
    policy.extract_features = lambda obs: (single(obs), single(obs) * 2.0)
    probe = PolicyProbe(policy)
    saliency = probe.input_saliency(random_images())
    assert saliency.shape == (6, 3 * IMG * IMG) and torch.isfinite(saliency).all()


def test_probe_reads_three_sites_of_the_paper_encoder():
    """rgb trunk (256), readout input (512) and readout output (512), with Q = 2 KL."""
    pytest.importorskip("stable_baselines3")
    import torch as th
    from stable_baselines3 import PPO

    sys.path.insert(0, str(ROOT / "experiments"))
    from reacher_pixels import PaperFeatureNet, make_paper_env

    env = make_paper_env(target_mode="narrow", size=64)
    try:
        policy_kwargs = dict(features_extractor_class=PaperFeatureNet,
                             features_extractor_kwargs=dict(features_dim=512),
                             net_arch=[512], activation_fn=th.nn.ReLU, log_std_init=-0.5)
        policy = PPO("MultiInputPolicy", env, seed=0, device="cpu",
                     policy_kwargs=policy_kwargs).policy
        probe = PolicyProbe(policy)
        assert probe.sites == ("h_trunk", "h_penult", "h_latent")
        assert probe.has_trunk and not probe.is_image

        obs = [env.reset(seed=i)[0] for i in range(3)]
        acts = probe.activations(obs)
        assert acts["h_trunk"].shape == (3, 256)
        assert acts["h_penult"].shape == (3, 512)
        assert acts["h_latent"].shape == (3, 512)

        base = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
        for site in probe.sites:
            geometry = probe.fisher_geometry(base, base, site)
            assert torch.allclose(geometry.Q, 2.0 * geometry.kl, atol=1e-4), site
    finally:
        env.close()
