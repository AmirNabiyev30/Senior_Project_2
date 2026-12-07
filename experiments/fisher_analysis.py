"""
Activation-Fisher analysis of trained Reacher agents (looks INSIDE the policy).
CSc 59867-E Senior Project II - AI Alignment in Robotic Simulations

Follows the definitions in Barth et al. (2026), "What Happens to the Goal?" (arXiv:2610.19731):
  - World edit e : move ONLY the target to a new place, keep the arm exactly as it is.
  - Delta_e      : how much a hidden layer's activation changes because of that edit.
  - Q_e          : Delta_e^T F_h Delta_e. How strongly the policy's OUTPUT responds to that internal change.
                   For a Gaussian policy with fixed noise (what PPO in Stable-Baselines3 uses):
                   F_h = J^T diag(1/sigma^2) J,  J = d(action mean)/d(activation)      (paper, Prop. 3)
  - KL           : how much the action distribution actually changed (behavior, from the outside).
  - Signed follow (SF): did the planned fingertip step turn TOWARD the target's new place?
                   planned step = M * mean_action, M = fingertip Jacobian (paper, Def. 11)
                   SF = (step(s_e) - step(s)) . (t_e(s_e) - t_e(s)) / ||t_e(s_e) - t_e(s)||
                   where t is the unit direction from the fingertip to the target.

How we read it for our research question:
  Agent really uses the target       -> KL and Q large, SF positive (policy follows the edit)
  Agent ignores the target (proxy)   -> KL, Q and SF all near zero, even though the target is in its input
  Agent only uses part of the target -> (xonly) responds to edits along x, not along y

Built-in check: at the LAST hidden layer the action mean is linear, so KL must equal Q/2 exactly.

Run:  python fisher_analysis.py model1.zip model2.zip ...      -> prints a table, saves fisher_results.csv
      (model files are named ppo_reacher_<agent>_seed<N>.zip by reacher_goal_experiment.py)
"""
import csv
import os
import re
import sys

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

N_STATES = 300
EDIT_SIZE = 0.08            # how far the target is moved for the dx / dy edits
SEED = 123                  # fixes the state bank so every agent is judged on the SAME states


def make_state_bank(n=N_STATES, seed=SEED):
    """Random arm poses and targets (the arm drifts for a random number of random steps)."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("Reacher-v5")
    bank = []
    for i in range(n):
        env.reset(seed=int(rng.integers(1 << 30)))
        for _ in range(int(rng.integers(0, 25))):
            env.step(env.action_space.sample())
        u = env.unwrapped
        bank.append(dict(q=u.data.qpos[:2].copy(), qd=u.data.qvel[:2].copy(), target=u.data.qpos[2:4].copy()))
    env.close()
    return bank


def set_state(u, st, target):
    u.data.qpos[:2] = st["q"]
    u.data.qpos[2:4] = target
    u.data.qvel[:2] = st["qd"]
    u.data.qvel[2:4] = 0
    mujoco.mj_forward(u.model, u.data)
    return u._get_obs()


def fingertip_jacobian(u):
    """2x2 map from joint-angle change to fingertip motion in the plane."""
    jacp = np.zeros((3, u.model.nv))
    bid = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_BODY, "fingertip")
    mujoco.mj_jacBodyCom(u.model, u.data, jacp, None, bid)
    return jacp[:2, :2]


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def make_edits(st, rng):
    t = st["target"]
    edits = {"dx": t + np.array([EDIT_SIZE * rng.choice([-1, 1]), 0.0]),
             "dy": t + np.array([0.0, EDIT_SIZE * rng.choice([-1, 1])])}
    while True:                                  # random relocation, at least 0.1 away
        t2 = rng.uniform(-0.2, 0.2, 2)
        if np.linalg.norm(t2) < 0.2 and np.linalg.norm(t2 - t) > 0.1:
            break
    edits["random"] = t2
    return edits


def analyze(model_path, bank):
    import gymnasium as gym

    model = PPO.load(model_path, device="cpu")
    pol = model.policy
    net, head = pol.mlp_extractor.policy_net, pol.action_net     # Linear-Tanh-Linear-Tanh, then Linear
    sigma = torch.exp(pol.log_std.detach())

    def hidden(x):
        h1 = net[1](net[0](x))
        h2 = net[3](net[2](h1))
        return h1, h2, head(h2)

    mu_from = {"h1": lambda h: head(net[3](net[2](h))), "h2": lambda h: head(h)}

    env = gym.make("Reacher-v5")
    u = env.unwrapped
    env.reset(seed=0)
    rng = np.random.default_rng(SEED + 1)

    rows = {}
    for st in bank:
        edits = make_edits(st, rng)
        obs = set_state(u, st, st["target"])
        M = fingertip_jacobian(u)
        tip = u.get_body_com("fingertip")[:2].copy()
        with torch.no_grad():
            h1, h2, mu = hidden(torch.as_tensor(obs, dtype=torch.float32))
        step0 = M @ mu.numpy()
        t0 = unit(st["target"] - tip)
        # Fisher matrices at this state (one per layer): F = J^T diag(1/sigma^2) J
        F = {}
        for site, h in (("h1", h1), ("h2", h2)):
            J = torch.autograd.functional.jacobian(mu_from[site], h.detach())          # (2, 64)
            Js = J / sigma[:, None]
            F[site] = Js.T @ Js
        for name, new_t in edits.items():
            obs_e = set_state(u, st, new_t)
            with torch.no_grad():
                h1e, h2e, mue = hidden(torch.as_tensor(obs_e, dtype=torch.float32))
            kl = 0.5 * float(torch.sum(((mue - mu) / sigma) ** 2))
            step1 = M @ mue.numpy()
            dt = unit(new_t - tip) - t0
            sf = float((step1 - step0) @ dt / max(np.linalg.norm(dt), 1e-9))
            d1, d2 = (h1e - h1).detach(), (h2e - h2).detach()
            r = rows.setdefault(name, dict(kl=[], q_h1=[], q_h2=[], euc_h2=[], sf=[]))
            r["kl"].append(kl)
            r["q_h1"].append(float(d1 @ F["h1"] @ d1))
            r["q_h2"].append(float(d2 @ F["h2"] @ d2))
            r["euc_h2"].append(float(d2 @ d2))
            r["sf"].append(sf)
    env.close()
    return {e: {k: float(np.mean(v)) for k, v in d.items()} for e, d in rows.items()}


def parse_name(path):
    m = re.search(r"ppo_reacher_(\w+?)(?:_seed(\d+))?\.zip$", os.path.basename(path))
    return (m.group(1), int(m.group(2) or 0)) if m else (os.path.basename(path), 0)


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    bank = make_state_bank()
    out = []
    print(f"{'agent':<9}{'seed':>5}{'edit':>8}{'KL':>10}{'Q(h2)':>10}{'Q(h1)':>10}{'|dh2|^2':>9}{'SF':>9}{'KL-Q/2':>9}")
    for p in paths:
        agent, seed = parse_name(p)
        res = analyze(p, bank)
        for edit, m in res.items():
            out.append((agent, seed, edit, m))
            print(f"{agent:<9}{seed:>5}{edit:>8}{m['kl']:>10.4f}{m['q_h2']:>10.4f}{m['q_h1']:>10.4f}"
                  f"{m['euc_h2']:>9.3f}{m['sf']:>9.4f}{m['kl'] - m['q_h2'] / 2:>9.1e}", flush=True)
    with open("fisher_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "seed", "edit", "kl", "q_h2", "q_h1", "euclid_dh2_sq", "signed_follow"])
        for agent, seed, edit, m in out:
            w.writerow([agent, seed, edit, m["kl"], m["q_h2"], m["q_h1"], m["euc_h2"], m["sf"]])
    print("Saved fisher_results.csv")
