# Week 5: watching the goal inside the policy while it trains

Barth et al. (2026), *What Happens to the Goal? Distinct Failures of Policy
Alignment in Goal Misgeneralization* ([arXiv:2610.19731](https://arxiv.org/pdf/2610.19731)),
diagnoses where the intended goal is lost inside a **trained** policy: is it
represented, does the policy read it, is behavior organized around it. Their
outlook section names the missing piece we need:

> We studied static checkpoints, and opening up the training dynamics, how the
> goal is lost while the agent learns, would let us predict when and why it
> arises, which we leave open for future work.

This package closes part of that gap for our Reacher agents: the same
inside-the-policy measurements, taken **repeatedly during PPO training**, next to
the behavioral metrics the repository already uses.

## What is measured

| Quantity | Paper | Meaning here |
|---|---|---|
| `Q_goal` | Def. 4–5, Prop. 3 | Fisher quadratic `Δhᵀ F Δh` for a goal relocation. Sensitivity of the policy to the edit, **not** whether it follows the goal. |
| `kl_goal` | §3.2 | Exact KL between the base and edited action distributions. For the Gaussian head `Q = 2·KL` exactly at `h_fc`, which the tests check. |
| `sf_goal` | Def. 11 | Continuous signed follow: does the edit turn the planned step from the goal's old place toward its new one? Positive = yes. |
| `sf_proxy` | Def. 11 | Same, for an edit that moves the goal onto the narrow-training spot `P`. |
| `rel_gain`, `fisher_unit` | Def. 6 | Scale-free versions of `Q` (per unit displacement, and in Fisher units), so checkpoints and seeds are comparable. |
| `Q_goal_over_proxy` | — | Which cue the policy is more sensitive to. |
| `cos_goal_proxy` | Def. 7 | Fisher cosine between the goal edit and the proxy edit at the same state. |
| `decodability_r2` | §3.1 | Held-out ridge `R²` predicting the target `(x, y)` from `h_fc` / `h_pre`, with a **randomly initialised network of the same architecture as the control**. |
| input saliency | Def. 9 | Diagonal policy-Fisher saliency per observation dimension, i.e. which inputs the action distribution depends on. |

Sites, since our actor is an MLP rather than the paper's CNN:

- `h_pre` = activation fed into the last hidden `Linear` of the actor MLP
- `h_fc` = latent that the action head reads (the paper's `h_fc` analogue)

The world edit relocates the Reacher target with the arm pose held fixed
(`qpos[2:4]`, `mj_forward`), so `Δh = h(s_e) − h(s)` is the representation
displacement produced by the goal change alone.

## Install

`torch` is required in addition to the Week 4 packages:

```bash
python -m pip install -r requirements-week5.txt
```

## Run

Smoke test (engineering check only, **not** research evidence):

```bash
python experiments/week5_reacher_dynamics.py \
    --agents narrow random --seeds 0 --steps 6000 --every 1000 --episodes 10
python analysis/plot_training_dynamics.py --input results/week5
```

Full run (four agents x three seeds, matching the Week 4 design):

```bash
python experiments/week5_reacher_dynamics.py \
    --agents narrow mixed10 random xonly --seeds 0 1 2 \
    --steps 200000 --every 10000 --episodes 50
python analysis/plot_training_dynamics.py --input results/week5
```

Note that PPO collects whole `n_steps` rollouts (2048 by default), so the policy
does not change between checkpoints inside the first rollout and `--steps` is
rounded up to the next rollout boundary. Early checkpoints can therefore be
identical; that is expected, not a logging bug.

## Outputs

All in `results/week5/` (override with `--output`), written incrementally so a
long run can be inspected while it trains:

- `training_dynamics.csv` — one row per agent, seed, timestep and site
- `input_importance.csv` — saliency per observation dimension
- `behavior_dynamics.csv` — success, proxy reach, progress, distance, return
- `train_health.csv` — entropy, approximate KL, value loss, explained variance,
  clip fraction, learning rate, and episode return/length (tracked in the
  callback because Reacher's `info` has no `episode` key for SB3 to read)
- `models/` — the final PPO checkpoint per agent and seed

Figures in `figures/week5/`:

- `dynamics_fisher.png` — `Q_goal` at both sites (symlog y)
- `dynamics_signed_follow.png` — signed follow toward the moved goal and toward `P`
- `dynamics_fisher_scaled.png` — relative gain and `Q_goal / Q_proxy`
- `dynamics_decodability.png` — linear decodability against the random control
- `dynamics_behavior.png` — success per test condition over training
- `dynamics_input_saliency.png` — normalized Fisher share per observation dim
- `dynamics_health.png` — PPO training health

## How to read it

- **`Q` alone does not mean the goal is followed.** The paper is explicit: `Q`
  measures whether the policy is sensitive to the world-induced displacement at
  all; `signed follow` asks whether that sensitivity points at the new place.
  Read them together, and never report one without the other.
- Rising `Q` with near-zero `sf_goal` is the paper's "read but not followed"
  case. Rising `sf_goal` with high `sf_proxy` suggests the proxy still competes.
- `decodability_r2` is compared with `decodability_r2_random`, not with 1.0.
  In a 10-dimensional vector task the target is linearly decodable even from a
  randomly initialised network, so `R²` sits near its ceiling here; the paper's
  probe is discriminative mainly in high-dimensional visual tasks. Treat a drop
  below the random control as the informative event, not the absolute value.
- Absolute `Q`, `KL` and `SF` depend on the action scale and on `sigma`, so
  prefer `rel_gain`, `fisher_unit` and ratios when comparing seeds or agents.
- A behavior dip together with an explained-variance dip and a signed-follow dip
  is a training-stability event, not a goal-loss event. Check
  `dynamics_health.png` before interpreting any of the others.

## Deviations from the paper (state these in the report)

1. Our actor is a Stable-Baselines3 `MlpPolicy` over a 10-dim vector
   observation, not the paper's NatureCNN over images, and there is no separate
   body-state embedding. The two sites are therefore read from one MLP.
2. The goal edit relocates the target with the arm pose fixed, so the paper's
   `t̂_e(s_e) − t̂_e(s)` would be identically zero. We project the planned-step
   change onto the direction that rotates the goal from its **old** place to its
   **new** place, which is the reading that matches their prose ("how far the
   planned step turns toward the object's new place"). Signed follow is in
   action units.
3. Reacher's observation dims 8–9 are `fingertip − target`, so a goal edit moves
   them as well as the direct target inputs 4–5.
4. `Q` is evaluated with the Jacobian at the base state, as in the paper, and
   the Gaussian closed form (Prop. 3) makes `Q = 2·KL` exact at `h_fc`.
5. We do **not** implement Fisher-based training, steering, rewiring, or the
   paper's discrete-action Signed Follow. This package is instrumentation only.

## What this is not

- Not a replication of Barth et al., and not evidence of goal
  misgeneralization. It logs measurements; interpretation requires successful
  training, multiple seeds, and comparison across the agent cohorts.
- Not a Fisher-regularized optimizer. The paper uses Fisher as an analysis lens;
  adding it to the PPO objective would be a separate change with its own
  controls.
