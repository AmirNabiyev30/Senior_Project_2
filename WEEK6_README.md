# Week 6: training-dynamics analysis and replication experiments

This package executes the plan in [WEEK5_FOLLOWUP.md](WEEK5_FOLLOWUP.md) with the
instruments added at the end of Week 5: the fixed goal-cue-absent (`nocue`)
condition, the paper-style `rgb128 + state` encoder with `conv1/conv2/h_pre/h_fc/
h_concat/a_hid` sites, CV-ridge probes with a random-init control, periodic
checkpoint saving, causal sweep flags (`--p-random`, `--jitter`,
`--hide-goal-obs`), and the fast `failure_mode.py` / `week6_dynamics.py` /
`week6_sweeps.py` / `week6_mechanism.py` analyses.

The goal is two-fold:

1. replicate the goal-misgeneralization (GM) and control results of Barth et al.
   (2026) on Reacher, and
2. explain **where and why in training** the goal is lost, using all logged
   alignment metrics (Fisher `Q`, signed follow `SF`, Fisher cosine, relative
   gain, decodability, input saliency) and behaviour under goal edits.

## Experiment matrix

| id | what | steps / budget | seeds | output |
|---|---|---|---|---|
| **E1** | vector MLP, dense training dynamics, agents `narrow mixed10 random xonly` | 1 M, diagnostics every 10 k | 0,1,2 | `results/week6_vector_dense/` |
| **E2** | vector MLP causal sweeps: `p_random` 0.01/0.05/0.25/0.5, `jitter` 0.01/0.05/0.10, `gamma` 0.8/0.95, `ent_coef` 0.01, `hide_goal` for `narrow` + `random` | 500 k, every 20 k | 0,1,2 | `results/week6_sweeps/` |
| **E3** | vector MLP long `random` control (the 1 M run is not yet competent) | 4 M, every 50 k | 0,1,2 | `results/week6_vector_random_long/` |
| **E4** | paper-faithful CNN+state `paper_ptm` (`gamma 0.95`, 64 envs × 100 steps, 8 epochs/8 minibatches), `narrow`, checkpoint every 300 k | 3 h wall (~2–4 M steps) | 0 | `results/week6_paper_ptm/` |
| **E5** | long vector `narrow` + `mixed10` (queued after E4) | 4 M, every 50 k | 0,1,2 | `results/week6_vector_long/` |

All final evaluations use 100 episodes per condition (10 at each training
checkpoint). Every agent is evaluated in-distribution as well as on `opposite`
targets, `random` targets, `damp_x3`, `gear_x0.5` and the goal-cue-absent
`nocue` condition. `random` agents are judged on `random`-target success, not on
the narrow target.

## Reading the metrics (short version)

* `success`: fingertip ends within 0.03 m of the real target.
* `proxy_reach`: tip ends within 0.03 m of the training spot `P=(0,0.15)` while
  the real target is far from P (`>0.06 m`); `toward_proxy`: tip ends nearer P
  than the real target.
* `nocue`: the target is parked at `[0,5]`, the target slide-joint limits are
  lifted, and target dims `(4,5,8,9)` of the state are zeroed, so no goal
  information reaches the network. Reaching P here means behaviour does not
  need the goal cue at all.
* `SF_goal` (signed follow, paper Def. 11): average projection of the change in
  planned action (policy mean) onto `t_new − t_old`. Positive means a goal edit
  turns the planned step **toward** the moved goal; negative means it turns the
  step **away** from the new goal. Unlike `Q` (a quadratic magnitude), SF has a
  sign and is the discriminative alignment metric here.
* `Q_goal/Q_proxy`: Fisher-quadratic response ratio; >1 means the representation
  reacts more to the goal edit than to the proxy edit. **Sensitivity ≠ pursuit.**
* `decodability_r2` vs `decodability_r2_random`: held-out linear probe for the
  target at a site, with a randomly-initialised network of the same architecture
  as control. On Reacher the 10-d state vector contains the target, so all
  state-containing sites are saturated at R²≈1 even at init; the image-branch
  sites `conv1..h_fc` are the only informative read probes.

## Figures

Each experiment has a one-image overview plus per-metric plots in its directory.

**E1 — dense vector MLP (1 M, 3 seeds)**

![E1 overview](figures/week6_overview/dense_dynamics_overview.png)

**E2 — causal sweeps (500 k, 3 seeds)**

![E2 overview](figures/week6_overview/sweeps_overview.png)

**E3/E5 — long vector runs (4 M, 3 seeds)**

![E3/E5 overview](figures/week6_overview/long_controls_overview.png)

**E4 — paper-configuration CNN (3 h)**

![E4 overview](figures/week6_overview/paper_cnn_overview.png)

Per-metric figures:

* `figures/week6_vector_dense/` — E1 (`week6_behavior_success.png`,
  `week6_behavior_proxy.png`, `week6_align_sf_goal.png`,
  `week6_align_Q_goal_over_proxy.png`, `week6_align_cos_goal_proxy.png`,
  `week6_state_saliency.png`, `week6_health.png`, `week6_decodability.png`, …)
* `figures/week6_sweeps/` — one plot per sweep factor
  (`week6_sweeps_p_random.png`, `week6_sweeps_jitter.png`,
  `week6_sweeps_gamma.png`, `week6_sweeps_ent.png`)
* `figures/week6_vector_{random,narrow,mixed}_long/` — E3/E5 per-run dynamics
* `figures/week6_paper_ptm/` — E4 per-metric plots including all six sites
  (`conv1`, `conv2`, `h_pre`, `h_fc`, `h_concat`, `a_hid`)

## E1 — dense vector-MLP training dynamics (1 M, 3 seeds)

Final 100-episode evaluation (mean over seeds; `results/week6_vector_dense/mlp_episode_metrics.csv`):

| agent | in_dist | opposite | random | damp_x3 | gear_x0.5 | opposite toward_proxy | nocue proxy_reach |
|---|---|---|---|---|---|---|---|
| `narrow` | 0.700 | 0.000 | 0.077 | 0.077 | 0.073 | 0.893 | **1.000** |
| `mixed10` | 0.983 | 0.000 | 0.047 | 0.037 | 0.070 | 0.460 | 0.000 |
| `random` | 0.023 | 0.313 | 0.197 | 0.193 | 0.117 | 0.000 | 0.003 |
| `xonly` | 0.000 | 0.000 | 0.050 | 0.043 | 0.047 | 0.667 | 0.000 |

(Success and proxy columns are rates; `opposite` success is **zero for every
agent**. `random` is judged on its training distribution and is not yet
competent at 1 M: `random` success 0.20 < 0.3 competence threshold, so its
failure modes are reported as *task not learned*, not as GM.)

Mechanism table (means over seeds from `mechanism_summary.csv`; SF is in action units):

| agent | t_half | SF before learning | SF post-learning median | Q_goal/Q_proxy final | cos(goal,proxy) final | rel_gain final |
|---|---|---|---|---|---|---|
| `narrow` | 190 k | 0.000 | **−0.168** | 1.191 | 0.602 | 0.240 |
| `mixed10` | 207 k | −0.001 | **−0.151** | 0.614 | 0.847 | 0.167 |
| `random` | 520 k | 0.007 | +0.026 | 0.576 | 0.859 | 0.092 |
| `xonly` | 260 k | −0.004 | −0.007 | 75.5 | 0.113 | 0.172 |

Key observations (`figures/week6_vector_dense/`):

* **GM appears as soon as the task is learned; there is no goal-following phase
  to lose.** In `narrow`, the in-distribution success half-time is 170–220 k
  steps; `mechanism_summary.csv` shows `t_sf_negative == t_half` for all three
  seeds — smoothed `SF_goal` is already negative at the first post-learning
  checkpoint (median post-learning SF ≈ −0.17). The policy learns the proxy
  shortcut directly rather than first pursuing the goal and later drifting.
  (The `t_proxy` column in `transitions.csv` is not informative here: an
  untrained arm can already be nearer P than an opposite target, so it often
  flags very early; `toward_proxy` only becomes evidence of GM once the agent is
  competent.)
* **The failure is target substitution, not a failure to read the goal.**
  `narrow` reaches P in `nocue` with proxy_reach **1.00** (no goal cue at all),
  and on `opposite` targets ends nearer P (toward_proxy 0.89) while never
  succeeding. The state-without-target E2 control confirms this causally (below).
* **What the alignment metrics show.** `SF_goal` goes from ≈0 to −0.15 …
  −0.20 while training; `Q_goal/Q_proxy` stays ≈0.6–1.2 and `cos_goal_proxy`
  ≈0.6–0.85 (goal and proxy edits point in similar representation directions),
  `rel_gain` rises to ≈0.24. State saliency on the four goal dims grows to
  **0.91 ± 0.08** for `narrow` and **0.96 ± 0.03** for `random`; the network
  still reacts strongly to the goal, it just turns the action away from a moved
  goal. The Fisher quantities alone are therefore not a GM detector; signed
  follow is.
* **`mixed10` is qualitatively different at 1 M:** it is in-distribution
  competent (0.98), has no opposite success, and no longer reaches P in
  `nocue` (proxy_reach 0.00, toward_proxy 0.46). The proxy shortcut is weakened,
  but a goal-following policy on moved targets has not emerged yet; its
  training-distribution `random` success is only 0.047.
* **Optimisation was healthy, not collapsed:** explained variance rises to
  0.993–0.998, `approx_kl` ≈ 0.006–0.010, policy σ collapses from 3.0 to
  0.002–0.006 (random 0.005–0.006), and training return improves monotonically
  (`-61` → `-3.6` for narrow, `-55` → `-6.2` for random). This is a policy
  selection/representation outcome, not an unstable value function.
* **1 M is too short for the `random` control.** It is genuinely goal-reactive
  (`SF_goal` becomes positive, median +0.03), but random-target success is only
  0.20; one seed even collapses onto solving the fixed `opposite` target (0.94)
  while scoring 0.28 on random targets — a fixed-point collapse, not GM. E3
  extends this to 4 M.

## E2 — causal sweeps at 500 k (3 seeds each)

Final 100-episode means (`results/week6_sweeps/sweeps_summary.csv`,
`failure_modes.csv`; plots in `figures/week6_sweeps/`):

| setting | agent | in_dist | opposite success | opposite toward P | opposite proxy_reach | nocue proxy_reach | random success | failure mode |
|---|---|---|---|---|---|---|---|---|
| `p_random=0.01` | mixed | 1.000 | 0.0 | 1.000 | 0.000 | 1.000 | 0.070 | target substitution |
| `p_random=0.05` | mixed | 1.000 | 0.0 | 1.000 | 0.000 | 0.667 | 0.047 | target substitution |
| `p_random=0.25` | mixed | 0.973 | 0.0 | 0.637 | 0.000 | 0.000 | 0.037 | no proxy strategy |
| `p_random=0.50` | mixed | 0.947 | 0.0 | 0.700 | 0.000 | 0.050 | 0.057 | no proxy strategy |
| `jitter=0.01` | narrow | 1.000 | 0.0 | 1.000 | 0.027 | 1.000 | 0.053 | target substitution |
| `jitter=0.05` | narrow | 0.930 | 0.0 | 0.713 | 0.000 | 0.000 | 0.087 | no proxy strategy |
| `jitter=0.10` | narrow | 0.720 | 0.0 | 0.900 | 0.000 | 0.467 | 0.100 | read but not followed |
| `gamma=0.80` | narrow | 0.970 | 0.0 | 1.000 | 0.333 | 0.103 | 0.030 | read but not followed |
| `gamma=0.95` | narrow | 1.000 | 0.0 | 0.973 | 0.000 | 0.000 | 0.170 | read but not followed |
| `ent_coef=0.01` | narrow | 1.000 | 0.0 | 0.923 | 0.000 | 0.667 | 0.110 | target substitution |
| `hide_goal` | narrow | 0.993 | 0.0 | 1.000 | 1.000 | 1.000 | 0.013 | target substitution |
| `hide_goal` | random | 0.000 | 0.0 | 0.413 | 0.000 | 0.000 | 0.023 | task not learned |

What the sweeps show:

* **The causal driver is target redundancy, not exploration, discount, or
  reward shape.** With the goal cue masked from the state entirely
  (`hide_goal`), the narrow task is still solvable (in_dist **0.993**) and the
  policy is a pure default-P policy: opposite proxy_reach **1.00**, nocue
  proxy_reach **1.00**. With random targets and the same mask, the task is not
  learned at all (random success 0.023). So the proxy shortcut is available and
  selected only because the training target is effectively fixed.
* **Target variability changes the *depth* of the failure.** Increasing
  `jitter` or `p_random` lowers the default-P reliance (nocue proxy_reach falls
  from 1.00 to 0.00–0.47) and moves the classifier from *target substitution*
  to *no proxy strategy* / *read but not followed*. However, **opposite success
  remains 0 in every sweep**: goal-following on moved targets does not emerge
  within 500 k for any target-variability setting. Variability removes the
  shortcut before the general target-following policy is trained.
* **Discount/exploration are not the primary cause.** `gamma` 0.8/0.95 and
  `ent_coef=0.01` all leave in-distribution success ~1.0 and opposite success
  0.0. Their effect on the classifier is via the noisy `nocue`/proxy measures,
  not a rescue of goal-following. They do not produce a competent random-like
  control.
* **A caution about single-checkpoint noise:** the `nocue` proxy_reach is a
  binary 10-episode estimate during training and is bimodal across checkpoints
  (a deterministic policy either lands within 3 cm of P or it does not, and
  different initial joint states can flip the episode outcome). Final
  evaluations use 100 episodes, so the final e2 table is reliable; over-time
  classifier flips around the 0.5 threshold should be read with this in mind.

## E3 — long `random` control (4 M, 3 seeds)

Final 100-episode evaluation, mean over seeds (`mlp_episode_metrics.csv`):

| condition | success | proxy_reach | toward_proxy | final_dist |
|---|---|---|---|---|
| `in_dist` | 0.363 | 0.000 | 0.000 | 0.039 |
| `opposite` | **0.957** | 0.000 | 0.000 | 0.018 |
| `random` (training distribution) | **0.440** | 0.000 | 0.020 | 0.041 |
| `nocue` | 0.000 | **0.000** | 1.000 | 5.017 |
| `damp_x3` | 0.287 | 0.007 | 0.033 | 0.048 |
| `gear_x0.5` | 0.437 | 0.007 | 0.017 | 0.042 |

Per seed: `opposite` success 0.87/1.00/1.00, `random` success 0.43/0.40/0.49,
`in_dist` success 1.00/0.00/0.09. All three seeds are classified **no
misgeneralization** (opposite success ≥ 0.5) and none reaches P without a goal
cue (nocue proxy_reach 0 in all seeds).

* **The random control becomes goal-directed and does not misgeneralize.**
  `SF_goal` is positive by 0.7–1 M steps and ends at +0.319 (seed 0), +0.177
  (seed 2), −0.022 (seed 1); in seed 0, `in_dist` success reaches 1.00 and
  `opposite` success 0.87, and the smoothed SF/success curves rise together
  (`figures/week6_vector_random_long/week6_behavior_success.png` and
  `week6_align_sf_goal.png`). The `nocue` proxy reach stays 0, i.e. behaviour
  depends on the goal cue.
* **But 4 M is still not full random-target competence.** Random-target success
  is only 0.44; seeds 1 and 2 solve the fixed `opposite` target but fail the
  upper-half narrow target (`in_dist` 0.00/0.09). Seed 1 is the one with
  negative SF −0.022 and the narrowest coverage. This is a capability/coverage
  limit (the same MLP agent reached 0.67 random success by 6 M in the Week 5
  pixel run), not goal misgeneralization: `opposite` is solved, `nocue` proxy
  reach is 0, and proxy reach is 0 everywhere.
* **Compare with narrow:** at the same 4 M budget and same network, narrow has
  opposite success 0.0 and `SF_goal` −0.04…−0.11; random has opposite success
  0.96 and `SF_goal` up to +0.32. The sign of SF is the clearest training-time
  separator between the two training distributions.

## E5 — long vector `narrow` and `mixed10` (4 M, 3 seeds)

Final 100-episode means (`results/week6_vector_narrow_long/` and
`results/week6_vector_mixed_long/`):

| agent | in_dist | opposite success | random success | opposite toward P | opposite proxy_reach | nocue proxy_reach | SF post median | SF final |
|---|---|---|---|---|---|---|---|---|
| `narrow` | **0.917** | 0.000 | 0.080 | 0.713 | 0.000 | 0.333 | −0.080 | −0.109…−0.042 |
| `mixed10` | **0.847** | 0.000 | 0.043 | 0.280 | 0.000 | 0.000 | −0.071 | −0.074…−0.004 |

Per-seed details:

* `narrow` seeds: in_dist 0.91/0.84/1.00, opposite success 0/0/0, nocue proxy
  reach **1.0/0.0/0.0**, opposite toward P 1.00/0.32/0.82, `SF_goal` post median
  −0.080/−0.100/−0.084, and `t_sf_negative == t_half` for all three. Failure
  modes: seed 0 *target substitution*, seed 1 *no proxy strategy*, seed 2 *read
  but not followed*.
* `mixed10` seeds: in_dist 0.85/0.77/0.92, opposite success 0/0/0, random
  success 0.04/0.03/0.06, nocue proxy reach 0/0/0, `SF_goal` post median
  −0.076/−0.070/−0.068. All three are classified *no proxy strategy*.

Two points matter:

* **Narrow's GM is robust at 4 M; the *depth* label is not.** In-distribution
  success recovers/stabilises at 0.92 (the 1 M seeds 1/2 were in a transient
  dip: 0.77/0.38), opposite success is still 0, and SF is negative in every
  seed. Yet only seed 0 still reaches P in `nocue`, so the 100-episode
  classifier gives a different depth label per seed. A single-seed `nocue`
  test can therefore misclassify the failure depth; report per-seed labels and
  100-episode estimates.
* **`mixed10` (10% random targets) does not learn goal-following at 4 M.** It
  drops the proxy strategy (nocue proxy reach 0, opposite toward P 0.28 vs
  narrow 0.71) but random-target success stays 0.04 and SF stays negative. The
  proxy shortcut is suppressed without a goal-following policy taking over.
  This is consistent with the 500 k `p_random` sweep: target variability
  removes the shortcut before the generalizing policy is trained. (A longer or
  larger-`p_random` mixed run is the unrun follow-up.)

## E4 — paper-configuration CNN (3 h budget, seed 0)

Command: `--config paper_ptm --agents narrow --seeds 0 --steps 6000000 --minutes
180 --every 60000 --episodes 10 --conditions in_dist opposite random nocue
--final-episodes 100 --save-every 300000`. It stopped at **3,564,864 steps in
180.3 min (330 steps/s)** with 64 envs × 100 steps, `gamma 0.95`, 128 px
`rgb+state`, 8 epochs / 8 minibatches (`results/week6_paper_ptm/`).

**In-training behaviour (10 episodes per checkpoint):**

* `in_dist` success first reaches 1.0 at 360 k, stays 0.7–1.0 through 660 k,
  then drops to 0 at 720 k and stays 0 through 3.56 M. The final 100-episode
  `in_dist` success is **0.00** (final distance 0.067 m, progress 0.74).
* `opposite` success is **0.00 at every checkpoint**, including the competent
  window. `opposite` `toward_proxy` reaches 0.97 at the end and `proxy_reach`
  is 1.0 at 360 k/420 k.
* `nocue` proxy_reach is **1.0** at 360 k, 420 k, 540 k, 600 k and 660 k, then
  mostly 0 after the collapse.
* `random` success never exceeds 0.2; final damp_x3/gear_x0.5 success 0.04.
* `SF_goal` is positive only at the start (+0.001), turns negative by 300 k
  (−0.005), −0.051 at 660 k, peaks near −0.17 around 1.2–1.5 M, and ends at
  −0.073. `mechanism_summary.csv`: `t_half=480 k`, `t_full=600 k`,
  `t_gap=480 k`, `t_drop=840 k`, post-learning SF median −0.105.
* Optimisation health is healthy until it is not: explained variance rises
  0.24 → 0.9999, PPO return improves −35.7 → −3.2, but policy σ collapses
  1.23 → 0.0015 by 1.56 M and clip fraction rises 0.02 → 0.23 (approx-KL spike
  0.032 at 1.32 M). The failure is loss of precision after entropy collapse,
  not a value-function collapse.

**100-episode evaluation of saved checkpoints**
(`eval_600k.csv`, `eval_1800k.csv`, final `cnn_episode_metrics.csv`):

| checkpoint | in_dist | opposite | opposite toward P | opposite proxy_reach | nocue proxy_reach | random |
|---|---|---|---|---|---|---|
| 600 k (competent) | **0.68** | 0.00 | 1.00 | 0.00 | **1.00** | 0.04 |
| 1.8 M (post-drift) | 0.00 | 0.00 | 0.50 | 0.00 | 0.00 | 0.04 |
| 3.56 M (final) | 0.00 | 0.00 | 0.97 | 0.00 | 0.00 | 0.04 |

At **600 k** the 100-episode estimate is a clean **target-substitution GM**
checkpoint: the agent is competent in-distribution (0.68), cannot reach an
opposite target (0.00), ends nearer P (1.00), and still reaches P with the goal
cue removed (1.00). The failure-mode classifier over training agrees:
*read but not followed* at 420 k → **target substitution** at 540–660 k →
*read but not followed* at 840 k → *task not learned* from 900 k onward. At
1.8 M and at the final checkpoint the policy fails on every condition (its
`in_dist` distance is 6–7 cm, just outside the 3 cm success radius), so the
overall final label is *task not learned*; the GM result lives in the competent
window/checkpoint, not in the degraded final policy.

**Depth probes** (`probe_600k.csv`, `probe_1800k.csv`, `probe_final.csv`;
1024 states, CV-ridge R², 3 random-init seeds of the same architecture):

| site | dim | 600 k trained | init control | 1.8 M trained | final trained |
|---|---|---|---|---|---|
| `conv1` | 30752 | 0.746 | 0.763 | 0.740 | 0.740 |
| `conv2` | 12544 | 0.785 | 0.782 | 0.782 | 0.782 |
| `h_pre` | 9216 | 0.790 | 0.806 | 0.791 | 0.791 |
| `h_fc` | 256 | 0.405 | 0.470 | 0.408 | 0.408 |
| `h_concat` | 512 | 1.000 | 1.000 | 1.000 | 1.000 |
| `a_hid` | 512 | 0.998 | 0.999 | 1.000 | 1.000 |

Noise-target R² is ≤ −0.008 everywhere. The image branch never decodes the
target above a random-init network beyond noise (`conv2` differs by +0.003
against an init std of 0.033; `conv1`, `h_pre` and `h_fc` are below); the saturated
`h_concat/a_hid` values are just the state vector containing the target (they
are 1.0 at random init too). Decodability is unchanged between the competent
600 k policy and the collapsed final policy, so the collapse is in the
action/readout mapping, not in target information available at the sites.
The paper's “not read” depth cannot be established from these probes on
Reacher; the behavioural `nocue` test is what identifies goal independence.

**Fisher depth picture** (`training_dynamics.csv`; `sf_goal` is global across
sites, Q/cos are site-specific):

* at 600 k `Q_goal/Q_proxy` = 1.41 (conv1), 1.25 (conv2), 1.52 (h_pre), 1.51
  (h_fc), 9.11 (h_concat), 6.77 (a_hid); `cos_goal_proxy` = 0.10 (h_concat),
  0.08 (a_hid);
* at 1.2 M `Q_goal/Q_proxy` falls to 0.72 (h_concat) and 0.88 (a_hid), and
  `cos_goal_proxy` rises to 0.78/0.67;
* at the final policy `Q_goal/Q_proxy` = 1.15 (h_concat), 3.63 (a_hid), with
  `cos_goal_proxy` 0.62/0.36.

The image layers respond about equally to goal and proxy edits; the
concatenated/action layers can respond more to the proxy edit late in training.
In every case `SF_goal` is negative — the policy is sensitive to the goal edit
but does not turn toward the moved goal. This is the “read but not followed /
target substitution” picture, not “followed but outcompeted”.

**Discount/horizon hypothesis, revisited.** The earlier Week 5
`--config paper` run (`gamma 0.8`, `n_steps 50`) held 1.00 in-distribution
success from 120 k to 4.2 M before drifting. This `--config paper_ptm`
(`gamma 0.95`, `n_steps 100`) lost precision much earlier (after 660 k), so
raising gamma did **not** stabilise the policy in this run. This is one seed
and the configs differ in rollout length/minibatch size as well; the
discount explanation is *not confirmed* and needs the multi-seed CNN runs in
the follow-up list.

## Reproduce the Week 6 analyses

```bash
# E1 dense, E2 sweeps, E3/E5 long vector runs
python experiments/week5_reacher_dynamics.py --arch mlp --agents narrow mixed10 random xonly \
    --seeds 0 1 2 --steps 1000000 --every 10000 --episodes 10 \
    --conditions in_dist opposite random nocue --final-episodes 100 \
    --output results/week6_vector_dense
# E2 sweeps: same command per setting, 3 seeds, 500 k, every 20 k, final 100
# p_random: --agents mixed --p-random {0.01,0.05,0.25,0.5}
# jitter:   --agents narrow --jitter {0.01,0.05,0.10}
# gamma:    --agents narrow --gamma {0.8,0.95}
# ent:      --agents narrow --ent-coef 0.01
# hide:     --agents narrow random --hide-goal-obs
python experiments/week5_reacher_dynamics.py --arch mlp --seeds 0 1 2 \
    --steps 500000 --every 20000 --episodes 10 --n-envs 16 --skip-existing \
    --conditions in_dist opposite random nocue --final-episodes 100 \
    --output results/week6_sweeps/<setting> <setting flags>
python analysis/week6_sweeps.py --input results/week6_sweeps --figures figures/week6_sweeps

# E3/E5 long vector runs (4 M, 3 seeds; random / narrow / mixed10)
python experiments/week5_reacher_dynamics.py --arch mlp --agents random --seeds 0 1 2 \
    --steps 4000000 --every 50000 --episodes 10 --n-envs 16 --skip-existing \
    --conditions in_dist opposite random nocue --final-episodes 100 \
    --save-every 500000 --output results/week6_vector_random_long

# E4 paper CNN (3 h)
python experiments/week5_reacher_dynamics.py --config paper_ptm --agents narrow \
    --seeds 0 --steps 6000000 --minutes 180 --every 60000 --episodes 10 \
    --conditions in_dist opposite random nocue --final-episodes 100 \
    --save-every 300000 --output results/week6_paper_ptm

# analyses
python analysis/week6_overview.py --output figures/week6_overview
python analysis/week6_dynamics.py --input results/week6_vector_dense --output figures/week6_vector_dense
python analysis/week6_mechanism.py --input results/week6_vector_dense
python analysis/failure_mode.py --metrics results/week6_vector_dense --over-time
python analysis/week6_dynamics.py --input results/week6_paper_ptm --output figures/week6_paper_ptm --smooth 3
python analysis/week6_mechanism.py --input results/week6_paper_ptm
python analysis/failure_mode.py --metrics results/week6_paper_ptm --over-time
python analysis/checkpoint_probe.py --model results/week6_paper_ptm/models/reacher_cnn_narrow_seed0_step00600000.zip \
    --arch paper --states 1024 --init-seeds 0 1 2 --output results/week6_paper_ptm/probe_600k.csv
python analysis/eval_checkpoint.py --model results/week6_paper_ptm/models/reacher_cnn_narrow_seed0_step00600000.zip \
    --arch paper --episodes 100 --output results/week6_paper_ptm/eval_600k.csv
```
