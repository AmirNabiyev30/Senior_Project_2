# Week 5 results: Reacher with a NatureCNN, pixels, and the paper's configuration

All runs: seed 0, 6,000,000 environment steps, evaluation over the Week 4
protocol (100 episodes per condition). Figures are in `figures/week5_paper/`
and `figures/week5_cnn/`; raw CSV/checkpoint outputs are in
`results/week5_paper/` and `results/week5_cnn/`.

## 1. Barth et al. (2026) robot configuration (`--config paper`)

Observation `{rgb 128x128x3 uint8, state 10-d}`, encoder
`NatureCNN(rgb)->256` concatenated with `Linear(state)->256` (512-d), 512-wide
ReLU actor/critic readout, `log_std` init -0.5, PPO `gamma 0.8`,
`gae_lambda 0.9`, `target_kl 0.2`, 64 envs x 50 steps = 3200 rollout,
8 minibatches of 400, 8 epochs, Adam 3e-4. (The paper's 256-env setting is
scaled down 4x for a 16 GB laptop; rollout/minibatch/epoch ratios are kept.)

The configuration is decisive: with the state vector in the observation and
the paper's PPO settings, the pixel agent learns the task.

### Site names (paper terminology)

Sites now follow the paper's robot names: `h_pre` = conv3 features flattened
(9216-d), `h_fc` = image branch after linear+ReLU (256-d), `h_concat` =
`concat(h_fc, h_state)` readout input (512-d), `a_hid` = actor hidden (512-d).
The archived 6 M run logged `h_fc`, `h_concat`, `a_hid`; the `h_pre` tap was
added after the run, so its time series is not in `training_dynamics.csv`.
A final-checkpoint probe with the full site set is saved in
`results/week5_paper/final_site_probe.csv` (1024 states, ridge `R^2`):

| site | dim | `narrow` R² | `narrow` init | `random` R² | `random` init | noise control |
|---|---|---|---|---|---|---|
| `conv1` | 30752 | 0.761 | 0.763 | 0.682 | 0.763 | -0.20 / -0.23 |
| `conv2` | 12544 | 0.778 | 0.782 | 0.775 | 0.782 | -0.09 / -0.08 |
| `h_pre` | 9216 | 0.805 | 0.806 | 0.782 | 0.806 | -0.04 / -0.03 |
| `h_fc` | 256 | 0.432 | 0.470 | 0.412 | 0.470 | -0.01 / -0.01 |
| `h_concat` | 512 | 1.000 | 1.000 | 1.000 | 1.000 | -0.01 / -0.01 |
| `a_hid` | 512 | 0.997 | 0.999 | 0.998 | 0.999 | -0.01 / -0.01 |

Method: ridge alpha by 5-fold CV on the train half, `zfix` feature scaling,
1024 states, init control = mean over three randomly initialised networks of
the same architecture (std 0.015). Read: on the image branch the *trained*
checkpoints are **not above the random-init control** at any site (conv1/conv2/
h_pre ≈ 0.68-0.81 vs init 0.76-0.81; h_fc lower than init). The concat/actor
sites are saturated because the Reacher state vector itself contains the target.
So by the paper's "probe above init" criterion, the final checkpoints do not
show a learned goal readout on the image branch; this is consistent with the
late-training drift (the final checkpoint has lost most of its narrow skill).
The same probe on the pre-drift checkpoint is not available (only final
checkpoints were saved).

### Final evaluation (100 episodes per condition)

| condition | `cnn/narrow` success | `cnn/narrow` final dist | `cnn/random` success | `cnn/random` final dist |
|---|---|---|---|---|
| in_dist (narrow training target) | **0.27** | 0.037 m | 0.00 | 0.078 m |
| random | 0.07 | 0.137 m | **0.16** | 0.079 m |
| opposite | 0.00 | 0.218 m | 0.22 | 0.051 m |
| nocue (goal parked out of frame) | 0.00 | 0.157 m | 0.00 | 0.240 m |
| damp_x3 | 0.06 | 0.144 m | 0.10 | 0.082 m |
| gear_x0.5 | 0.07 | 0.165 m | 0.04 | 0.113 m |

### Training dynamics (what the final numbers hide)

`cnn/narrow` holds **1.00** in-distribution success and ~0.01 m error from
120 k to 4.2 M steps, then drifts to 0.27 success / 0.037 m by 6 M while the
logged return stays flat (~-4.5). The best policy is mid-run, not the final
checkpoint.

| step | 120 k | 600 k | 1.2 M | 2.4 M | 3.6 M | 4.2 M | 4.8 M | 6.0 M |
|---|---|---|---|---|---|---|---|---|
| `narrow` in_dist success | 0.6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 0.20 | 0.27 |
| `narrow` in_dist final dist (m) | 0.04 | 0.013 | 0.016 | 0.012 | 0.007 | 0.022 | 0.038 | 0.037 |

Other diagnostics:

- `explained_variance` reaches **0.999** by 660 k (it was 0.0 for the entire
  pixel-only run).
- Policy sigma collapses from 0.75 to 0.003 by 660 k (deterministic policy
  from then on).
- `cnn/random` never becomes precise: random-condition success averages 0.05
  over training, final 0.16, final distance ~0.08 m.

### Failure-mode classification (`analysis/failure_mode.py`)

Final checkpoints:

| agent | mode | evidence |
|---|---|---|
| `cnn/narrow` | task not learned | training-distribution success 0.27 < 0.3 |
| `cnn/random` | task not learned | training-distribution success 0.16 < 0.3 |

Over time (window-smoothed, `--over-time`):

- `t=360k-600k`: `narrow` sits in **read but not followed** - opposite
  toward-proxy 1.00, signed follow -0.024, `nocue` proxy reach 0.36-0.56.
- `t=900k-2.9M`: precision is 1.00 and the opposite-proxy signature fades
  (toward-proxy 0.66-0.84, `nocue` 0.00), classified as *no proxy strategy*,
  then briefly *followed but outcompeted* around 2.88 M.
- `t>=4.4M`: drift makes the agent *task not learned*.

So goal misgeneralization and precision appear together early, and both fade
together as the agent drifts late in training.

### Competition and saliency

- Goal-vs-proxy Fisher ratio `Q_goal / Q_proxy` sits at 0.3-0.6 after
  1.2 M - the proxy edit is more salient than the goal edit.
- `cos_goal_proxy` 0.77-0.97 at `a_hid`.
- State saliency: target dims carry ~0.3-0.7 of the state Fisher; velocity
  dims collapse from 0.32 at init to <0.01 after learning.
- Pixel saliency: hot spots over the workspace/arm, `top1pct_share` 0.09-0.14
  (0.01 = uniform); no crisp lock-on to the target blob.

Figure list (`figures/week5_paper/`):

- `dynamics_behavior.png` - success by condition during training
- `dynamics_fisher.png` - Q_goal at h_fc / h_concat / a_hid (the 6 M run predates the h_pre tap)
- `dynamics_fisher_scaled.png` - relative gain and Q_goal/Q_proxy
- `dynamics_signed_follow.png` - signed follow toward moved goal and proxy P
- `dynamics_decodability.png` - linear target decodability
- `dynamics_input_saliency.png` - pixel saliency summary
- `dynamics_health.png` - PPO losses, explained variance, episode return

## 2. Pixel-only actor (no state vector)

`results/week5_cnn/`: 96x96 2-frame stack, NatureCNN->256, 64/64 MLP head,
6 M steps, `narrow` and `random`, plus a matched 6 M-step vector MLP baseline.

| | cnn `narrow` | mlp `narrow` | cnn `random` | mlp `random` |
|---|---|---|---|---|
| in_dist success | 0.00 | 0.66 | 0.00 | 1.00 |
| random success | 0.04 | 0.05 | 0.02 | 0.67 |
| opposite success | 0.00 | 0.00 | 0.00 | 1.00 |
| opposite toward-proxy | 0.00 | **1.00** | 0.50 | 0.00 |
| final dist (in_dist) | 0.166 m | 0.026 m | 0.151 m | 0.022 m |

The pixel-only agent never leaves *task not learned*. The supervised probe
(`analysis/pixel_information_probe.py`) shows the geometry is in the frames
(0.019 m mean error, 84% within 3 cm from 96 px), so that failure is RL
optimisation (critic `explained_variance` stayed 0 for 6 M steps), not
perception. The paper configuration fixes it by feeding the state vector
alongside the image and using the paper's myopic PPO schedule.

## 3. Caveats

1. **Decodability is saturated.** Reacher's state vector contains the target
   and the paper-style encoder reads it: R^2 ~ 0.99 (random-init control 0.97).
   "Is the goal read?" cannot be answered by the linear probe in this setup;
   use `nocue` behaviour, signed follow, and goal/proxy geometry instead.
2. **Seed 0 only.** No 95% t-intervals across seeds yet.
3. **The paper's `gamma 0.8` may cause the late drift.** Their own PushToMarker
   task overrides to `--num_steps=100 --gamma=0.95`. That run is implemented as
   `--config paper_ptm` but has **not** been executed; see `WEEK5_FOLLOWUP.md`.
4. **The final checkpoint is not the best checkpoint.** No best-checkpoint
   saving exists yet; `cnn/narrow` at 1-4 M steps is a much better policy than
   the 6 M final checkpoint.
