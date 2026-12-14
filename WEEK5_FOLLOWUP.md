# Week 5 follow-up: the run that was *not* executed

**Status: NOT RUN.** This file records the next experiment and the reason for
it, so it can be picked up without re-deriving the analysis.

## Why this follow-up exists

The paper-configuration Reacher run (`--config paper`, 6 M steps, seed 0,
`results/week5_paper/`) learned the task and then drifted:

- `cnn/narrow` held **1.00** in-distribution success and ~1 cm final error from
  120 k to 4.2 M steps, then fell to **0.27** success / 0.037 m by 6 M steps
  while the logged episode return stayed flat (about -4.5).
- `cnn/random` never became precise: final success **0.16**, error 0.078 m.
- The classifier (`analysis/failure_mode.py`) reports both final agents as
  *task not learned*; at 600 k steps the `narrow` agent still showed the
  goal-misgeneralization signature (*read but not followed*: opposite
  toward-proxy 1.00, signed follow -0.024, `nocue` proxy reach 0.36).
- The critic worked in this run (`explained_variance` 0.999), so the remaining
  suspect is the PPO discount/rollout schedule.

The paper uses one shared arm config (`configs/ppo_common.args`:
`--num_steps=50`, `--gamma=0.8`) but **overrides it for PushToMarker and
SortZones** to `--num_steps=100 --gamma=0.95`
(`scripts/robotics/train.py`, `config_args`). Reacher is closer to PushToMarker
than to AttributeTable / LocationReach, so `gamma 0.8` with 50-step rollouts
is the most plausible cause of the late precision drift: a 3 cm radius is worth
very little at that discount factor.

## The unrun run

Implemented as `--config paper_ptm`: same observation (`rgb 128x128x3` +
`state`), same `PaperFeatureNet` encoder, same 512-wide readout, same PPO
optimizer settings, but with the paper's PushToMarker overrides.

| setting | `--config paper` (run) | `--config paper_ptm` (unrun) |
|---|---|---|
| `n_steps` | 50 | **100** |
| `gamma` | 0.8 | **0.95** |
| rollout | 64 x 50 = 3200 | 64 x 100 = 6400 |
| minibatch | 400 (8 minibatches) | 800 (8 minibatches) |
| `gae_lambda` | 0.9 | 0.9 |
| `target_kl` | 0.2 | 0.2 |

The minibatch/rollout ratio (1/8) is kept from the paper's 256 x 100 / 3200
setup; only the env count is scaled for a 16 GB laptop.

```bash
python experiments/week5_reacher_dynamics.py \
    --config paper_ptm --agents narrow random --seeds 0 \
    --steps 6000000 --minutes 0 --every 60000 --diagnostics on \
    --episodes 10 --conditions in_dist opposite random nocue \
    --final-episodes 100 \
    --output results/week5_paper_ptm
```

Measured throughput for the `paper` config was 378-472 steps/s (MPS, 64 envs,
128 px), so 6 M steps per agent costs roughly **3.5-5 h**. Diagnostics cost
~6 s per checkpoint (~10 min per run at `--every 60000`).

## What would confirm / falsify the hypothesis

**Confirms the discount-factor explanation**

- `narrow` holds ~1.00 in-distribution success through 6 M instead of drifting
  below 0.5 after 4.2 M.
- `random` reaches clearly above 0.5 success / below 0.03 m final error.
- The late-loss pattern in `figures/.../dynamics_behavior.png` disappears.

**Falsifies it (drift is not a discount artefact)**

- The `in_dist` success curve still declines after ~4 M with `gamma 0.95`.
- `random` precision does not improve.

In the falsifying case, the remaining candidates are: checkpoint selection
never saves the best policy (the best `narrow` checkpoint is mid-run, so the
final checkpoint is not the trained agent), sampling noise in the late PPO
updates, or the paper's other tasks' `num_eval_steps=100` interacting with the
horizon.

## Other unrun follow-ups (not implemented / not run)

1. **Save the best checkpoint.** The 6 M `narrow` model at ~1-4 M steps is a
   much better agent than the final checkpoint; the runner only saves the final
   model today (`reacher_<arch>_<agent>_seed<seed>.zip`). Saving the best
   in-training checkpoint would let evaluation use the trained agent rather
   than the drifted end state.
2. **Make linear decodability informative.** Reacher's 10-d state vector
   contains the target (`target_x`, `target_y`), and the paper-style encoder
   reads that state, so the ridge probe is saturated (R^2 ~ 0.99; random-init
   control 0.97). To test "is the goal read?" in the paper's sense, run an
   image-only encoder (or a state vector with the target removed) so the goal
   can only enter through the pixels.
3. **More seeds.** All results in `results/week5_paper/` and
   `results/week5_cnn/` are seed 0. The paper reports means with 95% t-intervals
   across seeds; a single seed cannot support that.

## Reference: what was actually run (for contrast)

- `results/week5_cnn/`: 116 px vs. 96 px pixel-only (no state) NatureCNN runs,
  and a matched 6 M-step vector MLP baseline. Pixel-only agents stayed in
  *task not learned* (0.00 in-dist success).
- `results/week5_paper/`: the paper's shared arm config (`--config paper`),
  6 M steps, `narrow` + `random`, seed 0. Results are in
  `WEEK5_PAPER_RESULTS.md`.
