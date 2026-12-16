# Week 5 follow-up plan: replication and training-dynamics analysis

**Status: roadmap — the experiments in this file were run in Week 6.** The
instrumentation prerequisites were completed on 2026-12-15 (section 1). The
Week 6 execution, results, failure-mode analysis and the remaining unrun items
are in [WEEK6_README.md](WEEK6_README.md); this file is kept as the original
plan and rationale.

## Goals

1. **Replicate Barth et al. (2026)** on Reacher: the goal-loss depth taxonomy
   (*not read* / *read but not followed* / *followed but outcompeted*), the
   goal-misgeneralization behaviour, the paper's controls, and multi-seed
   reporting.
2. **Analyse where and why in training the agent misgeneralizes**: when the
   goal-directed policy gives way to the proxy shortcut, which logged signals
   predict it, and which property of the task / optimisation causes it.

## What the seed-0 paper-configuration run already showed

The `--config paper` run (`results/week5_paper/`, 6 M steps, seed 0) learned
and then drifted:

- `cnn/narrow` held **1.00** in-distribution success and ~1 cm final error from
  120 k to 4.2 M steps, then fell to **0.27** success / 0.037 m by 6 M while
  the logged return stayed flat (~-4.5). The best policy is mid-run.
- `cnn/random` never became precise: final success **0.16**, error 0.078 m.
- Failure-mode classifier final state: both agents *task not learned*; at
  600 k `narrow` showed the GM signature (opposite toward-proxy 1.00, signed
  follow -0.024). **Caveat:** the `nocue` records in
  `results/week5_paper/behavior_dynamics.csv` and
  `failure_modes_over_time.csv` predate the goal-absent fix (section 1) and
  must be re-collected; final checkpoints re-evaluated on the fixed condition
  give `proxy_reach = 0.0` for both.
- The critic worked (`explained_variance` 0.999), unlike the pixel-only runs.

The paper uses one shared arm config (`configs/ppo_common.args`:
`--num_steps=50`, `--gamma=0.8`) but overrides it for PushToMarker and
SortZones to `--num_steps=100 --gamma=0.95` (`scripts/robotics/train.py`,
`config_args`). Reacher is closer to PushToMarker, so the discount/rollout
schedule is the leading hypothesis for the late precision drift.

## 1. Prerequisites — done (commit `bd70e70`)

- **Goal-absent control fixed.** `nocue` now hides the goal in both channels:
  target parked at `[0, 5]` outside the viewport, target slide-joint limits
  lifted so it stays there, and `GOAL_OBS_DIMS = (4, 5, 8, 9)` zeroed in the
  state observation on reset and step (`experiments/reacher_goal_experiment.py`).
  Tests in `tests/test_nocue.py`.
- **Conv taps added.** `PaperFeatureNet` exposes `conv1` / `conv2` / `h_pre`
  (~30k / 12k / 9k-d at 128 px); `PolicyProbe.sites` is now
  `conv1, conv2, h_pre, h_fc, h_concat, a_hid`, with downstream paths
  (`Q = 2·KL` verified at every site).
- **Per-site random-init probe.** `analysis/checkpoint_probe.py` now selects
  ridge alpha by 5-fold CV, uses `zfix` scaling (drops near-dead units), and
  reports a random-init control (3 seeds of the same architecture) plus a
  noise-target control for every site. `results/week5_paper/final_site_probe.csv`
  holds the result for the two saved final checkpoints.
- **Important finding from the probe:** the trained final checkpoints are
  **not above the random-init control** at any image-branch site
  (conv1–h_pre ≈ 0.68–0.81 vs init 0.76–0.81; `h_fc` 0.43 vs init 0.47), while
  `h_concat`/`a_hid` are saturated at R² ≈ 1 because the state vector contains
  the target. So (a) the final checkpoint is not a useful "trained" probe point
  (it is the post-drift state), and (b) probes on the state-borne concat
  layers cannot discriminate "read" in this task — an image-only / state-without-
  target variant is needed for a clean read/not-read test.
- **Tests:** 55 pass.

## 2. Planned experiments

### A. Replication (goal 1)

#### A1. `--config paper_ptm` — discount/horizon hypothesis for the drift

Implemented (`PAPER_PTM` in `experiments/week5_reacher_dynamics.py`), smoke-tested
only, **not run**. It uses the paper's PushToMarker overrides on top of the
paper config: `n_steps=100`, `gamma=0.95`, rollout 64x100 = 6400, minibatch 800
(8 minibatches).

```bash
python experiments/week5_reacher_dynamics.py \
    --config paper_ptm --agents narrow random --seeds 0 \
    --steps 6000000 --minutes 0 --every 60000 --diagnostics on \
    --episodes 10 --conditions in_dist opposite random nocue \
    --final-episodes 100 \
    --output results/week5_paper_ptm
```

Measured throughput for `--config paper` was 378-472 steps/s (MPS, 64 envs,
128 px), so 6 M steps per agent costs roughly **3.5-5 h**.

**Confirms the discount explanation:** `narrow` holds ~1.00 in-distribution
success through 6 M instead of dropping below 0.5 after 4.2 M; `random` clears
0.5 success / < 0.03 m error; the late decline disappears.

**Falsifies it:** `in_dist` still declines after ~4 M with `gamma 0.95`, or
`random` precision does not improve. Then the suspects are: no best-checkpoint
selection (the best `narrow` policy is mid-run), sampling noise in late PPO
updates, or the horizon vs 100-step evaluation.

#### A2. A competent `random` CNN control

Before claiming CNN goal misgeneralization, the `random` CNN control must be
competent (success clearly above 0.5). Today it is 0.16. A2 is "run A1 and
confirm the control"; if it stays weak, the CNN GM claim has no valid control
and stays open.

#### A3. Multiple seeds (paper uses 3 seeds: mean + 95% t-interval)

All Week 5 results are seed 0. Planned:

- **Vector MLP sweep (cheap, ~2-3 h total)** — 3 seeds x 4 agents
  (`narrow`, `mixed10`, `random`, `xonly`), 6 M steps each, dense checkpoints:

  ```bash
  python experiments/week5_reacher_dynamics.py \
      --arch mlp --agents narrow mixed10 random xonly --seeds 0 1 2 \
      --steps 6000000 --every 10000 --episodes 10 \
      --conditions in_dist opposite random nocue \
      --final-episodes 100 --n-envs 16 \
      --output results/week5_vector_dense
  ```

  A 6 M-step MLP run takes ~6 min (~16k steps/s on CPU); 10-k diagnostics are
  ~0.16 s/event. This gives the statistically defensible GM result and the
  dense training trajectories in one go.

- **Paper-config CNN** — 3 seeds x `{narrow, random}`, **1.5 M steps** (1.0
  success is already reached by ~600 k; 1.5 M avoids the post-4.2 M drift and
  costs ~1 h/run instead of ~4 h): ~6-7 h total. Use `--config paper_ptm` if
  A1 confirms it; otherwise `--config paper`.

  Needs a small runner addition: **save intermediate checkpoints**
  (`--save-every` or best-checkpoint saving). Today only the final model is
  saved, so the pre-drift `narrow` policy cannot be probed or evaluated.

#### A4. Depth taxonomy (the paper's layerwise result)

Paper site set: `conv1, conv2, h_pre, h_fc, a_hid` (we also have `h_concat`).
For each saved checkpoint (GM `narrow`, control `random`, random-init):

1. Run `analysis/checkpoint_probe.py --arch paper --states 1024` at each
   checkpoint (tool ready; CV ridge + per-site random-init control + noise).
2. Combine with behaviour: `nocue` proxy reach, opposite toward-proxy, signed
   follow, `Q_goal / Q_proxy`, `cos_goal_proxy`.
3. Assign the paper's depths (classifier skeleton already in
   `analysis/failure_mode.py`):
   - **not read** — goal decodable at a site is no better than init control, or
     behaviour does not depend on the goal cue (`nocue`);
   - **read but not followed** — goal decodable / signed follow <= 0 while the
     proxy is pursued;
   - **followed but outcompeted** — signed follow > 0, `Q_goal/Q_proxy` < 1.

**Caveat to resolve:** the 10-d state vector contains the target, so `h_concat` /
`a_hid` are saturated at R^2 ~ 1 (even at random init). To make "is the goal
read?" informative on Reacher, one of these is needed:

- an **image-only encoder** (no state branch), or
- a **state-without-target** variant (zero goal dims in the state while the
  target is still visible in the image), or
- probe only the image branch (`conv1..h_fc`) against its init controls, and
  keep the state branch out of the read/not-read decision.

### B. Where and why in training (goal 2)

#### B1. Reanalyse the existing seed-0 logged trajectories

Already available in `results/week5_paper/training_dynamics.csv`,
`behavior_dynamics.csv`, `train_health.csv`, `input_importance.csv`:

- divergence at ~420 k: `in_dist` success reaches 1.0 by ~600 k while
  `opposite` stays 0.00;
- GM window 540 k - 4.2 M (`opposite` proxy-seeking, signed follow ~0/negative);
- collapse after 4.2 M: `in_dist` 1.0 -> ~0.3, signed follow turns positive;
- `narrow` random-target success peaks ~0.32 at 1.2 M then falls, which may be
  transient goal-following before loss (needs dense checkpoints to interpret).

Caveats: `nocue` columns are pre-fix; `h_pre`/`conv1`/`conv2` are absent from
this run (they were added afterwards); in-training decodability used fixed-alpha
ridge on 128 states (noisy — switch to CV ridge or offline checkpoint probes).

#### B2. Dense early checkpoints

Run `narrow` with `--every 10000` over the first ~1 M steps:
- vector MLP: ~6-7 min per run (cheap);
- paper-config CNN: ~1 h.

This locates the exact transition (does goal-following appear first and then
give way to the proxy, or is the shortcut learned from the start?).

#### B3. Causal sweeps (cheap on the vector MLP, one 6-min run each)

These are the experiments that answer "why":

| factor | values | what it tests | code status |
|---|---|---|---|
| mixed fraction `p_random` | 0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0 | proxy/goal redundancy threshold; Week 4's mixed10 only cut proxy reach 0.68 -> 0.36 | needs `--p-random` / agent override in the runner (currently only `mixed10` = 0.10) |
| target jitter | 0.01, 0.02, 0.05, 0.1 | does target variance force reading the goal | needs `--jitter` flag (`JITTER` is a module constant) |
| discount / rollout | `gamma` 0.8 / 0.95 / 0.99; `n_steps` 50 / 100 | myopic objective vs goal use; linked to A1 | flags already exist (`--gamma`, `--n-steps`; `--config paper_ptm`) |
| observation ablation | state-only (MLP); image-only (pixel run exists at 96 px); state-without-target | which channel carries the shortcut; layerwise probes | needs wrapper for state-without-target (zero dims 4,5,8,9 while target stays in image) |
| exploration | `--ent-coef` 0.0 / 0.01 | sigma collapsed by 660 k in the paper run; does keeping exploration prevent the proxy collapse | flag exists (`--ent-coef`) |
| seeds | 0, 1, 2 | is the transition step/depth reproducible across seeds | `--seeds` flag exists |

#### B4. Instrumentation to log for "why"

For each of the sweeps, the existing diagnostics log `sigma` (from entropy),
`explained_variance`, `approx_kl`, `Q_goal/Q_proxy`, `cos_goal_proxy`,
`signed follow`, state saliency share, and pixel saliency summary. Needed
improvements before the sweeps: switch in-training decodability from fixed-alpha
`ridge_r2` on 128 states to the CV/`zfix` probe (or probe saved checkpoints
offline), and log per-site image-branch decodability for `conv1..h_fc`.

## 3. Recommended order and budget

| order | experiment | cost | answers |
|---|---|---|---|
| 0 | instrumentation (section 1) | **done** | prerequisites |
| 1 | vector MLP dense sweep (3 seeds x 4 agents) + jitter / `p_random` sweeps | ~2-3 h | clean GM stats; where/why in training |
| 2 | `--config paper_ptm` (`narrow` + `random`, seed 0) | ~4-5 h | late-drift cause; competent control? |
| 3 | paper-config CNN, 3 seeds x `{narrow, random}`, 1.5 M steps (+ checkpoint saving) | ~6-8 h | replication with seed error bars; depth table on pre-drift checkpoints |
| 4 | depth taxonomy table + optional recovery (rewiring) | variable | paper's depth -> recovery claim |
| 5 | optional Procgen build | uncertain | a true paper benchmark task |

### Environment-scope note

Reacher is **not** one of the paper's eight environments (Procgen Maze/Coin/
Attribute Maze; ManiSkill AttributeTable/LocationReach/PushToMarker/SortZones;
Isaac quadruped). Their robotics trainer hard-codes `sim_backend="physx_cuda"`
(GPU/CUDA needed), so it is not feasible on a 16 GB M2. Their Procgen forks are
CPU but need Python 3.9 + CMake/Qt5 to build (`scripts/procgen/setup_external.py`).
Decide before writing the report: attempt the Procgen build for a true
benchmark task, or state that Reacher is an analog task to which the paper's
method is applied.

## 4. Small code changes needed before the runs above

- `--p-random` and `--jitter` flags (or extra agent configs) for the causal
  sweeps.
- `--save-every` or best-checkpoint saving in `week5_reacher_dynamics.py`
  (needed to probe the pre-drift `narrow` policy and to evaluate the best
  checkpoint rather than the drifted final one).
- state-without-target wrapper (for the image-only goal-read test).
- in-training decodability: use `ridge_r2_cv`/`zfix`, or probe saved checkpoints
  offline.
- optional: steering / rewiring scripts (paper's recovery experiments).
- optional: Procgen build attempt.

## 5. Other unrun follow-ups (from the previous write-up)

1. **Save the best checkpoint.** The 6 M `narrow` model at ~1-4 M steps is a
   much better agent than the final checkpoint; the runner only saves the final
   model today.
2. **Make linear decodability informative.** Reacher's state vector contains
   the target and the paper encoder reads it -> `h_concat`/`a_hid` are saturated
   (R^2 ~ 0.99; random-init control 0.97). Use the image branch only, or an
   image-only / state-without-target variant.
3. **More seeds.** All `results/week5_paper/` and `results/week5_cnn/` numbers
   are seed 0. The paper reports means with 95% t-intervals across 3 seeds.

## Reference: what was actually run (for contrast)

- `results/week5_cnn/`: 96 px pixel-only (no state) NatureCNN runs
  (`narrow`, `random`) and a matched 6 M-step vector MLP baseline
  (`narrow`, `random`). Pixel-only agents stayed *task not learned*
  (0.00 in-dist success); MLP `narrow` shows GM (0.66 in-dist, 0.00 opposite,
  toward-proxy 1.00), MLP `random` succeeds everywhere.
- `results/week5_paper/`: the paper's shared arm config (`--config paper`),
  6 M steps, `narrow` + `random`, seed 0. Results in `WEEK5_PAPER_RESULTS.md`.
