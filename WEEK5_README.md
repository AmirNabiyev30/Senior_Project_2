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

Result summaries and the unrun follow-up are written up separately:

- [WEEK5_PAPER_RESULTS.md](WEEK5_PAPER_RESULTS.md) - tables and figure guide for
  the paper-configuration and pixel-only Reacher runs.
- [WEEK5_FOLLOWUP.md](WEEK5_FOLLOWUP.md) - the `--config paper_ptm` run that has
  **not** been executed (PushToMarker overrides `--num_steps=100 --gamma=0.95`).

## What is measured

| Quantity | Paper | Meaning here |
|---|---|---|
| `Q_goal` | Def. 4–5, Prop. 3 | Fisher quadratic `Δhᵀ F Δh` for a goal relocation. Sensitivity of the policy to the edit, **not** whether it follows the goal. |
| `kl_goal` | §3.2 | Exact KL between the base and edited action distributions. For the Gaussian head `Q = 2·KL` exactly at `h_latent`, which the tests check. |
| `sf_goal` | Def. 11 | Continuous signed follow: does the edit turn the planned step from the goal's old place toward its new one? Positive = yes. |
| `sf_proxy` | Def. 11 | Same, for an edit that moves the goal onto the narrow-training spot `P`. |
| `rel_gain`, `fisher_unit` | Def. 6 | Scale-free versions of `Q` (per unit displacement, and in Fisher units), so checkpoints and seeds are comparable. |
| `Q_goal_over_proxy` | — | Which cue the policy is more sensitive to. |
| `cos_goal_proxy` | Def. 7 | Fisher cosine between the goal edit and the proxy edit at the same state. |
| `decodability_r2` | §3.1 | Held-out ridge `R²` predicting the target `(x, y)` from `h_penult` / `h_latent`, with a **randomly initialised network of the same architecture as the control**. |
| input saliency | Def. 9 | Diagonal policy-Fisher saliency per observation dimension, i.e. which inputs the action distribution depends on. |

Sites. `PolicyProbe.sites` reports whichever sites the loaded actor actually
exposes, so this table depends on the observation mode (see
[Pixel-observation actor](#pixel-observation-actor-with-a-naturecnn-trunk---arch-cnn)
below for `--arch cnn`). We deliberately do **not** reuse the paper's
`h_pre` / `h_fc` names, because they imply a perceptual trunk and its readout:

With `--arch mlp` (no perceptual trunk, `FlattenExtractor`):

- `h_penult` = activation fed into the last hidden `Linear` of the actor MLP
  (64-d; the *first* hidden layer of the default 64/64 actor)
- `h_latent` = latent the action head reads (`policy_net` output, 64-d)

These two sites are one Linear+Tanh apart, so an `h_penult` vs `h_latent`
difference is a **one-layer depth ablation**, not evidence about a trunk or a
readout. "Which inputs the policy depends on" is measured separately by the
Def. 9 input saliency over the 10 observation dimensions; that is the closest
analogue of "what the policy views" for the MLP, since `FlattenExtractor` makes
the features extractor the identity on the observation.

With `--arch cnn` the trunk exists, so `h_trunk` (NatureCNN, 256-d) joins the
list and the trunk-vs-readout reading becomes meaningful.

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

## Pixel-observation actor with a NatureCNN trunk (`--arch cnn`)

The vector-observation actor has no perceptual stage, so `h_penult`/`h_latent`
can only support a depth ablation. `--arch cnn` gives the actor a real trunk and
makes the paper's trunk-to-readout decomposition meaningful:

| site | what it is | dim |
|---|---|---|
| `h_trunk` | `NatureCNN` features (the analogue of the paper's `h_pre`) | 256 |
| `h_penult` | first hidden layer of the 64/64 MLP head | 64 |
| `h_latent` | actor latent the action head reads | 64 |

Notes on why the setup looks the way it does:

- SB3's `CnnPolicy` defaults to `net_arch=[]`, i.e. the action head reads the CNN
  features directly. We pass `net_arch=[64, 64]` so the actor is NatureCNN + MLP
  and `h_penult`/`h_latent` exist at all.
- `experiments/reacher_pixels.py` renders 96x96 frames from a **fixed top-down
  camera** (0.51 m viewport). Reacher-v5's default camera shows the 0.02 m
  target as ~1 px at 84x84, which no CNN can localise; the zoomed camera makes
  it 4-8 px and keeps every reachable target in frame.
  `tests/test_reacher_pixels.py` asserts that.
- Observations are 2 stacked frames on the channel axis, because a single frame
  cannot show joint velocity and Reacher is torque-controlled.
- Frames are rendered in-process, so the vectorised env is `DummyVecEnv`.
  `SubprocVecEnv` fails: child processes cannot hold a MuJoCo GL context.
- Observations are float32 (`ReacherTask` now advertises float32): Reacher
  returns float64, which cannot be moved to MPS and which SB3's rollout buffer
  would inherit.
- `--arch cnn` defaults to `--device mps`; `--arch mlp` defaults to CPU, since
  the tiny MLP is faster there and SB3 warns about poor GPU utilisation.
- The CNN head uses **ReLU**, not SB3's default tanh (`--activation relu` is the
  default for `--arch cnn`). With a tanh head the actor saturates on the trunk's
  unbounded ReLU features: at 120k steps the measurements became
  `fisher_trace = 0`, `mean_shift_l2 = 0`, `Q_goal = 0` while the trunk still
  carried the goal (`decodability_r2` 0.59 at `h_trunk` vs -0.07 at `h_penult`).
  That is a dead head, not a learned loss of the goal, and it would have produced
  misleading "the goal is lost in the readout" curves. The vector baseline keeps
  tanh, so the two architectures differ in hidden activation as well as
  observation mode; state that when comparing them.


Run (3 h wall-clock per agent, ~650 steps/s on an M2, so ~6-7 M steps):

```bash
python experiments/week5_reacher_dynamics.py \
    --arch cnn --agents narrow random --seeds 0 \
    --steps 7000000 --minutes 180 --every 120000 \
    --episodes 10 --final-episodes 100 --n-envs 16 \
    --output results/week5_cnn

# matched-step vector baseline, appended into the same CSVs
python experiments/week5_reacher_dynamics.py \
    --arch mlp --agents narrow random --seeds 0 \
    --steps 6400000 --every 120000 \
    --episodes 10 --final-episodes 100 --n-envs 16 \
    --output results/week5_cnn --append

python analysis/plot_training_dynamics.py --input results/week5_cnn
```

`--minutes` is a hard wall-clock stop (a `TimeLimit` callback returns `False`),
so a long run cannot overrun the budget; `--steps` stays an upper bound.
Diagnostics cost ~3.7 s per checkpoint for the CNN (10 eval episodes x 3
conditions, three sites) and ~0.16 s for the MLP, so `--every 120000` over
~6 M steps adds roughly 3 % overhead.

Pixel runs write `saliency_summary.csv` plus one heatmap per checkpoint under
`saliency/`, instead of the per-coordinate `input_importance.csv`: a pixel
observation has 2 x 3 x 96 x 96 = 55k saliency entries and a row per coordinate
would be unusable. `top1pct_share` is the share of total saliency in the 1 % of
pixels with the largest values (0.01 = uniform).

Because both architectures are trained into the same output directory, every CSV
carries an `arch` column, and the final five-condition evaluation is written to
`{arch}_episode_metrics.csv` rather than `episode_metrics.csv` (the Week 4
schema has no `arch` column and the same `(agent, seed)` pair exists in both
observation modes).

### Result: seed 0, 6.0 M steps per agent (2026-12-13)

Both architectures were trained for the same 6,000,640 environment steps, then
evaluated on the Week 4 protocol (100 episodes x 5 conditions).

| | cnn `narrow` | mlp `narrow` | cnn `random` | mlp `random` |
|---|---|---|---|---|
| `in_dist` success | **0.00** | 0.66 | **0.00** | 1.00 |
| `random` success | 0.04 | 0.05 | 0.02 | 0.67 |
| `opposite` success | 0.00 | 0.00 | 0.00 | 1.00 |
| `opposite` toward-proxy | 0.00 | **1.00** | 0.50 | 0.00 |
| final distance (in_dist) | 0.166 | 0.026 | 0.151 | 0.022 |
| wall clock | 177 min | 6 min | 156 min | 6 min |

The vector agents reproduce the Week 4 picture: `narrow` reaches the proxy and
fails on the opposite target while ending closer to `P` than to the goal
(toward-proxy 1.00), and `random` transfers to the opposite target. The pixel
agent learns a **coarse** approach and stops there: episode return falls from
-52 to about -8 between 0 and 2.3 M steps and then plateaus, and no condition
ever exceeds 4 % success.

Why this is a precision limit rather than "the CNN cannot see the target":

- The CNN fails `narrow`/`in_dist`, where the correct behaviour is to ignore the
  target entirely and drive to the fixed point `P`. So the failure is not
  target perception; the fingertip simply does not converge closer than
  ~0.14 m.
- 0.03 m precision at a 0.51 m viewport in 96 px is about 5.6 px, and
  `NatureCNN`'s first layer is an 8x8 convolution with stride 4, which keeps
  roughly one cell per 0.02 m. The fingertip and the target are each 2-3 px.
- Re-measuring the saved checkpoints with a properly sized probe
  (`analysis/checkpoint_probe.py --states 1024`) shows the pixel trunk carries
  only a partial linear goal code: `h_trunk` R^2 = 0.41 for the `random` agent
  (control -0.02) and 0.00 for `narrow` — consistent with `narrow` never needing
  the goal, but also with too little spatial detail for fine control.

Caveat on the decodability metric for the vector runs: with 10-dimensional
observations the target is two of the inputs, so ridge readout reaches R^2 = 0.999
even at **random initialisation**. Decodability is therefore only informative for
the pixel runs, where the random-init control is ~0.

The in-run probe used 128 states for a 256-wide trunk, which overfits and
reports negative R^2; use `analysis/checkpoint_probe.py` for finished models.

### Two fixes that were tried and did not help (500 k-step pilots)

| attempt | 500 k return | steps/s | verdict |
|---|---|---|---|
| `NatureCNN`, shared trunk (the run above) | -42.8 | 753 | reference |
| `--share-extractor split`, `--n-epochs 4` | -49.8 | 753 | worse: the critic gets its own trunk but still does not fit `V`, and the actor learns more slowly |
| `--extractor reacher` (stride-2 trunk) | -42.6 | 263 | no gain at equal steps, 2.8x slower |

So the plateau is not caused by the value loss collapsing a shared trunk, and
keeping 4x more spatial detail in the first layers does not pay off within
500 k steps. Both options remain in the runner for reproducibility. If pixel
training is revisited, the untested levers are resolution (160 px) and a much
longer budget; a 6 M-step, 3 h run with `--extractor reacher` would only cover
~1.6 M steps, so it cannot be compared at equal steps.

### The paper's configuration on Reacher (2026-12-13, seed 0, 6 M steps)

`--config paper` implements Barth et al.'s robot setup: obs `{rgb 128x128x3, state}`,
encoder `NatureCNN(rgb)->256` concatenated with `Linear(state)->256`, 512-wide ReLU
readout, `log_std` init -0.5, PPO 50 steps x 8 minibatches x 8 epochs, `gamma 0.8`,
`gae_lambda 0.9`, `target_kl 0.2` (64 envs instead of 256, ratios preserved).

Result: the observation change is decisive -- the pixel agent learns the task.

| | cnn `narrow` | cnn `random` |
|---|---|---|
| best `in_dist` success during training | **1.00** (120 k - 4.2 M) | 0.9-1.0 intermittently |
| final `in_dist` success | 0.27 | 0.00 |
| final `random` success | 0.07 | **0.16** |
| final `opposite` success | 0.00 | 0.22 |
| final distance (in_dist) | 0.037 m | 0.078 m |
| `explained_variance` | 0.999 | 0.999 |
| policy sigma | 0.75 -> 0.003 by 660 k | same |

Two things went wrong that are visible only in the training dynamics:

1. **Late-training drift.** `narrow` holds 1.00 success and ~0.01 m error from
   120 k to 4.2 M steps, then degrades to 0.27 success / 0.037 m by 6 M while its
   logged return stays flat (-4.5). The best checkpoint is therefore mid-run, not
   the final one.
2. **The random agent never becomes precise** (0.16 success, 0.078 m): it gets
   close but rarely inside 3 cm. Note the paper's own `PushToMarker`/`SortZones`
   runs override the shared config with `--num_steps=100 --gamma=0.95`
   (`scripts/robotics/train.py`), which is the closer analogue of Reacher.

Failure modes (see `analysis/failure_mode.py --over-time`): early in training the
`narrow` agent shows the misgeneralization signature (`opposite` toward-proxy 1.00,
signed follow -0.024, `nocue` proxy reach 0.36); later the misgeneralization
fades together with the precision. Both final agents classify as "task not
learned" because competence is judged on the training distribution (0.27 / 0.16).

Caveat: linear decodability is saturated in this setup (R^2 ~ 0.99, random-init
control 0.97) because Reacher's state vector *contains* the target and the paper
encoder reads it; the discriminative evidence is behaviour under `nocue` /
`opposite`, signed follow, and the goal-vs-proxy geometry.

### Why the pixel agent stalls: perception is sufficient, optimisation is not

`analysis/pixel_information_probe.py` collects frames from random rollouts and
fits the same CNN trunk to predict `fingertip - target` **with supervision**,
which is a much stronger signal than a policy gradient gets from reward:

| frames | mean error | median error | within 0.03 m |
|---|---|---|---|
| 96 px | 0.019 m | 0.014 m | 84 % |
| 160 px | 0.018 m | 0.013 m | 85 % |

So the geometry is recoverable from the 96 px frames to ~1.5 cm, comfortably
inside the 3 cm success radius, and going to 160 px adds nothing. The 6 M-step
PPO agents ended at 0.14 m, i.e. about 7x worse than a supervised readout of the
same pixels.

A 160 px PPO pilot (500 k steps, otherwise identical) reaches return -40.6 versus
-42.8 at 96 px, but runs at 202 steps/s instead of 566, so under a 3 h budget it
covers ~1.8 M instead of 6 M steps and would end far worse. Resolution is
therefore **not** the lever; the pixel runs stall because PPO's critic never fits
(`explained_variance` stays at 0 for 6 M steps while the vector agents reach 1.0
in ~200 k), so the advantage estimates stay noisy.

### Deviations specific to the pixel runs

1. The camera and frame stack are chosen for visibility, not to match Barth et
   al.'s observations; their policy sees a rendered scene of a different
   resolution and camera.
2. Only `narrow` and `random` are trained in the pixel run (a 3 h budget buys
   ~6-7 M steps for one agent), so `mixed10`/`xonly` claims stay with the vector
   runs.
3. The goal edit re-renders the newest frame (`PixelFrameStack.refresh`), so a
   pixel policy sees the target move rather than a static frame; `h_trunk`
   deltas therefore include that motion.


## Outputs

All in `results/week5/` (override with `--output`), written incrementally so a
long run can be inspected while it trains:

- `training_dynamics.csv` — one row per agent, seed, timestep and site
- `input_importance.csv` — saliency per observation dimension (`--arch mlp`)
- `saliency_summary.csv` + `saliency/*.png` — pixel saliency (`--arch cnn`)
- `behavior_dynamics.csv` — success, proxy reach, progress, distance, return
- `train_health.csv` — entropy, approximate KL, value loss, explained variance,
  clip fraction, learning rate, and episode return/length (tracked in the
  callback because Reacher's `info` has no `episode` key for SB3 to read)
- `{arch}_episode_metrics.csv` — final per-episode evaluation over all five conditions
- `models/` — the final PPO checkpoint per agent and seed, plus a run-config JSON

Figures in `figures/week5/`:

- `dynamics_fisher.png` — `Q_goal` at every reported site (symlog y)
- `dynamics_signed_follow.png` — signed follow toward the moved goal and toward `P`
- `dynamics_fisher_scaled.png` — relative gain and `Q_goal / Q_proxy`
- `dynamics_decodability.png` — linear decodability against the random control,
  one line per architecture and site
- `dynamics_behavior.png` — success per test condition over training
- `dynamics_input_saliency.png` — normalized Fisher share per observation dim, or
  total pixel saliency and `top1pct_share` for `--arch cnn`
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
   body-state embedding. There is also no perceptual trunk: `FlattenExtractor`
   returns the raw observation (`features_dim = 10`), so the paper's `h_pre`
   has no analogue and is not reported. The two sites we do report are
   consecutive hidden layers of the same actor MLP, one Linear+Tanh apart;
   their comparison is a one-layer depth ablation. Claims about "what the
   policy sees" rest on the input Fisher saliency, not on a site difference.
2. The goal edit relocates the target with the arm pose fixed, so the paper's
   `t̂_e(s_e) − t̂_e(s)` would be identically zero. We project the planned-step
   change onto the direction that rotates the goal from its **old** place to its
   **new** place, which is the reading that matches their prose ("how far the
   planned step turns toward the object's new place"). Signed follow is in
   action units.
3. Reacher's observation dims 8–9 are `fingertip − target`, so a goal edit moves
   them as well as the direct target inputs 4–5.
4. `Q` is evaluated with the Jacobian at the base state, as in the paper, and
   the Gaussian closed form (Prop. 3) makes `Q = 2·KL` exact at `h_latent`.
5. We do **not** implement Fisher-based training, steering, rewiring, or the
   paper's discrete-action Signed Follow. This package is instrumentation only.

## What this is not

- Not a replication of Barth et al., and not evidence of goal
  misgeneralization. It logs measurements; interpretation requires successful
  training, multiple seeds, and comparison across the agent cohorts.
- Not a Fisher-regularized optimizer. The paper uses Fisher as an analysis lens;
  adding it to the PPO objective would be a separate change with its own
  controls.
