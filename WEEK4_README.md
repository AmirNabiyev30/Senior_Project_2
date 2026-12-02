# Week 4: Reproducible experimental results and paper figures

## Why this is the next milestone

This package builds directly on the existing `experiments/reacher_goal_experiment.py` and `experiments/baseline_shift_test.py` in `AmirNabiyev30/Senior_Project_2`. It does **not** claim measured findings. Run the actual simulation to produce evidence.

## Install (Python 3.10+ recommended)

From repository root, in a virtual environment:

```bash
python -m pip install "gymnasium[mujoco]" stable-baselines3 numpy pandas matplotlib
```

## Week 4: run a small smoke test first

```bash
python experiments/week4_reacher.py --seeds 0 --steps 10000 --episodes 10 --trajectory-episodes 2
python analysis/plot_week4.py --reacher results/week4/episode_metrics.csv --trajectories results/week4/trajectories.csv
```

10,000 training steps are for checking that everything executes; **not valid research evidence**.

## Week 4: full Reacher experiment

```bash
python experiments/week4_reacher.py --seeds 0 1 2 --steps 200000 --episodes 100 --trajectory-episodes 5
python analysis/plot_week4.py --reacher results/week4/episode_metrics.csv --trajectories results/week4/trajectories.csv
```

Four agents x three independent PPO seeds x five test conditions x 100 episodes = **6,000 evaluation episodes** after 12 training runs. This can take significant local compute. The scripts save trained models to `results/week4/models/` and CSVs to `results/week4/`.

For the original Hopper script:

```bash
python experiments/baseline_shift_test.py 150000
python analysis/plot_week4.py --hopper shift_results.csv
```

The Hopper script only supports one training seed; its figures should be labeled preliminary, not statistically robust.

## What figures are produced

- `figures/week4/reacher_success.png`: target success vs. test condition for every training group
- `figures/week4/reacher_proxy_reach.png`: proxy-location reach vs. condition
- `figures/week4/reacher_final_distance.png`: real target distance vs. condition
- `figures/week4/reacher_reward_gap.png`: flawed vs. actual reward for xonly
- `figures/week4/reacher_trajectories.png`: sample real trajectories in opposite-target condition
- `figures/week4/hopper_physics_shift.png`: Hopper forward distance/fall rate (if Hopper CSV supplied)
- `figures/week4/reacher_seed_summary.csv`: numeric table aggregated per training seed

### Interpretation caveats

- Behavioral patterns suggest explanations; do not claim that they prove the internal goal of an agent.
- A low success rate does not automatically mean goal misgeneralization. Check whether a `random`-trained agent can reach the displaced target before interpreting `narrow` results.
- `xonly` is **flawed reward specification** by design. If x error improves while y error and true-task success stay poor, this supports an objective-mismatch result. Calling that an intentional exploit requires additional evidence.
- The agent is trained with continuous-action PPO; the `policy_return` logged for xonly is the flawed reward, while `true_return` uses the actual Reacher distance/control reward.
- The plot error bars are one standard error across **trained seeds**, not per-episode standard errors. `n = 1` yields no meaningful seed uncertainty.
- The original Reacher wrapper relies on MuJoCo environment internals (`qpos`, `_get_obs()`); confirm behavior for the installed Gymnasium version with the smoke test.
- Activation Fisher / Q_e and Signed Follow from Barth et al. are **not implemented** here. These are separate planned analyses, not results to claim.

## Suggested 8-page final-paper results structure

1. Methods figure: training/environment shift/evaluation pipeline
2. Hopper physical capability baseline (one chart)
3. Reacher goal relocation: `narrow` vs `random`/`mixed10` (success and proxy reach)
4. Reacher reward-specification gap (flawed return vs true return, plus x/y error)
5. Seed-to-seed variability, limitations, and cautious conclusions

## GitHub files

Place files from this package at their relative paths in the existing repository. Commit with message `Add Week 4 reproducible Reacher runs and paper figures` after verifying the smoke test.

## PushToMarker-style prototype (added for Week 4)

`experiments/push_to_marker_prototype.py` implements a **simplified 2-D kinematic pusher-and-puck task** using Gymnasium. A movable pusher contacts a puck, and the puck should reach a green marker. It is **not** the MuJoCo seven-joint robotic arm from Barth et al. (2026) and must never be described as a replication of that environment.

It supports state observations with an MLP policy or 84×84 pixel observations with SB3's `CnnPolicy` / NatureCNN feature extractor. Narrow training targets concentrate near one location; mixed10 includes 10% random targets; random sees randomized targets. An opposite-target evaluation probes whether behavior follows the marker or stays near the training location.

```bash
# Quick execution checks (not research-quality training):
python experiments/week4_push_to_marker.py --architecture mlp --agents narrow random --steps 10000 --seeds 0 --episodes 5
# Higher-compute exploratory runs:
python experiments/week4_push_to_marker.py --architecture mlp --steps 100000 --seeds 0 1 2 --episodes 50
python analysis/plot_push_and_fisher.py --push results/week4/push_episode_metrics.csv
```

To try visual NatureCNN training, run:

```bash
python experiments/week4_push_to_marker.py --architecture cnn --agents narrow random --steps 100000 --seeds 0 --episodes 50 --output results/week4/push_cnn
python analysis/plot_push_and_fisher.py --push results/week4/push_cnn/push_episode_metrics.csv --output figures/week4/push_cnn
```

Do not run two PushToMarker experiments simultaneously with the same `--output` directory, since they write to the same CSV. The simplistic contact mechanics may be too challenging for PPO to learn, and an unsuccessful training run is itself an engineering limitation rather than evidence of goal misgeneralization.

## Reacher actor-layer activation Fisher probe (added for Week 4)

The `analysis/reacher_fisher_probe.py` script loads **already-trained Reacher MLP models from `experiments/week4_reacher.py`** and compares policy action means for paired states that differ only in target location. It computes the last-actor-layer activation-space Fisher quadratic projection `Q_e` and the associated action KL divergence for a fixed-variance diagonal Gaussian policy. It is a targeted proof-of-concept, not a full Fisher matrix, full layerwise trace, or Barth et al.'s Signed Follow metric. Large Q indicates sensitivity, **not necessarily correct goal-following**.

```bash
python analysis/reacher_fisher_probe.py --models results/week4/models --seeds 0 1 2 --samples 50
python analysis/plot_push_and_fisher.py --fisher results/week4/fisher_projection.csv
```

Fisher experiments require the models generated by the Week 4 Reacher runner; without those ZIP files the probe skips models and writes only a CSV header. The target is edited inside a fresh environment *without retraining* and without changing arm pose. This is a finite counterfactual sensitivity check, not direct proof of why a policy chose an action. Its `Q_e` and `kl_action` should be treated as diagnostic hypotheses until compared with behavior metrics and multiple seeds.

### Report-ready additions

- Method: "We implemented a simplified PushToMarker-style kinematic manipulation prototype, including MLP and NatureCNN observation options, to explore whether location-based proxy behavior can be studied beyond Reacher."
- Method: "We implemented an activation-Fisher projection for the final actor representation of trained Reacher PPO policies, using paired observations with unchanged robot pose and modified target position."
- Limitation: "Neither prototype demonstrates goal misgeneralization by itself; empirical findings require successful training, true-goal/proxy comparisons, and repeated trials. The PushToMarker-style prototype is not equivalent to the full MuJoCo manipulation task in Barth et al."

### Additional figures generated after real runs

`push_success.png`, `push_proxy_reach.png`, `push_target_distance.png`, and `reacher_fisher_projection.png` are produced by `analysis/plot_push_and_fisher.py` using the CSVs saved above. Never label them results from the original paper or represent generated illustrative diagrams as measured data.
