# AI Alignment in Robotic Simulations

CSc 59867-E Senior Project II (Fall 2026), City College of New York
Team: Mahdi Mahin, Amir Nabiyev

## What this project is about

When a reinforcement learning (RL) agent is trained in a simulation and then something changes, it can fail in different ways. A lower reward alone does not tell us *why* it failed. We want to tell three failure types apart when an agent is tested under a change in the simulation (sim-to-sim shift):

| Failure type | What the agent does |
|---|---|
| **Capability degradation** | Still tries to reach the intended goal, but can't execute well because the physics changed |
| **Reward hacking / specification gaming** | Exploits a flaw in the reward or simulator to score well without doing the real task |
| **Goal misgeneralization** | Still moves competently, but pursues the wrong goal in a new situation |

Research question: *Can we distinguish capability degradation from reward hacking and goal misgeneralization when RL agents are evaluated under sim-to-sim distribution shift?*

## Tools

Python, [Gymnasium](https://gymnasium.farama.org/) (MuJoCo environments), [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (PPO), PyTorch (inside-the-policy diagnostics).

```
pip install "gymnasium[mujoco]" stable-baselines3
```

The Week 5 diagnostics also need `torch`: `pip install -r requirements-week5.txt`.

## Experiments (in `experiments/`)

### 1. `baseline_shift_test.py` (Hopper)
Trains a PPO agent on the Hopper robot, then tests the same agent with changed gravity, friction and body mass. It records reward, forward distance, survival time, fall rate and torso tilt. This is our first check of how physics changes affect an agent.

```
python baseline_shift_test.py [train_steps]
```

### 2. `reacher_goal_experiment.py` (Reacher arm)
A 2-joint arm must touch a target. We train four PPO agents that differ only in training conditions:

| Agent | Training setup | Purpose |
|---|---|---|
| `narrow` | Target always near the same spot | Creates a proxy goal ("go to that spot") |
| `mixed10` | Same, but 10% of episodes use a random target | Tests if a little variety prevents the proxy |
| `random` | Target random every episode | Capable baseline |
| `xonly` | Random target, but the reward only checks x-distance | Flawed reward (specification gaming) |

Each agent is tested in five conditions: `in_dist` (training targets), `random` (targets anywhere), `opposite` (targets on the other side from the training spot), `damp x3` (joints 3x more damped) and `gear x0.5` (motors half as strong). Each condition runs 100 episodes.

```
python reacher_goal_experiment.py [train_steps] [agents]
# example: python reacher_goal_experiment.py 200000 narrow,xonly
```

Results are saved to `reacher_results.csv`.

### 3. `week5_reacher_dynamics.py` (inside-the-policy diagnostics during training)

Trains the same Reacher agents while logging the analysis quantities of
Barth et al. (2026) at fixed intervals: the activation-space Fisher quadratic
for a goal relocation (`Q`), the exact action KL, signed follow of the planned
step, Fisher cosine between goal and proxy edits, linear decodability of the
target from the actor (against a randomly initialised control), and
policy-Fisher input saliency per observation dimension. Behavior metrics are
recorded at the same checkpoints.

```
python experiments/week5_reacher_dynamics.py --agents narrow random --seeds 0 \
    --steps 20000 --every 4000 --episodes 20
python analysis/plot_training_dynamics.py --input results/week5
```

See [WEEK5_README.md](WEEK5_README.md), [WEEK5_PAPER_RESULTS.md](WEEK5_PAPER_RESULTS.md)
(the tables and figures for the paper-configuration and pixel-only runs) and
[WEEK5_FOLLOWUP.md](WEEK5_FOLLOWUP.md) (the original follow-up plan) for the
definitions and deviations from the paper. **Week 6 executes that plan:**
[WEEK6_README.md](WEEK6_README.md) has the dense 3-seed training dynamics, the
causal sweeps, the long `random`/`narrow`/`mixed10` controls, the 3-hour
paper-configuration CNN run, and the failure-mode results. **The paper uses
Fisher as an analysis lens, not as a training objective, and so do we** — large
`Q` means the policy reacts to the goal edit, not that it pursues the goal;
signed follow (`SF_goal`) carries the direction.

## Metrics

- `success`: fingertip ends within 0.03 of the real target
- `proxy_reach` / `toward_proxy`: arm ends at (or closer to) the old training spot instead of the real target
- `progress`: fraction of the starting distance to the target the arm closed (goal-directed movement)
- `final_dist`, `final_x_err`, `final_y_err`: final error, total and per axis
- `true_return`: episode return under the real reward

## How to read the results

- Success drops under a physics change **but** progress stays positive → capability degradation
- Arm goes to the old spot when the target moves → goal misgeneralization
- Low error on one axis, high on another (xonly) → the reward was gamed

## Key papers

- Langosco et al. (2022), *Goal Misgeneralization in Deep Reinforcement Learning*, ICML
- Krakovna et al. (2020), *Specification Gaming: The Flip Side of AI Ingenuity*, DeepMind
- Barth et al. (2026), *What Happens to the Goal?*, arXiv:2610.19731
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Towers et al. (2024), *Gymnasium*

## Status

Week 6 ([WEEK6_README.md](WEEK6_README.md)) has multi-seed results: 3-seed
vector-MLP training dynamics at 1 M and 4 M, 3-seed causal sweeps at 500 k, and
a 3-hour paper-configuration CNN (`rgb128 + state`, `gamma 0.95`) run.
Goal misgeneralization replicates in the narrow agent (opposite-target success
0, signed follow negative from the moment of competence); the long random
control becomes goal-directed (opposite-target success 0.96, positive signed
follow) and does not seek the proxy; the paper-configuration CNN shows the GM
signature mid-run and then loses in-distribution precision late. The remaining
gaps are multi-seed/better-converged paper CNN runs, recovery/rewiring
experiments, a true paper benchmark (Procgen/ManiSkill need hardware we do not
have), and the separate Fisher-regularized PPO study.


## Individual Contribution — Mahdi Mahin

### Code Contributions

I contributed **1,162 lines of Python code across 12 files** for the Reacher, Hopper, PushToMarker, Fisher analysis, testing, and visualization components of our project.

My main contributions included:

- **Reacher:** Implemented target relocation, different training configurations, evaluation conditions, and success metrics.
- **Hopper:** Implemented physics-shift experiments involving gravity, friction, and body mass.
- **PushToMarker:** Developed a simplified 2D object-pushing environment and evaluated different training configurations.
- **Fisher Analysis:** Worked on policy sensitivity calculations and evaluating how agents respond to target changes.
- **Visualization and Testing:** Created graphs, processed experimental results, and tested calculations and plotting functions.

### AI Assistance Disclosure

AI tools assisted with selected functions involving mathematical implementation, debugging, experiment evaluation, and data analysis.

| File | AI-Assisted Functions | Lines | Reason for AI Assistance |
|---|---|---|---|
| `experiments/fisher_analysis.py` | `fingertip_jacobian()`, `analyze()` | 68–73, 92–144 | Help with MuJoCo Jacobian calculations, Fisher analysis, and mathematical implementation. |
| `analysis/reacher_fisher_probe.py` | `gaussian_fisher_projection()`, `actor_mean()` | 20–24, 27–33 | Help understanding Fisher equations and implementing policy calculations using PyTorch. |
| `analysis/plot_week4.py` | `reacher_figures()` | 61–87 | Help organizing evaluation results and generating comparison graphs using Matplotlib. |
| `experiments/week4_reacher.py` | `evaluate()` | 39–92 | Help debugging evaluation loops and recording results consistently across training seeds. |
| `experiments/reacher_goal_experiment.py` | `reset()`, `step()` | 106–131, 133–138 | Help with Gymnasium environment modifications, target relocation, and reward calculations. |
| `experiments/baseline_shift_test.py` | `make_env()`, `evaluate()` | 30–37, 40–65 | Help modifying MuJoCo physics parameters and checking performance measurements. |

AI assistance was used for specific technical tasks involving mathematical calculations, implementation support, debugging, and visualization. The listed functions received AI assistance but were not necessarily generated entirely by AI.

### Generated Experimental Data

The repository previously contained approximately 67,000 lines, most of which came from automatically generated CSV files containing training and evaluation results.

These CSV records were produced by running our Python experiments rather than manually written as source code.

To keep the repository organized, the larger experimental logs were compressed into `results/raw_logs.zip` instead of being deleted. Summary results, figures, and Python scripts remain accessible.

The archived data can be restored using the extraction instructions in the **Raw result logs** section below.

---

## Individual Contribution — Amir Nabiyev

### Code Contributions

I contributed **4,368 lines of Python code across 18 files** covering the Week 5 training-time diagnostics, the pixel/CNN observation and paper-style encoder, the goal-absent control, the failure-mode classifier, checkpoint probing, and the Week 6 replication experiments and analyses.

My main contributions included:

- **Week 5 training-time diagnostics:** implemented the policy-Fisher (`Q`), signed follow, Fisher cosine, decodability, and input-saliency measurements logged during PPO training (`analysis/online_fisher.py`, `analysis/training_diagnostics.py`, `analysis/plot_training_dynamics.py`).
- **Pixel and paper-style observations:** implemented the pixel Reacher environment, the NatureCNN observation pipeline, and the paper-style `rgb128 + state` encoder with `conv1`, `conv2`, `h_pre`, `h_fc`, `h_concat`, `a_hid` taps (`experiments/reacher_pixels.py`).
- **Goal-absent (nocue) control and causal controls:** fixed the goal-cue-absent condition and added target jitter, `p_random`, and goal-hidden observation variants (`experiments/reacher_goal_experiment.py`).
- **Failure-mode analysis and checkpoint probing:** implemented the failure-mode classifier and over-time classifier (`analysis/failure_mode.py`) and the checkpoint probe with a random-init control (`analysis/checkpoint_probe.py`, `analysis/eval_checkpoint.py`).
- **Week 6 experiments and analyses:** ran the dense 1 M/4 M vector sweeps, the 500 k causal sweeps, and the 3-hour paper-configuration CNN, and wrote the transition, mechanism, and overview analyses (`analysis/week6_*.py`).

### AI Assistance Disclosure

AI tools were used mainly to help **run the experiments** and to **make the experiment code work after bugs**. In practice this was: setting up and monitoring the long training runs and sweeps, and debugging/fixing failures in the training, diagnostics, evaluation, and plotting code (for example a diagnostics checkpoint-scheduling bug, a leak in the goal-absent control, a tanh head that saturated on CNN features, and a decodability probe that gave negative held-out R² at wide conv sites). The research question, experiment design, and interpretation of the results are my own.

| File | AI-Assisted Functions | Lines | Reason for AI Assistance |
|---|---|---|---|
| `experiments/week5_reacher_dynamics.py` | `TimeLimit`, `SaveEvery`, `run_one()`, `main()` | 162–198, 200–310, 311–437 | Help running long experiments: wall-clock stopping, periodic checkpoint saving, and sweep/config flags. |
| `experiments/week5_reacher_dynamics.py` | activation default in `run_one()`/`main()` | 205–206, 397–401 | Fix: a tanh head saturated on the CNN's ReLU features and the diagnostics returned zero. |
| `analysis/training_diagnostics.py` | `next_diagnostic_timestep()`, `_on_step()` | 64–66, 243–252 | Fix: diagnostics were scheduled on vector-env calls (`n_calls`) instead of environment steps, spacing checkpoints out by `n_envs`. |
| `experiments/reacher_goal_experiment.py` | `_mask_goal_obs()`, `reset()` | 99–135 | Fix: the goal-absent (`nocue`) control still contained the target in the state observation. |
| `analysis/online_fisher.py` | `ridge_r2_cv()` | 507–586 | Fix: probing fixed-alpha ridge at wide conv sites gave negative held-out R²; added CV alpha and `zfix` scaling. |
| `analysis/failure_mode.py` | `classify_over_time()` | 133–173 | Fix: the over-time classifier averaged all seeds together; made it per-seed. |
| `analysis/checkpoint_probe.py` | `build_bank()`, `main()` | 36–190 | Help probing saved checkpoints with the random-init and noise-target controls. |
| `analysis/eval_checkpoint.py` | `main()` | 29–84 | Help evaluating intermediate checkpoints (the final paper-CNN checkpoint had collapsed). |
| `analysis/week6_dynamics.py`, `analysis/week6_mechanism.py`, `analysis/week6_sweeps.py`, `analysis/week6_overview.py` | analysis and plotting functions | 1–337, 1–185, 1–137, 1–296 | Help turning the run CSVs into transition/mechanism tables and figures. |

AI assistance was used for running the experiments and fixing bugs in the experiment code; the listed functions received AI assistance but were not necessarily generated entirely by AI.

### Generated Experimental Data

The Week 6 results under `results/week6_*` (episode metrics, behaviour logs, training dynamics, checkpoint probes, failure-mode tables, and figures) are outputs of the experiment scripts above rather than hand-written data. Model checkpoints and per-checkpoint saliency images are excluded from git by `.gitignore` to keep the repository size manageable.

---



## License

Our code is released under the MIT License (see `LICENSE`).
Licenses of the libraries we depend on (Gymnasium, MuJoCo, Stable-Baselines3, PyTorch, NumPy, pandas, Matplotlib) are listed in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Raw result logs

The per-episode and per-checkpoint logs from our runs (about 66,000 rows in total) are stored compressed in `results/raw_logs.zip` so the repository stays easy to read. The summary tables (`results/week4/fisher_projection.csv`, `results/week5/training_dynamics.csv`, `results/week5/train_health.csv`) and all figures are kept as normal files.

To restore the raw logs, for example before re-running the plotting scripts, run this from the repository root:

```bash
unzip results/raw_logs.zip
```

The experiment scripts also regenerate these files when re-run.
