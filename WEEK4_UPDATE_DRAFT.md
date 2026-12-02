# CSC 59867 — Update 4 (draft; amend only after the actual experiments run)

**Project:** AI Alignment in Robotic Simulations: Understanding Why Reinforcement Learning Agents Fail  
**Team:** Amir Nabiyev, Mahdi Mahin  
**Reporting date:** December 2026

## Progress beyond Update 3

The previous update proposed Reacher, Hopper, PushToMarker, alternate neural architectures, and Activation Fisher Information. Our priority for the remaining research updates is to produce repeatable evidence from the simpler existing robotic environments before expanding to more complex internal-policy analysis.

We developed a reproducible **Reacher experiment runner** to train the existing four policy variants (`narrow`, `mixed10`, `random`, `xonly`) with several independently initialized PPO seeds, evaluate every agent under the same five conditions, and save per-episode metrics and a subset of robot fingertip trajectories. The metrics include intended-task success, proxy-location reach, final error, and the difference between actual task reward and the intentionally incomplete `xonly` reward.

We also developed **figure-generation scripts** that convert the recorded CSV files into comparisons suitable for the final paper. Plots summarize success rates, proxy-goal behavior, reward differences, and sample trajectories. A separate conceptual figure illustrates the training–shift–measurement workflow.

## Findings and limitations

**Results are pending simulation execution.** The new analysis code passed an isolated plotting smoke test using synthetic fixtures, but Gymnasium/MuJoCo training was not executed in the preparation environment. Therefore, no experimental values or success claims are reported here. The scripts must be run on a machine with the robotics dependencies installed before reporting figures as empirical results.

Behavioral metrics alone cannot prove whether a hidden policy representation contains the true goal. Fisher-based activation sensitivity and PushToMarker remain proposed extensions, not completed work. Results should only be presented after verifying the training logs, CSVs, and independent-seed consistency.

## Next steps

1. Run Reacher smoke test and full multi-seed training.
2. Generate actual comparative charts and inspect whether failure patterns emerge.
3. Run Hopper for a supporting physics-degradation baseline.
4. Write results and limitations sections for the eight-page final paper.
5. If time permits, begin internal activation-sensitivity analysis and PushToMarker.

## Repository

https://github.com/AmirNabiyev30/Senior_Project_2

### Additional implementation prepared for Week 4 (verify locally before submitting)

A simplified PushToMarker-style manipulation prototype was implemented in Gymnasium. A kinematic pusher interacts with a puck and attempts to move it to a target. The setup permits restricted target distributions, target relocation, and comparisons between state-vector MLP and image-observation NatureCNN policies. Because this is a simplified 2-D prototype rather than the 7-DOF robotic arm and MuJoCo task used by Barth et al., the findings will need careful qualification.

We also implemented a preliminary Activation Fisher *projection* measurement for Reacher. For a trained PPO actor with a diagonal Gaussian policy, it compares action distributions between paired observations where the arm pose is unchanged but the target moves. This captures how sensitive the final actor representation is to a target edit. It does not independently determine whether the policy follows the target or compute the full layerwise Fisher analysis; that remains future work.

**Completion check before submission:** these additions are code implementations only until smoke tests and real training/evaluation runs are completed. Report empirical results only after examining actual output CSV files and generated figures.
