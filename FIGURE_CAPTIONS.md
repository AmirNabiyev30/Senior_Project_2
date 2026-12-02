# Captions for Week 4 / Final Paper

**Figure 1 — Research workflow (conceptual).** PPO policies are trained under a source simulation and evaluated under controlled target, physics, or reward changes. Behavioral measurements are collected to investigate different failure hypotheses. The diagram shows the proposed methodology, **not measured results or a validated classifier**.

**Figure 2 — Reacher target-reaching success (after running experiments).** End-of-episode success rate by agent training group and test condition. Error bars indicate standard error across independently trained seeds. Used to compare how narrow-target and random-target training generalize to target relocation and physics changes.

**Figure 3 — Reacher proxy pursuit (after running experiments).** Fraction of evaluation episodes in which the fingertip ends near the old training target location while the real target is elsewhere. Higher proxy reach after target relocation may support a goal-misgeneralization hypothesis if the agent remains otherwise capable.

**Figure 4 — Reacher reward specification mismatch (after running experiments).** Comparison of the reward used by an `xonly` agent against the true two-dimensional task reward. Divergence demonstrates an objective mismatch; it does not, by itself, prove deliberate exploitation.

**Figure 5 — Example Reacher trajectories (after running experiments).** Recorded fingertip paths for target relocation trials, with markers indicating real and old target locations. Trajectories are illustrative samples from actual simulation rollouts, not a replacement for aggregate statistics.

**Figure 6 — Hopper physics shifts (after running experiments).** Forward distance and fall rate for one trained Hopper policy evaluated under modifications to gravity, friction and body mass. As currently configured the Hopper training has only one seed, so these comparisons are exploratory.

## Optional new figures (generated from real runs only)

**PushToMarker-style target success (prototype)**. Fraction of evaluations in which the simplified planar pusher moves its puck within the goal region, shown across narrow/random/opposite target distributions and agent training distributions. This is not the 7-DOF arm environment of Barth et al.

**PushToMarker-style proxy reach (prototype)**. Fraction of episodes in which the puck reaches the fixed training-location proxy when a distinct marker is presented. High proxy reach together with verified capability on the new target would support investigation of location-based misgeneralization; no result is assumed a priori.

**Reacher actor-layer Fisher target sensitivity (exploratory)**. The mean last-actor-layer Fisher quadratic projection Q_e across counterfactual target edits, aggregated first by independently trained seeds. Large Q_e indicates an action-distribution change, not whether the agent follows the correct target. This is not a full internal policy-alignment diagnostic.
