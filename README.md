# World model that predicts failures of a manipulation policy

**Work in progress (started December 2026).**

## Goal

Warn *before* a manipulation policy fails, early enough to stop or retry.
Testbed: simulated tabletop pick-and-place (`FetchPickAndPlace-v4`, Gymnasium-Robotics / MuJoCo).

## Method

1. Train a manipulation policy (TQC + HER) and keep a checkpoint that succeeds only part of the time, so that it produces both successful and failed rollouts.
2. Record the policy's own rollouts, labelled success / failure.
3. Train a Dreamer-style latent world model (RSSM, categorical latents), adapted from my earlier Dreamer v3 code, on these rollouts. It has a success head and an action head that imitates the policy.
4. At every step of a new episode, filter the latent state with the observations so far, imagine K futures until the end of the episode, and read the failure risk as the fraction of imagined futures that end in failure.
5. Compare with classifiers trained directly on observations (MLP on the current step, GRU on the history), and with a probe on the latent state without imagination, as a function of how early the warning is given.

## Status

See `NOTES.md` (in French) for the step-by-step log. Results will be added here only once they have actually been run.
