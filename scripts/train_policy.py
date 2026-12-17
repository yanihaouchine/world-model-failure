"""Train a TQC + HER policy on FetchPickAndPlace-v4.

Hyperparameters follow rl-zoo3 (tqc.yml, FetchPickAndPlace). A checkpoint is
saved every --ckpt-every steps, together with its success rate measured on
--eval-episodes deterministic episodes, logged to runs/policy/checkpoints.csv.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stable_baselines3 import HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import TQC

from wmf.envs import make_env


def evaluate(model, n_episodes, seed):
    env = make_env()
    successes = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        successes.append(float(info["is_success"]))
    env.close()
    return float(np.mean(successes))


class CheckpointEval(BaseCallback):
    def __init__(self, out_dir, every, n_eval, eval_seed):
        super().__init__()
        self.out_dir, self.every, self.n_eval, self.eval_seed = out_dir, every, n_eval, eval_seed
        self.csv_path = os.path.join(out_dir, "checkpoints.csv")
        self.t0 = time.time()
        self.last = 0
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "success_rate", "n_eval", "wall_min", "path"])

    def _on_step(self):
        if self.num_timesteps // self.every > self.last:
            self.last = self.num_timesteps // self.every
            path = os.path.join(self.out_dir, f"tqc_{self.num_timesteps}.zip")
            self.model.save(path)
            sr = evaluate(self.model, self.n_eval, self.eval_seed)
            with open(self.csv_path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, sr, self.n_eval,
                                        round((time.time() - self.t0) / 60, 1), path])
            print(f"[ckpt] {self.num_timesteps} steps  success={sr:.2f}", flush=True)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--ckpt-every", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/policy")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--gradient-steps", type=int, default=1)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    from stable_baselines3.common.env_util import make_vec_env
    env = make_vec_env(make_env, n_envs=a.n_envs, seed=a.seed)
    model = TQC(
        "MultiInputPolicy", env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(goal_selection_strategy="future", n_sampled_goal=4),
        buffer_size=1_000_000, batch_size=a.batch_size, gradient_steps=a.gradient_steps, learning_starts=1000, gamma=0.95, learning_rate=1e-3, tau=0.05,
        policy_kwargs=dict(net_arch=[512, 512, 512], n_critics=2),
        seed=a.seed, verbose=1,
    )
    # evaluation seeds far from the data-collection seeds used later
    cb = CheckpointEval(a.out, a.ckpt_every, a.eval_episodes, eval_seed=10_000_000)
    model.learn(total_timesteps=a.steps, callback=cb, log_interval=50)
    model.save(os.path.join(a.out, "tqc_final.zip"))


if __name__ == "__main__":
    main()
