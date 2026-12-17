"""Record rollouts of the chosen policy, labelled success / failure.

Saves data/<name>.npz with
  obs      [N, 51, 28]  observations o_0..o_50 (state 25 + goal 3)
  actions  [N, 50, 4]   a_t taken at o_t
  succ_t   [N, 50]      info["is_success"] after step t (i.e. read from o_{t+1})
  success  [N]          final label (success at the last step)
  seeds    [N]          env reset seed (unique per episode)
  split    [N]          0 = train, 1 = val, 2 = test (70/15/15, by episode)
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wmf.envs import EPISODE_LEN, flat_obs, make_env


def worker(args):
    policy, ckpt, seeds, wid, noise, pos_noise = args
    import torch
    torch.set_num_threads(1)
    env = make_env()
    if policy == "tqc":
        from sb3_contrib import TQC
        model = TQC.load(ckpt, device="cpu")
        act = lambda o: model.predict(o, deterministic=True)[0]
        reset = lambda: None
    else:
        from wmf.scripted import ScriptedPolicy
        pol = ScriptedPolicy(action_noise=noise, pos_noise=pos_noise, seed=1000 + wid)
        act, reset = pol, pol.reset
    out = []
    for s in seeds:
        o, _ = env.reset(seed=int(s))
        reset()
        obs, acts, succ = [flat_obs(o)], [], []
        for _ in range(EPISODE_LEN):
            a = act(o)
            o, _, _, _, info = env.step(a)
            obs.append(flat_obs(o)); acts.append(np.asarray(a, np.float32)); succ.append(float(info["is_success"]))
        out.append((np.stack(obs), np.stack(acts), np.array(succ, np.float32)))
    env.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["tqc", "scripted"], required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--noise", type=float, default=0.3)
    p.add_argument("--pos-noise", type=float, default=0.01)
    p.add_argument("--name", required=True)
    a = p.parse_args()

    seeds = np.arange(a.seed_base, a.seed_base + a.episodes)
    chunks = np.array_split(seeds, a.workers)
    with Pool(a.workers) as pool:
        res = pool.map(worker, [(a.policy, a.ckpt, c, i, a.noise, a.pos_noise) for i, c in enumerate(chunks)])
    eps = [e for r in res for e in r]
    obs = np.stack([e[0] for e in eps]); acts = np.stack([e[1] for e in eps]); succ = np.stack([e[2] for e in eps])
    success = succ[:, -1].astype(np.int8)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(seeds))
    split = np.zeros(len(seeds), np.int8)
    n_tr, n_va = int(0.7 * len(seeds)), int(0.15 * len(seeds))
    split[perm[n_tr:n_tr + n_va]] = 1
    split[perm[n_tr + n_va:]] = 2
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(f"data/{a.name}.npz", obs=obs, actions=acts, succ_t=succ, success=success, seeds=seeds, split=split)

    stats = {"name": a.name, "policy": a.policy, "ckpt": a.ckpt, "episodes": int(len(seeds)),
             "success_rate": float(success.mean())}
    if a.policy == "scripted":
        stats.update(noise=a.noise, pos_noise=a.pos_noise)
    for k, nm in enumerate(["train", "val", "test"]):
        m = split == k
        stats[nm] = {"episodes": int(m.sum()), "success": int(success[m].sum()), "failure": int((1 - success[m]).sum())}
    # failures that were successful at some point (cube reached the goal, then lost)
    stats["failures_touched_goal"] = int(((succ.max(1) > 0) & (success == 0)).sum())
    # first step at which the episode is (and stays) successful, for successful episodes
    first = [int(np.argmax(np.cumprod(s[::-1])[::-1] > 0)) + 1 for s in succ[success == 1]]
    stats["success_first_step_median"] = float(np.median(first)) if first else None
    os.makedirs("results", exist_ok=True)
    with open(f"results/data_stats_{a.name}.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
