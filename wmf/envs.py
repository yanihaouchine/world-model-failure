"""Environment helpers for FetchPickAndPlace."""
import gymnasium as gym
import gymnasium_robotics  # noqa: F401  (registers the Fetch envs)
import numpy as np

gym.register_envs(gymnasium_robotics)

ENV_ID = "FetchPickAndPlace-v4"
EPISODE_LEN = 50
OBS_DIM = 25 + 3  # robot/object state + desired goal
ACT_DIM = 4


def make_env(render_mode=None, **kwargs):
    return gym.make(ENV_ID, render_mode=render_mode, **kwargs)


def flat_obs(obs: dict) -> np.ndarray:
    """State vector used by the world model and the classifiers: state (25) + goal (3)."""
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)
