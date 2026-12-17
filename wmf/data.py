"""Loading rollouts, splits and normalisation."""
import numpy as np
import torch


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def split(d, k):
    m = d["split"] == k
    return {key: (v[m] if v.shape[:1] == m.shape else v) for key, v in d.items()}


class Normalizer:
    """Per-feature standardisation fitted on the training observations."""

    def __init__(self, obs_train):
        x = obs_train.reshape(-1, obs_train.shape[-1])
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6

    def __call__(self, x):
        return (x - self.mean) / self.std

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}


def to_t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
