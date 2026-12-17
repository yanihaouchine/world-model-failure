"""Direct failure classifiers on observations (baselines).

(a) MLP on (o_t, t/50)       (b) GRU on o_0..o_t
Target: does the episode end in failure. Scores are produced for every
t = 0..50 on the test episodes and the AUROC is computed per step.
--shuffle trains on shuffled episode labels (sanity check, AUROC should be ~0.5).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wmf.data import Normalizer, load, split, to_t
from wmf.metrics import auroc_per_step, write_rows


class MLP(nn.Module):
    def __init__(self, d_in, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in + 1, h), nn.LayerNorm(h), nn.SiLU(),
                                 nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, obs):  # obs [B, T, D] -> logits [B, T]
        B, T, _ = obs.shape
        tt = torch.arange(T, device=obs.device).float().div(50).view(1, T, 1).expand(B, T, 1)
        return self.net(torch.cat([obs, tt], -1)).squeeze(-1)


class GRUClf(nn.Module):
    def __init__(self, d_in, h=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU())
        self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, 1)

    def forward(self, obs):
        y, _ = self.gru(self.inp(obs))
        return self.out(y).squeeze(-1)


def train(model, X, y, Xv, yv, device, epochs=60, bs=128, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    X, y, Xv, yv = to_t(X, device), to_t(y, device), to_t(Xv, device), to_t(yv, device)
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            logits = model(X[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y[idx, None].expand_as(logits))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = model(Xv)
            vl = F.binary_cross_entropy_with_logits(lv, yv[:, None].expand_as(lv)).item()
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = os.path.splitext(os.path.basename(a.data))[0]
    d = load(a.data)
    tr, va, te = split(d, 0), split(d, 1), split(d, 2)
    norm = Normalizer(tr["obs"])
    ytr, yva, yte = 1.0 - tr["success"], 1.0 - va["success"], (1 - te["success"]).astype(int)
    if a.shuffle:
        ytr = np.random.default_rng(a.seed).permutation(ytr)
    rows = []
    os.makedirs("runs/scores", exist_ok=True)
    for mname, model in [("mlp", MLP(28)), ("gru", GRUClf(28))]:
        model.to(device)
        vl = train(model, norm(tr["obs"]), ytr, norm(va["obs"]), yva, device)
        with torch.no_grad():
            s = torch.sigmoid(model(to_t(norm(te["obs"]), device))).cpu().numpy()
        tag = mname + ("_shuffled" if a.shuffle else "")
        np.save(f"runs/scores/{name}_{tag}.npy", s)
        au, lo, hi = auroc_per_step(s, yte)
        write_rows(rows, tag, au, lo, hi)
        print(f"{tag}: val BCE {vl:.3f} | AUROC t=0 {au[0]:.3f}  t=10 {au[10]:.3f}  t=25 {au[25]:.3f}  t=40 {au[40]:.3f}  t=50 {au[50]:.3f}", flush=True)
    os.makedirs("results", exist_ok=True)
    out = f"results/auroc_{name}_classifiers{'_shuffled' if a.shuffle else ''}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
