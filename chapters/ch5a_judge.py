

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from ch1_flow_matching_2d import FIG_DIR
from ch4b_crystal_flow import MessageLayer, mlp, periodic_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "perov_5"


# ----------------------------------------------------------------------------- model
class Judge(nn.Module):
    """Crystal -> heat_ref (standardised). The Chapter 4 network without time, with one output per crystal."""

    def __init__(self, hidden: int = 128, layers: int = 3, space_freqs: int = 8):
        super().__init__()
        self.register_buffer("kx", torch.arange(1, space_freqs + 1).float())
        self.element = nn.Embedding(101, hidden)
        self.layers = nn.ModuleList(MessageLayer(hidden, 6 * space_freqs + 1) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        self.head = mlp(hidden, hidden, 1)

    def forward(self, f: torch.Tensor, ell: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, N, _ = f.shape
        h = self.element(z)
        d = f[:, None, :, :] - f[:, :, None, :]                     # slide-invariant differences
        edges = torch.cat([periodic_features(d, self.kx), ell[:, None, None, :].expand(B, N, N, 1)], dim=-1)
        for layer in self.layers:
            h = layer(h, edges)
        return self.head(self.norm(h).mean(dim=1))                  # (B, 1): one number per crystal


# ----------------------------------------------------------------------------- helpers
def prepare(d: dict, a_stats: tuple, y_stats: tuple, device) -> dict:
    """Standardise log a and heat_ref with TRAINING statistics; move to the device."""
    (am, asd), (ym, ysd) = a_stats, y_stats
    return {
        "frac": d["frac"].to(device),
        "z": d["z"].to(device),
        "ell": ((d["a"].log() - am) / asd)[:, None].to(device),
        "y": ((d["y"] - ym) / ysd)[:, None].to(device),
    }


@torch.no_grad()
def predict(model, d: dict, batch: int = 2048) -> torch.Tensor:
    model.eval()
    out = [model(d["frac"][i:i + batch], d["ell"][i:i + batch], d["z"][i:i + batch])
           for i in range(0, len(d["z"]), batch)]
    return torch.cat(out)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)   # different seed from the generator
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIG_DIR.mkdir(exist_ok=True)

    raw = {s: torch.load(DATA / f"ch4_{s}.pt") for s in ("train", "val", "test")}
    log_a = raw["train"]["a"].log()
    a_stats = (log_a.mean().item(), log_a.std().item())
    y_stats = (raw["train"]["y"].mean().item(), raw["train"]["y"].std().item())
    data = {s: prepare(d, a_stats, y_stats, device) for s, d in raw.items()}
    ysd = y_stats[1]

    model = Judge().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = len(data["train"]["z"])
    spe = n // args.batch
    total = args.epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    print(f"training the judge on {device}: {sum(p.numel() for p in model.parameters()):,} parameters")

    history, best, best_state, t0 = [], math.inf, None, time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        losses = []
        for b in range(spe):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            tr = data["train"]
            loss = (model(tr["frac"][idx], tr["ell"][idx], tr["z"][idx]) - tr["y"][idx]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        if (epoch + 1) % 5 == 0:
            val_mae = (predict(model, data["val"]) - data["val"]["y"]).abs().mean().item() * ysd
            train_mae = math.sqrt(np.mean(losses)) * ysd    # RMS on the train batches, in heat_ref units
            history.append((epoch + 1, train_mae, val_mae))
            flag = ""
            if val_mae < best:
                best, best_state, flag = val_mae, copy.deepcopy(model.state_dict()), " *"
            print(f"  epoch {epoch + 1:4d}  val MAE {val_mae:.4f}{flag}  ({time.time() - t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    (ROOT / "runs").mkdir(exist_ok=True)
    torch.save({"model": best_state, "log_a_stats": a_stats, "y_stats": y_stats}, ROOT / "runs" / "ch5_judge.pt")

    # ---------------- how good is the judge on crystals it has never seen?
    pred = predict(model, data["test"])[:, 0].cpu().numpy() * ysd + y_stats[0]
    true = raw["test"]["y"].numpy()
    mae = np.abs(pred - true).mean()
    base = np.abs(true - y_stats[0]).mean()
    print(f"\ntest MAE {mae:.4f}   |   always guessing the training mean: {base:.4f}   |   "
          f"spread of heat_ref (std): {true.std():.4f}")
    print(f"share of test crystals predicted within +-0.25 (the hit window in 5b): "
          f"{(np.abs(pred - true) < 0.25).mean() * 100:.1f}%")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep, tr_m, va_m = zip(*history)
    ax[0].plot(ep, va_m, "o-", c="#2f5d9e", ms=3, label="validation MAE")
    ax[0].axhline(base, ls="--", c="#888888", label="always guess the mean")
    ax[0].axhline(0.25, ls=":", c="#e07b39", label="hit window in 5b (0.25)")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("MAE (heat_ref units)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("judge accuracy during training")
    ax[1].scatter(true, pred, s=3, alpha=0.4, c="#e07b39")
    lo, hi = true.min(), true.max()
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[1].set_xlabel("true heat_ref")
    ax[1].set_ylabel("judge prediction")
    ax[1].set_title(f"test crystals (MAE {mae:.3f})")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch5a_judge.png", dpi=140, bbox_inches="tight")
    print(f"\nsaved runs/ch5_judge.pt and {FIG_DIR}/ch5a_judge.png")


if __name__ == "__main__":
    main()