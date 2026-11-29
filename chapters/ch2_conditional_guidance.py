

from __future__ import annotations

import argparse
import math
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# reuse Chapter 1's helpers (this works because the script's folder is on the import path)
from ch1_flow_matching_2d import FIG_DIR, precision_coverage

CLASS_NAMES = ["upper moon (c=0)", "lower moon (c=1)"]


# ----------------------------------------------------------------------------- data
def make_labeled_moons(n: int, noise: float = 0.18, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two moons with labels 0 (upper) and 1 (lower). Noisier than Chapter 1, so the tips overlap."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    a = rng.uniform(0, np.pi, n1)
    b = rng.uniform(0, np.pi, n - n1)
    upper = np.stack([np.cos(a), np.sin(a)], axis=1)
    lower = np.stack([1 - np.cos(b), 0.5 - np.sin(b)], axis=1)
    x = np.concatenate([upper, lower]) + rng.normal(0, noise, (n, 2))
    y = np.concatenate([np.zeros(n1), np.ones(n - n1)]).astype(np.int64)
    perm = rng.permutation(n)
    x = ((x[perm] - np.array([0.5, 0.25])) * 1.5).astype(np.float32)
    return x, y[perm]


# ----------------------------------------------------------------------------- model
class CondVelocityMLP(nn.Module):
    """v(x, t, c): the Chapter 1 network plus an embedding of the label c.

    Labels 0 and 1 are the moons; label 2 means "no label" (used for guidance).
    """

    def __init__(self, num_classes: int = 2, hidden: int = 128, num_freqs: int = 8, emb_dim: int = 16):
        super().__init__()
        self.null = num_classes
        self.register_buffer("k", torch.arange(1, num_freqs + 1).float())
        self.label_emb = nn.Embedding(num_classes + 1, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(3 + 2 * num_freqs + emb_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        angles = math.pi * t * self.k     # pi, not 2 pi: see Chapter 1
        feats = torch.cat([x, t, angles.sin(), angles.cos(), self.label_emb(c)], dim=1)
        return self.net(feats)


# ----------------------------------------------------------------------------- training
def train(model, x, y, steps: int, batch: int, lr: float, p_uncond: float) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        x1, c = x[idx], y[idx].clone()
        c[torch.rand(batch) < p_uncond] = model.null        # hide the label 20% of the time
        x0 = torch.randn_like(x1)
        t = torch.rand(batch, 1)
        xt = (1 - t) * x0 + t * x1
        loss = (model(xt, t, c) - (x1 - x0)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 2000 == 0:
            print(f"  step {step + 1:5d}  loss {np.mean(losses[-200:]):.4f}")
    return losses


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def guided_velocity(model, x, t, c, w: float) -> torch.Tensor:
    null = torch.full_like(c, model.null)
    if w == 0:
        return model(x, t, null)
    if w == 1:
        return model(x, t, c)
    v_null, v_cond = model(x, t, null), model(x, t, c)
    return v_null + w * (v_cond - v_null)


@torch.no_grad()
def sample(model, x0, label: int, w: float, steps: int = 100) -> torch.Tensor:
    c = torch.full((len(x0),), label, dtype=torch.long)
    h, x = 1.0 / steps, x0
    for n in range(steps):
        t = torch.full((len(x), 1), n * h)
        x = x + h * guided_velocity(model, x, t, c, w)
    return x


def accuracy(points: np.ndarray, data: np.ndarray, labels: np.ndarray, wanted: int) -> float:
    """Share of points whose nearest data point carries the wanted label."""
    d = torch.cdist(torch.from_numpy(points), torch.from_numpy(data))
    nearest = d.argmin(dim=1).numpy()
    return float((labels[nearest] == wanted).mean())


# ----------------------------------------------------------------------------- plots
def plot_samples(samples: dict, data, labels, ws_show, out) -> None:
    fig, ax = plt.subplots(2, len(ws_show), figsize=(3.6 * len(ws_show), 7.0))
    for row, label in enumerate([0, 1]):
        for col, w in enumerate(ws_show):
            a = ax[row, col]
            a.scatter(data[:, 0], data[:, 1], s=1, c="#e5e5e5")
            mine = data[labels == label]
            a.scatter(mine[:, 0], mine[:, 1], s=1, c="#c9d6ea")
            g = samples[(label, w)]
            a.scatter(g[:, 0], g[:, 1], s=2, c="#e07b39")
            title = {0: "w = 0 (label ignored)", 1: "w = 1 (conditional)"}.get(w, f"w = {w} (guided)")
            a.set_title(title if row == 0 else "", fontsize=10)
            if col == 0:
                a.set_ylabel(CLASS_NAMES[label], fontsize=10)
            a.set_xlim(-3.2, 3.2)
            a.set_ylim(-2.6, 2.6)
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("generated (orange) for the requested moon (blue); other moon in grey", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_guidance(ws, acc, prec, cov, ref_acc, ref_prec, ref_cov, out) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ws, np.array(acc) * 100, "o-", c="#2f5d9e", label="generated")
    ax[0].axhline(ref_acc * 100, ls="--", c="#888888", label="fresh real data")
    ax[0].set_xlabel("guidance strength w")
    ax[0].set_ylabel("accuracy (%)")
    ax[0].set_title("does it generate the requested moon?")
    ax[1].plot(ws, prec, "o-", c="#e07b39", label="precision: generated -> moon")
    ax[1].plot(ws, cov, "s-", c="#8e44ad", label="coverage: moon -> generated")
    ax[1].axhline(ref_prec, ls="--", c="#e07b39", lw=0.8, alpha=0.7, label="fresh real data (precision)")
    ax[1].axhline(ref_cov, ls=":", c="#8e44ad", lw=0.8, alpha=0.7, label="fresh real data (coverage)")
    ax[1].set_xlabel("guidance strength w")
    ax[1].set_ylabel("mean nearest-neighbour distance")
    ax[1].set_title("quality and variety vs w (lower = better)")
    for a in ax:
        a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p-uncond", type=float, default=0.2)
    ap.add_argument("--n-gen", type=int, default=1000, help="points per class and w")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    FIG_DIR.mkdir(exist_ok=True)
    x_np, y_np = make_labeled_moons(20_000, seed=args.seed)
    x, y = torch.from_numpy(x_np), torch.from_numpy(y_np)

    model = CondVelocityMLP()
    print(f"training ({sum(p.numel() for p in model.parameters()):,} parameters) ...")
    t0 = time.time()
    train(model, x, y, args.steps, args.batch, args.lr, args.p_uncond)
    print(f"  done in {time.time() - t0:.1f}s")

    data, labels = x_np[:4000], y_np[:4000]                    # reference points with labels
    fresh_x, fresh_y = make_labeled_moons(2000, seed=args.seed + 1)

    ws = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    x0 = torch.randn(args.n_gen, 2)                           # same noise for every setting
    samples, acc, prec, cov = {}, [], [], []
    print(f"\n{'class':>6} {'w':>5} {'accuracy':>9} {'precision':>10} {'coverage':>9}")
    for w in ws:
        a_w, p_w, c_w = [], [], []
        for label in (0, 1):
            g = sample(model, x0, label, w).numpy()
            samples[(label, w)] = g
            moon = data[labels == label]
            a = accuracy(g, data, labels, label)
            p, c = precision_coverage(g, moon)
            print(f"{label:>6} {w:>5} {a * 100:>8.1f}% {p:>10.3f} {c:>9.3f}")
            a_w.append(a)
            p_w.append(p)
            c_w.append(c)
        acc.append(np.mean(a_w))
        prec.append(np.mean(p_w))
        cov.append(np.mean(c_w))

    # reference: fresh real points of each moon, scored the same way
    ref_acc = np.mean([accuracy(fresh_x[fresh_y == k], data, labels, k) for k in (0, 1)])
    ref_pc = [precision_coverage(fresh_x[fresh_y == k], data[labels == k]) for k in (0, 1)]
    ref_prec, ref_cov = np.mean([p for p, _ in ref_pc]), np.mean([c for _, c in ref_pc])
    print(f"\nfresh real data: accuracy {ref_acc * 100:.1f}%, precision {ref_prec:.3f}, coverage {ref_cov:.3f}"
          "   <- reference (accuracy < 100% because the tips overlap)")

    plot_samples(samples, data, labels, [0, 1, 2, 6], FIG_DIR / "ch2_samples.png")
    plot_guidance(ws, acc, prec, cov, ref_acc, ref_prec, ref_cov, FIG_DIR / "ch2_guidance.png")
    print(f"\nsaved figures to {FIG_DIR}/ch2_*.png")


if __name__ == "__main__":
    main()