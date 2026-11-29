

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


# ----------------------------------------------------------------------------- data
def make_moons(n: int, noise: float = 0.06, seed: int = 0) -> np.ndarray:
    """Two interleaving half circles, centred at the origin and scaled to about [-2, 2]."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    a = rng.uniform(0, np.pi, n1)
    b = rng.uniform(0, np.pi, n - n1)
    upper = np.stack([np.cos(a), np.sin(a)], axis=1)
    lower = np.stack([1 - np.cos(b), 0.5 - np.sin(b)], axis=1)
    x = np.concatenate([upper, lower]) + rng.normal(0, noise, (n, 2))
    x = x[rng.permutation(n)]  # shuffle: otherwise the first half is all upper moon
    return ((x - np.array([0.5, 0.25])) * 1.5).astype(np.float32)


# ----------------------------------------------------------------------------- model
class VelocityMLP(nn.Module):
    """v(x, t): input = point (2) + time features (1 + 2K), output = velocity (2).

    Time features: t itself, sin(pi k t) and cos(pi k t) for k = 1..K.
    Careful: sin/cos(2 pi k t) would repeat with period 1, making t = 0 (noise) and
    t = 1 (data) look identical to the network. With pi k t they do not repeat on [0, 1].
    """

    def __init__(self, hidden: int = 128, num_freqs: int = 8):
        super().__init__()
        self.register_buffer("k", torch.arange(1, num_freqs + 1).float())
        self.net = nn.Sequential(
            nn.Linear(3 + 2 * num_freqs, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # sin/cos of t at several frequencies: smooth time features the MLP can use easily
        angles = math.pi * t * self.k                # (B, K); NOT 2*pi, see the docstring
        feats = torch.cat([x, t, angles.sin(), angles.cos()], dim=1)
        return self.net(feats)


# ----------------------------------------------------------------------------- training
def train(model, data: torch.Tensor, steps: int, batch: int, lr: float) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        x1 = data[torch.randint(len(data), (batch,))]   # data points
        x0 = torch.randn_like(x1)                        # noise points
        t = torch.rand(batch, 1)                         # one time per pair
        xt = (1 - t) * x0 + t * x1                       # point on the straight path
        target = x1 - x0                                 # its velocity
        loss = (model(xt, t) - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 1000 == 0:
            print(f"  step {step + 1:5d}  loss {np.mean(losses[-200:]):.4f}")
    return losses


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, x0: torch.Tensor, steps: int) -> torch.Tensor:
    """Euler integration from t = 0 to 1. Returns the whole path, shape (steps + 1, N, 2)."""
    h = 1.0 / steps
    x, path = x0, [x0]
    for n in range(steps):
        t = torch.full((len(x), 1), n * h)
        x = x + h * model(x, t)
        path.append(x)
    return torch.stack(path)


def nearest_distance(points: np.ndarray, reference: np.ndarray) -> float:
    """Average distance from each point to its nearest reference point."""
    d = torch.cdist(torch.from_numpy(points), torch.from_numpy(reference))
    return d.min(dim=1).values.mean().item()


def precision_coverage(generated: np.ndarray, data: np.ndarray) -> tuple[float, float]:
    """Two directions, both lower = better:
    precision: generated -> nearest data point  (are generated points ON the data?)
    coverage:  data -> nearest generated point  (is ALL of the data reproduced?)
    Precision alone would reward a model that puts every point on one small piece of one moon.
    """
    return nearest_distance(generated, data), nearest_distance(data, generated)


# ----------------------------------------------------------------------------- plots
def plot_flow(data, noise, path, out: Path) -> None:
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    lim = (-3.2, 3.2)
    ax[0].scatter(data[:, 0], data[:, 1], s=2, c="#2f5d9e")
    ax[0].set_title("data x1 (two moons)")
    ax[1].scatter(noise[:, 0], noise[:, 1], s=2, c="#888888")
    ax[1].set_title("noise x0 ~ N(0, I)")
    idx = np.arange(min(300, path.shape[1]))
    for i in idx:
        ax[2].plot(path[:, i, 0], path[:, i, 1], lw=0.5, alpha=0.5, c="#e07b39")
    ax[2].scatter(path[0, idx, 0], path[0, idx, 1], s=4, c="#888888", label="start (t = 0)")
    ax[2].scatter(path[-1, idx, 0], path[-1, idx, 1], s=4, c="#2f5d9e", label="end (t = 1)")
    ax[2].legend(loc="lower right", fontsize=7, frameon=False)
    ax[2].set_title("paths of 300 points")
    ax[3].scatter(data[:, 0], data[:, 1], s=2, c="#c9d6ea", label="data")
    ax[3].scatter(path[-1, :, 0], path[-1, :, 1], s=2, c="#e07b39", label="generated")
    ax[3].legend(loc="lower right", fontsize=7, frameon=False, markerscale=4)
    ax[3].set_title("generated vs data")
    for a in ax:
        a.set_xlim(*lim)
        a.set_ylim(*lim)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_velocity_field(model, data, out: Path, times=(0.0, 0.5, 0.9)) -> None:
    g = np.linspace(-3, 3, 21, dtype=np.float32)
    gx, gy = np.meshgrid(g, g)
    grid = torch.from_numpy(np.stack([gx.ravel(), gy.ravel()], axis=1))
    fig, ax = plt.subplots(1, len(times), figsize=(4.4 * len(times), 4.2))
    for a, t in zip(ax, times):
        with torch.no_grad():
            v = model(grid, torch.full((len(grid), 1), t)).numpy()
        a.scatter(data[:, 0], data[:, 1], s=1, c="#c9d6ea")
        a.quiver(grid[:, 0], grid[:, 1], v[:, 0], v[:, 1], color="#e07b39", angles="xy",
                 scale_units="xy", scale=6, width=0.004)
        a.set_title(f"learned velocity at t = {t}")
        a.set_xlim(-3.2, 3.2)
        a.set_ylim(-3.2, 3.2)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_training(losses, steps_list, precision, coverage, ref_precision, ref_coverage, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    smooth = np.convolve(losses, np.ones(100) / 100, mode="valid")
    ax[0].plot(losses, c="#c9d6ea", lw=0.5, label="per step")
    ax[0].plot(np.arange(len(smooth)) + 99, smooth, c="#2f5d9e", lw=1.5, label="moving average")
    ax[0].set_xlabel("training step")
    ax[0].set_ylabel("loss")
    ax[0].set_title("training loss (never reaches 0: see Q1)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(steps_list, precision, "o-", c="#e07b39", label="precision: generated -> data")
    ax[1].plot(steps_list, coverage, "s-", c="#8e44ad", label="coverage: data -> generated")
    ax[1].axhline(ref_precision, ls="--", c="#e07b39", lw=0.8, alpha=0.7, label="fresh real data (precision)")
    ax[1].axhline(ref_coverage, ls=":", c="#8e44ad", lw=0.8, alpha=0.7, label="fresh real data (coverage)")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("number of Euler steps")
    ax[1].set_ylabel("mean nearest-neighbour distance")
    ax[1].set_title("quality vs sampling steps (1 step: see Q2)")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000, help="training steps")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-gen", type=int, default=2000)
    ap.add_argument("--euler-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    FIG_DIR.mkdir(exist_ok=True)

    data = torch.from_numpy(make_moons(20_000, seed=args.seed))
    model = VelocityMLP()
    print(f"training ({sum(p.numel() for p in model.parameters()):,} parameters) ...")
    t0 = time.time()
    losses = train(model, data, args.steps, args.batch, args.lr)
    print(f"  done in {time.time() - t0:.1f}s")

    x0 = torch.randn(args.n_gen, 2)
    path = sample(model, x0, args.euler_steps).numpy()

    shown = data[: args.n_gen].numpy()                          # shuffled: covers both moons
    ref_data = make_moons(args.n_gen, seed=args.seed + 1)       # fresh real points, for reference
    rows = {"noise": x0.numpy(), "generated": path[-1], "real data": ref_data}
    print("\nnearest-neighbour distances (lower = better):")
    print(f"  {'':10s} {'precision':>10s} {'coverage':>10s}")
    for name, pts in rows.items():
        p, c = precision_coverage(pts, shown)
        note = "   <- best possible, for reference" if name == "real data" else ""
        print(f"  {name:10s} {p:10.3f} {c:10.3f}{note}")
    ref_p, ref_c = precision_coverage(ref_data, shown)

    steps_list = [1, 2, 5, 10, 20, 50, 100]
    pc = [precision_coverage(sample(model, x0, s)[-1].numpy(), shown) for s in steps_list]
    precision, coverage = [p for p, _ in pc], [c for _, c in pc]
    print("\nprecision / coverage vs Euler steps:")
    for s, p, c in zip(steps_list, precision, coverage):
        print(f"  {s:4d} steps   {p:.3f} / {c:.3f}")

    plot_flow(shown, x0.numpy(), path, FIG_DIR / "ch1_flow.png")
    plot_velocity_field(model, shown, FIG_DIR / "ch1_velocity_field.png")
    plot_training(losses, steps_list, precision, coverage, ref_p, ref_c, FIG_DIR / "ch1_training.png")
    print(f"\nsaved figures to {FIG_DIR}/ch1_*.png")


if __name__ == "__main__":
    main()