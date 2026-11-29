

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

from ch1_flow_matching_2d import FIG_DIR


# ----------------------------------------------------------------------------- torus helpers
def wrap(d: torch.Tensor) -> torch.Tensor:
    """Shortest signed step on the torus, in [-0.5, 0.5):  w(d) = d - floor(d + 1/2)."""
    return d - torch.floor(d + 0.5)


def torus_cdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise distances measured the short way, through the walls."""
    return wrap(a[:, None, :] - b[None, :, :]).norm(dim=-1)


def precision_coverage_torus(gen: np.ndarray, data: np.ndarray) -> tuple[float, float]:
    d = torus_cdist(torch.from_numpy(gen), torch.from_numpy(data))
    return d.min(dim=1).values.mean().item(), d.min(dim=0).values.mean().item()


# ----------------------------------------------------------------------------- data
def make_torus_data(n: int, seed: int = 0) -> np.ndarray:
    """A wavy stripe wrapping diagonally around the torus + a blob sitting on the left/right wall."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    u = rng.uniform(0, 1, n1)
    stripe = np.stack([u, u + 0.6 + 0.08 * np.sin(4 * np.pi * u)], axis=1)
    stripe += rng.normal(0, 0.015, stripe.shape)
    blob = rng.normal([0.97, 0.3], 0.06, (n - n1, 2))
    x = np.concatenate([stripe, blob]) % 1.0
    return x[rng.permutation(n)].astype(np.float32)


# ----------------------------------------------------------------------------- model
class FlowMLP(nn.Module):
    """Same network for both models; only the position input differs."""

    def __init__(self, periodic: bool, hidden: int = 128, time_freqs: int = 8, space_freqs: int = 4):
        super().__init__()
        self.periodic = periodic
        self.register_buffer("kt", torch.arange(1, time_freqs + 1).float())
        self.register_buffer("kx", torch.arange(1, space_freqs + 1).float())
        in_x = 4 * space_freqs if periodic else 2   # 2 coords x (sin, cos) x K   or   raw (x, y)
        self.net = nn.Sequential(
            nn.Linear(in_x + 1 + 2 * time_freqs, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def encode_x(self, x: torch.Tensor) -> torch.Tensor:
        if not self.periodic:
            return x
        ang = 2 * math.pi * x[:, :, None] * self.kx          # period 1: x and x + 1 look the same
        return torch.cat([ang.sin(), ang.cos()], dim=2).flatten(1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ang_t = math.pi * t * self.kt                        # time: must NOT be periodic
        return self.net(torch.cat([self.encode_x(x), t, ang_t.sin(), ang_t.cos()], dim=1))


# ----------------------------------------------------------------------------- training
def train(model, data: torch.Tensor, steps: int, batch: int, lr: float) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        x1 = data[torch.randint(len(data), (batch,))]
        x0 = torch.rand_like(x1)                      # uniform noise over the box
        t = torch.rand(batch, 1)
        if model.periodic:
            step = wrap(x1 - x0)                      # shortest step, through the wall if needed
            xt = (x0 + t * step) % 1.0
        else:
            step = x1 - x0                            # naive: ignores the wrap-around
            xt = (1 - t) * x0 + t * x1
        loss = (model(xt, t) - step).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def sample(model, x0: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the path (steps + 1, N, 2), already in [0, 1), and each point's travelled distance."""
    h, x = 1.0 / steps, x0.clone()
    path, travelled = [x0.clone()], torch.zeros(len(x0))
    for n in range(steps):
        v = model(x, torch.full((len(x), 1), n * h))
        travelled += (h * v).norm(dim=1)
        x = x + h * v
        if model.periodic:
            x = x % 1.0                               # torus: back into the box after every step
        path.append(x % 1.0)                          # naive: only wrapped for display/measuring
    return torch.stack(path), travelled


# ----------------------------------------------------------------------------- plots
def draw_paths(ax, path: np.ndarray, n: int = 150) -> None:
    """Draw paths in the box; break a line where it jumps through a wall (jump > 0.5)."""
    for i in range(min(n, path.shape[1])):
        p = path[:, i, :].copy()
        jump = np.abs(np.diff(p, axis=0)).max(axis=1) > 0.5
        xs, ys = list(p[:1, 0]), list(p[:1, 1])
        for k in range(1, len(p)):
            if jump[k - 1]:
                xs.append(np.nan)
                ys.append(np.nan)
            xs.append(p[k, 0])
            ys.append(p[k, 1])
        ax.plot(xs, ys, lw=0.5, alpha=0.6, c="#e07b39")
    ax.scatter(path[0, :n, 0], path[0, :n, 1], s=4, c="#888888")
    ax.scatter(path[-1, :n, 0], path[-1, :n, 1], s=4, c="#2f5d9e")


def plot_paths(results: dict, data: np.ndarray, out) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6))
    for row, name in enumerate(["naive", "torus"]):
        path, travelled = results[name]["path"], results[name]["travelled"]
        draw_paths(ax[row, 0], path)
        ax[row, 0].set_title(f"{name}: paths of 150 points (grey start, blue end)", fontsize=10)
        ax[row, 1].scatter(data[:, 0], data[:, 1], s=1, c="#c9d6ea", label="data")
        ax[row, 1].scatter(path[-1, :, 0], path[-1, :, 1], s=2, c="#e07b39", label="generated")
        ax[row, 1].legend(loc="upper left", fontsize=7, frameon=False, markerscale=4)
        ax[row, 1].set_title(f"{name}: generated vs data", fontsize=10)
        for a in ax[row, :2]:
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
            a.set_aspect("equal")
        ax[row, 2].hist(travelled, bins=40, range=(0, 1.2), color="#2f5d9e" if row else "#e07b39")
        ax[row, 2].axvline(np.mean(travelled), c="k", lw=1, ls="--")
        ax[row, 2].set_title(f"{name}: distance travelled (mean {np.mean(travelled):.2f})", fontsize=10)
        ax[row, 2].set_xlabel("distance (box lengths)")
        ax[row, 2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_steps(steps_list, curves: dict, ref, out) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = {"naive": "#e07b39", "torus": "#2f5d9e"}
    for j, label in enumerate(["precision: generated -> data", "coverage: data -> generated"]):
        for name, pc in curves.items():
            ax[j].plot(steps_list, [v[j] for v in pc], "o-", c=colors[name], label=name)
        ax[j].axhline(ref[j], ls="--", c="#888888", lw=0.8, label="fresh real data")
        ax[j].set_xscale("log")
        ax[j].set_xlabel("number of Euler steps")
        ax[j].set_ylabel("torus nearest-neighbour distance")
        ax[j].set_title(label + " (lower = better)", fontsize=10)
        ax[j].legend(frameon=False, fontsize=8)
        ax[j].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-gen", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    FIG_DIR.mkdir(exist_ok=True)
    data = torch.from_numpy(make_torus_data(20_000, seed=args.seed))
    shown = data[: args.n_gen].numpy()
    fresh = make_torus_data(args.n_gen, seed=args.seed + 1)
    ref = precision_coverage_torus(fresh, shown)

    torch.manual_seed(args.seed)
    x0 = torch.rand(args.n_gen, 2)                    # same starting noise for both models
    steps_list = [2, 5, 10, 20, 50, 100]
    results, curves = {}, {}
    for name in ["naive", "torus"]:
        torch.manual_seed(args.seed)                  # same initial weights and batches
        model = FlowMLP(periodic=(name == "torus"))
        t0 = time.time()
        losses = train(model, data, args.steps, args.batch, args.lr)
        path, travelled = sample(model, x0, 100)
        results[name] = {"path": path.numpy(), "travelled": travelled.numpy()}
        curves[name] = [precision_coverage_torus(sample(model, x0, s)[0][-1].numpy(), shown)
                        for s in steps_list]
        p, c = curves[name][-1]
        print(f"{name:6s} trained in {time.time() - t0:4.1f}s | final loss {np.mean(losses[-200:]):.4f} | "
              f"precision {p:.3f}  coverage {c:.3f} | mean distance travelled {travelled.mean():.3f}")

    print(f"fresh real data: precision {ref[0]:.3f}  coverage {ref[1]:.3f}   <- best possible")
    print("\nprecision / coverage vs Euler steps:")
    print(f"  {'steps':>5}   {'naive':>13}   {'torus':>13}")
    for i, s in enumerate(steps_list):
        (pn, cn), (pt, ct) = curves["naive"][i], curves["torus"][i]
        print(f"  {s:>5}   {pn:.3f} / {cn:.3f}   {pt:.3f} / {ct:.3f}")

    plot_paths(results, shown, FIG_DIR / "ch3_paths.png")
    plot_steps(steps_list, curves, ref, FIG_DIR / "ch3_steps.png")
    print(f"\nsaved figures to {FIG_DIR}/ch3_*.png")


if __name__ == "__main__":
    main()