"""Chapter 4b: crystal structure prediction on perov-5 with flow matching.

Given the 5 elements, generate the 5 atom positions (torus flow, Chapter 3) and the cube
edge a (ordinary flow on log a, Chapter 1). The elements are a per-atom condition (Chapter 2).

Run (after ch4a):   python chapters/ch4b_crystal_flow.py
Saves:              runs/ch4_model.pt
Plots:              figures/ch4b_training.png, figures/ch4b_results.png, figures/ch4b_examples.png
"""

from __future__ import annotations

import argparse
import copy
import math
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from ch1_flow_matching_2d import FIG_DIR
from ch3_torus import wrap
from ch4a_perovskite_data import draw_crystal, formula

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "perov_5"


# ----------------------------------------------------------------------------- features
def periodic_features(d: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """sin/cos(2 pi k d) for each coordinate: period 1, so d and d + 1 look the same (Chapter 3)."""
    ang = 2 * math.pi * d[..., None] * k                     # (..., 3, K)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)


def time_features(t: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """t, sin(pi k t), cos(pi k t): NOT periodic on [0, 1] (Chapter 1)."""
    ang = math.pi * t * k
    return torch.cat([t, ang.sin(), ang.cos()], dim=-1)


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


# ----------------------------------------------------------------------------- model
class MessageLayer(nn.Module):
    """Every atom receives a message from every other atom, averages them, and updates itself."""

    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.msg = mlp(2 * hidden + edge_dim, hidden, hidden)
        self.upd = mlp(2 * hidden, hidden, hidden)

    def forward(self, h: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        B, N, H = h.shape
        hn = self.norm(h)
        h_i = hn[:, :, None, :].expand(B, N, N, H)             # receiver
        h_j = hn[:, None, :, :].expand(B, N, N, H)             # sender
        m = self.msg(torch.cat([h_i, h_j, edges], dim=-1))     # (B, N, N, H)
        not_self = (1 - torch.eye(N, device=h.device))[None, :, :, None]
        agg = (m * not_self).sum(dim=2) / (N - 1)              # average over the other atoms
        return h + self.upd(torch.cat([hn, agg], dim=-1))      # residual update


class CrystalNet(nn.Module):
    """v(f_t, l_t, elements, t) -> (velocity of each atom (B, 5, 3), velocity of log a (B, 1))."""

    def __init__(self, hidden: int = 128, layers: int = 4, space_freqs: int = 8, time_freqs: int = 8):
        super().__init__()
        self.register_buffer("kx", torch.arange(1, space_freqs + 1).float())
        self.register_buffer("kt", torch.arange(1, time_freqs + 1).float())
        self.element = nn.Embedding(101, hidden)               # one learned vector per element
        self.time = mlp(1 + 2 * time_freqs, hidden, hidden)
        edge_dim = 6 * space_freqs + 1                         # periodic features of f_j - f_i, plus l_t
        self.layers = nn.ModuleList(MessageLayer(hidden, edge_dim) for _ in range(layers))
        self.out_norm = nn.LayerNorm(hidden)
        self.out_f = nn.Linear(hidden, 3)
        self.out_l = mlp(hidden, hidden, 1)

    def forward(self, f, ell, z, t):
        B, N, _ = f.shape
        h = self.element(z) + self.time(time_features(t, self.kt))[:, None, :]
        d = f[:, None, :, :] - f[:, :, None, :]                # d[b, i, j] = f_j - f_i  (slide-invariant)
        edges = torch.cat([periodic_features(d, self.kx), ell[:, None, None, :].expand(B, N, N, 1)], dim=-1)
        for layer in self.layers:
            h = layer(h, edges)
        h = self.out_norm(h)
        v_f = self.out_f(h)
        v_f = v_f - v_f.mean(dim=1, keepdim=True)              # no overall slide (it changes nothing)
        v_l = self.out_l(h.mean(dim=1))                        # the cell: one number per crystal
        return v_f, v_l


# ----------------------------------------------------------------------------- training
def flow_loss(model, f1, ell1, z, gen=None):
    B = f1.shape[0]
    dev = f1.device
    f0 = torch.rand(f1.shape, device=dev, generator=gen)       # uniform noise in the box
    ell0 = torch.randn(ell1.shape, device=dev, generator=gen)
    t = torch.rand(B, 1, device=dev, generator=gen)
    step = wrap(f1 - f0)                                       # shortest step through the walls
    f_t = (f0 + t[:, :, None] * step) % 1.0
    ell_t = (1 - t) * ell0 + t * ell1
    target_f = step - step.mean(dim=1, keepdim=True)           # remove the overall slide
    v_f, v_l = model(f_t, ell_t, z, t)
    loss_f = (v_f - target_f).pow(2).sum(-1).mean()            # (1/5) sum_i || . ||^2, averaged over the batch
    loss_l = (v_l - (ell1 - ell0)).pow(2).mean()
    return loss_f + loss_l, loss_f.item(), loss_l.item()


@torch.no_grad()
def ema_update(ema, model, decay=0.999):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


@torch.no_grad()
def val_loss(model, data, device, batch=1024):
    gen = torch.Generator(device=device).manual_seed(123)      # same noise every time: comparable numbers
    tot, n = 0.0, 0
    for i in range(0, len(data["z"]), batch):
        sl = slice(i, i + batch)
        loss, _, _ = flow_loss(model, data["frac"][sl], data["ell"][sl], data["z"][sl], gen)
        tot += loss.item() * len(data["z"][sl])
        n += len(data["z"][sl])
    return tot / n


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def generate(model, z, steps=50, anti_anneal=0.0, seed=0):
    """Euler from noise. anti_anneal = s': positions move with speed (1 + s' t) x velocity,
    so atoms commit to a site more decisively late in the flow (see the notes)."""
    dev = z.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    f = torch.rand(z.shape[0], z.shape[1], 3, device=dev, generator=gen)
    ell = torch.randn(z.shape[0], 1, device=dev, generator=gen)
    h = 1.0 / steps
    for n in range(steps):
        t = torch.full((z.shape[0], 1), n * h, device=dev)
        v_f, v_l = model(f, ell, z, t)
        f = (f + h * (1 + anti_anneal * n * h) * v_f) % 1.0
        ell = ell + h * v_l
    return f, ell


# ----------------------------------------------------------------------------- evaluation
def evaluate(pred_f, pred_a, z, true_f, true_a):
    """StructureMatcher against the true structure. Returns per-crystal RMSD (None = no match)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Lattice, Structure

    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    rms, valid = [], []
    for pf, pa, zz, tf, ta in zip(pred_f, pred_a, z, true_f, true_a):
        s_pred = Structure(Lattice.cubic(float(pa)), zz.tolist(), pf.tolist())
        s_true = Structure(Lattice.cubic(float(ta)), zz.tolist(), tf.tolist())
        ok = s_pred.is_valid(tol=0.5)                           # no two atoms closer than 0.5 A
        valid.append(ok)
        r = matcher.get_rms_dist(s_pred, s_true) if ok else None
        rms.append(None if r is None else float(r[0]))
    return rms, valid


def summarise(name, rms, valid, pred_a, true_a):
    n = len(rms)
    matched = [r for r in rms if r is not None]
    row = {
        "name": name,
        "valid": np.mean(valid),
        "match": len(matched) / n,
        "strict": sum(r < 0.1 for r in matched) / n,
        "rmsd": float(np.mean(matched)) if matched else float("nan"),
        "a_mae": float(np.mean(np.abs(np.asarray(pred_a) - np.asarray(true_a)))),
    }
    print(f"  {name:26s} valid {row['valid'] * 100:5.1f}%  match {row['match'] * 100:5.1f}%  "
          f"strict {row['strict'] * 100:5.1f}%  RMSD {row['rmsd']:.3f}  |a error| {row['a_mae']:.3f} A")
    return row


# ----------------------------------------------------------------------------- data check
def check_anion_hypothesis(d):
    """Are the crystals with displaced atoms the ones with mixed anions?"""
    anions = {7, 8, 9, 16}                                     # N, O, F, S
    f = d["frac"]
    diff = wrap(f[:, :, None, :] - f[:, None, :, :])
    dev = torch.minimum(diff.abs(), 0.5 - diff.abs()).amax(dim=(1, 2, 3))
    ideal = dev < 0.01
    mixed = torch.tensor([len({x for x in row.tolist() if x in anions}) > 1 for row in d["z"]])
    print("data check: are displaced atoms caused by mixed anions?")
    for label, sel in [("3 identical anions", ~mixed), ("mixed anions", mixed)]:
        print(f"  {label:20s} {sel.sum().item():6d} crystals, ideal positions: "
              f"{ideal[sel].float().mean() * 100:5.1f}%")


# ----------------------------------------------------------------------------- plots
def plot_training(history, out):
    ep, tr, va = zip(*history)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ep, tr, c="#c9d6ea", label="train (per epoch)")
    vx = [e for e, v in zip(ep, va) if v is not None]
    vy = [v for v in va if v is not None]
    ax.plot(vx, vy, "o-", c="#2f5d9e", ms=3, label="validation (EMA weights)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_results(rows, pred_a, true_a, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = [r["name"] for r in rows]
    x = np.arange(len(rows))
    ax[0].bar(x - 0.2, [r["match"] * 100 for r in rows], 0.4, color="#b8c4d6", label="standard match")
    ax[0].bar(x + 0.2, [r["strict"] * 100 for r in rows], 0.4, color="#2f5d9e", label="strict match (RMSD < 0.1)")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylabel("% of test compositions")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("does it find the true structure?")
    ax[1].scatter(true_a, pred_a, s=4, alpha=0.5, c="#e07b39")
    lo, hi = min(true_a.min(), pred_a.min()), max(true_a.max(), pred_a.max())
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[1].set_xlabel("true a (Å)")
    ax[1].set_ylabel("generated a (Å)")
    ax[1].set_title("cell size")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_examples(idx, true_f, true_a, pred_f, pred_a, z, rms, out):
    fig = plt.figure(figsize=(4 * len(idx), 8))
    for k, i in enumerate(idx):
        zz = z[i]
        ax = fig.add_subplot(2, len(idx), k + 1, projection="3d")
        draw_crystal(ax, true_f[i], true_a[i], zz, f"true: {formula(zz)}  a = {true_a[i]:.2f} Å")
        ax = fig.add_subplot(2, len(idx), len(idx) + k + 1, projection="3d")
        r = "no match" if rms[i] is None else f"RMSD {rms[i]:.3f}"
        draw_crystal(ax, pred_f[i], pred_a[i], zz, f"generated: a = {pred_a[i]:.2f} Å, {r}")
    fig.suptitle("top: true test crystals; bottom: generated from their elements alone "
                 "(may be slid in the box: same crystal)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-eval", type=int, default=1000, help="test compositions to evaluate")
    ap.add_argument("--steps", type=int, default=50, help="Euler steps when generating")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIG_DIR.mkdir(exist_ok=True)

    data = {s: torch.load(DATA / f"ch4_{s}.pt") for s in ("train", "val", "test")}
    check_anion_hypothesis(data["train"])

    # log a, standardised with TRAINING statistics
    log_a = data["train"]["a"].log()
    mu, sd = log_a.mean().item(), log_a.std().item()
    for d in data.values():
        d["ell"] = ((d["a"].log() - mu) / sd)[:, None]
        for k in ("frac", "ell", "z"):
            d[k] = d[k].to(device)

    model = CrystalNet().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n_train = len(data["train"]["z"])
    steps_per_epoch = n_train // args.batch
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    print(f"\ntraining on {device}: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{args.epochs} epochs x {steps_per_epoch} steps")

    history, best, best_state, t0 = [], math.inf, None, time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        losses = []
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            tr = data["train"]
            loss, _, _ = flow_loss(model, tr["frac"][idx], tr["ell"][idx], tr["z"][idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_update(ema, model)
            losses.append(loss.item())
        v = None
        if (epoch + 1) % 10 == 0:
            v = val_loss(ema, data["val"], device)
            if v < best:
                best, best_state = v, copy.deepcopy(ema.state_dict())
            print(f"  epoch {epoch + 1:4d}  train {np.mean(losses):.4f}  val {v:.4f}"
                  f"{' *' if v == best else ''}  ({time.time() - t0:.0f}s)", flush=True)
        history.append((epoch + 1, float(np.mean(losses)), v))

    if best_state is None:          # fewer than 10 epochs: no validation happened
        best_state = copy.deepcopy(ema.state_dict())
    ema.load_state_dict(best_state)
    (ROOT / "runs").mkdir(exist_ok=True)
    torch.save({"model": best_state, "log_a_mean": mu, "log_a_std": sd, "args": vars(args)},
               ROOT / "runs" / "ch4_model.pt")
    plot_training(history, FIG_DIR / "ch4b_training.png")

    # ---------------- evaluation on test compositions
    te = data["test"]
    n = min(args.n_eval, len(te["z"]))
    z, true_f = te["z"][:n], te["frac"][:n].cpu().numpy()
    true_a = te["a"][:n].numpy()
    z_np = z.cpu().numpy()
    print(f"\nevaluating on {n} test compositions (matching takes about a minute) ...")
    rows, results = [], {}
    for name, s in [("model", 0.0), ("model + velocity scaling", 5.0)]:
        f, ell = generate(ema, z, steps=args.steps, anti_anneal=s, seed=args.seed)
        pa = torch.exp(ell[:, 0] * sd + mu).cpu().numpy()
        pf = f.cpu().numpy()
        rms, valid = evaluate(pf, pa, z_np, true_f, true_a)
        rows.append(summarise(name, rms, valid, pa, true_a))
        results[name] = (pf, pa, rms)
    # baseline: random positions with the TRUE cell size, and the training-mean cell size for |a error|
    rng = np.random.default_rng(args.seed)
    rf = rng.random(true_f.shape)
    rms, valid = evaluate(rf, true_a, z_np, true_f, true_a)
    mean_a = np.full_like(true_a, float(data["train"]["a"].mean()))
    rows.append(summarise("baseline: random positions", rms, valid, mean_a, true_a))

    best_name = max(rows[:2], key=lambda r: r["strict"])["name"]
    pf, pa, rms = results[best_name]
    plot_results(rows, pa, true_a, FIG_DIR / "ch4b_results.png")
    plot_examples([0, 1, 2], true_f, true_a, pf, pa, z_np, rms, FIG_DIR / "ch4b_examples.png")
    print(f"\nsaved model to runs/ch4_model.pt and figures to {FIG_DIR}/ch4b_*.png "
          f"(examples and cell-size plot use: {best_name})")


if __name__ == "__main__":
    main()