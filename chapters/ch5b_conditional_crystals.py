

from __future__ import annotations

import argparse
import copy
import itertools
import math
import time
import warnings
from collections import Counter
from functools import reduce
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
from ch4b_crystal_flow import MessageLayer, mlp, periodic_features, time_features
from ch5a_judge import Judge

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "perov_5"


# ----------------------------------------------------------------------------- model
class CondCrystalNet(nn.Module):
    """v(f_t, l_t, a_t, t, y) for positions (B,5,3), cell (B,1) and element vectors (B,5,K)."""

    def __init__(self, n_types: int, hidden: int = 128, layers: int = 4, space_freqs: int = 8,
                 time_freqs: int = 8):
        super().__init__()
        self.register_buffer("kx", torch.arange(1, space_freqs + 1).float())
        self.register_buffer("kt", torch.arange(1, time_freqs + 1).float())
        self.type_in = nn.Linear(n_types, hidden)         # element vector (noisy one-hot) -> features
        self.time = mlp(1 + 2 * time_freqs, hidden, hidden)
        self.cond = mlp(1, hidden, hidden)                # target heat_ref -> features
        self.null = nn.Parameter(torch.zeros(hidden))     # learned "no condition" vector
        self.layers = nn.ModuleList(MessageLayer(hidden, 6 * space_freqs + 1) for _ in range(layers))
        self.out_norm = nn.LayerNorm(hidden)
        self.out_f = nn.Linear(hidden, 3)
        self.out_a = nn.Linear(hidden, n_types)
        self.out_l = mlp(hidden, hidden, 1)

    def forward(self, f, ell, a, t, y, drop):
        B, N, _ = f.shape
        c = torch.where(drop[:, None], self.null.expand(B, -1), self.cond(y))
        h = self.type_in(a) + (self.time(time_features(t, self.kt)) + c)[:, None, :]
        d = f[:, None, :, :] - f[:, :, None, :]
        edges = torch.cat([periodic_features(d, self.kx), ell[:, None, None, :].expand(B, N, N, 1)], dim=-1)
        for layer in self.layers:
            h = layer(h, edges)
        h = self.out_norm(h)
        v_f = self.out_f(h)
        v_f = v_f - v_f.mean(dim=1, keepdim=True)
        return v_f, self.out_l(h.mean(dim=1)), self.out_a(h)


# ----------------------------------------------------------------------------- training
def flow_loss(model, f1, ell1, a1, y, p_uncond, lam_f, lam_a, gen=None):
    B, dev = f1.shape[0], f1.device
    f0 = torch.rand(f1.shape, device=dev, generator=gen)
    ell0 = torch.randn(ell1.shape, device=dev, generator=gen)
    a0 = torch.randn(a1.shape, device=dev, generator=gen)
    t = torch.rand(B, 1, device=dev, generator=gen)
    step = wrap(f1 - f0)
    f_t = (f0 + t[:, :, None] * step) % 1.0
    ell_t = (1 - t) * ell0 + t * ell1
    a_t = (1 - t[:, :, None]) * a0 + t[:, :, None] * a1
    drop = torch.rand(B, device=dev, generator=gen) < p_uncond
    v_f, v_l, v_a = model(f_t, ell_t, a_t, t, y, drop)
    loss_f = (v_f - (step - step.mean(1, keepdim=True))).pow(2).sum(-1).mean()
    loss_l = (v_l - (ell1 - ell0)).pow(2).mean()
    loss_a = (v_a - (a1 - a0)).pow(2).mean()              # averaged over atoms AND the K numbers
    return lam_f * loss_f + loss_l + lam_a * loss_a, (loss_f.item(), loss_l.item(), loss_a.item())


@torch.no_grad()
def generate(model, n, y_std_value, w, n_types, steps=50, anti_anneal=5.0, seed=0, device="cpu"):
    """Euler from noise with guidance strength w (0 = ignore the target, 1 = conditional)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    f = torch.rand(n, 5, 3, device=device, generator=gen)
    ell = torch.randn(n, 1, device=device, generator=gen)
    a = torch.randn(n, 5, n_types, device=device, generator=gen)
    y = torch.full((n, 1), y_std_value, device=device)
    use_target = torch.zeros(n, dtype=torch.bool, device=device)   # drop = False: condition on y
    ignore_target = torch.ones(n, dtype=torch.bool, device=device)  # drop = True: "no condition"
    h = 1.0 / steps
    for k in range(steps):
        t = torch.full((n, 1), k * h, device=device)
        if w == 0:
            v = model(f, ell, a, t, y, ignore_target)
        elif w == 1:
            v = model(f, ell, a, t, y, use_target)
        else:
            vn, vc = model(f, ell, a, t, y, ignore_target), model(f, ell, a, t, y, use_target)
            v = tuple(un + w * (co - un) for un, co in zip(vn, vc))
        f = (f + h * (1 + anti_anneal * k * h) * v[0]) % 1.0
        ell = ell + h * v[1]
        a = a + h * v[2]
    return f, ell, a.argmax(dim=-1)


# ----------------------------------------------------------------------------- validity
_SMACT_CACHE: dict = {}


def smact_valid(zs) -> bool | None:
    """Can the composition be charge-balanced with common oxidation states? None if SMACT is missing."""
    key = tuple(sorted(zs))
    if key in _SMACT_CACHE:
        return _SMACT_CACHE[key]
    try:
        import smact
        from smact.screening import pauling_test
    except ImportError:
        return None
    from pymatgen.core import Element

    counts = Counter(key)
    elems = sorted(counts)
    g = reduce(math.gcd, counts.values())
    stoich = [counts[e] // g for e in elems]
    symbols = tuple(Element.from_Z(e).symbol for e in elems)
    result = False
    if len(symbols) == 1 or all(s in smact.metals for s in symbols):
        result = True
    else:
        try:
            space = smact.element_dictionary(symbols)
            els = [space[s] for s in symbols]
            ox = [e.oxidation_states for e in els]
            if all(ox):
                en = [e.pauling_eneg for e in els]
                for combo in itertools.product(*ox):
                    res = smact.neutral_ratios(combo, stoichs=[(c,) for c in stoich], threshold=max(stoich))
                    neutral = bool(res[0]) if isinstance(res, tuple) and len(res) == 2 else bool(res)
                    if not neutral:
                        continue
                    try:
                        ok = pauling_test(combo, en)
                    except TypeError:          # missing electronegativity data: accept
                        ok = True
                    if ok:
                        result = True
                        break
        except Exception:                      # element unknown to SMACT
            result = False
    _SMACT_CACHE[key] = result
    return result


def structure_valid(frac, a, z) -> bool:
    from pymatgen.core import Lattice, Structure

    return Structure(Lattice.cubic(float(a)), [int(v) for v in z], frac).is_valid(tol=0.5)


# ----------------------------------------------------------------------------- plots
def plot_guidance(rows, targets, ws, refs, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    colors = dict(zip(targets, ["#2f5d9e", "#8e44ad", "#e07b39"]))
    for y in targets:
        r = [rows[(y, w)] for w in ws]
        ax[0].plot(ws, [x["hit"] * 100 for x in r], "o-", c=colors[y], label=f"target {y}")
        ax[0].axhline(refs[y] * 100, ls="--", c=colors[y], lw=0.8)
        ax[1].plot(ws, [x["mean"] for x in r], "o-", c=colors[y], label=f"target {y}")
        ax[1].axhline(y, ls=":", c=colors[y], lw=0.8)
    ax[0].set_ylabel("hit rate (%)")
    ax[0].set_title("valid and within ±0.25 of target (dashed: real crystals by chance)")
    ax[1].set_ylabel("judge's mean heat_ref (valid crystals)")
    ax[1].set_title("does the generated heat_ref follow the target? (dotted: target)")
    for a in ax:
        a.set_xlabel("guidance strength w")
        a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(preds, targets, w_show, y_test, out):
    fig, ax = plt.subplots(1, len(targets), figsize=(5 * len(targets), 3.6), sharey=True)
    bins = np.linspace(-0.5, 4.5, 60)
    for a, y in zip(ax, targets):
        a.hist(y_test, bins=bins, density=True, color="#dddddd", label="real test crystals")
        a.hist(preds[(y, 0)], bins=bins, density=True, histtype="step", lw=1.5, color="#888888", label="w = 0")
        a.hist(preds[(y, w_show)], bins=bins, density=True, histtype="step", lw=1.5, color="#e07b39",
               label=f"w = {w_show}")
        a.axvline(y, c="k", ls="--", lw=1)
        a.set_title(f"target {y}")
        a.set_xlabel("judge's heat_ref (valid crystals)")
        a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--p-uncond", type=float, default=0.15)
    ap.add_argument("--lam-f", type=float, default=2.0, help="weight of the position loss")
    ap.add_argument("--lam-a", type=float, default=5.0, help="weight of the element loss")
    ap.add_argument("--n-gen", type=int, default=1000, help="crystals per (target, w)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIG_DIR.mkdir(exist_ok=True)

    raw = {s: torch.load(DATA / f"ch4_{s}.pt") for s in ("train", "val", "test")}
    vocab = torch.unique(raw["train"]["z"])                         # the elements that occur in perov-5
    K = len(vocab)
    to_idx = torch.full((101,), -1, dtype=torch.long)
    to_idx[vocab] = torch.arange(K)
    log_a = raw["train"]["a"].log()
    am, asd = log_a.mean().item(), log_a.std().item()
    ym, ysd = raw["train"]["y"].mean().item(), raw["train"]["y"].std().item()
    data = {}
    for s, d in raw.items():
        idx = to_idx[d["z"]]
        data[s] = {
            "frac": d["frac"].to(device),
            "ell": ((d["a"].log() - am) / asd)[:, None].to(device),
            "a1": nn.functional.one_hot(idx.clamp(min=0), K).float().to(device),
            "y": ((d["y"] - ym) / ysd)[:, None].to(device),
        }
    print(f"{K} elements in the vocabulary; loss weights lambda_F = {args.lam_f}, lambda_A = {args.lam_a}")

    model = CondCrystalNet(K).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = len(data["train"]["y"])
    spe = n // args.batch
    total = args.epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    print(f"training on {device}: {sum(p.numel() for p in model.parameters()):,} parameters, {args.epochs} epochs")

    best, best_state, t0 = math.inf, None, time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        parts = []
        for b in range(spe):
            i = perm[b * args.batch:(b + 1) * args.batch]
            tr = data["train"]
            loss, p = flow_loss(model, tr["frac"][i], tr["ell"][i], tr["a1"][i], tr["y"][i],
                                args.p_uncond, args.lam_f, args.lam_a)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for e, q in zip(ema.parameters(), model.parameters()):
                    e.lerp_(q, 0.001)
            parts.append(p)
        if (epoch + 1) % 20 == 0:
            g = torch.Generator(device=device).manual_seed(123)
            va = data["val"]
            with torch.no_grad():
                v, _ = flow_loss(ema, va["frac"], va["ell"], va["a1"], va["y"], args.p_uncond,
                                 args.lam_f, args.lam_a, g)
            v = v.item()
            if v < best:
                best, best_state = v, copy.deepcopy(ema.state_dict())
            pf, pl, pa = np.mean(parts, axis=0)
            print(f"  epoch {epoch + 1:4d}  train parts: positions {pf:.3f}  cell {pl:.3f}  elements {pa:.4f}"
                  f"  | val total {v:.4f}{' *' if v == best else ''}  ({time.time() - t0:.0f}s)", flush=True)
    if best_state is None:
        best_state = copy.deepcopy(ema.state_dict())
    ema.load_state_dict(best_state)
    (ROOT / "runs").mkdir(exist_ok=True)
    torch.save({"model": best_state, "vocab": vocab, "log_a": (am, asd), "y": (ym, ysd), "args": vars(args)},
               ROOT / "runs" / "ch5_generator.pt")

    # ---------------- the judge (trained separately in 5a)
    jk = torch.load(ROOT / "runs" / "ch5_judge.pt", map_location=device)
    judge = Judge().to(device)
    judge.load_state_dict(jk["model"])
    judge.eval()
    (jam, jasd), (jym, jysd) = jk["log_a_stats"], jk["y_stats"]

    # ---------------- generate for each target and guidance strength
    targets, ws = [0.5, 1.5, 3.0], [0, 1, 2, 4]
    y_test = raw["test"]["y"].numpy()
    refs = {y: float((np.abs(y_test - y) < 0.25).mean()) for y in targets}
    have_smact = smact_valid([8, 22, 38, 8, 8]) is not None
    if not have_smact:
        print("\nnote: SMACT is not installed, so compositional validity is skipped (pip install smact)")
    rows, preds, samples = {}, {}, {}
    print(f"\n{'target':>6} {'w':>3} {'struct':>7} {'comp':>7} {'valid':>7} {'judge mean':>11} "
          f"{'MAE':>6} {'hit':>7}")
    for y in targets:
        print(f"{y:>6} {'data':>3} {'':>7} {'':>7} {'':>7} {y_test.mean():>11.3f} {'':>6} "
              f"{refs[y] * 100:>6.1f}%   <- real test crystals within +-0.25")
        for w in ws:
            f, ell, ai = generate(ema, args.n_gen, (y - ym) / ysd, w, K, seed=args.seed, device=device)
            z = vocab.to(device)[ai]
            a_ang = torch.exp(ell[:, 0] * asd + am)
            with torch.no_grad():
                jp = judge(f, ((a_ang.log() - jam) / jasd)[:, None], z)[:, 0] * jysd + jym
            f_np, a_np, z_np, jp = f.cpu().numpy(), a_ang.cpu().numpy(), z.cpu().numpy(), jp.cpu().numpy()
            st = np.array([structure_valid(f_np[i], a_np[i], z_np[i]) for i in range(len(z_np))])
            co = np.array([smact_valid(z_np[i].tolist()) if have_smact else True for i in range(len(z_np))])
            valid = st & co
            hit = valid & (np.abs(jp - y) < 0.25)
            r = {"struct": st.mean(), "comp": co.mean(), "valid": valid.mean(),
                 "mean": jp[valid].mean() if valid.any() else float("nan"),
                 "mae": np.abs(jp[valid] - y).mean() if valid.any() else float("nan"), "hit": hit.mean()}
            rows[(y, w)], preds[(y, w)] = r, jp[valid]
            samples[(y, w)] = (f_np, a_np, z_np, jp, valid)
            print(f"{y:>6} {w:>3} {r['struct'] * 100:>6.1f}% {r['comp'] * 100:>6.1f}% {r['valid'] * 100:>6.1f}% "
                  f"{r['mean']:>11.3f} {r['mae']:>6.3f} {r['hit'] * 100:>6.1f}%")

    plot_guidance(rows, targets, ws, refs, FIG_DIR / "ch5b_guidance.png")
    plot_distributions(preds, targets, 2, y_test, FIG_DIR / "ch5b_distributions.png")

    # three valid generated crystals for the low and the high target (w = 2)
    fig = plt.figure(figsize=(12, 8))
    for row, y in enumerate([0.5, 3.0]):
        f_np, a_np, z_np, jp, valid = samples[(y, 2)]
        for col, i in enumerate(np.where(valid)[0][:3]):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            draw_crystal(ax, f_np[i], a_np[i], z_np[i],
                         f"target {y}: {formula(z_np[i])}\njudge {jp[i]:.2f}, a = {a_np[i]:.2f} Å")
    fig.suptitle("generated perovskites for a low (top) and a high (bottom) heat_ref target, w = 2", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch5b_examples.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved runs/ch5_generator.pt and {FIG_DIR}/ch5b_*.png")


if __name__ == "__main__":
    main()