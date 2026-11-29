

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ch1_flow_matching_2d import FIG_DIR
from ch3_torus import wrap
from ch4b_crystal_flow import CrystalNet, evaluate, generate

ROOT = Path(__file__).resolve().parents[1]
ANIONS = {7, 8, 9, 16}  # N, O, F, S


def groups(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """mixed[i]: more than one kind of anion.  ideal[i]: all relative positions within 0.01 of 0 or 0.5."""
    f = d["frac"]
    diff = wrap(f[:, :, None, :] - f[:, None, :, :])
    worst = torch.minimum(diff.abs(), 0.5 - diff.abs()).amax(dim=(1, 2, 3))
    mixed = torch.tensor([len({x for x in row.tolist() if x in ANIONS}) > 1 for row in d["z"]])
    return mixed, worst < 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--anti-anneal", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- 1) the data check on the training set
    train = torch.load(ROOT / "data" / "perov_5" / "ch4_train.pt")
    mixed, ideal = groups(train)
    print("training set: share of crystals with ideal relative positions")
    print(f"  3 identical anions: {(~mixed).sum().item():6d} crystals, ideal {ideal[~mixed].float().mean() * 100:5.1f}%")
    print(f"  mixed anions:       {mixed.sum().item():6d} crystals, ideal {ideal[mixed].float().mean() * 100:5.1f}%")

    # ---------------- 2) generate for test compositions with the trained model
    ck = torch.load(ROOT / "runs" / "ch4_model.pt", map_location=device)
    model = CrystalNet().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    test = torch.load(ROOT / "data" / "perov_5" / "ch4_test.pt")
    n = min(args.n_eval, len(test["z"]))
    z = test["z"][:n].to(device)
    f, ell = generate(model, z, steps=args.steps, anti_anneal=args.anti_anneal)
    pa = torch.exp(ell[:, 0] * ck["log_a_std"] + ck["log_a_mean"]).cpu().numpy()
    print(f"\nmatching {n} generated test crystals ...")
    rms, valid = evaluate(f.cpu().numpy(), pa, z.cpu().numpy(), test["frac"][:n].numpy(), test["a"][:n].numpy())
    strict = np.array([r is not None and r < 0.1 for r in rms])

    # ---------------- 3) strict match rate per group
    t_mixed, t_ideal = groups({k: v[:n] for k, v in test.items()})
    t_mixed, t_ideal = t_mixed.numpy(), t_ideal.numpy()
    rows = [
        ("all", np.ones(n, bool)),
        ("3 identical anions", ~t_mixed),
        ("mixed anions", t_mixed),
        ("ideal positions", t_ideal),
        ("displaced atoms", ~t_ideal),
    ]
    print(f"\n{'group':20s} {'crystals':>9s} {'strict match':>13s}")
    for name, sel in rows:
        print(f"{name:20s} {sel.sum():9d} {strict[sel].mean() * 100:12.1f}%")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar([r[0] for r in rows], [strict[s].mean() * 100 for _, s in rows],
           color=["#888888", "#2f5d9e", "#e07b39", "#2f5d9e", "#e07b39"])
    for i, (_, s) in enumerate(rows):
        ax.text(i, strict[s].mean() * 100 + 0.8, f"n={s.sum()}", ha="center", fontsize=8)
    ax.set_ylabel("strict match (%)")
    ax.set_title(f"strict match by group (velocity scaling s' = {args.anti_anneal:g})")
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch4c_groups.png", dpi=140, bbox_inches="tight")
    print(f"\nsaved {FIG_DIR}/ch4c_groups.png")


if __name__ == "__main__":
    main()