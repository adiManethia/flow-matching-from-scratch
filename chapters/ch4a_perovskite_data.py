

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ch1_flow_matching_2d import FIG_DIR

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- loading
def load_split(csv_path: Path) -> tuple[dict, dict]:
    """Parse one CSV of CIF strings. Keeps only 5-atom cubic cells (should be all of them)."""
    from pymatgen.core import Structure

    csv.field_size_limit(sys.maxsize)  # CIF strings are long
    frac, a, z, y = [], [], [], []
    skipped = Counter()
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            s = Structure.from_str(row["cif"], fmt="cif")
            lat = s.lattice
            if len(s) != 5:
                skipped["not 5 atoms"] += 1
                continue
            if max(lat.abc) - min(lat.abc) > 1e-3 or max(abs(ang - 90) for ang in lat.angles) > 1e-2:
                skipped["not cubic"] += 1
                continue
            frac.append(s.frac_coords)
            a.append(lat.a)
            z.append(s.atomic_numbers)
            y.append(float(row["heat_ref"]))
    f = torch.tensor(np.array(frac), dtype=torch.float32) % 1.0
    f = torch.where(f >= 1.0, f - 1.0, f)  # float32 rounding can turn 0.9999999 into exactly 1.0
    data = {
        "frac": f,                                          # (N, 5, 3) in [0, 1)
        "a": torch.tensor(a, dtype=torch.float32),          # (N,) cube edge in Angstrom
        "z": torch.tensor(np.array(z), dtype=torch.long),   # (N, 5) atomic numbers
        "y": torch.tensor(y, dtype=torch.float32),          # (N,) heat_ref (used in Chapter 5)
    }
    return data, skipped


# ----------------------------------------------------------------------------- drawing
def symbol(z: int) -> str:
    from pymatgen.core import Element

    return Element.from_Z(int(z)).symbol


def with_images(frac: np.ndarray, tol: float = 1e-3):
    """Atoms on a face, edge or corner also appear on the opposite side of the cube.
    Returns (positions, index of the original atom) including those periodic copies."""
    pts, idx = [], []
    for i, f in enumerate(frac):
        options = [[c] + ([c + 1.0] if c < tol else []) for c in f]
        for p in itertools.product(*options):
            pts.append(p)
            idx.append(i)
    return np.array(pts), np.array(idx)


def draw_crystal(ax, frac: np.ndarray, a: float, z: np.ndarray, title: str) -> None:
    """Cube edges plus atoms (with periodic copies), coloured by element."""
    for s, e in itertools.combinations(itertools.product([0, 1], repeat=3), 2):
        if np.sum(np.abs(np.array(s) - np.array(e))) == 1:     # cube edges join corners differing in one axis
            ax.plot(*zip(np.array(s) * a, np.array(e) * a), c="#999999", lw=0.8)
    pts, idx = with_images(frac)
    elements = list(dict.fromkeys(int(v) for v in z))          # unique, in order of appearance
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for k, el in enumerate(elements):
        sel = z[idx] == el
        ax.scatter(*(pts[sel] * a).T, s=90, color=colors[k % 10], edgecolors="k", linewidths=0.4,
                   label=symbol(el), depthshade=False)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))


def formula(z: np.ndarray) -> str:
    c = Counter(symbol(v) for v in z)
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in c.items())


def plot_examples(d: dict, out: Path, n: int = 6, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(d["a"]), n, replace=False)
    fig = plt.figure(figsize=(4 * n / 2, 8))
    for k, i in enumerate(pick):
        ax = fig.add_subplot(2, n // 2, k + 1, projection="3d")
        z = d["z"][i].numpy()
        draw_crystal(ax, d["frac"][i].numpy(), d["a"][i].item(), z,
                     f"{formula(z)}   a = {d['a'][i]:.2f} Å")
    fig.suptitle("real perovskites from perov-5 (atoms on faces/corners drawn with their periodic copies)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_stats(d: dict, out: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].hist(d["a"].numpy(), bins=50, color="#2f5d9e")
    ax[0].set_xlabel("cube edge a (Å)")
    ax[0].set_title("cell size")
    ax[1].hist(d["y"].numpy(), bins=50, color="#e07b39")
    ax[1].set_xlabel("heat_ref")
    ax[1].set_title("property used in Chapter 5")
    counts = Counter(symbol(v) for v in d["z"].flatten().tolist()).most_common(20)
    ax[2].bar([c[0] for c in counts], [c[1] for c in counts], color="#8e44ad")
    ax[2].set_title("20 most common elements")
    ax[2].tick_params(axis="x", labelsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "perov_5"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")  # pymatgen prints harmless CIF-rounding warnings
    data_dir = Path(args.data_dir)
    FIG_DIR.mkdir(exist_ok=True)

    splits = {}
    for split in SPLITS:
        t0 = time.time()
        d, skipped = load_split(data_dir / f"{split}.csv")
        torch.save(d, data_dir / f"ch4_{split}.pt")
        splits[split] = d
        print(f"{split:5s}: {len(d['a']):6d} crystals ({time.time() - t0:.1f}s)"
              + (f", skipped {dict(skipped)}" if skipped else ""))

    tr = splits["train"]
    a = tr["a"]
    print(f"\ncube edge a:  mean {a.mean():.3f} Å, min {a.min():.3f}, max {a.max():.3f}")
    elements = set(tr["z"].flatten().tolist())
    print(f"elements:     {len(elements)} distinct")
    print(f"heat_ref:     mean {tr['y'].mean():.3f}, std {tr['y'].std():.3f}")
    # are the positions always the ideal perovskite sites (each coordinate 0 or 0.5)?
    f = tr["frac"]
    near = torch.minimum(f.remainder(0.5), 0.5 - f.remainder(0.5)) < 0.01
    print(f"coordinates within 0.01 of 0 or 0.5: {near.float().mean() * 100:.1f}%")

    plot_examples(splits["test"], FIG_DIR / "ch4a_examples.png")
    plot_stats(tr, FIG_DIR / "ch4a_stats.png")
    print(f"\nsaved data to {data_dir}/ch4_*.pt and figures to {FIG_DIR}/ch4a_*.png")


if __name__ == "__main__":
    main()