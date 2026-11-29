          


from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ch1_flow_matching_2d import FIG_DIR
from ch4b_crystal_flow import CrystalNet, generate as generate4
from ch5b_conditional_crystals import CondCrystalNet, generate as generate5, smact_valid, structure_valid

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "perov_5"
OUT = ROOT / "results"


def make_structure(f, a, z):
    from pymatgen.core import Lattice, Structure

    return Structure(Lattice.cubic(float(a)), [int(v) for v in z], np.asarray(f).tolist())


# ----------------------------------------------------------------------------- the three groups
@torch.no_grad()
def real_group(n):
    te = torch.load(DATA / "ch4_test.pt")
    return [make_structure(te["frac"][i], te["a"][i], te["z"][i]) for i in range(n)]


@torch.no_grad()
def ch4_group(n, seed):
    ck = torch.load(ROOT / "runs" / "ch4_model.pt", map_location="cpu")
    model = CrystalNet()
    model.load_state_dict(ck["model"])
    model.eval()
    te = torch.load(DATA / "ch4_test.pt")
    z = te["z"][:n]
    f, ell = generate4(model, z, steps=50, anti_anneal=5.0, seed=seed)
    a = torch.exp(ell[:, 0] * ck["log_a_std"] + ck["log_a_mean"])
    gen = [make_structure(f[i], a[i], z[i]) for i in range(n)]
    true = [make_structure(te["frac"][i], te["a"][i], z[i]) for i in range(n)]
    return gen, true


@torch.no_grad()
def ch5_group(n, seed, target=1.5, w=2.0):
    ck = torch.load(ROOT / "runs" / "ch5_generator.pt", map_location="cpu")
    vocab = ck["vocab"]
    model = CondCrystalNet(len(vocab))
    model.load_state_dict(ck["model"])
    model.eval()
    (am, asd), (ym, ysd) = ck["log_a"], ck["y"]
    f, ell, ai = generate5(model, 3 * n, (target - ym) / ysd, w, len(vocab), seed=seed)  # extra: some invalid
    z, a = vocab[ai], torch.exp(ell[:, 0] * asd + am)
    out = []
    for i in range(len(z)):
        zi = z[i].tolist()
        if structure_valid(f[i].numpy(), a[i].item(), zi) and smact_valid(zi) in (True, None):
            out.append(make_structure(f[i], a[i], zi))
        if len(out) == n:
            break
    return out


# ----------------------------------------------------------------------------- relaxation
def rms_displacement(s0, s1):
    """RMS displacement (A) of matching atoms, ignoring a rigid slide of the whole crystal."""
    d = s1.frac_coords - s0.frac_coords
    d -= np.round(d)                       # wrap to the nearest image
    d -= d.mean(axis=0)                    # remove the common slide
    cart = d @ s1.lattice.matrix
    return float(np.sqrt((cart ** 2).sum(axis=1).mean()))


def relax_group(name, structures, relaxer, chgnet, steps, fmax):
    rows = []
    t0 = time.time()
    for i, s in enumerate(structures):
        try:
            e0 = float(chgnet.predict_structure(s)["e"])
            res = relaxer.relax(s, fmax=fmax, steps=steps, relax_cell=True, verbose=False)
            s1 = res["final_structure"]
            e1 = float(chgnet.predict_structure(s1)["e"])
            rows.append({"formula": s.composition.reduced_formula, "e_before": e0, "e_after": e1,
                         "drop": e0 - e1, "disp": rms_displacement(s, s1),
                         "dvol": 100 * (s1.volume / s.volume - 1), "n_steps": len(res["trajectory"].energies),
                         "relaxed": s1.as_dict()})
        except Exception as exc:          # a broken structure should not stop the run
            print(f"    {name} #{i}: relaxation failed ({type(exc).__name__})")
        if (i + 1) % 10 == 0:
            print(f"  {name}: {i + 1}/{len(structures)} relaxed ({time.time() - t0:.0f}s)", flush=True)
    return rows


def summary(rows):
    g = lambda k: np.array([r[k] for r in rows])
    return {"n": len(rows),
            "drop_median": float(np.median(g("drop"))), "drop_mean": float(g("drop").mean()),
            "disp_median": float(np.median(g("disp"))), "disp_mean": float(g("disp").mean()),
            "dvol_median": float(np.median(g("dvol"))),
            "frac_disp_below_0.1A": float((g("disp") < 0.1).mean())}


def strict_match(structs, trues):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    m = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    hits = 0
    for s, t in zip(structs, trues):
        r = m.get_rms_dist(s, t)
        hits += r is not None and r[0] < 0.1
    return hits / len(structs)


# ----------------------------------------------------------------------------- plot
def plot(rows, out):
    colors = {"real": "#555555", "ch4": "#2a6fdb", "ch5": "#e07b00"}
    labels = {"real": "real test crystals", "ch4": "Ch4: elements given", "ch5": "Ch5: elements generated"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for key, title, xlabel, lo in [("drop", "energy drop during relaxation", "eV / atom", 0.0),
                                   ("disp", "how far atoms moved", "RMS displacement (Å)", 0.0),
                                   ("dvol", "volume change", "%", None)]:
        ax = axes[["drop", "disp", "dvol"].index(key)]
        allv = np.concatenate([[r[key] for r in rs] for rs in rows.values() if rs])
        hi = np.percentile(allv, 98)
        bins = np.linspace(allv.min() if lo is None else lo, hi, 30)
        for g, rs in rows.items():
            if rs:
                ax.hist(np.clip([r[key] for r in rs], bins[0], bins[-1]), bins=bins, alpha=0.55,
                        color=colors[g], label=f"{labels[g]} (median {np.median([r[key] for r in rs]):.3f})")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("crystals")
        ax.legend(fontsize=8)
    fig.suptitle("CHGNet relaxation: generated crystals vs real ones (smaller = already closer to a minimum)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="crystals per group")
    ap.add_argument("--steps", type=int, default=200, help="max relaxation steps")
    ap.add_argument("--fmax", type=float, default=0.1, help="stop when all forces are below this (eV/A)")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads (lower = cooler laptop)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(args.threads)
    try:
        from chgnet.model import CHGNet, StructOptimizer
    except ImportError:
        raise SystemExit("CHGNet is not installed: pip install chgnet")

    chgnet = CHGNet.load()
    relaxer = StructOptimizer(model=chgnet, use_device="cpu")

    print("building the three groups ...")
    real = real_group(args.n)
    gen4, true4 = ch4_group(args.n, args.seed)
    gen5 = ch5_group(args.n, args.seed)
    print(f"  real {len(real)}, ch4 {len(gen4)}, ch5 {len(gen5)} crystals\n")

    rows = {"real": relax_group("real", real, relaxer, chgnet, args.steps, args.fmax),
            "ch4": relax_group("ch4", gen4, relaxer, chgnet, args.steps, args.fmax),
            "ch5": relax_group("ch5", gen5, relaxer, chgnet, args.steps, args.fmax)}

    from pymatgen.core import Structure

    results = {"args": vars(args), "summary": {g: summary(rs) for g, rs in rows.items() if rs}}
    # does relaxing help the Chapter 4 crystals match the true structure? (only ones that relaxed)
    relaxed4 = [Structure.from_dict(r["relaxed"]) for r in rows["ch4"]]
    if len(relaxed4) == len(gen4):
        results["ch4_strict_match"] = {"before": strict_match(gen4, true4), "after": strict_match(relaxed4, true4)}

    print(f"\n{'group':6s} {'n':>4s} {'energy drop (eV/atom)':>22s} {'RMS move (Å)':>13s} "
          f"{'moved < 0.1 Å':>14s} {'volume change':>14s}")
    for g, s in results["summary"].items():
        print(f"{g:6s} {s['n']:4d} {s['drop_median']:>14.3f} median {s['disp_median']:>8.3f} median "
              f"{s['frac_disp_below_0.1A'] * 100:>12.0f}% {s['dvol_median']:>+12.1f}%")
    if "ch4_strict_match" in results:
        m = results["ch4_strict_match"]
        print(f"\nCh4 strict match vs the true structure: before relaxing {m['before'] * 100:.1f}%, "
              f"after {m['after'] * 100:.1f}%")

    OUT.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    for rs in rows.values():
        for r in rs:
            r.pop("relaxed")
    results["per_crystal"] = rows
    (OUT / "ch6b_relax.json").write_text(json.dumps(results, indent=2))
    plot(rows, FIG_DIR / "ch6b_relax.png")
    print(f"\nsaved {OUT}/ch6b_relax.json and {FIG_DIR}/ch6b_relax.png")


if __name__ == "__main__":
    main()