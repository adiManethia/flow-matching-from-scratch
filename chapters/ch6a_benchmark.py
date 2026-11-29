

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ch4b_crystal_flow import CrystalNet, generate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "perov_5"
OUT = ROOT / "results"


# ----------------------------------------------------------------------------- matching (parallel)
def _match_chunk(args):
    """Match a chunk of (pred_f, pred_a, z, true_f, true_a). Returns (valid, rmsd or None) per crystal."""
    import warnings

    warnings.filterwarnings("ignore")
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Lattice, Structure

    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    out = []
    for pf, pa, zz, tf, ta in zip(*args):
        s_pred = Structure(Lattice.cubic(float(pa)), [int(v) for v in zz], pf.tolist())
        s_true = Structure(Lattice.cubic(float(ta)), [int(v) for v in zz], tf.tolist())
        ok = s_pred.is_valid(tol=0.5)
        r = matcher.get_rms_dist(s_pred, s_true) if ok else None
        out.append((ok, None if r is None else float(r[0])))
    return out


def match_all(pred_f, pred_a, z, true_f, true_a, workers):
    n = len(z)
    size = max(1, n // (workers * 4))
    chunks = [(pred_f[i:i + size], pred_a[i:i + size], z[i:i + size], true_f[i:i + size], true_a[i:i + size])
              for i in range(0, n, size)]
    if workers <= 1:
        res = [_match_chunk(c) for c in chunks]
    else:  # "spawn" avoids the fork deadlock we hit earlier with torch + multiprocessing
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_match_chunk, chunks))
    flat = [r for chunk in res for r in chunk]
    return np.array([v for v, _ in flat]), [r for _, r in flat]


def metrics(valid, rms):
    matched = np.array([r for r in rms if r is not None])
    n = len(rms)
    return {
        "valid": float(valid.mean()),
        "match": len(matched) / n,
        "rmsd": float(matched.mean()) if len(matched) else float("nan"),
        "strict": float((matched < 0.1).sum() / n),
    }


# ----------------------------------------------------------------------------- generation in batches
@torch.no_grad()
def generate_all(model, z, steps, scale, seed, batch=1000):
    fs, ells = [], []
    for i in range(0, len(z), batch):
        f, ell = generate(model, z[i:i + batch], steps=steps, anti_anneal=scale, seed=seed * 1000 + i)
        fs.append(f)
        ells.append(ell)
    return torch.cat(fs), torch.cat(ells)


def fmt(vals, pct=True):
    v = np.array(vals, dtype=float) * (100 if pct else 1)
    if len(v) == 1:
        return f"{v[0]:.2f}" if pct else f"{v[0]:.4f}"
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if pct else f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scales", type=float, nargs="+", default=[0.0, 5.0], help="velocity scaling s'")
    ap.add_argument("--n-eval", type=int, default=0, help="0 = full test set (the papers' protocol)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=3, help="CPU processes for matching (lower = cooler laptop)")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(ROOT / "runs" / "ch4_model.pt", map_location=device)
    model = CrystalNet().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    mu, sd = ck["log_a_mean"], ck["log_a_std"]

    te = torch.load(DATA / "ch4_test.pt")
    n = len(te["z"]) if args.n_eval <= 0 else min(args.n_eval, len(te["z"]))
    z = te["z"][:n].to(device)
    z_np, true_f, true_a = z.cpu().numpy(), te["frac"][:n].numpy(), te["a"][:n].numpy()
    print(f"benchmark on {n} test crystals, seeds {args.seeds}, velocity scaling s' in {args.scales}\n")

    runs = {}  # name -> list of metric dicts (one per seed)
    t0 = time.time()
    for seed in args.seeds:
        for s in args.scales:
            name = "model" if s == 0 else f"model + velocity scaling (s'={s:g})"
            f, ell = generate_all(model, z, args.steps, s, seed)
            pa = torch.exp(ell[:, 0] * sd + mu).cpu().numpy()
            valid, rms = match_all(f.cpu().numpy(), pa, z_np, true_f, true_a, args.workers)
            m = metrics(valid, rms)
            runs.setdefault(name, []).append(m)
            print(f"  seed {seed}  {name:34s} match {m['match'] * 100:5.2f}%  RMSD {m['rmsd']:.4f}  "
                  f"strict {m['strict'] * 100:5.2f}%  valid {m['valid'] * 100:5.1f}%  ({time.time() - t0:.0f}s)",
                  flush=True)
        rf = np.random.default_rng(seed).random(true_f.shape)
        valid, rms = match_all(rf, true_a, z_np, true_f, true_a, args.workers)
        m = metrics(valid, rms)
        runs.setdefault("baseline: random positions, true cell", []).append(m)
        print(f"  seed {seed}  {'baseline: random positions':34s} match {m['match'] * 100:5.2f}%  "
              f"RMSD {m['rmsd']:.4f}  strict {m['strict'] * 100:5.2f}%", flush=True)

    # ---------------- table
    lines = [
        f"Crystal structure prediction on perov-5 ({n} test crystals, 1 sample each, "
        f"{len(args.seeds)} seed(s): mean ± std)",
        "",
        "| Method | Match rate (%) ↑ | RMSD ↓ | Strict match, RMSD < 0.1 (%) ↑ |",
        "| --- | --- | --- | --- |",
    ]
    for name, ms in runs.items():
        lines.append(f"| {name} | {fmt([m['match'] for m in ms])} | {fmt([m['rmsd'] for m in ms], False)} | "
                     f"{fmt([m['strict'] for m in ms])} |")
    lines += [
        "| CDVAE (published) | _fill in_ | _fill in_ | – |",
        "| DiffCSP (published) | _fill in_ | _fill in_ | – |",
        "| FlowMM (published) | _fill in_ | _fill in_ | – |",
        "",
        "Published numbers: copy the perov-5 'Match rate' and 'RMSE' columns of the crystal structure "
        "prediction table in the DiffCSP paper (arXiv 2309.04475) and the FlowMM paper (arXiv 2406.04713).",
    ]
    table = "\n".join(lines)
    print("\n" + table)
    OUT.mkdir(exist_ok=True)
    (OUT / "ch6a_benchmark.md").write_text(table + "\n")
    (OUT / "ch6a_benchmark.json").write_text(json.dumps({"n_test": n, "args": vars(args), "runs": runs}, indent=2))
    print(f"\nsaved {OUT}/ch6a_benchmark.md and .json")


if __name__ == "__main__":
    main()