"""Interactive demo: generate perovskites with a chosen heat_ref (Chapter 5 model).

Run locally (from the project folder):   streamlit run app/streamlit_app.py
Needs:  runs/ch5_generator.pt and runs/ch5_judge.pt (made by ch5b and ch5a).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chapters"))
warnings.filterwarnings("ignore")

from ch4a_perovskite_data import formula, symbol, with_images  # noqa: E402
from ch5a_judge import Judge  # noqa: E402
from ch5b_conditional_crystals import CondCrystalNet, generate, smact_valid, structure_valid  # noqa: E402

REPO = "https://github.com/adiManethia/flow-matching-from-scratch"

st.set_page_config(page_title="Perovskite generator · flow matching", page_icon="🧊", layout="wide")


# ----------------------------------------------------------------------------- models
@st.cache_resource
def load_models():
    torch.set_num_threads(2)
    g = torch.load(ROOT / "runs" / "ch5_generator.pt", map_location="cpu")
    gen = CondCrystalNet(len(g["vocab"]))
    gen.load_state_dict(g["model"])
    gen.eval()
    j = torch.load(ROOT / "runs" / "ch5_judge.pt", map_location="cpu")
    judge = Judge()
    judge.load_state_dict(j["model"])
    judge.eval()
    return gen, g, judge, j


@st.cache_data(show_spinner=False)
def run(target: float, w: float, n: int, seed: int) -> pd.DataFrame:
    gen, g, judge, j = load_models()
    vocab, (am, asd), (ym, ysd) = g["vocab"], g["log_a"], g["y"]
    (jam, jasd), (jym, jysd) = j["log_a_stats"], j["y_stats"]
    with torch.no_grad():
        f, ell, ai = generate(gen, n, (target - ym) / ysd, w, len(vocab), seed=seed)
        z = vocab[ai]
        a = torch.exp(ell[:, 0] * asd + am)
        pred = judge(f, ((a.log() - jam) / jasd)[:, None], z)[:, 0] * jysd + jym
    rows = []
    for i in range(n):
        zi = [int(v) for v in z[i]]
        st_ok = structure_valid(f[i].numpy(), float(a[i]), zi)
        co = smact_valid(zi)
        rows.append({
            "formula": formula(np.array(zi)),
            "judged heat_ref": round(float(pred[i]), 3),
            "error": round(abs(float(pred[i]) - target), 3),
            "a (Å)": round(float(a[i]), 3),
            "atoms apart": st_ok,
            "charge balanced": True if co is None else co,
            "_f": f[i].numpy(), "_z": zi,
        })
    df = pd.DataFrame(rows)
    df["valid"] = df["atoms apart"] & df["charge balanced"]
    df["hit"] = df["valid"] & (df["error"] < 0.25)
    return df.sort_values(["hit", "valid", "error"], ascending=[False, False, True]).reset_index(drop=True)


# ----------------------------------------------------------------------------- 3D view
MOL_JS = "https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"   # pinned: 3Dmol 3.0 broke py3Dmol's loader


def view_html(frac: np.ndarray, a: float, z: list[int], height: int = 460) -> str:
    """Self-contained 3Dmol.js viewer (no py3Dmol): atoms with periodic copies plus the cube edges."""
    import json

    pts, idx = with_images(frac)
    xyz = f"{len(pts)}\n\n" + "\n".join(
        f"{symbol(z[k])} {p[0] * a:.4f} {p[1] * a:.4f} {p[2] * a:.4f}" for p, k in zip(pts, idx))
    corners = [np.array(c) * a for c in np.ndindex(2, 2, 2)]
    edges = [[c1.tolist(), c2.tolist()] for c1 in corners for c2 in corners
             if np.isclose(np.abs(c1 - c2).sum(), a) and tuple(c1) < tuple(c2)]
    return f"""
<div id="viewer" style="width: 100%; height: {height}px; position: relative;"></div>
<script src="{MOL_JS}"></script>
<script>
  const v = $3Dmol.createViewer(document.getElementById("viewer"), {{backgroundColor: "white"}});
  v.addModel({json.dumps(xyz)}, "xyz");
  v.setStyle({{}}, {{sphere: {{scale: 0.32}}, stick: {{radius: 0.08}}}});
  for (const [s, e] of {json.dumps(edges)}) {{
    v.addLine({{start: {{x: s[0], y: s[1], z: s[2]}}, end: {{x: e[0], y: e[1], z: e[2]}}, color: "gray"}});
  }}
  v.zoomTo();
  v.render();
</script>"""


def cif(frac: np.ndarray, a: float, z: list[int]) -> str:
    from pymatgen.core import Lattice, Structure

    return Structure(Lattice.cubic(a), z, frac.tolist()).to(fmt="cif")


# ----------------------------------------------------------------------------- page
st.title("Generate perovskites with a chosen formation energy")
st.caption(
    "A flow-matching model generates elements, atom positions and cell size of ABX3 perovskites (perov-5), "
    "steered towards a target heat_ref with classifier-free guidance. Each crystal is then scored by an "
    f"independent property predictor. Code and write-up: [{REPO.split('/')[-1]}]({REPO})"
)

with st.sidebar:
    st.header("Settings")
    target = st.slider("Target heat_ref", 0.0, 3.5, 1.5, 0.1,
                       help="Most real perov-5 crystals lie around 1 to 2; 3.0 is rare.")
    w = st.slider("Guidance strength w", 0.0, 4.0, 2.0, 0.5,
                  help="0 ignores the target, 1 follows it plainly, >1 pushes harder (less variety).")
    n = st.select_slider("Crystals to generate", [8, 16, 32, 64, 128], value=32)
    seed = st.number_input("Random seed", 0, 10_000, 0)
    st.button("Generate", type="primary", use_container_width=True)
    st.markdown("---")
    st.markdown(
        "**Hit** = atoms at least 0.5 Å apart, charge balanced (SMACT), and judged within ±0.25 of the target.")

with st.spinner("Generating (50 flow steps) ..."):
    df = run(float(target), float(w), int(n), int(seed))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Generated", len(df))
c2.metric("Valid", f"{df['valid'].mean() * 100:.0f}%")
c3.metric("Hits", f"{df['hit'].mean() * 100:.0f}%")
c4.metric("Median judged heat_ref (valid)",
          f"{df.loc[df['valid'], 'judged heat_ref'].median():.2f}" if df["valid"].any() else "–")

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Candidates")
    show = df.drop(columns=["_f", "_z"])
    st.dataframe(show, use_container_width=True, height=440,
                 column_order=["formula", "judged heat_ref", "error", "a (Å)", "valid", "hit",
                               "atoms apart", "charge balanced"])
with right:
    st.subheader("Look at one")
    labels = [f"{i}: {r.formula}  (judged {r['judged heat_ref']:.2f}{', hit' if r.hit else ''})"
              for i, r in df.iterrows()]
    pick = st.selectbox("Crystal", range(len(df)), format_func=lambda i: labels[i])
    r = df.iloc[pick]
    a_val = float(r["a (Å)"])
    st.components.v1.html(view_html(r["_f"], a_val, r["_z"]), height=470)
    st.caption(f"{r.formula}, cubic cell a = {a_val:.2f} Å. Atoms on faces and corners are drawn with their "
               "periodic copies. Drag to rotate.")
    st.download_button("Download CIF", cif(r["_f"], a_val, r["_z"]), file_name=f"{r.formula}.cif")

with st.expander("How this works, and what to keep in mind"):
    st.markdown(f"""
- **Model.** Flow matching moves random noise to a crystal in 50 small steps: atom positions on a torus
  (the cell repeats), the cell edge on a log scale, and the elements as one-hot vectors. A message-passing
  network over all atom pairs respects atom order, sliding and periodicity.
- **Steering.** The target heat_ref is an input that was hidden 15% of the time in training, so one network
  knows both the conditional and the unconditional flow. Guidance combines them: v = v(∅) + w·(v(target) − v(∅)).
- **Judge.** A separate network trained only on real data predicts heat_ref (test error 0.046).
- **Limits.** perov-5 is a set of 5-atom hypothetical cubic perovskites; heat_ref is a computed quantity from
  one study; "valid" means geometrically and chemically plausible, not thermodynamically stable. In a CHGNet
  check, generated crystals sit further from an energy minimum than real ones.

Full results, theory notes and code: [{REPO}]({REPO})
""")