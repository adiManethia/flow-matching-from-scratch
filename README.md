# Flow matching from scratch: from 2D toys to crystals

**Live demo:** [flow-matching-from-scratch.streamlit.app](https://flow-matching-from-scratch.streamlit.app) · generate perovskites for a target formation energy in your browser

A six-chapter, small project that builds flow matching up from first principles and
ends with **generating perovskite crystals with a chosen property**. Every chapter is one
short PyTorch script that trains in seconds to minutes and saves its plots, and every
crystal-model component traces back to a 2D experiment that shows why it is needed.

| Ch. | Topic | Key result |
|---|---|---|
| 1 | Flow matching in 2D | Generated points reach the real-data limit (coverage 0.025 vs 0.023) |
| 2 | Conditioning and classifier-free guidance | 96% accuracy at w = 1 (real data: 97%); stronger guidance trades variety for obedience |
| 3 | Periodic data on the torus | Torus flow reaches the data limit; a naive flow stays 2× worse and needs 3–8× more steps |
| 4 | Crystal structure prediction (perov-5) | 25% strict matches from the elements alone vs 0% for a random baseline |
| 5 | Property-conditioned crystal generation | 39.7% of crystals hit a low heat_ref target, 2.9× the real-crystal rate |
| 6 | Benchmark and physical check | Match rate 51.2 ± 0.2% on the standard perov-5 protocol (DiffCSP 52.0%, FlowMM 53.2%), lower precision (RMSD 0.146 vs 0.076–0.099); CHGNet relaxation shows atom placement is the main gap |

Hardware: one laptop RTX 4050 (6 GB). Chapters 1–3 run on the CPU in about 10–25 s each;
Chapters 4 and 5 train in 3–5 minutes on the GPU; Chapter 6 trains nothing (about 2 min for the benchmark, about 15 min for the CHGNet relaxations).

## Chapter 1: flow matching in 2D

![Chapter 1](figures/ch1_flow.png)

A small MLP learns a velocity field v(x, t) that moves Gaussian noise onto two moons, trained
by regressing onto x1 − x0 along straight lines x_t = (1 − t) x0 + t x1.

- Precision / coverage (mean nearest-neighbour distance, lower is better): **0.034 / 0.025**,
  against 0.023 / 0.023 for fresh real data and 0.280 / 0.053 for noise.
- With one Euler step every point collapses to the data mean (coverage 1.017), exactly as the
  theory predicts: at t = 0 the best velocity is "go to the average data point".
- A bug worth remembering: sin/cos(2πkt) time features repeat with period 1, so the network
  could not tell t = 0 from t = 1. Switching to sin/cos(πkt) fixed the one-step result and
  improved precision from 0.045 to 0.034.

## Chapter 2: conditioning and guidance

![Chapter 2](figures/ch2_samples.png)

The label (which moon) is an extra input, hidden 20% of the time so one network learns both
v(x, t, c) and v(x, t, ∅). Guidance: ṽ = v(∅) + w (v(c) − v(∅)).

| w | 0 | 1 | 1.5 | 2 | 6 |
|---|---|---|---|---|---|
| accuracy | 50% | 96.1% | 99.4% | 99.9% | 100% |
| coverage (lower = better) | 0.056 | 0.042 | 0.059 | 0.097 | 0.62 |

At w = 1 the model matches real data (accuracy 96.8%, coverage 0.041). Strong guidance does
not concentrate points in the middle of a moon, as I first predicted, but at the tips
**farthest from the other class**: guidance favours high p(c | x), "maximally unlike the
alternative", not "typical of this class".

## Chapter 3: periodic data on the torus

![Chapter 3](figures/ch3_paths.png)

Crystal coordinates live on a torus: 0.95 and 0.05 are 0.1 apart through the wall. The torus
flow uses wrapped steps Δ = wrap(x1 − x0), periodic input features sin/cos(2πkx), and wraps
after every Euler step. Same network, same training budget:

| | naive | torus | real data |
|---|---|---|---|
| precision / coverage, 100 steps | 0.011 / 0.006 | **0.006 / 0.005** | 0.005 / 0.005 |
| precision / coverage, 2 steps | 0.067 / 0.066 | **0.021 / 0.008** | |
| mean distance travelled | 0.35 | **0.21** | |

Both learned flows travel less than straight lines between random pairs, because the paths
of a flow cannot cross, so the learned flow re-pairs noise with nearby data.

## Chapter 4: crystal structure prediction on perov-5

![Chapter 4](figures/ch4b_results.png)

Given the 5 elements of an ABX3 perovskite, generate the atom positions (torus flow) and the
cube edge (flow on log a). A message-passing network over all atom pairs uses only periodic
differences f_j − f_i, so it is invariant to atom order, sliding and periodicity by
construction.

| 1,000 test compositions | valid | standard match | strict match (RMSD < 0.1) | cell-size error |
|---|---|---|---|---|
| Baseline: random positions, true cell | 93.0% | 33.3% | 0.0% | 0.232 Å (mean) |
| Model, plain Euler | 87.5% | 57.9% | 5.6% | 0.137 Å |
| **Model + velocity scaling** | **93.1%** | 48.8% | **25.0%** | 0.142 Å |

- **The standard match rate is misleading on perov-5:** random positions already score 33%,
  and the plain model has the highest standard rate but the fewest tight matches. Strict
  matches and a baseline are needed.
- **Velocity scaling** (positions move at (1 + s′t) × v, s′ = 5) fixes the model's undershoot:
  atoms otherwise stop short of their sites.
- **Where it fails:** 33.8% strict matches on crystals with ideal positions, 12.9% on the 43%
  of crystals whose atoms are displaced along one axis by up to about 1 Å. The displacements
  are *not* explained by mixed anions (59% vs 57% ideal), contrary to my first hypothesis;
  an instability of the ideal cubic arrangement is the more likely cause.

## Chapter 5: generating crystals with a chosen property

![Chapter 5](figures/ch5b_guidance.png)

The model now also generates the elements (a flow on one-hot vectors over the 56 perov-5
elements), conditioned on a target heat_ref with classifier-free guidance. Generated
crystals are scored by an **independent judge**: a separately trained property predictor
with test MAE **0.046** (guessing the mean: 0.524), 98.8% of test crystals within ±0.25.

A *hit* is a crystal that is structurally and compositionally valid **and** judged within
±0.25 of the target. Reference: the share of real test crystals within ±0.25.

| target | real crystals | w = 0 | w = 1 | w = 2 | w = 4 | validity at w = 4 |
|---|---|---|---|---|---|---|
| 0.5 (low) | 13.8% | 7.0% | 15.8% | 25.8% | **39.7%** | 91.6% |
| 1.5 (typical) | 28.9% | 26.4% | 31.0% | 32.4% | **36.1%** | 83.3% |
| 3.0 (rare) | 2.6% | 2.4% | 6.3% | **7.9%** | 6.0% | 56.6% |

- The element loss is weighted (λ_A = 5, positions λ_F = 2): it is averaged over 56 numbers per
  atom and otherwise too small for the model to learn to follow the target.
- For the low target, validity *rises* with guidance. For the rare high target, hits peak at
  w = 2 and then fall as compositional validity collapses (93% → 69%): strong guidance towards
  a rare property pushes into chemistry real compounds avoid. The best guidance strength
  depends on the target.

## Chapter 6: benchmark against published models, and a physical check

### 6a: the standard perov-5 protocol, with error bars

One generated structure per test composition over the **full test set (3,785 crystals)**,
StructureMatcher(stol = 0.5, ltol = 0.3, angle_tol = 10°), RMSD normalised by (V/N)^(1/3), as in
CDVAE, DiffCSP and FlowMM. Three sampling seeds of the saved Chapter 4 model (mean ± std).
Published numbers are from Table 1 of the FlowMM paper (arXiv 2406.04713).

| Method | Match rate (%) ↑ | RMSD ↓ | Strict match, RMSD < 0.1 (%) ↑ |
|---|---|---|---|
| Baseline: random positions, true cell | 34.10 ± 0.52 | 0.445 | 0.0 |
| This project, plain Euler | 59.37 ± 0.47 | 0.329 | 6.2 ± 0.2 |
| **This project + velocity scaling** | **51.18 ± 0.18** | **0.146 ± 0.008** | **27.9 ± 0.9** |
| CDVAE (published) | 45.31 | 0.114 | – |
| DiffCSP (published) | 52.02 | 0.076 | – |
| FlowMM (published) | 53.15 | 0.099 | – |

- **The fair comparison is the velocity-scaling row:** a 4-layer model trained for a few minutes on
  a laptop reaches the same match rate as DiffCSP and FlowMM, but places atoms less precisely
  (RMSD 0.146 vs 0.076–0.099).
- **The plain model's 59% is not a win.** Its RMSD of 0.33 shows most of those matches are rough,
  and random positions already pass 34% of the time. This is why I report the strict match.
- Only structures that pass the 0.5 Å distance check are matched here; FlowMM describes no such
  filter, so if anything these match rates are slightly conservative.
- Run-to-run (sampling) variation is small: ±0.2 to ±0.9 percentage points.

### 6b: relaxing generated crystals with CHGNet

![Chapter 6](figures/ch6b_relax.png)

CHGNet (a machine-learned interatomic potential) relaxes atoms and cell downhill in energy. A
crystal that is already close to a sensible arrangement moves little. 100 crystals per group:

| Group | Atoms moved (median) | Energy drop (median) | Moved < 0.1 Å | Volume change (median) |
|---|---|---|---|---|
| Real test crystals | 0.18 Å | 0.18 eV/atom | 40% | +1.0% |
| Ch4: elements given | 0.68 Å | 0.70 eV/atom | 19% | +2.6% |
| Ch5: elements generated | 0.72 Å | 1.17 eV/atom | 8% | +8.2% |

- **Generated crystals sit about 4× further from a CHGNet minimum than real ones.** The model gets
  the arrangement right but not the exact atom positions, consistent with the higher RMSD in 6a.
- **Generating the elements too (Ch5) is hardest:** the largest energy drop and volume change, so
  the predicted cell size fits the invented composition less well.
- **The real crystals split in two:** many barely move (likely the ideal cubic ones, where symmetry
  makes forces vanish) and the rest move far. Even real perov-5 crystals drop 0.18 eV/atom in
  median, consistent with a set of hypothetical compounds.
- Strict match of the Ch4 crystals falls from 23% to 9% after relaxing, but against *unrelaxed*
  references. A likely cause: a generated crystal slightly off a symmetric reference slides away
  from it, while the exactly symmetric reference would stay put. Comparing against relaxed
  references is the fair next test.

## What I learned

1. **Check results against predictions written down in advance.** Several of my predictions
   were wrong (the time-feature bug, where guidance concentrates points, the anion hypothesis),
   and each wrong prediction taught something.
2. **Always compare with a baseline.** On perov-5 the standard metric gives random structures
   a third of the credit.
3. **Symmetries belong in the architecture.** Periodic features for positions, non-periodic
   features for time, differences instead of absolute positions: the same tool is right or
   wrong depending on the symmetry of the quantity.
4. **Guidance is a trade-off, not a free lunch:** more obedience, less variety, and for rare
   targets less validity.
5. **Benchmark the way the field does, then look deeper.** On the standard protocol the model
   matches published models; the RMSD and the physics check (CHGNet) show where it does not.

## Limitations

- Each model was trained once. Sampling variation was measured (3 seeds, Chapter 6a) but
  training-seed variation was not.
- perov-5 contains polymorphs of the same composition split randomly across train and test,
  which makes its match rate easier than it looks (see "All that structure matches does not
  glitter", NeurIPS 2025, arXiv 2509.12178).
- perov-5 is a combinatorial set of hypothetical cubic perovskites with 5 atoms per cell, so
  results benchmark the method, not real materials discovery. The cell is a single number
  here; general crystals need six lattice parameters and varying atom counts.
- The judge is accurate on real perovskites but may be less so on unusual generated ones.
- Validity is geometric and chemical (distances, charge balance), not thermodynamic stability.
  CHGNet relaxation (6b) is a first physical check, not a stability (convex-hull) analysis.

## Usage

```bash
pip install -r requirements.txt   # torch, numpy, matplotlib, pymatgen, smact (+ chgnet for 6b)

python chapters/ch1_flow_matching_2d.py
python chapters/ch2_conditional_guidance.py
python chapters/ch3_torus.py

# perov-5 data (from the CDVAE repository)
mkdir -p data/perov_5 && cd data/perov_5
for s in train val test; do wget https://raw.githubusercontent.com/txie-93/cdvae/main/data/perov_5/$s.csv; done
cd ../..

python chapters/ch4a_perovskite_data.py      # load, check and draw the data
python chapters/ch4b_crystal_flow.py         # structure prediction: train + evaluate
python chapters/ch4c_where_it_fails.py       # results by group
python chapters/ch5a_judge.py                # property predictor (the judge)
python chapters/ch5b_conditional_crystals.py # property-conditioned generation
python chapters/ch6a_benchmark.py            # standard protocol, full test set, 3 seeds
python chapters/ch6b_relax.py                # CHGNet relaxation of real and generated crystals
```

All figures are written to `figures/`, trained models to `runs/`, benchmark tables to `results/`.

## Layout

```
chapters/
  ch1_flow_matching_2d.py        flow matching, Euler sampling, precision/coverage
  ch2_conditional_guidance.py    labels, classifier-free guidance
  ch3_torus.py                   wrap, torus paths, periodic features (naive vs torus)
  ch4a_perovskite_data.py        perov-5 loading, checks, 3D drawings
  ch4b_crystal_flow.py           message-passing crystal flow, velocity scaling, evaluation
  ch4c_where_it_fails.py         strict match by group
  ch5a_judge.py                  independent heat_ref predictor
  ch5b_conditional_crystals.py   elements + positions + cell, conditioned on heat_ref
  ch6a_benchmark.py              standard perov-5 protocol, 3 seeds, vs published models
  ch6b_relax.py                  CHGNet relaxation of real and generated crystals
figures/                         all plots
results/                         benchmark and relaxation results (.md, .json)
requirements.txt
```
