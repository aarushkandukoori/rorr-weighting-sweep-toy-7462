"""Entry point for a toy illustration on synthetic data.

Question asked by the toy: if every unit shares one nonlinear
dose-response curve, does a residuals-on-residuals regression (RORR) of
outcome on a continuous treatment recover the average causal derivative
(ACD)? The demo sweeps one design knob, c, which sets how the sd of the
treatment given the covariate changes with the covariate. It does this
for Gaussian and for right-skewed treatment noise.

Inspired by Lal et al., Estimating Representative Causal Effects with
Double Machine Learning (arXiv:2506.07462). This toy does not reproduce
or test anything from that paper. It only shows what this setup does.

Run from the repo root:  python3 src/run_demo.py
Needs only the Python standard library. Matplotlib is used if present.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import toy_model as tm  # noqa: E402
from plotting import save_figure  # noqa: E402

SEED = 7
N_SIM = 20000                                  # units per simulated sample
C_POP = [-3.0 + 0.5 * i for i in range(13)]    # fine grid, population curve
C_SIM = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]  # coarse grid, simulation
K_NOISE = 300                                  # quantile grid size
KINDS = ("gauss", "skew")


def r4(v):
    """Round to 4 decimals for the JSON file."""
    return round(v, 4)


def main():
    t0 = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Population values on a fine c grid (numerical integration).
    pop = {}
    for kind in KINDS:
        z = tm.noise_grid(kind, K_NOISE)
        pop[kind] = [tm.population(c, z) for c in C_POP]
    gap = {k: [p["rorr"] - p["acd"] for p in pop[k]] for k in KINDS}
    wpart = {k: [p["vw"] - p["acd"] for p in pop[k]] for k in KINDS}

    # 2. Finite-sample cross-fitted RORR on simulated data.
    #    One seed per noise kind, reused across c (common random numbers).
    sim = {k: [tm.simulate_gap(c, k, N_SIM, SEED + j) for c in C_SIM]
           for j, k in enumerate(KINDS)}

    i0, im, ip = C_POP.index(0.0), 0, len(C_POP) - 1
    s0, sp = C_SIM.index(0.0), len(C_SIM) - 1
    # With Gaussian noise, Stein's lemma says rorr equals vw. Check it.
    stein = max(abs(p["rorr"] - p["vw"]) for p in pop["gauss"])

    # 3. Plain-text summary.
    print("Toy illustration on synthetic data. One dose-response curve,")
    print("f(t) = 2 tanh(t), shared by every unit.")
    print("gap = RORR estimand minus average causal derivative (ACD)")
    print("c = how fast the sd of T given X grows with X (0 means constant)")
    print()
    print("   c   gauss_pop  gauss_sim   skew_pop  skew_wpart   skew_sim")
    for j, c in enumerate(C_SIM):
        i = C_POP.index(c)
        print("%+5.1f   %+8.4f   %+8.4f   %+8.4f    %+8.4f   %+8.4f" % (
            c, gap["gauss"][i], sim["gauss"][j], gap["skew"][i],
            wpart["skew"][i], sim["skew"][j]))
    print()
    print("ACD at c = 0, Gaussian noise: %.4f" % pop["gauss"][i0]["acd"])
    print("Largest |rorr - variance weighted slope|, Gaussian: %.5f" % stein)
    print("Skewed noise, c = 0: gap %+.4f = weighting part %+.4f"
          " + evaluation point part %+.4f" % (
              gap["skew"][i0], wpart["skew"][i0],
              gap["skew"][i0] - wpart["skew"][i0]))

    # 4. Figure.
    spec = {
        "title": "RORR gap vs heteroskedasticity (synthetic data)",
        "xlabel": "c (how fast the sd of T given X grows with X)",
        "ylabel": "RORR estimand minus ACD",
        "series": [
            {"label": "Gauss, population", "x": C_POP, "y": gap["gauss"],
             "style": "solid", "marker": None},
            {"label": "Gauss, cross-fit sim", "x": C_SIM, "y": sim["gauss"],
             "style": "none", "marker": "o"},
            {"label": "Skewed, population", "x": C_POP, "y": gap["skew"],
             "style": "dashed", "marker": None},
            {"label": "Skewed, weighting part only", "x": C_POP,
             "y": wpart["skew"], "style": "dotted", "marker": None},
            {"label": "Skewed, cross-fit sim", "x": C_SIM, "y": sim["skew"],
             "style": "none", "marker": "^"},
        ],
    }
    backend = save_figure(spec, os.path.join(out_dir, "figure.png"))

    # 5. Flat results file (12 keys).
    results = {
        "seed": SEED,
        "n_sim": N_SIM,
        "acd_gauss_c0": r4(pop["gauss"][i0]["acd"]),
        "gap_gauss_c0": r4(gap["gauss"][i0]),
        "gap_gauss_cm3": r4(gap["gauss"][im]),
        "gap_gauss_cp3": r4(gap["gauss"][ip]),
        "simgap_gauss_c0": r4(sim["gauss"][s0]),
        "simgap_gauss_cp3": r4(sim["gauss"][sp]),
        "gap_skew_c0": r4(gap["skew"][i0]),
        "wpart_skew_c0": r4(wpart["skew"][i0]),
        "epart_skew_c0": r4(gap["skew"][i0] - wpart["skew"][i0]),
        "plot_backend": backend,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("Wrote results/results.json and results/figure.png (%s) in %.1f s"
          % (backend, time.time() - t0))


if __name__ == "__main__":
    main()
