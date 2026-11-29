#!/usr/bin/env python3
"""
Synthetic structural-causal-model (SCM) demonstration for:
"Causal AI Foundation Models for Subcellular Organelle Reprogramming".

IMPORTANT: every quantity here is SIMULATED. The coefficients are chosen by
hand to test identification logic (confounding, mediation, proxy error).
Nothing in this file is biological evidence about lysosomes, mitochondria,
inflammation, or aging in humans or animals.

Run:  python3 analysis.py      (writes results/summary.json and figures/*.png)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

SEED = 20261129
N = 2000          # samples per simulated cohort
REPS = 300        # Monte Carlo replications per setting

# ---- hand-chosen structural coefficients (ground truth of the toy SCM) ----
B_L_I = 0.50      # direct effect of lysosomal deficit L on inflammation I
B_L_M = 0.30      # effect of L on mitochondrial dysfunction M
B_M_I = 0.40      # effect of M on I
B_A_L = 0.02      # age (centred at 50) -> L
B_A_M = 0.015     # age -> M
B_A_I = 0.01      # age -> I
B_Z_L = 0.80      # confounder Z -> L
B_Z_I = 0.70      # confounder Z -> I
TOTAL_TRUE = B_L_I + B_L_M * B_M_I   # total effect of do(L) on I = 0.62


def simulate(rng, n, sigma_proxy=None, zs=1.0):
    """Draw one cohort from the toy SCM. zs scales the confounder strength."""
    A = rng.uniform(50.0, 85.0, n)
    Z = rng.normal(0.0, 1.0, n)                     # confounder
    e_L = rng.normal(0.0, 1.0, n)
    e_M = rng.normal(0.0, 1.0, n)
    e_I = rng.normal(0.0, 1.0, n)
    L = B_A_L * (A - 50) + zs * B_Z_L * Z + e_L
    M = B_A_M * (A - 50) + B_L_M * L + e_M
    I = B_L_I * L + B_M_I * M + B_A_I * (A - 50) + zs * B_Z_I * Z + e_I
    W = None
    if sigma_proxy is not None:
        W = Z + rng.normal(0.0, sigma_proxy, n)     # noisy measurement of Z
    return dict(A=A, Z=Z, L=L, M=M, I=I, W=W, e_M=e_M, e_I=e_I)


def ols_coef(y, cols):
    X = np.column_stack([np.ones(len(y))] + list(cols))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def estimators(d):
    """Estimated effect of L on I under different adjustment strategies."""
    y, L, A, Z, M = d["I"], d["L"], d["A"], d["Z"], d["M"]
    out = {
        # no adjustment: confounded by A and Z
        "naive_L_only": ols_coef(y, [L])[1],
        # adjust for observed age only; unobserved Z leaves backdoor open
        "adjust_age_only": ols_coef(y, [L, A])[1],
        # oracle: full backdoor set {A, Z} blocked (ideal, not observable)
        "oracle_backdoor": ols_coef(y, [L, A, Z])[1],
        # over-adjustment: also conditions on mediator M, so only the direct effect remains
        "overadjust_mediator": ols_coef(y, [L, A, Z, M])[1],
    }
    if d["W"] is not None:
        out["proxy_adjusted"] = ols_coef(y, [L, A, d["W"]])[1]
    return out


def do_check(rng, n):
    """Sanity check of intervention semantics: shift L by -1 with noise held fixed."""
    d = simulate(rng, n)
    A, Z, e_M, e_I = d["A"], d["Z"], d["e_M"], d["e_I"]
    L_fact = d["L"]
    L_do = L_fact - 1.0
    M_do = B_A_M * (A - 50) + B_L_M * L_do + e_M
    I_do = B_L_I * L_do + B_M_I * M_do + B_A_I * (A - 50) + B_Z_I * Z + e_I
    return float(np.mean(I_do - d["I"]))


def run():
    rng = np.random.default_rng(SEED)
    store = {}
    for _ in range(REPS):
        d = simulate(rng, N, sigma_proxy=1.0)
        for k, v in estimators(d).items():
            store.setdefault(k, []).append(v)

    summary = {
        "meta": {
            "seed": SEED, "n_per_cohort": N, "replications": REPS,
            "note": "Synthetic SCM only. Not biological evidence.",
        },
        "ground_truth": {
            "direct_effect_L_to_I": B_L_I,
            "mediated_effect_via_M": B_L_M * B_M_I,
            "total_effect_do_L_on_I": TOTAL_TRUE,
        },
        "estimators_proxy_sigma_1": {},
        "proxy_sweep": {},
        "intervention_check": {},
    }
    for k, vals in store.items():
        arr = np.array(vals)
        summary["estimators_proxy_sigma_1"][k] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)),
            "bias_vs_total_effect": float(arr.mean() - TOTAL_TRUE),
            "bias_vs_direct_effect": float(arr.mean() - B_L_I),
        }

    # Proxy-reliability sweep: how much residual confounding remains
    sweep_sigmas = [0.0, 0.5, 1.0, 2.0, 4.0]
    for s in sweep_sigmas:
        vals = []
        for _ in range(REPS):
            d = simulate(rng, N, sigma_proxy=s)
            vals.append(estimators(d)["proxy_adjusted"])
        arr = np.array(vals)
        summary["proxy_sweep"][str(s)] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)),
            "bias_vs_total_effect": float(arr.mean() - TOTAL_TRUE),
        }
    sweep_raw = {s: [] for s in sweep_sigmas}
    rng2 = np.random.default_rng(SEED + 1)
    for s in sweep_sigmas:
        for _ in range(REPS):
            d = simulate(rng2, N, sigma_proxy=s)
            sweep_raw[s].append(estimators(d)["proxy_adjusted"])

    # Intervention semantics check: mean change in I under do(L-1), noise held fixed
    checks = [do_check(np.random.default_rng(SEED + 10 + i), N) for i in range(20)]
    summary["intervention_check"] = {
        "mean_change_in_I_under_do_L_minus_1": float(np.mean(checks)),
        "expected": -TOTAL_TRUE,
    }

    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary, store, sweep_raw


def run_extra(rng_seed=SEED + 100):
    """Confounding-strength sweep and sample-size sweep (appended to summary)."""
    rng = np.random.default_rng(rng_seed)
    zs_vals = [0.0, 0.5, 1.0, 1.5]
    conf = {}
    for zs in zs_vals:
        naive, oracle = [], []
        for _ in range(REPS):
            d = simulate(rng, N, zs=zs)
            naive.append(ols_coef(d["I"], [d["L"]])[1])
            oracle.append(ols_coef(d["I"], [d["L"], d["A"], d["Z"]])[1])
        conf[str(zs)] = {"naive_mean": float(np.mean(naive)),
                         "naive_bias": float(np.mean(naive) - TOTAL_TRUE),
                         "oracle_mean": float(np.mean(oracle)),
                         "oracle_bias": float(np.mean(oracle) - TOTAL_TRUE)}
    n_vals = [250, 1000, 4000]
    samp = {}
    for n in n_vals:
        ests = []
        for _ in range(REPS):
            d = simulate(rng, n)
            ests.append(ols_coef(d["I"], [d["L"], d["A"], d["Z"]])[1])
        samp[str(n)] = {"oracle_mean": float(np.mean(ests)),
                        "oracle_sd": float(np.std(ests, ddof=1))}
    return {"confounding_sweep": conf, "sample_size_sweep": samp}


def fig_extra(extra):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), dpi=150)
    zs = sorted(extra["confounding_sweep"].keys(), key=float)
    xs = [float(z) for z in zs]
    axes[0].plot(xs, [extra["confounding_sweep"][z]["naive_mean"] for z in zs],
                 "o-", color="black", lw=1, label="naive")
    axes[0].plot(xs, [extra["confounding_sweep"][z]["oracle_mean"] for z in zs],
                 "s--", color="gray", lw=1, label="oracle (A, Z)")
    axes[0].axhline(TOTAL_TRUE, color="black", ls=":", lw=0.8)
    axes[0].set_xlabel("confounder strength multiplier", fontsize=7.5)
    axes[0].set_ylabel("estimated effect of L on I", fontsize=7.5)
    axes[0].legend(fontsize=6.5); axes[0].tick_params(labelsize=7)
    ns = sorted(extra["sample_size_sweep"].keys(), key=int)
    axes[1].errorbar([int(n) for n in ns],
                     [extra["sample_size_sweep"][n]["oracle_mean"] for n in ns],
                     yerr=[extra["sample_size_sweep"][n]["oracle_sd"] for n in ns],
                     marker="o", capsize=3, color="black", lw=1)
    axes[1].axhline(TOTAL_TRUE, color="gray", ls="--", lw=0.8)
    axes[1].set_xscale("log"); axes[1].set_xlabel("cohort size N (log scale)", fontsize=7.5)
    axes[1].set_ylabel("oracle estimate (mean, SD)", fontsize=7.5)
    axes[1].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_extra_sweeps.png"))
    plt.close(fig)


def fig_dag():
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=150)
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
    BW, BH = 2.2, 0.8
    nodes = {
        "Z": (5.0, 5.2, "Confounder Z\n(unobserved)", True),
        "W": (8.6, 5.2, "Proxy W", False),
        "L": (1.6, 2.8, "Lysosomal\ndeficit L", False),
        "M": (5.0, 2.8, "Mito. dysfunction M", False),
        "I": (8.4, 2.8, "Inflammation I", False),
        "A": (1.4, 0.9, "Age A", False),
    }
    pos = {}
    for key, (x, y, label, dashed) in nodes.items():
        pos[key] = (x, y)
        ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH,
                     boxstyle="round,pad=0.04", fc="white", ec="black",
                     ls="--" if dashed else "-", lw=1.1))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.8)

    def clip(c, v):
        """Point on the box border of centre c, in direction v."""
        c = np.array(c, dtype=float); v = np.array(v, dtype=float)
        tx = (BW / 2 + 0.05) / abs(v[0]) if v[0] != 0 else np.inf
        ty = (BH / 2 + 0.05) / abs(v[1]) if v[1] != 0 else np.inf
        return c + v * min(tx, ty)

    def arrow(a, b, ls="-", rad=0.0, label=None, lpos=None):
        c0, c1 = np.array(pos[a]), np.array(pos[b])
        d = c1 - c0
        p0 = clip(c0, d)
        p1 = clip(c1, -d)
        ap = FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="-|>", mutation_scale=11,
                             lw=1.0, color="black", linestyle=ls,
                             connectionstyle="arc3,rad=%s" % rad,
                             shrinkA=0, shrinkB=0)
        ax.add_patch(ap)
        if label:
            lx, ly = lpos
            ax.text(lx, ly, label, fontsize=7, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.5))

    arrow("A", "L", label="0.02", lpos=(1.0, 1.85))
    arrow("A", "M", label="0.015", lpos=(3.4, 1.55))
    arrow("A", "I", label="0.01", lpos=(6.4, 1.2))
    arrow("Z", "L", label="0.80", lpos=(3.2, 4.25))
    arrow("Z", "I", label="0.70", lpos=(6.8, 4.25))
    arrow("L", "M", label="0.30", lpos=(4.3, 3.05))
    arrow("M", "I", label="0.40", lpos=(6.7, 3.05))
    arrow("L", "I", rad=-0.35, label="direct 0.50", lpos=(5.0, 4.05))
    arrow("Z", "W", ls="--", label=None)
    ax.text(0.2, 0.15, "Total effect of do(L) on I = 0.50 + 0.30 x 0.40 = 0.62",
            fontsize=8, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dag.png"))
    plt.close(fig)


def fig_framework():
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    boxes = [
        (0.3, 5.2, 9.4, 1.4, "Module 1: Multi-scale organelle state encoder",
         "lysosomal metabolomics, proteomics, mito. readouts, organelle morphology"),
        (0.3, 3.3, 9.4, 1.4, "Module 2: Cross-scale graph network",
         "nodes = organelle states, cell neighbourhoods, tissue regions;\nedges = known biology, learned elsewhere with sparsity"),
        (0.3, 1.4, 4.5, 1.5, "Module 3: Causal layer",
         "structural model; back-door and\nmediator checks; interventional loss"),
        (5.2, 1.4, 4.5, 1.5, "Module 4: Target design + safety screen",
         "candidate RNA or small molecules;\noff-target and oncogenic-risk filters"),
    ]
    for x, y, w, h, title, sub in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                    fc="#f4f4f4", ec="black", lw=1.0))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=8.5, weight="bold")
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=6.8, linespacing=1.3)
    ax.add_patch(FancyArrowPatch((5.0, 5.2), (5.0, 4.7), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.0))
    ax.add_patch(FancyArrowPatch((2.5, 3.3), (2.5, 2.9), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.0))
    ax.add_patch(FancyArrowPatch((7.5, 3.3), (7.5, 2.9), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.0))
    ax.text(5.0, 0.6, "Human-facing use requires IRB approval, preclinical validation, and clinical trials.",
            ha="center", fontsize=7.5, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_framework.png"))
    plt.close(fig)


def fig_estimators(store):
    labels = ["naive_L_only", "adjust_age_only", "oracle_backdoor",
              "overadjust_mediator", "proxy_adjusted"]
    names = ["naive", "age only", "oracle\n(A,Z)", "over-adj.\n(+M)", "proxy W\n(sigma=1)"]
    data = [store[k] for k in labels]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    ax.boxplot(data, showfliers=False)
    ax.axhline(TOTAL_TRUE, color="black", ls="--", lw=1, label="true total effect 0.62")
    ax.axhline(B_L_I, color="gray", ls=":", lw=1, label="true direct effect 0.50")
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("estimated effect of L on I", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_estimators.png"))
    plt.close(fig)


def fig_proxy(sweep_raw):
    xs = sorted(sweep_raw.keys())
    means = [np.mean(sweep_raw[s]) for s in xs]
    sds = [np.std(sweep_raw[s], ddof=1) for s in xs]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
    ax.errorbar(xs, means, yerr=sds, marker="o", capsize=3, lw=1, color="black")
    ax.axhline(TOTAL_TRUE, color="gray", ls="--", lw=1)
    ax.set_xlabel("proxy measurement noise sigma (0 = perfect proxy of Z)", fontsize=8)
    ax.set_ylabel("estimate with proxy adjustment", fontsize=8)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_proxy_sweep.png"))
    plt.close(fig)


def fig_timeline():
    events = [
        ("2024-12", "AgeXtend platform\n(Nature Aging)"),
        ("2025-01", "Brain-wide aging atlas\n(Nature, mouse)"),
        ("2026-04", "BHARAT cohort paper\n(Aging-US)"),
        ("2026-07", "Lysosomal metabolite clock\n(Science)"),
        ("2026-09", "Rentosertib proteomic\nclocks (Nat. Biotech.)"),
        ("2026-10", "SRSF1 screen\n(Nature Aging)"),
    ]
    xs = list(range(len(events)))
    fig, ax = plt.subplots(figsize=(6.6, 2.6), dpi=150)
    ax.axhline(0, color="black", lw=1)
    for x, (d, t) in zip(xs, events):
        ax.plot(x, 0, "o", color="black", ms=5)
        above = (x % 2 == 0)
        ax.text(x, 0.3 if above else -0.3, d + "\n" + t, ha="center",
                va="bottom" if above else "top", fontsize=6.5)
    ax.set_xlim(-0.6, len(events) - 0.4); ax.set_ylim(-1.3, 1.3); ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_timeline.png"))
    plt.close(fig)


if __name__ == "__main__":
    summary, store, sweep_raw = run()
    extra = run_extra()
    summary.update(extra)
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    fig_extra(extra)
    fig_dag()
    fig_framework()
    fig_estimators(store)
    fig_proxy(sweep_raw)
    fig_timeline()
    print(json.dumps(summary, indent=2))
