# Higher-Order Topological Synchronization, Hodge–Laplacian Spectral Decomposition, Dirac Cross-Order Explosive Transitions, and Optimal Variational Control of Coupled Simplicial Kuramoto Dynamics (`HOTS-SKD`)

**Release:** `v2026.12.19` · **Monograph #13 in *The Invention Archive*** · **Author:** Devanik Debnath ([ORCID 0009-0001-8310-6921](https://orcid.org/0009-0001-8310-6921), NIT Agartala `ECE '26`)

## Overview

Higher-order oscillatory networks carry dynamical phases on oriented edges (1-simplices) and triangular plaquettes (2-simplices) governed by the Hodge 1-Laplacian $L_1 = B_1^\top B_1 + B_2 B_2^\top$ and the discrete topological Dirac operator $\mathcal{D}$. This monograph establishes six closed-form theorems and verifies them across eight deterministic gates (`T1`–`T8`, `SEED = 20261219`) on an explicit two-hole 2D simplicial complex ($N_0=20, N_1=41, N_2=20, \beta_1=2, \chi=-1$).

## Core Mathematical Results

1. **Boundary Nilpotency & Discrete Hodge Decomposition (Theorem 1, Gate `T1`):**

$$
B_1 B_2 = 0, \qquad L_1 = L_1^{\downarrow} + L_1^{\uparrow} = B_1^\top B_1 + B_2 B_2^\top, \qquad \mathcal{C}^1 = \mathrm{im}(B_1^\top) \oplus \mathrm{im}(B_2) \oplus \ker(L_1)
$$

Verified to exact floating-point zero ($\|B_1 B_2\|_F = 0.0$, $\|L_1^{\downarrow} L_1^{\uparrow}\|_F = 0.0$), exact $\beta_1 = 2$, and Parseval residual $4.263 \times 10^{-14}$.

2. **Exact Algebraic Hodge Decoupling (Theorem 2, Gate `T2`):**

$$
\dot{\theta}^{[-]} = B_1 \omega - \sigma_1 L_0 \sin(\theta^{[-]}), \qquad \dot{\theta}^{[+]} = B_2^\top \omega - \sigma_2 L_2^{\downarrow} \sin(\theta^{[+]}), \qquad \theta_H(t) = \theta_H(0) + t\,P_{\mathrm{harm}}\omega
$$

Verified to $\le 2.581 \times 10^{-11}$ across gradient, curl, and harmonic trajectories.

3. **Topological Dirac Supersymmetry & Chiral Pairing (Theorem 3, Gate `T3`):**

$$
\mathcal{D} = \begin{pmatrix} 0 & B_1 \\ B_1^\top & 0 \end{pmatrix}, \qquad \mathcal{D}^2 = \mathrm{diag}(L_0, L_1^{\downarrow}), \qquad \{\mathcal{D}, \Gamma\} = 0
$$

Verified with $0.0$ supersymmetry/chiral error, $7.550 \times 10^{-15}$ $\pm\lambda$ pairing error, and exact $23$ zero modes.

4. **Explosive Adaptive Hysteresis (Theorem 4, Gate `T4`) & Dirac Rhythmicity (Theorem 5, Gate `T5`):**
   - **$13.72\times$ hysteresis amplification** ($\mathcal{H}_{\mathrm{adapt}} = 2.4936$ vs. $0.1817$, max bistable gap $0.8536$).
   - Emergent Dirac rhythmic collective oscillations ($\bar{R}_0 = 0.6994$, $\Delta R_0 = 0.3401$, dominant peak $f^* = 0.2494\,\mathrm{Hz}$).

5. **Dual-Hodge Variational Optimal Control (Theorem 6, Gates `T6`–`T7`) & Betti-1 Lesion Protection (Gate `T8`):**
   - Overcomes the algebraic curl-blindness of node-only control ($B_2^\top B_1^\top = 0$), reducing residual synchrony by **$-93.41\%$** vs. uncontrolled lock-in and **$8.386\times$** vs. node-only Kuramoto control (**Rank #1** across 5 strategies).
   - **Exact $100.0\%$ harmonic Betti-1 loop fidelity** under $50\%$ random 2-simplex lesions ($49.0\%$ curl retention).

## Verification Summary (`SEED = 20261219`)

| Gate | Verification Domain | Verified Metric | Status |
| :--- | :--- | :--- | :--- |
| `T1` | Hodge & Parseval Identity | $\|B_1 B_2\|_F = 0.0$, Parseval err $4.263\times 10^{-14}$, $\beta_1=2$ | **PASS** |
| `T2` | Algebraic Hodge Decoupling | Max residual $2.581\times 10^{-11}$, harmonic $1.463\times 10^{-14}$ | **PASS** |
| `T3` | Dirac Supersymmetry | $\mathcal{D}^2$ err $0.0$, $\pm\lambda$ err $7.550\times 10^{-15}$, $23$ zero modes | **PASS** |
| `T4` | Explosive Hysteresis | $\mathcal{H} = 2.4936$ ($13.72\times$ uncoupled), gap $0.8536$ | **PASS** |
| `T5` | Dirac Rhythmic Phase | $\bar{R}_0 = 0.6994$, $\Delta R_0 = 0.3401$, $f^* = 0.2494\,\mathrm{Hz}$ | **PASS** |
| `T6` | Variational Control | $\bar{R}: 0.986 \to 0.065$ ($-93.41\%$ vs unc., $-88.08\%$ vs node) | **PASS** |
| `T7` | 5-Strategy Benchmark | Rank #1 HOTS-SKD ($8.386\times$ vs node, $15.176\times$ vs unc.) | **PASS** |
| `T8` | Lesion Resilience | $100.0\%$ harmonic fidelity at $p=0.50$ ($49.0\%$ curl) | **PASS** |

## Reproduction

```bash
python3 -B verify_model.py
python3 -B verify_model.py --self-test-failure   # Expected exit code: 2
python3 -B deploy.py --check-only --self-test
```

## Research-Process Attribution Disclosure

Co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.
