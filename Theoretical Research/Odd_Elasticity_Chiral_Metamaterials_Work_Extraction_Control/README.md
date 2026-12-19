# Odd Elasticity, Non-Hermitian Chiral Phononic Metamaterials, Exceptional-Point Wave Transitions, and Optimal Variational Control of Active Work-Extracting Mechanical Cycles (`OE-CPM`)

**Release:** `v2026.12.18` · **Monograph #12 in *The Invention Archive*** · **Author:** Devanik Debnath ([ORCID 0009-0001-8310-6921](https://orcid.org/0009-0001-8310-6921), NIT Agartala `ECE '26`)

## Overview

Active chiral solids and robotic metamaterials break Maxwell–Betti reciprocity ($C_{ijkl} \neq C_{klij}$) through an antisymmetric odd elastic modulus $K^o$, enabling non-conservative mechanical work extraction along closed strain cycles, overdamped wave propagation beyond a second-order Exceptional Point, and non-Hermitian skin amplification. This monograph establishes six closed-form theorems and verifies them across eight deterministic computational gates (`T1`–`T8`, `SEED = 20261218`).

## Core Mathematical Results

1. **Exact Stokes Work-Area Invariant (Theorem 1, Gate `T1`):**

$$
W_{\mathrm{ext}}(\Gamma) = -\oint_{\Gamma} \bigl(\sigma_1\,ds_1 + \sigma_2\,ds_2\bigr) = 4 K^o \,\mathrm{Area}(\Omega)
$$

Verified across 17 odd moduli with maximum residual $3.553 \times 10^{-15}$ and exact shear-modulus invariance ($0.0$).

2. **Overdamped Exceptional Point & Puiseux Splitting (Theorem 2, Gate `T2`):**

$$
\lambda_{\pm}(k) = -k^2 \left(\mu + \frac{B}{2}\right) \pm k^2 \sqrt{\left(\frac{B}{2}\right)^2 - (K^o)^2}
$$

Exact EP at $K^o_c = B/2 = 2.0$, verified Puiseux square-root exponent $0.50018$, and wave frequency $\Omega = 3.4641$ at $K^o = 2 K^o_c$.

3. **Hatano–Nelson Odd-Spring Winding & Skin Isolation (Theorem 3, Gate `T3`):**

$$
W = \frac{1}{2\pi i} \int_0^{2\pi} \frac{d}{dq} \ln\bigl(E(q) - E_{\mathrm{ref}}\bigr)\,dq = +1, \qquad \xi^{-1} = \frac{1}{2} \ln\left(\frac{1 + \delta}{1 - \delta}\right)
$$

Verified for $N = 24$, $\delta = 0.45$ with winding $|W| = 1.0$, real OBC spectrum (`max_imag = 0.0`), $\xi^{-1} = 0.4847$, and $193.66\,\mathrm{dB}$ unidirectional isolation.

4. **Viscous Maximum-Power Theorem & Universal 50% Efficiency (Theorem 4, Gate `T4`):**

$$
\omega^\star = \frac{K^o}{\eta}, \qquad P_{\max} = \frac{(K^o)^2 R^2}{\eta}, \qquad \eta_{\mathrm{EMP}} = \frac{P_{\mathrm{net}}(\omega^\star)}{P_{\mathrm{odd}}(\omega^\star)} = \frac{1}{2}
$$

Verified at $\omega^\star = 2.500000$, $P_{\max} = 7.500000$, and $|\eta_{\mathrm{EMP}} - 0.5| = 1.328 \times 10^{-9}$.

5. **Supercritical Hopf Odd-Elastic Engine (Theorem 5, Gate `T5`):**

$$
R_{\mathrm{LC}} = \sqrt{\frac{\gamma_{\mathrm{act}} - \mu}{\beta}}, \qquad \Omega_{\mathrm{LC}} = -K^o
$$

6. **Variational Optimal Control Under Anisotropic Viscosity (Theorem 6, Gates `T6`–`T7`) & Disorder Rescue (Gate `T8`):**
   - **+80.03% higher net harvested power** ($5.3560$ vs. $2.9750$, $1.800\times$ gain; efficiency $67.97\%$ vs. $61.98\%$), ranking **#1** across 5 strategies.
   - **158.54$\times$** (at $p = 0.30$) and **151.23$\times$** (at $p = 0.50$) topological waveguide rescue when passive reciprocal waveguides suffer **100.0%** transmission collapse.

## Verification Summary (`SEED = 20261218`)

| Gate | Verification Domain | Key Verified Metric | Status |
| :--- | :--- | :--- | :--- |
| `T1` | Stokes Work-Area Invariant | Residual $3.553\times 10^{-15}$, $\mu$-invariance $0.0$ | **PASS** |
| `T2` | Overdamped EP & Puiseux Splitting | $K^o_c = 2.0$, Puiseux exponent $0.50018$ | **PASS** |
| `T3` | Hatano–Nelson Skin Effect | $|W| = 1.0$, $193.66\,\mathrm{dB}$ isolation | **PASS** |
| `T4` | Viscous Maximum-Power Theorem | $\omega^\star = 2.5$, $P_{\max} = 7.5$, $\eta_{\mathrm{EMP}} = 50.00\%$ | **PASS** |
| `T5` | Supercritical Hopf Limit Cycle | $\gamma_c = 1.0$, $R_{\mathrm{LC}} = 1.224745$, $\Omega_{\mathrm{LC}} = 3.5$ | **PASS** |
| `T6` | Variational Optimal Control | $+80.03\%$ net power, $67.97\%$ efficiency | **PASS** |
| `T7` | 5-Strategy Harvesting Benchmark | Rank #1 OE-CPM ($1.800\times$ circular power) | **PASS** |
| `T8` | Structural Bond Disorder Rescue | $100.0\%$ passive collapse; $151.23\times$ rescue ($p=0.50$) | **PASS** |

## Reproduction

```bash
python3 -B verify_model.py
python3 -B verify_model.py --self-test-failure   # Expected exit code: 2
python3 -B deploy.py --check-only --self-test
```

## Research-Process Attribution Disclosure

Co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.
