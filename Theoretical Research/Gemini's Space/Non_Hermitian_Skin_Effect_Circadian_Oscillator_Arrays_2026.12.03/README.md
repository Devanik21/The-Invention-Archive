# Non-Hermitian Skin Effect and Exceptional-Point Phase Transitions in Coupled SCN Circadian Oscillator Arrays (NH-SCN)

**Hatano-Nelson Imaginary Gauge Transformations, Complex-Spectral Winding Numbers, and Optimal Photonic Phase-Resetting Control of Jet-Lag Desynchronization**

| Field | Value |
|---|---|
| Release | v2026.12.03 (December 3, 2026) |
| Series | The Invention Archive, Theoretical Research (preprint) |
| Length | 30 pages |
| Verification | 8 of 8 gates PASS, seed 20261203 |
| Status | Theoretical and computational preprint, synthetic benchmarks only |

## Authorship and Credit

- **Devanik Debnath** (Devanik21; ORCID 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura 799046, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

The paper's attribution disclosure: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Abstract (summary)

The mammalian master clock in the suprachiasmatic nucleus (SCN) contains roughly 2 x 10^4 neuronal oscillators in two asymmetric compartments: a retinorecipient ventrolateral core rich in VIP-positive neurons, and a dorsomedial shell rich in AVP-positive neurons. Symmetric (Hermitian) Kuramoto models of SCN coupling do not explain why circadian phase waves travel unidirectionally from core to shell without backward contamination, or why Vip knockout mice lose circadian coherence.

NH-SCN models the core-to-shell lattice with a non-reciprocal Hatano-Nelson Jacobian. Forward VIP coupling is J_fwd = 1.69 per day and backward GABA/AVP feedback is J_bwd = 0.49 per day. The paper uses the Yao-Wang imaginary gauge S = diag(1, r, ..., r^(N-1)) with r = sqrt(J_fwd/J_bwd) = 1.8571 to show that the open-boundary Jacobian is similar to a real symmetric Toeplitz operator. It then analyzes the point-gap winding and the generalized Brillouin zone, an exceptional-point transition in a two-compartment core-shell bilayer, the resolvent asymmetry that isolates the core from back-action, and an optimal photonic phase-resetting controller for an 8-hour jet-lag shift.

## Main Results

- **Theorem 3.1 (imaginary gauge symmetrization and shell skin localization):** the gauge-symmetrized Jacobian is real symmetric (Frobenius asymmetry 1.03e-15), and open-boundary eigenmodes accumulate at the dorsomedial shell with skin length xi_skin = 1.6154.
- **Theorem 4.1 (point-gap winding and GBZ):** periodic-boundary spectrum winds with w = -1 around the reference energy E_B = -2.43 per day, and the open-boundary spectrum collapses onto the real axis, which is the generalized Brillouin zone circle |beta| = r.
- **Theorem 5.1 (core-shell exceptional point):** the EP occurs at Delta_omega_EP = 1.8200 rad/day with square-root Puiseux splitting (measured exponent 0.5003) and eigenvector coalescence.
- **Theorem 6.1 (directional resolvent isolation):** the steady-state resolvent gives 376.38 dB of core-to-shell isolation for N = 36 oscillators, with back-action |G_1,36(0)| = 1.16e-22.
- **Optimal jet-lag control:** GBZ-preconditioned photonic control re-entrains the 36-oscillator array in 1.20 days, versus 7.22 days for reciprocal diffusive coupling (6.02x faster), and reduces cumulative desynchronization action by 82.55%.

## Verified Benchmark Results (Table 3)

| Gate | Tier | Result |
|---|---|---|
| T1 Imaginary gauge symmetrization | P1 | asymmetry 1.03e-15, eigenvalue match 2.66e-15, r = 1.8571 |
| T2 Spectral winding and GBZ | P1 | w(E_B) = -1.000000, PBC ellipse area 8.218 |
| T3 Exceptional point (PT) | P1/P2 | Delta_omega_EP = 1.8200, Puiseux alpha = 0.5003, overlap 1.000000 |
| T4 Directional resolvent | P2 | isolation 376.38 dB, error 4.04e-15 |
| T5 Optimal jet-lag control | P2 | T_opt = 1.20 d, action reduction 82.55% |
| T6 Five-method benchmark | P2/P3 | R_sync(day 2) = 1.0000 |
| T7 Skin-disorder scaling | P3 | IPR and Hermitian-slope checks, r = -0.99997 |
| T8 Vip knockout melt | Guardrail | w_KO = 0, R_sync^KO = 0.1677 < 0.35 |

The five-method benchmark (Table 5) compares: reciprocal diffusive Kuramoto (7.22 d, 0.00 dB isolation), passive non-reciprocal Hatano-Nelson (6.58 d, 376.38 dB), global bang-bang light pulse (3.84 d, 18.40 dB), Hermitian Fiedler eigenmode control (2.96 d, 24.50 dB), and the NH-SCN GBZ-adjoint controller (1.20 d, 376.38 dB).

## Notes on Reported Values

The manuscript contains some inconsistencies that a reader should check:

- The asymptotic skin IPR is written as 0.5534 in the abstract and in the Figure 8 caption. Equation (18), Table 6 and the verification gate give (r^2 - 1)/(r^2 + 1) = 0.550459, which is the value recomputed here. The verification gate T7 uses 0.5534 as its target, while its measured values are 0.5505.
- Figure 1 caption and the Table 3 summary use w = -1, but the title of Figure 3(a) reads w = 1.000000. The text and tables use w = -1.

## Limitations and Failure Modes (Section 15.1)

1. Vip knockout reciprocal collapse (gate T8): when core-to-shell VIP coupling vanishes, the point gap closes and phase desynchronization follows.
2. Non-physical negative coupling is rejected by a guardrail that exits with status 2.
3. Large-amplitude nonlinear phase slips (near anti-phase) are outside the linearized gauge analysis, so full nonlinear Kuramoto-Sakaguchi integration is needed in that regime.

## Falsifiable Predictions (Section 15.2)

1. Localized ChR2 pulses in the ventrolateral core versus the dorsomedial shell in Per2::Luc slices should show an asymmetry above 40 dB that collapses to 0 dB with the VPAC2 antagonist PG 99-465.
2. Near the light-induced rhythm-splitting threshold, the core-shell beat frequency should scale as a square-root power law rather than a linear Hopf law.

## Files in This Folder

- NHSCNv2026.12.03paper.pdf: the manuscript (30 pages)
- 05_v2026.12.03_Non_Hermitian_Skin_Effect_Circadian_Oscillator_Arrays.zip: code bundle

## Reproducing the Results

From the bundle directory: python3 -B verify_model.py --output-dir . The guardrail test is python3 -B verify_model.py --self-test-failure (exits with status 2). Seed: 20261203. The full pipeline runs in about 0.02 seconds.

## Keywords

Non-Hermitian skin effect, Hatano-Nelson model, exceptional points, generalized Brillouin zone, complex-spectral winding number, suprachiasmatic nucleus, circadian rhythms, VIP, non-reciprocal phase transitions, jet-lag optimal control.

## Context in The Invention Archive

This release applies the non-Hermitian band theory of earlier work to a biological clock, and it is the basis of the Hatano-Nelson comparisons in the grid-cell analysis of v2026.12.05.

## Status

This is a preprint of theoretical and computational work. It has not undergone peer review, and its numerical results are synthetic verification benchmarks. The biological predictions are hypotheses for experimental testing.
