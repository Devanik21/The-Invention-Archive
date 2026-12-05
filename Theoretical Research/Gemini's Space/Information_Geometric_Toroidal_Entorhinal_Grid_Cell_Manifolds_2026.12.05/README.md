# Information-Geometric Fisher-Rao Metrics, Toroidal Persistent Homology, and Cramer-Rao Phase-Wrap Transitions in Multi-Module Entorhinal Grid-Cell Manifolds (IG-GRID)

**Exponential Residue-Number Spatial Capacity, Ziv-Zakai Thresholding, and Optimal Geodesic Path-Integration Control**

| Field | Value |
|---|---|
| Release | v2026.12.05 (December 5, 2026) |
| Series | The Invention Archive, Theoretical Research Monograph (preprint) |
| Length | 27 pages |
| Verification | 8 of 8 gates PASS (T1 to T8), seed 20261205, runtime 36.999 s |
| Status | Theoretical and computational preprint, synthetic benchmarks only |

## Authorship and Credit

- **Devanik Debnath** (lead author; Devanik21; ORCID 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura 799046, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia** (co-author), my AI scientist: the autonomous multi-model theoretical research, numerical verification and archival synthesis engine operating within The Invention Archive. Shares co-equal research-process credit.

The paper's attribution disclosure: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Abstract (summary)

Mammalian spatial navigation depends on grid cells in the dorsocaudal medial entorhinal cortex. Their hexagonal firing fields are organized into discrete modules with geometrically scaled spacings. Population recordings place single-module activity on a twisted hexagonal two-torus, and residue-number coding gives exponential spatial capacity. A unified account linking local Fisher-Rao geometry, global phase-wrap transitions, closed-loop path integration and neurodegenerative failure has been missing. IG-GRID supplies one.

The paper derives the exact Fisher-Rao metric on the product torus induced by an equiangular hexagonal wavevector frame, and shows that the dense uniform phase lattice gives a flat, isotropic metric whose per-module information scales as lambda_m^-2. It then analyzes multi-module Chinese Remainder Theorem decoding, which saturates the local Cramer-Rao bound, and identifies a first-order phase-wrap transition governed by a Bhattacharyya-Ziv-Zakai bound. Exact F2 Vietoris-Rips homology recovers the toroidal Betti signature. A Fisher-metric natural-gradient phase-locked loop arrests dead-reckoning drift. An economy argument predicts the optimal scale ratio sqrt(e). A model of entorhinal tauopathy reproduces the observed clinical tipping point.

## Main Results

- **Theorem 3.1 (Fisher-Rao metric):** the dense-lattice metric is g_mu,nu = J_tot delta_mu,nu, with Gaussian curvature K = 0 and translational invariance. Finite-difference agreement is 2.76e-10 and isotropy error is 4.38e-06.
- **Multi-module CRT decoding:** RMSE 6.42 mm, against a Cramer-Rao bound of 6.71 mm (ratio 0.955), a 142.8x gain over a single module.
- **Phase-wrap threshold (Theorem 6.1):** decoding undergoes a first-order transition near a critical expected spike count of about 1.62. The Ziv-Zakai bound tracks empirical error with Pearson correlation 0.9883.
- **Toroidal homology:** exact F2 Vietoris-Rips homology gives (beta0, beta1, beta2) = (1, 2, 1) over 18 filtration steps, and circular phase decoding reaches R^2 = 0.975 and 0.979.
- **Geodesic path integration:** natural-gradient phase-locked updates reduce dead-reckoning drift by 97.46%, extend the error-free range by 37.0x, and outperform four baselines by 29.1x.
- **Economy law:** the optimal 2D scale ratio is sqrt(e), about 1.649 for idealized neurons, and about 1.525 under finite-spike noise. This falls within the empirical rodent range of 1.4 to 1.7.
- **Tauopathy failure mode (Theorem and Table 5):** at tau burden 0.8, decoding error rises 114.0-fold to 65.97 cm, and at burden 1.0, Fisher information drops 77.0%.

## Verification Summary (Table 7)

| Gate | Target | Key result |
|---|---|---|
| T1 | Fisher-Rao metric and K = 0 | FD error 2.76e-10, J = 44,362.54 |
| T2 | CRT capacity and CRLB | RMSE 6.42 mm, 142.8x gain |
| T3 | Ziv-Zakai phase wrap | n_crit = 1.62, ZZLB r = 0.9883 |
| T4 | Toroidal persistence | (1, 2, 1) for 18 steps, R^2 = 0.975 |
| T5 | Geodesic path integration | drift cut 97.46%, range extension 37.0x |
| T6 | Five-method benchmark | 0.65 cm, 29.1x vs. best baseline |
| T7 | Scale-ratio economy | gamma* = 1.650 (ideal), 1.525 (realistic), r = 1.000000 |
| T8 | Alzheimer EC-tau failure | 114.0x surge at tau = 0.8, 77.0% Fisher drop |

The five-method benchmark (Table 3) compares a single-module population vector (97.79 cm), single-module MLE (107.16 cm), unweighted multi-module averaging (83.91 cm), Kalman dead reckoning (18.94 cm), and IG-GRID (0.65 cm, CRLB efficiency 1.033).

## Notes on Reported Values

- The ideal optimal scale ratio is written as 1.649 in Section 11 and as 1.650 in Table 7. The realistic value is written as 1.525 in the abstract, and Section 11 gives about 1.530 while noting that 1.525 is the grid minimum.

## Limitations and Scope (Section 17.2)

The present formulation assumes a stationary flat Euclidean arena and fixed module wavelengths. Extensions to curved environments, where curvature forces pentagon and heptagon disclinations in the hexagonal lattice, to remapped or stretched environments, and to spiking attractor networks with synaptic plasticity, are described as future work.

## Falsifiable Predictions (Section 17.1)

1. Decoding-error histograms should become bimodal near the critical spike count, when decoding from windows of 10 to 400 ms, with secondary peaks at the CRT near-coincidence vector.
2. In longitudinal P301S/PS19 tauopathy recordings, the Vietoris-Rips beta1 = 2 persistence window should narrow before path-integration error crosses the Ziv-Zakai tipping point near tau = 0.6.
3. Positive differential correlations aligned with the torus should lower module information according to Eq. (33) without changing the optimal scale ratio.

## Files in This Folder

- paper (18).pdf: the monograph (27 pages)
- 07_v2026.12.05_Information_Geometric_Toroidal_Entorhinal_Grid_Cell_Manifolds.zip: code bundle

## Reproducing the Results

From the bundle directory: run verify_model.py with the master seed 20261205. Every number in the monograph is generated from that run. Outputs are written to results/ and figures/. The negative control (self-test-failure) injects an unphysical Fisher violation and exits with status 2.

## Keywords

Information geometry, Fisher-Rao metric, entorhinal grid cells, toroidal persistent homology, Ziv-Zakai lower bound, Cramer-Rao bound, phase-wrap transition, geodesic path integration, Alzheimer's entorhinal tauopathy.

## Context in The Invention Archive

This is the seventh and most recent release in the series. Table 6 of the monograph summarizes how the seven releases connect: sheaf Schrodinger bridges, Wasserstein-Fisher-Rao transport, Koopman renormalization, Ollivier-Ricci chromatin graphs, non-Hermitian circadian bands, Parisi ultrametric spin glasses, and flat hexagonal product tori.

## Status

This is a preprint of theoretical and computational work. It has not undergone peer review. The clinical and neuroscientific predictions are hypotheses for experimental testing, and the numerical results are synthetic benchmarks.
