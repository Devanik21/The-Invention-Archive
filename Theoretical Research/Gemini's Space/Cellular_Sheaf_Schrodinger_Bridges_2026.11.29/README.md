# Cellular Sheaf Schrodinger Bridges (CSSB)

**Reversing Topological Cohomology Drift in Spatial Tissue Networks via Hodge-Constrained Entropic Optimal Transport**

| Field | Value |
|---|---|
| Release | v2026.11.29 (November 29, 2026) |
| Series | The Invention Archive, Theoretical Research (preprint) |
| Length | 35 pages |
| Verification | 8 of 8 gates PASS, seed 20261129 |
| Status | Theoretical and computational preprint, synthetic benchmarks only |

## Authorship and Credit

- **Devanik Debnath** (Devanik21; ORCID 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

The paper's attribution disclosure: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Abstract (summary)

Spatial tissues contain cell types that interact through paracrine junctions and enclose cavities (lumens, vasculature, fibrotic or necrotic cores) that support persistent, non-gradient signaling loops. Standard dynamic optimal transport and Schrodinger bridge methods treat cells as independent particles, or use scalar graph Laplacians that assume homogeneous node identity. CSSB replaces this with a cellular sheaf on a spatial 2-complex K = (V, E, F2). Each vertex, edge and triangle carries a vector stalk, and linear restriction maps encode ligand-receptor stoichiometric compatibility. Paracrine edge fluxes are decomposed with a discrete sheaf Hodge-Helmholtz splitting into exact potential gradients, coexact local curls, and harmonic cycles H1. The sheaf Dirichlet operator and the harmonic projector are coupled to a reference Schrodinger bridge, which yields a unique Markov control law that matches boundary marginals and suppresses H1 cohomological drift.

## Main Results

- **Theorem 1 (Vertex-only cohomological invisibility, Tier P1/P2):** any purely cell-autonomous vertex intervention induces an edge perturbation whose harmonic projection is identically zero. Single-cell perturbations that ignore 1-cochain junctional mechanics cannot damp non-trivial H1 signaling loops.
- **Theorem 2 (CSSB dynamic optimality and harmonic attenuation, Tier P2):** the coupled control law satisfies exact boundary marginals and exponentially suppresses H1 drift.

## Verified Benchmark Results

| Quantity | Reported value |
|---|---|
| Projector leak, norm of Pharm applied to delta0 | 1.49e-14 |
| Path-integrated sheaf Dirichlet disagreement, CSSB vs. unconstrained factored SB | 16.43 vs. 30.16 (-45.51%) |
| Coupled midpoint sheaf violation reduction | 9.70% |
| Terminal H1 harmonic drift attenuation (eta_harm = 3.0) | 130.13 dB (D_harm(1) < 1e-12 vs. 10.294 under vertex-only control) |
| Spectral gap law | lambda_gap proportional to Nv^(-0.925), r = -0.9996 |

All numbers come from a deterministic synthetic 2-complex benchmark.

## Limitations (as stated in Section 13.1)

1. Fixed simplicial topology: the complex and restriction maps are assumed quasi-static over the transport window. Rapid migration, mitosis or apoptosis would require an unbalanced dynamic-topology extension.
2. Linear stalk restriction maps: saturating Hill-type binding makes the coboundary nonlinear, and the Hodge splitting then holds only locally.
3. Cochain calibration sensitivity: unregularized estimation noise of sigma_noise of 0.16 or more on the restriction maps breaks the nilpotency identity delta1 delta0 = 0 and contaminates the harmonic projector.
4. Computational cost: exact Hodge projectors scale as O((Ne d)^3), so atlas-scale slices need sparse conjugate-gradient or Lanczos solvers.
5. Synthetic verification scope: all numerical results come from the deterministic benchmark and must not be cited as clinical evidence.

The paper states that it involves no human subjects, animal experiments, patient data or wet-lab agents, and generates no therapeutic or dosing recommendations.

## Files in This Folder

- paper (12).pdf: the manuscript (35 pages)
- 01_v2026.11.29_Cellular_Sheaf_Schrodinger_Bridges.zip: code bundle with verify_model.py, deploy.py, figure data and audit logs

## Reproducing the Results

From the bundle directory:

- python3 verify_model.py --output-dir .  (full 8-gate suite)
- python3 verify_model.py --self-test-failure  (guardrail; should exit with status 2 on broken cochain exactness)
- python3 deploy.py --check-only --self-test  (pre-flight check)

Pinned environment: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1, Linux x86_64. Deterministic seed: 20261129.

## Keywords

Cellular sheaves, sheaf Laplacian, Hodge-Helmholtz decomposition, first cohomology H1, Schrodinger bridge, entropic optimal transport, spatial transcriptomics, paracrine signaling networks.

## Context in The Invention Archive

This is the first release in the series. Later releases extend its sheaf-and-transport approach to mitochondrial dynamics (v2026.11.30), bioelectric renormalization (v2026.12.01), chromatin curvature flow (v2026.12.02), non-Hermitian circadian topology (v2026.12.03), germinal-center spin glasses (v2026.12.04) and grid-cell manifolds (v2026.12.05).

## Status

This is a preprint of theoretical and computational work. It has not undergone peer review, and its numerical results are synthetic verification benchmarks.
