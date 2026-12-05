# Ollivier-Ricci Curvature Flow and Persistent Homology in 3D Chromatin Hi-C Contact Networks (ORCF-HiC)

**Exact Discrete Wasserstein Geodesic Surgery of Topologically Associating Domain (TAD) Insulation Bottlenecks and Cohesin Loop-Extrusion Phase Transitions**

| Field | Value |
|---|---|
| Release | v2026.12.02 (December 2, 2026) |
| Series | The Invention Archive, Theoretical Research (preprint) |
| Length | 32 pages |
| Verification | 8 of 8 gates PASS, seed 20261202 |
| Status | Theoretical and computational preprint, synthetic benchmarks only |

## Authorship and Credit

- **Devanik Debnath** (Devanik21; ORCID 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

The paper's attribution disclosure: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Abstract (summary)

Genome architecture is organized into Topologically Associating Domains (TADs) and chromatin loops. Loops are extruded by the cohesin complex (RAD21/SMC1/SMC3) and stopped at convergent CTCF insulator motifs. Hi-C matrices encode multiscale geometric information, but existing methods treat TAD boundary detection (insulation scores, spectral partitioning) and loop calling (peak thresholding, unweighted Vietoris-Rips persistence) as disconnected problems. Static contact thresholds struggle to separate cohesin-extruded cycles from thermal sub-TAD fluctuations, and they do not explain how CTCF degradation lets proto-oncogenic enhancers hijack genes across TAD boundaries.

ORCF-HiC couples discrete Ollivier-Ricci curvature flow, an optimal-transport notion of curvature on graphs, with Vietoris-Rips persistent homology computed on the flow-evolved geodesic distances. The flow stretches inter-TAD CTCF bridges and contracts intra-TAD cliques, which amplifies the separation between them.

## Main Results

- **Ricci flow conservation:** the normalized flow conserves total network perimeter to machine precision (|dL|/L0 = 3.38e-16).
- **Polarization:** the inter-to-intra geodesic separation ratio grows 7.11-fold, from 2.948 to 20.948.
- **Chromatin over-squashing and enhancer-hijacking theorem:** CTCF insulator loss drives cross-TAD regulatory leakage from 3.34% to 38.52%, while ORCF metric polishing reduces it to 0.01%.
- **Lipschitz barcode stability:** the persistence distance (0.0032) is within the bound (0.0292) in the reported test. Cohesin loop persistence has an SNR of 21.53x.
- **Ricci geodesic surgery** on the top flow-stretched bottleneck suppresses ectopic enhancer hijacking by 99.31% (43.27 dB) across four bridges.

## Verified Benchmark Results

| Gate | Result |
|---|---|
| T1 Ollivier-Forman bounds | kappa_intra = +0.4428, kappa_bridge = -0.4425, RicBF = -1.3333 |
| T2 Normalized Ricci flow | 20.948x separation (gain 7.11x) |
| T3 CTCF-loss over-squashing | 38.52% (path) vs. 3.34% (WT) vs. 0.01% (ORCF) |
| T4 VR persistent homology | P_loop = 1.6033, P_noise = 0.0745 |
| T5 Ricci surgery reversal | 99.31% suppression (43.27 dB) |
| T6 Five-method benchmark | F1 = 0.994, modularity Q = 0.6664, ARI = 0.996 |
| T7 Polymer scaling law | exponent 1.0819, r = 0.99984 |
| T8 Cohesin-depletion melt | surviving H1 loops = 0, Q_melt = 0.4469 |

## Limitations and Failure Modes (Section 15.1)

1. Cohesin-depletion topological melt (T8): when loop extrusion is fully ablated, cross-boundary contacts equilibrate, H1 cycles vanish, and the network becomes an uninsulated polymer melt. This is characterized as a failure mode rather than a success.
2. Scope boundaries of the Ricci flow and of the Hi-C discretization, described in Section 15.
3. The benchmark is synthetic. Results are not clinical or wet-lab evidence.

## Falsifiable Predictions (Section 15.2)

The paper proposes wet-lab tests, including a predicted curvature shift after Ddx5 or Pantr1 knockdown in neural progenitor cells.

## Files in This Folder

- paper (15).pdf: the manuscript (32 pages)
- 04_v2026.12.02_Ollivier_Ricci_Curvature_Flow_Chromatin_HiC_Topology.zip: code bundle

## Reproducing the Results

From the bundle directory: python3 verify_model.py --output-dir . The deterministic seed is 20261202. Table 4 of the paper traces the flow step by step (step size 0.18).

## Keywords

Ollivier-Ricci curvature flow, optimal transport, persistent homology, 3D chromatin Hi-C, topologically associating domains, cohesin loop extrusion, CTCF insulators, enhancer hijacking, discrete differential geometry.

## Context in The Invention Archive

This release applies curvature flow to chromatin, extending the graph-geometric methods of earlier releases. Its persistence and Ricci-flow tools are reused in the grid-cell manifold analysis of v2026.12.05.

## Status

This is a preprint of theoretical and computational work. It has not undergone peer review, and its numerical results are synthetic verification benchmarks.
