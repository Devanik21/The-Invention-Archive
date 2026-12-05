# Wasserstein-Fisher-Rao Unbalanced Reaction-Diffusion Bridges (WFR-RDB)

**Exact Hellinger-Kantorovich Geodesic Control of Somatic Mitochondrial Heteroplasmy Drift and Selective Mitophagy Thresholds**

| Field | Value |
|---|---|
| Release | v2026.11.30 (November 30, 2026) |
| Series | The Invention Archive, Theoretical Research (preprint) |
| Length | 33 pages |
| Verification | 8 of 8 gates PASS, seed 20261130 |
| Status | Theoretical and computational preprint, synthetic benchmarks only |

## Authorship and Credit

- **Devanik Debnath** (Devanik21; ORCID 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

The paper's attribution disclosure: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Abstract (summary)

Somatic cells carry hundreds to thousands of mitochondrial DNA copies distributed across a fission-fusion network. During aging and mitochondrial disease, stochastic replication and segregation drive the mutant fraction (heteroplasmy h in [0, 1]) toward the absorbing fixation boundaries h = 0 and h = 1, and cells cross a pathogenic oxidative-phosphorylation threshold near h_crit = 0.60. Balanced optimal transport (W2) and mass-conserving Schrodinger bridges cannot model heteroplasmy reversal, because selective mitophagy (Pink1/Parkin) and biogenesis (PGC-1 alpha) create and destroy organelle mass, and the degenerate Kimura diffusivity vanishes at the boundaries.

WFR-RDB works on the positive Radon measure cone endowed with the Riemannian Hellinger-Kantorovich (Wasserstein-Fisher-Rao) metric. Heteroplasmy is lifted with the Shahshahani-Kimura Fisher-information angle theta(h) = 2 arcsin(h). Continuous state-space advection is coupled to non-conservative birth-death reaction terms, and the optimal transport velocity and reaction rate are both derived from a single HJB potential.

## Main Results

- **Theorem 1 (balanced W2 boundary singularity, Tier P1/P2):** under degenerate Kimura mobility, any purely mass-conserving transport that evacuates a boundary layer of width delta incurs a kinetic action that diverges as delta tends to zero.
- **Theorem 2 (single-potential HJB optimality, Tier P2):** the optimal velocity v*(h) = -D_eff(h) d_h psi*(h) and the optimal mitophagy/biogenesis rate g*(h) are both determined by one potential psi*.
- Theorems 6.1 to 6.3 and Propositions 5.1 to 7.1 are verified numerically in Section 8.

## Verified Benchmark Results

| Quantity | Reported value |
|---|---|
| Pathogenic heteroplasmy mass cleared above h_crit = 0.60 | 97.56% (0.5237 to 0.0128) |
| Attenuation reported in the abstract | 16.13 dB |
| Total variational control action vs. regularized balanced W2 | 1.0627 vs. 6.1157 (-82.62%) |
| Balanced W2 boundary-evacuation action scaling | slope -0.9652 (r = -0.9999) |
| Mitophagy phase bifurcation at chi_crit = 1.0 | 0.5130 at chi = 0.2 vs. 0.0138 at chi = 2.3 |
| Second-order finite-difference spatial convergence | order 2.1902 (r = -0.99984) |
| Failure guardrail | detects unregularized control blow-up at alpha_FR = 0.02 and exits with status 2 |

## Limitations (as stated in Section 14.1)

1. One-dimensional single-variant projection: the scalar coordinate h represents a single dominant mutant allele fraction. Co-occurring deletions and point mutations with epistasis require the multi-allele Wright-Fisher simplex (Section 14).
2. Continuum approximation: the Kimura generator is a second-order Kramers-Moyal expansion valid for copy numbers n of about 100 or more. Developmental bottlenecks (copy numbers of 10 to 30) make discrete jump effects non-negligible.
3. Decoupling of mitophagy from apoptosis: the reaction term combines organelle turnover with cell-level clonal selection unless paired with independent viability tracking.
4. Regularized mobility floor: a small floor epsilon_D = 0.015 is added to ensure uniform ellipticity on [0, 1] in numerical HJB inversions.
5. Synthetic verification scope: all numerical results are deterministic PDE/HJB benchmarks and must not be cited as clinical or wet-lab evidence.

## Files in This Folder

- paper (13).pdf: the manuscript (33 pages)
- 02_v2026.11.30_Wasserstein_Fisher_Rao_Mitochondrial_Heteroplasmy_Bridges.zip: code bundle

## Reproducing the Results

From the bundle directory: python3 -B verify_model.py --output-dir .

Pinned environment: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1, Linux x86_64. Deterministic seed: 20261130.

## Keywords

Wasserstein-Fisher-Rao metric, Hellinger-Kantorovich distance, unbalanced optimal transport, mitochondrial heteroplasmy, mitophagy, Kimura diffusion, reaction-diffusion bridges.

## Context in The Invention Archive

This release follows CSSB (v2026.11.29), which introduced the sheaf-and-transport framework, and precedes BRG-KPC (v2026.12.01), which applies renormalization to bioelectric lattices.

## Status

This is a preprint of theoretical and computational work. It has not undergone peer review, and its numerical results are synthetic verification benchmarks.
