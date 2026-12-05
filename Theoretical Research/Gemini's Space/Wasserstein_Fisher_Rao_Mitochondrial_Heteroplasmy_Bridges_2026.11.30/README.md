# Wasserstein-Fisher-Rao Unbalanced Reaction-Diffusion Bridges (WFR-RDB)

**Exact Hellinger-Kantorovich Geodesic Control of Mitochondrial Heteroplasmy**

Release: v2026.11.30 (November 30, 2026) | Series: The Invention Archive, Theoretical Research | Length: 33 pages

## Authorship and Credit

- **Devanik Debnath** (GitHub: Devanik21, ORCID: 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

Attribution disclosure (from the paper): co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Summary

Somatic cells carry hundreds to thousands of mtDNA copies. During aging, stochastic replication and segregation drive the mutant fraction (heteroplasmy h in [0, 1]) toward fixation, and cells cross a pathogenic oxidative-phosphorylation threshold near h_crit = 0.60. Standard balanced optimal transport and mass-conserving Schrodinger bridges cannot model reversal, because mitophagy (Pink1/Parkin) and biogenesis (PGC-1 alpha) create and destroy mass, and the Kimura diffusivity vanishes at the boundaries h in {0, 1}.

This paper formulates WFR-RDB on the positive Radon measure cone with the Hellinger-Kantorovich metric. Advection in heteroplasmy coordinates is coupled with birth-death reaction terms, and the optimal control is characterized by a single potential solving a Hamilton-Jacobi-Bellman equation.

## Main Results

- **Theorem 1 (balanced W2 boundary singularity):** under degenerate Kimura mobility, mass-conserving transport that evacuates a boundary layer of width delta incurs a kinetic action that diverges as delta tends to zero.
- **Theorem 2 (single-potential HJB optimality):** the optimal transport velocity and the optimal mitophagy/biogenesis rate are both derived from the same potential.
- WFR-RDB clears 97.56% of pathogenic heteroplasmy mass above h_crit = 0.60 (0.5237 to 0.0128, a 16.13 dB attenuation).
- Total variational control action drops by 82.62% relative to regularized balanced W2 transport (1.0627 vs. 6.1157).

The verification suite reports 8 of 8 gates passing (seed 20261130).

## Files in This Folder

- paper (13).pdf: the manuscript (33 pages)
- 02_v2026.11.30_Wasserstein_Fisher_Rao_Mitochondrial_Heteroplasmy_Bridges.zip: complete bundle with code, verification suite and data

## Reproducing the Results

Run python3 -B verify_model.py --output-dir . from the bundle.

Pinned environment: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1 on Linux x86_64. Deterministic seed: 20261130.

## Limitations

The manuscript states five limitations, including model breakdown when heteroplasmy becomes strongly bimodal or boundary-pinned, and dependence on the specified reaction and diffusion parameters. All numerical results are synthetic benchmarks that verify the propositions and are not in vivo clinical validation.

This is a purely theoretical and computational study with no human subjects, patient data or therapeutic recommendations.

## Keywords

Wasserstein-Fisher-Rao metric, Hellinger-Kantorovich distance, unbalanced optimal transport, mitochondrial heteroplasmy, mitophagy, Kimura diffusion, reaction-diffusion bridges.
