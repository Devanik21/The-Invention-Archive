# Operator-Theoretic Renormalization Group Flows on Bioelectric Gap-Junction Lattices (BRG-KPC)

**Exact Schur-Complement Spectral Decimation and Koopman-Pontryagin Control of Morphogenetic Attractors**

| Field | Value |
|---|---|
| Release | v2026.12.01 (December 1, 2026) |
| Series | The Invention Archive, Theoretical Research (preprint) |
| Length | 32 pages |
| Verification | 8 of 8 gates PASS, seed 20261201 |
| Status | Theoretical and computational preprint, synthetic benchmarks only |

## Authorship and Credit

- **Devanik Debnath** (Devanik21; ORCID 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

The paper's attribution disclosure: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Abstract (summary)

Non-neural tissues encode anatomical pre-patterns in the spatial distribution of transmembrane resting potential, approximately -75 to -10 mV. Cells are coupled by voltage-gated connexin gap junctions that close when the transjunctional voltage difference exceeds a gating threshold. Ion channels (Kir 2.1 and NaV/CaV) make each cell bistable. Tumorigenesis, senescent scarring or teratogenic injury can lock a tissue domain into a persistently depolarized attractor (about -15 mV) separated from the regenerative syncytium (about -68 mV) by a self-sealing gap-junction domain wall. Single-cell optogenetic or pharmacological stimulation fails to reprogram such scars, because high-amplitude current injection pinches off the junctions and isolates the stimulated cell.

BRG-KPC combines exact Schur-complement (Laplacian) real-space renormalization on the voltage-gated gap-junction lattice with bilinear Koopman operator lifting. Fast interior nodes are eliminated to obtain a closed RG flow, and Pontryagin-style control acts on the coarse-grained dynamics while keeping transjunctional voltages below the gating threshold.

## Main Results

- **Theorem 1 (Schur-complement decimation exactness and RG fixed-point trichotomy, Tier P1/P3):** block decimation preserves the long-wavelength Dirichlet-Helmholtz energy and yields a closed RG flow g(k+1) = R_b(g(k)). The flow has a stable syncytial fixed point (g* = 3.0), a fragmented fixed point (g* = 0), and an unstable critical separatrix (g*_crit = 1.0) between them.
- Koopman EDMD lifting with M_K = 6 reproduces the generator with R^2 > 0.9995 and relative Frobenius error 5.42e-5.
- Pattern recovery and control results are given in the benchmark table below.

## Verified Benchmark Results

| Quantity | Reported value |
|---|---|
| Morphogenetic pattern error recovery | 99.42% (RMSE 1.2021 to 0.0070, 44.75 dB) |
| Terminal gap-junction open conductance preserved | 99.28% |
| Joule control dissipation vs. global voltage clamping | 0.956 vs. 3.142 (-69.57%) |
| Fiedler gap scaling with lattice size | exponent 0.9858 (r = -0.99998) |
| Naive local pulse (no RG preconditioning) | RMSE 1.0410, drives G/Gmax to 3.15e-5 |
| Guardrail, domain-wall pinning at V_gate = 0.15 | pinned RMSE 0.7743, exits with status 2 on Gmax <= 0 |

## Limitations (as stated in Section 14.1)

1. Quasi-static ionic concentrations: reversal potentials E_K and E_Na are treated as constant over the control window. Slow pump dynamics and osmotic changes (modeled in BETSE) would need to be added as state variables.
2. Symmetric homotypic gating: heterotypic junctions (for example Cx43/Cx45) have asymmetric rectifying characteristics and would require a directed, non-symmetric Laplacian.
3. Adiabatic fast-mode elimination: the Schur reduction is exact at steady state and in the low-frequency limit, but not in general at high frequency.
4. The paper states five limitations in total, covering the scope of the synthetic benchmark. The benchmark results must not be cited as in vivo evidence.

The paper involves no human subjects, animal experiments or wet-lab agents, and generates no clinical or therapeutic protocols.

## Files in This Folder

- paper (14).pdf: the manuscript (32 pages)
- 03_v2026.12.01_Operator_Theoretic_Bioelectric_Renormalization_Flows.zip: code bundle

## Reproducing the Results

From the bundle directory: python3 -B verify_model.py --output-dir .

Pinned environment: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1, Linux x86_64. Deterministic seed: 20261201.

## Keywords

Bioelectric morphogenesis, connexin gap junctions, Laplacian renormalization group, Schur complement, Koopman operator, Pontryagin control, anatomical pattern memory.

## Context in The Invention Archive

This release builds on the sheaf and transport frameworks of v2026.11.29 and v2026.11.30, and its Koopman lifting carries into the Koopman and spectral-coarse-graining ideas used in later releases.

## Status

This is a preprint of theoretical and computational work. It has not undergone peer review, and its numerical results are synthetic verification benchmarks.
