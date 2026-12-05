# Cellular Sheaf Schrodinger Bridges (CSSB)

**Reversing Topological Cohomology Drift in Spatial Tissue Networks via Hodge-Constrained Entropic Optimal Transport**

Release: v2026.11.29 (November 29, 2026) | Series: The Invention Archive, Theoretical Research | Length: 35 pages

## Authorship and Credit

- **Devanik Debnath** (GitHub: Devanik21, ORCID: 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

The paper's own attribution disclosure reads: co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Summary

CSSB models the spatial paracrine signaling network of a tissue as a cellular sheaf on a 2-complex. Vertices, edges and triangles carry vector stalks, and linear restriction maps encode ligand-receptor compatibility. Edge fluxes are split with a discrete sheaf Hodge-Helmholtz decomposition into exact gradients, coexact curls and harmonic cycles H1. The framework couples a reference Schrodinger bridge to the sheaf Dirichlet operator and the harmonic projector to produce a Markov control law that matches boundary marginals while suppressing H1 cohomological drift.

## Main Results

- **Theorem 1 (Cohomological invisibility):** purely cell-autonomous vertex interventions produce an exact edge perturbation whose harmonic projection is zero, so single-cell perturbations cannot damp non-trivial H1 signaling loops.
- **Theorem 2 (CSSB optimality and harmonic attenuation):** a unique Markov control law that satisfies exact marginals and exponentially suppresses H1 drift.
- Path-integrated sheaf Dirichlet disagreement falls by 45.51% relative to unconstrained factored Schrodinger bridges (16.43 vs. 30.16).
- Terminal H1 harmonic drift is attenuated by 130.13 dB under the CSSB control (ηharm = 3.0).
- Spectral gap scaling: lambda_gap proportional to Nv^(-0.925), r = -0.9996.

The verification suite reports 8 of 8 gates passing, with a projector leak of about 1.49e-14.

## Files in This Folder

- paper (12).pdf: the manuscript (35 pages)
- 01_v2026.11.29_Cellular_Sheaf_Schrodinger_Bridges.zip: complete bundle with code, verification suite and data

## Reproducing the Results

From the bundle, run the verification suite with python3 verify_model.py --output-dir . The failure-mode self-test is python3 verify_model.py --self-test-failure, which should exit with code 2 on broken cochain exactness. The pre-flight check is python3 deploy.py --check-only --self-test.

Pinned environment: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1 on Linux x86_64. Deterministic seed: 20261129.

## Limitations

1. The topology is assumed quasi-static over the transport window. Rapid migration, mitosis or apoptosis would need an unbalanced dynamic-topology extension.
2. Restriction maps are linear. Saturating Hill-type binding makes the coboundary nonlinear, so the Hodge splitting holds only locally.
3. Cochain estimation noise of about 0.16 or more on the restriction maps breaks the identity delta1 delta0 = 0 unless regularized.
4. Exact Hodge projectors scale as O((Ne d)^3), so atlas-scale slices need sparse iterative solvers.
5. All numerical results are synthetic benchmarks on a deterministic 2-complex. They verify mathematical correctness and must not be cited as clinical evidence.

This is a purely computational study. It involves no human subjects, animal experiments, patient data or wet-lab agents, and it makes no therapeutic or dosing claims.

## Keywords

Cellular sheaves, sheaf Laplacian, Hodge-Helmholtz decomposition, first cohomology H1, Schrodinger bridge, entropic optimal transport, spatial transcriptomics, paracrine signaling networks.
