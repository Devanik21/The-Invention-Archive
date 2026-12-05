# Operator-Theoretic Renormalization Group Flows on Bioelectric Gap-Junction Lattices (BRG-KPC)

**Exact Schur-Complement Decimation and Koopman-Pontryagin Control of Tissue Voltage Patterns**

Release: v2026.12.01 (December 1, 2026) | Series: The Invention Archive, Theoretical Research | Length: 32 pages

## Authorship and Credit

- **Devanik Debnath** (GitHub: Devanik21, ORCID: 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

Attribution disclosure (from the paper): co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Summary

Non-neural tissues encode anatomical pre-patterns in the spatial distribution of transmembrane resting potential (roughly -75 to -10 mV). Cells are coupled by voltage-gated connexin gap junctions that close when the transjunctional voltage difference exceeds a gating threshold. Tumorigenesis or scarring can lock a tissue domain into a depolarized attractor separated from the healthy syncytium by a self-sealing gap-junction wall, and direct high-amplitude stimulation of single cells tends to pinch the junctions off rather than reprogram the domain.

BRG-KPC combines exact Schur-complement (Laplacian) real-space renormalization on the gap-junction lattice with bilinear Koopman operator lifting, and uses Pontryagin-style control to act on the coarse-grained dynamics while keeping junction voltages below the gating threshold.

## Main Results

- **Theorem 1 (Schur-complement decimation exactness and RG fixed-point trichotomy):** block decimation preserves the long-wavelength Dirichlet-Helmholtz energy and yields a closed RG flow with an unstable critical separatrix between the syncytial attractor and the fragmented tumor/scar phase.
- Morphogenetic pattern error recovery of 99.42% (RMSE from 1.2021 to 0.0070, a 44.75 dB attenuation).
- Terminal gap-junction open conductance preserved at 99.28%.
- Bioelectric Joule control dissipation reduced by 69.57% relative to global voltage clamping (0.9564 vs. 3.1424).

The verification suite reports 8 of 8 gates passing (seed 20261201).

## Files in This Folder

- paper (14).pdf: the manuscript (32 pages)
- 03_v2026.12.01_Operator_Theoretic_Bioelectric_Renormalization_Flows.zip: complete bundle with code, verification suite and data

## Reproducing the Results

Run python3 -B verify_model.py --output-dir . from the bundle.

Pinned environment: Python 3.11.2, NumPy 2.1.3, SciPy 1.15.2, Matplotlib 3.10.1 on Linux x86_64. Deterministic seed: 20261201.

## Limitations

The manuscript states five limitations, covering the biophysical simplifications of the gap-junction model and the regime where the coarse-grained description holds. All numerical results are synthetic benchmarks that verify the propositions, not in vivo clinical evidence.

This is a purely theoretical and computational study. It involves no human subjects, animal experiments or wet-lab agents, and it generates no clinical dosing or therapeutic protocols. Any future wet-lab work would require biosafety committee oversight.

## Keywords

Bioelectric morphogenesis, connexin gap junctions, Laplacian renormalization group, Schur complement, Koopman operator, Pontryagin control.
