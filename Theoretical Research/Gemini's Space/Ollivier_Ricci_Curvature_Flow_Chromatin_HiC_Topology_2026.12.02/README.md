# Ollivier-Ricci Curvature Flow and Persistent Homology in 3D Chromatin Hi-C Contact Networks (ORCF-HiC)

Release: v2026.12.02 (December 2, 2026) | Series: The Invention Archive, Theoretical Research | Length: 32 pages

## Authorship and Credit

- **Devanik Debnath** (GitHub: Devanik21, ORCID: 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

Research process and attribution disclosure (from the paper): co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Summary

Genome architecture is organized into Topologically Associating Domains (TADs) and chromatin loops extruded by cohesin and stopped at CTCF insulator sites. Standard Hi-C analysis treats TAD boundary detection and loop calling as separate problems, and it struggles to separate cohesin-extruded topological cycles from thermal fluctuations, or to explain how CTCF loss allows enhancers to hijack genes across TAD boundaries.

ORCF-HiC couples discrete Ollivier-Ricci curvature flow (an optimal-transport notion of curvature on graphs) with Vietoris-Rips persistent homology on the flow-evolved geodesic distances. The flow reshapes the contact network so that insulator bridges stretch and intra-TAD cliques contract.

## Main Results

- The normalized discrete Ricci flow conserves total network perimeter to machine precision (relative change 3.38e-16).
- The inter-to-intra geodesic separation ratio increases by 7.11x, from 2.948 to 20.948.
- A Chromatin Over-Squashing and Enhancer-Hijacking theorem: CTCF insulator loss drives cross-TAD regulatory leakage from 3.34% to 38.52%, while ORCF metric polishing reduces leakage to 0.01%.
- A Lipschitz barcode stability bound holds in the reported test (0.0032 <= 0.0292), and the cohesin loop persistence signal-to-noise ratio is 21.53x.
- Targeted Ricci geodesic surgery at the top bottleneck suppresses ectopic enhancer hijacking by 99.31% (43.27 dB).
- Under acute RAD21 depletion the network enters an uninsulated polymer melt (H1 loops = 0, Newman modularity Q = 0.4469). The paper treats this as a characterized failure mode.

## Files in This Folder

- paper (15).pdf: the manuscript (32 pages)
- 04_v2026.12.02_Ollivier_Ricci_Curvature_Flow_Chromatin_HiC_Topology.zip: complete bundle with code, verification suite and data

## Reproducing the Results

Run the verification suite from the bundle (verify_model.py). The deterministic seed is 20261202.

## Limitations

The paper's limitations section lists the cohesin-depletion topological melt as a characterized failure mode, along with the scope boundaries of the Ricci flow and the falsifiable experimental predictions. All numerical results are synthetic benchmarks and are not clinical evidence. The work is purely computational, with no patient data or therapeutic recommendations.

## Keywords

Ollivier-Ricci curvature flow, optimal transport, persistent homology, 3D chromatin Hi-C, topologically associating domains, cohesin loop extrusion, CTCF insulators, enhancer hijacking, discrete differential geometry.
