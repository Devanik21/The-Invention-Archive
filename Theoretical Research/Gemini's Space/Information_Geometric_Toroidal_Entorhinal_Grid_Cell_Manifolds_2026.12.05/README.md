# Information-Geometric Fisher-Rao Metrics, Toroidal Persistent Homology, and Cramer-Rao Phase-Wrap Transitions in Multi-Module Entorhinal Grid-Cell Manifolds (IG-GRID)

**Exponential Residue-Number Spatial Capacity, Ziv-Zakai Thresholding, and Optimal Geodesic Path-Integration Control**

Release: v2026.12.05 (December 5, 2026) | Series: The Invention Archive, Theoretical Research Monograph | Length: 27 pages

## Authorship and Credit

- **Devanik Debnath** (*lead author*; GitHub: Devanik21, ORCID: 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia** (*co-author*), my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

Attribution disclosure (from the paper): co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Summary

Mammalian spatial navigation relies on grid cells in the dorsocaudal medial entorhinal cortex, whose hexagonal firing fields are organized into discrete, geometrically scaled modules. Population recordings place single-module activity on a twisted hexagonal two-torus, and residue-number coding gives exponential spatial capacity. A unified account linking local Fisher-Rao geometry, global phase-wrap transitions, closed-loop path integration and neurodegeneration was missing.

IG-GRID supplies that account. It derives the Fisher-Rao metric induced by a hexagonal wavevector frame on the torus, analyzes multi-module decoding with the Chinese Remainder Theorem, applies Vietoris-Rips persistent homology to population activity, and studies geodesic path integration with a natural-gradient update.

## Main Results

- The Fisher-Rao metric is flat and isotropic for a dense uniform phase lattice, with a finite-difference agreement of 2.76e-10.
- Multi-module CRT maximum-likelihood decoding saturates the local Cramer-Rao lower bound (RMSE 6.42 mm vs. CRLB 6.71 mm), a 142.8x gain over single-module decoding.
- Below a critical spike count of about 1.62, decoding undergoes a phase-wrap transition governed by a Ziv-Zakai lower bound.
- Exact persistent homology recovers the toroidal Betti signature (1, 2, 1) across 18 filtration steps, and decodes circular phases with R-squared of 0.975 and 0.979.
- Velocity integration with natural-gradient phase updates suppresses dead-reckoning drift by 97.46%, extends the error-free range by 37.0x, and outperforms four baseline decoders by 29.1x.
- The optimal scale ratio is sqrt(e), about 1.649 (about 1.525 in the realistic case).
- A simulated entorhinal tauopathy causes a 114.0x decoding collapse and 77.0% Fisher erosion, as a model prediction.

All eight deterministic verification gates (T1 to T8, seed 20261205) pass.

## Files in This Folder

- paper (18).pdf: the monograph (27 pages)
- 07_v2026.12.05_Information_Geometric_Toroidal_Entorhinal_Grid_Cell_Manifolds.zip: complete bundle with code, verification suite and data

## Reproducing the Results

Run the verification suite from the bundle. The deterministic seed is 20261205.

## Experimental Predictions and Limitations

The monograph lists three testable predictions for high-density Neuropixels recordings in rodent MEC and for 7T human entorhinal fMRI. These are bimodal decoding-error histograms near the critical spike count, a pre-symptomatic persistent-homology biomarker in tauopathy models, and invariance of the optimal scale ratio under correlated noise. All results come from synthetic benchmarks and model predictions, not from experimental data.

## Keywords

Information geometry, Fisher-Rao metric, entorhinal grid cells, toroidal persistent homology, Ziv-Zakai lower bound, Cramer-Rao bound, phase-wrap transition, geodesic path integration, Alzheimer's entorhinal tauopathy.
