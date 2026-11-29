# Causal AI Foundation Models for Subcellular Organelle Reprogramming

Release 2026.11.29. Preprint draft. Not peer reviewed. Contains no clinical claims and no new biological data.

## Contents

- `Causal_AI_Foundation_Models_Organelle_Reprogramming.pdf`: the paper (15 pages).
- `build_pdf.py`: builds the PDF. Reads `results/summary.json` so the text and numbers stay consistent.
- `analysis.py`: synthetic structural-causal-model study. Writes `results/summary.json` and `figures/*.png`. Seed 20261129.
- `results/summary.json`: all numbers quoted in the paper.
- `figures/`: six figures used in the paper.
- `references.bib`: bibliography. Entries marked `note = {verify}` were not retrieved in searches.
- `CITATION.cff`, `.zenodo.json`: citation metadata. No DOI or Zenodo deposit is claimed.
- `requirements.txt`: Python dependencies.
- `MANIFEST.md`: file list with sizes.

## Reproduce

    pip install -r requirements.txt
    python3 analysis.py
    python3 build_pdf.py

## What this release does and does not claim

- The evidence audit (Table 1) covers sources found in searches on 29 November 2026.
- Several quantitative claims from the planning notes were not found in any source. They are excluded and listed in Table 1 with their status. These include an 8-fold mortality and 22-fold kidney-disease figure, a Golgi-collapse-after-60 claim, and the Quest2Dx models.
- The synthetic study (Section 6) uses hand-chosen coefficients. It tests estimator behavior under known truth and says nothing about biology.
- The validation plan (Section 7) is a proposal. No experiments have been run.

## Author introduction

Electronics and Communication Engineering graduate and independent AI researcher exploring how physical and mathematical structure can improve learning and modeling. Work spans gamma-ray burst reconstruction at the National Astronomical Observatory of Japan (NAOJ), physics-inspired signal classification, reinforcement learning, neural quantum-state methods, causal emergence, morphogenetic neural architectures, and computational artificial life. The research style combines algorithm design with explicit assumptions, code-based checks, and disclosure of unresolved limitations.

## Open items before submission

1. Confirm the co-author line (Devanik Debnath and Xylia follows earlier releases in this series; edit if needed).
2. Choose the license. `.zenodo.json` proposes CC-BY-4.0 as a placeholder.
3. Check the AgeXtend full title and volume, and the rentosertib author list, against the journal records.
4. Check every `note = {verify}` entry in `references.bib`.
5. Confirm data-access terms before any analysis of BHARAT or UK Biobank data.
