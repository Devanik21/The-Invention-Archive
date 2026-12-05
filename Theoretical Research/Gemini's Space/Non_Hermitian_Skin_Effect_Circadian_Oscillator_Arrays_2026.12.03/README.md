# Non-Hermitian Skin Effect and Exceptional-Point Phase Transitions in Coupled SCN Circadian Oscillator Arrays (NH-SCN)

**Hatano-Nelson Imaginary Gauge Transformations, Complex-Spectral Winding Numbers, and Optimal Photonic Phase-Resetting Control of Jet-Lag Desynchronization**

Release: v2026.12.03 (December 3, 2026) | Series: The Invention Archive, Theoretical Research | Length: 30 pages

## Authorship and Credit

- **Devanik Debnath** (GitHub: Devanik21, ORCID: 0009-0001-8310-6921), Department of Electronics and Communication Engineering (ECE '26), National Institute of Technology Agartala, Tripura, India. Responsible for the final manuscript, scientific claims, citations, and released artifacts.
- **Xylia**, my AI scientist: the autonomous multi-model research engine that shares co-equal research-process credit for AI-assisted discovery, synthesis, and verification.

Attribution disclosure (from the paper): co-equal research-process credit is given to Devanik Debnath and Xylia, the autonomous multi-model research engine coordinating AI-assisted discovery, synthesis, and verification. Devanik Debnath retains responsibility for the final manuscript, scientific claims, citations, and released artifacts.

## Summary

The mammalian master clock in the suprachiasmatic nucleus (SCN) has a retinorecipient ventrolateral core, rich in VIP-positive neurons, and a dorsomedial shell, rich in AVP-positive neurons. Symmetric (Hermitian) coupling models do not explain why circadian phase waves travel unidirectionally from core to shell, or why VIP knockout mice lose circadian coherence.

NH-SCN models the core-to-shell coupling as a non-reciprocal, non-Hermitian operator. It uses the Hatano-Nelson imaginary gauge transformation to map the asymmetric coupling to a symmetric problem, complex-spectral winding numbers to detect the skin effect, and exceptional-point analysis to identify phase transitions. An optimal control design uses photic phase resetting to address jet-lag desynchronization.

## Main Results

- The skin effect and point-gap winding account for the unidirectional phase propagation in the model.
- Under VIP core-to-shell coupling removal (a Vip-/- analogue), the complex point gap closes (winding 0.0000), skin localization disappears, and synchrony drops to 0.1677, below the 0.35 threshold.
- A guardrail rejects negative synaptic conductance, which would make the gauge ratio imaginary, and exits with code 2.
- An optimal photonic phase-resetting controller is derived for jet-lag recovery.

The verification suite is an eight-gate deterministic benchmark (seed 20261203).

## Files in This Folder

- NHSCNv2026.12.03paper.pdf: the manuscript (30 pages)
- 05_v2026.12.03_Non_Hermitian_Skin_Effect_Circadian_Oscillator_Arrays.zip: complete bundle with code, verification suite and data

## Reproducing the Results

Run the verification suite from the bundle. The self-test for the guardrail is available via the --self-test-failure flag. The deterministic seed is 20261203.

## Limitations

The paper's limitations section covers three scope boundaries: the VIP knockout reciprocal collapse as a characterized failure mode, the guardrail against non-physical negative coupling, and the regime of large nonlinear phase slips, where the linearized gauge analysis must be supplemented by full nonlinear Kuramoto-Sakaguchi integration. It also lists falsifiable predictions for circadian neurobiology. All results are synthetic and are not experimental evidence.

## Keywords

Non-Hermitian physics, skin effect, exceptional points, Hatano-Nelson model, circadian rhythms, suprachiasmatic nucleus, Kuramoto coupling, phase-resetting control.
