--
session_id: IA-2026-364-T6
date: 2026-12-30
topic: Spectral Encoding Capacity
seed: 20261230
N_signal: 1024
fs_hz: 1000.0
n_components: 5
---

# Invention Archive — Daily Session 2026-12-30

**Session ID:** `IA-2026-364-T6`
**Topic:** Spectral Decomposition and Encoding Capacity: FFT Analysis, Per-Component SNR, and Shannon-Hartley Bounds

---

## 1. Constructs — Spectral Domain

- **SpectraNova**: Advanced spectral decomposition of complex signals
- **FRAE**: Frequency-Resonance Adaptive Encoder
- **AetherSPARC**: Signal Processing and Resonance Coding

---

## 2. Experimental Signal

A synthetic $N = 1024$-sample signal ($f_s = 1000$ Hz,
$\Delta t = 0.0010$ s) comprising 5 frequency components
plus Gaussian noise ($\sigma_n = 0.0515$):

$$x(t) = \sum_{k=1}^{5} A_k \cos(2\pi f_k t + \phi_k) + \eta(t)$$

True components: $f \in \{41.73, 96.33, 126.60, 134.11, 135.21\}$ Hz,
$A \in \{0.899, 0.683, 0.571, 0.229, 0.204\}$.

---

## 3. SpectraNova FFT Decomposition

Frequency resolution: $\Delta f = f_s / N = 0.977$ Hz.

### 3.1 Component Recovery

| $f_{\rm true}$ (Hz) | $A_{\rm true}$ | $f_{\rm det}$ (Hz) | $A_{\rm det}$ | $|f_{\rm err}|$ (Hz) | $C_k$ (bits) |
|---:|---:|---:|---:|---:|---:|
| 41.73 | 0.8990 | 41.99 | 0.7949 | 0.264 | 16.896 |
| 96.33 | 0.6834 | 96.68 | 0.5516 | 0.353 | 15.842 |
| 126.60 | 0.5715 | 126.95 | 0.4418 | 0.357 | 15.201 |
| 134.11 | 0.2289 | 133.79 | 0.2271 | 0.320 | 13.282 |

### 3.2 System-Level Statistics

| Metric | Value |
|---|---|
| Total signal SNR | 25.05 dB |
| Total FRAE encoding capacity $\sum_k C_k$ | **61.2201 bits** |
| Spectral flatness (Wiener entropy proxy) | 0.008305 |
| Participation ratio (effective components) | 5.21 |
| Noise floor $\sigma_n$ | 0.05151 |

---

## 4. Shannon-Hartley Per-Component Capacity

For each detected component with amplitude $A_k$ in additive white noise
of variance $\sigma_n^2$, the per-component encoding capacity is:

$$C_k = \log_2\!\left(1 + \frac{A_k^2/2}{\sigma_n^2/N}\right) \text{ bits}$$

Total capacity across 4 matched components:
$C_{\rm total} = 61.2201$ bits.

---

## 5. Spectral Flatness

The **Wiener entropy** (spectral flatness measure):

$$\mathrm{SFM} = \frac{\exp\bigl(\langle \ln S(f) \rangle\bigr)}{\langle S(f) \rangle}
  = 0.008305$$

$\mathrm{SFM} \to 1$: white noise (maximally flat).
$\mathrm{SFM} \to 0$: tonal / highly structured signal.
The value $0.0083$ indicates a
highly structured signal with clear tonal components.

---
*IA-2026-364-T6 · 2026-12-30 · seed 20261230*
