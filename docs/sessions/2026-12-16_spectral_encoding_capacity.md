--
session_id: IA-2026-350-T6
date: 2026-12-16
topic: Spectral Encoding Capacity
seed: 20261216
N_signal: 1024
fs_hz: 1000.0
n_components: 5
---

# Invention Archive — Daily Session 2026-12-16

**Session ID:** `IA-2026-350-T6`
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
plus Gaussian noise ($\sigma_n = 0.0629$):

$$x(t) = \sum_{k=1}^{5} A_k \cos(2\pi f_k t + \phi_k) + \eta(t)$$

True components: $f \in \{9.92, 33.53, 81.99, 86.43, 148.10\}$ Hz,
$A \in \{0.988, 0.679, 0.486, 0.362, 0.208\}$.

---

## 3. SpectraNova FFT Decomposition

Frequency resolution: $\Delta f = f_s / N = 0.977$ Hz.

### 3.1 Component Recovery

| $f_{\rm true}$ (Hz) | $A_{\rm true}$ | $f_{\rm det}$ (Hz) | $A_{\rm det}$ | $|f_{\rm err}|$ (Hz) | $C_k$ (bits) |
|---:|---:|---:|---:|---:|---:|
| 9.92 | 0.9878 | 9.77 | 0.9597 | 0.156 | 16.861 |
| 33.53 | 0.6789 | 33.20 | 0.5559 | 0.330 | 15.285 |
| 81.99 | 0.4857 | 82.03 | 0.4578 | 0.043 | 14.725 |
| 86.43 | 0.3622 | 86.91 | 0.2346 | 0.485 | 12.796 |
| 148.10 | 0.2085 | 148.44 | 0.1746 | 0.342 | 11.944 |

### 3.2 System-Level Statistics

| Metric | Value |
|---|---|
| Total signal SNR | 23.68 dB |
| Total FRAE encoding capacity $\sum_k C_k$ | **71.6119 bits** |
| Spectral flatness (Wiener entropy proxy) | 0.009616 |
| Participation ratio (effective components) | 3.42 |
| Noise floor $\sigma_n$ | 0.06294 |

---

## 4. Shannon-Hartley Per-Component Capacity

For each detected component with amplitude $A_k$ in additive white noise
of variance $\sigma_n^2$, the per-component encoding capacity is:

$$C_k = \log_2\!\left(1 + \frac{A_k^2/2}{\sigma_n^2/N}\right) \text{ bits}$$

Total capacity across 5 matched components:
$C_{\rm total} = 71.6119$ bits.

---

## 5. Spectral Flatness

The **Wiener entropy** (spectral flatness measure):

$$\mathrm{SFM} = \frac{\exp\bigl(\langle \ln S(f) \rangle\bigr)}{\langle S(f) \rangle}
  = 0.009616$$

$\mathrm{SFM} \to 1$: white noise (maximally flat).
$\mathrm{SFM} \to 0$: tonal / highly structured signal.
The value $0.0096$ indicates a
highly structured signal with clear tonal components.

---
*IA-2026-350-T6 · 2026-12-16 · seed 20261216*
