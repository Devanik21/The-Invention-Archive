--
session_id: IA-2026-357-T6
date: 2026-12-23
topic: Spectral Encoding Capacity
seed: 20261223
N_signal: 1024
fs_hz: 1000.0
n_components: 5
---

# Invention Archive — Daily Session 2026-12-23

**Session ID:** `IA-2026-357-T6`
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
plus Gaussian noise ($\sigma_n = 0.0605$):

$$x(t) = \sum_{k=1}^{5} A_k \cos(2\pi f_k t + \phi_k) + \eta(t)$$

True components: $f \in \{82.42, 97.58, 123.22, 125.06, 145.73\}$ Hz,
$A \in \{0.787, 0.752, 0.553, 0.167, 0.155\}$.

---

## 3. SpectraNova FFT Decomposition

Frequency resolution: $\Delta f = f_s / N = 0.977$ Hz.

### 3.1 Component Recovery

| $f_{\rm true}$ (Hz) | $A_{\rm true}$ | $f_{\rm det}$ (Hz) | $A_{\rm det}$ | $|f_{\rm err}|$ (Hz) | $C_k$ (bits) |
|---:|---:|---:|---:|---:|---:|
| 82.42 | 0.7873 | 82.03 | 0.5906 | 0.393 | 15.576 |
| 97.58 | 0.7521 | 97.66 | 0.7358 | 0.075 | 16.210 |
| 123.22 | 0.5527 | 123.05 | 0.5219 | 0.172 | 15.219 |
| 145.73 | 0.1550 | 145.51 | 0.1396 | 0.224 | 11.414 |

### 3.2 System-Level Statistics

| Metric | Value |
|---|---|
| Total signal SNR | 23.24 dB |
| Total FRAE encoding capacity $\sum_k C_k$ | **58.4191 bits** |
| Spectral flatness (Wiener entropy proxy) | 0.007743 |
| Participation ratio (effective components) | 4.59 |
| Noise floor $\sigma_n$ | 0.06047 |

---

## 4. Shannon-Hartley Per-Component Capacity

For each detected component with amplitude $A_k$ in additive white noise
of variance $\sigma_n^2$, the per-component encoding capacity is:

$$C_k = \log_2\!\left(1 + \frac{A_k^2/2}{\sigma_n^2/N}\right) \text{ bits}$$

Total capacity across 4 matched components:
$C_{\rm total} = 58.4191$ bits.

---

## 5. Spectral Flatness

The **Wiener entropy** (spectral flatness measure):

$$\mathrm{SFM} = \frac{\exp\bigl(\langle \ln S(f) \rangle\bigr)}{\langle S(f) \rangle}
  = 0.007743$$

$\mathrm{SFM} \to 1$: white noise (maximally flat).
$\mathrm{SFM} \to 0$: tonal / highly structured signal.
The value $0.0077$ indicates a
highly structured signal with clear tonal components.

---
*IA-2026-357-T6 · 2026-12-23 · seed 20261223*
