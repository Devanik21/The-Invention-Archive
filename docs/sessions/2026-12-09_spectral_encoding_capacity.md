--
session_id: IA-2026-343-T6
date: 2026-12-09
topic: Spectral Encoding Capacity
seed: 20261209
N_signal: 1024
fs_hz: 1000.0
n_components: 5
---

# Invention Archive — Daily Session 2026-12-09

**Session ID:** `IA-2026-343-T6`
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
plus Gaussian noise ($\sigma_n = 0.0340$):

$$x(t) = \sum_{k=1}^{5} A_k \cos(2\pi f_k t + \phi_k) + \eta(t)$$

True components: $f \in \{31.07, 41.39, 54.53, 54.54, 113.11\}$ Hz,
$A \in \{0.795, 0.720, 0.320, 0.123, 0.121\}$.

---

## 3. SpectraNova FFT Decomposition

Frequency resolution: $\Delta f = f_s / N = 0.977$ Hz.

### 3.1 Component Recovery

| $f_{\rm true}$ (Hz) | $A_{\rm true}$ | $f_{\rm det}$ (Hz) | $A_{\rm det}$ | $|f_{\rm err}|$ (Hz) | $C_k$ (bits) |
|---:|---:|---:|---:|---:|---:|
| 31.07 | 0.7946 | 31.25 | 0.7532 | 0.179 | 17.939 |
| 41.39 | 0.7201 | 41.02 | 0.5622 | 0.374 | 17.095 |
| 54.53 | 0.3205 | 54.69 | 0.2920 | 0.154 | 15.205 |
| 113.11 | 0.1206 | 113.28 | 0.1126 | 0.175 | 12.455 |

### 3.2 System-Level Statistics

| Metric | Value |
|---|---|
| Total signal SNR | 27.44 dB |
| Total FRAE encoding capacity $\sum_k C_k$ | **62.6935 bits** |
| Spectral flatness (Wiener entropy proxy) | 0.003177 |
| Participation ratio (effective components) | 3.60 |
| Noise floor $\sigma_n$ | 0.03400 |

---

## 4. Shannon-Hartley Per-Component Capacity

For each detected component with amplitude $A_k$ in additive white noise
of variance $\sigma_n^2$, the per-component encoding capacity is:

$$C_k = \log_2\!\left(1 + \frac{A_k^2/2}{\sigma_n^2/N}\right) \text{ bits}$$

Total capacity across 4 matched components:
$C_{\rm total} = 62.6935$ bits.

---

## 5. Spectral Flatness

The **Wiener entropy** (spectral flatness measure):

$$\mathrm{SFM} = \frac{\exp\bigl(\langle \ln S(f) \rangle\bigr)}{\langle S(f) \rangle}
  = 0.003177$$

$\mathrm{SFM} \to 1$: white noise (maximally flat).
$\mathrm{SFM} \to 0$: tonal / highly structured signal.
The value $0.0032$ indicates a
highly structured signal with clear tonal components.

---
*IA-2026-343-T6 · 2026-12-09 · seed 20261209*
