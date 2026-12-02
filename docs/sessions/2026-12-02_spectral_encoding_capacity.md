--
session_id: IA-2026-336-T6
date: 2026-12-02
topic: Spectral Encoding Capacity
seed: 20261202
N_signal: 1024
fs_hz: 1000.0
n_components: 5
---

# Invention Archive — Daily Session 2026-12-02

**Session ID:** `IA-2026-336-T6`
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
plus Gaussian noise ($\sigma_n = 0.0534$):

$$x(t) = \sum_{k=1}^{5} A_k \cos(2\pi f_k t + \phi_k) + \eta(t)$$

True components: $f \in \{14.24, 26.47, 57.19, 58.56, 122.89\}$ Hz,
$A \in \{0.757, 0.581, 0.530, 0.512, 0.103\}$.

---

## 3. SpectraNova FFT Decomposition

Frequency resolution: $\Delta f = f_s / N = 0.977$ Hz.

### 3.1 Component Recovery

| $f_{\rm true}$ (Hz) | $A_{\rm true}$ | $f_{\rm det}$ (Hz) | $A_{\rm det}$ | $|f_{\rm err}|$ (Hz) | $C_k$ (bits) |
|---:|---:|---:|---:|---:|---:|
| 14.24 | 0.7572 | 14.65 | 0.5620 | 0.412 | 15.789 |
| 26.47 | 0.5812 | 26.37 | 0.5479 | 0.101 | 15.716 |
| 57.19 | 0.5299 | 58.59 | 0.4427 | 1.408 | 15.101 |
| 122.89 | 0.1029 | 123.05 | 0.0960 | 0.159 | 10.690 |

### 3.2 System-Level Statistics

| Metric | Value |
|---|---|
| Total signal SNR | 24.09 dB |
| Total FRAE encoding capacity $\sum_k C_k$ | **57.2964 bits** |
| Spectral flatness (Wiener entropy proxy) | 0.006175 |
| Participation ratio (effective components) | 6.59 |
| Noise floor $\sigma_n$ | 0.05344 |

---

## 4. Shannon-Hartley Per-Component Capacity

For each detected component with amplitude $A_k$ in additive white noise
of variance $\sigma_n^2$, the per-component encoding capacity is:

$$C_k = \log_2\!\left(1 + \frac{A_k^2/2}{\sigma_n^2/N}\right) \text{ bits}$$

Total capacity across 4 matched components:
$C_{\rm total} = 57.2964$ bits.

---

## 5. Spectral Flatness

The **Wiener entropy** (spectral flatness measure):

$$\mathrm{SFM} = \frac{\exp\bigl(\langle \ln S(f) \rangle\bigr)}{\langle S(f) \rangle}
  = 0.006175$$

$\mathrm{SFM} \to 1$: white noise (maximally flat).
$\mathrm{SFM} \to 0$: tonal / highly structured signal.
The value $0.0062$ indicates a
highly structured signal with clear tonal components.

---
*IA-2026-336-T6 · 2026-12-02 · seed 20261202*
