<<<<<<< HEAD
# DSP Cipher‑Z — Signal Recovery via Wiener Filtering

> Silicon Sprint 2026 · Track 4: Digital Signal Processing

---

## Problem Statement

Real‑world message signals are routinely corrupted by noise and interference. This track challenges teams to recover the clean speech signal from a noisy mixture using Python-based DSP algorithms, judged on **Signal‑to‑Noise Ratio (SNR) improvement**.

**Phase 1 — Blind recovery:** Given only the noisy mixture, estimate and suppress the interference.  
**Phase 2 — Reference-aided recovery:** A reference signal (correlated with, but not identical to, the actual interference) is also provided. Use it to improve suppression.

---

## Approach: Adaptive NLMS + VAD-guided Spectral Wiener Filter

A two-phase algorithm that addresses non-stationary noise, correlated interference, and blind operation.

---

### Phase 2 — NLMS Adaptive Filter + Residual Wiener

When a reference signal is available:

**Step 1 — NLMS Adaptive Filter**

The Normalised Least Mean Squares (NLMS) filter models the interference as a linearly filtered version of the reference and subtracts it in real time:

$$\hat{d}[n] = \mathbf{w}^T[n]\,\mathbf{x}[n]$$

$$e[n] = y[n] - \hat{d}[n]$$

$$\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu}{\|\mathbf{x}[n]\|^2 + \varepsilon}\,e[n]\,\mathbf{x}[n]$$

- **Handles correlated noise** — the filter learns the transfer function between reference and actual interference.  
- **Handles time-varying noise** — weights update at every sample, tracking drifting interference.

**Step 2 — Residual Time-Varying Wiener Filter**

After NLMS, any residual noise is cleaned up with a Wiener gain applied per STFT bin, with the noise PSD updated frame-by-frame using an exponential moving average (α = 0.90):

$$\hat{P}_{noise}(f, t) = \alpha\,\hat{P}_{noise}(f, t{-}1) + (1-\alpha)\,|R(f,t)|^2$$

$$H(f,t) = \frac{|Y(f,t)|^2}{|Y(f,t)|^2 + \hat{P}_{noise}(f,t)}$$

---

### Phase 1 — VAD-guided Blind Spectral Subtraction

When no reference is available:

1. **Voice Activity Detection (VAD):** Short-time RMS energy identifies silence frames (bottom 20th percentile × 2.5 threshold).  
2. **Noise PSD from silence frames:** Initialise the noise estimate from frames where only noise is present — no need for a separate reference.  
3. **Exponential tracking:** Noise PSD is updated continuously during detected silence, tracking slow-drifting non-stationary noise (α = 0.85).  
4. **Per-frame Wiener gain** applied independently at each time-frequency bin.

---

## Project Structure

```
DSP_CipherZ/
│   main.py                  ← CLI entry-point
│   solution.py              ← Core algorithm (submittable)
│   app.py                   ← Flask web UI for interactive demo
│   generate_results.py      ← Batch validation evaluator
│   requirements.txt
│
└─ data/
   └─ ss26-dsp-Cipher-Z-main/
        └─ DSP_Track_Silicon_Sprint_Rev/
            ├─ Development_Dataset_Rev_2/   ← case_001 … case_010
            └─ Validation_Dataset_Rev_2/    ← case_001 … case_010
```

---

## Signal Specifications

| Parameter          | Value         |
|--------------------|---------------|
| Sampling Frequency | 16,000 Hz     |
| Duration           | 5 seconds     |
| Number of Samples  | 80,000        |
| Channels           | 1 (mono)      |
| Data Type          | float32       |
| Amplitude Range    | –1.0 to +1.0  |

---

## Setup & Installation

```powershell
pip install numpy scipy Flask
```

Or using the requirements file:

```powershell
pip install -r requirements.txt
```

---

## Running the Solution

### Option 1 — CLI (single case)

```powershell
python main.py mixture.wav reference.wav recovered.wav
```

### Option 2 — Web UI

```powershell
python app.py
# Then open http://localhost:5000 in your browser
# Upload mixture.wav and reference.wav → download recovered.wav
```

### Option 3 — Batch validation

```powershell
python generate_results.py
# Outputs recovered WAVs + validation_results.csv
```

---

## Validation Results

| Case     | SNR Input (dB) | SNR Output (dB) | SNR Improvement (dB) |
|----------|---------------|-----------------|----------------------|
| case_001 | –2.05         | +0.05           | **+2.10**            |
| case_002 | –1.87         | +1.75           | **+3.63**            |
| case_003 | –4.91         | +2.72           | **+7.63**            |
| case_004 | +0.92         | +2.64           | **+1.72**            |
| case_005 | –6.18         | +2.16           | **+8.34**            |
| case_006 | –6.23         | +0.75           | **+6.98**            |
| case_007 | –2.46         | +1.83           | **+4.29**            |
| case_008 | –0.96         | +3.96           | **+4.92**            |
| case_009 | –3.64         | +4.26           | **+7.90**            |
| case_010 | +3.96         | +2.56           | –1.40 *(already clean)* |

**Average SNR improvement: +4.61 dB** across all 10 validation cases.

> [!NOTE]
> NLMS adaptive filtering brings 9 out of 10 cases to positive SNR territory. Case_010 had the highest input SNR and saw a slight reduction — a known NLMS artefact when interference is minimal.

---

## Submission Checklist

- [x] `solution.py` — complete algorithm implementation
- [x] `requirements.txt` — `numpy`, `scipy`, `Flask`
- [x] `validation_results.csv` — SNR metrics for all 10 validation cases
- [ ] `technical_report.pdf` — brief description of approach (max 4 pages, to be written)

> [!IMPORTANT]
> The organisers will run your solution on **hidden test signals**. The algorithm is fully automated and requires no manual intervention — it reads a mixture WAV, applies the filter, and returns a recovered WAV.

---

## DSP Principles Used

- **STFT / Time-Frequency Analysis:** 512-sample Hann-windowed frames with 75% overlap give fine time and frequency resolution.
- **NLMS Adaptive Filtering:** Gradient-descent weight update normalised by input power — stable and fast-converging even for non-stationary noise.
- **Voice Activity Detection:** Energy-based thresholding identifies noise-only frames for reference-free PSD estimation.
- **Exponential Moving Average PSD:** Per-frame PSD smoothing (α = 0.85–0.90) tracks slowly time-varying interference without over-fitting.
- **Wiener Gain (MMSE Estimator):** Minimum mean-square error gain per time-frequency bin preserves speech energy while suppressing noise.

---

## Limitations

- **Case_010 regression (–1.40 dB):** Already-clean input + NLMS over-adaptation introduced mild distortion. A guard on input SNR can disable NLMS when input is already clean.
- **Very rapidly varying noise:** Increasing NLMS step size `mu` or reducing filter length can improve tracking at the cost of residual noise.
- **Non-linear/impulsive noise:** Wiener and NLMS assume additive Gaussian noise; impulsive or clipped noise would require median filtering pre-processing.

---

## AI Disclosure

Portions of this implementation were developed with AI-assisted code suggestion tools. All algorithmic choices, parameter tuning, and verification were performed by the team.
=======
PLEASE refer to the docs for the Problem Statement.
All the best!
>>>>>>> 69d41920e34b86a1ea8d12bea099246c702feae1
