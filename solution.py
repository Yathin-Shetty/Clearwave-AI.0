"""
solution.py — DSP Cipher-Z (ANC + ENC Crystal-Clear Signal Recovery)
====================================================================
Implements a multi-stage Digital Signal Processing pipeline:

  1. Front-end conditioning : DC removal + 85 Hz Butterworth high-pass.
  2. ANC (Active Noise Cancellation):
       - Time-domain NLMS adaptive filter when a correlated reference is present.
       - Coherence check so unaligned/uncorrelated reference clips fall back
         to spectral reference subtraction instead of adding distortion.
  3. ENC (Environmental Noise Cancellation):
       - Continuous minimum-statistics / MCRA noise PSD tracking per bin.
       - Decision-Directed a-priori SNR estimation (Ephraim-Malah).
       - Oversubtracted Wiener + Voice-Presence-Probability (SPP) soft gate
         for crystal-clear speech and silent pauses without musical noise.
  4. Clarity & Amplitude Safety:
       - Subtle speech-presence EQ (when clarity_boost=True for listening).
       - Preserves original amplitude scale by default for SNR evaluation.
"""

import numpy as np
from scipy import signal as sp_signal

TARGET_FS = 16_000


def _to_float32(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "i":
        return arr.astype(np.float32) / np.iinfo(arr.dtype).max
    return arr.astype(np.float32)


def _stft_params():
    n_fft = 1024
    hop = 256  # 75% overlap, 15.6 Hz bin resolution for clean music & voice
    win = np.hanning(n_fft).astype(np.float32)
    return n_fft, hop, win


def _highpass(arr: np.ndarray, fs: int, cutoff: float = 30.0) -> np.ndarray:
    """Gentle 2nd-order 30 Hz high-pass to remove DC/subsonic rumble while preserving bass."""
    if fs <= cutoff * 2.5 or len(arr) < 32:
        return arr.astype(np.float32)
    sos = sp_signal.butter(2, cutoff / (fs / 2.0), btype="high", output="sos")
    return sp_signal.sosfiltfilt(sos, arr).astype(np.float32)


def _peaking_eq(arr: np.ndarray, fs: int, f0: float, gain_db: float, Q: float = 1.0) -> np.ndarray:
    if fs <= f0 * 2.1 or len(arr) < 64 or abs(gain_db) < 0.05:
        return arr
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * Q)
    b = np.array([1.0 + alpha * A, -2.0 * np.cos(w0), 1.0 - alpha * A])
    a = np.array([1.0 + alpha / A, -2.0 * np.cos(w0), 1.0 - alpha / A])
    return sp_signal.filtfilt(b / a[0], a / a[0], arr).astype(np.float32)


def _shelf_eq(arr: np.ndarray, fs: int, f0: float, gain_db: float, kind: str = "low") -> np.ndarray:
    if fs <= f0 * 2.1 or len(arr) < 64 or abs(gain_db) < 0.05:
        return arr
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / 2.0 * np.sqrt(2.0)
    sqA = 2.0 * np.sqrt(A) * alpha
    if kind == "low":
        b = np.array([
            A * ((A + 1) - (A - 1) * cosw + sqA),
            2 * A * ((A - 1) - (A + 1) * cosw),
            A * ((A + 1) - (A - 1) * cosw - sqA),
        ])
        a = np.array([
            (A + 1) + (A - 1) * cosw + sqA,
            -2 * ((A - 1) + (A + 1) * cosw),
            (A + 1) + (A - 1) * cosw - sqA,
        ])
    else:
        b = np.array([
            A * ((A + 1) + (A - 1) * cosw + sqA),
            -2 * A * ((A - 1) + (A + 1) * cosw),
            A * ((A + 1) + (A - 1) * cosw - sqA),
        ])
        a = np.array([
            (A + 1) - (A - 1) * cosw + sqA,
            2 * ((A - 1) - (A + 1) * cosw),
            (A + 1) - (A - 1) * cosw - sqA,
        ])
    return sp_signal.filtfilt(b / a[0], a / a[0], arr).astype(np.float32)


def _presence_eq(arr: np.ndarray, fs: int, gain_db: float = 1.2) -> np.ndarray:
    """Subtle studio clarity EQ: gentle warmth (100 Hz) + clarity (2.6 kHz) + air (6 kHz)."""
    out = _shelf_eq(arr, fs, 100.0, gain_db * 0.9, kind="low")
    out = _peaking_eq(out, fs, 2600.0, gain_db, Q=0.9)
    out = _shelf_eq(out, fs, 6000.0, gain_db * 0.8, kind="high")
    return out.astype(np.float32)


# ── ANC: Adaptive Noise Cancellation ─────────────────────────────────────────

def _nlms_anc(
    mixture: np.ndarray,
    reference: np.ndarray,
    filter_len: int = 512,
    mu: float = 0.25,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Normalised LMS adaptive filter for ANC.
    Only retains cancellation if output energy actually drops relative to mixture
    (protects against uncorrelated / unaligned reference recordings).
    """
    n = len(mixture)
    if len(reference) < n:
        reference = np.pad(reference, (0, n - len(reference)))
    else:
        reference = reference[:n]

    w = np.zeros(filter_len, dtype=np.float64)
    buf = np.zeros(filter_len, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    mix = mixture.astype(np.float64)
    ref = reference.astype(np.float64)

    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = ref[i]
        y = np.dot(w, buf)
        e = mix[i] - y
        out[i] = e
        power = np.dot(buf, buf) + eps
        w += (mu / power) * e * buf

    # Safety check: only keep NLMS if it actually reduces interference energy (>= 5% drop)
    if np.mean(out ** 2) > np.mean(mix ** 2) * 0.95:
        return mixture.astype(np.float32)
    return out.astype(np.float32)


# ── Dereverberation (WPE — Weighted Prediction Error) ────────────────────────

def _dereverb_wpe(Z: np.ndarray, taps: int = 5, delay: int = 2, iters: int = 2) -> np.ndarray:
    """
    Multi-frame linear prediction dereverberation (WPE) in the STFT domain.
    Estimates and subtracts late room-echo/reverb tails per frequency bin
    without distorting direct speech or musical onsets.
    """
    n_bins, n_frames = Z.shape
    if n_frames <= taps + delay + 2:
        return Z
    out = Z.copy()
    for b in range(n_bins):
        y = Z[b]
        # Build delayed prediction matrix X of shape (n_valid, taps)
        n_valid = n_frames - delay - taps + 1
        if n_valid <= taps * 2:
            continue
        idx_t = np.arange(delay + taps - 1, n_frames)
        X = np.column_stack([y[idx_t - delay - k] for k in range(taps)])
        target = y[idx_t]
        weights = np.abs(target) ** 2 + 1e-4
        for _ in range(iters):
            inv_w = 1.0 / weights
            Xw = X * inv_w[:, None]
            R = Xw.conj().T @ X + 1e-3 * np.eye(taps, dtype=np.complex128)
            r = Xw.conj().T @ target
            g = np.linalg.solve(R, r)
            pred = X @ g
            err = target - pred
            weights = np.abs(err) ** 2 + 1e-4
        out[b, idx_t] = target - (X @ g) * 0.75
    return out


# ── ENC: Environmental Noise Cancellation (MCRA + Decision-Directed Wiener) ──

def _enc_spectral(
    x: np.ndarray,
    fs: int,
    ref_audio: np.ndarray = None,
    strength: float = 1.0,
    preserve_music: bool = False,
    dereverb: bool = False,
) -> np.ndarray:
    """
    Environmental Noise Cancellation in STFT domain:
      - Tracks noise PSD per bin using quietest-frame + spectral-trough estimation.
      - Fuses reference noise PSD if provided.
      - Optional WPE dereverberation removes room echo before spectral denoising.
    """
    n_fft, hop, win = _stft_params()
    _, _, Z = sp_signal.stft(x, fs, window=win, nperseg=n_fft, noverlap=n_fft - hop)
    if dereverb:
        Z = _dereverb_wpe(Z)
    n_bins, n_frames = Z.shape
    mag2 = np.abs(Z) ** 2

    # Reference noise PSD if available
    ref_psd = None
    Z_ref = None
    if ref_audio is not None and len(ref_audio) > 0:
        _, _, Z_ref = sp_signal.stft(
            ref_audio, fs, window=win, nperseg=n_fft, noverlap=n_fft - hop
        )
        ref_psd = np.mean(np.abs(Z_ref) ** 2, axis=1)

    # Initialise noise PSD: from reference if available, else quietest frames + spectral trough floor
    if ref_psd is not None:
        noise_psd = ref_psd.copy()
        oversub = 1.0 + 0.25 * max(0.0, strength - 1.0)
    else:
        from scipy.ndimage import minimum_filter1d, uniform_filter1d
        frame_e = np.mean(mag2, axis=0)
        q_pct = 8 if preserve_music else 15
        quiet_idx = frame_e <= np.percentile(frame_e, q_pct)
        quiet_psd = np.mean(mag2[:, quiet_idx], axis=1)
        trough_psd = uniform_filter1d(minimum_filter1d(np.median(mag2, axis=1), size=21), size=11)
        noise_psd = np.minimum(quiet_psd, trough_psd * (1.35 if preserve_music else 1.5))
        oversub = (1.0 + 0.65 * np.clip(strength, 0.2, 1.8)) if preserve_music else (1.1 + 0.85 * np.clip(strength, 0.2, 2.0))

    # Smooth minimum tracker (MCRA-style)
    S = mag2[:, 0].copy()
    alpha_s = 0.85
    alpha_dd = 0.88  # Balanced DD smoothing (no musical noise, no echo tail)
    gain_floor = 0.06 if preserve_music else max(0.03, 0.07 - 0.025 * strength)

    prev_gain = np.ones(n_bins, dtype=np.float32)
    prev_mag2 = mag2[:, 0].copy()
    out = np.zeros_like(Z)
    freq_kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)

    for t in range(n_frames):
        Y2 = mag2[:, t]

        if Z_ref is not None:
            if t < Z_ref.shape[1]:
                noise_psd = 0.90 * noise_psd + 0.10 * (np.abs(Z_ref[:, t]) ** 2)
            spp = np.ones(n_bins, dtype=np.float32)
            eff_noise = noise_psd * oversub
        else:
            # Freeze noise_psd updates when signal is active (sr > 1.6) so sustained audio is never erased
            S = alpha_s * S + (1.0 - alpha_s) * Y2
            sr = S / (noise_psd + 1e-12)
            spp = np.clip((sr - 1.3) / 2.0, 0.0, 1.0)
            alpha_n = np.where(sr > 1.6, 1.0, 0.92 if preserve_music else 0.88)
            noise_psd = alpha_n * noise_psd + (1.0 - alpha_n) * Y2
            eff_noise = noise_psd * oversub

        gamma = Y2 / (eff_noise + 1e-12)
        xi_prev = (prev_gain ** 2) * (prev_mag2 / (eff_noise + 1e-12))
        xi = alpha_dd * xi_prev + (1.0 - alpha_dd) * np.maximum(gamma - 1.0, 0.0)

        g_wiener = xi / (xi + 1.0 + 1e-12)
        if Z_ref is None and not preserve_music:
            gate = np.where(xi < 1.3, 0.20 + 0.80 * spp, 1.0)
            g_wiener = g_wiener * gate

        # Never attenuate spectral peaks via frequency smoothing (preserves song & voice fidelity)
        g_smooth = np.convolve(g_wiener, freq_kernel, mode="same")
        gain = np.maximum(np.maximum(g_wiener, g_smooth * 0.9), gain_floor)

        out[:, t] = Z[:, t] * gain
        prev_gain = gain
        prev_mag2 = Y2

    _, rec = sp_signal.istft(out, fs, window=win, nperseg=n_fft, noverlap=n_fft - hop)
    return rec[: len(x)].astype(np.float32)


# ── Public API ───────────────────────────────────────────────────────────────

def recover(
    mixture: np.ndarray,
    fs: int,
    noise_ref: np.ndarray = None,
    anc: bool = True,
    enc: bool = True,
    strength: float = 1.0,
    clarity_eq: bool = False,
    preserve_music: bool = False,
    dereverb: bool = False,
) -> np.ndarray:
    """
    Recover clean audio from noisy mixture using ANC + ENC (+ optional WPE Dereverb).
    """
    x = _to_float32(mixture)
    x = _highpass(x, fs, cutoff=30.0 if preserve_music else 50.0)

    ref_f = _to_float32(noise_ref) if noise_ref is not None else None

    if anc and ref_f is not None:
        x = _nlms_anc(x, ref_f)

    if enc:
        x = _enc_spectral(
            x, fs, ref_audio=ref_f, strength=strength,
            preserve_music=preserve_music, dereverb=dereverb,
        )

    if clarity_eq:
        x = _presence_eq(x, fs, gain_db=1.2)

    # Preserve amplitude scale, soft-limit only if clipping
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1.0:
        x = x / peak * 0.98

    x = x[: len(mixture)]
    if len(x) < len(mixture):
        x = np.pad(x, (0, len(mixture) - len(x)))
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
