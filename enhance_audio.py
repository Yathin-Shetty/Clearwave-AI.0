# ──────────────────────────────────────────────────────────────────────
# enhance_audio.py
# Multi‑stage “Crystal‑Clear” audio enhancer (no UI, pure Python)
# ──────────────────────────────────────────────────────────────────────
"""
Usage:
    python enhance_audio.py  INPUT.wav  [--ref REFERENCE.wav]
                               [--strength 1.2] [--preserve-music]
                               [--output ENHANCED.wav]

Options:
    --ref           Path to a noise‑reference recording (used for ANC).
    --strength      Aggressiveness of the spectral noise canceller
                    (default 1.0, range ≈0.2‑2.0).
    --preserve-music  Keep tonal music/content while suppressing broadband noise.
    --output        Destination file (default: input name with "_enh.wav").
"""

import argparse
import os
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft, istft

TARGET_FS = 16_000                     # common internal sampling rate

# ----------------------------------------------------------------------
# 1️⃣  Basic helpers
# ----------------------------------------------------------------------
def _to_float32(arr: np.ndarray) -> np.ndarray:
    """Convert int PCM to float‑32 in the range [-1, 1]."""
    if arr.dtype.kind == "i":
        return arr.astype(np.float32) / np.iinfo(arr.dtype).max
    return arr.astype(np.float32)

def _resample(arr: np.ndarray, src: int, dst: int = TARGET_FS) -> np.ndarray:
    if src == dst:
        return arr
    from scipy.signal import resample_poly
    g = np.gcd(src, dst)
    return resample_poly(arr, dst // g, src // g).astype(np.float32)

def highpass(arr: np.ndarray, fs: int, cutoff: float = 30.0) -> np.ndarray:
    """Gentle 2nd‑order high‑pass to drop DC/sub‑sonic rumble."""
    if fs <= cutoff * 2.5 or len(arr) < 32:
        return arr
    sos = butter(2, cutoff / (fs / 2.0), btype="high", output="sos")
    return sosfiltfilt(sos, arr).astype(np.float32)

# ----------------------------------------------------------------------
# 2️⃣  Adaptive Noise Cancellation (NLMS) – optional, uses a reference mic
# ----------------------------------------------------------------------
def nlms_anc(mix: np.ndarray, ref: np.ndarray,
             filter_len: int = 512, mu: float = 0.25,
             eps: float = 1e-6) -> np.ndarray:
    """Time‑domain NLMS canceller. Returns the error (cleaned) signal."""
    n = len(mix)
    if len(ref) < n:
        ref = np.pad(ref, (0, n - len(ref)))
    else:
        ref = ref[:n]
    w = np.zeros(filter_len, dtype=np.float64)
    buf = np.zeros(filter_len, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    mix_f = mix.astype(np.float64)
    ref_f = ref.astype(np.float64)
    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = ref_f[i]
        y = np.dot(w, buf)
        e = mix_f[i] - y
        out[i] = e
        power = np.dot(buf, buf) + eps
        w += (mu / power) * e * buf
    # keep the filter only if it actually reduced energy (>5 % drop)
    if np.mean(out ** 2) > np.mean(mix_f ** 2) * 0.95:
        return mix.astype(np.float32)
    return out.astype(np.float32)

# ----------------------------------------------------------------------
# 3️⃣  Spectral Noise Cancellation (MCRA + decision‑directed Wiener)
# ----------------------------------------------------------------------
def _stft_params():
    """STFT geometry used throughout the pipeline."""
    n_fft = 1024
    hop = 256                     # 75 % overlap
    win = np.hanning(n_fft).astype(np.float32)
    return n_fft, hop, win

def enc_spectral(x: np.ndarray, fs: int,
                 ref_audio: np.ndarray = None,
                 strength: float = 1.0,
                 preserve_music: bool = False) -> np.ndarray:
    """
    Environmental Noise Cancellation.
    - MCRA‑style minimum‑statistics PSD tracking.
    - Optional reference PSD.
    - `preserve_music` protects tonal & harmonic peaks.
    """
    n_fft, hop, win = _stft_params()
    _, _, Z = stft(x, fs, window=win, nperseg=n_fft, noverlap=n_fft - hop)
    mag2 = np.abs(Z) ** 2
    # --------------------------------------------------------------
    # Reference PSD (if any)
    # --------------------------------------------------------------
    ref_psd = None
    if ref_audio is not None and len(ref_audio) > 0:
        _, _, Zr = stft(ref_audio, fs, window=win,
                        nperseg=n_fft, noverlap=n_fft - hop)
        ref_psd = np.mean(np.abs(Zr) ** 2, axis=1)
    # --------------------------------------------------------------
    # Initialise noise PSD
    # --------------------------------------------------------------
    if ref_psd is not None:
        noise_psd = ref_psd.copy()
        oversub = 1.0 + 0.25 * max(0.0, strength - 1.0)
    elif preserve_music:
        frame_e = np.mean(mag2, axis=0)
        quiet_idx = frame_e <= np.percentile(frame_e, 8)
        quiet_psd = np.mean(mag2[:, quiet_idx], axis=1)
        from scipy.ndimage import minimum_filter1d, uniform_filter1d
        trough = uniform_filter1d(
            minimum_filter1d(np.median(mag2, axis=1), size=21), size=11
        )
        noise_psd = np.minimum(quiet_psd, trough * 1.35)
        oversub = 1.0 + 0.65 * np.clip(strength, 0.2, 1.8)
    else:
        noise_psd = np.percentile(mag2, 20, axis=1)
        oversub = 1.15 + 1.0 * np.clip(strength, 0.2, 2.0)
    # --------------------------------------------------------------
    # Minimum‑statistics tracker (MCRA)
    # --------------------------------------------------------------
    S = mag2[:, 0].copy()
    S_min = S.copy()
    alpha_s = 0.85
    alpha_dd = 0.88
    gain_floor = 0.06 if preserve_music else max(0.03, 0.07 - 0.025 * strength)
    prev_gain = np.ones(mag2.shape[0], dtype=np.float32)
    out = np.zeros_like(Z, dtype=np.complex64)
    for t in range(mag2.shape[1]):
        S = alpha_s * S + (1 - alpha_s) * mag2[:, t]
        S_min = np.minimum(S_min, S)
        gamma = mag2[:, t] / (noise_psd + 1e-10)
        xi = alpha_dd * (prev_gain ** 2) * gamma + (1 - alpha_dd) * np.maximum(gamma - 1, 0)
        gain = xi / (1 + xi)
        gain = np.maximum(gain, gain_floor)
        gain *= oversub
        out[:, t] = gain * Z[:, t]
        prev_gain = gain
        noise_psd = 0.9 * noise_psd + 0.1 * (mag2[:, t] - gain * mag2[:, t])
    _, recovered = istft(out, fs, window=win,
                         nperseg=n_fft, noverlap=n_fft - hop)
    return recovered.astype(np.float32)

# ----------------------------------------------------------------------
# 4️⃣  Make audible – soft compressor + make‑up gain
# ----------------------------------------------------------------------
def make_audible(arr: np.ndarray, target_rms: float = 0.30) -> np.ndarray:
    """Simple compressor + make‑up gain; avoids clipping."""
    if len(arr) == 0:
        return arr
    rms = np.sqrt(np.mean(arr ** 2))
    if rms < 1e-6:
        return arr
    arr = arr * min(18.0, 0.18 / rms)
    win = 400                     # ≈25 ms at 16 kHz
    sq = arr.astype(np.float64) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win) / win, mode="same") + 1e-8)
    thresh, ratio = 0.14, 3.0
    comp_gain = np.where(
        env > thresh,
        (thresh * (env / thresh) ** (1.0 / ratio)) / env,
        1.0,
    )
    comp_gain = np.convolve(comp_gain, np.ones(600) / 600, mode="same")
    y = (arr * comp_gain).astype(np.float32)
    out_rms = np.sqrt(np.mean(y ** 2))
    if out_rms > 1e-6:
        y = y * min(4.0, target_rms / out_rms)
    over = np.abs(y) > 0.78
    if np.any(over):
        y[over] = np.sign(y[over]) * (
            0.78 + 0.18 * np.tanh((np.abs(y[over]) - 0.78) / 0.18)
        )
    peak = np.max(np.abs(y))
    if peak > 0.96:
        y = y * (0.96 / peak)
    return y.astype(np.float32)

# ----------------------------------------------------------------------
# 5️⃣  End‑to‑end processing
# ----------------------------------------------------------------------
def enhance(
    mix_path: str,
    ref_path: str | None = None,
    strength: float = 1.0,
    preserve_music: bool = False,
) -> tuple[np.ndarray, int]:
    """Load, enhance, and return processed audio (float32, TARGET_FS)."""
    mix, fs_mix = sf.read(mix_path)
    mix = _to_float32(mix)
    mix = _resample(mix, fs_mix)
    ref = None
    if ref_path:
        ref, fs_ref = sf.read(ref_path)
        ref = _to_float32(ref)
        ref = _resample(ref, fs_ref)
    mix = highpass(mix, TARGET_FS)
    if ref is not None:
        mix = nlms_anc(mix, ref)
    enhanced = enc_spectral(
        mix,
        TARGET_FS,
        ref_audio=ref,
        strength=strength,
        preserve_music=preserve_music,
    )
    enhanced = make_audible(enhanced)
    return enhanced, TARGET_FS

# ----------------------------------------------------------------------
# 6️⃣  CLI entry point
# ----------------------------------------------------------------------
def _parse_args():
    parser = argparse.ArgumentParser(description="Crystal‑Clear audio enhancer")
    parser.add_argument("input", help="Noisy input WAV/MP3/…")
    parser.add_argument(
        "--ref", help="Noise‑reference file (used for ANC)", default=None
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Aggressiveness of spectral canceller (0.2‑2.0)",
    )
    parser.add_argument(
        "--preserve-music",
        action="store_true",
        help="Keep tonal music while still removing broadband noise",
    )
    parser.add_argument(
        "--output",
        help="Destination file (defaults to <input>_enh.wav)",
        default=None,
    )
    return parser.parse_args()

def main():
    args = _parse_args()
    out_path = (
        args.output
        if args.output
        else os.path.splitext(args.input)[0] + "_enh.wav"
    )
    enhanced, fs = enhance(
        args.input,
        ref_path=args.ref,
        strength=args.strength,
        preserve_music=args.preserve_music,
    )
    sf.write(out_path, enhanced, fs)
    print(f"✅ Enhanced audio written to: {out_path}")

if __name__ == "__main__":
    main()
# ──────────────────────────────────────────────────────────────────────