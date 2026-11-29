"""
main.py — CLI entry-point for DSP Cipher-Z signal recovery.
"""

import argparse
import numpy as np
from scipy.io import wavfile
from solution import recover, _to_float32

def to_int16(arr: np.ndarray) -> np.ndarray:
    int_max = np.iinfo(np.int16).max
    return np.clip(arr * int_max, -int_max, int_max).astype(np.int16)

def main():
    parser = argparse.ArgumentParser(
        description="Recover clean audio from a noisy mixture (Wiener + NLMS adaptive filter)."
    )
    parser.add_argument("mixture", help="Path to noisy mixture WAV")
    parser.add_argument("output", help="Path to save recovered WAV")
    parser.add_argument("--noise_ref", default=None,
                        help="(Phase 2) Path to noise reference WAV. "
                             "Omit for blind Phase 1 recovery.")
    args = parser.parse_args()

    fs, mix_data = wavfile.read(args.mixture)
    mixture_f = _to_float32(mix_data)

    noise_ref_f = None
    if args.noise_ref:
        fs_r, ref_data = wavfile.read(args.noise_ref)
        if fs_r != fs:
            raise ValueError("Sampling rates must match.")
        noise_ref_f = _to_float32(ref_data)

    print(f"Processing: {args.mixture}")
    print(f"Mode: {'Phase 2 (adaptive)' if noise_ref_f is not None else 'Phase 1 (blind VAD)'}")

    recovered = recover(mixture_f, fs, noise_ref=noise_ref_f)
    wavfile.write(args.output, fs, to_int16(recovered))
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
