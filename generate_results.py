"""
generate_results.py — Batch evaluation on Validation Dataset.
Computes SNR improvement for all 10 cases and saves validation_results.csv.
"""

import os
import csv
import numpy as np
from scipy.io import wavfile
from solution import recover, _to_float32

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "data", "ss26-dsp-Cipher-Z-main", "DSP_Track_Silicon_Sprint_Rev")
VAL_DIR  = os.path.join(BASE, "Validation_Dataset_Rev_2")
OUT_DIR  = os.path.join(ROOT, "validation_outputs")
CSV_PATH = os.path.join(OUT_DIR, "validation_results.csv")
os.makedirs(OUT_DIR, exist_ok=True)

def to_int16(arr):
    int_max = np.iinfo(np.int16).max
    return np.clip(arr * int_max, -int_max, int_max).astype(np.int16)

def snr_db(clean, estimate):
    """SNR(dB) = 10 * log10( E[clean^2] / E[(clean - estimate)^2] )"""
    signal_power = np.mean(clean ** 2)
    error_power  = np.mean((clean - estimate) ** 2)
    return 10.0 * np.log10(signal_power / (error_power + 1e-10))

rows = []
for case_name in sorted(os.listdir(VAL_DIR)):
    case_path = os.path.join(VAL_DIR, case_name)
    if not os.path.isdir(case_path):
        continue

    clean_p  = os.path.join(case_path, "clean.wav")
    mix_p    = os.path.join(case_path, "mixture.wav")
    ref_p    = os.path.join(case_path, "reference.wav")

    if not all(os.path.exists(p) for p in [clean_p, mix_p, ref_p]):
        print(f"  Skipping {case_name}: missing files")
        continue

    fs_c, clean   = wavfile.read(clean_p)
    fs_m, mixture = wavfile.read(mix_p)
    fs_r, ref     = wavfile.read(ref_p)

    clean_f   = _to_float32(clean)
    mixture_f = _to_float32(mixture)
    ref_f     = _to_float32(ref)

    # Input SNR (mixture vs clean)
    snr_in  = snr_db(clean_f, mixture_f)

    # Phase 2 recovery (NLMS + residual Wiener)
    recovered = recover(mixture_f, fs_m, noise_ref=ref_f)

    # Output SNR
    snr_out = snr_db(clean_f, recovered)
    snr_imp = snr_out - snr_in

    # Save recovered WAV
    out_wav = os.path.join(OUT_DIR, f"{case_name}_recovered.wav")
    wavfile.write(out_wav, fs_m, to_int16(recovered))

    print(f"  {case_name}: SNR {snr_in:.2f} → {snr_out:.2f} dB  (Δ {snr_imp:+.2f} dB)")
    rows.append([case_name, f"{snr_in:.2f}", f"{snr_out:.2f}", f"{snr_imp:.2f}"])

with open(CSV_PATH, "w", newline='') as f:
    w = csv.writer(f)
    w.writerow(["case", "SNR_input_dB", "SNR_output_dB", "SNR_improvement_dB"])
    w.writerows(rows)

improvements = [float(r[3]) for r in rows]
print(f"\nAverage SNR improvement: {np.mean(improvements):+.2f} dB")
print(f"Results saved → {CSV_PATH}")
