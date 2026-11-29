"""
Benchmark script for ClearWave AI.
Measures processing time, per‑frame latency, and SNR improvement (when a reference file is available).
Usage: python benchmark.py
"""
import time, os, math
import numpy as np

# Add project root to sys.path for imports
import sys
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Import pipeline components
from clearwave.classifier.noise_classifier import classify
from clearwave.decision_engine import get_parameters
from enhance_audio import enc_spectral, make_audible, snr_db
from scipy.io import wavfile

# Helper to load wav and resample to TARGET_FS if needed (reuse function from enhance_audio)
TARGET_FS = 16000

def load_wav(path):
    fs, data = wavfile.read(path)
    data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    # simple resample if needed (not high‑quality, just for benchmark)
    if fs != TARGET_FS:
        from scipy.signal import resample_poly
        g = math.gcd(fs, TARGET_FS)
        data = resample_poly(data, TARGET_FS // g, fs // g).astype(np.float32)
    return data, TARGET_FS

# Test files – using a few cases from the dataset (mix + optional reference)
BASE = os.path.join(os.path.dirname(__file__), "data", "ss26-dsp-Cipher-Z-main", "DSP_Track_Silicon_Sprint_Rev", "Validation_Dataset_Rev_2")
cases = [
    {"mix": os.path.join(BASE, "case_001", "mixture.wav"), "ref": os.path.join(BASE, "case_001", "reference.wav")},
    {"mix": os.path.join(BASE, "case_002", "mixture.wav"), "ref": os.path.join(BASE, "case_002", "reference.wav")},
    {"mix": os.path.join(BASE, "case_003", "mixture.wav"), "ref": None},
]

results = []
for idx, case in enumerate(cases, 1):
    mix_path = case["mix"]
    ref_path = case["ref"]
    mix, fs = load_wav(mix_path)
    ref = None
    if ref_path and os.path.exists(ref_path):
        ref, _ = load_wav(ref_path)
    # Start timing
    start = time.perf_counter()
    # Classification (using the whole signal for simplicity – real‑time would use frames)
    noise_type = classify(mix, TARGET_FS)
    intensity = float(np.sqrt(np.mean(mix ** 2)) / 0.5
    params = get_parameters(noise_type, intensity)
    # Apply spectral ENC and make audible
    enhanced = enc_spectral(mix, TARGET_FS, ref_audio=ref, strength=params["strength"], preserve_music=params["preserve_music"])
    enhanced = make_audible(enhanced)
    duration = time.perf_counter() - start
    latency_ms_per_sec = (duration / len(mix)) * TARGET_FS * 1000  # ms per second of audio
    snr_before = None
    snr_after = None
    if ref is not None:
        snr_before = snr_db(ref, mix)
        snr_after = snr_db(ref, enhanced)
    results.append({
        "case": idx,
        "noise_type": noise_type,
        "strength": params["strength"],
        "preserve_music": params["preserve_music"],
        "time_s": round(duration, 4),
        "latency_ms_per_sec": round(latency_ms_per_sec, 2),
        "snr_before": None if snr_before is None else round(snr_before, 2),
        "snr_after": None if snr_after is None else round(snr_after, 2),
    })

# Print summary
print("ClearWave AI Benchmark Results")
print("Case | Noise | Strength | Preserve | Time(s) | Latency(ms/s) | SNR_before(dB) | SNR_after(dB)")
for r in results:
    print(f"{r['case']:>4} | {r['noise_type']:<6} | {r['strength']:<8} | {str(r['preserve_music']):<8} | {r['time_s']:<7} | {r['latency_ms_per_sec']:<13} | {r['snr_before'] if r['snr_before'] is not None else '-':<13} | {r['snr_after'] if r['snr_after'] is not None else '-':<12}")
