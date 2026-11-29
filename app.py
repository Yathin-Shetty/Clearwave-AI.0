"""
app.py — DSP Cipher-Z Studio (ANC + ENC Audio Workstation)
"""

import os
from flask import Flask, request, jsonify, send_file, make_response, render_template_string, render_template, redirect, redirect
import io
import csv
import zipfile
import base64
import tempfile
import subprocess
import shutil
import numpy as np
from math import gcd
from scipy.io import wavfile
from scipy.signal import resample_poly, stft
from solution import recover, _to_float32

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
TARGET_FS = 16_000

SAMPLE_CASE_DIR = os.path.join(
    os.path.dirname(__file__),
    "data",
    "ss26-dsp-Cipher-Z-main",
    "DSP_Track_Silicon_Sprint_Rev",
    "Validation_Dataset_Rev_2",
    "case_005",
)


# ── universal audio loader ────────────────────────────────────────────────────

def _try_soundfile(data: bytes):
    try:
        import soundfile as sf
        buf = io.BytesIO(data)
        arr, fs = sf.read(buf, dtype="float32", always_2d=False)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr.astype(np.float32), fs
    except Exception:
        return None


def _try_wavfile(data: bytes):
    try:
        buf = io.BytesIO(data)
        fs, arr = wavfile.read(buf)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return _to_float32(arr), fs
    except Exception:
        return None


def _try_ffmpeg(data: bytes):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    tmp_in = tempfile.NamedTemporaryFile(suffix=".audio", delete=False)
    tmp_out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        tmp_in.write(data)
        tmp_in.close()
        tmp_out.close()
        subprocess.run(
            [ffmpeg, "-y", "-i", tmp_in.name, "-ac", "1", "-ar", str(TARGET_FS), "-sample_fmt", "s16", tmp_out.name],
            capture_output=True,
            check=True,
        )
        fs, arr = wavfile.read(tmp_out.name)
        return _to_float32(arr), fs
    except Exception:
        return None
    finally:
        for f in (tmp_in.name, tmp_out.name):
            try:
                os.unlink(f)
            except OSError:
                pass


def load_audio_raw(data: bytes, filename: str = "audio") -> tuple[np.ndarray, int]:
    """Load audio preserving original channels (1D mono or 2D (samples, ch)) and sample rate."""
    for loader in (_try_soundfile, _try_wavfile, _try_ffmpeg):
        result = loader(data)
        if result is not None:
            arr, fs = result
            return arr.astype(np.float32), int(fs)
    raise ValueError(
        f"Could not decode '{filename}'. Try WAV, FLAC, OGG, or MP3/M4A/WebM in a modern browser."
    )


def load_audio(data: bytes, filename: str = "audio") -> tuple[np.ndarray, int]:
    arr, fs = load_audio_raw(data, filename)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr.astype(np.float32), int(fs)


def save_export_file(arr: np.ndarray, fs: int, export_fmt: str) -> tuple[str, str]:
    """Save processed audio (mono or stereo) as WAV or FLAC, returning (path, download_name)."""
    is_flac = export_fmt == "flac_orig"
    ext = ".flac" if is_flac else ".wav"
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp.close()
    if is_flac:
        import soundfile as sf
        sf.write(tmp.name, np.clip(arr, -1.0, 1.0), fs, format="FLAC")
    else:
        wavfile.write(tmp.name, fs, to_int16(arr))
    return tmp.name, f"recovered_crystal{ext}"


def resample_to(arr: np.ndarray, fs_in: int, fs_out: int = TARGET_FS) -> np.ndarray:
    if fs_in == fs_out:
        return arr
    g = gcd(fs_in, fs_out)
    return resample_poly(arr, fs_out // g, fs_in // g).astype(np.float32)


# ── helpers ───────────────────────────────────────────────────────────────────

def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    sp = np.mean(clean ** 2)
    ep = np.mean((clean - estimate) ** 2) + 1e-10
    return float(10.0 * np.log10(sp / ep))


def to_int16(arr: np.ndarray) -> np.ndarray:
    m = np.iinfo(np.int16).max
    return np.clip(arr * m, -m, m).astype(np.int16)


def make_audible(arr: np.ndarray, target_rms: float = 0.26) -> np.ndarray:
    """
    Smooth envelope-following soft compressor + makeup gain:
    brings quieter background music/details up to match the main voice clearly
    without clipping loud peaks.
    """
    if len(arr) == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 1e-6:
        return arr

    # Pre-level to ~0.18 RMS
    x = arr * min(18.0, 0.18 / rms)

    # Fast-attack, smooth-release RMS envelope (16 kHz assumed)
    win = 400  # 25 ms window
    sq = x.astype(np.float64) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win) / win, mode="same") + 1e-8)

    # Compress loud peaks above threshold=0.14 (3:1 ratio) so quiet background catches up
    thresh = 0.14
    ratio = 3.0
    comp_gain = np.where(env > thresh, (thresh * (env / thresh) ** (1.0 / ratio)) / env, 1.0)
    # Smooth gain curve to prevent pumping
    comp_gain = np.convolve(comp_gain, np.ones(600) / 600, mode="same")
    y = (x * comp_gain).astype(np.float32)

    # Makeup gain to target_rms with soft-knee limiting
    out_rms = float(np.sqrt(np.mean(y ** 2)))
    if out_rms > 1e-6:
        y = y * min(4.0, target_rms / out_rms)
    over = np.abs(y) > 0.78
    if np.any(over):
        y[over] = np.sign(y[over]) * (0.78 + 0.18 * np.tanh((np.abs(y[over]) - 0.78) / 0.18))
    peak = float(np.max(np.abs(y)))
    if peak > 0.96:
        y = y * (0.96 / peak)
    return y.astype(np.float32)


def to_wav_b64(arr: np.ndarray, fs: int) -> str:
    buf = io.BytesIO()
    wavfile.write(buf, fs, to_int16(arr))
    return base64.b64encode(buf.getvalue()).decode()


def waveform_pts(arr: np.ndarray, n: int = 720) -> list[float]:
    step = max(1, len(arr) // n)
    return [round(float(v), 4) for v in arr[::step][:n]]


def spectrogram_grid(arr: np.ndarray, fs: int, cols: int = 110, rows: int = 44) -> list[list[float]]:
    """Compute normalized log-magnitude spectrogram downsampled to (rows x cols)."""
    _, _, Z = stft(arr, fs, nperseg=512, noverlap=384)
    mag = np.log10(np.abs(Z[:200, :]) + 1e-6)  # focus on 0 - 6.25 kHz
    r_idx = np.linspace(0, mag.shape[0] - 1, rows).astype(int)
    c_idx = np.linspace(0, mag.shape[1] - 1, cols).astype(int)
    sub = mag[np.ix_(r_idx, c_idx)]
    lo, hi = float(np.percentile(sub, 5)), float(np.percentile(sub, 99.5))
    norm = np.clip((sub - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return [[round(float(v), 3) for v in row] for row in norm]


def _process_arrays(
    mix, orig_fs, noise_ref, clean_arr, anc, enc, strength, clarity_eq,
    preserve_music=False, dereverb=False, export_fmt="wav_16k", raw_mix=None
):
    mode_parts = []
    if anc and noise_ref is not None:
        mode_parts.append("ANC (NLMS)")
    if dereverb:
        mode_parts.append("WPE Dereverb")
    if enc:
        mode_parts.append("ENC + Music Protect" if preserve_music else "ENC (Voice Focus)")
    if clarity_eq:
        mode_parts.append("Clarity EQ")
    mode = " + ".join(mode_parts) if mode_parts else "Bypass"

    recovered = recover(
        mix,
        TARGET_FS,
        noise_ref=noise_ref,
        anc=anc,
        enc=enc,
        strength=strength,
        clarity_eq=clarity_eq,
        preserve_music=preserve_music,
        dereverb=dereverb,
    )

    snr_in = snr_out = None
    if clean_arr is not None:
        c = clean_arr[: len(recovered)]
        if len(c) < len(recovered):
            c = np.pad(c, (0, len(recovered) - len(c)))
        snr_in = round(snr_db(c, mix[: len(c)]), 2)
        snr_out = round(snr_db(c, recovered[: len(c)]), 2)

    audible_rec = make_audible(recovered)
    audible_mix = make_audible(mix)

    # Export at original sample rate & stereo if requested
    if export_fmt in ("wav_orig", "flac_orig") and raw_mix is not None:
        if raw_mix.ndim == 2:
            chs = []
            for ch_idx in range(raw_mix.shape[1]):
                ch_rec = recover(
                    raw_mix[:, ch_idx], orig_fs, noise_ref=None, anc=False,
                    enc=enc, strength=strength, clarity_eq=clarity_eq,
                    preserve_music=preserve_music, dereverb=dereverb,
                )
                chs.append(make_audible(ch_rec))
            export_arr = np.column_stack(chs)
        else:
            ch_rec = recover(
                raw_mix, orig_fs, noise_ref=None, anc=False,
                enc=enc, strength=strength, clarity_eq=clarity_eq,
                preserve_music=preserve_music, dereverb=dereverb,
            )
            export_arr = make_audible(ch_rec)
        dl_path, dl_name = save_export_file(export_arr, orig_fs, export_fmt)
    else:
        dl_path, dl_name = save_export_file(audible_rec, TARGET_FS, "wav_16k")

    return {
        "mode": mode,
        "original_fs": orig_fs,
        "fs": TARGET_FS,
        "resampled": orig_fs != TARGET_FS,
        "duration": round(len(recovered) / TARGET_FS, 2),
        "n_samples": len(recovered),
        "snr_input": snr_in,
        "snr_output": snr_out,
        "snr_improvement": round(snr_out - snr_in, 2) if snr_in is not None else None,
        "waveform_mixture": waveform_pts(mix),
        "waveform_recovered": waveform_pts(recovered),
        "spec_mixture": spectrogram_grid(mix, TARGET_FS),
        "spec_recovered": spectrogram_grid(recovered, TARGET_FS),
        "audio_recovered_b64": to_wav_b64(audible_rec, TARGET_FS),
        "audio_mixture_b64": to_wav_b64(audible_mix, TARGET_FS),
        "tmp_loud_path": dl_path,
        "dl_name": dl_name,
    }


# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/upload")
def upload_page():
    return render_template_string(HTML)

@app.route("/mic")
def mic_page():
    return render_template_string(HTML)

@app.route("/batch")
def batch_page():
    return render_template_string(HTML)


@app.route("/")
def index():
    return redirect("/upload")


@app.route("/process", methods=["POST"])
def process():
    if "mixture" not in request.files:
        return jsonify(error="No mixture file uploaded."), 400
    try:
        anc = request.form.get("anc", "true").lower() == "true"
        enc = request.form.get("enc", "true").lower() == "true"
        clarity_eq = request.form.get("clarity_eq", "true").lower() == "true"
        preserve_music = request.form.get("preserve_music", "false").lower() == "true"
        dereverb = request.form.get("dereverb", "false").lower() == "true"
        export_fmt = request.form.get("export_fmt", "wav_16k")
        strength = float(request.form.get("strength", "1.0"))

        mix_file = request.files["mixture"]
        raw_mix, orig_fs = load_audio_raw(mix_file.read(), mix_file.filename or "mixture")
        mono_mix = raw_mix.mean(axis=1) if raw_mix.ndim == 2 else raw_mix
        mix = resample_to(mono_mix, orig_fs)

        noise_ref = None
        if "noise_ref" in request.files and request.files["noise_ref"].filename:
            f = request.files["noise_ref"]
            arr, fs_r = load_audio(f.read(), f.filename or "ref")
            noise_ref = resample_to(arr, fs_r)

        clean_arr = None
        if "clean" in request.files and request.files["clean"].filename:
            f = request.files["clean"]
            arr, fs_c = load_audio(f.read(), f.filename or "clean")
            clean_arr = resample_to(arr, fs_c)

        return jsonify(_process_arrays(
            mix, orig_fs, noise_ref, clean_arr, anc, enc, strength, clarity_eq,
            preserve_music=preserve_music, dereverb=dereverb, export_fmt=export_fmt, raw_mix=raw_mix
        ))
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/demo", methods=["POST"])
def demo():
    try:
        anc = request.form.get("anc", "true").lower() == "true"
        enc = request.form.get("enc", "true").lower() == "true"
        clarity_eq = request.form.get("clarity_eq", "true").lower() == "true"
        preserve_music = request.form.get("preserve_music", "false").lower() == "true"
        strength = float(request.form.get("strength", "1.0"))

        with open(os.path.join(SAMPLE_CASE_DIR, "mixture.wav"), "rb") as f:
            mix, fs_m = load_audio(f.read(), "mixture.wav")
        with open(os.path.join(SAMPLE_CASE_DIR, "reference.wav"), "rb") as f:
            ref, _ = load_audio(f.read(), "reference.wav")
        with open(os.path.join(SAMPLE_CASE_DIR, "clean.wav"), "rb") as f:
            clean, _ = load_audio(f.read(), "clean.wav")

        return jsonify(_process_arrays(mix, fs_m, ref, clean, anc, enc, strength, clarity_eq))
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/batch", methods=["POST"])
def batch():
    files = request.files.getlist("files")
    if not files:
        return jsonify(error="No files uploaded for batch processing."), 400
    try:
        anc = request.form.get("anc", "true").lower() == "true"
        enc = request.form.get("enc", "true").lower() == "true"
        clarity_eq = request.form.get("clarity_eq", "true").lower() == "true"
        preserve_music = request.form.get("preserve_music", "false").lower() == "true"
        dereverb = request.form.get("dereverb", "false").lower() == "true"
        export_fmt = request.form.get("export_fmt", "wav_16k")
        strength = float(request.form.get("strength", "1.0"))

        zip_tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        zip_tmp.close()
        rows = []
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["filename", "original_fs", "channels", "duration_s", "output_file"])

        with zipfile.ZipFile(zip_tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                fname = os.path.basename(f.filename or "audio.wav")
                raw, orig_fs = load_audio_raw(f.read(), fname)
                n_ch = raw.shape[1] if raw.ndim == 2 else 1
                if export_fmt in ("wav_orig", "flac_orig"):
                    if raw.ndim == 2:
                        chs = [make_audible(recover(raw[:, i], orig_fs, enc=enc, strength=strength, clarity_eq=clarity_eq, preserve_music=preserve_music, dereverb=dereverb)) for i in range(n_ch)]
                        out_arr = np.column_stack(chs)
                    else:
                        out_arr = make_audible(recover(raw, orig_fs, enc=enc, strength=strength, clarity_eq=clarity_eq, preserve_music=preserve_music, dereverb=dereverb))
                    out_fs = orig_fs
                else:
                    mono = raw.mean(axis=1) if raw.ndim == 2 else raw
                    mono_16 = resample_to(mono, orig_fs)
                    out_arr = make_audible(recover(mono_16, TARGET_FS, enc=enc, strength=strength, clarity_eq=clarity_eq, preserve_music=preserve_music, dereverb=dereverb))
                    out_fs = TARGET_FS

                out_path, _ = save_export_file(out_arr, out_fs, export_fmt)
                ext = ".flac" if export_fmt == "flac_orig" else ".wav"
                out_name = os.path.splitext(fname)[0] + "_enhanced" + ext
                zf.write(out_path, arcname=out_name)
                try:
                    os.unlink(out_path)
                except OSError:
                    pass
                dur = round(len(out_arr) / out_fs, 2)
                rows.append({"filename": fname, "original_fs": orig_fs, "channels": n_ch, "duration": dur, "output": out_name})
                writer.writerow([fname, orig_fs, n_ch, dur, out_name])
            zf.writestr("batch_summary.csv", csv_buf.getvalue())

        return jsonify(count=len(rows), items=rows, zip_path=zip_tmp.name)
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/download")
def download():
    path = request.args.get("path", "")
    name = request.args.get("name", "recovered.wav")
    if not path or not os.path.isfile(path):
        return "File not found.", 404
    return send_file(path, as_attachment=True, download_name=name, mimetype="audio/wav")


# ── HTML ──────────────────────────────────────────────────────────────────────

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DSP Cipher-Z Studio · ANC + ENC Audio Enhancer</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#060911;--bg2:#0c1322;--panel:rgba(16,23,38,.88);--panel2:rgba(24,33,54,.82);
  --border:rgba(148,163,184,.16);--cyan:#22d3ee;--indigo:#818cf8;
  --emerald:#34d399;--rose:#fb7185;--text:#f8fafc;--muted:#94a3b8;--r:16px;
}
body{
  font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  background:
    radial-gradient(circle at 12% 8%,rgba(34,211,238,.14),transparent 36%),
    radial-gradient(circle at 88% 12%,rgba(129,140,248,.16),transparent 36%),
    radial-gradient(circle at 50% 90%,rgba(52,211,153,.08),transparent 40%),
    linear-gradient(180deg,var(--bg),var(--bg2));
  color:var(--text);min-height:100vh;display:flex;flex-direction:column;
}

header{
  padding:15px 30px;border-bottom:1px solid var(--border);
  backdrop-filter:blur(14px);background:rgba(6,9,17,.78);
  display:flex;align-items:center;justify-content:space-between;gap:14px;
  position:sticky;top:0;z-index:20;
}
.brand{display:flex;align-items:center;gap:13px}
.logo{
  width:40px;height:40px;border-radius:12px;
  background:linear-gradient(135deg,rgba(34,211,238,.22),rgba(129,140,248,.25));
  border:1px solid rgba(34,211,238,.35);display:grid;place-items:center;
  box-shadow:0 0 22px rgba(34,211,238,.18);
}
header h1{font-size:1.08rem;font-weight:800;letter-spacing:-.3px}
header small{color:var(--muted);font-size:.73rem;display:block;margin-top:2px}
.hdr-actions{display:flex;align-items:center;gap:10px}
.demo-btn{
  padding:7px 14px;border-radius:999px;font-size:.75rem;font-weight:700;cursor:pointer;
  background:rgba(52,211,153,.14);color:var(--emerald);border:1px solid rgba(52,211,153,.32);
  transition:.18s;
}
.demo-btn:hover{background:rgba(52,211,153,.24);transform:translateY(-1px)}
.hdr-pill{
  font-size:.72rem;color:var(--cyan);padding:6px 12px;border-radius:999px;
  background:rgba(34,211,238,.1);border:1px solid rgba(34,211,238,.25);font-weight:700;
}

main{flex:1;max-width:1080px;margin:0 auto;padding:28px 20px 48px;width:100%}
.card{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--r);
  padding:24px;margin-bottom:20px;backdrop-filter:blur(16px);
  box-shadow:0 18px 44px rgba(0,0,0,.38);
}
.stitle{
  font-size:.72rem;font-weight:800;color:var(--muted);
  text-transform:uppercase;letter-spacing:1.3px;margin-bottom:16px;
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;
}

/* tabs */
.tabs{
  display:inline-flex;gap:5px;padding:4px;border-radius:12px;
  background:rgba(10,15,28,.85);border:1px solid var(--border);margin-bottom:18px;
}
.tab{
  padding:8px 18px;font-size:.82rem;font-weight:700;cursor:pointer;
  background:none;border:none;color:var(--muted);border-radius:9px;transition:.18s;
}
.tab.active{
  color:#04101d;background:linear-gradient(135deg,var(--cyan),#60a5fa);
  box-shadow:0 4px 16px rgba(34,211,238,.28);
}

/* drop zones */
.drop-row{display:grid;grid-template-columns:repeat(3,1fr);gap:13px}
@media(max-width:680px){.drop-row{grid-template-columns:1fr}}
.dz-col{display:flex;flex-direction:column;align-items:center;gap:8px}
.dz-col .dz{width:100%}
.dz{
  border:1.5px dashed rgba(148,163,184,.28);border-radius:13px;
  padding:20px 14px;text-align:center;cursor:pointer;background:var(--panel2);
  transition:.2s;position:relative;overflow:hidden;
}
.dz:hover,.dz.over{border-color:var(--cyan);transform:translateY(-2px);background:rgba(34,211,238,.08)}
.dz input{position:absolute;inset:0;opacity:0;width:100%;cursor:pointer;z-index:1}
.dz .ico{font-size:1.55rem;margin-bottom:7px}
.dz .lbl{font-size:.76rem;color:var(--muted);line-height:1.45}
.dz .lbl b{color:var(--text);display:block;font-size:.85rem;margin-bottom:2px}
.dz .fmt{font-size:.65rem;color:var(--muted);margin-top:6px;opacity:.75}
.fbadge{
  position:relative;z-index:2;
  margin-top:9px;display:none;background:rgba(52,211,153,.14);color:var(--emerald);
  border:1px solid rgba(52,211,153,.32);border-radius:999px;padding:3px 11px;
  font-size:.7rem;font-weight:700;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis;max-width:210px;margin-inline:auto;
}

/* mic */
#mic-panel{display:none}
.mic-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:600px){.mic-grid{grid-template-columns:1fr}}
.mic-box{border:1px solid var(--border);border-radius:13px;padding:18px;background:var(--panel2);text-align:center}
.mic-box .title{font-size:.9rem;font-weight:700;margin-bottom:4px}
.mic-box .sub{font-size:.74rem;color:var(--muted);margin-bottom:12px}
.vu-wrap{margin:10px 0 12px;height:38px;background:rgba(6,9,17,.8);border-radius:9px;overflow:hidden;border:1px solid var(--border)}
.vu-wrap canvas{width:100%;height:38px;display:block}
.rbtn{display:inline-flex;align-items:center;gap:8px;padding:9px 20px;border:none;border-radius:999px;font-size:.82rem;font-weight:700;cursor:pointer;transition:.18s}
.rbtn.idle{background:rgba(251,113,133,.14);color:var(--rose);border:1px solid rgba(251,113,133,.32)}
.rbtn.recording{background:var(--rose);color:#090d16;animation:pulse 1s infinite}
.rbtn.done{background:rgba(52,211,153,.14);color:var(--emerald);border:1px solid rgba(52,211,153,.32)}
.mic-actions{display:flex;align-items:center;justify-content:center;gap:8px;flex-wrap:wrap}
.del-btn{
  display:none;align-items:center;gap:5px;padding:8px 14px;border-radius:999px;
  font-size:.78rem;font-weight:700;cursor:pointer;transition:.18s;
  background:rgba(251,113,133,.12);color:var(--rose);border:1px solid rgba(251,113,133,.28);
}
.del-btn:hover{background:rgba(251,113,133,.24)}
.fclear{
  margin-left:6px;cursor:pointer;color:var(--rose);font-weight:900;
  background:none;border:none;font-size:.76rem;line-height:1;
}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.03)}}
.dot{width:8px;height:8px;border-radius:50%;background:currentColor}
.tmr{font-size:.74rem;color:var(--muted);margin-top:7px;font-variant-numeric:tabular-nums}
.mic-audio{width:100%;margin-top:10px;display:none;height:36px}

/* DSP Rack */
.rack{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:11px;
  margin-top:18px;padding-top:18px;border-top:1px solid var(--border);
}
.ctrl{
  background:rgba(10,15,28,.72);border:1px solid var(--border);border-radius:12px;
  padding:12px 14px;display:flex;align-items:center;justify-content:space-between;gap:10px;
}
.ctrl-info b{display:block;font-size:.8rem;color:var(--text)}
.ctrl-info small{font-size:.68rem;color:var(--muted)}
.switch{position:relative;width:42px;height:24px;flex-shrink:0}
.switch input{opacity:0;width:0;height:0}
.slider{
  position:absolute;inset:0;background:rgba(148,163,184,.25);border-radius:999px;
  cursor:pointer;transition:.2s;
}
.slider::before{
  content:"";position:absolute;width:18px;height:18px;left:3px;top:3px;
  background:#fff;border-radius:50%;transition:.2s;
}
.switch input:checked + .slider{background:linear-gradient(135deg,var(--cyan),var(--indigo))}
.switch input:checked + .slider::before{transform:translateX(18px)}
.range-ctrl{flex-direction:column;align-items:stretch}
.range-top{display:flex;justify-content:space-between;font-size:.78rem;font-weight:700}
input[type=range]{width:100%;accent-color:var(--cyan);margin-top:4px;cursor:pointer}

#run-btn{
  display:flex;align-items:center;justify-content:center;gap:9px;
  width:100%;padding:14px;border:none;border-radius:12px;margin-top:18px;
  background:linear-gradient(135deg,var(--cyan),var(--indigo));color:#04101d;
  font-size:.94rem;font-weight:800;cursor:pointer;transition:.2s;
  box-shadow:0 10px 28px rgba(34,211,238,.25);
}
#run-btn:hover:not(:disabled){transform:translateY(-1px);box-shadow:0 14px 32px rgba(34,211,238,.34)}
#run-btn:disabled{opacity:.38;cursor:not-allowed;box-shadow:none}
.spin{width:16px;height:16px;border:2.5px solid rgba(0,0,0,.22);border-top-color:#000;border-radius:50%;animation:rot .7s linear infinite;display:none}
@keyframes rot{to{transform:rotate(360deg)}}

/* results */
#results{display:none}
.badge{
  display:inline-flex;align-items:center;gap:6px;padding:5px 13px;border-radius:999px;
  font-size:.74rem;font-weight:700;margin-bottom:16px;
  background:rgba(34,211,238,.12);color:var(--cyan);border:1px solid rgba(34,211,238,.28);
}
.mrow{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:11px;margin-bottom:18px}
.mc{background:var(--panel2);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.mc .v{font-size:1.35rem;font-weight:800}
.mc .l{font-size:.66rem;color:var(--muted);text-transform:uppercase;letter-spacing:.8px;margin-top:4px}
.mc.good .v{color:var(--emerald)}.mc.bad .v{color:var(--rose)}.mc.info .v{color:var(--cyan)}

/* A/B switcher */
.ab-bar{
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;
  background:rgba(10,15,28,.82);border:1px solid var(--border);border-radius:13px;
  padding:14px 16px;margin-bottom:16px;
}
.ab-toggle{display:inline-flex;gap:4px;padding:4px;border-radius:10px;background:rgba(255,255,255,.04);border:1px solid var(--border)}
.ab-btn{padding:7px 14px;border:none;border-radius:8px;font-size:.78rem;font-weight:700;cursor:pointer;background:none;color:var(--muted);transition:.15s}
.ab-btn.active.orig{background:rgba(251,113,133,.2);color:var(--rose)}
.ab-btn.active.enh{background:rgba(52,211,153,.2);color:var(--emerald)}
.ab-bar audio{flex:1;min-width:240px;height:38px}

/* Dual visualizers */
.vis-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:18px}
@media(max-width:620px){.vis-grid{grid-template-columns:1fr}}
.vis-card{background:rgba(6,9,17,.85);border:1px solid var(--border);border-radius:13px;padding:12px}
.vl{font-size:.72rem;color:var(--muted);margin-bottom:7px;font-weight:700;display:flex;justify-content:space-between}
.vis-card canvas.wave{width:100%;height:78px;display:block;border-radius:7px;margin-bottom:8px}
.vis-card canvas.spec{width:100%;height:110px;display:block;border-radius:7px}

.dl-row{display:flex;flex-wrap:wrap;gap:10px}
.dl-btn{display:inline-flex;align-items:center;gap:8px;padding:10px 18px;border-radius:10px;font-size:.83rem;font-weight:700;text-decoration:none;transition:.18s}
.dl-btn.primary{background:rgba(52,211,153,.14);color:var(--emerald);border:1px solid rgba(52,211,153,.32)}
.dl-btn.primary:hover{background:rgba(52,211,153,.24)}
.dl-btn.secondary{background:rgba(34,211,238,.12);color:var(--cyan);border:1px solid rgba(34,211,238,.28)}
.dl-btn.secondary:hover{background:rgba(34,211,238,.22)}

#err{display:none;background:rgba(251,113,133,.1);border:1px solid rgba(251,113,133,.32);color:var(--rose);border-radius:12px;padding:12px 16px;font-size:.83rem;margin-bottom:16px}
footer{text-align:center;padding:16px;font-size:.72rem;color:var(--muted);border-top:1px solid var(--border)}
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="logo">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
        <path d="M2 12h2l2-5 3 10 3-13 3 14 2-6h5" stroke="#22d3ee" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>
    <div>
      <h1>DSP Cipher-Z Studio</h1>
      <small>ANC (NLMS) + ENC (MCRA Decision-Directed Wiener) · Silicon Sprint 2026</small>
    </div>
  </div>
  <div class="hdr-actions">
    <button class="demo-btn" onclick="runDemo()">⚡ Try Sample Case 005</button>
    <div class="hdr-pill">Any Audio · 16 kHz DSP</div>
  </div>
</header>

<main>
  <div class="card">
    <div class="stitle">
      <span>1. Audio Source &amp; DSP Rack</span>
      <span style="font-weight:500;text-transform:none;letter-spacing:0">WAV · MP3 · M4A · AAC · OGG · FLAC · WebM · OPUS</span>
    </div>

    <div class="tabs">
      <button class="tab active" onclick="switchTab(this,'upload')">📁 Upload Audio</button>
      <button class="tab" onclick="switchTab(this,'mic')">🎙 Live Mic Recorder</button>
      <button class="tab" onclick="switchTab(this,'batch')">📦 Batch Process</button>
    </div>

    <div id="upload-panel">
      <div class="drop-row">
        <div class="dz-col">
          <div class="dz" id="dz-mix">
            <input type="file" id="f-mix" accept="audio/*,video/webm,.wav,.mp3,.ogg,.flac,.aac,.m4a,.opus,.webm,.mp4">
            <div class="ico">🔊</div>
            <div class="lbl"><b>Mixture Audio *</b>Noisy voice / recording</div>
            <div class="fmt">Required · Any format or sample rate</div>
            <div class="fbadge" id="b-mix"></div>
          </div>
          <button type="button" class="del-btn" id="ud-mix" onclick="clearDZ('f-mix','b-mix','mix',event)">🗑 Delete</button>
        </div>
        <div class="dz-col">
          <div class="dz" id="dz-ref">
            <input type="file" id="f-ref" accept="audio/*,video/webm,.wav,.mp3,.ogg,.flac,.aac,.m4a,.opus,.webm,.mp4">
            <div class="ico">📡</div>
            <div class="lbl"><b>Noise Reference</b>Ambient noise only (optional)</div>
            <div class="fmt">Enables ANC adaptive cancellation</div>
            <div class="fbadge" id="b-ref"></div>
          </div>
          <button type="button" class="del-btn" id="ud-ref" onclick="clearDZ('f-ref','b-ref','ref',event)">🗑 Delete</button>
        </div>
        <div class="dz-col">
          <div class="dz" id="dz-clean">
            <input type="file" id="f-clean" accept="audio/*,video/webm,.wav,.mp3,.ogg,.flac,.aac,.m4a,.opus,.webm,.mp4">
            <div class="ico">✅</div>
            <div class="lbl"><b>Clean Ground Truth</b>Optional evaluation reference</div>
            <div class="fmt">Computes exact SNR gain (dB)</div>
            <div class="fbadge" id="b-clean"></div>
          </div>
          <button type="button" class="del-btn" id="ud-clean" onclick="clearDZ('f-clean','b-clean','clean',event)">🗑 Delete</button>
        </div>
      </div>
    </div>

    <div id="mic-panel">
      <div class="mic-grid">
        <div class="mic-box">
          <div class="title">Mixture Recording *</div>
          <div class="sub">Record your voice or any audio directly in PCM WAV</div>
          <div class="vu-wrap"><canvas id="vu-mix"></canvas></div>
          <div class="mic-actions">
            <button class="rbtn idle" id="rb-mix" onclick="toggleRec('mix')"><div class="dot"></div>Start Recording</button>
            <button class="del-btn" id="db-mix" onclick="delRec('mix')">🗑 Delete</button>
          </div>
          <div class="tmr" id="tm-mix">00:00</div>
          <audio class="mic-audio" id="au-mix" controls></audio>
        </div>
        <div class="mic-box">
          <div class="title">Noise Reference <span style="color:var(--muted);font-weight:400">(Optional)</span></div>
          <div class="sub">Record background noise alone for ANC reference</div>
          <div class="vu-wrap"><canvas id="vu-ref"></canvas></div>
          <div class="mic-actions">
            <button class="rbtn idle" id="rb-ref" onclick="toggleRec('ref')"><div class="dot"></div>Start Recording</button>
            <button class="del-btn" id="db-ref" onclick="delRec('ref')">🗑 Delete</button>
          </div>
          <div class="tmr" id="tm-ref">00:00</div>
          <audio class="mic-audio" id="au-ref" controls></audio>
        </div>
      </div>
    </div>

    <!-- Batch panel -->
    <div id="batch-panel" style="display:none">
      <div class="dz-col">
        <div class="dz" id="dz-batch">
          <input type="file" id="f-batch" multiple accept="audio/*,video/webm,.wav,.mp3,.ogg,.flac,.aac,.m4a,.opus,.webm,.mp4">
          <div class="ico">📦</div>
          <div class="lbl"><b>Select Multiple Audio Files</b>Process an entire folder or dataset at once</div>
          <div class="fmt">Outputs cleaned files + batch_summary.csv in a single .zip</div>
          <div class="fbadge" id="b-batch"></div>
        </div>
        <button type="button" class="del-btn" id="ud-batch" onclick="clearBatch(event)">🗑 Delete</button>
      </div>
    </div>

    <!-- ANC + ENC Rack -->
    <div class="rack">
      <div class="ctrl">
        <div class="ctrl-info"><b>ANC (Adaptive)</b><small>NLMS reference cancellation</small></div>
        <label class="switch"><input type="checkbox" id="opt-anc" checked><span class="slider"></span></label>
      </div>
      <div class="ctrl">
        <div class="ctrl-info"><b>ENC (Environmental)</b><small>MCRA + DD-Wiener + SPP</small></div>
        <label class="switch"><input type="checkbox" id="opt-enc" checked><span class="slider"></span></label>
      </div>
      <div class="ctrl">
        <div class="ctrl-info"><b>Dereverb (WPE)</b><small>Remove room echo &amp; reverb</small></div>
        <label class="switch"><input type="checkbox" id="opt-derev"><span class="slider"></span></label>
      </div>
      <div class="ctrl">
        <div class="ctrl-info"><b>Keep Background Music</b><small>Retain voice &amp; music, remove noise</small></div>
        <label class="switch"><input type="checkbox" id="opt-music" checked><span class="slider"></span></label>
      </div>
      <div class="ctrl">
        <div class="ctrl-info"><b>Studio Bass &amp; Clarity</b><small>110 Hz bass + 2.8 kHz + 5.8 kHz air</small></div>
        <label class="switch"><input type="checkbox" id="opt-eq" checked><span class="slider"></span></label>
      </div>
      <div class="ctrl range-ctrl">
        <div class="range-top"><span>ENC Strength</span><span id="str-val" style="color:var(--cyan)">1.3× (Crystal Max)</span></div>
        <input type="range" id="opt-str" min="0.4" max="1.8" step="0.1" value="1.3" oninput="updStr(this.value)">
      </div>
      <div class="ctrl range-ctrl">
        <div class="range-top"><span>Export Format</span></div>
        <select id="opt-export" style="margin-top:6px;padding:6px 8px;border-radius:8px;background:#0b1120;color:#f8fafc;border:1px solid var(--border);font-size:.76rem">
          <option value="wav_16k">WAV · 16 kHz Mono</option>
          <option value="wav_orig">WAV · Original Rate &amp; Stereo</option>
          <option value="flac_orig">FLAC · Original Rate &amp; Stereo</option>
        </select>
      </div>
    </div>

    <button id="run-btn" disabled>
      <div class="spin" id="spin"></div>
      <span id="rlbl">Select or record a mixture audio first</span>
    </button>
  </div>

  <div id="err"></div>

  <div class="card" id="results">
    <div class="stitle"><span>2. Spectrogram, A/B Playback &amp; Export</span></div>
    <div id="mode-badge" class="badge"></div>
    <div class="mrow" id="metrics"></div>

    <!-- A/B Instant Switcher -->
    <div class="ab-bar">
      <div class="ab-toggle">
        <button class="ab-btn orig" id="ab-orig" onclick="setAB('orig')">🔊 Original (Noisy)</button>
        <button class="ab-btn active enh" id="ab-enh" onclick="setAB('enh')">✨ Enhanced (Crystal Clear)</button>
      </div>
      <audio id="ab-player" controls></audio>
    </div>

    <div class="vis-grid">
      <div class="vis-card">
        <div class="wl"><span>Before — Noisy Mixture</span><span>Waveform &amp; STFT</span></div>
        <canvas class="wave" id="cv-mix"></canvas>
        <canvas class="spec" id="sp-mix"></canvas>
      </div>
      <div class="vis-card">
        <div class="wl"><span style="color:var(--emerald)">After — Recovered Crystal Clear</span><span>Waveform &amp; STFT</span></div>
        <canvas class="wave" id="cv-rec"></canvas>
        <canvas class="spec" id="sp-rec"></canvas>
      </div>
    </div>

    <div class="dl-row" id="dl-wrap" style="display:none">
      <a id="dl-loud" class="dl-btn primary" href="#">⬇ Download Crystal-Clear Audio</a>
    </div>
  </div>

  <div class="card" id="batch-results" style="display:none">
    <div class="stitle"><span>Batch Recovery Results</span></div>
    <div id="batch-table" style="overflow-x:auto;margin-bottom:14px"></div>
    <a id="dl-zip" class="dl-btn primary" href="#">⬇ Download All Enhanced Files (.zip)</a>
  </div>
</main>

<footer>DSP Cipher-Z Studio · Custom ANC + ENC DSP Engine · Silicon Sprint 2026</footer>

<script>
const S = {
  activeTab: "upload",
  upload: { mix: null, ref: null, clean: null },
  mic: { mix: null, ref: null },
  batch: [],
  rec: { mix: null, ref: null },
  starting: { mix: false, ref: false },
  timers: { mix: null, ref: null },
  elapsed: { mix: 0, ref: 0 },
  abOrig: "", abEnh: "", abMode: "enh",
  waveMix: [], waveRec: [], rafId: null
};

// Ensure only one <audio> element plays at a time
document.querySelectorAll("audio").forEach(aud => {
  aud.addEventListener("play", () => {
    document.querySelectorAll("audio").forEach(other => {
      if(other !== aud && !other.paused) other.pause();
    });
  });
});

function updStr(v){
  const f = parseFloat(v);
  const tag = f < 0.9 ? "Gentle" : f <= 1.25 ? "Strong" : "Crystal Max";
  document.getElementById("str-val").textContent = `${f.toFixed(1)}× (${tag})`;
}

function updateBtn(){
  const b = document.getElementById("run-btn"), l = document.getElementById("rlbl");
  if(S.activeTab === "batch"){
    b.disabled = S.batch.length === 0;
    l.textContent = S.batch.length ? `Run Batch Recovery (${S.batch.length} files)` : "Select multiple audio files first";
    return;
  }
  const cur = S[S.activeTab];
  b.disabled = !cur.mix;
  l.textContent = cur.mix
    ? "Run ANC + ENC Signal Recovery"
    : (S.activeTab === "upload" ? "Select an audio file to upload first" : "Record a mixture audio first");
}

function switchTab(el, tab){
  S.activeTab = tab;
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  el.classList.add("active");
  document.getElementById("upload-panel").style.display = tab === "upload" ? "block" : "none";
  document.getElementById("mic-panel").style.display = tab === "mic" ? "block" : "none";
  document.getElementById("batch-panel").style.display = tab === "batch" ? "block" : "none";
  // Pause any audio from the other tab so Upload and Live Mic never interrupt each other
  if(tab === "upload"){
    ["au-mix","au-ref"].forEach(id => { const a = document.getElementById(id); if(a && !a.paused) a.pause(); });
  }else{
    const ab = document.getElementById("ab-player");
    if(ab && !ab.paused) ab.pause();
  }
  updateBtn();
}

function encodeWavBlob(samples, sampleRate){
  const buf = new ArrayBuffer(44 + samples.length * 2), view = new DataView(buf);
  const ws = (o, s) => { for(let i=0;i<s.length;i++) view.setUint8(o+i, s.charCodeAt(i)); };
  ws(0,"RIFF"); view.setUint32(4,36+samples.length*2,true); ws(8,"WAVE"); ws(12,"fmt ");
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,sampleRate,true); view.setUint32(28,sampleRate*2,true);
  view.setUint16(32,2,true); view.setUint16(34,16,true);
  ws(36,"data"); view.setUint32(40,samples.length*2,true);
  for(let i=0,off=44; i<samples.length; i++,off+=2){
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function toWavIfNeeded(fileOrBlob){
  if(!fileOrBlob) return null;
  const name = (fileOrBlob.name || "").toLowerCase();
  if(name.endsWith(".wav") || name.endsWith(".flac") || name.endsWith(".ogg") || fileOrBlob.type === "audio/wav"){
    return fileOrBlob;
  }
  try{
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const audioBuf = await ctx.decodeAudioData(await fileOrBlob.arrayBuffer());
    const nCh = audioBuf.numberOfChannels, len = audioBuf.length, mono = new Float32Array(len);
    for(let ch=0; ch<nCh; ch++){
      const d = audioBuf.getChannelData(ch);
      for(let i=0; i<len; i++) mono[i] += d[i] / nCh;
    }
    await ctx.close();
    return encodeWavBlob(mono, audioBuf.sampleRate);
  }catch(_){
    return fileOrBlob;
  }
}

function wireDZ(dzId, inId, badgeId, key){
  const dz = document.getElementById(dzId), inp = document.getElementById(inId), badge = document.getElementById(badgeId);
  const hf = f => {
    if(!f) return;
    S.upload[key] = f;
    badge.textContent = f.name;
    badge.style.display = "inline-block";
    document.getElementById(`ud-${key}`).style.display = "inline-flex";
    updateBtn();
  };
  inp.addEventListener("change", () => hf(inp.files[0]));
  dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("over"); hf(e.dataTransfer.files[0]); });
}
function clearDZ(inId, badgeId, key, e){
  e.preventDefault(); e.stopPropagation();
  S.upload[key] = null;
  document.getElementById(inId).value = "";
  const badge = document.getElementById(badgeId);
  badge.textContent = ""; badge.style.display = "none";
  document.getElementById(`ud-${key}`).style.display = "none";
  updateBtn();
}
wireDZ("dz-mix", "f-mix", "b-mix", "mix");
wireDZ("dz-ref", "f-ref", "b-ref", "ref");
wireDZ("dz-clean", "f-clean", "b-clean", "clean");

document.getElementById("f-batch").addEventListener("change", e => {
  S.batch = Array.from(e.target.files || []);
  const b = document.getElementById("b-batch");
  const del = document.getElementById("ud-batch");
  if(S.batch.length){
    b.textContent = `${S.batch.length} file(s) selected`;
    b.style.display = "inline-block";
    del.style.display = "inline-flex";
  }else{
    b.style.display = "none";
    del.style.display = "none";
  }
  updateBtn();
});

function clearBatch(e){
  e.preventDefault(); e.stopPropagation();
  S.batch = [];
  document.getElementById("f-batch").value = "";
  const b = document.getElementById("b-batch");
  b.textContent = ""; b.style.display = "none";
  document.getElementById("ud-batch").style.display = "none";
  document.getElementById("batch-results").style.display = "none";
  updateBtn();
}

function drawVU(canvasId, level){
  const cv = document.getElementById(canvasId), ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
  const W = cv.offsetWidth * dpr, H = cv.offsetHeight * dpr;
  if(cv.width !== W || cv.height !== H){ cv.width = W; cv.height = H; }
  ctx.clearRect(0, 0, W, H);
  const bars = 30, gap = 3 * dpr, bw = (W - gap * (bars + 1)) / bars;
  const active = Math.round(Math.min(1, level * 5) * bars);
  for(let i=0; i<bars; i++){
    const x = gap + i * (bw + gap), h = H * (0.3 + 0.6 * (i / bars)), y = (H - h) / 2;
    ctx.fillStyle = i < active ? (i > bars * 0.8 ? "#fb7185" : "#22d3ee") : "rgba(148,163,184,.16)";
    ctx.fillRect(x, y, bw, h);
  }
}

async function toggleRec(key){
  const btn = document.getElementById(`rb-${key}`), aud = document.getElementById(`au-${key}`), tmr = document.getElementById(`tm-${key}`);
  if(S.starting[key]) return;
  if(!S.rec[key]){
    S.starting[key] = true;
    try{
      if(S.timers[key]){ clearInterval(S.timers[key]); S.timers[key] = null; }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
        video: false
      });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const mute = ctx.createGain();
      mute.gain.value = 0;
      const chunks = [];
      let active = true;
      proc.onaudioprocess = e => {
        if(!active) return;
        const ch = e.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(ch));
        let sum = 0; for(let i=0; i<ch.length; i++) sum += ch[i] * ch[i];
        drawVU(`vu-${key}`, Math.sqrt(sum / ch.length));
      };
      src.connect(proc); proc.connect(mute); mute.connect(ctx.destination);
      S.rec[key] = { stream, ctx, src, proc, mute, chunks, stopFlag: () => { active = false; } };
      btn.className = "rbtn recording"; btn.innerHTML = `<div class="dot"></div>Stop Recording`;
      S.elapsed[key] = 0; tmr.textContent = "00:00";
      S.timers[key] = setInterval(() => {
        if(!S.rec[key]){ clearInterval(S.timers[key]); S.timers[key] = null; return; }
        S.elapsed[key]++;
        tmr.textContent = `${String(Math.floor(S.elapsed[key]/60)).padStart(2,"0")}:${String(S.elapsed[key]%60).padStart(2,"0")}`;
      }, 1000);
    }catch(e){ alert("Microphone permission required: " + e.message); }
    finally{ S.starting[key] = false; }
  }else{
    const r = S.rec[key];
    S.rec[key] = null;
    if(S.timers[key]){ clearInterval(S.timers[key]); S.timers[key] = null; }
    r.stopFlag();
    r.proc.onaudioprocess = null;
    r.proc.disconnect(); r.src.disconnect(); if(r.mute) r.mute.disconnect(); r.stream.getTracks().forEach(t => t.stop());
    const total = r.chunks.reduce((a, c) => a + c.length, 0), merged = new Float32Array(total);
    let pos = 0; for(const c of r.chunks){ merged.set(c, pos); pos += c.length; }
    const sr = r.ctx.sampleRate; await r.ctx.close(); drawVU(`vu-${key}`, 0);
    const secs = Math.round(merged.length / sr);
    tmr.textContent = `${String(Math.floor(secs/60)).padStart(2,"0")}:${String(secs%60).padStart(2,"0")}`;
    const wavBlob = encodeWavBlob(merged, sr); wavBlob.name = `${key}_mic.wav`;
    S.mic[key] = wavBlob; aud.src = URL.createObjectURL(wavBlob); aud.style.display = "block";
    document.getElementById(`db-${key}`).style.display = "inline-flex";
    btn.className = "rbtn done"; btn.innerHTML = `<div class="dot"></div>Re-record`;
    updateBtn();
  }
}

function delRec(key){
  if(S.rec[key]){
    const r = S.rec[key]; S.rec[key] = null;
    if(S.timers[key]){ clearInterval(S.timers[key]); S.timers[key] = null; }
    r.stopFlag(); r.proc.onaudioprocess = null;
    r.proc.disconnect(); r.src.disconnect(); if(r.mute) r.mute.disconnect(); r.stream.getTracks().forEach(t => t.stop());
    r.ctx.close().catch(()=>{});
  }
  S.mic[key] = null;
  const aud = document.getElementById(`au-${key}`);
  aud.pause(); aud.removeAttribute("src"); aud.load(); aud.style.display = "none";
  document.getElementById(`tm-${key}`).textContent = "00:00";
  document.getElementById(`db-${key}`).style.display = "none";
  const btn = document.getElementById(`rb-${key}`);
  btn.className = "rbtn idle"; btn.innerHTML = `<div class="dot"></div>Start Recording`;
  drawVU(`vu-${key}`, 0);
  updateBtn();
}

function drawWave(id, pts, color, progress = -1){
  const cv = document.getElementById(id), ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
  const W = cv.offsetWidth * dpr, H = cv.offsetHeight * dpr;
  cv.width = W; cv.height = H;
  const mid = H / 2;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(148,163,184,.12)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
  if(!pts?.length) return;

  // When actively playing/scrubbing (progress > 0), render a moving scrolling waveform window
  if(progress > 0){
    const winLen = Math.max(40, Math.floor(pts.length * 0.28));
    const center = Math.floor(progress * (pts.length - 1));
    const start = center - Math.floor(winLen / 2);
    const barCount = 90;
    const bw = W / barCount;
    for(let b=0; b<barCount; b++){
      const idx = start + Math.floor((b / barCount) * winLen);
      const val = (idx >= 0 && idx < pts.length) ? Math.abs(pts[idx]) : 0;
      const bh = Math.max(3 * dpr, val * H * 0.92);
      const x = b * bw;
      const isPast = b <= barCount / 2;
      ctx.fillStyle = isPast ? color : "rgba(148,163,184,.28)";
      ctx.fillRect(x + 1, mid - bh / 2, Math.max(1.5 * dpr, bw - 2), bh);
    }
    // Center moving playhead
    ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 2 * dpr;
    ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke();
    return;
  }

  // Idle / 0:00 full-track overview
  const step = W / pts.length;
  ctx.strokeStyle = color; ctx.lineWidth = 1.6 * dpr; ctx.beginPath();
  for(let i=0; i<pts.length; i++){
    const x = i * step, y = mid - pts[i] * mid * 0.9;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function drawSpec(id, grid, progress = -1){
  const cv = document.getElementById(id), ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
  const W = cv.offsetWidth * dpr, H = cv.offsetHeight * dpr;
  cv.width = W; cv.height = H;
  if(!grid?.length) return;
  const rows = grid.length, cols = grid[0].length;
  const cw = W / cols, ch = H / rows;
  for(let r=0; r<rows; r++){
    for(let c=0; c<cols; c++){
      const v = grid[rows - 1 - r][c];
      const R = Math.round(v > 0.6 ? 34 + (v - 0.6) * 550 : 12 + v * 35);
      const G = Math.round(v > 0.35 ? (v - 0.35) * 320 : 16 + v * 40);
      const B = Math.round(35 + v * 210);
      ctx.fillStyle = `rgb(${Math.min(255,R)},${Math.min(255,G)},${Math.min(255,B)})`;
      ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }
  if(progress >= 0){
    const px = progress * W;
    ctx.strokeStyle = "rgba(248,250,252,.9)"; ctx.lineWidth = 2 * dpr;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
  }
}

function syncVisuals(){
  const p = document.getElementById("ab-player");
  const playing = !p.paused && !p.ended;
  const prog = (p.duration && isFinite(p.duration) && (playing || p.currentTime > 0))
    ? Math.min(1, Math.max(0.0001, p.currentTime / p.duration))
    : -1;
  drawWave("cv-mix", S.waveMix, S.abMode === "orig" ? "#fb7185" : "#94a3b8", S.abMode === "orig" ? prog : -1);
  drawWave("cv-rec", S.waveRec, "#34d399", S.abMode === "enh" ? prog : -1);
  if(playing){
    S.rafId = requestAnimationFrame(syncVisuals);
  }
}

function setAB(mode){
  S.abMode = mode;
  const p = document.getElementById("ab-player");
  document.getElementById("ab-orig").classList.toggle("active", mode === "orig");
  document.getElementById("ab-enh").classList.toggle("active", mode === "enh");
  if(S.rafId){ cancelAnimationFrame(S.rafId); S.rafId = null; }
  p.pause();
  p.currentTime = 0;
  p.src = mode === "orig" ? S.abOrig : S.abEnh;
  p.load();
  const onReady = () => {
    p.removeEventListener("canplay", onReady);
    p.currentTime = 0;
    syncVisuals();
  };
  p.addEventListener("canplay", onReady);
}

// Wire playhead animation & click-to-seek on waveforms
(function(){
  const p = document.getElementById("ab-player");
  p.addEventListener("play", () => {
    if(p.ended || (p.duration && p.currentTime >= p.duration - 0.05)) p.currentTime = 0;
    if(S.rafId) cancelAnimationFrame(S.rafId);
    syncVisuals();
  });
  p.addEventListener("pause", () => { if(S.rafId) cancelAnimationFrame(S.rafId); syncVisuals(); });
  p.addEventListener("ended", () => { if(S.rafId) cancelAnimationFrame(S.rafId); p.currentTime = 0; syncVisuals(); });
  p.addEventListener("seeked", syncVisuals);

  [["cv-mix","orig"], ["cv-rec","enh"]].forEach(([id, mode]) => {
    const cv = document.getElementById(id);
    cv.style.cursor = "pointer";
    cv.addEventListener("click", e => {
      const rect = cv.getBoundingClientRect();
      const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      if(S.abMode !== mode){
        S.abMode = mode;
        document.getElementById("ab-orig").classList.toggle("active", mode === "orig");
        document.getElementById("ab-enh").classList.toggle("active", mode === "enh");
        p.pause();
        p.src = mode === "orig" ? S.abOrig : S.abEnh;
        p.load();
        p.onloadedmetadata = () => { p.currentTime = ratio * p.duration; syncVisuals(); };
      }else if(p.duration){
        p.currentTime = ratio * p.duration;
        syncVisuals();
      }
    });
  });
})();

function mc(v, l, c=""){ return `<div class="mc ${c}"><div class="v">${v}</div><div class="l">${l}</div></div>`; }

function renderResults(data){
  document.getElementById("results").style.display = "block";
  document.getElementById("mode-badge").textContent =
    "⚡ " + data.mode + (data.resampled ? ` · Resampled ${data.original_fs} Hz → 16 kHz` : "");

  let cards = mc(data.duration + "s", "Duration", "info") + mc(data.n_samples.toLocaleString(), "Samples", "info");
  if(data.snr_input !== null){
    const imp = data.snr_improvement;
    cards += mc(data.snr_input + " dB", "Input SNR") +
             mc(data.snr_output + " dB", "Output SNR", imp >= 0 ? "good" : "bad") +
             mc((imp >= 0 ? "+" : "") + imp + " dB", "SNR Improvement", imp >= 0 ? "good" : "bad");
  }
  document.getElementById("metrics").innerHTML = cards;

  S.waveMix = data.waveform_mixture;
  S.waveRec = data.waveform_recovered;
  drawWave("cv-mix", S.waveMix, "#94a3b8");
  drawWave("cv-rec", S.waveRec, "#34d399");
  drawSpec("sp-mix", data.spec_mixture);
  drawSpec("sp-rec", data.spec_recovered);

  S.abOrig = "data:audio/wav;base64," + data.audio_mixture_b64;
  S.abEnh = "data:audio/wav;base64," + data.audio_recovered_b64;
  setAB("enh");

  document.getElementById("dl-wrap").style.display = "flex";
  const dl = document.getElementById("dl-loud");
  dl.href = `/download?name=${encodeURIComponent(data.dl_name || "recovered_crystal.wav")}&path=${encodeURIComponent(data.tmp_loud_path)}`;
  dl.textContent = `⬇ Download ${data.dl_name || "recovered_crystal.wav"}`;
}

function appendOptions(form){
  form.append("anc", document.getElementById("opt-anc").checked);
  form.append("enc", document.getElementById("opt-enc").checked);
  form.append("dereverb", document.getElementById("opt-derev").checked);
  form.append("clarity_eq", document.getElementById("opt-eq").checked);
  form.append("preserve_music", document.getElementById("opt-music").checked);
  form.append("strength", document.getElementById("opt-str").value);
  form.append("export_fmt", document.getElementById("opt-export").value);
}

async function runDemo(){
  const err = document.getElementById("err"); err.style.display = "none";
  const form = new FormData(); appendOptions(form);
  try{
    const resp = await fetch("/demo", { method: "POST", body: form });
    const data = await resp.json();
    if(!resp.ok) throw new Error(data.error || "Demo failed");
    renderResults(data);
  }catch(e){ err.textContent = "Error: " + e.message; err.style.display = "block"; }
}

document.getElementById("run-btn").addEventListener("click", async () => {
  const btn = document.getElementById("run-btn"), sp = document.getElementById("spin"),
        lbl = document.getElementById("rlbl"), err = document.getElementById("err");
  err.style.display = "none"; btn.disabled = true; sp.style.display = "block";
  lbl.textContent = "Running ANC + ENC…";
  try{
    if(S.activeTab === "batch"){
      const form = new FormData(); appendOptions(form);
      for(const f of S.batch){
        const w = await toWavIfNeeded(f);
        form.append("files", w, (f.name || "audio").replace(/\.[^.]+$/, "") + ".wav");
      }
      const resp = await fetch("/batch", { method: "POST", body: form });
      const data = await resp.json();
      if(!resp.ok) throw new Error(data.error || "Batch error");
      document.getElementById("batch-results").style.display = "block";
      let tbl = `<table style="width:100%;border-collapse:collapse;font-size:.8rem"><thead><tr style="color:var(--muted);border-bottom:1px solid var(--border);text-align:left"><th style="padding:8px">Input</th><th style="padding:8px">Sample Rate</th><th style="padding:8px">Ch</th><th style="padding:8px">Duration</th><th style="padding:8px">Output</th></tr></thead><tbody>`;
      for(const it of data.items){
        tbl += `<tr style="border-bottom:1px solid rgba(148,163,184,.08)"><td style="padding:8px">${it.filename}</td><td style="padding:8px">${it.original_fs} Hz</td><td style="padding:8px">${it.channels}</td><td style="padding:8px">${it.duration}s</td><td style="padding:8px;color:var(--emerald)">${it.output}</td></tr>`;
      }
      tbl += `</tbody></table>`;
      document.getElementById("batch-table").innerHTML = tbl;
      document.getElementById("dl-zip").href = `/download?name=batch_enhanced.zip&path=${encodeURIComponent(data.zip_path)}`;
      return;
    }
    const cur = S[S.activeTab];
    const form = new FormData(); appendOptions(form);
    const mixBlob = await toWavIfNeeded(cur.mix);
    form.append("mixture", mixBlob, (cur.mix.name || "mixture").replace(/\.[^.]+$/, "") + ".wav");
    if(cur.ref) form.append("noise_ref", await toWavIfNeeded(cur.ref), "noise_ref.wav");
    if(cur.clean) form.append("clean", await toWavIfNeeded(cur.clean), "clean.wav");

    const resp = await fetch("/process", { method: "POST", body: form });
    const data = await resp.json();
    if(!resp.ok) throw new Error(data.error || "Server error");
    renderResults(data);
  }catch(e){
    err.textContent = "Error: " + e.message; err.style.display = "block";
  }finally{
    btn.disabled = false; sp.style.display = "none"; updateBtn();
  }
});
// Auto-switch tab based on URL path
(function(){
  const path = window.location.pathname;
  if (path.startsWith('/mic')) switchTab(document.querySelector('.tab[onclick*="\'mic\'"]'), 'mic');
  else if (path.startsWith('/batch')) switchTab(document.querySelector('.tab[onclick*="\'batch\'"]'), 'batch');
})();

</body>
</html>
"""

if __name__ == "__main__":
    print("DSP Cipher-Z Studio → http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
