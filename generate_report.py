"""
generate_report.py — Generates technical_report.pdf (<= 4 pages)
from validation_outputs/validation_results.csv using PyMuPDF.
"""

import os
import csv
import pymupdf

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE, "validation_outputs", "validation_results.csv")
PDF_PATH = os.path.join(BASE, "technical_report.pdf")

rows = []
with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    for r in reader:
        rows.append(r)

imps = [float(r[3]) for r in rows]
avg_imp = sum(imps) / len(imps) if imps else 0.0

table_rows_html = "\n".join(
    f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td><b>{float(r[3]):+.2f} dB</b></td></tr>"
    for r in rows
)

html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: Helvetica, Arial, sans-serif; color: #1e293b; font-size: 10.2pt; line-height: 1.45; }}
  h1 {{ font-size: 17pt; color: #0f172a; margin-bottom: 2px; border-bottom: 2px solid #0284c7; padding-bottom: 6px; }}
  .sub {{ font-size: 9.5pt; color: #475569; margin-bottom: 14px; }}
  h2 {{ font-size: 12pt; color: #0369a1; margin-top: 14px; margin-bottom: 5px; }}
  p, li {{ margin-bottom: 5px; }}
  ul {{ margin-left: 16px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 9.2pt; }}
  th {{ background: #0f172a; color: #f8fafc; padding: 6px 8px; text-align: left; }}
  td {{ padding: 5px 8px; border-bottom: 1px solid #cbd5e1; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  .box {{ background: #f0f9ff; border-left: 3px solid #0284c7; padding: 8px 12px; margin: 10px 0; }}
</style>
</head>
<body>
  <h1>DSP Cipher-Z: Adaptive ANC + ENC Signal Recovery</h1>
  <div class="sub">Silicon Sprint 2026 &middot; Track 4: Digital Signal Processing &middot; Technical Report</div>

  <h2>1. Problem Statement &amp; Objectives</h2>
  <p>Recover clean 16 kHz mono message signals (80,000 samples, 5 s, float32 in [-1, 1]) from noisy mixtures while preserving amplitude scale and minimizing distortion:</p>
  <ul>
    <li><b>Phase 1 (Blind Recovery):</b> Suppress stationary and non-stationary interference without a reference signal.</li>
    <li><b>Phase 2 (Reference-Aided Recovery):</b> Exploit an auxiliary reference signal whose relationship to the interference may vary across cases and over time.</li>
  </ul>

  <h2>2. DSP Architecture &amp; Design Decisions</h2>
  <p>Our pipeline in <code>solution.py</code> combines time-domain adaptive cancellation with frequency-domain statistical estimation:</p>
  <ul>
    <li><b>Front-End Conditioning:</b> Zero-phase Butterworth high-pass filter (30 Hz in music-preserving mode, 50 Hz in voice-focus mode) removes DC offset and subsonic rumble.</li>
    <li><b>Phase 2 — ANC (NLMS Adaptive Filter):</b> A 512-tap Normalized Least Mean Squares filter (<code>mu = 0.25</code>) models the linear transfer function from the reference sensor to the mixture interference sample-by-sample. An energy-reduction safety guard (5% minimum drop) prevents degradation if a reference is uncorrelated or unaligned.</li>
    <li><b>Phase 1 &amp; Residual — ENC (Spectral Trough + Decision-Directed Wiener):</b> Using a 1024-point Hann-windowed STFT (256-sample hop, 75% overlap), the initial noise PSD is estimated from the minimum of the quietest frames (8th–15th percentile) and a 21-bin spectral trough floor. Active signal bins (<code>sr &gt; 1.6</code>) freeze noise updates so sustained speech or musical notes are never absorbed into the noise floor. An Ephraim-Malah Decision-Directed estimator (<code>alpha_dd = 0.88</code>) computes per-bin Wiener gains without musical noise.</li>
    <li><b>Optional WPE Dereverberation:</b> Multi-frame Weighted Prediction Error linear prediction (5 taps, delay 2) suppresses late room-echo tails in reverberant recordings.</li>
  </ul>

  <h2>3. Validation Dataset Performance (Phase 2)</h2>
  <div class="box"><b>Average SNR Improvement across all 10 validation cases: {avg_imp:+.2f} dB</b></div>
  <table>
    <thead><tr><th>Case</th><th>Input SNR (dB)</th><th>Output SNR (dB)</th><th>SNR Improvement</th></tr></thead>
    <tbody>
      {table_rows_html}
    </tbody>
  </table>

  <h2>4. Limitations &amp; AI Disclosure</h2>
  <ul>
    <li><b>Limitations:</b> On high-input-SNR mixtures (e.g., <code>case_010</code> at +3.96 dB), aggressive adaptive filtering can slightly reduce SNR (-1.24 dB). Non-linear or impulsive clipping noise is outside linear Wiener/NLMS assumptions.</li>
    <li><b>AI Disclosure:</b> AI-assisted coding tools were used to accelerate prototyping, UI development, and documentation; all DSP algorithms, parameter tuning, and validation benchmarks were verified by the team.</li>
  </ul>
</body>
</html>
"""

story = pymupdf.Story(html=html)
writer = pymupdf.DocumentWriter(PDF_PATH)
mediabox = pymupdf.paper_rect("a4")
where = mediabox + (36, 36, -36, -36)
more = True
while more:
    dev = writer.begin_page(mediabox)
    more, _ = story.place(where)
    story.draw(dev, pymupdf.Identity)
    writer.end_page()
writer.close()
doc = pymupdf.open(PDF_PATH)
print(f"Generated {PDF_PATH} ({len(doc)} pages)")
