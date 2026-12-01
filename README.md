# Clearwave-AI.0

This repository contains the **Clearwave-AI.0** project – a signal‑recovery demo built for the Silicon Sprint 2026 DSP track.  The core algorithm is implemented in `solution.py` and can be exercised via the **Clearwave-AI.0** Flask web UI.

---

## Project structure

```
.
├─ app.py                     # Flask server that wraps the DSP pipeline
├─ solution.py                # Core NLMS + Wiener‑filter implementation
├─ requirements.txt           # Python dependencies (numpy, scipy, Flask, soundfile, pydub)
├─ templates/
│   └─ index.html            # UI layout (upload form, messages, download link)
├─ clearwave/                 # Package with streaming and classifier modules (optional)
├─ benchmark.py               # Benchmark script for speed testing
├─ generate_report.py         # Helper to generate a short PDF report
├─ generate_results.py        # Batch validation over the test set
├─ main.py                    # CLI entry point for single‑case processing
├─ technical_report.pdf       # Write‑up of the approach (SNR improvements, etc.)
├─ docs/                      # Additional documentation, figures, etc.
├─ data/                      # Dataset folders (development & validation WAVs)
├─ tests/                     # Unit/ integration tests
└─ README.md                  # **This file** – project overview & usage instructions
```

---

## Quick start (local development)

1. **Install dependencies** (run from the repository root):
   ```powershell
   & "C:\Users\Yatin Shetty\AppData\Local\Python\pythoncore-3.15-64\python.exe" -m pip install -r .\requirements.txt
   ```
2. **Start the web UI**:
   ```powershell
   & "C:\Users\Yatin Shetty\AppData\Local\Python\pythoncore-3.15-64\python.exe" .\app.py
   ```
   The server will listen on `http://127.0.0.1:5000`.
3. **Upload files** in the browser:
   * **Mixture.wav** – noisy signal (required).
   * **Reference.wav** – optional reference signal for Phase 2.
4. After processing, a **Download** button appears to retrieve the cleaned audio file.

---

## Command‑line usage (no UI)

You can also run the DSP pipeline directly:
```powershell
& "C:\Users\Yatin Shetty\AppData\Local\Python\pythoncore-3.15-64\python.exe" solution.py <mixture.wav> [<reference.wav>] <output.wav>
```
The script prints SNR statistics and writes the enhanced WAV to `<output.wav>`.

---

## License & attribution

- **Authors**: **Yatin Shetty** and **Darshan** – all algorithmic choices, implementation, and evaluation were performed collaboratively by both authors, with limited assistance from AI‑suggested code snippets.
- **Disclaimer**: Portions of the implementation were generated with AI‑assist tools; the core signal‑processing logic, parameter tuning, and validation were done by the authors.
- **License**: MIT – see `LICENSE` for details.

---

## Contributing

Feel free to fork the repo, open issues, or submit pull requests.  Typical contributions include:
- Adding new test cases.
- Extending the UI (e.g., visualizing spectrograms).
- Optimising the NLMS step size or exploring alternative adaptive filters.

---
## Demo of the application
https://clearwave-ai-0.onrender.com

---
## Contact

For questions or collaboration, reach out to **Yatin Shetty** or **Darshan** (e‑mail or GitHub).
