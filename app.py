# ------------------------------------------------------------
# app.py  –  Simple Flask UI for the Clearwave DSP demo
# ------------------------------------------------------------
from flask import Flask, render_template, request, send_file, flash, redirect, url_for
import os
import pathlib
import uuid
import shutil
import subprocess
import traceback

# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------
# Base directory of the repository – will be resolved at runtime.
BASE_DIR = pathlib.Path(__file__).parent.resolve()

# Folder where uploaded mixture / reference audio files are stored.
UPLOAD_DIR = BASE_DIR / "uploaded_wavs"
UPLOAD_DIR.mkdir(exist_ok=True)

# Path to the main processing script (solution.py) that does the DSP work.
SOLUTION_SCRIPT = BASE_DIR / "solution.py"

# -----------------------------------------------------------------
# Flask app setup
# -----------------------------------------------------------------
app = Flask(__name__)
# A secret key is required for flashing messages; a UUID works for a demo.
app.secret_key = uuid.uuid4().hex

# -----------------------------------------------------------------
# Helper: run the Clearwave DSP pipeline
# -----------------------------------------------------------------
def run_solution(mixture_path: pathlib.Path, reference_path: pathlib.Path | None = None):
    """
    Executes `solution.py` on the provided audio files.

    Parameters
    ----------
    mixture_path  : pathlib.Path
        Path to the noisy mixture wav file.
    reference_path: pathlib.Path | None
        Optional reference wav file (used for phase‑2 processing).

    Returns
    -------
    pathlib.Path
        Path to the recovered wav produced by solution.py.
    """
    # Build the command line – solution.py expects:
    #   python solution.py <mixture.wav> [<reference.wav>] <output.wav>
    output_path = BASE_DIR / f"recovered_{uuid.uuid4().hex[:8]}.wav"

    cmd = [
        "python",
        str(SOLUTION_SCRIPT),
        str(mixture_path),
    ]

    if reference_path:
        cmd.append(str(reference_path))

    cmd.append(str(output_path))

    # Run synchronously, capture stdout/stderr for debugging.
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=BASE_DIR,
    )

    # If the script failed, raise a detailed exception.
    if result.returncode != 0:
        raise RuntimeError(
            f"solution.py exited with code {result.returncode}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

    return output_path

# -----------------------------------------------------------------
# Routes
# -----------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    """
    Home page – shows the upload form and, after processing,
    a download link for the recovered audio.
    """
    if request.method == "POST":
        # -----------------------------------------------------------------
        # 1️⃣  Handle file uploads
        # -----------------------------------------------------------------
        mixture_file = request.files.get("mixture")
        reference_file = request.files.get("reference")  # optional

        if not mixture_file:
            flash("❌ You must upload a mixture (noisy) wav file.", "error")
            return redirect(request.url)

        # Save uploads to a unique sub‑directory to avoid collisions.
        session_id = uuid.uuid4().hex
        session_dir = UPLOAD_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        mixture_path = session_dir / pathlib.Path(mixture_file.filename).name
        mixture_file.save(str(mixture_path))

        reference_path = None
        if reference_file and reference_file.filename:
            reference_path = session_dir / pathlib.Path(reference_file.filename).name
            reference_file.save(str(reference_path))

        # -----------------------------------------------------------------
        # 2️⃣  Run the DSP pipeline
        # -----------------------------------------------------------------
        try:
            recovered_path = run_solution(mixture_path, reference_path)
        except Exception as exc:
            traceback.print_exc()
            flash(f"❌ Processing failed: {exc}", "error")
            shutil.rmtree(session_dir, ignore_errors=True)
            return redirect(request.url)

        # -----------------------------------------------------------------
        # 3️⃣  Prepare download link
        # -----------------------------------------------------------------
        recovered_rel = recovered_path.relative_to(BASE_DIR)
        flash("✅ Processing complete! Download your recovered audio below.", "success")
        return render_template(
            "index.html",
            recovered_url=url_for("download_file", path=str(recovered_rel)),
        )

    # GET request – just show the empty form.
    return render_template("index.html")

@app.route("/download/<path:path>")
def download_file(path: str):
    """Serves the recovered wav file produced by `solution.py`."""
    file_path = BASE_DIR / pathlib.Path(path)
    if not file_path.is_file():
        flash("❌ File not found – it may have been removed.", "error")
        return redirect(url_for("index"))
    return send_file(str(file_path), as_attachment=True)

# -----------------------------------------------------------------
# App entry point
# -----------------------------------------------------------------
if __name__ == "__main__":
    # Run on localhost:5000, debug mode is off for a production‑like run.
    app.run(host="127.0.0.1", port=5000, debug=False)
