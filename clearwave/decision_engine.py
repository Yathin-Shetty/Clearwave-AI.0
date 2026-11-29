# Decision engine for ClearWave AI
"""
Maps a detected noise type (and optional intensity) to concrete processing parameters.
The mapping is rule‑based and deliberately simple – it can be refined later.
Returned dict keys match the arguments of the existing `enhance` function:
  - strength: float (spectral ENC strength)
  - preserve_music: bool (whether to protect tonal content)
"""

from typing import Dict

# Default parameters for each noise class
DEFAULTS = {
    "fan": {"strength": 1.3, "preserve_music": False},
    "traffic": {"strength": 1.2, "preserve_music": False},
    "wind": {"strength": 1.0, "preserve_music": False},
    "keyboard": {"strength": 1.4, "preserve_music": False},
    "speech": {"strength": 0.9, "preserve_music": True},
    "unknown": {"strength": 1.0, "preserve_music": True},
}

def get_parameters(noise_type: str, intensity: float | None = None) -> Dict[str, object]:
    """Return processing parameters for a given noise class.

    Args:
        noise_type: One of the labels returned by `clearwave.classifier.noise_classifier.classify`.
        intensity: Optional RMS or power measure of the frame (0‑1). If provided, the
            strength parameter is nudged up/down by up to ±0.2.
    """
    params = DEFAULTS.get(noise_type.lower(), DEFAULTS["unknown"]).copy()
    if intensity is not None:
        # Clamp intensity to 0‑1 range
        intensity = max(0.0, min(1.0, intensity))
        # Scale strength: stronger noise → higher strength (±20%)
        adjustment = (intensity - 0.5) * 0.4  # -0.2 .. +0.2
        params["strength"] = round(params["strength"] * (1.0 + adjustment), 3)
    return params
