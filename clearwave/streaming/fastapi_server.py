import asyncio
import base64
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

# Local imports from the project
from clearwave.classifier.noise_classifier import classify
from clearwave.decision_engine import get_parameters
# Reuse the spectral ENC implementation from enhance_audio
from enhance_audio import enc_spectral, make_audible

TARGET_FS = 16000  # Hz, must match the rest of the pipeline

app = FastAPI()

HTML = """
<!DOCTYPE html>
<html>
<head><title>ClearWave streaming demo</title></head>
<body>
<h2>ClearWave WebSocket streaming demo</h2>
<p>Open the browser console to see logs.</p>
<script>
let ws = new WebSocket('ws://' + location.hostname + ':8000/ws');
ws.binaryType = 'arraybuffer';
ws.onopen = () => console.log('WebSocket connected');
ws.onmessage = e => {
    // Received processed audio chunk (float32 binary)
    const f32 = new Float32Array(e.data);
    console.log('Received processed chunk, length', f32.length);
};
ws.onerror = err => console.error('WebSocket error', err);
</script>
</body>
</html>
"""

@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    return HTML

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            # Expect binary float32 PCM chunk (little‑endian)
            data = await ws.receive_bytes()
            if not data:
                continue
            # Convert bytes to numpy array
            frame = np.frombuffer(data, dtype=np.float32)
            # Simple safety: ensure correct sampling rate length
            # Classify noise type for this frame
            noise_type = classify(frame, TARGET_FS)
            # Optional intensity estimation (RMS normalized 0‑1)
            intensity = float(np.sqrt(np.mean(frame ** 2)) / 0.5)  # rough scale
            params = get_parameters(noise_type, intensity)
            # Apply ENC (spectral) on the frame
            processed = enc_spectral(frame, TARGET_FS, strength=params["strength"], preserve_music=params["preserve_music"])
            # Apply make_audible for consistency with CLI
            processed = make_audible(processed)
            # Send back as raw float32 bytes
            await ws.send_bytes(processed.astype(np.float32).tobytes())
    except WebSocketDisconnect:
        print('Client disconnected')
    except Exception as e:
        print('WebSocket error:', e)
        await ws.close()
