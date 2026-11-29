import numpy as np
from fastapi.testclient import TestClient
from clearwave.streaming.fastapi_server import app

client = TestClient(app)

def test_websocket_echo():
    # Create a 20 ms frame at 16 kHz (320 samples)
    frame = (np.random.rand(320).astype(np.float32) * 2 - 1).tobytes()
    with client.websocket_connect("/ws") as websocket:
        websocket.send_bytes(frame)
        data = websocket.receive_bytes()
        # The server should return the same number of samples (processed)
        assert len(data) == len(frame)
        # Convert back to float32 and ensure it's finite
        out = np.frombuffer(data, dtype=np.float32)
        assert out.shape == (320,)
        assert np.all(np.isfinite(out))
