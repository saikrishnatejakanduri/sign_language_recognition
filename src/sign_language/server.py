"""FastAPI backend: REST + WebSocket real-time prediction."""
import asyncio
import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .normalization import normalize_feature_vector
from .predictor import SignSession, load_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models" / "gru_v1"))
THRESHOLD = float(os.getenv("THRESHOLD", "0.7"))
predict, labels = load_model(MODEL_DIR)
app = FastAPI(title="Sign Language Recognition API")


class Window(BaseModel):
    frames: list[list[float]]  # 30 x 258, already normalized


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_DIR.name, "labels": labels}


@app.post("/predict")
def predict_window(body: Window):
    try:
        x = np.array(body.frames, dtype=np.float32)
    except ValueError:
        x = np.empty(0)
    if x.shape != (30, 258) or not np.isfinite(x).all():
        raise HTTPException(422, "frames must be 30 x 258 finite numbers")
    probs = predict(x[None])[0]
    i = int(probs.argmax())
    return {"word": labels[i], "confidence": float(probs[i])}


@app.websocket("/ws")
async def stream(ws: WebSocket):
    """Send binary JPEG frames, or the text 'clear'. Receive JSON state."""
    from .landmarks import HolisticLandmarkExtractor

    await ws.accept()
    session = SignSession(predict, labels, THRESHOLD)
    with HolisticLandmarkExtractor() as extractor:

        def step(data):
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return {"error": "bad frame"}
            features = extractor.process_frame(frame).features
            return session.push(normalize_feature_vector(features))

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await ws.send_json(await asyncio.to_thread(step, msg["bytes"]))
                elif msg.get("text") == "clear":
                    session.clear()
                    await ws.send_json(session._state())
        except WebSocketDisconnect:
            pass
