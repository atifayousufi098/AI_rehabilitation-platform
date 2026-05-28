from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, Optional, Set

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


class ConnectionManager:
    def __init__(self) -> None:
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        if not self.active:
            return
        data = json.dumps(message)
        to_remove: Set[WebSocket] = set()
        for ws in self.active:
            try:
                await ws.send_text(data)
            except Exception:
                to_remove.add(ws)
        for ws in to_remove:
            self.disconnect(ws)


manager = ConnectionManager()


@router.websocket("/ws/live-session")
async def ws_live_session(ws: WebSocket):
    """Live websocket session.

    Expected inbound payload example from clients:
      {
        "camera_seq": [[...], ...],  # optional: [30,99]
        "imu_seq": [[...], ...]      # optional: [30,10]
        "session_id": 123            # optional
      }

    If both camera_seq and imu_seq are provided, this endpoint will run the
    multimodal fusion model (Transformer/advanced model can be plugged in
    later via fusion_model checkpoint) and broadcast the decision.

    If only sensor payload is provided, it is broadcast as-is.
    """

    await manager.connect(ws)

    # Lazy import to avoid hard dependency at module import time.
    fusion_api = None
    try:
        while True:
            raw = await ws.receive_text()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                continue

            # If multimodal streams are present, compute fused decision.
            camera_seq = payload.get("camera_seq")
            imu_seq = payload.get("imu_seq")

            if camera_seq is not None and imu_seq is not None:
                # Build streams compatible with temporal_sync/aligner.
                # temporal_sync expects list of dicts with timestamp + features.
                # Use synthetic increasing timestamps if missing.
                cam_stream = [
                    {"timestamp": float(i), "features": np.asarray(v, dtype=np.float32)}
                    for i, v in enumerate(camera_seq)
                ]
                imu_stream = [
                    {"timestamp": float(i), "features": np.asarray(v, dtype=np.float32)}
                    for i, v in enumerate(imu_seq)
                ]

                if fusion_api is None:
                    from services.ai.fusion.multimodal_api import (
                        MultimodalFusionAPI,
                        FusionAPICfg,
                    )

                    current_dir = os.path.abspath(
                        os.path.join(os.path.dirname(__file__), "..")
                    )
                    # Default expected fusion checkpoint location (can be replaced later)
                    checkpoint_path = os.path.join(
                        current_dir,
                        "ai",
                        "fusion",
                        "training",
                        "checkpoints",
                        "fusion_model.pth",
                    )
                    if not os.path.exists(checkpoint_path):
                        # fallback: reuse existing folder if present
                        checkpoint_path = os.path.join(
                            current_dir,
                            "ai",
                            "training",
                            "checkpoints",
                            "rehab_model.pth",
                        )

                    fusion_api = MultimodalFusionAPI(
                        FusionAPICfg(checkpoint_path=checkpoint_path)
                    )

                decision = fusion_api.predict(cam_stream, imu_stream)
                # Generate a short textual feedback to send to clients
                try:
                    from services.ai.auto_comment import generate_feedback

                    feedback = generate_feedback(decision)
                    decision["feedback"] = feedback
                except Exception:
                    # Non-fatal: continue without generated text
                    pass

                await manager.broadcast({"type": "ai", "payload": decision})
            else:
                # Broadcast sensor/camera payload to all clients.
                await manager.broadcast({"type": "sensor", "payload": payload})

    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception:
        manager.disconnect(ws)
