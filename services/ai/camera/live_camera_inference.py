from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class VirtualInferenceConfig:
    api_url: str = "http://localhost:8000/ai/predict"
    sequence_len: int = 30
    expected_feature_dim: int = 99

    # Virtual display timing
    target_fps: float = 30.0

    # Synthetic squat-like motion parameters
    squat_amplitude: float = 1.0
    squat_frequency_hz: float = 0.6

    # Noise to avoid perfectly deterministic values
    noise_std: float = 0.01

    # UI
    frame_h: int = 480
    frame_w: int = 640


def _generate_squat_sine_features(
    seq_len: int,
    feature_dim: int,
    t: float,
    cfg: VirtualInferenceConfig,
) -> np.ndarray:
    """Generate a dynamic synthetic feature sequence shaped (seq_len, feature_dim).

    Mimics a squat cycle using sine/cos waves.

    Returns:
        np.ndarray: shape (seq_len, 99)
    """
    dt = 1.0 / float(cfg.target_fps)
    seq = np.zeros((seq_len, feature_dim), dtype=np.float32)

    # Expected: 33 "landmarks" each with 3 channels.
    num_landmarks = feature_dim // 3
    if num_landmarks * 3 != feature_dim:
        raise ValueError(
            f"expected_feature_dim must be divisible by 3; got {feature_dim}"
        )

    lm_scales = np.linspace(0.75, 1.25, num_landmarks, dtype=np.float32)
    ch_scales = np.array([1.00, 0.55, 0.20], dtype=np.float32)  # x, y, z-like

    for i in range(seq_len):
        ti = t + i * dt
        phase = 2.0 * np.pi * cfg.squat_frequency_hz * ti

        # 0..1 squat progress (standing->squat->standing)
        squat_progress = (1.0 - np.cos(phase)) / 2.0
        squat_velocity = np.sin(phase)  # -1..1

        for lm in range(num_landmarks):
            base = cfg.squat_amplitude * lm_scales[lm]
            x_val = (
                base * (0.2 * np.sin(phase * 0.5 + lm * 0.07)) + 0.15 * squat_velocity
            )
            y_val = base * (1.0 - squat_progress)
            z_val = base * (0.1 * np.cos(phase + lm * 0.03)) + 0.05 * squat_velocity

            base_idx = lm * 3
            seq[i, base_idx + 0] = x_val * ch_scales[0]
            seq[i, base_idx + 1] = y_val * ch_scales[1]
            seq[i, base_idx + 2] = z_val * ch_scales[2]

    # Small noise
    seq += cfg.noise_std * np.random.randn(seq_len, feature_dim).astype(np.float32)
    return seq


def _safe_put_text(cv2_mod, frame: np.ndarray, text: str, org=(10, 30)) -> None:
    try:
        cv2_mod.putText(
            frame,
            text,
            org,
            cv2_mod.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2_mod.LINE_AA,
        )
    except Exception:
        return


def _try_imshow(cv2_mod, window_name: str, frame: np.ndarray) -> bool:
    try:
        cv2_mod.imshow(window_name, frame)
        key = cv2_mod.waitKey(1) & 0xFF
        return key == ord("q")
    except Exception:
        return False


def virtual_camera_inference(config: Optional[VirtualInferenceConfig] = None) -> None:
    """Virtual camera inference loop.

    Generates synthetic (30, 99) motion features and sends them to the
    FastAPI backend at /ai/predict.
    """

    if config is None:
        config = VirtualInferenceConfig()

    # Optional cv2 for window display + text rendering.
    try:
        import cv2  # type: ignore

        cv2_mod = cv2
    except Exception:
        cv2_mod = None

    frame_h, frame_w = config.frame_h, config.frame_w
    window_name = (
        "AI Rehabilitation System - Virtual Environment"
        if cv2_mod is not None
        else None
    )

    dt = 1.0 / float(config.target_fps)
    t0 = time.time()

    # Initialized values; updated live after each request.
    movement: str = "unknown"
    correctness: str = "unknown"
    score: float = 0.0
    confidence: float = 0.0

    # Import requests only when needed.
    import requests

    while True:
        now = time.time()
        t = now - t0

        # Maintain target FPS.
        time.sleep(max(0.0, dt - (time.time() - now)))

        # 1) create simulated numpy array (30, 99) mimicking exercise motion (using sine waves)
        simulated_data = _generate_squat_sine_features(
            seq_len=config.sequence_len,
            feature_dim=config.expected_feature_dim,
            t=t,
            cfg=config,
        )

        payload: Dict[str, Any] = {
            "camera_seq": simulated_data.tolist(),
            "input_data": simulated_data.tolist(),
        }

        # 3) Immediately after request, store JSON response in variables
        server_offline: bool = False
        try:
            response = requests.post(config.api_url, json=payload, timeout=5.0)
            if response.status_code != 200:
                raise RuntimeError(
                    f"Non-200 response from server: {response.status_code}"
                )

            data = response.json()
            movement = data.get("movement", movement)
            correctness = data.get("correctness", correctness)
            score = float(data.get("score", score))
            confidence = float(data.get("confidence", confidence))
        except Exception:
            server_offline = True

        # 4) Update OpenCV putText logic to print dynamic variables in real-time
        if cv2_mod is not None:
            frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

            if server_offline:
                _safe_put_text(cv2_mod, frame, "Server Offline", org=(10, 60))
            else:
                _safe_put_text(cv2_mod, frame, f"Movement: {movement}", org=(10, 60))
                _safe_put_text(
                    cv2_mod, frame, f"Correctness: {correctness}", org=(10, 90)
                )
                _safe_put_text(cv2_mod, frame, f"Score: {score:.2f}", org=(10, 120))
                _safe_put_text(
                    cv2_mod,
                    frame,
                    f"Confidence: {confidence:.3f}",
                    org=(10, 150),
                )

            _safe_put_text(cv2_mod, frame, "Press 'q' to quit", org=(10, 30))

            should_quit = _try_imshow(cv2_mod, window_name, frame)  # type: ignore[arg-type]
            if should_quit:
                break

    if cv2_mod is not None:
        try:
            cv2_mod.destroyAllWindows()
        except Exception:
            pass


# Backwards-compatible entrypoint name.


def live_camera_inference(config: Optional[VirtualInferenceConfig] = None) -> None:
    virtual_camera_inference(config)


if __name__ == "__main__":
    live_camera_inference()
