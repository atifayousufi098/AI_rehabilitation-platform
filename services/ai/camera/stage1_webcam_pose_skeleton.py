import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-assets/pose_landmarker.task"
WINDOW_NAME = "Stage 1 - Pose Skeleton"
MAX_DISPLAY_WIDTH = 960

# Pose landmark connections for a full-body skeleton overlay.
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 21),
    (17, 19),
    (19, 21),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 29),
    (28, 30),
    (29, 31),
    (30, 32),
    (31, 32),
]

LINE_COLOR = (0, 255, 0)
POINT_COLOR = (0, 128, 255)
TEXT_COLOR = (255, 255, 255)
FPS_COLOR = (0, 255, 0)
FAIL_COLOR = (0, 0, 255)


def _resize_for_display(
    frame: np.ndarray, max_width: int = MAX_DISPLAY_WIDTH
) -> np.ndarray:
    """Resize the frame to a maximum width while preserving the aspect ratio."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    new_height = int(height * scale)
    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)


def _download_model_if_missing(model_path: Path, download_url: str) -> None:
    """Download the MediaPipe pose landmarker task model if it is missing."""
    if model_path.exists():
        return

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pose landmarker model to {model_path}...")

    import urllib.request

    with urllib.request.urlopen(download_url) as response:
        with open(model_path, "wb") as model_file:
            model_file.write(response.read())
    print("Model download completed.")


def _build_pose_landmarker(model_path: Path) -> vision.PoseLandmarker:
    """Create a MediaPipe PoseLandmarker instance from a task model file."""
    _download_model_if_missing(model_path, MODEL_URL)

    if not model_path.exists():
        raise FileNotFoundError(f"PoseLandmarker model file not found at: {model_path}")

    return vision.PoseLandmarker.create_from_model_path(str(model_path))


def _open_webcam(camera_index: int) -> cv2.VideoCapture:
    """Open the webcam and verify capture initialization."""
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open webcam (index {camera_index}).")
    return capture


def _frame_to_vision_image(frame: np.ndarray) -> Image:
    """Convert an OpenCV BGR frame to a MediaPipe Vision Image."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image(
        image_format=ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb_frame),
    )


def _get_landmark_point(
    landmark: vision.NormalizedLandmark, width: int, height: int
) -> Tuple[int, int]:
    """Convert a normalized MediaPipe landmark to pixel coordinates."""
    x = int(min(max(landmark.x, 0.0), 1.0) * width)
    y = int(min(max(landmark.y, 0.0), 1.0) * height)
    return x, y


def _draw_pose_landmarks(
    frame: np.ndarray, landmarks: List[vision.NormalizedLandmark]
) -> None:
    """Draw skeleton lines and landmark points for a single pose."""
    height, width = frame.shape[:2]

    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        start_landmark = landmarks[start_idx]
        end_landmark = landmarks[end_idx]

        start_point = _get_landmark_point(start_landmark, width, height)
        end_point = _get_landmark_point(end_landmark, width, height)
        cv2.line(frame, start_point, end_point, LINE_COLOR, 2, cv2.LINE_AA)

    for landmark in landmarks:
        point = _get_landmark_point(landmark, width, height)
        cv2.circle(frame, point, 4, POINT_COLOR, -1, cv2.LINE_AA)


def _draw_overlay(frame: np.ndarray, fps: float, pose_found: bool) -> None:
    """Draw FPS and status text over the frame."""
    status_text = "Pose detected" if pose_found else "No pose detected"
    status_color = FPS_COLOR if pose_found else FAIL_COLOR
    cv2.putText(
        frame,
        f"{status_text} | FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Press 'q' to quit",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )


def run_webcam_pose_skeleton(camera_index: int = 0) -> None:
    """Run a real-time webcam pose skeleton detection loop."""
    capture = _open_webcam(camera_index)
    pose_landmarker = _build_pose_landmarker(MODEL_PATH)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, MAX_DISPLAY_WIDTH, int(MAX_DISPLAY_WIDTH * 0.75))

    fps = 0.0
    prev_timestamp = time.time()
    start_time = prev_timestamp

    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError("Unable to read frame from webcam.")

            frame = _resize_for_display(frame)
            image = _frame_to_vision_image(frame)
            result = pose_landmarker.detect(image)

            pose_found = False
            pose_landmarks = None
            if result and getattr(result, "pose_landmarks", None):
                first_pose = result.pose_landmarks[0]
                if isinstance(first_pose, list):
                    pose_landmarks = first_pose
                elif hasattr(first_pose, "landmarks"):
                    pose_landmarks = first_pose.landmarks

            if pose_landmarks:
                _draw_pose_landmarks(frame, pose_landmarks)
                pose_found = True

            now = time.time()
            dt = now - prev_timestamp
            prev_timestamp = now
            if dt > 0:
                fps = fps * 0.9 + (1.0 / dt) * 0.1

            _draw_overlay(frame, fps, pose_found)
            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except FileNotFoundError as exc:
        print(f"Model error: {exc}")
    except RuntimeError as exc:
        print(f"Webcam error: {exc}")
    except Exception as exc:
        print(f"Unexpected runtime error: {exc}")
    finally:
        capture.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    run_webcam_pose_skeleton(camera_index=0)
