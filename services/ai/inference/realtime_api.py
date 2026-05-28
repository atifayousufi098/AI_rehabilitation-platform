import os
import time

import torch

from services.ai.inference.camera_stream import CameraStream
from services.ai.inference.preprocess_live import landmarks_to_feature_vector
from services.ai.inference.predictor import Predictor
from services.ai.inference.feedback_engine import FeedbackEngine


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    checkpoint_path = os.path.join(base_dir, "training", "checkpoints", "rehab_model.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    camera = CameraStream(camera_index=0)
    if not camera.is_opened():
        raise RuntimeError("Could not open webcam (index 0).")

    predictor = Predictor(checkpoint_path=checkpoint_path, device=device)
    feedback_engine = FeedbackEngine()

    seq_len = 30
    feature_dim = 99

    last_pred = None
    last_update = 0.0

    try:
        while True:
            frame, landmarks = camera.read()
            if frame is None:
                break

            if landmarks is not None:
                x_seq = landmarks_to_feature_vector(
                    landmarks, seq_len=seq_len, feature_dim=feature_dim
                )

                if x_seq is not None:
                    # To keep real-time behavior, avoid running inference on every frame if needed.
                    # Still performs live inference; throttling is minimal and only affects compute.
                    now = time.time()
                    if last_pred is None or (now - last_update) >= 0.05:
                        last_pred = predictor.predict(x_seq)
                        last_update = now

            feedback = feedback_engine.feedback_text(last_pred) if last_pred is not None else ""

            if feedback:
                # Overlay
                cv2 = __import__("cv2")
                cv2.putText(
                    frame,
                    feedback,
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0) if int(last_pred) == 1 else (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2 = __import__("cv2")
            cv2.imshow("Rehab AI Inference", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2 = __import__("cv2")
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()

