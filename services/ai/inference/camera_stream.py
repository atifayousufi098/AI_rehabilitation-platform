import cv2
import mediapipe as mp


class CameraStream:
    """Webcam + MediaPipe Pose frame source."""

    def __init__(self, camera_index: int = 0, pose_static_image_mode: bool = False):
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(self.camera_index)

        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=pose_static_image_mode,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        """Returns (frame_bgr, landmarks) where landmarks is list[(x,y,z)] or None."""
        if not self.is_opened():
            return None, None

        ret, frame = self.cap.read()
        if not ret:
            return None, None

        frame_bgr = frame
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        landmarks = None
        if result.pose_landmarks is not None:
            self.mp_draw.draw_landmarks(
                frame_bgr, result.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
            )
            landmarks = [
                (lm.x, lm.y, lm.z) for lm in result.pose_landmarks.landmark
            ]

        return frame_bgr, landmarks

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
        try:
            self.pose.close()
        except Exception:
            pass

