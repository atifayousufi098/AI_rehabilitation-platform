import cv2
from fastapi import FastAPI
from analyzer import MovementAnalyzer
from pose import get_pose_landmarks

app = FastAPI()
analyzer = MovementAnalyzer()


@app.get("/camera/test")
def test():
    return {"status": "camera AI running"}


@app.get("/camera/analyze")
def run_camera():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks, frame = get_pose_landmarks(frame)

        if landmarks:
            result = analyzer.analyze_squat(landmarks)
            print(result)

        cv2.imshow("AI Rehab Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    return {"status": "finished"}
