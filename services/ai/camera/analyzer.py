from angles import calculate_angle


class MovementAnalyzer:

    def analyze_squat(self, landmarks):
        # مثال: knee angle check

        hip = landmarks[24]
        knee = landmarks[26]
        ankle = landmarks[28]

        knee_angle = calculate_angle(hip, knee, ankle)

        if knee_angle < 90:
            return {
                "movement": "squat",
                "status": "correct",
                "score": 90,
                "angle": knee_angle,
            }

        return {
            "movement": "squat",
            "status": "incorrect",
            "score": 40,
            "angle": knee_angle,
        }
