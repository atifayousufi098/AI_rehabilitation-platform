from __future__ import annotations

from sqlalchemy import Column, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from services.core.database import Base


class PoseLandmark(Base):
    __tablename__ = "pose_landmarks"

    id = Column(Integer, primary_key=True)

    exercise_frame_id = Column(
        Integer, ForeignKey("exercise_frames.id"), nullable=False, index=True
    )

    landmark_name = Column(String(128), nullable=False, index=True)

    x = Column(Float, nullable=False)
    y = Column(Float, nullable=False)
    z = Column(Float, nullable=False)

    visibility = Column(Float, nullable=False)

    exercise_frame = relationship("ExerciseFrame", back_populates="pose_landmarks")
