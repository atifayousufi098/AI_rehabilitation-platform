from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer
from sqlalchemy.orm import relationship

from services.core.database import Base


class ExerciseFrame(Base):
    __tablename__ = "exercise_frames"

    id = Column(Integer, primary_key=True)

    exercise_id = Column(
        Integer, ForeignKey("exercises.id"), nullable=False, index=True
    )

    frame_timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # Relationships
    exercise = relationship("Exercise", back_populates="frames")
    joint_angles = relationship(
        "JointAngle", back_populates="exercise_frame", cascade="all, delete-orphan"
    )
    pose_landmarks = relationship(
        "PoseLandmark", back_populates="exercise_frame", cascade="all, delete-orphan"
    )
    imu_data = relationship(
        "IMUSensorData", back_populates="exercise_frame", cascade="all, delete-orphan"
    )
    ai_result = relationship(
        "AIAnalysisResult",
        back_populates="exercise_frame",
        cascade="all, delete-orphan",
    )
