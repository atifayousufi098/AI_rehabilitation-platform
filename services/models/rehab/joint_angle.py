from __future__ import annotations

from sqlalchemy import Column, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from services.core.database import Base


class JointAngle(Base):
    __tablename__ = "joint_angles"

    id = Column(Integer, primary_key=True)

    exercise_frame_id = Column(
        Integer, ForeignKey("exercise_frames.id"), nullable=False, index=True
    )

    joint_name = Column(String(128), nullable=False, index=True)

    angle_degrees = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)

    exercise_frame = relationship("ExerciseFrame", back_populates="joint_angles")
