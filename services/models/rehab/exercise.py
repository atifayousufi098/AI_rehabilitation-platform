from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from services.core.database import Base


class Exercise(Base):
    __tablename__ = "exercises"

    id = Column(Integer, primary_key=True)

    rehabilitation_session_id = Column(
        Integer, ForeignKey("rehabilitation_sessions.id"), nullable=False, index=True
    )

    # e.g. "arm_raise", "squat", "knee_extension"
    exercise_type = Column(String(128), nullable=False, index=True)

    started_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )
    completed_at = Column(DateTime(timezone=True), nullable=True)

    rehabilitation_session = relationship(
        "RehabilitationSession", back_populates="exercises"
    )
    frames = relationship(
        "ExerciseFrame", back_populates="exercise", cascade="all, delete-orphan"
    )
