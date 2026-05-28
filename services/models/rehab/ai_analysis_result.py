from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from services.core.database import Base


class AIAnalysisResult(Base):
    __tablename__ = "ai_analysis_results"

    id = Column(Integer, primary_key=True)

    exercise_frame_id = Column(
        Integer, ForeignKey("exercise_frames.id"), nullable=False, index=True
    )

    model_name = Column(String(128), nullable=False, index=True)
    run_uuid = Column(String(64), nullable=False, index=True)

    correctness = Column(String(64), nullable=False, index=True)
    score = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)

    feedback = Column(String(10_000), nullable=False)

    created_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )

    exercise_frame = relationship("ExerciseFrame", back_populates="ai_result")
