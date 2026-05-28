from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from services.core.database import Base


class RehabilitationSession(Base):
    __tablename__ = "rehabilitation_sessions"

    id = Column(Integer, primary_key=True)

    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)

    # Useful metadata for healthcare traceability
    started_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )
    ended_at = Column(DateTime(timezone=True), nullable=True)

    # Optional: which clinician program/protocol/version
    protocol_name = Column(String(128), nullable=True)

    patient = relationship("Patient", backref="rehabilitation_sessions")
    exercises = relationship(
        "Exercise",
        back_populates="rehabilitation_session",
        cascade="all, delete-orphan",
    )
