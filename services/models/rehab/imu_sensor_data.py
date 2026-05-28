from __future__ import annotations

from sqlalchemy import Column, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from services.core.database import Base


class IMUSensorData(Base):
    __tablename__ = "imu_sensor_data"

    id = Column(Integer, primary_key=True)

    exercise_frame_id = Column(
        Integer, ForeignKey("exercise_frames.id"), nullable=False, index=True
    )

    sensor_type = Column(
        String(64), nullable=False, index=True
    )  # smartphone / wearable / etc.

    # Quaternion orientation
    qx = Column(Float, nullable=False)
    qy = Column(Float, nullable=False)
    qz = Column(Float, nullable=False)
    qw = Column(Float, nullable=False)

    # Accelerometer
    ax = Column(Float, nullable=False)
    ay = Column(Float, nullable=False)
    az = Column(Float, nullable=False)

    # Gyroscope
    gx = Column(Float, nullable=False)
    gy = Column(Float, nullable=False)
    gz = Column(Float, nullable=False)

    confidence = Column(Float, nullable=False)

    exercise_frame = relationship("ExerciseFrame", back_populates="imu_data")
