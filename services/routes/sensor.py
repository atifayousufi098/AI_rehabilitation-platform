from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter
from pydantic import BaseModel, Field


router = APIRouter()


class SensorIngestRequest(BaseModel):
    sensor_data: list[dict] = Field(...)


@router.post("/sensor/ingest")
def sensor_ingest(req: SensorIngestRequest) -> Dict[str, Any]:
    # Persisting sensor_data requires models that are not present in repo.
    # Keep endpoint functional for now and return accepted count.
    return {"status": "accepted", "count": len(req.sensor_data)}

