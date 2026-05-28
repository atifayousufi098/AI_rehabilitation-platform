from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()


class HistoryPayload(BaseModel):
    section: str = Field(..., description="camera | device | sensor")
    title: Optional[str] = Field(
        None, description="Human-friendly label for the saved session"
    )
    patient_id: Optional[int] = Field(None, description="Optional patient identifier")
    video_url: Optional[str] = Field(
        None, description="Optional saved YouTube or demo video URL"
    )
    movement_target: Optional[str] = Field(
        None, description="Target area for the session: knee, leg, full"
    )
    data: Dict[str, Any] = Field(
        ...,
        description="Arbitrary session payload, e.g. angles, sensor readings, comments",
    )


class HistoryItem(HistoryPayload):
    id: int
    created_at: str


_HISTORY: List[Dict[str, Any]] = []
_NEXT_ID = 1


@router.post("/history", response_model=HistoryItem)
def save_history(payload: HistoryPayload):
    global _NEXT_ID
    item = payload.dict()
    record = {
        "id": _NEXT_ID,
        "created_at": datetime.utcnow().isoformat() + "Z",
        **item,
    }
    _HISTORY.append(record)
    _NEXT_ID += 1
    return record


@router.get("/history")
def list_history(section: Optional[str] = None, patient_id: Optional[int] = None):
    results = _HISTORY
    if section is not None:
        results = [h for h in results if h.get("section") == section]
    if patient_id is not None:
        results = [h for h in results if h.get("patient_id") == patient_id]
    return {"count": len(results), "results": results}


@router.get("/history/{history_id}")
def get_history(history_id: int):
    for item in _HISTORY:
        if item["id"] == history_id:
            return item
    raise HTTPException(status_code=404, detail="history_not_found")


@router.delete("/history/{history_id}")
def delete_history(history_id: int):
    global _HISTORY
    for idx, item in enumerate(_HISTORY):
        if item["id"] == history_id:
            _HISTORY.pop(idx)
            return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="history_not_found")
