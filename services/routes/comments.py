from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field
from datetime import datetime

router = APIRouter()


class CommentIn(BaseModel):
    session_id: Optional[int]
    exercise_id: Optional[int]
    movement_id: Optional[str]
    section: Optional[str] = Field(None, description="camera | device | sensor")
    timestamp: Optional[str]
    author: Optional[str] = "anonymous"
    comment: str = Field(..., min_length=1)


class CommentOut(CommentIn):
    id: int
    timestamp: str


# Simple in-memory store. Replace with DB persistence as needed.
_COMMENTS: List[Dict[str, Any]] = []
_NEXT_ID = 1


@router.post("/comments", response_model=CommentOut)
def post_comment(payload: CommentIn) -> Dict[str, Any]:
    global _NEXT_ID
    item = payload.dict()
    comment = {
        "id": _NEXT_ID,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        **item,
    }
    _COMMENTS.append(comment)
    _NEXT_ID += 1
    return comment


@router.get("/comments")
def list_comments(
    session_id: Optional[int] = None,
    exercise_id: Optional[int] = None,
    movement_id: Optional[str] = None,
    section: Optional[str] = None,
):
    results = _COMMENTS
    if session_id is not None:
        results = [r for r in results if r.get("session_id") == session_id]
    if exercise_id is not None:
        results = [r for r in results if r.get("exercise_id") == exercise_id]
    if movement_id is not None:
        results = [r for r in results if r.get("movement_id") == movement_id]
    if section is not None:
        results = [r for r in results if r.get("section") == section]
    return {"count": len(results), "results": results}
