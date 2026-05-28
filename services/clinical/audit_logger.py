from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class AuditLoggerConfig:
    # Immutable append-only log file (JSON lines)
    log_dir: str = "./audit_logs"
    filename_prefix: str = "audit"
    # include actor / role
    include_actor: bool = True


class AuditLogger:
    """Append-only audit logging.

    This is a filesystem-backed immutable JSONL logger intended as a
    safe default when database integration is not yet wired.

    - timestamped
    - user-role tagged
    - event-type tagged
    """

    _lock = threading.Lock()

    def __init__(self, cfg: AuditLoggerConfig = AuditLoggerConfig()):
        self.cfg = cfg
        os.makedirs(cfg.log_dir, exist_ok=True)

        epoch = int(time.time())
        self._path = os.path.join(cfg.log_dir, f"{cfg.filename_prefix}_{epoch}.jsonl")

    def _write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def log_event(
        self,
        *,
        event_type: str,
        actor_id: Optional[str] = None,
        actor_role: Optional[str] = None,
        session_id: Optional[int] = None,
        patient_id: Optional[str] = None,
        severity: str = "info",
        payload: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        record: Dict[str, Any] = {
            "ts": time.time(),
            "event_type": event_type,
            "severity": severity,
            "session_id": session_id,
            "patient_id": patient_id,
            "payload": payload or {},
            "extra": extra or {},
        }

        if self.cfg.include_actor:
            record["actor_id"] = actor_id
            record["actor_role"] = actor_role

        self._write(record)

    def path(self) -> str:
        return self._path

