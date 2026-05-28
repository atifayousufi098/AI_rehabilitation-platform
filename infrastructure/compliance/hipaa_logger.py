from __future__ import annotations

import os
import time
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class HIPAAImmutableAuditConfig:
    log_dir: str = "./hipaa_audit_logs"
    prefix: str = "hipaa"


class HIPAAStyleAuditLogger:
    """HIPAA-style immutable audit logger (file-based fallback).

    This is a structural and operational default.
    Real deployments should use WORM storage / managed audit logs.
    """

    def __init__(self, cfg: HIPAAImmutableAuditConfig = HIPAAImmutableAuditConfig()):
        self.cfg = cfg
        os.makedirs(self.cfg.log_dir, exist_ok=True)
        ts = int(time.time())
        self._path = os.path.join(self.cfg.log_dir, f"{self.cfg.prefix}_{ts}.jsonl")

    def log(self, event_type: str, *, actor_role: Optional[str] = None, actor_id: Optional[str] = None, session_id: Optional[int] = None, patient_id: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> None:
        record = {
            "ts": time.time(),
            "event_type": event_type,
            "actor_role": actor_role,
            "actor_id": actor_id,
            "session_id": session_id,
            "patient_id": patient_id,
            "payload": payload or {},
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def path(self) -> str:
        return self._path

