from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GDPRConfig:
    # retention in days
    patient_data_retention_days: int = 365
    audit_log_retention_days: int = 365 * 7

    # access control requirements (role-based)
    require_role_for_export: bool = True

