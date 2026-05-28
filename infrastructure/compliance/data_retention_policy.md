# Data Retention Policy (Template)

This document provides a baseline retention policy for clinical deployment.

## Patient data
- Retain patient-derived biometric/camera/IMU data for **{patient_data_retention_days} days**.
- Ensure secure deletion or de-identification after retention period.

## Audit logs
- Retain immutable audit logs for **{audit_log_retention_days} days**.
- Logs must be write-once / append-only.

## Security notes
- Access to patient data must be restricted by role (RBAC).
- Export operations should require explicit authorization.

> Replace placeholders with environment-specific values from `gdpr_config.py`.

