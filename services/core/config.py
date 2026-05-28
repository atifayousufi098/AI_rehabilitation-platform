from __future__ import annotations

import os


class Settings:
    PROJECT_NAME: str    = "AI Rehab Platform"
    PROJECT_VERSION: str = "1.0.0"

    # ── Database ───────────────────────────────────────────────────────────────
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./rehab.db")

    # ── Auth / JWT ─────────────────────────────────────────────────────────────
    SECRET_KEY: str                  = os.getenv("SECRET_KEY", "SUPER_SECRET_KEY_CHANGE_THIS_IN_PRODUCTION")
    ALGORITHM: str                   = os.getenv("ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

    # ── Redis ──────────────────────────────────────────────────────────────────
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    REDIS_ENABLED: bool = os.getenv("REDIS_ENABLED", "false").lower() == "true"

    # ── CORS ───────────────────────────────────────────────────────────────────
    # Comma-separated list of allowed origins; "*" means all (dev default)
    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "*").split(",")
        if o.strip()
    ]

    # ── Rate limiting ──────────────────────────────────────────────────────────
    RATE_LIMIT_ENABLED: bool    = os.getenv("RATE_LIMIT_ENABLED", "false").lower() == "true"
    RATE_LIMIT_PER_MINUTE: int  = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))

    # ── i18n ───────────────────────────────────────────────────────────────────
    DEFAULT_LOCALE: str         = os.getenv("DEFAULT_LOCALE", "en")
    SUPPORTED_LOCALES: list[str] = ["en", "fa", "ru", "kk"]

    # ── Metrics / Observability ────────────────────────────────────────────────
    METRICS_ENABLED: bool = os.getenv("METRICS_ENABLED", "true").lower() == "true"
    LOG_LEVEL: str        = os.getenv("LOG_LEVEL", "INFO")

    # ── AI model paths ─────────────────────────────────────────────────────────
    MODEL_CHECKPOINT: str   = os.getenv("MODEL_CHECKPOINT", "services/ai/training/checkpoints/rehab_model.pth")
    EXPORT_DIR: str         = os.getenv("EXPORT_DIR", "services/ai/exports")

    # ── Session / Storage ──────────────────────────────────────────────────────
    MEDIA_STORAGE_DIR: str  = os.getenv("MEDIA_STORAGE_DIR", "media")
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))


settings = Settings()
