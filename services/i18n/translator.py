"""Thread-safe translator with locale fallback to English."""
from __future__ import annotations

import threading
from typing import Optional

from services.i18n.strings import STRINGS

_DEFAULT_LOCALE = "en"
_SUPPORTED = {"en", "fa", "ru", "kk"}

_thread_local = threading.local()
_global_locale = "en"
_lock = threading.Lock()


def set_locale(locale: str) -> None:
    """Set process-wide locale."""
    global _global_locale
    code = locale.lower().split("-")[0]  # "en-US" → "en"
    with _lock:
        _global_locale = code if code in _SUPPORTED else _DEFAULT_LOCALE


def get_locale() -> str:
    return getattr(_thread_local, "locale", None) or _global_locale


def set_request_locale(locale: str) -> None:
    """Set per-request locale (stored in thread-local)."""
    code = locale.lower().split("-")[0]
    _thread_local.locale = code if code in _SUPPORTED else _DEFAULT_LOCALE


def t(key: str, locale: Optional[str] = None, **kwargs) -> str:
    """Translate key to the active locale, falling back to English.

    Supports simple string interpolation: t("key", name="Alice")
    """
    lang = locale or get_locale()
    translations = STRINGS.get(key, {})
    text = translations.get(lang) or translations.get(_DEFAULT_LOCALE) or key
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError):
            pass
    return text


class Translator:
    """Instance-based translator for injecting into services."""

    def __init__(self, locale: str = "en") -> None:
        self.locale = locale

    def t(self, key: str, **kwargs) -> str:
        return t(key, locale=self.locale, **kwargs)

    def with_locale(self, locale: str) -> "Translator":
        return Translator(locale=locale)
