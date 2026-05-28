"""Internationalisation package.

Usage:
    from services.i18n import t, set_locale
    set_locale("fa")
    print(t("feedback.correct"))
"""
from services.i18n.translator import Translator, set_locale, t, get_locale

__all__ = ["Translator", "set_locale", "get_locale", "t"]
