"""Format checks used by the referee: a value that fails is kept but marked uncertain."""
from __future__ import annotations

import re
from datetime import date

from .text import normalize_name

_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
               [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
               [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
               [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
               [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
               [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, d in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(d)]]
    return c == 0


def validate(field: str, raw: str, normalized, application_date: str | None = None) -> tuple[bool, str]:
    if normalized is None:
        return False, "could not be interpreted"
    today = date.fromisoformat(application_date) if application_date else date.today()
    if field == "dob":
        age = (today - date.fromisoformat(normalized)).days / 365.25
        return (8 <= age <= 80), f"implies age {age:.0f}" if not 8 <= age <= 80 else "ok"
    if field in ("issue_date",):
        d = date.fromisoformat(normalized)
        return (d <= today and today.year - d.year < 30), "issue date in the future" if d > today else "ok"
    if field == "valid_until":
        return (date.fromisoformat(normalized).year > 1950), "ok"
    if field == "annual_income":
        return (0 <= normalized < 1e10), "ok"
    if field == "percentage":
        return (0 <= normalized <= 100), "ok"
    if field in ("name", "father_name"):
        toks = normalize_name(raw).split()
        if re.search(r"\d", raw):
            return False, "contains digits"
        return (1 <= len(toks) <= 6), "ok" if 1 <= len(toks) <= 6 else "unusual length"
    if field == "id_number":
        if re.search(r"\b(ref|reference|référence|aktenzeichen)\b", raw, re.I):
            return False, "looks like a reference number"
        n = str(normalized)
        if re.fullmatch(r"\d{12}", n):  # Aadhaar-style 12 digits: Verhoeff checksum
            return verhoeff_ok(n), "ok" if verhoeff_ok(n) else "checksum failed"
        return (4 <= len(n) <= 20), "ok" if 4 <= len(n) <= 20 else "unusual length"
    if field == "address":
        return (len(str(normalized)) >= 3), "ok"
    if field == "academic_year":
        return bool(re.search(r"(19|20)\d\d", raw)), "ok"
    return (len(str(normalized)) >= 2), "ok"
