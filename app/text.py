"""Language-independent normalisation and parsing helpers."""
from __future__ import annotations

import re
from datetime import date

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from unidecode import unidecode

_APOS = re.compile(r"['’`´]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def norm(s: str) -> str:
    """Script/accent-insensitive form: 'Établissement :' -> 'etablissement'."""
    s = unidecode(s or "").lower()
    s = _APOS.sub("", s)
    return _NON_ALNUM.sub(" ", s).strip()


HONORIFICS = {"mr", "mrs", "ms", "miss", "mx", "shri", "sri", "smt", "kumari", "kum", "km", "dr", "prof", "late",
              "master", "mme", "mlle", "monsieur", "madame", "mademoiselle", "herr", "frau", "don", "dona", "dna",
              "sr", "sra", "srta", "senor", "senora", "senorita", "thiru", "tmt", "selvi", "md"}


def strip_honorifics(s: str) -> str:
    toks = s.split()
    while toks and norm(toks[0]) in HONORIFICS | {"m", "d"} and len(toks) > 1:
        toks = toks[1:]
    return " ".join(toks)


def normalize_name(s: str) -> str:
    """Accent-free, lower-case, punctuation-free, without honorifics and single-letter initials."""
    tokens = [t for t in norm(s).split() if len(t) > 1 and t not in HONORIFICS]
    return " ".join(tokens)


def name_similarity(a: str, b: str) -> float:
    """0-100. Order-insensitive and tolerant of an extra middle name/initial."""
    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return 0.0
    return max(fuzz.token_sort_ratio(na, nb), fuzz.token_set_ratio(na, nb))


def max_token_edits(a: str, b: str) -> int:
    """Largest number of character edits needed to match a name part to the other name.
    'Bertin' vs 'Perrin' -> 2 (a different surname); 'Ian' vs 'lan' (OCR) -> 1."""
    ta, tb = normalize_name(a).split(), normalize_name(b).split()
    if not ta or not tb:
        return 99
    if len(ta) > len(tb):
        ta, tb = tb, ta
    return max(min(Levenshtein.distance(x, y) for y in tb) for x in ta)


def contain_score(needle: str, hay: str) -> float:
    """How well `needle` appears inside `hay` (0-100). Short fragments cannot score high:
    plain partial matching would give 'u' a perfect score for any text containing a 'u'."""
    a, b = norm(needle), norm(hay)
    if not a or not b:
        return 0.0
    if a in b:
        return 100.0
    if len(b) < 0.7 * len(a):
        return fuzz.ratio(a, b)
    return fuzz.partial_ratio(a, b)


def text_similarity(a: str, b: str) -> float:
    return fuzz.token_set_ratio(norm(a), norm(b))


_DATE_DMY = re.compile(r"(\d{1,2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{4})")
_DATE_YMD = re.compile(r"(\d{4})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{1,2})")


def parse_date(s: str) -> str | None:
    """Return ISO date. Day-first for d/m/y forms (used in most of the world)."""
    if not s:
        return None
    for rx, order in ((_DATE_YMD, "ymd"), (_DATE_DMY, "dmy")):
        m = rx.search(s)
        if m:
            a, b, c = (int(x) for x in m.groups())
            y, mo, d = (a, b, c) if order == "ymd" else (c, b, a)
            try:
                return date(y, mo, d).isoformat()
            except ValueError:
                return None
    return None


_NUM = re.compile(r"\d[\d\s.,'\u00a0\u202f]*")


def parse_amount(s: str) -> float | None:
    """'185 000,00 €' / '185.000,00' / '1,85,000' / 'USD 185,000.00' -> 185000.0"""
    if not s or _DATE_DMY.search(s) or _DATE_YMD.search(s):
        return None
    m = _NUM.search(s)
    if not m:
        return None
    t = re.sub(r"[\s'\u00a0\u202f]", "", m.group()).rstrip(".,")
    dec = None
    mm = re.search(r"[.,](\d{1,2})$", t)
    if mm:
        dec, t = mm.group(1), t[: mm.start()]
    t = re.sub(r"[.,]", "", t)
    if not t.isdigit():
        return None
    v = float(t)
    if dec:
        v += int(dec) / 10 ** len(dec)
    return v


def parse_percentage(s: str) -> float | None:
    v = parse_amount(s)
    return v if v is not None and 0 <= v <= 100 else None


def normalize_value(field: str, raw: str):
    """Return a comparable value for a field, or None if it cannot be parsed."""
    raw = (raw or "").strip()
    if not raw:
        return None
    if field in ("dob", "issue_date", "valid_until"):
        return parse_date(raw)
    if field == "annual_income":
        return parse_amount(raw)
    if field == "percentage":
        return parse_percentage(raw)
    if field in ("name", "father_name"):
        return normalize_name(raw) or None
    if field == "address":
        return norm(raw) if len(norm(raw)) >= 3 else None
    if field == "id_number":
        v = re.sub(r"[^A-Z0-9]", "", unidecode(raw).upper())
        return v if re.search(r"\d", v) and 4 <= len(v) <= 20 else None
    if field == "academic_year":
        m = re.search(r"((?:19|20)\d\d)\s*[-/–]\s*((?:19|20)?\d\d)", raw) or re.search(r"(?:19|20)\d\d", raw)
        return re.sub(r"\s", "", m.group(0)) if m else None
    return norm(raw) or None
