"""Offline "context" extractor: understands values written inside sentences.

    "This is to certify that Ms. Priya Kumar, daughter of Mr. Ravi Kumar, residing at
     Coimbatore, Tamil Nadu, has an annual family income of Rs. 1,80,000."
 -> name = Priya Kumar, father_name = Ravi Kumar, address = Coimbatore, Tamil Nadu,
    annual_income = Rs. 1,80,000

Patterns cover English, French, German and Spanish certificate phrasing. This is the
offline fallback; with an LLM configured, the model understands any phrasing.
Also provides generic fact discovery: every "Label: value" pair on the page becomes a
fact, even when the label is not one of the verification fields.
"""
from __future__ import annotations

import re

from . import semantic
from .text import contain_score, strip_honorifics

HON = (r"(?i:(?:Mr|Mrs|Ms|Miss|Mx|Shri|Sri|Smt|Kumari|Kum|Km|Dr|Prof|Thiru|Tmt|Selvi|M|Mme|Mlle|Monsieur|Madame|"
       r"Herr|Frau|D|Dña|Dª|Don|Doña|Sr|Sra|Srta)\.?\s+)")
_ROLE = r"(?!(?:Studierende[rn]?|Student(?:in)?|Schüler(?:in)?|Bewerber(?:in)?|Antragsteller(?:in)?|Inhaber(?:in)?)\b)"
NAME = (r"(" + _ROLE + r"[A-ZÀ-ÖØ-Þ][\w'’.-]+(?:\s+(?:" + _ROLE + r"[A-ZÀ-ÖØ-Þ][\w'’.-]+|"
        r"(?:del|de|da|van|von|der|la|le|bin|binti)\b)){0,4})")
NUM = r"((?:Rs\.?|INR|₹|USD|EUR|€|\$)?\s*\d[\d,.\s]*\d(?:\s*(?:€|EUR|USD|INR|/-))?)"
DATE = r"(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{4})"

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("name", re.compile(r"(?i:certif(?:y|ied)\s+that|certifi[eé]e?\s+que|certifica\s+que|certifico\s+que|"
                        r"bescheinigt,?\s+dass|bestätigt,?\s+dass)\s+" + HON + "?" + NAME)),
    ("name", re.compile(HON + NAME + r",?\s+(?i:son|daughter|child|wife|s/o|d/o|w/o|fils|fille|hijo|hija|"
                                     r"Sohn|Tochter)\b")),
    ("father_name", re.compile(r"\b(?i:son|daughter|child|s/o|d/o)\s*(?i:of)?\s+(?i:late\s+)?" + HON + "?" + NAME)),
    ("father_name", re.compile(r"\b(?i:fils|fille)\s+de\s+" + HON + "?" + NAME)),
    ("father_name", re.compile(r"\b(?i:hijo|hija)\s+de\s+" + HON + "?" + NAME)),
    ("father_name", re.compile(r"\b(?i:Sohn|Tochter)\s+(?:von|des)\s+" + HON + "?" + NAME)),
    ("address", re.compile(r"(?:resid(?:ing|ent)\s+(?:at|of|in)|r/o|living\s+at|demeurant\s+à|domicilié(?:e)?\s+à|"
                           r"résidant\s+à|residente\s+en|domiciliad[oa]\s+en|con\s+domicilio\s+en|wohnhaft\s+in)\s+"
                           r"([^.;\n]+?)(?=,\s*(?:has|have|is|a|dispose|tiene|posee|über|verfügt|hat|whose|dont|cuyo)\b|[.;\n]|$)",
                           re.I)),
    ("annual_income", re.compile(r"(?:income|revenus?|ingresos?|einkommen|einkünfte)[^0-9₹$€\n]{0,60}?" + NUM, re.I)),
    ("dob", re.compile(r"(?:born\s+on|date\s+of\s+birth|né(?:e)?\s+le|nacid[oa]\s+el|geboren\s+am)\s*[:\-]?\s*" + DATE, re.I)),
    ("institution", re.compile(r"(?i:student\s+of|studying\s+(?:at|in)|enrolled\s+(?:at|in)|élève\s+(?:de|à)|"
                               r"étudiant(?:e)?\s+(?:de|à)|inscrit(?:e)?\s+(?:à|en)|estudiante\s+de|alumn[oa]\s+de|"
                               r"matriculad[oa]\s+en|Studierende[rn]?\s+(?:der|an\s+der)|Schüler(?:in)?\s+(?:der|des))\s+"
                               r"(?i:the\s+|la\s+|le\s+|l')?" + NAME)),
    ("course", re.compile(r"(?i:studying|pursuing|enrolled\s+in|inscrit\(e\)\s+en|inscrite?\s+en|im\s+Studiengang|"
                          r"matriculad[oa]\s+en|cursando)\s+(.+?)(?=\s+(?i:during|for|in\s+the|pour|durante|en\s+el|"
                          r"ist|est|is|,|\.)|$)")),
    ("academic_year", re.compile(r"(?:academic\s+year|année\s+(?:universitaire|scolaire)|año\s+académico|"
                                 r"curso\s+académico|Studienjahr|Schuljahr|session)\s*:?\s*((?:19|20)\d\d\s*[-/–]\s*(?:19|20)?\d\d)",
                                 re.I)),
]
NAME_FIELDS = {"name", "father_name"}


def _page_text(page: dict) -> str:
    return " ".join(l["text"] for l in page["lines"])


def _locate(page: dict, value: str) -> dict | None:
    """Find the line (or pair of consecutive lines) that holds the value, for evidence."""
    lines = page["lines"]
    best, where = 0.0, None
    for i, l in enumerate(lines):
        for cand in (l, {"text": l["text"] + " " + lines[i + 1]["text"],
                         "bbox": [min(l["bbox"][0], lines[i + 1]["bbox"][0]), l["bbox"][1],
                                  max(l["bbox"][2], lines[i + 1]["bbox"][2]), lines[i + 1]["bbox"][3]],
                         "conf": min(l.get("conf", 1), lines[i + 1].get("conf", 1))} if i + 1 < len(lines) else None):
            if cand is None:
                continue
            sc = contain_score(value, cand["text"])
            if sc > best + 0.5:
                best, where = sc, cand
    return where if best >= 88 else None


def extract(doc: dict, fields: list[str]) -> list[dict]:
    out: dict[str, dict] = {}
    for page in doc["pages"]:
        text = _page_text(page)
        for field, rx in PATTERNS:
            if field not in fields or field in out:
                continue
            m = rx.search(text)
            if not m:
                continue
            value = m.group(m.lastindex).strip(" ,;:")
            if field in NAME_FIELDS:
                value = strip_honorifics(value)
                if semantic.looks_like_label(value) or len(value) < 3:
                    continue
            where = _locate(page, value)
            out[field] = {"field": field, "value": value, "page": page["page"],
                          "bbox": where["bbox"] if where else None,
                          "snippet": where["text"] if where else text[max(0, m.start() - 20):m.end() + 20],
                          "confidence": round(0.85 * (where.get("conf", 1.0) if where else 0.8), 3),
                          "method": "context"}
    return list(out.values())


_KV = re.compile(r"^\s*([^:：]{2,45}?)\s*[:：]\s*(.{1,120})$")


def discover_facts(doc: dict) -> list[dict]:
    """Dynamic extraction (offline): every 'Label: value' pair, whatever the label means."""
    facts, seen = [], set()
    for page in doc["pages"]:
        for seg in page.get("segments", []):
            m = _KV.match(seg["text"])
            if not m:
                continue
            label, value = m.group(1).strip(), m.group(2).strip()
            if not value or len(label.split()) > 7 or any(ch.isdigit() for ch in label):
                continue
            key = re.sub(r"[^a-z0-9]+", "_", semantic.norm(label)).strip("_")[:40]
            if not key or key in seen:
                continue
            seen.add(key)
            lm = semantic.label_match(label)
            facts.append({"key": key, "label": label, "value": value, "field": lm[0] if lm else None,
                          "page": page["page"], "bbox": seg["bbox"], "snippet": seg["text"],
                          "confidence": round(0.8 * seg.get("conf", 1.0), 3), "method": "layout", "grounded": True})
    return facts
