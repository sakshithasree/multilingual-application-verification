"""Extractor B - position-based (geometric) label -> value pairing for any layout.

1. Words -> rows -> *segments*: a row is split where the horizontal gap is large,
   so table cells and form columns become separate segments.
2. Every segment is checked with Extractor A (semantic.label_match) to see if it
   is a label for some field (or contains "label: value").
3. For each label the value is searched, in order:
     inline  "Label: value" in the same segment
     right   nearest segment to the right on the same row (table rows, forms)
     below   nearest segment underneath, horizontally overlapping (stacked forms)
   For typed fields (dates, amounts, percentages, ID numbers) the first candidate
   that parses as that type wins, which skips decorations and stray text.
"""
from __future__ import annotations

import re
import statistics

from . import semantic
from .ocr import group_rows, merge_items
from .text import normalize_value
from .validators import validate

INSTITUTION_MARKERS = {"name", "nom", "nombre", "institution", "etablissement", "institucion", "einrichtung",
                       "bildungseinrichtung", "establishment", "programme", "program", "course", "studiengang"}
TYPED = {"dob", "issue_date", "valid_until", "annual_income", "percentage", "id_number", "academic_year"}
_COLON = re.compile(r"^(.{2,60}?)\s*[:：]\s*(.+)$")


def build_segments(words: list[dict]) -> list[dict]:
    rows = group_rows([dict(w) for w in words])
    segs = []
    for ri, row in enumerate(rows):
        hs = [w["bbox"][3] - w["bbox"][1] for w in row]
        h = statistics.median(hs) if hs else 10
        cur = [row[0]]
        for prev, w in zip(row, row[1:]):
            gap = w["bbox"][0] - prev["bbox"][2]
            if gap > 1.6 * h:
                segs.append({**merge_items(cur), "row": ri})
                cur = [w]
            else:
                cur.append(w)
        segs.append({**merge_items(cur), "row": ri})
    for i, s in enumerate(segs):
        s["id"] = i
    return segs


def _h(b):
    return b[3] - b[1]


def _label_info(seg: dict, fields):
    """Return (field, score, strong, inline_value) if the segment is a label."""
    m = _COLON.match(seg["text"])
    if m:
        lm = semantic.label_match(m.group(1), fields)
        if lm:
            return lm[0], lm[1], True, m.group(2).strip()
    lm = semantic.label_match(seg["text"], fields)
    if lm and (lm[2] or seg["text"].rstrip().endswith((":", "："))):
        return lm[0], lm[1], True, None
    # "Familienname und Vorname Blanca Sanjuan": a strong label followed by its value, no colon
    toks = seg["text"].split()
    for k in range(min(len(toks) - 1, 6), 0, -1):
        pm = semantic.label_match(" ".join(toks[:k]), fields)
        if not (pm and pm[2]):
            continue
        rest = " ".join(toks[k:]).lstrip(":：-– ")
        if not rest or not (rest[0].isupper() or rest[0].isdigit()) or semantic.looks_like_label(rest):
            continue
        if pm[0] in ("institution", "course") and not (
                "/" in " ".join(toks[:k]) or set(semantic.tokens(" ".join(toks[:k]))) & INSTITUTION_MARKERS):
            continue  # "Universidad del Norte" is a value, not "Universidad del" + "Norte"
        return pm[0], pm[1] * 0.95, True, rest
    if lm:
        return lm[0], lm[1], False, None
    return None


def _right(seg, segs):
    yc = (seg["bbox"][1] + seg["bbox"][3]) / 2
    cands = [s for s in segs if s is not seg and s["bbox"][0] >= seg["bbox"][2] - 2
             and s["bbox"][1] - 0.4 * _h(seg["bbox"]) <= yc <= s["bbox"][3] + 0.4 * _h(seg["bbox"])]
    return sorted(cands, key=lambda s: s["bbox"][0] - seg["bbox"][2])


def _below(seg, segs):
    b, h = seg["bbox"], _h(seg["bbox"])
    width = b[2] - b[0]
    cands = []
    for s in segs:
        sb = s["bbox"]
        gap = sb[1] - b[3]
        if s is seg or gap < -0.3 * h or gap > 3.0 * h:
            continue
        overlap = min(b[2] + 0.5 * width, sb[2]) - max(b[0] - 0.3 * width, sb[0])
        if overlap > 0:
            cands.append((gap + 0.02 * abs(sb[0] - b[0]), s))
    return [s for _, s in sorted(cands, key=lambda x: x[0])]


def _above(seg, segs):
    """Value written ON a line with the caption printed underneath (common on official forms)."""
    b, h = seg["bbox"], _h(seg["bbox"])
    width = b[2] - b[0]
    cands = []
    for s in segs:
        sb = s["bbox"]
        gap = b[1] - sb[3]
        if s is seg or gap < -0.3 * h or gap > 1.2 * h:
            continue
        overlap = min(b[2] + 0.5 * width, sb[2]) - max(b[0] - 0.3 * width, sb[0])
        if overlap > 0:
            cands.append((gap, s))
    return [s for _, s in sorted(cands, key=lambda x: x[0])]


def _vertical_gap(seg, other):
    return min(abs(other["bbox"][1] - seg["bbox"][3]), abs(seg["bbox"][1] - other["bbox"][3]))


def value_candidates(seg: dict, segs: list[dict], is_label) -> list[tuple[float, str, dict]]:
    """All plausible value positions around a label, nearest first, measured in label heights.
    Horizontal distance is cheaper than vertical (values often sit far right in tables);
    'above' is slightly more expensive than 'below' (it is the less common convention)."""
    h = max(_h(seg["bbox"]), 1.0)
    out = []
    for c in _right(seg, segs)[:3]:
        if is_label(c):
            break
        out.append(((c["bbox"][0] - seg["bbox"][2]) / h * 0.1, "right", c))
    for c in _below(seg, segs)[:3]:
        if is_label(c):
            break
        out.append((max(c["bbox"][1] - seg["bbox"][3], 0) / h + 0.15, "below", c))
    for c in _above(seg, segs)[:2]:
        if is_label(c):
            break
        out.append((max(seg["bbox"][1] - c["bbox"][3], 0) / h + 0.35, "above", c))
    return sorted(out, key=lambda x: x[0])


def _clean(v: str) -> str:
    v = v.strip().lstrip(":：-–—_. ").strip().rstrip(",;").strip()
    return v[:-1] if v.endswith(".") and len(v) > 1 and v[-2].isdigit() else v


def extract(page: dict, fields: list[str]) -> list[dict]:
    """Return candidate fields from one page (one per field, best label wins)."""
    segs = page.get("segments") or build_segments(page["words"])
    page["segments"] = segs
    infos = {s["id"]: _label_info(s, fields) for s in segs}
    strong_ids = {i for i, inf in infos.items() if inf and inf[2]}

    best: dict[str, dict] = {}
    for s in segs:
        inf = infos[s["id"]]
        if not inf:
            continue
        field, score, strong, inline = inf
        options = []
        if inline:
            options.append(("inline", inline, s))
        def blocks(x, field=field):
            return (x["id"] in strong_ids or semantic.looks_like_label(x["text"], other_than=field)
                    or semantic.looks_like_title(x["text"]))
        for _, kind, c in value_candidates(s, segs, blocks):
            options.append((kind, c["text"], c))
        chosen = None
        for kind, val, src in options:
            val = _clean(val)
            if not val or semantic.looks_like_label(val) or semantic.looks_like_title(val):
                continue
            if field in TYPED:
                nv = normalize_value(field, val)
                if nv is not None and validate(field, val, nv)[0]:
                    chosen = (kind, val, src)
                    break
            else:
                chosen = (kind, val, src)
                break
        if not chosen:
            continue
        kind, val, src = chosen
        conf = score * (1.0 if strong else 0.8) * src.get("conf", 1.0) * {"inline": 1.0, "right": 1.0}.get(kind, 0.92)
        cand = {"field": field, "value": val, "page": page["page"], "bbox": src["bbox"],
                "label_bbox": s["bbox"], "label_text": s["text"] if kind != "inline" else s["text"].split(":")[0],
                "snippet": f'{s["text"]} | {src["text"]}' if src is not s else s["text"],
                "confidence": round(conf, 3), "method": "layout", "pairing": kind}
        if field not in best or cand["confidence"] > best[field]["confidence"]:
            best[field] = cand
    return list(best.values())
