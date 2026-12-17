"""Agent 2 - Information Extraction Agent: several extractors + a referee.

Targeted extraction (the fields verification needs), from independent extractors:
  vision  - multimodal LLM reads page images + numbered OCR lines, cites line ids (app/vision.py);
            primary reader when configured (VISION_MODE=always) or only on doubt (fallback)
  layout  - meaning-based labels (any wording/language) + position search right/below/above
  context - values written inside sentences ("daughter of ...", "income of Rs ...")
  rules   - "Label: value" in reading order with known label wordings
The referee combines them; agreement raises confidence, conflicts lower it.

Dynamic extraction (everything on the document): the LLM's "facts" list, plus offline every
"Label: value" pair. Every value keeps evidence (page, box, snippet) and a confidence.
"""
from __future__ import annotations

import os
from collections import defaultdict

import cv2

from .. import context, layout, learning, semantic, vision
from ..config import languages, scheme
from ..text import contain_score, norm
from . import referee

ALL_FIELDS = list(semantic.concepts()["fields"].keys())
TEXT_FIELDS = {"name", "father_name", "institution", "course"}


def enabled() -> set[str]:
    return set(os.getenv("EXTRACTORS", "rules,layout,context,vision").split(","))


# ---------------------------------------------------------------- rules (reading order)
def label_index() -> list[tuple[list[str], str, str]]:
    idx = [(norm(l).split(), f, lang) for lang, cfg in languages().items()
           for f, ls in cfg["fields"].items() for l in ls]
    idx += [(norm(l).split(), f, "learned") for f, ls in semantic.learned_labels().items() for l in (ls or [])]
    return sorted([i for i in idx if i[0]], key=lambda x: -len(x[0]))


def match_label(line: str, index=None) -> tuple[str, str, str] | None:
    """'Date de naissance : 12/03/2004' -> ('dob', 'fr', '12/03/2004')."""
    raw = line.split()
    for words, field, lang in (index or label_index()):
        got, j = [], 0
        while j < len(raw) and len(got) < len(words):
            got.extend(norm(raw[j]).split())
            j += 1
        if got == words:
            return field, lang, " ".join(raw[j:]).lstrip(":：-–— ").strip()
    return None


def _field(doc, page, line, field, raw, method, base_conf, lang=None):
    from ..text import normalize_value
    normalized = normalize_value(field, raw)
    return {
        "doc_id": doc["doc_id"], "doc_type": doc["doc_type"], "filename": doc["filename"],
        "field": field, "value": raw, "normalized": normalized, "label_language": lang,
        "page": page["page"], "bbox": line.get("bbox"), "snippet": line["text"],
        "confidence": round(base_conf * (1.0 if normalized is not None else 0.4), 3), "method": method,
    }


def extract_rules(doc: dict, index=None) -> dict[str, dict]:
    index = index or label_index()
    found: dict[str, dict] = {}
    for page in doc["pages"]:
        lines = page["lines"]
        for k, line in enumerate(lines):
            m = match_label(line["text"], index)
            if not m:
                continue
            field, lang, value = m
            if not value and k + 1 < len(lines) and not match_label(lines[k + 1]["text"], index):
                value, line = lines[k + 1]["text"], {**line, "text": f'{line["text"]} {lines[k + 1]["text"]}'}
            n_label = len(line["text"].split()) - len(value.split())
            toks = line["text"].split()
            if any((m := semantic.label_match(" ".join(toks[:n_label + j]))) and m[2] for j in (1, 2)
                   if n_label + j <= len(toks)):
                continue  # "Programme of study ..." - the label goes on past the known wording
            head = value.split(":")[0]
            if ":" in value and len(head.split()) <= 5 and not any(ch.isdigit() for ch in head):
                continue  # "Name of the Candidate: X" - the real label is longer than the one matched
            if value and (semantic.looks_like_label(value) or semantic.looks_like_title(value)):
                continue
            if value and field in TEXT_FIELDS and not (value[0].isupper() or value[0].isdigit()):
                continue  # "Filière suivie ..." - a lower-case continuation is part of the label
            if value and field not in found:
                found[field] = _field(doc, page, line, field, value, "rules", line.get("conf", 1.0), lang)
    return found


# ---------------------------------------------------------------- vision helpers
def page_image(page: dict):
    img = cv2.imread(page["image"])
    return img


def ground(doc: dict, value: str) -> tuple[dict, dict] | None:
    """Find where a vision-read value is printed (segment-level), to accept it with evidence."""
    target = norm(value)
    if not target:
        return None
    best, where = 0, None
    for page in doc["pages"]:
        for seg in page.get("segments") or page["lines"]:
            t = norm(seg["text"])
            if not t:
                continue
            score = contain_score(target, t) if len(target) >= 3 else (100 if target == t else 0)
            if score > best:
                best, where = score, (page, seg)
    return where if best >= 88 else None


def numbered_lines(doc: dict) -> tuple[list[str], dict[str, tuple[dict, dict]]]:
    """OCR lines as 'L1: text' for the LLM, and id -> (page, line) for grounding."""
    out, idx, n = [], {}, 0
    for page in doc["pages"]:
        for line in page["lines"]:
            n += 1
            out.append(f"L{n}: {line['text']}")
            idx[f"L{n}"] = (page, line)
    return out, idx


def _ground_cited(value: str, cited: list, idx: dict, doc: dict):
    """Check the value is printed on the cited lines; else search the whole document."""
    ids = [str(c).strip().upper() if str(c).upper().startswith("L") else f"L{c}" for c in (cited or [])]
    hits = [idx[i] for i in ids if i in idx]
    if hits:
        text = " ".join(l["text"] for _, l in hits)
        if contain_score(value, text) >= 85:
            page = hits[0][0]
            boxes = [l["bbox"] for _, l in hits if l.get("bbox")]
            box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes),
                   max(b[3] for b in boxes)] if boxes else None
            return page, {"text": text, "bbox": box, "conf": min(l.get("conf", 1.0) for _, l in hits)}
    return ground(doc, value)


def _conf(x, default=0.8):
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return default


def vision_candidates(doc: dict, wanted: list[str]) -> tuple[list[dict], dict, list[dict]]:
    imgs = [page_image(p) for p in doc["pages"][:4]]
    imgs = [i for i in imgs if i is not None]
    lines, idx = numbered_lines(doc)
    out = vision.read_document(imgs, wanted, scheme()["required_documents"], learning.examples(), lines)
    cands = []
    for field, v in (out.get("fields") or {}).items():
        if field not in wanted or not v:
            continue
        v = v if isinstance(v, dict) else {"value": v}
        value = str(v.get("value") or "").strip()
        if not value or value.lower() in ("null", "none", "n/a"):
            continue
        model_conf = _conf(v.get("confidence"))
        g = _ground_cited(value, v.get("lines"), idx, doc)
        if g:
            page, seg = g
            cands.append({"field": field, "value": value, "page": page["page"], "bbox": seg.get("bbox"),
                          "snippet": seg["text"], "method": "vision",
                          "confidence": round(0.95 * seg.get("conf", 1.0) * (0.6 + 0.4 * model_conf), 3)})
        else:  # read by the model but not found in the OCR text (handwriting, bad OCR, or invented)
            cands.append({"field": field, "value": value, "page": doc["pages"][0]["page"], "bbox": None,
                          "snippet": "(read by the AI model from the image; not found in the OCR text)",
                          "confidence": round(0.55 * model_conf, 3), "method": "vision_ungrounded"})
    facts = []
    for f in out.get("facts") or []:
        if not isinstance(f, dict) or not str(f.get("value") or "").strip():
            continue
        value = str(f["value"]).strip()
        g = _ground_cited(value, f.get("lines"), idx, doc)
        key = str(f.get("key") or "info")[:40]
        lm = semantic.label_match(key.replace("_", " "))
        facts.append({"key": key, "label": key.replace("_", " "), "value": value,
                      "normalized": f.get("normalized"), "field": lm[0] if lm else None,
                      "page": g[0]["page"] if g else None, "bbox": g[1].get("bbox") if g else None,
                      "snippet": g[1]["text"] if g else "(not found in OCR text - check the image)",
                      "confidence": round(_conf(f.get("confidence")) * (1.0 if g else 0.5), 3),
                      "method": "llm", "grounded": bool(g)})
    return cands, out, facts


# ---------------------------------------------------------------- document
def extract_document(doc: dict, application_date: str) -> list[dict]:
    on = enabled()
    wanted = scheme()["document_fields"].get(doc["doc_type"]) or ALL_FIELDS
    cands: dict[str, list[dict]] = defaultdict(list)

    if "rules" in on:
        for f in extract_rules(doc).values():
            if f["field"] in wanted:
                cands[f["field"]].append(f)
    if "layout" in on:
        for page in doc["pages"]:
            for c in layout.extract(page, wanted):
                cands[c["field"]].append(c)
    if "context" in on:
        for c in context.extract(doc, wanted):
            cands[c["field"]].append(c)
    facts = context.discover_facts(doc) if ("layout" in on or "context" in on) else []

    decided = {f: referee.decide(f, list(cs), application_date) for f, cs in cands.items()}
    need_vision = (
        doc["doc_type"] == "unknown"
        or any(f not in decided or decided[f] is None for f in wanted)
        or any(d and (d["alternatives"] or not d["valid"] or d["confidence"] < 0.75) for d in decided.values())
    )
    doc["vision"] = {"used": False}
    if "vision" in on and vision.mode() != "off" and (vision.mode() == "always" or need_vision):
        vc, raw, llm_facts = vision_candidates(doc, wanted)
        doc["vision"] = {"used": True, "error": raw.get("error"), "document_type": raw.get("document_type"),
                         "document_title": raw.get("document_title"), "language": raw.get("language")}
        keys = {f["key"] for f in llm_facts}
        vals = {norm(f["value"]) for f in llm_facts}
        facts = llm_facts + [f for f in facts if f["key"] not in keys and norm(f["value"]) not in vals]
        vt = raw.get("document_type")
        if doc["doc_type"] == "unknown" and vt in scheme()["required_documents"]:
            doc.update(doc_type=vt, doc_type_confidence=0.8, doc_type_method="vision")
        for c in vc:
            cands[c["field"]].append(c)
        decided = {f: referee.decide(f, list(cs), application_date) for f, cs in cands.items()}

    doc["facts"] = facts
    out = []
    for f, d in decided.items():
        if d is None:
            continue
        d.update(doc_id=doc["doc_id"], doc_type=doc["doc_type"], filename=doc["filename"], field=f)
        d.setdefault("label_language", None)
        out.append(d)
    return out


def run(state: dict) -> dict:
    fields = []
    for doc in state["documents"]:
        fields.extend(extract_document(doc, state["application_date"]))
    return {"fields": fields}
