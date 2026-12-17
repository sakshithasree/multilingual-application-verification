"""Agent 4 - Evidence Investigation Agent.

Runs only when the verifier raised findings. For each one it looks for more
evidence before a human sees it:
  * missing field     -> fuzzy label search (tolerates OCR errors) to recover it
  * missing document  -> checks whether an unclassified file looks like it
  * mismatch          -> majority analysis: which documents agree, which is the odd one
  * any finding       -> lowers confidence when the evidence was read with low OCR confidence
Then it marks which findings need human review.
"""
from __future__ import annotations

from collections import Counter

from rapidfuzz import fuzz

import cv2

from .. import vision
from ..config import languages, scheme
from ..text import name_similarity, norm, normalize_value
from ..validators import validate
from . import referee, verifier
from .extractor import _field, ground


def _fuzzy_label(line: str, field: str) -> str | None:
    raw = line.split()
    for cfg in languages().values():
        for lab in cfg["fields"].get(field, []):
            n = len(norm(lab).split())
            head = norm(" ".join(raw[:n]))
            if len(raw) > n and fuzz.ratio(head, norm(lab)) >= 85:
                return " ".join(raw[n:]).lstrip(":：-–— ").strip() or None
    return None


def recover_missing_fields(state: dict) -> list[dict]:
    recovered = []
    docs = {d["doc_id"]: d for d in state["documents"]}
    have = {(f["doc_id"], f["field"]) for f in state["fields"]}
    for d in docs.values():
        for req in scheme()["document_fields"].get(d["doc_type"], []):
            if (d["doc_id"], req) in have:
                continue
            for page in d["pages"]:
                hit = next(((l, v) for l in page["lines"] if (v := _fuzzy_label(l["text"], req))), None)
                if hit:
                    line, value = hit
                    f = _field(d, page, line, req, value, "investigator_fuzzy", 0.85 * line.get("conf", 1.0))
                    f["valid"], f["validation"] = validate(req, value, f["normalized"], state["application_date"])
                    f.update(agreement="1/1", alternatives=[])
                    recovered.append(f)
                    break
    return recovered


def crop_reask(state: dict) -> list[str]:
    """Zoom into the area of each uncertain field and ask the vision model again."""
    if not vision.available():
        return []
    th = scheme()["thresholds"]["human_review_confidence"]
    docs = {d["doc_id"]: d for d in state["documents"]}
    notes = []
    for f in state["fields"]:
        if f["confidence"] >= th or f.get("method") == "reviewer":
            continue
        d = docs.get(f["doc_id"])
        box = f.get("label_bbox") or f.get("bbox")
        if not d or not box:
            continue
        page = next((p for p in d["pages"] if p["page"] == f["page"]), None)
        img = cv2.imread(page["image"]) if page else None
        if img is None:
            continue
        sx, sy = img.shape[1] / page["width"], img.shape[0] / page["height"]
        x0, y0, x1, y1 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        h = max(y1 - y0, 10)
        crop = img[int(max(0, y0 - 2 * h)):int(min(img.shape[0], y1 + 5 * h)),
                   int(max(0, x0 - 2 * h)):img.shape[1]]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        ans = vision.read_crop(crop, f["field"])
        value = str(ans.get("value") or "").strip()
        if not value or value.lower() in ("null", "none"):
            continue
        cand = {"value": value, "normalized": normalize_value(f["field"], value)}
        if referee.same(f["field"], cand, f):
            f["confidence"] = max(f["confidence"], 0.85)
            notes.append(f"{f['field']} in {f['filename']}: confirmed by a zoomed second reading.")
        else:
            g = ground(d, value)
            if not g:  # the zoomed answer is not printed on the page: never overwrite, just flag it
                f.setdefault("alternatives", []).append({"value": value, "method": "investigator_crop_ungrounded"})
                f["confidence"] = round(min(f["confidence"], 0.5), 3)
                notes.append(f"{f['field']} in {f['filename']}: a zoomed second reading disagrees ('{value}'); "
                             "kept the original value - please check.")
                continue
            f["alternatives"] = [{"value": f["value"], "method": f["method"]}] + f.get("alternatives", [])
            f.update(value=value, normalized=cand["normalized"], method="investigator_crop",
                     confidence=0.75, snippet=g[1]["text"], bbox=g[1].get("bbox"))
            f["valid"], f["validation"] = validate(f["field"], value, cand["normalized"], state["application_date"])
            notes.append(f"{f['field']} in {f['filename']}: re-read from a zoomed crop as '{value}'.")
    return notes


def _majority_note(finding: dict, fields: list[dict]) -> str | None:
    field = finding["field"]
    vals = [f for f in fields if f["field"] == field and f["normalized"] is not None]
    if len(vals) < 3:
        return None
    if field == "name":
        clusters: list[list[dict]] = []
        for v in vals:
            for c in clusters:
                if name_similarity(c[0]["value"], v["value"]) >= scheme()["thresholds"]["name_match"]:
                    c.append(v)
                    break
            else:
                clusters.append([v])
        clusters.sort(key=len, reverse=True)
        if len(clusters) > 1 and len(clusters[0]) > len(clusters[1]):
            odd = ", ".join(f"{v['doc_type']} ({v['filename']})" for c in clusters[1:] for v in c)
            return f"{len(clusters[0])} of {len(vals)} documents agree on '{clusters[0][0]['value']}'. Odd one out: {odd}."
    else:
        counts = Counter(str(v["normalized"]) for v in vals)
        top, n = counts.most_common(1)[0]
        if n > 1 and n < len(vals):
            odd = ", ".join(v["doc_type"] for v in vals if str(v["normalized"]) != top)
            return f"{n} of {len(vals)} documents agree. Odd one out: {odd}."
    return None


def investigate(state: dict) -> dict:
    fields = list(state["fields"])
    findings = state["findings"]

    recovered = recover_missing_fields({**state, "fields": fields})
    fields += recovered
    crop_notes = crop_reask({**state, "fields": fields})
    if recovered or crop_notes:
        findings = verifier.verify(state["documents"], fields, state["application_date"])

    unknown_docs = [d for d in state["documents"] if d["doc_type"] == "unknown"]
    review_th = scheme()["thresholds"]["human_review_confidence"]
    for f in findings:
        notes = []
        if f["type"] == "missing_document" and unknown_docs:
            wanted = f["message"].split(": ", 1)[-1].rstrip(".").replace(" ", "_")
            for d in unknown_docs:
                text = norm(" ".join(l["text"] for p in d["pages"] for l in p["lines"][:8]))
                for cfg in languages().values():
                    for title in cfg["doc_titles"].get(wanted, []):
                        if fuzz.partial_ratio(norm(title), text) >= 80:
                            notes.append(f"'{d['filename']}' partially matches the title '{title}' and may be this document.")
                            f["confidence"] = round(f["confidence"] * 0.6, 3)
                            break
        if f["field"] and f["type"].endswith("_mismatch"):
            note = _majority_note(f, fields)
            if note:
                notes.append(note)
        low = [e for e in f["evidence"] if (e.get("confidence") or 1) < 0.8]
        if low:
            notes.append("Some evidence was read with low OCR confidence; this may be a reading error. Check the original.")
        if recovered and any(r["field"] == f.get("field") for r in recovered):
            notes.append("Value recovered by fuzzy label search (label was misread by OCR).")
        f["investigation"] = notes
        f["needs_human_review"] = f["confidence"] < review_th

    return {"fields": fields, "findings": findings, "recovered_fields": len(recovered),
            "investigation_notes": crop_notes}


def run(state: dict) -> dict:
    return investigate(state)
