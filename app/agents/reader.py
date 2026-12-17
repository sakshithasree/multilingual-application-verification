"""Agent 1 - Document Reading Agent.

For each uploaded file (any format, see app/ingest.py):
  * pages -> words with boxes (text layer or preprocessing + OCR, photos flattened,
    rotated pages fixed, quality measured)
  * each page is classified; a PDF holding several documents is SPLIT into documents
  * document type: known titles -> heading words -> fields present -> vision model
  * language: title language -> statistical detection -> field-label votes
"""
from __future__ import annotations

import uuid
from collections import Counter
from pathlib import Path

from langdetect import DetectorFactory, detect_langs

from .. import layout, semantic
from ..config import languages, scheme
from ..ingest import load_pages
from ..ocr import group_into_lines
from ..text import norm

DetectorFactory.seed = 0


def _title_index():
    idx = []
    for lang, cfg in languages().items():
        for dt, titles in cfg["doc_titles"].items():
            for t in titles:
                idx.append((norm(t), dt, lang))
    return sorted(idx, key=lambda x: -len(x[0]))


def _heading_text(page: dict, frac: float = 0.4) -> str:
    """Text of the top of the page (or at least its first 6 lines, for short pages)."""
    lim = page["height"] * frac
    return " ".join(l["text"] for i, l in enumerate(page["lines"]) if l["bbox"][1] <= lim or i < 6)


def classify_page(page: dict) -> tuple[str, float, str | None, str]:
    """(doc_type, confidence, title_language, method)"""
    head = " " + norm(_heading_text(page)) + " "
    for t, dt, lang in _title_index():
        if f" {t} " in head:
            return dt, 0.95, lang, "title"
    # heading words, weighted by text size: the title is printed bigger than field lines
    lim = page["height"] * 0.3
    head_lines = [l for i, l in enumerate(page["lines"]) if l["bbox"][1] <= lim or i < 6]
    hs = sorted(l["bbox"][3] - l["bbox"][1] for l in page["lines"]) or [1]
    med = hs[len(hs) // 2] or 1
    scores: dict[str, float] = {}
    for l in head_lines:
        w = min(((l["bbox"][3] - l["bbox"][1]) / med) ** 2, 6.0)
        for dt, n in semantic.doc_type_scores(l["text"]).items():
            scores[dt] = scores.get(dt, 0) + n * w
    top = sorted(scores.items(), key=lambda x: -x[1])
    if top and top[0][1] > 0 and (len(top) == 1 or top[0][1] > 1.3 * top[1][1]):
        return top[0][0], 0.8, None, "heading_words"
    # which fields are printed on the page?
    present = set()
    for seg in page.get("segments", []):
        m = semantic.label_match(seg["text"].split(":")[0])
        if m and m[1] >= 0.8:
            present.add(m[0])
    sig = None
    if "annual_income" in present:
        sig = "income_certificate"
    elif "percentage" in present:
        sig = "academic_record"
    elif "course" in present:
        sig = "bonafide_certificate"
    elif "id_number" in present and "institution" not in present:
        sig = "identity_proof"
    if sig:
        return sig, 0.6, None, "field_signature"
    return "unknown", 0.0, None, "none"


def detect_language(text_lines: list[str], title_lang: str | None) -> tuple[str | None, float]:
    if title_lang:
        return title_lang, 0.95
    text = " ".join(text_lines)
    try:
        best = detect_langs(text)[0]
        if best.prob >= 0.8 and best.lang in languages():
            return best.lang, round(best.prob, 2)
    except Exception:  # noqa: BLE001
        best = None
    votes = Counter()
    full = " " + norm(text) + " "
    for lang, cfg in languages().items():
        for labels in cfg["fields"].values():
            for lab in labels:
                if f" {norm(lab)} " in full:
                    votes[lang] += len(norm(lab).split())
    if votes:
        lang, top = votes.most_common(1)[0]
        return lang, round(top / sum(votes.values()), 2)
    return (best.lang, round(best.prob, 2)) if best else (None, 0.0)


def _make_doc(path: Path, pages: list[dict], split: bool) -> dict:
    p0 = pages[0]
    dt, conf, title_lang, method = p0["_cls"]
    if dt == "unknown":  # a later page may carry the title
        for p in pages[1:]:
            if p["_cls"][0] != "unknown":
                dt, conf, title_lang, method = p["_cls"]
                break
    lang, lang_conf = detect_language([l["text"] for p in pages for l in p["lines"]], title_lang)
    name = path.name if not split else f"{path.name} (p.{pages[0]['page']}-{pages[-1]['page']})"
    for p in pages:
        p.pop("_cls", None)
    return {"doc_id": uuid.uuid4().hex[:12], "filename": name, "source_file": path.name, "path": str(path),
            "first_page": pages[0]["page"], "pages": pages, "doc_type": dt, "doc_type_confidence": conf,
            "doc_type_method": method, "language": lang, "language_confidence": lang_conf,
            "source": pages[0]["source"],
            "quality_warnings": sorted({w for p in pages for w in (p.get("quality") or {}).get("warnings", [])})}


def read_file(path: Path, work_root: Path) -> list[dict]:
    work = work_root / uuid.uuid4().hex[:12]
    work.mkdir(parents=True, exist_ok=True)
    pages = load_pages(path, work)
    for p in pages:
        p["lines"] = group_into_lines([dict(w) for w in p["words"]])
        p["segments"] = layout.build_segments(p["words"])
        p["_cls"] = classify_page(p)
    # split a multi-document file where a page clearly starts another document type
    groups: list[list[dict]] = [[pages[0]]] if pages else []
    for p in pages[1:]:
        cur_type = next((q["_cls"][0] for q in groups[-1] if q["_cls"][0] != "unknown"), "unknown")
        t, c = p["_cls"][0], p["_cls"][1]
        if t != "unknown" and c >= 0.8 and cur_type != "unknown" and t != cur_type:
            groups.append([p])
        else:
            groups[-1].append(p)
    split = len(groups) > 1
    docs = [_make_doc(path, g, split) for g in groups]
    # move the page images into each document's own folder (doc_id) for the API
    for d in docs:
        dest = work_root / d["doc_id"]
        dest.mkdir(parents=True, exist_ok=True)
        for p in d["pages"]:
            src = Path(p["image"])
            new = dest / f"page{p['page']}.png"
            if src.exists():
                src.replace(new)
            p["image"] = str(new)
    return docs


def run(state: dict) -> dict:
    work_root = Path(state["work_dir"])
    docs, errors = [], []
    for f in state["files"]:
        try:
            docs.extend(read_file(Path(f), work_root))
        except Exception as e:  # noqa: BLE001
            errors.append({"file": Path(f).name, "error": str(e)})
    return {"documents": docs, "read_errors": errors}


# kept for the evaluation scripts
def classify(doc: dict) -> dict:
    for p in doc["pages"]:
        p.setdefault("height", max((l["bbox"][3] for l in p["lines"]), default=1000))
        p.setdefault("segments", [])
    dt, conf, title_lang, _ = classify_page(doc["pages"][0])
    lang, lc = detect_language([l["text"] for p in doc["pages"] for l in p["lines"]], title_lang)
    doc.update(doc_type=dt, doc_type_confidence=conf, language=lang, language_confidence=lc,
               source=doc["pages"][0].get("source", ""))
    return doc
