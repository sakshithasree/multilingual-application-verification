"""Evaluate the app's OCR and label->value extraction on REAL forms (XFUND).

XFUND: human-annotated real forms in 7 languages (CC BY-NC-SA 4.0).
https://github.com/doc-analysis/XFUND

    python -m eval.xfund_eval --download --langs fr de es        # first time (~190 MB)
    python -m eval.xfund_eval --langs fr de es --workers 2

What is measured, per language:
  1. OCR character error rate (CER) per annotated text block,
     WITHOUT and WITH the app's preprocessing (shows what preprocessing adds).
  2. Word-level precision / recall / F1 of the OCR text vs the human transcription.
  3. Label->value pairing on real layouts: for every question with exactly one
     linked answer, find the question text in the OCR lines and take the value the
     same way the app's extractor does (rest of the line, else the next line).
     strict  = predicted value matches the answer (similarity >= 80)
     lenient = predicted value contains the answer (partial similarity >= 85)
  4. Language identification accuracy.
XFUND forms are general business forms, not scholarship certificates, so this
measures the engine on real layouts, not the scheme-specific field labels.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from app import layout
from app.agents.reader import classify
from app.ocr import _ocr_tesseract, group_into_lines, preprocess
from app.text import norm

URL = "https://github.com/doc-analysis/XFUND/releases/download/v1.0/{lang}.{split}.{ext}"


def download(root: Path, langs, split="val"):
    import zipfile
    for lang in langs:
        d = root / lang
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("json", "zip"):
            dest = root / f"{lang}.{split}.{ext}"
            if not dest.exists():
                print("downloading", dest.name)
                urllib.request.urlretrieve(URL.format(lang=lang, split=split, ext=ext), dest)
        with zipfile.ZipFile(root / f"{lang}.{split}.zip") as z:
            z.extractall(d)


# ---------------------------------------------------------------- helpers
def _words_in_box(words, box, pad=6):
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    inside = [w for w in words
              if x0 <= (w["bbox"][0] + w["bbox"][2]) / 2 <= x1 and y0 <= (w["bbox"][1] + w["bbox"][3]) / 2 <= y1]
    inside.sort(key=lambda w: (round(((w["bbox"][1] + w["bbox"][3]) / 2) / 25), w["bbox"][0]))
    return " ".join(w["text"] for w in inside)


def _cer(gt: str, pred: str) -> float:
    g, p = norm(gt), norm(pred)
    if not g:
        return 0.0
    return min(Levenshtein.distance(g, p) / len(g), 1.0)


def _unrotate(words, angle, shape):
    """Map word boxes from the deskewed image back to original coordinates."""
    if abs(angle) <= 0.2:
        return words
    h, w = shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    inv = cv2.invertAffineTransform(m)
    out = []
    for wd in words:
        x0, y0, x1, y1 = wd["bbox"]
        pts = np.array([[x0, y0, 1], [x1, y1, 1]], dtype=np.float32) @ inv.T
        out.append({**wd, "bbox": [float(pts[:, 0].min()), float(pts[:, 1].min()),
                                   float(pts[:, 0].max()), float(pts[:, 1].max())]})
    return out


def _pair_value(lines, question: str) -> str | None:
    """App-style pairing: find the label in a line; value = rest of line, else next line."""
    q = question.strip().rstrip(":：").strip()
    if len(norm(q)) < 3:
        return None, None, False
    best, best_i, best_end = 0, -1, 0
    for i, l in enumerate(lines):
        if len(l["text"]) < 0.7 * len(q):
            continue
        al = fuzz.partial_ratio_alignment(q.lower(), l["text"].lower())
        if al and al.score > best:
            best, best_i, best_end = al.score, i, al.dest_end
    if best < 80:
        return None, None, False
    rest = lines[best_i]["text"][best_end:].strip(" :：-–_.")
    if rest:
        return rest, lines[best_i]["bbox"], True
    return ((lines[best_i + 1]["text"], lines[best_i + 1]["bbox"], False) if best_i + 1 < len(lines)
            else ("", None, False))


def _pair_geometric(segs, question: str) -> str | None:
    """Layout-engine pairing: find the label segment, then inline / right / below value."""
    q = question.strip().rstrip(":：").strip()
    if len(norm(q)) < 3:
        return None, None
    best, best_seg, best_end = 0, None, 0
    for sg in segs:
        if len(sg["text"]) < 0.7 * len(q):
            continue
        al = fuzz.partial_ratio_alignment(q.lower(), sg["text"].lower())
        if al and al.score > best:
            best, best_seg, best_end = al.score, sg, al.dest_end
    if best < 80:
        return None, None
    rest = best_seg["text"][best_end:].strip(" :：-–_.")
    if len(rest) >= 2:
        return rest, best_seg["bbox"]
    for _, _, cand in layout.value_candidates(best_seg, segs, lambda x: x["text"].rstrip().endswith((":", "："))):
        t = cand["text"].strip(" :：-–_.")
        if t:
            return t, cand["bbox"]
    return "", None


# ---------------------------------------------------------------- one form
def eval_form(args):
    img_path, doc, lang = args
    img = cv2.imread(str(img_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ents = [e for e in doc["document"] if norm(e["text"])]

    raw_words = _ocr_tesseract(gray)
    pre_img, steps = preprocess(img)
    pre_words = _unrotate(_ocr_tesseract(pre_img), steps["deskew_degrees"], pre_img.shape)
    lines = group_into_lines([dict(w) for w in pre_words])
    segs = layout.build_segments([dict(w) for w in pre_words])

    cer_raw = [_cer(e["text"], _words_in_box(raw_words, e["box"])) for e in ents]
    cer_pre = [_cer(e["text"], _words_in_box(pre_words, e["box"])) for e in ents]

    gt_bag = Counter(t for e in ents for t in norm(e["text"]).split())
    oc_bag = Counter(t for w in pre_words for t in norm(w["text"]).split())
    overlap = sum((gt_bag & oc_bag).values())

    by_id = {e["id"]: e for e in doc["document"]}
    pairs = []
    for q in doc["document"]:
        if q["label"] != "question":
            continue
        links = [b for a, b in q["linking"] if a == q["id"] and b in by_id and by_id[b]["label"] == "answer"]
        if len(links) != 1:
            continue
        a = by_id[links[0]]
        if len(norm(a["text"])) < 2 or a["text"].strip().startswith(("○", "□", "☐", "■")):
            continue
        qc = (q["box"][1] + q["box"][3]) / 2
        same_line = a["box"][1] <= qc <= a["box"][3] or q["box"][1] <= (a["box"][1] + a["box"][3]) / 2 <= q["box"][3]
        ac = ((a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2)

        def located(box):
            return bool(box) and box[0] - 8 <= ac[0] <= box[2] + 8 and box[1] - 8 <= ac[1] <= box[3] + 8

        def score(res):
            pred, box = res[0], res[1]
            pred = pred or ""
            strict = fuzz.ratio(norm(pred), norm(a["text"])) >= 80
            lenient = strict or (fuzz.partial_ratio(norm(a["text"]), norm(pred)) >= 85 and len(pred) > 0)
            return strict, lenient, located(box)
        r1, r2 = _pair_value(lines, q["text"]), _pair_geometric(segs, q["text"])
        s1, l1, p1 = score(r1)
        s2, l2, p2 = score(r2)
        # combined, like the app's referee: the label's own line continues -> use it, else geometric
        s3, l3, p3 = score(r1 if (r1[0] and r1[2]) else r2)
        pairs.append({"same_line": bool(same_line), "strict": s1, "lenient": l1, "pos": p1,
                      "geo_strict": s2, "geo_lenient": l2, "geo_pos": p2,
                      "comb_strict": s3, "comb_lenient": l3, "comb_pos": p3})

    d = classify({"doc_id": "x", "filename": img_path.name,
                  "pages": [{"page": 1, "lines": lines, "source": "ocr"}]})
    return {"lang": lang, "file": img_path.name, "cer_raw": cer_raw, "cer_pre": cer_pre,
            "words_gt": sum(gt_bag.values()), "words_ocr": sum(oc_bag.values()), "words_overlap": overlap,
            "pairs": pairs, "lang_pred": d["language"]}


# ---------------------------------------------------------------- report
def summarise(rows):
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["lang"]].append(r)
        groups["ALL"].append(r)
    for g, rs in groups.items():
        raw = [c for r in rs for c in r["cer_raw"]]
        pre = [c for r in rs for c in r["cer_pre"]]
        gt, oc, ov = (sum(r[k] for r in rs) for k in ("words_gt", "words_ocr", "words_overlap"))
        p, rc = ov / max(oc, 1), ov / max(gt, 1)
        prs = [p_ for r in rs for p_ in r["pairs"]]
        same = [x for x in prs if x["same_line"]]
        other = [x for x in prs if not x["same_line"]]
        acc = lambda xs, k: round(sum(x[k] for x in xs) / len(xs), 3) if xs else None  # noqa: E731
        out[g] = {
            "forms": len(rs), "text_blocks": len(raw),
            "cer_without_preprocessing": round(float(np.mean(raw)), 3),
            "cer_with_preprocessing": round(float(np.mean(pre)), 3),
            "word_precision": round(p, 3), "word_recall": round(rc, 3),
            "word_f1": round(2 * p * rc / (p + rc), 3) if p + rc else 0,
            "kv_pairs": len(prs), "kv_strict": acc(prs, "strict"), "kv_lenient": acc(prs, "lenient"),
            "kv_same_line_pairs": len(same), "kv_same_line_lenient": acc(same, "lenient"),
            "kv_other_layout_pairs": len(other), "kv_other_layout_lenient": acc(other, "lenient"),
            "geo_strict": acc(prs, "geo_strict"), "geo_lenient": acc(prs, "geo_lenient"),
            "geo_same_line_lenient": acc(same, "geo_lenient"), "geo_other_layout_lenient": acc(other, "geo_lenient"),
            "located_text_order": acc(prs, "pos"), "located_geometric": acc(prs, "geo_pos"),
            "comb_strict": acc(prs, "comb_strict"), "comb_lenient": acc(prs, "comb_lenient"),
            "located_combined": acc(prs, "comb_pos"),
            "located_text_order_other_layout": acc(other, "pos"), "located_geometric_other_layout": acc(other, "geo_pos"),
            "language_id_accuracy": round(sum(r["lang_pred"] == r["lang"] for r in rs) / len(rs), 3)
            if g != "ALL" else round(sum(r["lang_pred"] == r["lang"] for r in rs) / len(rs), 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xfund-dir", default="data/xfund")
    ap.add_argument("--langs", nargs="+", default=["fr", "de", "es"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0, help="forms per language (0 = all)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="eval/results_xfund.json")
    a = ap.parse_args()
    root = Path(a.xfund_dir)
    if a.download:
        download(root, a.langs, a.split)

    jobs = []
    for lang in a.langs:
        data = json.loads((root / f"{lang}.{a.split}.json").read_text(encoding="utf-8"))
        docs = data["documents"][: a.limit or None]
        jobs += [(root / lang / d["img"]["fname"], d, lang) for d in docs]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(eval_form, jobs))
    res = summarise(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))

    print(f"\nXFUND real forms: {len(rows)} in {time.time() - t:.0f}s\n")
    keys = ["forms", "cer_without_preprocessing", "cer_with_preprocessing", "word_f1", "kv_pairs",
            "kv_strict", "kv_lenient", "kv_same_line_lenient", "kv_other_layout_lenient",
            "geo_strict", "geo_lenient", "geo_same_line_lenient", "geo_other_layout_lenient",
            "located_text_order", "located_geometric", "located_text_order_other_layout",
            "located_geometric_other_layout", "comb_strict", "comb_lenient", "located_combined",
            "language_id_accuracy"]
    cols = [g for g in a.langs if g in res] + ["ALL"]
    print(f"{'metric':28}" + "".join(f"{c:>9}" for c in cols))
    for k in keys:
        print(f"{k:28}" + "".join(f"{str(res[c][k]):>9}" for c in cols))
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
