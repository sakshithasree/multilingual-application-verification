"""Image preprocessing and OCR (PaddleOCR primary, Tesseract fallback).

Every engine returns words/boxes; `group_into_lines` turns them into reading-order
lines with a bounding box and confidence, so downstream agents never depend on
which engine ran.
"""
from __future__ import annotations

import logging
import os
import shutil
from functools import lru_cache

import cv2
import numpy as np

from .config import languages, settings

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- preprocessing
def _estimate_skew(gray: np.ndarray) -> float:
    """Projection-profile deskew: the angle whose row sums vary the most."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    best, best_score = 0.0, -1.0
    for angle in np.arange(-5, 5.01, 0.25):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rot = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best, best_score = float(angle), score
    return best


def preprocess(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Grayscale -> non-local-means denoise -> deskew -> Otsu binarisation.

    Chosen by experiment on noisy synthetic scans (see README): NLM + binarisation
    recovered more labelled fields than median blur + CLAHE, at ~2x the time.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    gray = cv2.fastNlMeansDenoising(gray, None, h=20, templateWindowSize=7, searchWindowSize=15)
    angle = _estimate_skew(gray)
    if abs(angle) > 0.2:
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw, {"deskew_degrees": round(angle, 2), "denoise": "non_local_means", "binarisation": "otsu"}


# ---------------------------------------------------------------- line grouping
def group_rows(items: list[dict]) -> list[list[dict]]:
    """Cluster word boxes into visual rows (same baseline), each sorted left to right."""
    items = [i for i in items if i["text"].strip()]
    if not items:
        return []
    heights = sorted(i["bbox"][3] - i["bbox"][1] for i in items)
    tol = max(heights[len(heights) // 2] * 0.55, 1.0)
    items = sorted(items, key=lambda i: (i["bbox"][1] + i["bbox"][3]) / 2)
    rows: list[list[dict]] = []
    for it in items:
        yc = (it["bbox"][1] + it["bbox"][3]) / 2
        if rows:
            row = rows[-1]
            ryc = sum((r["bbox"][1] + r["bbox"][3]) / 2 for r in row) / len(row)
            if abs(yc - ryc) <= tol:
                row.append(it)
                continue
        rows.append([it])
    for row in rows:
        row.sort(key=lambda i: i["bbox"][0])
    return rows


def merge_items(row: list[dict]) -> dict:
    return {
        "text": " ".join(r["text"].strip() for r in row),
        "bbox": [min(r["bbox"][0] for r in row), min(r["bbox"][1] for r in row),
                 max(r["bbox"][2] for r in row), max(r["bbox"][3] for r in row)],
        "conf": round(float(np.mean([r["conf"] for r in row])), 3),
    }


def group_into_lines(items: list[dict]) -> list[dict]:
    """items: {text, bbox:[x0,y0,x1,y1], conf}. Words on the same row -> one line."""
    return [merge_items(r) for r in group_rows(items)]


# ---------------------------------------------------------------- engines
@lru_cache
def _paddle(lang: str):
    from paddleocr import PaddleOCR  # type: ignore
    try:
        return PaddleOCR(lang=lang, use_textline_orientation=True, use_doc_orientation_classify=True)
    except TypeError:  # PaddleOCR 2.x
        return PaddleOCR(lang=lang, use_angle_cls=True, show_log=False)


def _ocr_paddle(gray: np.ndarray, lang: str) -> list[dict]:
    ocr = _paddle(lang)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    items = []
    if hasattr(ocr, "predict"):  # 3.x
        for res in ocr.predict(bgr):
            r = res.json["res"] if hasattr(res, "json") and "res" in res.json else res
            for text, score, poly in zip(r["rec_texts"], r["rec_scores"], r["rec_polys"]):
                p = np.asarray(poly)
                items.append({"text": text, "conf": float(score),
                              "bbox": [float(p[:, 0].min()), float(p[:, 1].min()),
                                       float(p[:, 0].max()), float(p[:, 1].max())]})
    else:  # 2.x
        for poly, (text, score) in (ocr.ocr(bgr, cls=True)[0] or []):
            p = np.asarray(poly)
            items.append({"text": text, "conf": float(score),
                          "bbox": [float(p[:, 0].min()), float(p[:, 1].min()),
                                   float(p[:, 0].max()), float(p[:, 1].max())]})
    return items


WINDOWS_TESSERACT = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                     r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]


@lru_cache
def tesseract_cmd() -> str | None:
    """Find the Tesseract program: TESSERACT_CMD env var, PATH, or the usual Windows folders."""
    for c in [os.getenv("TESSERACT_CMD"), shutil.which("tesseract"), *WINDOWS_TESSERACT]:
        if c and os.path.exists(c):
            return c
    return None


def _ocr_tesseract(gray: np.ndarray) -> list[dict]:
    import pytesseract
    cmd = tesseract_cmd()
    if not cmd:
        raise RuntimeError("Tesseract OCR is not installed, so images/scans cannot be read. "
                           "Install it (see START_HERE.txt) or upload PDFs.")
    pytesseract.pytesseract.tesseract_cmd = cmd
    wanted = [c["tesseract"] for c in languages().values()]
    try:
        installed = set(pytesseract.get_languages(config=""))
        wanted = [w for w in wanted if w in installed] or ["eng"]
    except Exception:  # noqa: BLE001
        pass
    d = pytesseract.image_to_data(gray, lang="+".join(wanted), config="--psm 4",
                                  output_type=pytesseract.Output.DICT)
    items = []
    for i, text in enumerate(d["text"]):
        conf = float(d["conf"][i])
        if text.strip() and conf >= 0:
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            items.append({"text": text, "conf": conf / 100.0, "bbox": [x, y, x + w, y + h]})
    return items


def available_engine() -> str:
    if settings.ocr_engine in ("paddle", "tesseract"):
        return settings.ocr_engine
    try:
        import paddleocr  # noqa: F401
        return "paddle"
    except ImportError:
        return "tesseract" if tesseract_cmd() else "none (PDFs only)"


def ocr_lines(gray: np.ndarray, paddle_lang: str = "latin") -> tuple[list[dict], str]:
    engine = available_engine()
    if engine == "paddle":
        try:
            return group_into_lines(_ocr_paddle(gray, paddle_lang)), "paddle"
        except Exception as e:  # noqa: BLE001
            log.warning("PaddleOCR failed (%s); falling back to Tesseract", e)
    return group_into_lines(_ocr_tesseract(gray)), "tesseract"
