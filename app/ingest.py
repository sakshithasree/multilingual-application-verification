"""Stage 0 - accept any input format and turn it into clean pages.

Supported: PDF (digital or scanned, multi-page), JPG/PNG/BMP/WEBP, multi-page TIFF,
HEIC/HEIF phone photos (if `pillow-heif` is installed), DOCX (if `python-docx` is
installed).

For every image page:
  * downscale very large images (speed, no accuracy loss for OCR)
  * flatten phone photos (find the paper's four corners, perspective-warp)
  * fix page orientation (0/90/180/270) with Tesseract OSD when available
  * measure quality (blur, brightness, contrast) and warn the reviewer
  * preprocess + OCR -> words with boxes
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz

from .ocr import _ocr_paddle, _ocr_tesseract, available_engine, preprocess, tesseract_cmd

log = logging.getLogger(__name__)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif"}
SUPPORTED = IMAGE_EXT | {".pdf", ".docx"}
MAX_SIDE = 2600


# ---------------------------------------------------------------- loading
def _pil_to_bgr(im) -> np.ndarray:
    im = im.convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def load_images(path: Path) -> list[np.ndarray]:
    ext = path.suffix.lower()
    if ext in (".heic", ".heif"):
        try:
            import pillow_heif  # type: ignore
            pillow_heif.register_heif_opener()
        except ImportError as e:
            raise ValueError("HEIC photos need: pip install pillow-heif") from e
    if ext in (".tif", ".tiff", ".heic", ".heif", ".webp"):
        from PIL import Image, ImageSequence
        with Image.open(path) as im:
            return [_pil_to_bgr(f.copy()) for f in ImageSequence.Iterator(im)]
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        with Image.open(path) as im:
            img = _pil_to_bgr(im)
    return [img]


# ---------------------------------------------------------------- image fixes
def limit_size(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def flatten_photo(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """If the image is a photo of a sheet of paper, warp the sheet flat."""
    h, w = img.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
    scale = min(scale, 1.0)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        a = cv2.contourArea(approx)
        if len(approx) == 4 and 0.25 * area < a < 0.95 * area and cv2.isContourConvex(approx):
            src = _order(approx.reshape(4, 2).astype(np.float32) / scale)
            wid = int(max(np.linalg.norm(src[2] - src[3]), np.linalg.norm(src[1] - src[0])))
            hei = int(max(np.linalg.norm(src[1] - src[2]), np.linalg.norm(src[0] - src[3])))
            if wid < 200 or hei < 200:
                continue
            dst = np.array([[0, 0], [wid - 1, 0], [wid - 1, hei - 1], [0, hei - 1]], dtype=np.float32)
            return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (wid, hei)), True
    return img, False


def fix_orientation(img: np.ndarray) -> tuple[np.ndarray, int]:
    """Rotate pages that are sideways/upside down (Tesseract OSD)."""
    cmd = tesseract_cmd()
    if not cmd:
        return img, 0
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = cmd
        osd = pytesseract.image_to_osd(img, output_type=pytesseract.Output.DICT, config="--psm 0")
        rot, conf = int(osd.get("rotate", 0)), float(osd.get("orientation_conf", 0))
    except Exception:  # noqa: BLE001  (blank pages, too little text, no osd data)
        return img, 0
    if rot == 0 or conf < 1.5:
        return img, 0
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, codes[rot]), rot


def quality(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (1000, int(1000 * gray.shape[0] / gray.shape[1])))
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    p2, p50, p98 = np.percentile(gray, [0.3, 50, 98])
    bright, contrast = float(p50), float(p98 - p2)   # ink-to-paper range, robust for mostly-white pages
    warnings = []
    if sharp < 40:
        warnings.append("blurry")
    if bright < 90:
        warnings.append("too dark")
    if contrast < 60:
        warnings.append("low contrast")
    return {"sharpness": round(sharp, 1), "brightness": round(bright, 1), "contrast": round(contrast, 1),
            "warnings": warnings}


# ---------------------------------------------------------------- OCR of one image page
def _score(words) -> float:
    """How 'readable' an OCR result is: confident words with real letters."""
    return sum(w["conf"] for w in words if w["conf"] > 0.6 and sum(ch.isalpha() for ch in w["text"]) >= 3)


def _poor(words) -> bool:
    good = [w for w in words if w["conf"] > 0.6 and sum(ch.isalpha() for ch in w["text"]) >= 3]
    return len(good) < 12

def ocr_image_page(img: np.ndarray, page_no: int, img_path: Path) -> dict:
    img = limit_size(img)
    img, flattened = flatten_photo(img)
    if max(img.shape[:2]) < 1900:  # small photos/scans: enlarge so OCR sees bigger letters
        f = 2200 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    img, rotated = fix_orientation(img)
    q = quality(img)
    gray, steps = preprocess(img)
    cv2.imwrite(str(img_path), gray)
    engine = available_engine()
    words = []
    if engine == "paddle":
        try:
            words = _ocr_paddle(gray, "latin")
        except Exception as e:  # noqa: BLE001
            log.warning("PaddleOCR failed (%s); using Tesseract", e)
            engine = "tesseract"
    if engine != "paddle":
        words = _ocr_tesseract(gray)
        engine = "tesseract"
        if rotated == 0 and _poor(words):  # OSD gave no answer: try the other orientations
            best = (_score(words), 0, gray, words)
            codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
            for deg, code in codes.items():
                g2 = cv2.rotate(gray, code)
                w2 = _ocr_tesseract(g2)
                if _score(w2) > best[0]:
                    best = (_score(w2), deg, g2, w2)
            if best[1]:
                _, rotated, gray, words = best
                cv2.imwrite(str(img_path), gray)
    steps.update({"photo_flattened": flattened, "rotated_degrees": rotated})
    return {"page": page_no, "width": gray.shape[1], "height": gray.shape[0], "words": words,
            "source": f"ocr:{engine}", "preprocessing": steps, "quality": q, "image": str(img_path)}


# ---------------------------------------------------------------- per format
def _pdf_pages(path: Path, work: Path) -> list[dict]:
    pages = []
    for i, page in enumerate(fitz.open(path), 1):
        words = page.get_text("words")
        img_path = work / f"page{i}.png"
        if sum(len(w[4]) for w in words) >= 20:
            page.get_pixmap(dpi=110).save(img_path)
            pages.append({"page": i, "width": page.rect.width, "height": page.rect.height,
                          "words": [{"text": w[4], "bbox": list(w[:4]), "conf": 1.0} for w in words],
                          "source": "text_layer", "image": str(img_path), "quality": {"warnings": []}})
        else:
            pix = page.get_pixmap(dpi=200)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
            pages.append(ocr_image_page(img, i, img_path))
    return pages


def _docx_pages(path: Path, work: Path) -> list[dict]:
    """DOCX has no picture of the page; lay its paragraphs and table cells out on a
    virtual page (rows top to bottom, table cells as columns) so layout logic still works."""
    try:
        import docx  # type: ignore
    except ImportError as e:
        raise ValueError("DOCX files need: pip install python-docx") from e
    d = docx.Document(str(path))
    words, y = [], 40.0

    def add_row(cells):
        nonlocal y
        x = 40.0
        for c in cells:
            text = " ".join(c.split())
            if text:
                for tok in text.split():
                    w = 7.0 * len(tok)
                    words.append({"text": tok, "bbox": [x, y, x + w, y + 14], "conf": 1.0})
                    x += w + 5
            x = max(x + 60, 40 + 260 * (cells.index(c) + 1))
        y += 24

    body = d.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            add_row(["".join(t.text or "" for t in child.iter() if t.tag.endswith("}t"))])
        elif tag == "tbl":
            for tr in child.iter():
                if tr.tag.endswith("}tr"):
                    cells = ["".join(t.text or "" for t in tc.iter() if t.tag.endswith("}t"))
                             for tc in tr if tc.tag.endswith("}tc")]
                    add_row(cells)
    img = np.full((int(y + 40), 1200), 255, np.uint8)
    for w in words:
        x0, y0 = int(w["bbox"][0]), int(w["bbox"][3])
        cv2.putText(img, w["text"], (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1, cv2.LINE_AA)
    img_path = work / "page1.png"
    cv2.imwrite(str(img_path), img)
    return [{"page": 1, "width": 1200, "height": img.shape[0], "words": words, "source": "docx",
             "image": str(img_path), "quality": {"warnings": []}}]


def load_pages(path: Path, work: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {path.name}")
    if ext == ".pdf":
        return _pdf_pages(path, work)
    if ext == ".docx":
        return _docx_pages(path, work)
    imgs = load_images(path)
    return [ocr_image_page(img, i, work / f"page{i}.png") for i, img in enumerate(imgs, 1)]
