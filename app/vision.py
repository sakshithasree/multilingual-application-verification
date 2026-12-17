"""Extractor C - a multimodal LLM reads the document (page images + numbered OCR lines).

Two levels in ONE call:
  * dynamic  - "facts": every meaningful piece of information on the document, whatever it
               is (names, relations, addresses, amounts, dates, numbers, qualifications ...)
  * targeted - "fields": the specific fields the verification rules need
Every value must cite the OCR line ids it came from; the system then checks that the
value really is printed on those lines (grounding) and never accepts invented values.
Recommended models: Gemini (cloud), Qwen3-VL via Ollama (local, private), GPT-4-class
multimodal models (cloud).

Configure with environment variables (or .env):
  VISION_PROVIDER = gemini | openai | anthropic        (empty = off)
  VISION_MODEL    = model name
                    gemini default:    gemini-flash-latest
                    anthropic default: claude-sonnet-5-5
                    openai: e.g. gpt-4o-mini, or with Ollama  qwen3-vl:4b / qwen3-vl:8b
  VISION_API_KEY  = API key (not needed for a local Ollama server)
  VISION_BASE_URL = for "openai": any OpenAI-compatible server,
                    e.g. http://localhost:11434/v1 (Ollama), http://localhost:8000/v1 (vLLM)
  VISION_MODE     = always (default: the LLM reads every document; offline extractors cross-check)
                    fallback (only when the offline extractors miss or disagree) | off
Privacy: with gemini / anthropic / openai cloud, page images leave the computer.
For real applicant data prefer a local model (Ollama + qwen2.5vl).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re

import cv2
import httpx
import numpy as np

log = logging.getLogger(__name__)

FIELD_HINTS = {
    "name": "full name of the applicant / student / card holder",
    "father_name": "father's or parent's / guardian's full name",
    "dob": "date of birth",
    "id_number": "identity document number",
    "annual_income": "annual (family) income amount",
    "issue_date": "date the document was issued",
    "valid_until": "expiry / valid-until date",
    "institution": "school, college or university name",
    "course": "course, class or programme",
    "academic_year": "academic year or session",
    "percentage": "overall percentage / average mark",
    "address": "residential address of the person",
}
DEFAULT_MODEL = {"gemini": "gemini-flash-latest", "anthropic": "claude-sonnet-5-5", "openai": ""}


def provider() -> str:
    return os.getenv("VISION_PROVIDER", "").strip().lower()


def model() -> str:
    return os.getenv("VISION_MODEL", "") or DEFAULT_MODEL.get(provider(), "")


def mode() -> str:
    return os.getenv("VISION_MODE", "always").strip().lower() if available() else "off"


def available() -> bool:
    return provider() in ("gemini", "openai", "anthropic") and bool(model())


def _jpeg_b64(img: np.ndarray, max_side: int = 1600) -> str:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode()


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else {}


def _call(prompt: str, images: list[np.ndarray], timeout: float = 180) -> dict:
    key = os.getenv("VISION_API_KEY", "")
    b64s = [_jpeg_b64(i) for i in images]
    p = provider()
    if p == "gemini":
        parts = [{"text": prompt}] + [{"inline_data": {"mime_type": "image/jpeg", "data": b}} for b in b64s]
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model()}:generateContent",
                       params={"key": key}, timeout=timeout,
                       json={"contents": [{"parts": parts}],
                             "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
        r.raise_for_status()
        return _parse_json(r.json()["candidates"][0]["content"]["parts"][0]["text"])
    if p == "anthropic":
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}} for b in b64s]
        content.append({"type": "text", "text": prompt + "\nRespond with the JSON object only."})
        r = httpx.post("https://api.anthropic.com/v1/messages", timeout=timeout,
                       headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                       json={"model": model(), "max_tokens": 2000, "temperature": 0,
                             "messages": [{"role": "user", "content": content}]})
        r.raise_for_status()
        return _parse_json(r.json()["content"][0]["text"])
    # OpenAI-compatible (OpenAI, Ollama, vLLM, LM Studio, Together, Groq ...)
    base = os.getenv("VISION_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in b64s]
    body = {"model": model(), "temperature": 0, "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_object"}}
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = httpx.post(f"{base}/chat/completions", json=body, headers=headers, timeout=timeout)
    if r.status_code == 400:  # some servers reject response_format
        body.pop("response_format")
        r = httpx.post(f"{base}/chat/completions", json=body, headers=headers, timeout=timeout)
    r.raise_for_status()
    return _parse_json(r.json()["choices"][0]["message"]["content"])


def read_document(images: list[np.ndarray], fields: list[str], doc_types: list[str],
                  examples: list[dict] | None = None, ocr_lines: list[str] | None = None) -> dict:
    """Returns {"document_type", "document_title", "language", "facts": [...], "fields": {...}}
    or {"error": ...}. ocr_lines: ["L1: text", "L2: text", ...]."""
    if not available():
        return {}
    spec = {f: FIELD_HINTS.get(f, f) for f in fields}
    ex = ""
    if examples:
        ex = "\nLabel wordings confirmed by human reviewers (label -> field):\n" + "\n".join(
            f'- "{e["label"]}" -> {e["field"]}' for e in examples if e.get("label"))
    ocr = "\n".join(ocr_lines or [])[:14000]
    prompt = (
        "You are a document-understanding engine. You get the page image(s) of ONE document and its OCR "
        "text as numbered lines (L1, L2, ...). The document can be in ANY language and ANY layout: forms, "
        "tables, paragraphs/letters, certificates, ID cards, mark sheets, handwriting.\n\n"
        "Return ONE JSON object:\n"
        "{\n"
        f'  "document_type": one of {doc_types + ["unknown"]},\n'
        '  "document_title": the title printed on the document (or a 3-6 word description),\n'
        '  "language": ISO 639-1 code,\n'
        '  "facts": [   // DYNAMIC: every meaningful piece of information on the document\n'
        '     {"key": short snake_case English name, e.g. person_name, father_name, mother_name, address, '
        'annual_family_income, certificate_number, issuing_authority, date_of_issue, marks_obtained, '
        'qualification, institution ...,\n'
        '      "value": exactly as printed (no translation),\n'
        '      "normalized": dates as YYYY-MM-DD, amounts as plain numbers, otherwise the value,\n'
        '      "lines": OCR line ids where it is printed, e.g. ["L4","L5"] ([] only if not in the OCR text),\n'
        '      "confidence": 0.0-1.0}\n'
        '  ],\n'
        f'  "fields": {{   // TARGETED: for each key in {json.dumps(spec, ensure_ascii=False)}\n'
        '     "<key>": {"value": ..., "lines": [...], "confidence": ...}  or null if not on the document\n'
        "  }\n"
        "}\n\n"
        "Rules:\n"
        "- Understand meaning from context, not position. Example: 'This is to certify that Ms. Priya Kumar, "
        "daughter of Mr. Ravi Kumar, residing at Coimbatore, Tamil Nadu, has an annual family income of "
        "Rs. 1,80,000' gives person_name 'Priya Kumar', father_name 'Ravi Kumar', address 'Coimbatore, Tamil "
        "Nadu', annual_family_income 'Rs. 1,80,000' (normalized 180000).\n"
        "- Leave out honorifics (Mr., Ms., Shri, Smt., Kumari, Dr., M., Mme, Herr, Frau, D., Dña.) from names.\n"
        "- Copy values exactly as printed. Do not translate, complete or correct them.\n"
        "- If information is not on the document, use null or leave it out. NEVER guess or invent.\n"
        "- Use low confidence when the text is blurred, handwritten, cut off or ambiguous." + ex +
        ("\n\nOCR TEXT:\n" + ocr if ocr else "")
    )
    try:
        out = _call(prompt, images)
        return out if isinstance(out, dict) else {}
    except Exception as e:  # noqa: BLE001
        log.warning("LLM call failed: %s", e)
        return {"error": str(e)}


def read_crop(crop: np.ndarray, field: str) -> dict:
    """Ask about one field in a zoomed crop. {"value":..., "label":...} or {}."""
    if not available():
        return {}
    prompt = (f"This is a zoomed part of a document. What is the {FIELD_HINTS.get(field, field)}? "
              'Copy it exactly as printed. Return JSON {"value": ..., "label": ...}; value null if not visible.')
    try:
        out = _call(prompt, [crop], timeout=60)
        return out if isinstance(out, dict) else {}
    except Exception as e:  # noqa: BLE001
        log.warning("Vision crop call failed: %s", e)
        return {}
