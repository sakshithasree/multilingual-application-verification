"""Extractor A - meaning-based label understanding (any wording, any language).

A text segment is scored against every field:
  * known label phrases (languages.yaml + labels learned from reviewer corrections)
    matched fuzzily -> score 1.0
  * concept words (field_concepts.yaml): needs a "must" word, no "exclude" word;
    the more of the segment is field vocabulary, the higher the score
  * optional multilingual sentence embeddings (EMBEDDING_MODEL env var, needs
    `sentence-transformers`): cosine similarity to field descriptions
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache

import yaml
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from unidecode import unidecode

from .config import CONFIG_DIR, languages
from .text import norm

log = logging.getLogger(__name__)


def tokens(s: str) -> list[str]:
    s = unidecode(s or "").lower()
    s = re.sub(r"[/'’`´.]", " ", s)         # S/o -> s o, l'étudiant -> l etudiant, D.O.B. -> d o b
    s = re.sub(r"[^a-z0-9]+", " ", s)
    out, run = [], []
    for t in s.split():                     # join runs of single letters: "d o b" -> "dob", "s o" -> "so"
        if len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            out.append("".join(run)); run = []
        out.append(t)
    if run:
        out.append("".join(run))
    return out


@lru_cache
def concepts() -> dict:
    # BaseLoader keeps every value as text (plain YAML would turn "no", "on", "y" into booleans)
    with open(CONFIG_DIR / "field_concepts.yaml", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.BaseLoader)


def learned_labels() -> dict[str, list[str]]:
    p = CONFIG_DIR / "learned_labels.yaml"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_LEARNED_CACHE: dict = {"mtime": None, "index": None}


def known_labels() -> list[tuple[str, str]]:
    """[(normalised label phrase, field)] from config + learned labels (reloaded when the file changes)."""
    p = CONFIG_DIR / "learned_labels.yaml"
    mtime = p.stat().st_mtime if p.exists() else 0
    if _LEARNED_CACHE["mtime"] != mtime:
        idx = [(norm(l), f) for cfg in languages().values() for f, ls in cfg["fields"].items() for l in ls]
        idx += [(norm(l), f) for f, ls in learned_labels().items() for l in (ls or [])]
        _LEARNED_CACHE.update(mtime=mtime, index=idx)
    return _LEARNED_CACHE["index"]


def _in(tok: str, vocab: set[str]) -> bool:
    if tok in vocab:
        return True
    if len(tok) >= 4 and tok.isalpha() and any(v.startswith(tok) and len(v) >= len(tok) + 2 for v in vocab):
        return True  # abbreviations: "naiss" -> naissance, "geb" handled via must list, "nac" -> nacimiento
    if len(tok) >= 6:  # tolerate one OCR typo in longer words
        return any(abs(len(v) - len(tok)) <= 1 and Levenshtein.distance(tok, v) <= 1 for v in vocab if len(v) >= 6)
    return False


@lru_cache(maxsize=4096)
def concept_score(text: str, field: str) -> tuple[float, bool]:
    """(score 0..1, strong). strong = every non-stopword token is field vocabulary."""
    c = concepts()["fields"].get(field)
    if not c:
        return 0.0, False
    stop = set(concepts()["stopwords"])
    toks = [t for t in tokens(text) if t not in stop and not t.isdigit()]
    if not toks or len(toks) > 7:
        return 0.0, False
    must, words, excl = set(c["must"]), set(c.get("words", [])), set(c.get("exclude", []))
    if not any(_in(t, must) for t in toks) or any(t in excl for t in toks):
        return 0.0, False
    vocab_hits = sum(_in(t, must | words) for t in toks)
    ratio = vocab_hits / len(toks)
    return round(0.55 + 0.4 * ratio, 3), ratio == 1.0


@lru_cache(maxsize=4096)
def phrase_score(text: str, field: str) -> float:
    t = norm(text)
    if not t:
        return 0.0
    best = 0.0
    for lab, f in known_labels():
        if f == field:
            best = max(best, fuzz.ratio(t, lab))
    return best / 100.0


# ---------------------------------------------------------------- optional embeddings
@lru_cache
def _embedder():
    name = os.getenv("EMBEDDING_MODEL", "")
    if not name:
        return None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        model = SentenceTransformer(name)
    except Exception as e:  # noqa: BLE001
        log.warning("Embedding model unavailable (%s); using concept words only", e)
        return None
    descs = {f: [l for cfg in languages().values() for l in cfg["fields"].get(f, [])]
             for f in concepts()["fields"]}
    vecs = {f: model.encode(d, normalize_embeddings=True) for f, d in descs.items() if d}
    return model, vecs


def embedding_score(text: str, field: str) -> float:
    e = _embedder()
    if not e or field not in e[1]:
        return 0.0
    model, vecs = e
    v = model.encode([text], normalize_embeddings=True)[0]
    return float((vecs[field] @ v).max())


# ---------------------------------------------------------------- public
def label_match(text: str, fields: list[str] | None = None) -> tuple[str, float, bool] | None:
    """Best (field, score, strong) for a label-like text, or None."""
    text = text.strip().rstrip(":：-–").strip()
    if not text or len(text) > 70:
        return None
    best = None
    toks = set(tokens(text))
    for field in fields or list(concepts()["fields"].keys()):
        if toks & set(concepts()["fields"][field].get("exclude", [])):
            continue  # e.g. "Mother's name" is never father_name, "Place of birth" never dob
        p = phrase_score(text, field)
        p = p if p >= 0.88 else 0.0
        cs, strong = concept_score(text, field)
        es = embedding_score(text, field) if p < 0.9 and cs == 0 else 0.0
        score, st = max((p, p >= 0.9), (cs, strong), (es * 0.9 if es >= 0.6 else 0.0, False))
        if score >= 0.6 and (best is None or score > best[1]):
            best = (field, score, st)
    return best


def doc_type_scores(heading_text: str) -> dict[str, int]:
    toks = tokens(heading_text)
    out = {}
    for dt, vocab in concepts()["doc_types"].items():
        v = set(vocab)
        out[dt] = sum(_in(t, v) for t in toks)
    return out


def looks_like_label(text: str, other_than: str | None = None) -> bool:
    """True if the text reads like a field label (of another field when other_than is given)."""
    m = label_match(text.split(":")[0])
    if not m:
        return False
    if other_than is None:
        return m[2]
    return m[0] != other_than and m[1] >= 0.7 or (m[0] == other_than and m[2] and ":" not in text)


@lru_cache
def _titles() -> list[str]:
    return [norm(t) for cfg in languages().values() for ts in cfg["doc_titles"].values() for t in ts]


def looks_like_title(text: str) -> bool:
    t = norm(text)
    if not t:
        return False
    if any(t == x or (len(x) > 6 and x in t) for x in _titles()):
        return True
    letters = [c for c in text if c.isalpha()]
    upper = letters and sum(c.isupper() for c in letters) / len(letters) > 0.85 and len(letters) > 6
    return bool(upper and sum(doc_type_scores(text).values()) > 0)
