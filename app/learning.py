"""Learning from reviewers.

When a reviewer corrects a field, we
  * store the correction (audit trail + few-shot examples for the vision model),
  * learn the label wording printed next to the value (config/learned_labels.yaml),
    so the offline extractors recognise it next time.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime

import yaml

from .config import CONFIG_DIR, settings

_LOCK = threading.Lock()
LEARNED = CONFIG_DIR / "learned_labels.yaml"


def _corrections_file():
    p = settings.storage_dir / "corrections.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def learn_label(field: str, label_text: str | None) -> bool:
    """Add a label wording for a field unless the system already understands it."""
    from . import semantic
    label = (label_text or "").strip().rstrip(":：").strip()
    if not label or len(label) > 60:
        return False
    hit = semantic.label_match(label, [field])
    if hit and hit[1] >= 0.9:
        return False
    with _LOCK:
        data = yaml.safe_load(LEARNED.read_text(encoding="utf-8")) if LEARNED.exists() else {}
        data = data or {}
        data.setdefault(field, [])
        if label not in data[field]:
            data[field].append(label)
            LEARNED.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=True), encoding="utf-8")
            semantic.phrase_score.cache_clear()
            return True
    return False


def record(app_id: str, doc_id: str, field: str, old: str | None, new: str, label_text: str | None) -> dict:
    learned = learn_label(field, label_text)
    entry = {"at": datetime.utcnow().isoformat(), "application_id": app_id, "doc_id": doc_id,
             "field": field, "old": old, "new": new, "label": label_text, "learned_label": learned}
    with _LOCK, _corrections_file().open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def examples(limit: int = 8) -> list[dict]:
    p = _corrections_file()
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("label")][-limit:]
