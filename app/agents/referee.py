"""The referee: combines candidates from the three extractors for every field.

  * candidates whose values mean the same thing are grouped (accent/format-insensitive)
  * a group's weight = sum over extractors of weight x confidence (+ bonus if valid)
  * confidence: several extractors agree -> boosted; they disagree -> reduced;
    value fails its format check -> strongly reduced
  * alternatives are kept so the reviewer and the investigator can see the disagreement
"""
from __future__ import annotations

from ..text import max_token_edits, name_similarity, normalize_value, text_similarity
from ..validators import validate

WEIGHTS = {"rules": 1.0, "layout": 1.0, "context": 0.9, "vision": 1.3, "vision_ungrounded": 0.6, "investigator_fuzzy": 0.8,
           "investigator_crop": 1.2, "reviewer": 10.0}


def same(field: str, a: dict, b: dict) -> bool:
    na, nb = a.get("normalized"), b.get("normalized")
    if field in ("name", "father_name"):
        return name_similarity(a["value"], b["value"]) >= 92 and max_token_edits(a["value"], b["value"]) <= 1
    if na is not None and nb is not None and not isinstance(na, str):
        return abs(float(na) - float(nb)) < 0.51
    if field in ("dob", "issue_date", "valid_until", "id_number"):
        return na is not None and na == nb
    return text_similarity(a["value"], b["value"]) >= 90


def decide(field: str, cands: list[dict], application_date: str) -> dict | None:
    if not cands:
        return None
    for c in cands:
        c["normalized"] = normalize_value(field, c["value"])
        c["valid"], c["validation"] = validate(field, c["value"], c["normalized"], application_date)
    groups: list[list[dict]] = []
    for c in cands:
        for g in groups:
            if same(field, g[0], c):
                g.append(c)
                break
        else:
            groups.append([c])

    def weight(g):
        per_method = {}
        for c in g:
            per_method[c["method"]] = max(per_method.get(c["method"], 0), WEIGHTS.get(c["method"], 1.0) * c["confidence"])
        return sum(per_method.values()) + (0.3 if any(c["valid"] for c in g) else 0)

    groups.sort(key=weight, reverse=True)
    best = groups[0]
    methods = sorted({c["method"].replace("_ungrounded", "") for c in best})
    all_methods = sorted({c["method"].replace("_ungrounded", "") for c in cands})
    # representative: prefer a valid candidate that has a location on the page
    order = {"reviewer": 0, "layout": 1, "vision": 2, "context": 3, "investigator_crop": 4, "rules": 5}
    rep = sorted(best, key=lambda c: (not c["valid"], c.get("bbox") is None, order.get(c["method"], 5),
                                      -c["confidence"]))[0]
    conf = max(c["confidence"] for c in best)
    if "reviewer" in methods:
        conf = 1.0
    elif len(methods) >= 2:
        conf = min(0.99, 0.45 + 0.55 * conf)
    elif len(all_methods) > 1:
        conf *= 0.55
    else:
        conf *= 0.9
    if not rep["valid"]:
        conf *= 0.4
    out = {**rep, "confidence": round(conf, 3), "method": "+".join(methods),
           "agreement": f"{len(methods)}/{len(all_methods)}",
           "alternatives": [{"value": g[0]["value"], "method": "+".join(sorted({c["method"] for c in g}))}
                            for g in groups[1:]]}
    return out
