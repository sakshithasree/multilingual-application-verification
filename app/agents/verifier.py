"""Agent 3 - Cross-Document Verification Agent.

Compares extracted fields across documents and against the scheme rules.
Produces findings; each finding carries evidence (document, page, line, box)
and a confidence. It never decides eligibility - it flags for a human.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

from ..config import scheme
from ..text import max_token_edits, name_similarity, text_similarity

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


def evidence(f: dict) -> dict:
    return {k: f.get(k) for k in ("doc_id", "filename", "doc_type", "field", "value", "page", "bbox", "snippet", "confidence")}


class Findings:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, type_, severity, message, ev=(), field=None, certainty=0.95, doc_conf=1.0):
        confs = [e["confidence"] for e in ev if e.get("confidence") is not None] or [1.0]
        conf = round(certainty * min(confs) * doc_conf, 3)
        self.items.append({
            "id": f"F{len(self.items) + 1:02d}", "type": type_, "severity": severity, "field": field,
            "message": message, "evidence": list(ev), "confidence": conf,
        })


def verify(documents: list[dict], fields: list[dict], application_date: str) -> list[dict]:
    cfg = scheme()
    th, el = cfg["thresholds"], cfg["eligibility"]
    out = Findings()
    app_date = date.fromisoformat(application_date)
    doc_conf = {d["doc_id"]: d.get("doc_type_confidence", 1.0) or 0.5 for d in documents}

    # ---- documents present / recognised
    present = {d["doc_type"] for d in documents}
    for d in documents:
        if d["doc_type"] == "unknown":
            out.add("unclassified_document", "medium",
                    f"Could not identify the type of '{d['filename']}'. Please check it manually.",
                    certainty=0.9)
    for req in cfg["required_documents"]:
        if req not in present:
            out.add("missing_document", "high", f"Required document not found: {req.replace('_', ' ')}.",
                    certainty=0.9 if "unknown" in present else 0.97)

    # ---- field presence / readability
    by_doc = defaultdict(dict)
    for f in fields:
        by_doc[f["doc_id"]][f["field"]] = f
    for d in documents:
        for req in cfg["document_fields"].get(d["doc_type"], []):
            f = by_doc[d["doc_id"]].get(req)
            if f is None:
                out.add("missing_field", "low", f"'{req}' not found in {d['doc_type'].replace('_', ' ')} ({d['filename']}).",
                        field=req, certainty=0.8)
            elif f["normalized"] is None:
                out.add("unreadable_field", "low", f"'{req}' value '{f['value']}' could not be interpreted.",
                        [evidence(f)], field=req, certainty=0.8)

    # ---- cross-document consistency
    by_field = defaultdict(list)
    for f in fields:
        if f["normalized"] is not None:
            by_field[f["field"]].append(f)

    for field, doc_types in cfg["cross_checks"].items():
        vals = [f for f in by_field[field] if f["doc_type"] in doc_types]
        if len(vals) < 2:
            continue
        ref = next((v for v in vals if v["doc_type"] == "identity_proof"), vals[0])
        for v in vals:
            if v is ref:
                continue
            dc = min(doc_conf[v["doc_id"]], doc_conf[ref["doc_id"]])
            if field == "name":
                s = name_similarity(ref["value"], v["value"])
                edits = max_token_edits(ref["value"], v["value"])
                if s < th["name_possible_variant"] or edits > th["name_token_max_edits"]:
                    out.add("name_mismatch", "high",
                            f"Name differs: '{v['value']}' ({v['doc_type']}) vs '{ref['value']}' ({ref['doc_type']}); similarity {s:.0f}/100.",
                            [evidence(ref), evidence(v)], field, doc_conf=dc)
                elif s < th["name_match"]:
                    out.add("name_variant", "low",
                            f"Possible spelling variant: '{v['value']}' vs '{ref['value']}' (similarity {s:.0f}/100).",
                            [evidence(ref), evidence(v)], field, certainty=0.6, doc_conf=dc)
            elif field == "institution":
                s = text_similarity(ref["value"], v["value"])
                if s < th["institution_match"]:
                    out.add("institution_mismatch", "medium",
                            f"Institution differs: '{v['value']}' vs '{ref['value']}' (similarity {s:.0f}/100).",
                            [evidence(ref), evidence(v)], field, certainty=0.9, doc_conf=dc)
            elif v["normalized"] != ref["normalized"]:
                out.add(f"{field}_mismatch", "high",
                        f"{field} differs: '{v['value']}' ({v['doc_type']}) vs '{ref['value']}' ({ref['doc_type']}).",
                        [evidence(ref), evidence(v)], field, doc_conf=dc)

    # ---- eligibility / validity rules
    for f in by_field["annual_income"]:
        if f["normalized"] > el["income_limit"]:
            out.add("income_exceeds_limit", "high",
                    f"Declared income {f['value']} is above the scheme limit of {el['income_limit']:,}.",
                    [evidence(f)], "annual_income", doc_conf=doc_conf[f["doc_id"]])
    for f in by_field["percentage"]:
        if f["normalized"] < el["min_percentage"]:
            out.add("below_min_percentage", "medium",
                    f"Percentage {f['value']} is below the minimum {el['min_percentage']}%.",
                    [evidence(f)], "percentage", doc_conf=doc_conf[f["doc_id"]])

    max_age = timedelta(days=el["income_certificate_max_age_days"])
    expired_docs = set()
    for f in by_field["valid_until"]:
        if date.fromisoformat(f["normalized"]) < app_date:
            expired_docs.add(f["doc_id"])
            out.add("expired_certificate", "high",
                    f"{f['doc_type'].replace('_', ' ').capitalize()} expired on {f['value']} (application date {application_date}).",
                    [evidence(f)], "valid_until", doc_conf=doc_conf[f["doc_id"]])
    for f in by_field["issue_date"]:
        if f["doc_type"] == "income_certificate" and f["doc_id"] not in expired_docs \
                and app_date - date.fromisoformat(f["normalized"]) > max_age:
            out.add("expired_certificate", "high",
                    f"Income certificate issued {f['value']} is older than {max_age.days} days.",
                    [evidence(f)], "issue_date", doc_conf=doc_conf[f["doc_id"]])

    return sorted(out.items, key=lambda x: SEVERITY_ORDER[x["severity"]])


def run(state: dict) -> dict:
    return {"findings": verify(state["documents"], state["fields"], state["application_date"])}
