"""Agent 5 - Report Generation Agent.

Builds an explainable report: status, per-document summary, extracted fields
and findings with evidence. Status is advisory only - humans decide.
"""
from __future__ import annotations

from collections import Counter

from ..config import scheme

DISCREPANCY_TYPES = {
    "missing_document", "name_mismatch", "dob_mismatch", "institution_mismatch",
    "income_exceeds_limit", "expired_certificate", "below_min_percentage",
}


def build(state: dict) -> dict:
    findings = state.get("findings", [])
    for f in findings:
        f.setdefault("investigation", [])
        f.setdefault("needs_human_review", f["confidence"] < scheme()["thresholds"]["human_review_confidence"])
    sev = Counter(f["severity"] for f in findings)
    if sev["high"] or sev["medium"]:
        status = "attention_required"
    elif findings:
        status = "minor_issues"
    else:
        status = "no_issues_found"

    docs = []
    for d in state["documents"]:
        docs.append({
            "doc_id": d["doc_id"], "filename": d["filename"], "doc_type": d["doc_type"],
            "doc_type_confidence": d["doc_type_confidence"], "language": d["language"],
            "language_confidence": d["language_confidence"], "source": d["source"],
            "doc_type_method": d.get("doc_type_method"), "quality_warnings": d.get("quality_warnings", []),
            "vision": d.get("vision", {"used": False}), "first_page": d.get("first_page", 1),
            "source_file": d.get("source_file", d["filename"]),
            "pages": [{"page": p["page"], "width": p["width"], "height": p["height"], "image": p["image"],
                       "preprocessing": p.get("preprocessing")} for p in d["pages"]],
            "fields": [f for f in state["fields"] if f["doc_id"] == d["doc_id"]],
            "facts": d.get("facts", []),
        })

    lines = [f"# Verification report - {state['application_id']}",
             f"Scheme: {scheme()['scheme_name']} | Application date: {state['application_date']}",
             f"Status: **{status.replace('_', ' ')}** (advisory - final decision rests with the reviewer)", "",
             "## Documents"]
    for d in docs:
        warn = f" - quality: {', '.join(d['quality_warnings'])}" if d["quality_warnings"] else ""
        lines.append(f"- {d['filename']}: {d['doc_type']} ({d['language']}, {d['source']}), {len(d['fields'])} fields{warn}")
    lines += ["", "## Findings"]
    if not findings:
        lines.append("No discrepancies found.")
    for f in findings:
        review = " - NEEDS HUMAN REVIEW" if f["needs_human_review"] else ""
        lines.append(f"- [{f['severity'].upper()}] {f['message']} (confidence {f['confidence']:.2f}){review}")
        for e in f["evidence"]:
            lines.append(f"    - evidence: {e['filename']} p.{e['page']}: \"{e['snippet']}\"")
        for n in f["investigation"]:
            lines.append(f"    - investigation: {n}")

    return {
        "application_id": state["application_id"], "application_date": state["application_date"],
        "scheme": scheme()["scheme_name"], "status": status,
        "summary": {"documents": len(docs), "findings": len(findings), "by_severity": dict(sev),
                    "needs_human_review": sum(f["needs_human_review"] for f in findings),
                    "recovered_fields": state.get("recovered_fields", 0)},
        "investigation_notes": state.get("investigation_notes", []),
        "documents": docs, "findings": findings, "read_errors": state.get("read_errors", []),
        "markdown": "\n".join(lines),
    }


def run(state: dict) -> dict:
    return {"report": build(state)}
