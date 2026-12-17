"""FastAPI backend.  Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

import copy
import re
import shutil
import uuid
from datetime import date
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import select

from . import db, learning, vision
from .agents import verifier
from .agents.extractor import enabled as extractors_enabled
from .config import ROOT, languages, scheme, settings
from .ingest import SUPPORTED
from .ocr import available_engine
from .pipeline import run_pipeline
from .text import normalize_value
from .validators import validate

app = FastAPI(title="Agentic Multilingual Application Verification")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
db.init_db()
ALLOWED = SUPPORTED


@app.get("/api/health")
def health():
    ex = sorted(extractors_enabled() - ({"vision"} if not vision.available() else set()))
    return {"ok": True, "ocr_engine": available_engine(), "extractors": ex,
            "vision": {"provider": vision.provider() or None, "model": vision.model() or None, "mode": vision.mode()},
            "languages": {k: v["name"] for k, v in languages().items()}, "scheme": scheme()["scheme_name"]}


@app.post("/api/applications")
async def create_application(files: list[UploadFile] = File(...),
                             application_id: str | None = Form(None),
                             application_date: str | None = Form(None)):
    app_id = re.sub(r"[^A-Za-z0-9_-]", "", application_id or "") or f"APP-{uuid.uuid4().hex[:8].upper()}"
    app_date = application_date or date.today().isoformat()
    try:
        date.fromisoformat(app_date)
    except ValueError:
        raise HTTPException(400, "application_date must be YYYY-MM-DD")
    folder = settings.storage_dir / app_id
    upload_dir, work_dir = folder / "uploads", folder / "work"
    upload_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for f in files:
        name = Path(f.filename or "file").name
        if Path(name).suffix.lower() not in ALLOWED:
            raise HTTPException(400, f"Unsupported file type: {name}")
        dest = upload_dir / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        paths[name] = str(dest)
    report = run_pipeline(list(paths.values()), app_id, app_date, work_dir)
    db.save_report(report, paths)
    return report


@app.get("/api/applications")
def list_applications():
    with db.Session() as s:
        rows = s.scalars(select(db.Application).order_by(db.Application.created_at.desc())).all()
        return [{"application_id": r.id, "status": r.status, "application_date": r.application_date,
                 "created_at": r.created_at.isoformat(), "summary": (r.report or {}).get("summary")} for r in rows]


@app.get("/api/applications/{app_id}")
def get_application(app_id: str):
    with db.Session() as s:
        r = s.get(db.Application, app_id)
        if not r:
            raise HTTPException(404, "Not found")
        return r.report


@app.get("/api/applications/{app_id}/report.md", response_class=PlainTextResponse)
def get_markdown(app_id: str):
    with db.Session() as s:
        r = s.get(db.Application, app_id)
        if not r:
            raise HTTPException(404, "Not found")
        return r.markdown


class Decision(BaseModel):
    finding_id: str
    decision: str  # confirmed | dismissed
    note: str = ""


@app.post("/api/applications/{app_id}/decisions")
def record_decision(app_id: str, d: Decision):
    """Human-in-the-loop: the reviewer confirms or dismisses a finding."""
    if d.decision not in ("confirmed", "dismissed"):
        raise HTTPException(400, "decision must be confirmed or dismissed")
    with db.Session.begin() as s:
        r = s.get(db.Application, app_id)
        if not r:
            raise HTTPException(404, "Not found")
        report = copy.deepcopy(r.report)
        for f in report["findings"]:
            if f["id"] == d.finding_id:
                f["reviewer_decision"], f["reviewer_note"] = d.decision, d.note
        r.report = report
    return {"ok": True}


class FieldCorrection(BaseModel):
    doc_id: str
    field: str
    value: str
    label_text: str | None = None


def _refresh_status(report: dict) -> None:
    from collections import Counter
    th = scheme()["thresholds"]["human_review_confidence"]
    for f in report["findings"]:
        f.setdefault("investigation", [])
        f.setdefault("needs_human_review", f["confidence"] < th)
    sev = Counter(f["severity"] for f in report["findings"])
    report["status"] = ("attention_required" if sev["high"] or sev["medium"]
                        else "minor_issues" if report["findings"] else "no_issues_found")
    report["summary"].update(findings=len(report["findings"]), by_severity=dict(sev),
                             needs_human_review=sum(f["needs_human_review"] for f in report["findings"]))


@app.post("/api/applications/{app_id}/fields")
def correct_field(app_id: str, c: FieldCorrection):
    """Reviewer fixes a value. Findings are recomputed, and the system learns the label wording."""
    with db.Session.begin() as s:
        r = s.get(db.Application, app_id)
        if not r:
            raise HTTPException(404, "Not found")
        report = copy.deepcopy(r.report)
        doc = next((d for d in report["documents"] if d["doc_id"] == c.doc_id), None)
        if not doc:
            raise HTTPException(404, "Document not found")
        f = next((x for x in doc["fields"] if x["field"] == c.field), None)
        old = f["value"] if f else None
        label = c.label_text or (f or {}).get("label_text")
        norm_v = normalize_value(c.field, c.value)
        valid, why = validate(c.field, c.value, norm_v, report["application_date"])
        new = {**(f or {"doc_id": doc["doc_id"], "doc_type": doc["doc_type"], "filename": doc["filename"],
                       "field": c.field, "page": 1, "bbox": None, "snippet": "(entered by reviewer)"}),
               "value": c.value, "normalized": norm_v, "method": "reviewer", "confidence": 1.0,
               "valid": valid, "validation": why, "agreement": "reviewer", "alternatives": []}
        doc["fields"] = [x for x in doc["fields"] if x["field"] != c.field] + [new]
        decisions = {(x["type"], x.get("field")): (x.get("reviewer_decision"), x.get("reviewer_note"))
                     for x in report["findings"]}
        all_fields = [x for d in report["documents"] for x in d["fields"]]
        report["findings"] = verifier.verify(report["documents"], all_fields, report["application_date"])
        for x in report["findings"]:
            dec = decisions.get((x["type"], x.get("field")))
            if dec and dec[0]:
                x["reviewer_decision"], x["reviewer_note"] = dec
        _refresh_status(report)
        r.report, r.status = report, report["status"]
        entry = learning.record(app_id, c.doc_id, c.field, old, c.value, label)
    return {"ok": True, "learned_label": entry["learned_label"], "report": report}


@app.get("/api/applications/{app_id}/documents/{doc_id}/pages/{page}")
def page_image(app_id: str, doc_id: str, page: int):
    if not re.fullmatch(r"[a-f0-9]{12}", doc_id):
        raise HTTPException(400, "bad id")
    p = (settings.storage_dir / app_id / "work" / doc_id / f"page{page}.png").resolve()
    if settings.storage_dir.resolve() not in p.parents or not p.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(p)


_dist = ROOT / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")
