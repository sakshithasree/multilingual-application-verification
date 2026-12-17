"""Persistence: SQLite by default, PostgreSQL via DATABASE_URL=postgresql://user:pass@host/db"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import settings

engine = create_engine(settings.database_url, future=True)
Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()


class Application(Base):
    __tablename__ = "applications"
    id = Column(String(40), primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    application_date = Column(String(10))
    status = Column(String(30))
    report = Column(JSON)            # full explainable report
    markdown = Column(Text)


class Document(Base):
    __tablename__ = "documents"
    id = Column(String(20), primary_key=True)
    application_id = Column(String(40), ForeignKey("applications.id"), index=True)
    filename = Column(String(255))
    path = Column(String(500))
    doc_type = Column(String(40))
    language = Column(String(10))
    source = Column(String(30))


class ExtractedField(Base):
    __tablename__ = "extracted_fields"
    id = Column(Integer, primary_key=True, autoincrement=True)
    application_id = Column(String(40), index=True)
    document_id = Column(String(20), ForeignKey("documents.id"), index=True)
    field = Column(String(40), index=True)
    value = Column(Text)
    normalized = Column(Text)
    page = Column(Integer)
    bbox = Column(JSON)
    confidence = Column(Float)
    method = Column(String(30))


class Finding(Base):
    __tablename__ = "findings"
    id = Column(Integer, primary_key=True, autoincrement=True)
    application_id = Column(String(40), index=True)
    type = Column(String(40), index=True)
    severity = Column(String(10))
    message = Column(Text)
    confidence = Column(Float)
    evidence = Column(JSON)
    reviewer_decision = Column(String(20))   # confirmed / dismissed - filled in by a human
    reviewer_note = Column(Text)


def init_db() -> None:
    Base.metadata.create_all(engine)


def save_report(report: dict, doc_paths: dict[str, str]) -> None:
    with Session.begin() as s:
        s.merge(Application(id=report["application_id"], application_date=report["application_date"],
                            status=report["status"], report=report, markdown=report["markdown"]))
        for d in report["documents"]:
            s.merge(Document(id=d["doc_id"], application_id=report["application_id"], filename=d["filename"],
                             path=doc_paths.get(d["filename"], ""), doc_type=d["doc_type"],
                             language=d["language"], source=d["source"]))
            for f in d["fields"]:
                s.add(ExtractedField(application_id=report["application_id"], document_id=d["doc_id"],
                                     field=f["field"], value=f["value"], normalized=str(f["normalized"]),
                                     page=f["page"], bbox=f["bbox"], confidence=f["confidence"], method=f["method"]))
        for f in report["findings"]:
            s.add(Finding(application_id=report["application_id"], type=f["type"], severity=f["severity"],
                          message=f["message"], confidence=f["confidence"], evidence=f["evidence"]))
