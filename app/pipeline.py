"""LangGraph orchestration of the five agents.

    read -> extract -> verify --(findings?)--> investigate -> report
                              \\-----(none)-------------------/
Falls back to a plain sequential runner if LangGraph is not installed.
"""
from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path
from typing import Any, TypedDict

from .agents import extractor, investigator, reader, reporter, verifier


class PipelineState(TypedDict, total=False):
    application_id: str
    application_date: str
    files: list[str]
    work_dir: str
    documents: list[dict]
    read_errors: list[dict]
    fields: list[dict]
    findings: list[dict]
    recovered_fields: int
    investigation_notes: list[str]
    report: dict


def _route_after_verify(state: PipelineState) -> str:
    return "investigate" if state.get("findings") else "report"


def build_graph():
    from langgraph.graph import END, StateGraph

    g = StateGraph(PipelineState)
    g.add_node("read", reader.run)
    g.add_node("extract", extractor.run)
    g.add_node("verify", verifier.run)
    g.add_node("investigate", investigator.run)
    g.add_node("report", reporter.run)
    g.set_entry_point("read")
    g.add_edge("read", "extract")
    g.add_edge("extract", "verify")
    g.add_conditional_edges("verify", _route_after_verify, {"investigate": "investigate", "report": "report"})
    g.add_edge("investigate", "report")
    g.add_edge("report", END)
    return g.compile()


_GRAPH: Any = None


def run_pipeline(files: list[str | Path], application_id: str = "APP",
                 application_date: str | None = None, work_dir: str | Path | None = None) -> dict:
    global _GRAPH
    state: PipelineState = {
        "application_id": application_id,
        "application_date": application_date or date.today().isoformat(),
        "files": [str(f) for f in files],
        "work_dir": str(work_dir or tempfile.mkdtemp(prefix="docverify_")),
    }
    try:
        if _GRAPH is None:
            _GRAPH = build_graph()
        return _GRAPH.invoke(state)["report"]
    except ImportError:
        for node in (reader.run, extractor.run, verifier.run):
            state.update(node(state))
        if state["findings"]:
            state.update(investigator.run(state))
        return reporter.build(state)
