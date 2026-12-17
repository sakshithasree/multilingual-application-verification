"""Evaluate the system against the planted ground truth and a conventional baseline.

    python -m eval.evaluate --data data/synth [--limit 100] [--workers 2]

System   = multilingual reader + 5-agent pipeline.
Baseline = the same OCR text, but a conventional single-language template system:
           English-only titles/labels and exact string comparison (no normalisation,
           no fuzzy matching, no investigation).
Metrics  : discrepancy detection precision / recall / F1 (per error type and overall),
           false alarms on applications that only contain benign name variants,
           field extraction accuracy by language and by format (PDF vs scan),
           document-type and language identification accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

from app.agents import extractor, investigator, reader, reporter, verifier
from app.config import languages, scheme
from app.text import norm, normalize_name, normalize_value

COUNTED = ["name_mismatch", "dob_mismatch", "institution_mismatch",
           "income_exceeds_limit", "expired_certificate", "missing_document"]


# ---------------------------------------------------------------- baseline
def _baseline_classify(doc: dict) -> str:
    text = " " + norm(" ".join(l["text"] for p in doc["pages"] for l in p["lines"])) + " "
    for dt, titles in languages()["en"]["doc_titles"].items():
        if any(f" {norm(t)} " in text for t in titles):
            return dt
    return "unknown"


def _baseline_index():
    cfg = languages()["en"]["fields"]
    return sorted([(norm(l).split(), f, "en") for f, ls in cfg.items() for l in ls], key=lambda x: -len(x[0]))


def baseline(docs: list[dict], app_date: str) -> set[str]:
    idx = _baseline_index()
    vals = defaultdict(dict)
    for d in docs:
        dt = _baseline_classify(d)
        for f, v in extractor.extract_rules({**d, "doc_type": dt}, idx).items():
            vals[dt][f] = v["value"]
    found = set()
    if any(dt not in vals for dt in scheme()["required_documents"]):
        found.add("missing_document")
    for field, types in scheme()["cross_checks"].items():
        got = [vals[t][field] for t in types if field in vals.get(t, {})]
        if len(set(got)) > 1:
            found.add(f"{field}_mismatch")
    inc = vals.get("income_certificate", {})
    try:
        if float(inc["annual_income"].replace("USD", "").replace(",", "")) > scheme()["eligibility"]["income_limit"]:
            found.add("income_exceeds_limit")
    except (KeyError, ValueError):
        pass
    try:
        if datetime.strptime(inc["valid_until"], "%d/%m/%Y").date() < date.fromisoformat(app_date):
            found.add("expired_certificate")
    except (KeyError, ValueError):
        pass
    return found


# ---------------------------------------------------------------- one application
def _truth_ok(field: str, got, truth) -> bool:
    if got is None:
        return False
    if field in ("annual_income", "percentage"):
        return abs(float(got) - float(truth)) < 0.51
    if field in ("name", "father_name"):
        return got == normalize_name(str(truth))
    if field in ("dob", "issue_date", "valid_until"):
        return got == truth
    return got == normalize_value(field, str(truth))


def evaluate_app(args) -> dict:
    data_dir, label = args
    folder = Path(data_dir) / label["application_id"]
    files = sorted({str(folder / f["file"]) for f in label["files"]})
    state = {"application_id": label["application_id"], "application_date": label["application_date"],
             "files": files, "work_dir": tempfile.mkdtemp(prefix="eval_")}
    state.update(reader.run(state))
    docs_copy = [dict(d) for d in state["documents"]]
    state.update(extractor.run(state))
    state.update(verifier.run(state))
    if state["findings"]:
        state.update(investigator.run(state))
    rep = reporter.build(state)

    by_key = {(d.get("source_file", d["filename"]), d.get("first_page", 1)): d for d in rep["documents"]}
    field_rows, doc_rows = [], []
    for f in label["files"]:
        d = by_key.get((f["file"], f.get("page_start", 1)))
        doc_rows.append({"lang": f["language"], "format": f["format"],
                         "type_ok": bool(d and d["doc_type"] == f["doc_type"]),
                         "lang_ok": bool(d and d["language"] == f["language"])})
        got = {x["field"]: x["normalized"] for x in (d["fields"] if d else [])}
        for field, truth in f["truth"].items():
            field_rows.append({"lang": f["language"], "format": f["format"], "field": field,
                               "ok": _truth_ok(field, got.get(field), truth)})

    return {
        "application_id": label["application_id"],
        "gold": sorted({e["type"] for e in label["planted_errors"]}),
        "benign": [b["type"] for b in label["benign_variants"]],
        "system": sorted({f["type"] for f in rep["findings"] if f["type"] in COUNTED}),
        "baseline": sorted(baseline(docs_copy, label["application_date"])) if os.getenv("EVAL_BASELINE", "1") == "1" else [],
        "fields": field_rows, "docs": doc_rows,
    }


# ---------------------------------------------------------------- metrics
def prf(rows, key):
    out = {}
    for t in COUNTED + ["ALL"]:
        tp = fp = fn = 0
        for r in rows:
            gold, pred = set(r["gold"]), set(r[key])
            types = [t] if t != "ALL" else COUNTED
            for x in types:
                tp += x in gold and x in pred
                fp += x not in gold and x in pred
                fn += x in gold and x not in pred
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        out[t] = {"precision": round(p, 3), "recall": round(rc, 3), "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}
    clean = [r for r in rows if not r["gold"]]
    benign = [r for r in clean if r["benign"]]
    out["false_alarm_rate_clean_apps"] = round(sum(bool(r[key]) for r in clean) / max(len(clean), 1), 3)
    out["false_alarm_rate_benign_variant_apps"] = round(sum(bool(r[key]) for r in benign) / max(len(benign), 1), 3)
    return out


def group_acc(rows, by, key):
    g = defaultdict(list)
    for r in rows:
        g[r[by]].append(r[key])
    return {k: round(sum(v) / len(v), 3) for k, v in sorted(g.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--extractors", default="rules,layout,vision",
                    help="which extractors to run, e.g. 'rules' (old system) or 'rules,layout'")
    a = ap.parse_args()
    os.environ["EXTRACTORS"] = a.extractors
    labels = json.loads((Path(a.data) / "labels.json").read_text())
    if a.limit:
        labels = labels[: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(evaluate_app, [(a.data, l) for l in labels]))

    fields = [f for r in rows for f in r["fields"]]
    docs = [d for r in rows for d in r["docs"]]
    res = {
        "applications": len(rows), "documents": len(docs),
        "system": prf(rows, "system"), "baseline": prf(rows, "baseline"),
        "field_accuracy_by_language": group_acc(fields, "lang", "ok"),
        "field_accuracy_by_format": group_acc(fields, "format", "ok"),
        "field_accuracy_by_field": group_acc(fields, "field", "ok"),
        "doc_type_accuracy_by_language": group_acc(docs, "lang", "type_ok"),
        "doc_type_accuracy_by_format": group_acc(docs, "format", "type_ok"),
        "extractors": a.extractors,
        "language_id_accuracy": round(sum(d["lang_ok"] for d in docs) / len(docs), 3),
        "errors": [r for r in rows if set(r["gold"]) != set(r["system"])][:25],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))

    print(f"\n{res['applications']} applications, {res['documents']} documents\n")
    print(f"{'error type':24} {'system P/R/F1':>22} {'baseline P/R/F1':>22}")
    for t in COUNTED + ["ALL"]:
        s, b = res["system"][t], res["baseline"][t]
        print(f"{t:24} {s['precision']:>6.2f} {s['recall']:>6.2f} {s['f1']:>6.2f}   {b['precision']:>8.2f} {b['recall']:>6.2f} {b['f1']:>6.2f}")
    for k in ("false_alarm_rate_clean_apps", "false_alarm_rate_benign_variant_apps"):
        print(f"{k:40} system {res['system'][k]:.2f}  baseline {res['baseline'][k]:.2f}")
    print("\nfield accuracy by language:", res["field_accuracy_by_language"])
    print("field accuracy by format:  ", res["field_accuracy_by_format"])
    print("doc type accuracy by lang: ", res["doc_type_accuracy_by_language"])
    print("doc type accuracy by format:", res["doc_type_accuracy_by_format"])
    print("language ID accuracy:      ", res["language_id_accuracy"])
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
