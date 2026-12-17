import json
import random
from datetime import date
from pathlib import Path

from app.agents.extractor import match_label
from app.pipeline import run_pipeline
from app.text import max_token_edits, name_similarity, parse_amount, parse_date
from data_gen.generate import build_application


def test_amounts_in_many_formats():
    assert parse_amount("185 000,00 €") == 185000
    assert parse_amount("185.000,00 €") == 185000
    assert parse_amount("USD 185,000.00") == 185000
    assert parse_amount("1,85,000") == 185000


def test_dates_day_first():
    assert parse_date("05.06.2007") == "2007-06-05"
    assert parse_date("05/06/2007") == "2007-06-05"
    assert parse_date("2007-06-05") == "2007-06-05"
    assert parse_date("31/02/2007") is None


def test_benign_name_variants_match():
    assert name_similarity("José García", "JOSE GARCIA") == 100
    assert name_similarity("García, José", "José García") == 100
    assert name_similarity("José M. García", "José García") == 100
    assert max_token_edits("Ian Ahmed", "lan Ahmed") == 1      # OCR confusion
    assert max_token_edits("Catherine Bertin", "Catherine Perrin") == 2  # different surname


def test_labels_in_every_language():
    assert match_label("Date de naissance : 12/03/2004")[:2] == ("dob", "fr")
    assert match_label("Geburtsdatum 12.03.2004")[:2] == ("dob", "de")
    assert match_label("Fecha de nacimiento: 12-03-2004")[:2] == ("dob", "es")
    assert match_label("Father's name: John Smith")[0] == "father_name"


def test_pipeline_finds_planted_errors(tmp_path: Path):
    rng = random.Random(3)
    found_all = True
    for i in range(1, 6):
        label = build_application(i, rng, date(2026, 12, 1), tmp_path, scan_ratio=0.0)
        folder = tmp_path / label["application_id"]
        rep = run_pipeline([folder / f["file"] for f in label["files"]], label["application_id"],
                           label["application_date"], tmp_path / "work")
        found = {f["type"] for f in rep["findings"]}
        found_all &= all(e["type"] in found for e in label["planted_errors"])
        assert "name_mismatch" not in found or any(e["type"] == "name_mismatch" for e in label["planted_errors"]), json.dumps(label)
    assert found_all
