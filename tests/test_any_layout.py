"""Tests for layout-independent extraction, the referee, validators and ingestion fixes."""
import cv2
import numpy as np

from app import layout, semantic
from app.agents import referee
from app.ingest import flatten_photo, quality
from app.validators import validate, verhoeff_ok


def W(text, x, y, h=12, conf=1.0):
    """Fake OCR words for one phrase starting at x,y."""
    out, cx = [], x
    for t in text.split():
        w = 7 * len(t)
        out.append({"text": t, "bbox": [cx, y, cx + w, y + h], "conf": conf})
        cx += w + 5
    return out


def page(words):
    return {"page": 1, "words": words, "width": 800, "height": 1000}


def test_unseen_label_wordings_any_language():
    cases = {
        "Name of the Candidate": "name", "Apellidos y nombre": "name", "Familienname, Vorname": "name",
        "S/o": "father_name", "D.O.B.": "dob", "Né(e) le": "dob", "Geb. am": "dob",
        "Total family income per annum (Rs.)": "annual_income", "Valid upto": "valid_until",
        "Aggregate Marks (%)": "percentage", "Aadhaar No.": "id_number", "Session": "academic_year",
    }
    for text, field in cases.items():
        m = semantic.label_match(text)
        assert m and m[0] == field, (text, m)


def test_non_labels_are_rejected():
    for text in ["Mother's name", "Place of birth", "Date", "Signature of the issuing authority", "Address"]:
        m = semantic.label_match(text)
        assert m is None or m[0] not in ("father_name", "dob"), (text, m)


def test_value_to_the_right_table_row():
    words = W("Date of birth", 50, 100) + W("12/03/2004", 400, 100)
    got = {c["field"]: c for c in layout.extract(page(words), ["dob"])}
    assert got["dob"]["value"] == "12/03/2004" and got["dob"]["pairing"] == "right"


def test_value_below_label_stacked_form():
    words = W("NAME OF THE CANDIDATE", 50, 100, h=9) + W("Ana García", 50, 116) + W("D.O.B.", 50, 150, h=9) + W("01-02-2005", 50, 166)
    got = {c["field"]: c["value"] for c in layout.extract(page(words), ["name", "dob"])}
    assert got == {"name": "Ana García", "dob": "01-02-2005"}


def test_value_above_caption_form():
    # value written on the line, caption printed underneath (common on official forms)
    words = W("Jean Dupont", 60, 100, h=16) + W("Nom et prénom", 60, 122, h=10) + \
            W("Rapport annuel", 60, 400, h=10)
    got = {c["field"]: c["value"] for c in layout.extract(page(words), ["name"])}
    assert got.get("name") == "Jean Dupont"


def test_label_and_value_merged_without_colon():
    words = W("Familienname und Vorname Blanca Sanjuan", 50, 100)
    got = {c["field"]: c["value"] for c in layout.extract(page(words), ["name"])}
    assert got.get("name") == "Blanca Sanjuan"


def test_institution_value_is_not_split_as_label():
    words = W("Name of institution", 50, 100) + W("Universidad del Norte", 400, 100)
    got = {c["field"]: c["value"] for c in layout.extract(page(words), ["institution"])}
    assert got.get("institution") == "Universidad del Norte"


def test_typed_field_skips_wrong_types():
    words = W("Annual income", 50, 100) + W("02/10/2026", 300, 100) + W("85,000.00", 450, 100)
    got = {c["field"]: c["value"] for c in layout.extract(page(words), ["annual_income"])}
    assert got.get("annual_income") == "85,000.00"


def test_referee_agreement_and_conflict():
    a = {"field": "name", "value": "José García", "confidence": 0.9, "method": "rules", "bbox": [0, 0, 1, 1]}
    b = {"field": "name", "value": "JOSE GARCIA", "confidence": 0.9, "method": "layout", "bbox": [0, 0, 1, 1]}
    c = {"field": "name", "value": "Pedro Ruiz", "confidence": 0.6, "method": "vision_ungrounded", "bbox": None}
    d = referee.decide("name", [a, b, c], "2026-12-01")
    assert d["method"] == "layout+rules" and d["confidence"] > 0.9 and d["alternatives"]
    d2 = referee.decide("name", [dict(a), dict(c)], "2026-12-01")
    assert d2["value"] == "José García" and d2["confidence"] < 0.9


def test_validators():
    assert verhoeff_ok("234123412346") and not verhoeff_ok("234123412345")
    assert not validate("percentage", "140", 140.0)[0]
    assert not validate("dob", "01/01/2025", "2025-01-01", "2026-12-01")[0]
    assert not validate("id_number", "Ref. 854136", "REF854136")[0]


def test_photo_flattening_and_quality():
    pagei = np.full((1100, 800, 3), 250, np.uint8)
    cv2.putText(pagei, "TEST DOCUMENT", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    bg = np.full((1500, 1200, 3), 60, np.uint8)
    src = np.float32([[0, 0], [800, 0], [800, 1100], [0, 1100]])
    dst = np.float32([[230, 160], [980, 220], [1010, 1330], [190, 1280]])
    m = cv2.getPerspectiveTransform(src, dst)
    photo = np.where(cv2.warpPerspective(np.full((1100, 800), 255, np.uint8), m, (1200, 1500))[..., None] > 0,
                     cv2.warpPerspective(pagei, m, (1200, 1500)), bg)
    flat, done = flatten_photo(photo)
    assert done and abs(flat.shape[0] / flat.shape[1] - 1100 / 800) < 0.15
    assert "too dark" in quality((pagei * 0.3).astype(np.uint8))["warnings"]


# ---------------------------------------------------------------- paragraphs + LLM grounding
def _doc(text):
    lines = [{"text": l, "bbox": [0, i * 20, 500, i * 20 + 12], "conf": 1.0} for i, l in enumerate(text.split("\n"))]
    return {"doc_id": "d", "pages": [{"page": 1, "lines": lines, "segments": lines}]}


def test_paragraph_certificate_understood_offline():
    from app import context
    text = ("This is to certify that\nMs. Priya Kumar, daughter of Mr. Ravi Kumar,\n"
            "residing at Coimbatore, Tamil Nadu,\nhas an annual family income of\nRs. 1,80,000.")
    got = {c["field"]: c["value"] for c in context.extract(_doc(text), ["name", "father_name", "address", "annual_income"])}
    assert got == {"name": "Priya Kumar", "father_name": "Ravi Kumar", "address": "Coimbatore, Tamil Nadu",
                   "annual_income": "Rs. 1,80,000"}


def test_paragraph_other_languages():
    from app import context
    fr = "Il est certifié que Mme Claire Martin, fille de M. Paul Martin, demeurant à Lyon, dispose d'un revenu annuel du foyer de 25 400,00 €."
    de = "Hiermit wird bestätigt, dass Ida Roth Studierende der Universität Waldberg im Studiengang B.Sc. Informatik ist, Studienjahr 2026-2027."
    g1 = {c["field"]: c["value"] for c in context.extract(_doc(fr), ["name", "father_name", "annual_income"])}
    g2 = {c["field"]: c["value"] for c in context.extract(_doc(de), ["name", "institution", "course", "academic_year"])}
    assert g1 == {"name": "Claire Martin", "father_name": "Paul Martin", "annual_income": "25 400,00 €"}
    assert g2 == {"name": "Ida Roth", "institution": "Universität Waldberg", "course": "B.Sc. Informatik",
                  "academic_year": "2026-2027"}


def test_llm_answers_are_grounded_on_cited_lines():
    from app.agents.extractor import _ground_cited, numbered_lines
    d = _doc("INCOME CERTIFICATE\nMs. Priya Kumar, daughter of Mr. Ravi Kumar,\nRs. 1,80,000.")
    _, idx = numbered_lines(d)
    assert _ground_cited("Priya Kumar", ["L2"], idx, d)[1]["text"].startswith("Ms. Priya")   # right citation
    assert _ground_cited("Priya Kumar", ["L1"], idx, d) is not None                          # wrong citation -> re-found
    assert _ground_cited("O+", [], idx, d) is None                                           # invented -> rejected
