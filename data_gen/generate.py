"""Synthetic multilingual application generator with planted errors.

Every document is stamped "SYNTHETIC SPECIMEN" and uses invented issuers, so it
cannot be mistaken for a genuine certificate.

Usage:
    python -m data_gen.generate --n 200 --out data/synth --scan-ratio 0.3 --seed 42

Output:
    data/synth/APP-0001/doc1.pdf ... (some as noisy .png "scans")
    data/synth/APP-0001/application.json
    data/synth/labels.json   <- ground truth for evaluation
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import cv2
import pymupdf as fitz
import numpy as np
from faker import Faker
from reportlab.lib.colors import Color
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.config import languages, scheme

LANGS = list(languages().keys())
FAKER_LOCALES = {"en": "en_GB", "fr": "fr_FR", "de": "de_DE", "es": "es_ES"}
DOC_TYPES = ["identity_proof", "income_certificate", "academic_record", "bonafide_certificate"]
ERROR_TYPES = [
    "name_mismatch", "dob_mismatch", "institution_mismatch",
    "income_exceeds_limit", "expired_certificate", "missing_document",
]
BENIGN = ["accent_stripped", "name_reordered", "uppercase", "middle_initial"]
COURSES = {
    "en": ["B.Sc. Computer Science", "B.A. Economics", "B.Tech. Electronics"],
    "fr": ["Licence d'informatique", "Licence d'économie", "BTS Électronique"],
    "de": ["B.Sc. Informatik", "B.A. Volkswirtschaft", "B.Eng. Elektrotechnik"],
    "es": ["Grado en Informática", "Grado en Economía", "Grado en Ingeniería Electrónica"],
}
INSTITUTIONS = {
    "en": ["Northfield College of Science", "Riverside University", "Lakeview Institute of Technology"],
    "fr": ["Université de Valbonne", "Lycée Jean Moulin", "Institut Supérieur de Lorient"],
    "de": ["Hochschule Rheinfeld", "Universität Waldberg", "Technische Hochschule Nordau"],
    "es": ["Universidad de Valdemar", "Instituto Politécnico Costa Azul", "Universidad del Norte"],
}


# ---------------------------------------------------------------- "hard" mode vocabulary
# Wordings that are NOT in config/languages.yaml: tests understanding of unseen labels.
HARD_LABELS = {
    "en": {"name": ["Name of the Candidate", "Applicant's Name", "Student Name"], "father_name": ["S/o", "Father / Guardian Name"],
           "dob": ["D.O.B.", "Born on"], "id_number": ["Card Number", "Aadhaar No."],
           "annual_income": ["Total family income per annum", "Yearly household income"],
           "issue_date": ["Dated", "Date of Issue of Certificate"], "valid_until": ["Valid upto", "Expiry date"],
           "institution": ["Name of the Institution", "School / College"], "course": ["Programme of study", "Class / Course"],
           "academic_year": ["Session", "Year of study"], "percentage": ["Aggregate Marks (%)", "Marks obtained (%)"]},
    "fr": {"name": ["Nom et prénoms du candidat", "Nom de l'élève"], "father_name": ["Nom du père ou du tuteur"],
           "dob": ["Né(e) le", "Date de naiss."], "id_number": ["N° de la carte", "Numéro de pièce d'identité"],
           "annual_income": ["Ressources annuelles du foyer", "Revenus de l'année"],
           "issue_date": ["Fait le", "Émis le"], "valid_until": ["Date d'expiration", "Valide jusqu'au"],
           "institution": ["Nom de l'établissement", "École"], "course": ["Filière suivie", "Diplôme préparé"],
           "academic_year": ["Année", "Session"], "percentage": ["Moyenne (%)", "Pourcentage obtenu"]},
    "de": {"name": ["Name, Vorname", "Familienname und Vorname"], "father_name": ["Vater / Erziehungsberechtigter"],
           "dob": ["Geb. am", "geboren am"], "id_number": ["Ausweis-Nr.", "Dokumentnr."],
           "annual_income": ["Einkünfte pro Jahr", "Jahreseinkommen des Haushalts"],
           "issue_date": ["Ausgestellt am", "Datum der Ausstellung"], "valid_until": ["Gültigkeit bis", "Ablaufdatum"],
           "institution": ["Name der Schule", "Hochschule / Schule"], "course": ["Studiengang / Klasse", "Fachrichtung"],
           "academic_year": ["Semester", "Schuljahr"], "percentage": ["Durchschnitt in Prozent", "Prozent gesamt"]},
    "es": {"name": ["Nombre y apellidos", "Apellidos, nombre"], "father_name": ["Padre o tutor"],
           "dob": ["Fecha nac.", "Nacido el"], "id_number": ["DNI", "N.º de documento"],
           "annual_income": ["Ingresos familiares anuales", "Renta anual del hogar"],
           "issue_date": ["Fecha de emisión", "Emitido el"], "valid_until": ["Fecha de caducidad", "Vence el"],
           "institution": ["Centro de estudios", "Nombre del colegio"], "course": ["Estudios cursados", "Carrera"],
           "academic_year": ["Curso académico", "Año académico"], "percentage": ["Nota media (%)", "Porcentaje obtenido"]},
}
HARD_TITLES = {
    "en": {"identity_proof": ["IDENTITY DOCUMENT"], "income_certificate": ["CERTIFICATE OF INCOME"],
           "academic_record": ["STATEMENT OF MARKS"], "bonafide_certificate": ["STUDY CERTIFICATE"]},
    "fr": {"identity_proof": ["CARTE NATIONALE D'IDENTITÉ"], "income_certificate": ["ATTESTATION DE RESSOURCES"],
           "academic_record": ["BULLETIN SCOLAIRE"], "bonafide_certificate": ["CERTIFICAT D'INSCRIPTION"]},
    "de": {"identity_proof": ["REISEPASS"], "income_certificate": ["NACHWEIS ÜBER DAS EINKOMMEN"],
           "academic_record": ["ZEUGNIS"], "bonafide_certificate": ["STUDIENBESCHEINIGUNG"]},
    "es": {"identity_proof": ["PASAPORTE"], "income_certificate": ["CONSTANCIA DE INGRESOS"],
           "academic_record": ["BOLETÍN DE CALIFICACIONES"], "bonafide_certificate": ["CERTIFICADO DE ESTUDIOS"]},
}


PROSE = {
    "en": {"hon": ["Mr.", "Ms.", "Shri", "Kumari"], "rel": ["son of", "daughter of", "S/o", "D/o"],
           "res": "residing at", "cities": ["Coimbatore, Tamil Nadu", "Pune, Maharashtra", "Leeds"],
           "income": "This is to certify that {hon} {name}, {rel} {fhon} {father}, {res} {city}, has an annual family income of {income}.",
           "bona": "This is to certify that {name} is a bonafide student of {institution}, studying {course} during the academic year {year}.",
           "fhon": ["Mr.", "Shri", ""]},
    "fr": {"hon": ["M.", "Mme"], "rel": ["fils de", "fille de"], "res": "demeurant à",
           "cities": ["Lyon", "Nantes", "Lille"], "fhon": ["M.", ""],
           "income": "Il est certifié que {hon} {name}, {rel} {fhon} {father}, {res} {city}, dispose d'un revenu annuel du foyer de {income}.",
           "bona": "Il est certifié que {name} est élève de {institution}, inscrit(e) en {course} pour l'année universitaire {year}."},
    "de": {"hon": ["Herr", "Frau"], "rel": ["Sohn von", "Tochter von"], "res": "wohnhaft in",
           "cities": ["Köln", "Leipzig", "Bremen"], "fhon": ["Herrn", ""],
           "income": "Hiermit wird bescheinigt, dass {hon} {name}, {rel} {fhon} {father}, {res} {city}, über ein jährliches Haushaltseinkommen von {income} verfügt.",
           "bona": "Hiermit wird bestätigt, dass {name} Studierende der {institution} im Studiengang {course} ist, Studienjahr {year}."},
    "es": {"hon": ["D.", "Dña."], "rel": ["hijo de", "hija de"], "res": "residente en",
           "cities": ["Sevilla", "Bilbao", "Valencia"], "fhon": ["D.", ""],
           "income": "Se certifica que {hon} {name}, {rel} {fhon} {father}, {res} {city}, tiene unos ingresos anuales del hogar de {income}.",
           "bona": "Se certifica que {name} es estudiante de {institution}, matriculado en {course} durante el año académico {year}."},
}


def _wrap(text: str, width: int = 88) -> list[str]:
    out, cur = [], ""
    for w in text.split():
        if len(cur) + len(w) + 1 > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


# ---------------------------------------------------------------- formatting
def fmt_date(d: date, lang: str) -> str:
    return {"de": d.strftime("%d.%m.%Y"), "es": d.strftime("%d-%m-%Y")}.get(lang, d.strftime("%d/%m/%Y"))


def fmt_amount(v: float, lang: str) -> str:
    s = f"{v:,.2f}"  # 185,000.00
    if lang == "en":
        return f"USD {s}"
    if lang == "fr":
        return s.replace(",", " ").replace(".", ",") + " €"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") + " €"


def fmt_pct(v: float, lang: str) -> str:
    return f"{v:.2f}%" if lang == "en" else f"{v:.2f}".replace(".", ",") + " %"


# ---------------------------------------------------------------- rendering
def render_pdf(path: Path, lang: str, doc_type: str, fields: dict, rng: random.Random, hard: bool = False) -> None:
    cfg = languages()[lang]
    c = canvas.Canvas(str(path), pagesize=A4)
    w, h = A4
    layouts = ["colon", "table", "colon_spaced"] + (["below", "grid", "below", "grid"] if hard else [])
    layout = rng.choice(layouts)
    if hard and doc_type in ("income_certificate", "bonafide_certificate") and rng.random() < 0.4:
        layout = "prose"
    x0 = rng.randint(55, 85)
    y = h - rng.randint(60, 90)

    c.setFont("Helvetica", 9)
    c.setFillColor(Color(0.55, 0.1, 0.1))
    c.drawString(x0, y, "SYNTHETIC SPECIMEN - NOT A REAL DOCUMENT")
    c.setFillColor(Color(0.1, 0.1, 0.1))
    y -= 22
    c.setFont("Helvetica", 11)
    c.drawString(x0, y, cfg["issuer"])
    c.drawRightString(w - x0, y, f"Ref. {rng.randint(100000, 999999)}")
    y -= 40
    c.setFont("Helvetica-Bold", rng.choice([17, 19, 21]))
    titles = HARD_TITLES[lang][doc_type] if hard and rng.random() < 0.7 else cfg["doc_titles"][doc_type]
    c.drawString(x0, y, rng.choice(titles))
    y -= 45

    def label_for(field):
        if hard and rng.random() < 0.75:
            return rng.choice(HARD_LABELS[lang][field])
        return rng.choice(cfg["fields"][field])

    size = rng.choice([11, 12])
    c.setFont("Helvetica", size)
    value_x = x0 + 230
    items = list(fields.items())
    if layout == "prose":  # the values are written inside sentences, like a real certificate letter
        P = PROSE[lang]
        f = dict(fields)
        if doc_type == "income_certificate":
            sent = P["income"].format(hon=rng.choice(P["hon"]), name=f.pop("name"), rel=rng.choice(P["rel"]),
                                      fhon=rng.choice(P["fhon"]), father=f.pop("father_name"), res=P["res"],
                                      city=rng.choice(P["cities"]), income=f.pop("annual_income")).replace("  ", " ")
        else:
            sent = P["bona"].format(name=f.pop("name"), institution=f.pop("institution"), course=f.pop("course"),
                                    year=f.pop("academic_year"))
        for line in _wrap(sent):
            c.drawString(x0, y, line)
            y -= 18
        y -= 20
        for field, value in f.items():  # remaining dates as "Label: value" lines at the bottom
            c.drawString(x0, y, f"{label_for(field)}: {value}")
            y -= 24
    elif layout == "grid":  # two columns, label (small, grey) above value
        col_w = (w - 2 * x0) / 2
        for i in range(0, len(items), 2):
            for j, (field, value) in enumerate(items[i:i + 2]):
                cx = x0 + j * col_w
                c.setFont("Helvetica", 9)
                c.setFillColor(Color(0.35, 0.35, 0.35))
                c.drawString(cx, y, label_for(field))
                c.setFillColor(Color(0.05, 0.05, 0.05))
                c.setFont("Helvetica-Bold", size)
                c.drawString(cx, y - 16, value)
                c.setStrokeColor(Color(0.75, 0.75, 0.75))
                c.rect(cx - 4, y - 22, col_w - 12, 36, stroke=1, fill=0)
            y -= 52
    else:
        for field, value in items:
            label = label_for(field)
            if layout == "table":
                c.setStrokeColor(Color(0.8, 0.8, 0.8))
                c.line(x0, y - 6, w - x0, y - 6)
                c.drawString(x0, y, label)
                c.drawString(value_x, y, value)
            elif layout == "colon_spaced":
                c.drawString(x0, y, f"{label} : {value}")
            elif layout == "below":
                c.setFont("Helvetica", 9)
                c.drawString(x0, y, label.upper() if rng.random() < 0.5 else label)
                c.setFont("Helvetica", size)
                c.drawString(x0 + rng.choice([0, 0, 12]), y - 15, value)
                y -= 12
            else:
                c.drawString(x0, y, f"{label}: {value}")
            y -= rng.choice([24, 28, 32])

    c.setFont("Helvetica-Oblique", 9)
    c.drawString(x0, 60, "SYNTHETIC SPECIMEN generated for research and evaluation only.")
    c.save()


def pdf_to_photo(pdf_path: Path, jpg_path: Path, rng: random.Random) -> int:
    """Simulate a phone photo: page on a background, perspective, uneven light, maybe rotated."""
    page = fitz.open(pdf_path)[0]
    pix = page.get_pixmap(dpi=150)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    W, H = int(w * 1.3), int(h * 1.25)
    bg = np.full((H, W, 3), [rng.randint(40, 110)] * 3, np.uint8)
    bg = cv2.add(bg, np.random.default_rng(rng.randint(0, 10**6)).integers(0, 25, (H, W, 3), dtype=np.uint8))
    j = lambda: rng.uniform(0.0, 0.06)  # noqa: E731
    ox, oy = (W - w) / 2, (H - h) / 2
    dst = np.float32([[ox + w * j(), oy + h * j()], [ox + w - w * j(), oy + h * j()],
                      [ox + w - w * j(), oy + h - h * j()], [ox + w * j(), oy + h - h * j()]])
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    warped = cv2.warpPerspective(img, m, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (W, H))
    out = np.where(mask[..., None] > 0, warped, bg)
    grad = np.linspace(rng.uniform(0.75, 0.9), 1.0, W, dtype=np.float32)[None, :, None]
    out = np.clip(out.astype(np.float32) * grad + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, out.shape), 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    rot = rng.choice([0, 0, 0, 90, 180, 270])
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if rot:
        out = cv2.rotate(out, codes[rot])
    cv2.imwrite(str(jpg_path), out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    pdf_path.unlink()
    return rot


def write_docx(path: Path, lang: str, doc_type: str, fields: dict, rng: random.Random) -> None:
    import docx  # python-docx
    cfg = languages()[lang]
    d = docx.Document()
    d.add_paragraph("SYNTHETIC SPECIMEN - NOT A REAL DOCUMENT")
    d.add_paragraph(cfg["issuer"])
    d.add_heading(rng.choice(HARD_TITLES[lang][doc_type] + cfg["doc_titles"][doc_type]), level=1)
    t = d.add_table(rows=0, cols=2)
    for field, value in fields.items():
        row = t.add_row().cells
        row[0].text = rng.choice(HARD_LABELS[lang][field] + cfg["fields"][field])
        row[1].text = value
    d.save(str(path))


def pdf_to_scan(pdf_path: Path, png_path: Path, rng: random.Random) -> None:
    """Rasterise and degrade: skew, noise, blur, uneven contrast."""
    page = fitz.open(pdf_path)[0]
    pix = page.get_pixmap(dpi=rng.choice([150, 200]), colorspace=fitz.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w).copy()
    angle = rng.uniform(-3.0, 3.0)
    m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1.0)
    img = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderValue=235)
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(4, 12), img.shape)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.0) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(str(png_path), img)
    pdf_path.unlink()


# ---------------------------------------------------------------- applicants
def make_applicant(rng: random.Random, app_date: date) -> dict:
    lang = rng.choice(LANGS)
    fk = Faker(FAKER_LOCALES.get(lang, "en_GB"))
    fk.seed_instance(rng.randint(0, 10**9))
    last = fk.last_name()
    inst_lang = rng.choice(LANGS)
    return {
        "home_lang": lang,
        "first": fk.first_name(),
        "last": last,
        "father": f"{fk.first_name_male()} {last}",
        "dob": app_date - timedelta(days=rng.randint(17 * 365, 24 * 365)),
        "id_number": f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.randint(1000000, 9999999)}",
        "income": round(rng.uniform(40000, 240000), -2),
        "issue_date": app_date - timedelta(days=rng.randint(20, 300)),
        "inst_lang": inst_lang,
        "institution": rng.choice(INSTITUTIONS[inst_lang]),
        "course_idx": rng.randrange(3),
        "year": f"{app_date.year}-{app_date.year + 1}" if app_date.month >= 7 else f"{app_date.year - 1}-{app_date.year}",
        "percentage": round(rng.uniform(61, 96), 2),
        "_faker": fk,
    }


def strip_accents(s: str) -> str:
    from unidecode import unidecode
    return unidecode(s)


def apply_benign(name: str, first: str, last: str, kind: str, fk: Faker) -> str:
    if kind == "accent_stripped":
        return strip_accents(name)
    if kind == "name_reordered":
        return f"{last.upper()}, {first}"
    if kind == "uppercase":
        return name.upper()
    if kind == "middle_initial":
        return f"{first} {fk.first_name()[0]}. {last}"
    return name


def build_application(idx: int, rng: random.Random, app_date: date, out: Path, scan_ratio: float,
                      hard: bool = False) -> dict:
    a = make_applicant(rng, app_date)
    fk = a["_faker"]
    full = f"{a['first']} {a['last']}"
    limit = scheme()["eligibility"]["income_limit"]

    # truth values per document (before formatting)
    docs = {
        "identity_proof": {"name": full, "dob": a["dob"], "id_number": a["id_number"]},
        "income_certificate": {
            "name": full, "father_name": a["father"], "annual_income": a["income"],
            "issue_date": a["issue_date"], "valid_until": a["issue_date"] + timedelta(days=365),
        },
        "academic_record": {
            "name": full, "dob": a["dob"], "institution": a["institution"],
            "academic_year": a["year"], "percentage": a["percentage"],
        },
        "bonafide_certificate": {
            "name": full, "institution": a["institution"], "course": COURSES[a["inst_lang"]][a["course_idx"]],
            "academic_year": a["year"], "issue_date": app_date - timedelta(days=rng.randint(5, 60)),
        },
    }
    # document language: mostly the applicant's language, sometimes mixed
    doc_lang = {}
    for dt in DOC_TYPES:
        if dt in ("academic_record", "bonafide_certificate"):
            doc_lang[dt] = a["inst_lang"]
        else:
            doc_lang[dt] = a["home_lang"] if rng.random() < 0.7 else rng.choice(LANGS)

    planted, benign = [], []
    if rng.random() < 0.5:
        n_err = 1 if rng.random() < 0.75 else 2
        pool = ERROR_TYPES[:]
        rng.shuffle(pool)
        for err in pool[:n_err]:
            if err == "missing_document":
                dt = rng.choice(["income_certificate", "academic_record", "bonafide_certificate"])
                if dt not in docs:
                    continue
                # do not remove a document another planted error depends on
                if any(p.get("doc_type") == dt for p in planted):
                    continue
                docs.pop(dt)
                planted.append({"type": err, "doc_type": dt})
            elif err == "name_mismatch":
                cands = [d for d in ("income_certificate", "academic_record", "bonafide_certificate") if d in docs]
                dt = rng.choice(cands)
                other = fk.last_name()
                while other == a["last"]:
                    other = fk.last_name()
                docs[dt]["name"] = f"{a['first']} {other}"
                planted.append({"type": err, "doc_type": dt, "field": "name"})
            elif err == "dob_mismatch" and "academic_record" in docs:
                docs["academic_record"]["dob"] = a["dob"] + timedelta(days=rng.choice([-1, 1]) * rng.randint(40, 700))
                planted.append({"type": err, "doc_type": "academic_record", "field": "dob"})
            elif err == "institution_mismatch" and "bonafide_certificate" in docs and "academic_record" in docs:
                others = [i for i in INSTITUTIONS[a["inst_lang"]] if i != a["institution"]]
                docs["bonafide_certificate"]["institution"] = rng.choice(others)
                planted.append({"type": err, "doc_type": "bonafide_certificate", "field": "institution"})
            elif err == "income_exceeds_limit" and "income_certificate" in docs:
                docs["income_certificate"]["annual_income"] = round(rng.uniform(limit * 1.05, limit * 2), -2)
                planted.append({"type": err, "doc_type": "income_certificate", "field": "annual_income"})
            elif err == "expired_certificate" and "income_certificate" in docs:
                iss = app_date - timedelta(days=rng.randint(420, 900))
                docs["income_certificate"]["issue_date"] = iss
                docs["income_certificate"]["valid_until"] = iss + timedelta(days=365)
                planted.append({"type": err, "doc_type": "income_certificate", "field": "issue_date"})

    # benign name variants that a good system must NOT flag
    if rng.random() < 0.4:
        dt = rng.choice([d for d in docs if d != "identity_proof"])
        if not any(p.get("doc_type") == dt and p.get("field") == "name" for p in planted):
            kind = rng.choice(BENIGN)
            docs[dt]["name"] = apply_benign(docs[dt]["name"], a["first"], a["last"], kind, fk)
            benign.append({"type": kind, "doc_type": dt})

    app_id = f"APP-{idx:04d}"
    folder = out / app_id
    folder.mkdir(parents=True, exist_ok=True)
    order = list(docs.keys())
    rng.shuffle(order)
    files = []
    for n, dt in enumerate(order, 1):
        lang = doc_lang[dt]
        vals = docs[dt]
        shown = {}
        truth = {}
        for f, v in vals.items():
            if isinstance(v, date):
                shown[f], truth[f] = fmt_date(v, lang), v.isoformat()
            elif f == "annual_income":
                shown[f], truth[f] = fmt_amount(v, lang), v
            elif f == "percentage":
                shown[f], truth[f] = fmt_pct(v, lang), v
            else:
                shown[f], truth[f] = str(v), str(v)
        pdf = folder / f"doc{n}.pdf"
        entry = {"doc_type": dt, "language": lang, "truth": truth, "page_start": 1}
        r = rng.random()
        if hard and r < 0.12:
            write_docx(folder / f"doc{n}.docx", lang, dt, shown, rng)
            entry.update(file=f"doc{n}.docx", format="docx")
        else:
            render_pdf(pdf, lang, dt, shown, rng, hard)
            if hard and r < 0.40:
                rot = pdf_to_photo(pdf, folder / f"doc{n}.jpg", rng)
                entry.update(file=f"doc{n}.jpg", format="photo", rotation=rot)
            elif rng.random() < scan_ratio:
                pdf_to_scan(pdf, folder / f"doc{n}.png", rng)
                entry.update(file=f"doc{n}.png", format="scan")
            else:
                entry.update(file=f"doc{n}.pdf", format="pdf")
        files.append(entry)

    # hard mode: sometimes two documents arrive merged in ONE pdf
    pdfs = [f for f in files if f["format"] == "pdf"]
    if hard and len(pdfs) >= 2 and rng.random() < 0.35:
        a, b = pdfs[0], pdfs[1]
        merged = fitz.open()
        for f in (a, b):
            src = fitz.open(folder / f["file"])
            merged.insert_pdf(src)
            src.close()
        merged.save(folder / "bundle.pdf")
        (folder / a["file"]).unlink()
        (folder / b["file"]).unlink()
        a.update(file="bundle.pdf", page_start=1, format="merged_pdf")
        b.update(file="bundle.pdf", page_start=2, format="merged_pdf")

    (folder / "application.json").write_text(json.dumps(
        {"application_id": app_id, "application_date": app_date.isoformat()}, indent=2))
    return {"application_id": app_id, "application_date": app_date.isoformat(),
            "files": files, "planted_errors": planted, "benign_variants": benign}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--scan-ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--application-date", default="2026-12-01")
    ap.add_argument("--hard", action="store_true",
                    help="unseen label wordings/titles, new layouts, phone photos, rotations, DOCX, merged PDFs")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    app_date = date.fromisoformat(args.application_date)
    labels = [build_application(i + 1, rng, app_date, out, args.scan_ratio, args.hard) for i in range(args.n)]
    (out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False))

    n_docs = sum(len(l["files"]) for l in labels)
    n_err = sum(len(l["planted_errors"]) for l in labels)
    print(f"{args.n} applications, {n_docs} documents, {n_err} planted errors -> {out}")


if __name__ == "__main__":
    main()
