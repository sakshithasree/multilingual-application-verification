# Agentic Multilingual Application Verification and Evidence Intelligence System

An adaptive, **template-independent**, multilingual document-understanding engine. It reads
unfamiliar real-world documents in **any layout or format**, identifies information from its
**meaning and context** (not fixed positions), turns it into structured, verifiable data with
**evidence for every value**, cross-checks an applicant's documents, and produces an explainable
report for a human reviewer.

**It never approves or rejects an application. It says when something is missing or uncertain
instead of inventing an answer, and the final decision stays with the reviewer.**

Windows quick start: see **`START_HERE.txt`** (double-click `setup.bat`, then `run.bat`).

---

## 1. What it does

| Requirement | How the system does it |
|---|---|
| Any format | PDF (digital or scanned, multi-page, several documents merged in one PDF, split automatically), JPG/PNG/TIFF scans and phone photos, DOCX, HEIC |
| Messy images | phone photos flattened (perspective), sideways or upside-down pages rotated, denoise, deskew, quality warnings (blurry / dark / low contrast) |
| Any layout | labels understood by meaning; values found to the right, below, above (caption-under-the-line forms), in table cells, or inside sentences |
| Any wording or language | concept vocabulary in English, French, German and Spanish (e.g. "Name of the Candidate", "Apellidos y nombre", "S/o", "D.O.B.", "Né(e) le", "Total family income per annum"); new languages are configuration only |
| Context understanding | "Ms. Priya Kumar, daughter of Mr. Ravi Kumar, residing at Coimbatore, has an annual family income of Rs. 1,80,000" gives name, father's name, address and income |
| Two-level extraction | **dynamic**: everything on the document ("All information found"); **targeted**: the fields the verification rules need |
| Evidence and honesty | every value keeps its page, text line, box and confidence; AI answers must cite OCR line numbers and are checked against them; values that are not on the page are flagged, never silently accepted |
| Verification | names (accent, order and initial tolerant, honorifics ignored), date of birth, institution, income limit, certificate validity, missing documents, format checks (e.g. Aadhaar Verhoeff checksum) |
| Human in the loop | reviewers confirm or dismiss findings and correct values; findings are recomputed; the system learns new label wordings |

## 2. Architecture

```
Upload (any format)
   │
   ▼
[Agent 1] Document Reading ─ ingest: load → flatten photo → fix rotation → quality check
   │                         → denoise/deskew/binarise → OCR (PaddleOCR or Tesseract)
   │                         → words with boxes → rows → segments
   │                         → classify each page (title → heading words weighted by text size
   │                           → fields present → LLM) → split merged PDFs → detect language
   ▼
[Agent 2] Information Extraction ── targeted fields, from independent extractors:
   │     vision  : multimodal LLM reads page images + numbered OCR lines, cites line ids
   │     layout  : meaning-based labels + position search (right / below / above / cell)
   │     context : values inside sentences (son/daughter of, residing at, income of ...)
   │     rules   : "Label: value" with known label wordings
   │   → REFEREE: groups equivalent answers, agreement raises confidence, conflict lowers it,
   │     format checks, grounding (the value must really be on the page)
   │   + dynamic facts: everything found (LLM facts + every "Label: value" pair)
   ▼
[Agent 3] Cross-Document Verification ── mismatches, eligibility, validity, missing documents
   │ findings?
   ▼
[Agent 4] Evidence Investigation ── recovers misread labels, zooms into uncertain fields and asks
   │                                 the LLM again (never overwrites with ungrounded answers),
   │                                 majority analysis (which document is the odd one out)
   ▼
[Agent 5] Report Generation ── explainable JSON + Markdown, needs-review flags
   │
   ▼
FastAPI + SQLite/PostgreSQL ── React dashboard: evidence highlighted on the page, confirm or
                               dismiss findings, correct values (system learns), all facts
```

Orchestrated with **LangGraph** (falls back to a plain sequential runner if it isn't installed).

| Folder / file | Contents |
|---|---|
| `app/ingest.py` | any-format loading, photo flattening, rotation, quality, OCR |
| `app/layout.py` | segments and geometric label-to-value pairing |
| `app/semantic.py` + `config/field_concepts.yaml` | meaning-based label understanding |
| `app/context.py` | values inside sentences; generic fact discovery |
| `app/vision.py` | multimodal LLM (Gemini, OpenAI-compatible incl. Ollama Qwen3-VL, Anthropic) |
| `app/agents/` | reader, extractor, **referee**, verifier, investigator, reporter |
| `app/validators.py` | format checks |
| `app/learning.py` | reviewer corrections, learned labels, examples for the LLM |
| `config/languages.yaml`, `config/scheme.yaml` | languages; scheme rules and thresholds |
| `data_gen/` | synthetic multilingual generator (normal and `--hard` mode) |
| `eval/` | evaluation: synthetic, hard set, real forms (XFUND) |

## 3. Choosing the AI model (LLM)

The system works **offline without any LLM** (layout + context + rules extractors). An LLM makes it
much stronger on unusual layouts, handwriting and free text. Configure in `.env` (copy `.env.example`):

| Option | Privacy | Notes |
|---|---|---|
| **Qwen3-VL via Ollama** (`ollama pull qwen3-vl:4b`, or `:2b` for 8 GB RAM, `:8b` with a GPU) | documents stay on your computer | recommended for real applicant data |
| **Gemini** (`VISION_PROVIDER=gemini`, model `gemini-flash-latest`) | images sent to Google | strong accuracy, free tier |
| **GPT multimodal** (`VISION_PROVIDER=openai`) or **Claude** (`anthropic`) | images sent to provider | strong accuracy |

`VISION_MODE=always` (default when configured): the LLM reads every document and the offline
extractors act as independent cross-checks. `fallback`: the LLM is called only when the offline
extractors miss something, disagree or fail a format check (cheaper and faster).

**Grounding:** the LLM must cite the OCR line ids for every value. If the value is not on those lines,
the system searches the document; if it is nowhere in the text (for example handwriting OCR missed,
or an invented value), it is kept only as a low-confidence alternative marked
"not found in the text – check", and never overwrites values that are found on the page.

## 4. Running it

```
python -m pip install -r requirements.txt        # run
python -m pip install -r requirements-dev.txt    # optional: LangGraph, generator, tests, PostgreSQL
python -m uvicorn app.api:app --port 8000        # http://localhost:8000   (API docs: /docs)
python -m pytest -q                              # 19 tests
```
Tesseract is found automatically (PATH, the default Windows folder, or `TESSERACT_CMD`). For better
OCR install PaddleOCR (`pip install paddlepaddle paddleocr`).

## 5. Evaluation

### 5.1 Hard synthetic set: unseen wordings and layouts
`python -m data_gen.generate --n 120 --out data/hard --seed 21 --hard --scan-ratio 0.25`
creates 120 applications (about 470 documents) with **label wordings and titles that are NOT in
the configuration**, layouts with values below or in two-column grids, **paragraph-style
certificates**, **phone photos** (perspective, uneven light, 90/180/270° rotations), **DOCX** files
and **two documents merged in one PDF**. About half the applications have planted errors, and many have
harmless name variants that must not be flagged.

`python -m eval.evaluate --data data/hard --extractors rules` (old system) vs `rules,layout,context` (new, offline):

| Metric | Old system (rules only) | New engine (offline: layout + context + rules) |
|---|---|---|
| Field extraction accuracy (average of languages) | 20% | **92%** |
| ... phone photos | 16% | **84%** |
| ... scans | 16% | **94%** |
| ... DOCX | 52% | **99%** |
| ... merged PDFs (split automatically) | 15% | **99%** |
| Document type identification | 100% | 100% |
| Discrepancy detection P / R / F1 | 0.28 / 0.30 / 0.29 | **0.81 / 0.95 / 0.88** |
| False alarms on error-free applications | 42% | **10%** |
| False alarms on harmless name variants | 43% | **4%** |

The weakest remaining type is institution mismatch (precision 0.44): some institution names are
misread or paired with the wrong text, which produces false mismatches. This is a target for the
LLM extractor and for human review.

### 5.2 Real forms: XFUND (150 human-annotated forms, French / German / Spanish)
`python -m eval.xfund_eval --download --langs fr de es --workers 2`

Real forms with **handwritten values** and many layouts. "Located" means the extractor pointed to the
right place on the page, whatever OCR read there. "Exact" means the text also matches.

| Metric (Tesseract OCR) | French | German | Spanish | All |
|---|---|---|---|---|
| OCR word F1 vs human transcription | 0.85 | 0.94 | 0.93 | **0.91** |
| OCR character error rate (with / without preprocessing) | 26% / 28% | 11% / 11% | 18% / 18% | **19%** / 20% |
| Label→value exact, old text-order method | 16% | 41% | 31% | 28% |
| Label→value exact, new position-based method | 27% | 51% | 48% | **40%** |
| Value not on label's line, old (located) | 18% | 30% | 19% | 22% |
| Value not on label's line, new (located) | 33% | 44% | 30% | **35%** |
| Located, combined (same-line value if any, else position) | 54% | 55% | 47% | **52%** |
| Language identification | 100% | 92% | 94% | **95%** |

Interpretation: OCR reads about 91% of words on real forms. Offline label-to-value pairing on real,
handwritten forms reaches roughly 40–50%, which is exactly where the **multimodal LLM** is needed:
it reads handwriting from the image and understands layout as a person does. XFUND contains general
business forms, so this measures the engine on real layouts, not the scholarship fields.

### 5.3 Standard synthetic set (held-out, 50% scans)
100 applications, 392 documents, standard layouts with 50% noisy scans: discrepancy detection
P/R/F1 **0.98 / 1.00 / 0.99**, false alarms on error-free applications **2%**, field accuracy
100% (PDF) / 98% (scans). Baseline (single-language template OCR + exact rules): F1 0.17.

### 5.4 LLM extractor
This development environment could not reach any LLM service, so the LLM path was tested end-to-end
with a stand-in OpenAI-compatible server. That test covered request format, two-level output,
line-cited grounding, catching a wrong citation, flagging an invented value, and the referee and
crop re-ask. **Its accuracy must be measured on your machine:** set up `.env`, then run
`python -m eval.evaluate --data data/hard --extractors rules,layout,context,vision` and compare.

### 5.5 Honest limitations
- All synthetic results come from data generated by this project. Real certificates (stamps,
  handwriting, unusual scripts) will score lower; XFUND shows real-layout performance.
- Without an LLM, handwriting and very unusual phrasing are the weak points.
- Indic scripts: add the language block and an OCR model (PaddleOCR has Tamil, Hindi, Telugu ...).
- Rules and vocabularies were improved while looking at errors on the development sets; the XFUND
  German and Spanish forms and the held-out sets were not used for tuning.

## 6. Configuration
- `config/scheme.yaml`: required documents, fields per document, cross-checks, income limit,
  thresholds.
- `config/field_concepts.yaml`: words that define each field's meaning; add words or languages here.
- `config/languages.yaml`: document titles and label wordings per language.
- `config/learned_labels.yaml`: created automatically from reviewer corrections.

## 7. API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | OCR engine, extractors, LLM status, languages |
| POST | `/api/applications` | upload files (multipart `files`) and run the pipeline |
| GET | `/api/applications`, `/api/applications/{id}` | list / report |
| GET | `/api/applications/{id}/report.md` | Markdown report |
| POST | `/api/applications/{id}/decisions` | reviewer confirms / dismisses a finding |
| POST | `/api/applications/{id}/fields` | reviewer corrects a value (findings recomputed, label learned) |
| GET | `/api/applications/{id}/documents/{doc}/pages/{n}` | page image |

Datasets: XFUND is CC BY-NC-SA 4.0 (cite Xu et al., ACL Findings 2022). Every synthetic document is
stamped "SYNTHETIC SPECIMEN" and uses invented issuers.
