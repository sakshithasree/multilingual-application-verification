# Real-world evaluation of AppVerify

**Owner:** Akshaya B (Team 8)
**Status:** harness working with PaddleOCR on Windows; quick runs done, full runs pending

## 1. Why

All earlier AppVerify results come from synthetic documents that the rules were tuned on.
This part measures how the **Reader** and **Extractor** agents behave on **real scans and
photos** they have never seen, in all the languages the app supports. No public dataset
contains real scholarship applications (personal data), so the Verifier and Investigator
are not covered here (see section 7).

## 2. What I added

| Area | Work |
|---|---|
| Evaluation harness | Scripts that score OCR, language ID, document typing and label->value extraction on four public datasets |
| Datasets | XFUND (fr, de, es, pt), FUNSD (en), MIDV-2020 (Spanish ID card), BID (Brazilian ID documents) |
| New language | Portuguese (`pt`) as a **reading-only** language in `config/languages.yaml` (labels and titles for Brazilian documents); the generator still creates only en/fr/de/es, and results on `samples` are unchanged |
| PaddleOCR 3.8 compatibility | Fixed four problems that stopped PaddleOCR from running on Windows (section 5) |
| Tests | `tests/test_realworld.py` (7 tests); whole suite: 12 passed |

### Files

| File | New / changed | Purpose |
|---|---|---|
| `eval/realworld_common.py` | new | Shared helpers: OCR in the same way as the Reader agent, box rotation after deskew, character error rate, value comparison |
| `eval/realworld_xfund.py` | new | XFUND + FUNSD evaluation, results table, per-language list of form questions |
| `eval/realworld_midv.py` | new | MIDV-2020 identity documents (template / scan / photo) |
| `eval/realworld_bid.py` | new | BID Brazilian ID documents, per class and side |
| `tests/test_realworld.py` | new | Unit tests for the helpers and parsers |
| `REALWORLD_TESTING.md` | new | How to download each dataset, run, and read the columns |
| `docs/REALWORLD_EVALUATION.md` | new | This report |
| `config/languages.yaml` | changed | Added `pt` block |
| `data_gen/generate.py` | changed | Generates only languages that have generator data |
| `app/ocr.py` | changed | PaddleOCR 3.8 settings (section 5) |

## 3. What is measured

| Metric | Meaning |
|---|---|
| OCR word recall | Labelled words read correctly at the right place on the page |
| Entities read / mean entity CER | Text blocks read with at most 10% character errors / average character error rate |
| Language ID | Reader agent names the right language |
| Wrongly typed as an application document | An unrelated real form classified as ID / income / academic / bonafide (should be 0%) |
| Label->value pairs | Form questions that are exactly one of our configured labels, with a labelled answer |
| Extraction exact (perfect text / our OCR) | Extractor rules on the true text vs. end to end on the scan; separates rule errors from OCR errors |
| Value merged with neighbour | Right value found but with the next field on the same row glued on |

## 4. Results so far

Engine: PaddleOCR 3.8 (PP-OCRv5 server detection, Latin mobile recognition), CPU, with preprocessing.

| Dataset | Forms | OCR word recall | Entities read | Mean entity CER | Language ID | Wrongly typed | Label->value pairs | Extraction exact (OCR) | s / form |
|---|---|---|---|---|---|---|---|---|---|
| XFUND fr | 3 | 96.4% | 87.8% | 3.9% | 100% | 0% | 1 | 100% | 23.7 |
| FUNSD en | 10 | 73.7% | 52.6% | 18.9% | 100% | 0% | 0 | - | 13.2 |
| XFUND fr, de, es, pt | 10 each | TODO | | | | | | | |
| FUNSD en, no preprocessing | 10 | TODO | | | | | | | |
| Full run (50 per language) | 50 each | TODO | | | | | | | |

### First findings

1. **Reading is strong on clean real scans.** French forms: 96% of words and 88% of text
   blocks read correctly, correct language every time, no false document types.
2. **Old, low-resolution scans are much harder.** FUNSD (1980s-90s faxes and photocopies) drops to
   74% word recall and 19% character errors. Next check: whether our denoise/binarise step
   removes faint text (`--raw` run).
3. **Label coverage is the main gap.** Only 1 of the questions on 3 French forms matched one of
   our configured labels, and none on 10 English forms. Real forms word fields differently
   ("Nom", "Prénom", "Apellidos" ...). The `eval/realworld/xfund_keys_<lang>.csv` files list every
   real question with a hint of which field it looks like; adding the frequent ones to
   `languages.yaml` and re-running gives a before/after result.
4. **Known limitation confirmed in tests:** two fields on one printed row are read as one line,
   so the first value carries the second field with it ("Value merged with neighbour").

## 5. PaddleOCR on Windows: problems found and fixed

| Problem | Symptom | Fix in `app/ocr.py` |
|---|---|---|
| PaddleOCR 3.x has no `latin` language code | `No models are available for lang='latin'`, silent fallback to Tesseract | Use `fr`, which loads the shared Latin-script model (reads en, fr, de, es, pt) |
| PaddleOCR 3.8 defaults to the newer PP-OCRv6 models, newer than `paddlepaddle` 3.2.2 | First runs exited with no error (cause later traced to image size, see next row) | Pin `ocr_version="PP-OCRv5"`, the generation known to work with 3.2.2; PP-OCRv6 not re-tested |
| Full-resolution pages sent to the detector | Python exits with no error on real scans (small images worked) | `text_det_limit_type="max"`, `text_det_limit_side_len=1600` (boxes still come back in page coordinates) |
| Page unwarping and orientation models on by default | Slower, and unwarping moves text boxes away from the real page | `use_doc_orientation_classify=False`, `use_doc_unwarping=False`, `use_textline_orientation=False` |

With the size limit in place, oneDNN (`enable_mkldnn=True`) works and cuts the time per form
from 83 s to 24 s with identical results. Environment notes: `paddlepaddle==3.2.2` (3.3 has a
CPU bug), and only one OpenCV package installed (`opencv-contrib-python==4.10.0.84`, which
PaddleX requires; having `opencv-python-headless` as well breaks `cv2`).

## 6. How to run

```powershell
$env:OCR_ENGINE="paddle"
python -m eval.realworld_xfund --download --limit 10      # fr, de, es, pt + FUNSD, ~25 min
python -m eval.realworld_xfund --langs en --limit 10 --raw   # without preprocessing
python -m eval.realworld_xfund                            # full: 50 forms per language, ~2 h
python -m eval.realworld_bid  --data <BID folder> --inspect
python -m eval.realworld_midv --data <MIDV-2020 folder> --inspect
```

Results: `eval/realworld/xfund_results.md` (table), `.json` (every form), `xfund_keys_<lang>.csv`.
If FUNSD fails with `UnicodeDecodeError`, delete `data/realworld/funsd/__MACOSX` (macOS
copies in the zip). Full details: `REALWORLD_TESTING.md`.

## 7. Limitations and next steps

- These datasets are real documents but not scholarship applications and contain no planted
  discrepancies, so they do not measure the Verifier or Investigator.
- Next: full runs; `--raw` comparison; add frequent real labels from the keys CSVs and
  re-run (before/after); BID run for Portuguese ID documents; a small print-and-photograph
  set of our held-out applications to test all five agents on real captures.

## 8. Datasets and licences

| Dataset | Source | Licence |
|---|---|---|
| XFUND | https://github.com/doc-analysis/XFUND | CC BY-NC-SA 4.0 |
| FUNSD | https://guillaumejaume.github.io/FUNSD/ | Non-commercial research |
| MIDV-2020 | https://l3i-share.univ-lr.fr/MIDV2020/midv2020.html | Licence form |
| BID | https://github.com/ricardobnjunior/Brazilian-Identity-Document-Dataset | Not stated; cite the SIBGRAPI 2020 paper |

The datasets are downloaded into `data/realworld/` and are **not** committed (see `.gitignore`).
