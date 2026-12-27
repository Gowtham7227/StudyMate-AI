# StudyMate AI — Phase AC Educational Defect Closure & Benchmark Expansion Report

> **Governance Statement:** Phase AC resolves parser, TTS punctuation, >25 MB streaming, and Telangana SCERT discovery engineering defects verified against deterministic offline tests and disposable SQLite empirical PDF audits. **StudyMate AI is NOT educationally certified or production-approved.** Live pedagogical explanation nuance, live reasoning, and Telugu OCR glyph validation remain `PENDING_HUMAN_REVIEW`, all audited official textbooks remain strictly at `awaiting_verification` / `pending_verification`, and zero human educator approvals were fabricated.

---

## 1. Defect Closure Summary (From Phase AB Defect Register)

Updated Register: [`PHASE_AB_DEFECT_REGISTER.xlsx`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/docs/PHASE_AB_DEFECT_REGISTER.xlsx) (`6 FIXED_VERIFIED`, `1 PENDING_HUMAN_REVIEW`, `1 OPEN`):

| Defect ID | Previous Status | Phase AC Status | Verified Change & Measured Evidence |
|---|---|---|---|
| **DEF-02** [High] | `PENDING_HUMAN_REVIEW` | **`FIXED_VERIFIED`** | Fixed small-caps horizontal `BT`/`ET` row joining (`_PDF_POSITIONED_OP_RE`), standalone multi-line `CHAPTER N` -> Title parsing, Telangana `INDEX -> Name of the Chapter` parsing, and preamble/exercise (`(AS1)`, `[ ]`, imperative prompts, State Song) anti-noise guards in [`curriculum_ingestion_service.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/services/curriculum_ingestion_service.py) and [`textbook_knowledge_service.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/services/textbook_knowledge_service.py). Re-verified on real PDFs: AP Cl9 Maths Sem 2 **`6/6`**, AP Cl9 Physics Sem 1 **`5/5`** (down from 34 bogus headings), AP Cl10 Maths Sem 1 **`7/7`** (`1,765` passages, `0` garbled), and TS Cl9 Physics EM **`12/12`** (down from 80 bogus State-Song/exercise hits). |
| **DEF-05** [Low] | `OPEN` | **`FIXED_VERIFIED`** | Fixed display LaTeX (`$$...$$` / `\[...\]`) boundary handling and leading punctuation trimming in [`speech_cleaner.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/services/speech_cleaner.py). Verified with English, Telugu, and Tanglish tests alongside all `55` speech/rendering tests. |
| **DEF-07** [Medium] | `PENDING_HUMAN_REVIEW` | **`PENDING_HUMAN_REVIEW`** | Investigated live PDF fonts across AP & TS SCERT PDFs (`Priyaanka`, `PriyaankaBold`, `PallaviBold`, `BapuBold`, `Natyamayuri`, `ANUIGE+Montserrat-Bold`, plus TS SCERT `fonts.rar` notice). Subsetted CID glyph IDs are unsafe for deterministic Unicode decoding. Implemented font detection (`detect_legacy_indic_fonts`), `errors='replace'` byte preservation + `\ufffd` / `non_math_latin1 >= 1` garble filtering (`0` leaked mojibake passages), automatic `OCRAdapter` routing when configured, and blocking warning `legacy_telugu_font_requires_ocr_review`. Remains `PENDING_HUMAN_REVIEW` until Telugu OCR + educator sign-off run on legacy-font headings. |
| **DEF-08** [Medium] | `OPEN` | **`OPEN`** | Kept global `MAX_DOCUMENT_BYTES = 25 MB` unchanged while adding opt-in bounded disk streaming (`BoundedStreamingPDFDownloader`, `LargePDFStreamConfig`, incremental sliding-window `PDFTextExtractor.extract_from_file_chunked`, SHA-256 + duplicate blocking, HTTP `206` Range resume, and `200 OK` restart guard). Live-verified on **`AP SCERT Class 9 Biological Science (27.91 MB / 29,265,891 bytes, SHA-256 0f71d7fba557...)`**: standard ingestion rejected (`27.91 MB > 25 MB`) while streamed ingestion succeeded (`awaiting_verification`, `423` passages). Also verified TS SCERT discovery (`232` direct PDFs + `18` Syllabus PDFs). Remains `OPEN` for full >100 MB AP corpus batching, `136` external TS Google Drive mirrors, and `2` upstream 404 AP Urdu links. |

Previously verified Phase AB fixes **`DEF-01`**, **`DEF-03`**, **`DEF-04`**, and **`DEF-06`** remain `FIXED_VERIFIED` and regression-tested.

---

## 2. Telangana SCERT Discovery Investigation (AC5)

Session-aware investigation against `https://scert.telangana.gov.in/` revealed:
1. ASP.NET `DisplayContent.aspx?encry=ammkNW4/gx+NeApstGPX+A==` (`eTextBooks`) and `encry=Z+4YBPX+caUE5uiQSu6xdg==` (`Syllabus`) redirect back to `Home.aspx` without an established session cookie and `Referer: https://scert.telangana.gov.in/` header.
2. Implemented `OfficialSourceDiscovery.discover_ts_scert_catalog_with_session()`, `parse_ts_scert_ebooks_html()`, and `parse_asp_net_webforms_state()` in [`curriculum_ingestion_service.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/services/curriculum_ingestion_service.py) with explicit `scert.telangana.gov.in` domain checks and bounded postback caps (`max_postbacks`).
3. **Measured Live Results:**
   - `Home` HTTP `200`, `eTextBooks` HTTP `200`, `Syllabus` HTTP `200`, `__VIEWSTATE` present (`31` `__doPostBack` controls detected, tested `ctl00$btnRandom` -> HTTP `200` on `scert.telangana.gov.in`).
   - Discovered **`368`** textbook catalog entries: **`232` direct `scert.telangana.gov.in` PDFs** (`is_official_domain=True`, including Class 9 & 10 Physical Science, Biological Science, Social Part-2, and Telugu FL) and **`136` external `drive.google.com` links** (`is_official_domain=False`, honestly excluded from allowlisted ingestion rather than fabricating `.gov.in` URLs), plus **`18` official Syllabus PDFs**.

---

## 3. AC6 & AC7 Empirical Verification & Benchmark Parity

- **AC6 Deterministic Benchmark Suite ([`test_phase_ac_defect_closure.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/tests/test_phase_ac_defect_closure.py)):** Added independent Python/Fraction checks for AP/TS Class 9–10 Mathematics (Heron's formula `Area = 6.0`, Linear equations, Quadratic `2x^2 - 7x + 3 = 0 -> {3, 0.5}`) and Science (Kinematics `s = ut + 1/2at^2` unit enforcement, Stoichiometry `H2O=18, CO2=44`, Ohm's Law `12V / 4ohm = 3 A`).
- **AC7 Extracted Passage vs PyMuPDF (`fitz`) Live Parity Check (Unpromoted Disposable DB):**
  - **AP Class 9 Maths Sem 2** (`238` fitz pages / `346` streams): **`6/6` chapters**, **`811` clean passages**, `Surface area of a sphere`, `Heron`, `TRIANGLES`, `QUADRILATERALS` confirmed present with `0` garbled rows.
  - **AP Class 9 Physical Science Sem 1** (`150` fitz pages / `201` streams): **`5/5` chapters**, **`775` clean passages**, `MATTER IN OUR SURROUNDINGS`, `v = u + at`, `ATOMS AND MOLECULES` confirmed present.
  - **TS Class 9 Physical Science EM** (`242` fitz pages / `244` streams): **`12/12` chapters**, **`2,081` clean passages**, `Matter around us`, `Laws of motion`, `Refraction of light`, `1 km= 1000 m` confirmed present.
  - *Honest Limitation:* `ExtractedPage.page_number` currently tracks extracted PDF content-stream order (`streams`), which matches physical pages closely on flat-stream PDFs (`244` vs `242` on TS Cl9 Physics) and shifts when Form XObjects split a page (`346` vs `238` on AP Cl9 Maths Sem 2); `AP Cl9 Maths Sem 1` custom-CID `Montserrat` TOC headings remain `ocr_uncertain=True` rather than guessed.
