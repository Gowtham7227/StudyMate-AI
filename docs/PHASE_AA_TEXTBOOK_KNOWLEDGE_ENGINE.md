# StudyMate AI — Phase AA: Official Textbook Knowledge & Retrieval Engine

## 1. Objective & Architecture Scope

Phase AA builds a verified, curriculum-isolated textbook knowledge and passage retrieval layer integrated cleanly into StudyMate AI's relational SQLAlchemy database, Phase Q ingestion pipeline, seven-agent LangGraph runtime, and AP/Telangana student onboarding.

- **Zero External Vector Databases or Paid Embedding APIs:** Pure-Python SQL-filtered BM25/TF retrieval with bilingual English, Telugu Unicode, and Tanglish query expansion operates directly on `textbook_passages` (`rev_0008_textbook_knowledge_engine.py`) across SQLite and PostgreSQL.
- **Strict State & Board Isolation:** Andhra Pradesh (`andhra_pradesh`: `ap_ssc`, `ap_intermediate`) and Telangana (`telangana`: `ts_ssc`, `ts_intermediate`) documents and retrieved passages remain strictly partitioned and never cross-contaminate.
- **Human Verification Gate Preserved:** Automated extraction always lands at `awaiting_verification` / `pending_verification`; unverified, rejected, or superseded passages are excluded from student search (`GET /api/v1/curriculum/passages/search`) and tutor agent prompts.

---

## 2. Official Source Discovery Findings (AA1)

Only allowlisted official public domains are permitted:
- **Andhra Pradesh SCERT:** `https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual` (live scan discovered direct `downloadBooks` PDF URLs across Classes 1–10; `OBSERVED_OFFICIAL_TEXTBOOK_MANIFEST` records Class 9–10 Maths, Physical Science, Biological Science, and Social Studies links).
- **AP Intermediate (BIEAP):** `https://bieap.apcfss.in/`
- **Telangana SCERT:** `https://scert.telangana.gov.in/` (`Displaycontent.aspx?encry=ammkNW4/gx+NeApstGPX+A==` `eTextBooks` returns HTTP `200` via ASP.NET WebForms `__doPostBack` viewstate navigation without static `.pdf` `href` URLs in the HTML DOM; no PDF URLs were fabricated).
- **Telangana Intermediate (TGBIE — separate future scope):** `https://tgbie.cgg.gov.in/` (HTTP `200`).

### Live Official Class 9–10 Discovery & Ingestion Constraints Observed
- **Downloadable Volumes (<= 25 MB limit in `CurriculumDocumentDownloader`):**
  - AP Class 10 Maths Sem-1 (`17.32 MB`, `application/pdf`) & Sem-2 (`13.36 MB`, `application/pdf`)
  - AP Class 10 Social Politics (`23.84 MB`, `application/pdf`)
  - AP Class 9 Maths Sem-1 (`21.31 MB`, `application/pdf`) & Sem-2 (`20.73 MB`, `application/pdf`)
  - AP Class 9 Physical Science Sem-1 (`14.13 MB`, `application/pdf`) & Sem-2 (`14.24 MB`, `application/pdf`)
  - AP Class 9 Social Economics (`23.46 MB`, `application/pdf`)
- **Oversized Official PDFs (> 25 MB safety limit; rejected until chunked/split portal mirrors or configurable higher limit is authorized):**
  - AP Class 10 Physics (`144.82 MB`), AP Class 10 Biology BM (`175.57 MB`), AP Class 10 Social History (`158.06 MB`), AP Class 10 Social Geography (`105.28 MB`), AP Class 10 Social Economics (`75.74 MB`), AP Class 9 Biology (`27.91 MB`), AP Class 9 Social Geography (`25.84 MB`), AP Class 9 Social History/Politics (`140.01 MB` / `62.10 MB`).
- **Broken Upstream Official Links Detected & Rejected Safely:**
  - Two AP Class 10 Urdu links (`10_Biology_Textbook_UM.pdf/10` and `Science Books/10_Political Science_Textbook_UM.pdf/10`) returned `0.03 MB` `text/html;charset=ISO-8859-1` error responses, which `DocumentFormatDetector` and `CurriculumValidationService` reject rather than ingesting.

---

## 3. Controlled Extraction & Retrieval Trial Results (AA2 & AA3)

Tested `backend/scripts/ingest_official_textbooks.py` against a **disposable temporary SQLite DB** (`--state andhra_pradesh --class-num 9 --limit 2`) on real downloaded AP SCERT PDFs using the pure-Python `PDFTextExtractor` (CR-stream + FlateDecode + `TJ` kerning spacing + `ToUnicode` CMap) and `StructuredTextbookExtractor`:

| Textbook Title | Size | Streams / Pages | Extracted Entries | Extracted Passages | Confidence | Governance Status | Notes |
|---|---|---|---|---|---|---|---|
| `AP SCERT Class 9 Mathematics Semester 1 Textbook` | 21.31 MB | 543 | 3 | 3,761 | 70% | `awaiting_verification` (`pending_verification`) | Warnings: `duplicate_chapter_numbers:[0]`, `missing_chapter_numbers:[1, 2, 3]` from bilingual header formatting |
| `AP SCERT Class 9 Mathematics Semester 2 Textbook` | 504 streams (20.73 MB) | 504 | 59 | 4,271 | 85% | `awaiting_verification` (`pending_verification`) | Warnings: repeated chapter markers in exercise headers; awaiting educator review |

> No binary textbook PDFs are committed to Git, no records were inserted into the user's `tutor_app.db`, and neither document was marked `verified_official` without educator sign-off.

---

## 4. Schema, Retrieval & Seven-Agent Architecture (AA4, AA5, AA6, AA7)

1. **Database Model & Migration (`0008_textbook_knowledge_engine`):**
   - Added [`TextbookPassage`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/db/models/curriculum_registry.py) (`textbook_passages` table) storing `state_code`, `board_code`, `academic_year`, `grade_num`, `stream_code`, `subject_name`, `medium`, `chapter_number`, `chapter_title`, `chapter_title_telugu`, `section_heading`, `content_type` (`concept`, `definition`, `formula`, `worked_example`, `diagram_table`, `exercise`, `learning_outcome`, `section_text`), `passage_text`, `keywords_text`, `page_number`, `extraction_confidence_pct`, `verification_status` (`awaiting_verification`, `verified_official`, `rejected`, `superseded`), and `source_checksum_sha256`.
   - Verified additive migration parity via [`rev_0008_textbook_knowledge_engine.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/db/migrations/revisions/rev_0008_textbook_knowledge_engine.py).
2. **Textbook Retrieval Service (`TextbookRetrievalService`):**
   - Implemented in [`textbook_knowledge_service.py`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/backend/app/services/textbook_knowledge_service.py).
   - Filters exclusively to `verification_status == "verified_official"` and `CurriculumDocument.lifecycle_status == "current"` scoped strictly to `state_code`, `board_code`, `grade_num`, and optional `stream_code`/`subject_name`/`chapter_number`, with English, Telugu Unicode, and Tanglish synonym expansion.
3. **Seven-Agent Grounding (`MasterOrchestrator` + `format_personal_teacher_context`):**
   - `MasterOrchestrator` retrieves compact `textbook_passages` only when `should_retrieve_textbook_passages()` confirms a learning/subject/assessment/planning intent (skipping casual greetings like `"Hi"` or `"Thank you"`).
   - `format_curriculum_grounding_context()` formats role-tailored `Verified Textbook Evidence:` lines citing textbook document title, chapter number, title, and page number across `TeachingAgent`, `QuizAgent`, `EvaluationAgent`, `StudyPlanner`, `PerformanceAnalyst`, and `StudentMentor`.
4. **Student State Onboarding (Andhra Pradesh & Telangana):**
   - `POST /api/v1/auth/register` and `PUT /api/v1/curriculum/profile` support explicit `state_code` (`andhra_pradesh`, `telangana`) + matching board persistence without automatic geolocation inference and preserve confirmation-gated switching (`confirm_change=True`) and `LearningProgress`.
   - [`CurriculumNavigator.tsx`](file:///C:/Users/gowth/AI-Student-Tutor-Publish/frontend/src/components/CurriculumNavigator.tsx) renders an explicit **State** dropdown (`Andhra Pradesh` / `Telangana`) filtering board selection cleanly.

---

## 5. Remaining Gaps & Verification Requirements

1. **Human / Educator Sign-Off Required:** Extracted passages from AP Class 9 Maths Sem-1/Sem-2 (and future batches) stay in `awaiting_verification` until reviewed and promoted through `POST /api/v1/curriculum/admin/documents/{document_id}/verify`.
2. **Oversized Official PDFs (`25 MB–176 MB`):** AP Class 10 Physics (`144.82 MB`), Class 10 Biology (`175.57 MB`), and Class 9–10 Social History/Geography require either per-chapter official PDFs or an explicit admin batch-ingestion pipeline with streaming/temp-file chapter splitting.
3. **Telangana SCERT Postback Crawler:** SCERT Telangana (`scert.telangana.gov.in`) `eTextBooks` links reside behind ASP.NET WebForms `__doPostBack` viewstate controls; adding an authenticated/session-driven WebForms form postback fetcher (still targeting strictly `scert.telangana.gov.in`) is needed to acquire Class 9–10 TS SSC PDFs for verification.
4. **Legacy Font / Scanned Telugu Text:** Some SCERT PDFs encode Telugu glyphs in non-Unicode legacy fonts (`Anu`/`Shree-Tel`); scanned/non-Unicode pages require plugging a configured `OCRAdapter` with Telugu language support and educator spot verification before promoting to `verified_official`.
