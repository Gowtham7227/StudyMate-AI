# StudyMate AI — Telangana Curriculum Foundation & AP/TS Provenance Separation (Phase Z)

## 1. Overview & Provenance Separation

Phase Z eliminates cross-state Andhra Pradesh / Telangana provenance contamination and registers Telangana State curriculum foundations cleanly without modifying or deleting historical records and without downloading or auto-certifying unverified textbook PDFs.

### AP / TS Contamination Fixed (Z1)
- **AP SSC (`ap_ssc`)** official document records (`cdoc_ap_ssc_current` and `cdoc_ap_ssc_superseded_2024` in `CurriculumDocument`) previously pointed `legacy_source_id` to `"src_scert_telangana_2024"`. Both now reference dedicated AP source `"src_scert_ap_2026"` (`https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual`), and `sync_official_curriculum_registry` automatically repairs pre-Phase-Z databases containing that AP/TS link without deleting history.
- **AP Intermediate (`ap_intermediate`)** official documents (`cdoc_ap_inter_y1_current`, `cdoc_ap_inter_y2_current`) now reference `"src_bieap_inter_2026"` (`https://bieap.apcfss.in/`) instead of the combined `"src_telugu_akademi_inter_2024"` entry.
- **Questionable Legacy Records Flagged (Not Silently Deleted or Falsely Certified):**
  - `"src_telugu_akademi_inter_2024"` (combined `"TSBIE / BIEAP"` source) and legacy school `Topic` records pairing `"src_ncert_school_2024"` English content with `"src_scert_telangana_2024"` Telugu translation stubs are preserved for foreign-key/history continuity and explicitly flagged (`status="requires_provenance_review"`, `auto_certified=False`) by `audit_curriculum_provenance_isolation()` and `LEGACY_PROVENANCE_REVIEW_FLAGS`.
- **Fallback Protection:** `resolve_board_aware_curriculum_context()` explicitly skips legacy NCERT/TS fallback promotion for `"ts_ssc"` and `"ts_intermediate"` until official Telangana documents are downloaded, parsed, and explicitly verified.

---

## 2. Telangana Board Registry & Official-Source Allowlist (Z2 & Z3)

| Field | `ts_ssc` (Active Foundation — Pending Ingestion) | `ts_intermediate` (Separate Future Scope) |
| :--- | :--- | :--- |
| **Board Name** | Telangana SSC / SCERT | Telangana Board of Intermediate Education (TGBIE) |
| **Jurisdiction** | Telangana | Telangana |
| **Education Level** | `school` | `intermediate` (`future_scope=True`) |
| **Official Portal URL** | `https://scert.telangana.gov.in/` | `https://tgbie.cgg.gov.in/` |
| **Allowlisted Hosts (`OFFICIAL_ALLOWED_HOSTS`)** | `scert.telangana.gov.in` | `tgbie.cgg.gov.in`, `tsbie.cgg.gov.in` |
| **Classes / Years** | Classes `1`–`10` | `1` (First Year), `2` (Second Year) |
| **Streams** | None | `MPC`, `BiPC` (kept separate by Year 1 vs Year 2) |
| **Supported Mediums** | `te-IN`, `en-IN`, `bilingual` | `en-IN`, `te-IN`, `bilingual` |
| **Registry Document ID** | `cdoc_ts_ssc_pending_2026` | `cdoc_ts_inter_future_pending` |
| **Legacy Source ID** | `src_scert_telangana_2026` | `src_tgbie_inter_2026` |
| **Current Verification Status** | `pending_verification` (`awaiting_verification`) | `pending_verification` (`awaiting_verification`) |

### Telangana SSC Class-Wise Subject Distinctions (`ts_ssc`)
- **Classes 1–2 (`ts_ssc_foundational`):** `Telugu`, `English`, `Mathematics` (preserves official primary foundational scope without standalone EVS or Physical Science).
- **Classes 3–5 (`ts_ssc_preparatory`):** `Telugu`, `English`, `Mathematics`, `Environmental Studies (EVS)`.
- **Classes 6–8 (`ts_ssc_upper_primary`):** `Telugu`, `English`, `Hindi`, `Mathematics`, `General Science`, `Social Studies`.
- **Classes 9–10 (`ts_ssc_secondary`):** `Telugu`, `English`, `Hindi`, `Mathematics`, `Physical Science`, `Biological Science`, `Social Studies`.

---

## 3. Dry-Run SCERT Telangana Portal Discovery Results (Z4)

Executed read-only HTTP index inspection against `https://scert.telangana.gov.in/` via `OfficialSourceDiscovery.discover_telangana_scert_dry_run()` (`dry_run=True`, `pdf_downloaded=False`, `ingested=False`, `auto_promoted=False`, timestamp `2026-12-25T13:00:24.326976+00:00`):

- **Portal Reachability:** HTTP `200` on `https://scert.telangana.gov.in/` (`is_official_domain=True`).
- **Structured Catalog Slots Generated:** `80` Class × Subject × Medium discovery entries across `ts_ssc` Classes 1–10 (`verification_status="pending_verification"`, `document_format="html_portal_index"`, `extraction_readiness="dry_run_only_awaiting_pdf_acquisition"`).
- **Observed Portal Navigation & Published Index Links (62 portal links captured without PDF downloads):**
  - `Syllabus` -> `./Displaycontent.aspx?encry=Z+4YBPX+caUE5uiQSu6xdg==` (`html_asp_portal`)
  - `eTextBooks` / `e-Textbooks` -> `./Displaycontent.aspx?encry=ammkNW4/gx+NeApstGPX+A==` (`html_asp_portal`)
  - `Curriculum and Textbooks and Pupil Assessment` -> `./Displaycontent.aspx?encry=JnYSe8LAE+ijkD28wkPEMA==` (`html_asp_portal`)
  - `Maths and Science Education` -> `./Displaycontent.aspx?encry=6PbYqEwq8JizwZzlmsQudw==` (`html_asp_portal`)
  - `Social Sciences and Humanities` -> `./Displaycontent.aspx?encry=5OGYeHwbDs5T7DZ8n09zwg==` (`html_asp_portal`)
  - `Workbooks for 6th to 10th Class` -> `Worksheets-2026/index.html` (`html_asp_portal`)
  - `WORKBOOKS for 1st to 5th Class` -> `.\pdf\publication\general\fln-workbook-2026-27-.pdf` (`pdf`)
  - `Academic Calendar 2026-27` -> `.\pdf\publication\general\academic calendar 2026-27_ (1).pdf` (`pdf`)
  - `Academic Calendar for Classes I to X for the Academic Year 2025-26` -> `.\pdf\publication\others\academic calendar 2025-26_.pdf` (`pdf`)
- **Portal Technical Finding:** Individual SCERT Telangana syllabus and textbook pages are routed behind encrypted ASP.NET query strings (`Displaycontent.aspx?encry=...`) rather than flat directory listings, while TGBIE (`https://tgbie.cgg.gov.in/`) returned HTTP `200`.

---

## 4. Known Gaps & Next Ingestion Priorities

1. **Zero Ingested TS Chapter PDFs (Expected in Phase Z):** No Telangana SSC or TGBIE textbook PDFs have been downloaded, parsed, or promoted to `verified_official`. All TS entries remain strictly `pending_verification`.
2. **Next Ingestion Priority — Official Encrypted Menu Resolution:** Traverse `eTextBooks` (`Displaycontent.aspx?encry=ammkNW4/gx+NeApstGPX+A==`) and `Syllabus` (`Displaycontent.aspx?encry=Z+4YBPX+caUE5uiQSu6xdg==`) on `scert.telangana.gov.in` via `CurriculumIngestionOrchestrator` to index official PDF links per Class (1–10), Subject, and Medium (`te-IN` / `en-IN`) with SHA-256 checksums and exact `source_page` citations before human/educator review promotes entries to `verified_official`.
3. **Future Scope — TGBIE Intermediate:** Acquire and verify First/Second Year MPC & BiPC syllabus PDFs exclusively from `tgbie.cgg.gov.in` (`src_tgbie_inter_2026`), completely separate from `ap_intermediate` (`bieap.apcfss.in`).
4. **Legacy Remediation Queue:** Replace legacy school `src_ncert_school_2024` + `src_scert_telangana_2024` topic links (`audit_curriculum_provenance_isolation`) with verified board-specific `CurriculumEntry` rows per board as PDFs are ingested.
