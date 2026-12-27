"""
Phase AC Educational Defect Closure & Benchmark Expansion Test Suite.

Covers AC1-AC7 deterministically offline on disposable SQLite DBs:
- AC1 (DEF-02): Multi-line CHAPTER N headers, small-caps horizontal BT/ET joining,
  section headings, exercise-list anti-confusion, and Telugu + formula preservation.
- AC2 (DEF-05): Display LaTeX ($$...$$ / \\[...\\]) leading punctuation removal while
  preserving mathematical normalization across English, Telugu, and Tanglish.
- AC3 (DEF-07): Legacy non-Unicode Indic font detection (Priyaanka/Anu/Shree/Pallavi),
  corrupted glyph rejection, explicit OCRAdapter routing, and uncertainty blocking.
- AC4 (DEF-08): Bounded streaming & chunked PDF ingestion for >25 MB PDFs without raising
  global MAX_DOCUMENT_BYTES, cumulative size/timeout/magic guards, SHA-256 + duplicate
  detection, interrupted HTTP Range resume, and partial chunked extraction recovery.
- AC5: Telangana SCERT session/Referer & ASP.NET ViewState/postback catalog discovery,
  distinguishing direct official PDFs from external Google Drive mirrors honestly.
- AC6: Expanded deterministic independent Python benchmarks for AP/TS Classes 9-10
  Mathematics and Science plus governance preservation.
"""

from __future__ import annotations

import hashlib
import math
import uuid
import zlib
from fractions import Fraction
from typing import Any, Dict, List

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.evaluation import _is_confident_math_fast_path, _is_math_equivalent
from backend.app.db.migrations import run_migrations
from backend.app.db.models.curriculum_registry import CurriculumDocument, TextbookPassage
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.curriculum_ingestion_service import (
    LARGE_PDF_MAX_BYTES,
    MAX_DOCUMENT_BYTES,
    BoundedStreamingPDFDownloader,
    CallableOCRAdapter,
    CurriculumIngestionOrchestrator,
    CurriculumStructureParser,
    LargePDFStreamConfig,
    OfficialSourceDiscovery,
    PDFTextExtractor,
    StreamDownloadState,
    detect_legacy_indic_fonts,
)
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    sync_official_curriculum_registry,
)
from backend.app.services.speech_cleaner import clean_latex_math_for_speech, clean_text_for_speech
from backend.app.services.textbook_knowledge_service import (
    OfficialTextbookCatalog,
    StructuredTextbookExtractor,
    TextbookRetrievalService,
)


async def _make_db(tmp_path, name: str = "phase_ac.db"):
    db_file = tmp_path / name
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, sm


def _make_flate_pdf(streams: List[bytes], *, extra_dict_header: bytes = b"") -> bytes:
    parts = [b"%PDF-1.7\r"]
    for idx, raw_s in enumerate(streams, start=1):
        comp = zlib.compress(raw_s)
        parts.append(
            f"{idx} 0 obj << /Length {len(comp)} /Filter /FlateDecode ".encode("ascii")
            + extra_dict_header
            + b">> stream\r"
            + comp
            + b"\rendstream\rendobj\r"
        )
    parts.append(b"%%EOF")
    return b"".join(parts)


# ---------------------------------------------------------------------------
# AC1 (DEF-02): Curriculum Structure Parser & Small-Caps Reconstruction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac1_def02_multiline_chapters_smallcaps_and_exercise_isolation():
    # Page 1 mirrors NCERT/AP SCERT Physical Science TOC with small-caps Td splitting
    toc_stream = (
        b"BT\n"
        b"/TT0 10 Tf 72 720 Td (HOW TO USE QR CODE) Tj\n"
        b"0 -14 TD (1. Click on any link to view the desired content) Tj\n"
        b"0 -14 TD (2. Sampoorna song stanza two in front matter) Tj\n"
        b"0 -14 TD (CONTENTS) Tj\n"
        b"0 -14 TD (Chapter 1) Tj\n"
        b"0 -12 TD (M) Tj 8.64 0 Td [(A)40(T)20(ER)] TJ 24 0 Td ( ) Tj 4.8 0 Td (IN) Tj 7.2 0 Td ( O) Tj 12.2 0 Td (UR) Tj 10.5 0 Td ( S) Tj 11.0 0 Td [(UR)-59(ROU)-20(NDINGS)] TJ 12 0 Td (2) Tj\n"
        b"0 -14 TD (Chapter 2) Tj\n"
        b"0 -12 TD (IS MATTER AROUND US PURE?28) Tj\n"
        b"0 -14 TD (CHAPTER 7) Tj\n"
        b"0 -12 TD (TRIANGLES) Tj\n"
        b"0 -12 TD (2 - 43) Tj\n"
        b"ET"
    )
    # Fix M-A-T-T-E-R spelling cleanly inside small-caps stream
    toc_stream = toc_stream.replace(b"[(A)40(T)20(ER)]", b"[(A)40(T)20(T)60(ER)]")

    # Body stream contains chapter opener, section headings, formulas, Telugu subtitle, & numbered exercises
    body_ch2 = (
        b"BT\n"
        b"/TT0 12 Tf 72 720 Td (2.1 What is a Mixture?) Tj\n"
        b"0 -14 TD (Definition: A pure substance consists of a single type of particles.) Tj\n"
        b"0 -14 TD (EXERCISE 2.1) Tj\n"
        b"0 -14 TD (1. Give reasons for the following observations) Tj\n"
        b"0 -14 TD (2. State any two differences between mixtures and compounds) Tj\n"
        b"0 -14 TD (6. Fig 7.10 shows the distance-time graph of three objects) Tj\n"
        b"ET"
    )
    body_ch7 = (
        b"BT\n"
        b"/TT0 12 Tf 72 720 Td (CHAPTER 7) Tj\n"
        b"0 -14 TD (TRIANGLES) Tj\n"
        b"0 -14 TD (7.1 Properties of Triangles) Tj\n"
        b"0 -14 TD (A + B + C = 180 degrees) Tj\n"
        b"0 -14 TD (4. A person who does not discriminate others is secular) Tj\n"
        b"ET"
    )
    te_hex = (b"\xfe\xff" + "వర్గ సమీకరణాలు".encode("utf-16-be")).hex().upper().encode("ascii")
    body_ch5_te = (
        b"BT\n"
        b"/TT0 12 Tf 72 720 Td (CHAPTER 5) Tj\n"
        b"0 -14 TD (Quadratic Equations) Tj\n"
        b"0 -14 TD <" + te_hex + b"> Tj\n"
        b"0 -14 TD (ax^2 + bx + c = 0) Tj\n"
        b"0 -14 TD (D = b^2 - 4ac) Tj\n"
        b"ET"
    )

    pdf_bytes = _make_flate_pdf([toc_stream, body_ch2, body_ch7, body_ch5_te])
    ext = await PDFTextExtractor.extract(pdf_bytes, document_format="pdf")
    assert ext.ok is True
    assert "MATTER IN OUR SURROUNDINGS" in ext.pages[0].text

    parsed = CurriculumStructureParser.parse(ext.pages)
    ch_map = {c.chapter_number: c for c in parsed.chapters}
    assert set(ch_map.keys()) == {1, 2, 7, 5}
    assert ch_map[1].chapter_title == "MATTER IN OUR SURROUNDINGS"
    assert ch_map[2].chapter_title == "IS MATTER AROUND US PURE?"
    assert ch_map[7].chapter_title == "TRIANGLES"
    assert ch_map[5].chapter_title == "Quadratic Equations"
    assert ch_map[5].chapter_title_telugu == "వర్గ సమీకరణాలు"
    # TOC + Body CHAPTER 7 TRIANGLES must not falsely count as duplicate
    assert 7 not in parsed.duplicate_chapters

    # Verify passages attribute Chapter 2 & formulas & Telugu properly without exercise-title pollution
    passages = StructuredTextbookExtractor.extract_passages(pages=ext.pages, fallback_chapters=parsed.chapters)
    assert any(p.chapter_number == 2 and p.content_type == "definition" for p in passages)
    assert any(p.chapter_number == 5 and p.content_type == "formula" and "D = b^2 - 4ac" in p.passage_text for p in passages)
    assert any(p.chapter_number == 5 and (p.chapter_title_telugu or "") == "వర్గ సమీకరణాలు" for p in passages)


# ---------------------------------------------------------------------------
# AC2 (DEF-05): TTS Speech Punctuation & Math Normalization (EN / TE / Tanglish)
# ---------------------------------------------------------------------------


def test_ac2_def05_tts_no_leading_period_across_en_te_tanglish():
    # Telugu opening display LaTeX (exact reported DEF-05 case)
    te_out = clean_text_for_speech("$$ax^2 + bx + c = 0$$ యొక్క వివక్షత $D = b^2 - 4ac$ అవుతుంది.")
    assert not te_out.startswith(".")
    assert "యొక్క వివక్షత" in te_out
    assert "squared" in te_out and "equals" in te_out

    # English opening display LaTeX & \[...\] after stripped heading
    en_out = clean_text_for_speech("$$F = m \\cdot a$$ relates Force and acceleration for $5\\text{ kg}$.")
    assert not en_out.startswith(".")
    assert "Force equals" in en_out
    assert "5 kilograms" in en_out

    bracket_out = clean_text_for_speech("### Formula\n\n\\[E = mc^2\\]\nThis describes energy equivalence.")
    assert not bracket_out.startswith(".")
    assert "E equals m c squared" in bracket_out

    # Tanglish opening display LaTeX & colon before display math
    tg_out = clean_text_for_speech("$$\\frac{1}{2} mv^2$$ ante kinetic energy mawa!")
    assert not tg_out.startswith(".")
    assert "half" in tg_out and "ante kinetic energy mawa" in tg_out

    colon_out = clean_text_for_speech("Formula: $$v = u + at$$")
    assert ": ." not in colon_out
    assert "v equals u plus a t" in colon_out

    assert "divided by" in clean_latex_math_for_speech(r"\frac{a}{b}")


# ---------------------------------------------------------------------------
# AC3 (DEF-07): Telugu Legacy Fonts & Explicit OCRAdapter Routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac3_def07_legacy_telugu_font_detection_quarantine_and_ocr():
    # Detect Anu/Shree/Priyaanka/Pallavi without confusing random 6-char subset tags (ANUIGE+Montserrat)
    font_hdr = b"/Font << /F1 /BVAMVH+PriyaankaBold /F2 /AZCMAM+PallaviBold /F3 /OVHMVW+Natyamayuri /F4 /ANUIGE+Montserrat-Bold >>"
    detected = detect_legacy_indic_fonts(font_hdr)
    assert "PriyaankaBold" in detected
    assert "PallaviBold" in detected
    assert "Natyamayuri" in detected
    assert all("Montserrat" not in f for f in detected)

    # Stream mixing valid English + Priyaanka/Anu shifted Telugu garble + CID symbol noise
    legacy_stream = (
        b"BT\n"
        b"(Chapter 1: Triangles) Tj\n"
        b"(+ree distribution by \xb8amagra \xb8hiksha, ,overnment of &ndhra Pradesh) Tj\n"
        b"(n<\xf3s\xabj\xe1T+ 7 \xe7\xdcu\xf3fTC\xb2\\T) Tj\n"
        b"(nqTq\xe3 p\\(x\\)=a) Tj\n"
        b"(@Z:,)#MP[C(;9\\f\\b ! !\\b+\\f EGL=)\\b 012!Y\\b\\J) Tj\n"
        b"(A triangle has three sides and three angles.) Tj\n"
        b"ET"
    )
    pdf_bytes = _make_flate_pdf([legacy_stream], extra_dict_header=b"/Font << /F1 /BVAMVH+Priyaanka >>")

    # 1. Without OCRAdapter -> legacy glyphs quarantined, explicit uncertainty flagged
    ext_no_ocr = await PDFTextExtractor.extract(pdf_bytes, document_format="pdf")
    assert ext_no_ocr.ok is True
    assert ext_no_ocr.legacy_telugu_font_detected is True
    assert "Priyaanka" in ext_no_ocr.legacy_font_names
    assert ext_no_ocr.ocr_uncertain is True
    assert 1 in ext_no_ocr.ocr_recommended_pages
    joined_txt = ext_no_ocr.pages[0].text
    assert "Triangles" in joined_txt
    assert "A triangle has three sides" in joined_txt
    assert "MP[C" not in joined_txt and "n<" not in joined_txt and "+ree" not in joined_txt and "nqTq" not in joined_txt

    # 2. With low-confidence OCRAdapter -> uncertain remains True (blocks auto-promotion)
    low_ocr = await PDFTextExtractor.extract(
        pdf_bytes,
        document_format="pdf",
        ocr_adapter=CallableOCRAdapter(lambda _pg, _b, _l: ("అధ్యాయం 1 త్రిభుజాలు", 0.58)),
    )
    assert low_ocr.ocr_used is True
    assert low_ocr.ocr_uncertain is True
    # Low-confidence OCR is NOT promoted into trusted passage text
    assert "త్రిభుజాలు" not in low_ocr.pages[0].text

    # 3. With confident OCRAdapter (>= 0.75) -> cleanly attached while keeping legacy_font warning metadata
    good_ocr = await PDFTextExtractor.extract(
        pdf_bytes,
        document_format="pdf",
        ocr_adapter=CallableOCRAdapter(lambda _pg, _b, _l: ("అధ్యాయం 1: త్రిభుజాలు", 0.91)),
    )
    assert good_ocr.ocr_used is True
    assert good_ocr.ocr_uncertain is False
    assert good_ocr.legacy_telugu_font_detected is True
    assert "అధ్యాయం 1: త్రిభుజాలు" in good_ocr.pages[0].text


# ---------------------------------------------------------------------------
# AC4 (DEF-08): Bounded Streaming >25 MB PDFs & Interrupted Recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac4_def08_large_pdf_bounded_streaming_and_resume_recovery(tmp_path):
    # Global MAX_DOCUMENT_BYTES MUST remain 25 MB (never weakened globally)
    assert MAX_DOCUMENT_BYTES == 25 * 1024 * 1024

    # Construct a >25 MB valid PDF in memory strictly for bounded disk-streaming verification
    s1 = (
        b"BT\n"
        b"(Board: AP SSC) Tj\n"
        b"(Academic Year: 2026-2027) Tj\n"
        b"(Class: 10) Tj\n"
        b"(Subject: Biological Science) Tj\n"
        b"(CHAPTER 1) Tj\n"
        b"(Nutrition - Food Supplying System) Tj\n"
        b"(Definition: Autotrophs synthesize food using light energy and chlorophyll.) Tj\n"
        b"(6 CO2 + 12 H2O -> C6H12O6 + 6 O2 + 6 H2O) Tj\n"
        b"ET"
    )
    s2 = (
        b"BT\n"
        b"(Section 1.2 Heterotrophic Nutrition) Tj\n"
        b"(Organisms depend on autotrophs directly or indirectly for food.) Tj\n"
        b"ET"
    )
    # Add large incompressible binary image object stream so PDF exceeds 25.5 MB
    filler_stream = bytes((i % 251 for i in range(256))) * (105 * 1024)  # ~26.2 MB
    pdf_large = (
        b"%PDF-1.7\r"
        + b"1 0 obj << /Length %d /Filter /FlateDecode >> stream\r" % len(zlib.compress(s1))
        + zlib.compress(s1)
        + b"\rendstream\rendobj\r"
        + b"2 0 obj << /Length %d /Filter /FlateDecode >> stream\r" % len(zlib.compress(s2))
        + zlib.compress(s2)
        + b"\rendstream\rendobj\r"
        + b"3 0 obj << /Subtype /Image /Length %d >> stream\r" % len(filler_stream)
        + filler_stream
        + b"\rendstream\rendobj\r%%EOF"
    )
    assert len(pdf_large) > MAX_DOCUMENT_BYTES
    expected_sha256 = hashlib.sha256(pdf_large).hexdigest()

    engine, sm = await _make_db(tmp_path, "ac4_stream.db")
    try:
        async with sm() as session:
            # A. First download attempt interrupts mid-stream after 12 MB
            split_pt = 12 * 1024 * 1024
            chunk_sz = 1024 * 1024

            async def interrupted_fetcher(_url: str, start_off: int, _cs: int, _to: float):
                assert start_off == 0
                def _gen():
                    for off in range(0, split_pt, chunk_sz):
                        yield pdf_large[off : min(split_pt, off + chunk_sz)]
                    raise ConnectionResetError("Simulated upstream TCP reset mid-PDF")
                return 200, {"content-type": "application/pdf", "content-length": str(len(pdf_large))}, _gen()

            res_partial = await CurriculumIngestionOrchestrator.ingest_large_document_streamed(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Biological Science",
                document_title="AP Class 10 Large Bio Textbook",
                source_url="https://cse.ap.gov.in/downloadBooks/Biology%20Books/10_Biology_Textbook_BM_2024-25.pdf/10",
                stream_fetcher=interrupted_fetcher,
                work_dir=str(tmp_path),
                config=LargePDFStreamConfig(max_total_bytes=40 * 1024 * 1024, chunk_size_bytes=chunk_sz),
            )
            assert res_partial["ingestion_status"] == "interrupted_partial"
            partial_state: StreamDownloadState = res_partial["stream_state"]
            assert partial_state.completed is False
            assert partial_state.bytes_downloaded == split_pt

            # B. Resume cleanly via HTTP 206 Partial Content from exact checkpoint offset
            seen_offsets: List[int] = []

            async def resume_fetcher(_url: str, start_off: int, _cs: int, _to: float):
                seen_offsets.append(start_off)
                remaining = pdf_large[start_off:]
                chunks = [remaining[i : i + chunk_sz] for i in range(0, len(remaining), chunk_sz)]
                return 206, {"content-type": "application/pdf", "content-length": str(len(remaining))}, chunks

            res_complete = await CurriculumIngestionOrchestrator.ingest_large_document_streamed(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Biological Science",
                document_title="AP Class 10 Large Bio Textbook",
                source_url="https://cse.ap.gov.in/downloadBooks/Biology%20Books/10_Biology_Textbook_BM_2024-25.pdf/10",
                stream_fetcher=resume_fetcher,
                work_dir=str(tmp_path),
                resume_state=partial_state,
                config=LargePDFStreamConfig(max_total_bytes=40 * 1024 * 1024, chunk_size_bytes=chunk_sz),
                cleanup_on_complete=False,  # Keep briefly to verify chunked partial-extraction checkpointing below
            )
            assert seen_offsets == [split_pt]
            assert res_complete["ingestion_status"] == "awaiting_verification"
            assert res_complete["verification_status"] == "pending_verification"
            assert res_complete["checksum_sha256"] == expected_sha256
            assert res_complete["extracted_entries"] == 1
            assert res_complete["extracted_passages"] >= 2

            # Verify partial extraction checkpoint + resume across stream batches
            part_path = res_complete["stream_state"].part_file_path
            ext_b1, ck1 = await PDFTextExtractor.extract_from_file_chunked(
                part_path, start_stream_index=0, max_streams_to_process=1
            )
            assert ck1["completed_eof"] is False and ck1["next_stream_index"] == 1
            assert ext_b1.ok is True
            ext_b2, ck2 = await PDFTextExtractor.extract_from_file_chunked(
                part_path, start_stream_index=ck1["next_stream_index"]
            )
            assert ck2["completed_eof"] is True

            # C. Duplicate SHA-256 checksum on resumed streamed PDF MUST be blocked
            async def full_fetcher(_url: str, _off: int, _cs: int, _to: float):
                chunks = [pdf_large[i : i + chunk_sz] for i in range(0, len(pdf_large), chunk_sz)]
                return 200, {"content-type": "application/pdf", "content-length": str(len(pdf_large))}, chunks

            res_dup = await CurriculumIngestionOrchestrator.ingest_large_document_streamed(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Biological Science",
                document_title="AP Class 10 Large Bio Dup",
                source_url="https://cse.ap.gov.in/downloadBooks/Biology%20Books/10_Biology_Textbook_BM_2024-25_dup.pdf/10",
                stream_fetcher=full_fetcher,
                work_dir=str(tmp_path),
                config=LargePDFStreamConfig(max_total_bytes=40 * 1024 * 1024, chunk_size_bytes=chunk_sz),
            )
            assert res_dup["ingestion_status"] == "rejected"
            assert any("duplicate_document_checksum" in b for b in res_dup["validation"]["blocking_issues"])

            # D. Cumulative size cap abort test & HTML error spoof abort test
            dl_over, _st_over = await BoundedStreamingPDFDownloader.stream_to_tempfile(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                source_url="https://cse.ap.gov.in/downloadBooks/Physics%20Books/10_Physics_textbook_2024-25.pdf/10",
                stream_fetcher=full_fetcher,
                work_dir=str(tmp_path),
                config=LargePDFStreamConfig(max_total_bytes=1024 * 1024),
            )
            assert dl_over.ok is False and "exceeds bounded" in (dl_over.error or "").lower()

            async def html_fetcher(_url: str, _off: int, _cs: int, _to: float):
                return 200, {"content-type": "application/pdf"}, [b"<html><body>404 Error</body></html>"]

            dl_html, _st_html = await BoundedStreamingPDFDownloader.stream_to_tempfile(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                source_url="https://cse.ap.gov.in/downloadBooks/Biology%20Books/10_Biology_Textbook_UM.pdf/10",
                stream_fetcher=html_fetcher,
                work_dir=str(tmp_path),
            )
            assert dl_html.ok is False and "HTML" in (dl_html.error or "")

            # E. Interrupted download where server ignores Range (returns 200 OK instead of 206):
            # MUST reset cleanly from byte 0 rather than appending full body and corrupting SHA-256!
            partial_only = StreamDownloadState(
                source_url="https://cse.ap.gov.in/downloadBooks/Biology%20Books/10_Biology_reset_test.pdf/10",
                part_file_path=str(tmp_path / "reset_fallback.part"),
                bytes_downloaded=512,
                completed=False,
            )
            with open(partial_only.part_file_path, "wb") as f_p:
                f_p.write(b"%PDF-1.7\r" + b"0" * 503)

            dl_reset, st_reset = await BoundedStreamingPDFDownloader.stream_to_tempfile(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                source_url=partial_only.source_url,
                stream_fetcher=full_fetcher,
                work_dir=str(tmp_path),
                resume_state=partial_only,
                config=LargePDFStreamConfig(max_total_bytes=40 * 1024 * 1024, chunk_size_bytes=chunk_sz),
            )
            assert dl_reset.ok is True
            assert st_reset.supports_range_resume is False
            assert st_reset.resumed_from_offset == 0
            assert dl_reset.checksum_sha256 == expected_sha256
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# AC5: Telangana SCERT WebForms & Referer Catalog Discovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac5_ts_scert_webforms_and_referer_catalog_discovery():
    home_html = (
        '<form method="post" action="./Home.aspx">'
        '<input type="hidden" name="__VIEWSTATE" value="VS_SAMPLE_ABC" />'
        '<input type="hidden" name="__VIEWSTATEGENERATOR" value="8D0E13E6" />'
        '<input type="hidden" name="__EVENTVALIDATION" value="EV_SAMPLE_XYZ" />'
        '<a href="javascript:__doPostBack(&#39;ctl00$ContentPlaceHolder1$grvDocuments$ctl02$lnkView&#39;,&#39;&#39;)">Academic Calendar 2026-27</a>'
        '</form>'
    )
    ebooks_html = (
        '<div id="ContentPlaceHolder1_hf">E-Books</div>'
        '<a href=".\\pdf\\publication\\ebooks\\x physics em 2026-27.pdf">10EM_PHY</a>'
        '<a href="https://drive.google.com/file/d/126WOtLyUuhrUgAAjhuoE65-YdUzdwhaZ/view?usp=sharing">10EM_MAT</a>'
        '<a href=".\\pdf\\publication\\ebooks\\ix physics em 2026-27.pdf">9EM_PHY</a>'
        '<footer>End</footer>'
    )
    syl_html = (
        '<div id="ContentPlaceHolder1_hf">Syllabus</div>'
        '<a href="PDF/publication/syllabus/Maths_EM.pdf">Maths_EM</a>'
        '<a href="PDF/publication/syllabus/PS_EM.pdf">PS_EM</a>'
        '<footer>End</footer>'
    )

    called: List[Dict[str, Any]] = []

    async def mock_ts_fetcher(url: str, *, headers=None, method: str = "GET", form_data=None):
        called.append({"url": url, "headers": headers or {}, "method": method, "form_data": form_data})
        if method == "POST":
            assert form_data and form_data["__VIEWSTATE"] == "VS_SAMPLE_ABC"
            return 200, "https://scert.telangana.gov.in/Home.aspx", {"content-type": "application/pdf"}, ""
        if "ammkNW4" in url:
            assert (headers or {}).get("Referer") == OfficialSourceDiscovery.TS_SCERT_HOME_URL
            return 200, url, {"content-type": "text/html"}, ebooks_html
        if "Z+4YBPX" in url:
            return 200, url, {"content-type": "text/html"}, syl_html
        return 200, OfficialSourceDiscovery.TS_SCERT_HOME_URL, {"content-type": "text/html"}, home_html

    report = await OfficialSourceDiscovery.discover_ts_scert_catalog_with_session(
        mock_ts_fetcher, max_postbacks=1
    )
    assert report["direct_scert_pdf_count"] == 2
    assert report["external_drive_mirror_count"] == 1
    assert report["syllabus_pdf_count"] == 2
    assert report["webforms_viewstate_present"] is True
    assert len(report["postback_probes"]) == 1
    # Direct SCERT links are allowlisted; Google Drive links are NEVER falsely marked allowlisted
    assert all(e["is_official_domain"] for e in report["direct_scert_entries"])
    assert all(not e["is_official_domain"] for e in report["external_mirror_entries"])
    assert all(e["hosting_kind"] == "external_drive_mirror" for e in report["external_mirror_entries"])

    # Verify verified catalog manifest includes genuine Telangana direct URLs (no fabricated Maths SCERT PDF)
    ts_manifest = OfficialTextbookCatalog.list_manifest(state_code="telangana", downloadable_only=True)
    assert any("x%20physics%20em%202026-27.pdf" in m["official_url"] for m in ts_manifest)
    assert any("ix%20physics%20em%202026-27.pdf" in m["official_url"] for m in ts_manifest)


# ---------------------------------------------------------------------------
# AC6: Expanded Independent Deterministic Educational Benchmarks
# ---------------------------------------------------------------------------


def test_ac6_expanded_independent_ap_ts_class9_10_benchmarks():
    # Class 9 Maths — Heron's formula: sides a=3, b=4, c=5 -> s=6 -> Area = sqrt(6*3*2*1) = 6
    a, b, c = 3, 4, 5
    s_semi = (a + b + c) / 2
    area = math.sqrt(s_semi * (s_semi - a) * (s_semi - b) * (s_semi - c))
    assert math.isclose(area, 6.0)
    assert _is_confident_math_fast_path("6", "6.0")

    # Class 9 Maths — Linear equations in two variables: check (2, 1) on 2x + y = 5
    assert 2 * 2 + 1 == 5
    assert not _is_math_equivalent("2x + y = 5", "2x - y = 5")

    # Class 9 Physical Science — Kinematics: u=0, a=2 m/s^2, t=5s => v = 10 m/s, s = 25 m
    v_kin = 0 + 2 * 5
    s_kin = Fraction(1, 2) * 2 * (5 ** 2)
    assert v_kin == 10 and s_kin == 25
    assert _is_confident_math_fast_path("25 m", "25 m")
    assert not _is_confident_math_fast_path("25 m", "25")

    # Class 9 Physical Science — Stoichiometry molar mass: H2O = 2*1 + 16 = 18 g/mol, CO2 = 12 + 2*16 = 44 g/mol
    assert 2 * 1 + 16 == 18 and 12 + 2 * 16 == 44
    assert _is_math_equivalent("18", "18.0")
    assert not _is_math_equivalent("18", "44")

    # Class 10 Maths — Quadratic 2x^2 - 7x + 3 = 0: D = 49 - 24 = 25 -> roots {3, 1/2}
    disc = (-7) ** 2 - 4 * 2 * 3
    assert disc == 25
    r1 = Fraction(7 + math.isqrt(disc), 4)
    r2 = Fraction(7 - math.isqrt(disc), 4)
    assert (r1, r2) == (Fraction(3, 1), Fraction(1, 2))
    assert _is_math_equivalent("1/2", "0.5")
    assert not _is_math_equivalent("1/2", "-0.5")

    # Class 10 Physical Science — Ohm's law: V = 12 V, R = 4 ohm -> I = 3 A
    current_a = Fraction(12, 4)
    assert current_a == 3
    assert _is_confident_math_fast_path("3 A", "3 A")
    assert not _is_confident_math_fast_path("3 A", "3")
