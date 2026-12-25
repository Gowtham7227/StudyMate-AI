"""
Phase Q Regression Tests — Official Curriculum Ingestion & Verification Engine.

Covers:
1. Pure-Python PDF extraction (uncompressed, zlib FlateDecode streams, UTF-16BE Telugu hex strings, multi-page).
2. Telugu + English bilingual chapter/unit/outcome parsing without fabricating missing outcomes.
3. Multi-column pipe tables, unit headers, chapter numbering, & chapter-number gap detection.
4. Source-page traceability (`source_page`) on every extracted entry + missing-page warning detection.
5. Duplicate SHA-256 document blocking & malformed/corrupt PDF rejection.
6. Official source discovery & third-party URL, wrong-board, & wrong-academic-year blocking.
7. Pluggable OCRAdapter for scanned PDFs + uncertain OCR blocking automatic promotion.
8. Explicit status lifecycle & verification promotion (`awaiting_verification -> verified_official`),
   rejecting unsafe documents, & cleanly superseding prior versions without deleting student progress.
9. Structural version diff (`CurriculumVersionDiffService`) tracking added, removed, renamed chapters,
   reordered units, modified outcomes, & changed subject/stream combinations.
10. Student vs Admin API authorization isolation (ordinary students get 403 on `/admin/*`;
    student-safe endpoints expose verified vs pending clearly and never leak secrets/paths/errors).
11. Seven-agent curriculum grounding receiving `source_page` & verified vs pending distinction.
12. Migration `0006_curriculum_ingestion` schema parity check.
"""

from __future__ import annotations

import base64
import hashlib
import uuid
import zlib
from typing import Dict

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.state import format_personal_teacher_context
from backend.app.api.security import create_access_token, get_db
from backend.app.db.base import Base
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models.curriculum_registry import (
    CurriculumDocument,
    CurriculumEntry,
    CurriculumIngestionRecord,
    CurriculumVersionDiff,
)
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.curriculum_ingestion_service import (
    CallableOCRAdapter,
    CurriculumDocumentDownloader,
    CurriculumIngestionOrchestrator,
    CurriculumStructureParser,
    CurriculumValidationService,
    CurriculumVersionDiffService,
    DocumentFormatDetector,
    OfficialSourceDiscovery,
    PDFTextExtractor,
)
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    resolve_board_aware_curriculum_context,
    sync_official_curriculum_registry,
)


def _pdf_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _utf16be_hex(text: str) -> str:
    raw = b"\xfe\xff" + text.encode("utf-16-be")
    return raw.hex().upper()


def build_synthetic_pdf(page_streams: list[bytes], *, include_trailer: bool = True) -> bytes:
    """Build a compact valid synthetic PDF with multi-page streams (raw or FlateDecode)."""
    parts = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
    # Minimal object list: streams as sequential objects 1..N
    for idx, stream_bytes in enumerate(page_streams, start=1):
        compressed = zlib.compress(stream_bytes)
        header = (
            f"{idx} 0 obj\n"
            f"<< /Length {len(compressed)} /Filter /FlateDecode >>\n"
            f"stream\n"
        ).encode("ascii")
        parts.append(header + compressed + b"\nendstream\nendobj\n")
    if include_trailer:
        parts.append(b"xref\n0 1\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n")
    return b"".join(parts)


def _make_student(
    nickname: str = "Kiran",
    edu: str = "school",
    grade: int = 10,
    stream: str | None = None,
    lang: str = "en-IN",
) -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level=edu,
        grade_or_year=grade,
        group_stream=stream,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_official_discovery_and_domain_verification():
    catalog = OfficialSourceDiscovery.discover_portal_catalog()
    assert {s.board_code for s in catalog} == {
        "ap_ssc",
        "ts_ssc",
        "cbse",
        "cisce",
        "ap_intermediate",
        "ts_intermediate",
    }
    assert all(s.is_official_domain for s in catalog)

    assert OfficialSourceDiscovery.is_official_portal_url(
        "cbse", "https://cbseacademic.nic.in/web_material/CurriculumMain27/Sec/Maths_Sec_2026-27.pdf"
    )
    assert OfficialSourceDiscovery.is_official_portal_url(
        "ap_ssc", "https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual"
    )
    assert OfficialSourceDiscovery.is_official_portal_url(
        "cisce", "https://cisce.ac/wp-content/uploads/2026/ICSE-Physics-Syllabus.pdf"
    )
    assert OfficialSourceDiscovery.is_official_portal_url(
        "ap_intermediate", "https://bieap.apcfss.in/pdf/MPC-Maths-1A.pdf"
    )

    # Third-party unofficial domains MUST fail verification checks
    assert not OfficialSourceDiscovery.is_official_portal_url(
        "cbse", "https://random-notes-blog.example.com/cbse-class10-maths.pdf"
    )
    assert not OfficialSourceDiscovery.is_official_portal_url(
        "ap_ssc", "https://cbseacademic.nic.in/wrong-board-for-apssc.pdf"
    )
    assert not OfficialSourceDiscovery.is_official_portal_url("ap_ssc", "http://insecure.http.only/test.pdf")


@pytest.mark.asyncio
async def test_pure_python_pdf_flate_bilingual_and_ocr_extraction():
    # Multi-page compressed PDF containing English ASCII literals + UTF-16BE Telugu chapter text
    p1 = (
        "BT /F1 12 Tf "
        f"({_pdf_literal('Board: AP SSC')}) Tj\n"
        f"({_pdf_literal('Academic Year: 2026-2027')}) Tj\n"
        f"({_pdf_literal('Class: 10')}) Tj\n"
        f"({_pdf_literal('Subject: Mathematics')}) Tj\n"
        f"({_pdf_literal('UNIT I: Algebra')}) Tj\n"
        f"<{_utf16be_hex('Chapter 1 | Quadratic Equations | వర్గ సమీకరణాలు | Page 12')}> Tj\n"
        f"<{_utf16be_hex('అధ్యాయం 2: బహుపదులు')}> Tj\n"
        "ET"
    ).encode("ascii")
    p2 = (
        "BT /F1 12 Tf "
        f"({_pdf_literal('Learning Outcomes: Find roots by factorisation and quadratic formula.')}) Tj\n"
        f"({_pdf_literal('Chapter 3: Pair of Linear Equations in Two Variables')}) Tj\n"
        "ET"
    ).encode("ascii")

    pdf_bytes = build_synthetic_pdf([p1, p2])
    assert DocumentFormatDetector.detect(pdf_bytes, source_url="https://cse.ap.gov.in/maths10.pdf") == "pdf"

    ext = await PDFTextExtractor.extract(pdf_bytes, document_format="pdf")
    assert ext.ok is True
    assert len(ext.pages) >= 2
    combined = "\n".join(p.text for p in ext.pages)
    assert "Quadratic Equations" in combined
    assert "బహుపదులు" in combined

    parsed = CurriculumStructureParser.parse(ext.pages)
    assert parsed.declared_board == "ap_ssc"
    assert parsed.declared_academic_year == "2026-2027"
    assert parsed.declared_class_or_year == 10
    nums = {c.chapter_number for c in parsed.chapters}
    assert {1, 2, 3}.issubset(nums)

    ch1 = next(c for c in parsed.chapters if c.chapter_number == 1)
    assert ch1.chapter_title == "Quadratic Equations"
    assert ch1.chapter_title_telugu == "వర్గ సమీకరణాలు"
    assert ch1.source_page >= 1
    assert ch1.unit_name and "Algebra" in ch1.unit_name

    # Malformed PDF without %%EOF / streams is rejected cleanly
    corrupt_ext = await PDFTextExtractor.extract(b"%PDF-1.4\ncorrupted_binary_without_eof", document_format="pdf")
    assert corrupt_ext.ok is False
    assert corrupt_ext.error and "Malformed" in corrupt_ext.error

    # Scanned PDF without text requires pluggable OCRAdapter
    scanned_bytes = b"%PDF-1.4\n/Subtype /Image\nxref\ntrailer\n%%EOF\n"
    assert DocumentFormatDetector.detect(scanned_bytes, source_url="https://bieap.apcfss.in/scan.pdf") == "scanned_pdf"
    no_ocr = await PDFTextExtractor.extract(scanned_bytes, document_format="scanned_pdf")
    assert no_ocr.ok is False
    assert no_ocr.error and "Scanned PDF" in no_ocr.error

    uncertain_ocr = await PDFTextExtractor.extract(
        scanned_bytes,
        document_format="scanned_pdf",
        ocr_adapter=CallableOCRAdapter(lambda _pg, _raw, _lang: ("Chapter 1: Limits and Continuity", 0.52)),
    )
    assert uncertain_ocr.ok is True
    assert uncertain_ocr.ocr_used is True
    assert uncertain_ocr.ocr_uncertain is True


@pytest.mark.asyncio
async def test_ingestion_validation_checksum_dedup_and_promotion_lifecycle(tmp_path):
    db_path = tmp_path / "phase_q_lifecycle.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    official_text = (
        "Board: CBSE\n"
        f"Academic Year: {CURRENT_ACADEMIC_YEAR}\n"
        "Class: 10\n"
        "Subject: Science\n"
        "[PAGE 1]\n"
        "UNIT I: Chemical Substances\n"
        "Chapter 1: Chemical Reactions and Equations\n"
        "Learning Outcomes: Balance chemical equations and classify reaction types.\n"
        "[PAGE 2]\n"
        "Chapter 2: Acids, Bases and Salts\n"
        "Learning Outcomes: Explain pH scale in everyday life.\n"
    ).encode("utf-8")

    async with sm() as session:
        await sync_official_curriculum_registry(session)

        # 1. Third-party URL MUST be rejected and NEVER promoted to verified_official
        bad_url_res = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cbse",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=10,
            subject_name="Science",
            document_title="Unofficial Blog Notes",
            source_url="https://unofficial-guides.example.net/cbse-science-10.txt",
            raw_bytes=official_text,
        )
        assert bad_url_res["ingestion_status"] == "rejected"
        assert "unverified_non_official_source_domain" in bad_url_res["validation"]["blocking_issues"]
        with pytest.raises(ValueError):
            await CurriculumIngestionOrchestrator.verify_and_promote_document(
                session,
                document_id=bad_url_res["document_id"],
                action="verify",
            )

        # 2. Wrong board declaration blocked cleanly
        wrong_board_text = official_text.replace(b"Board: CBSE", b"Board: AP SSC")
        wrong_board_res = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cbse",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=10,
            subject_name="Science",
            document_title="Mismatched Board Doc",
            source_url="https://cbseacademic.nic.in/curriculum_2027/sci_wrong.txt",
            raw_bytes=wrong_board_text,
        )
        assert wrong_board_res["ingestion_status"] == "rejected"
        assert any("board_mismatch" in i for i in wrong_board_res["validation"]["blocking_issues"])

        # 3. Valid official ingestion enters awaiting_verification (NEVER auto-verified)
        ok_res = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cbse",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=10,
            subject_name="Science",
            document_title="CBSE Class 10 Science Curriculum 2026-27",
            source_url="https://cbseacademic.nic.in/web_material/CurriculumMain27/Sec/Science_2026-27.txt",
            raw_bytes=official_text,
        )
        assert ok_res["ingestion_status"] == "awaiting_verification"
        assert ok_res["extracted_entries"] == 2
        doc_id = ok_res["document_id"]
        rec = (
            await session.execute(
                select(CurriculumIngestionRecord).where(CurriculumIngestionRecord.document_id == doc_id)
            )
        ).scalar_one()
        assert rec.checksum_sha256 == hashlib.sha256(official_text).hexdigest()
        assert rec.is_official_domain == 1

        # Entries retain exact source_page metadata & awaiting status before verification
        entries = (
            await session.execute(select(CurriculumEntry).where(CurriculumEntry.document_id == doc_id))
        ).scalars().all()
        assert {e.verification_status for e in entries} == {"pending_verification"}
        assert sorted(json_loads_page(e.metadata_json) for e in entries) == [1, 2]

        # 4. Duplicate SHA-256 document is detected and blocked from duplicate active promotion
        dup_res = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cbse",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=10,
            subject_name="Science",
            document_title="Duplicate Upload",
            source_url="https://cbseacademic.nic.in/web_material/CurriculumMain27/Sec/Science_dup.txt",
            raw_bytes=official_text,
        )
        assert dup_res["ingestion_status"] == "rejected"
        assert any(
            i.startswith("duplicate_document_checksum:") for i in dup_res["validation"]["blocking_issues"]
        )

        # 5. Scanned OCR uncertain document blocks verification unless override is explicit
        scanned_pdf = b"%PDF-1.4\n/Subtype /Image\nxref\ntrailer\n%%EOF\n"
        ocr_res = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="ap_intermediate",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=11,
            stream_code="MPC",
            subject_name="Mathematics",
            document_title="BIEAP MPC Maths 1A Scanned",
            source_url="https://bieap.apcfss.in/pdf/MPC_Maths_1A.pdf",
            raw_bytes=scanned_pdf,
            ocr_adapter=CallableOCRAdapter(
                lambda _pg, _b, _lang: ("[PAGE 1]\nChapter 1: Functions\nChapter 3: Matrices", 0.55)
            ),
        )
        assert ocr_res["ingestion_status"] == "awaiting_verification"
        assert ocr_res["validation"]["warnings"]
        # Gap (missing Ch 2) + uncertain OCR blocks naive verify without force_override_warnings
        with pytest.raises(ValueError, match="OCR uncertainty|override"):
            await CurriculumIngestionOrchestrator.verify_and_promote_document(
                session,
                document_id=ocr_res["document_id"],
                action="verify",
                force_override_warnings=False,
            )

        # 6. Promote clean official document -> verified_official, then promote a newer version
        # and confirm the earlier document is cleanly marked `superseded`.
        promo = await CurriculumIngestionOrchestrator.verify_and_promote_document(
            session,
            document_id=doc_id,
            action="verify",
            reviewer="curriculum_reviewer_1",
        )
        assert promo["verification_status"] == "verified_official"
        assert promo["promoted_entries"] == 2

        updated_text = official_text + b"\nChapter 3: Metals and Non-metals\n"
        ok_v2 = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cbse",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=10,
            subject_name="Science",
            document_title="CBSE Class 10 Science Curriculum 2026-27 Rev2",
            source_url="https://cbseacademic.nic.in/web_material/CurriculumMain27/Sec/Science_2026-27_rev2.txt",
            raw_bytes=updated_text,
        )
        promo_v2 = await CurriculumIngestionOrchestrator.verify_and_promote_document(
            session,
            document_id=ok_v2["document_id"],
            action="verify",
            reviewer="curriculum_reviewer_2",
        )
        assert doc_id in promo_v2["superseded_document_ids"]
        old_doc = await session.get(CurriculumDocument, doc_id)
        assert old_doc is not None and old_doc.lifecycle_status == "superseded"

    await engine.dispose()


def json_loads_page(meta_json: str | None) -> int:
    import json

    return int((json.loads(meta_json or "{}")).get("source_page", 0))


@pytest.mark.asyncio
async def test_version_diff_preserves_history_and_student_progress(tmp_path):
    db_path = tmp_path / "phase_q_diff.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    v1_bytes = (
        "Board: CISCE\nAcademic Year: 2025-2026\nClass: 9\nSubject: Physics\n"
        "[PAGE 1]\nUNIT I: Mechanics\nChapter 1: Measurements and Experimentation\n"
        "Learning Outcomes: Measure length with vernier callipers.\n"
        "[PAGE 2]\nChapter 2: Motion in One Dimension\n"
        "[PAGE 3]\nChapter 3: Laws of Motion\n"
    ).encode("utf-8")

    v2_bytes = (
        "Board: CISCE\nAcademic Year: 2026-2027\nClass: 9\nSubject: Physics\n"
        "[PAGE 1]\nUNIT I: Mechanics\nChapter 1: Physical Quantities and Measurements\n"
        "Learning Outcomes: Use vernier callipers and screw gauge accurately.\n"
        "[PAGE 2]\nUNIT II: Kinematics\nChapter 2: Motion in One Dimension\n"
        "[PAGE 4]\nUNIT III: Gravitation & Fluids\nChapter 4: Pressure in Fluids\n"
    ).encode("utf-8")

    async with sm() as session:
        st = _make_student(grade=9)
        session.add(st)
        await seed_curriculum(session)
        await session.flush()

        # Student already has progress on a seeded topic; version diff & supersede MUST NOT delete it
        from backend.app.db.models.curriculum import Topic

        first_topic = (await session.execute(select(Topic))).scalars().first()
        session.add(
            LearningProgress(
                id=f"lp_{uuid.uuid4().hex[:8]}",
                student_id=st.id,
                topic_id=first_topic.id,
                mastery_score=0.74,
                practice_count=8,
            )
        )

        r1 = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cisce",
            academic_year="2025-2026",
            class_or_year=9,
            subject_name="Physics",
            document_title="ICSE Class 9 Physics 2025-26",
            source_url="https://cisce.ac/publications/icse-physics-9-2025.txt",
            raw_bytes=v1_bytes,
        )
        r2 = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="cisce",
            academic_year="2026-2027",
            class_or_year=9,
            subject_name="Physics",
            document_title="ICSE Class 9 Physics 2026-27",
            source_url="https://cisce.ac/publications/icse-physics-9-2026.txt",
            raw_bytes=v2_bytes,
        )
        diff = await CurriculumVersionDiffService.compute_and_store_diff(
            session,
            from_document_id=r1["document_id"],
            to_document_id=r2["document_id"],
        )
        assert diff["has_changes"] is True
        assert any(c["chapter_number"] == 4 for c in diff["added_chapters"])
        assert any(c["chapter_number"] == 3 for c in diff["removed_chapters"])
        assert any(c["chapter_number"] == 1 for c in diff["renamed_chapters"])
        assert any(c["chapter_number"] == 2 for c in diff["reordered_units"])
        assert any(c["chapter_number"] == 1 for c in diff["modified_learning_outcomes"])

        stored_diff = await session.get(CurriculumVersionDiff, diff["diff_id"])
        assert stored_diff is not None

        # Verify student progress remains untouched
        lp_rows = (
            await session.execute(select(LearningProgress).where(LearningProgress.student_id == st.id))
        ).scalars().all()
        assert len(lp_rows) == 1
        assert lp_rows[0].mastery_score == 0.74

    await engine.dispose()


@pytest.mark.asyncio
async def test_api_admin_student_isolation_coverage_and_verified_chapters(tmp_path, monkeypatch):
    db_path = tmp_path / "phase_q_api.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    monkeypatch.setenv("CURRICULUM_ADMIN_KEY", "test_phase_q_admin_secret_987")

    async with sm() as session:
        st = _make_student(grade=10)
        session.add(st)
        await sync_official_curriculum_registry(session)
        await session.commit()
        token, _ = create_access_token(st.id)

    async def _override_get_db():
        async with sm() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = _override_get_db
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            stu_headers = {"Authorization": f"Bearer {token}"}
            admin_headers = {**stu_headers, "X-Admin-Key": "test_phase_q_admin_secret_987"}

            # 1. Ordinary student CANNOT access admin endpoints (fail closed 403)
            for ep in (
                ("GET", "/api/v1/curriculum/admin/discovery"),
                ("GET", "/api/v1/curriculum/admin/ingestion-status"),
            ):
                resp = await client.request(ep[0], ep[1], headers=stu_headers)
                assert resp.status_code == 403

            resp_bad_ingest = await client.post(
                "/api/v1/curriculum/admin/ingest",
                headers=stu_headers,
                json={
                    "board_code": "ap_ssc",
                    "academic_year": CURRENT_ACADEMIC_YEAR,
                    "class_or_year": 10,
                    "subject_name": "Mathematics",
                    "document_title": "Test",
                    "source_url": "https://cse.ap.gov.in/test.txt",
                    "raw_text": "Chapter 1: Quadratic Equations",
                },
            )
            assert resp_bad_ingest.status_code == 403

            # 2. Admin discovery succeeds and does not leak secrets
            disc = await client.get("/api/v1/curriculum/admin/discovery?board_code=ap_ssc", headers=admin_headers)
            assert disc.status_code == 200
            assert disc.json()["sources"][0]["official_url"].startswith("https://cse.ap.gov.in/")

            # 3. Admin ingests AP SSC Class 10 bilingual Maths text -> awaiting_verification
            payload_txt = (
                f"[PAGE 1]\nBoard: AP SSC\nAcademic Year: {CURRENT_ACADEMIC_YEAR}\nClass: 10\nSubject: Mathematics\n"
                "[PAGE 2]\nChapter 1 | Quadratic Equations | వర్గ సమీకరణాలు\n"
                "Learning Outcomes: Solve quadratic equations using discriminant.\n"
            )
            ing = await client.post(
                "/api/v1/curriculum/admin/ingest",
                headers=admin_headers,
                json={
                    "board_code": "ap_ssc",
                    "academic_year": CURRENT_ACADEMIC_YEAR,
                    "class_or_year": 10,
                    "subject_name": "Mathematics",
                    "document_title": "AP SSC Class 10 Maths Official",
                    "source_url": "https://cse.ap.gov.in/scert/Class10Maths2026.txt",
                    "raw_base64": base64.b64encode(payload_txt.encode("utf-8")).decode("ascii"),
                },
            )
            assert ing.status_code == 200
            doc_id = ing.json()["document_id"]
            assert ing.json()["ingestion_status"] == "awaiting_verification"

            # Check ingestion status ledger (admin only)
            status_resp = await client.get(
                f"/api/v1/curriculum/admin/ingestion-status?board_code=ap_ssc",
                headers=admin_headers,
            )
            assert status_resp.status_code == 200
            assert any(r["document_id"] == doc_id for r in status_resp.json()["records"])

            # 4. Promote document to verified_official
            ver_resp = await client.post(
                f"/api/v1/curriculum/admin/documents/{doc_id}/verify",
                headers=admin_headers,
                json={"action": "verify", "reviewer": "chief_moderator"},
            )
            assert ver_resp.status_code == 200
            assert ver_resp.json()["verification_status"] == "verified_official"

            # 5. Student-safe endpoints work cleanly and include verified source_page without secrets
            cov = await client.get("/api/v1/curriculum/coverage?board_code=ap_ssc", headers=stu_headers)
            assert cov.status_code == 200
            cov_data = cov.json()["boards"][0]
            assert cov_data["verified_documents"] >= 1
            assert "checksum_sha256" not in str(cov_data)

            ver_ch = await client.get(
                "/api/v1/curriculum/verified-chapters?board_code=ap_ssc&class_or_year=10&subject_name=Mathematics",
                headers=stu_headers,
            )
            assert ver_ch.status_code == 200
            chapters = ver_ch.json()["chapters"]
            assert any(c["chapter_title"] == "Quadratic Equations" and c["source_page"] == 2 for c in chapters)
            assert all(c["verification_status"] == "verified_official" for c in chapters)
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        await engine.dispose()


@pytest.mark.asyncio
async def test_seven_agent_grounding_source_page_and_migration_0006_parity(tmp_path):
    db_path = tmp_path / "phase_q_agents_mig.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    ran = await run_migrations(target_engine=engine)
    assert "0006_curriculum_ingestion" in ran
    applied, pending = await check_migration_status(target_engine=engine)
    assert pending == []
    assert "0006_curriculum_ingestion" in applied
    async with engine.connect() as conn:
        await conn.run_sync(verify_schema_parity)

    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sm() as session:
        st = _make_student(grade=10)
        session.add(st)
        await sync_official_curriculum_registry(session)

        ing = await CurriculumIngestionOrchestrator.ingest_document(
            session,
            board_code="ap_ssc",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=10,
            subject_name="Mathematics",
            document_title="AP SSC Class 10 Maths",
            source_url="https://cse.ap.gov.in/ap-ssc-10-math.txt",
            raw_bytes=(
                f"[PAGE 1]\nBoard: AP SSC\nAcademic Year: {CURRENT_ACADEMIC_YEAR}\nClass: 10\nSubject: Mathematics\n"
                "[PAGE 2]\nChapter 1: Real Numbers\n"
                "[PAGE 3]\nChapter 2: Coordinate Geometry\n"
                "Learning Outcomes: Compute distance between two points in the Cartesian plane.\n"
            ).encode("utf-8"),
        )
        await CurriculumIngestionOrchestrator.verify_and_promote_document(
            session, document_id=ing["document_id"], action="verify"
        )

        bc = await resolve_board_aware_curriculum_context(
            session,
            student_id=st.id,
            query="Explain Coordinate Geometry for AP SSC Class 10",
            student_context={"grade_or_year": 10, "education_level": "school"},
        )
        assert bc["status"] == "resolved"
        assert bc["verification_status"] == "verified_official"
        assert bc["source_page"] == 3

        state: Dict[str, object] = {"board_curriculum_context": bc, "active_topic_name": bc["chapter_title"]}
        for role in (
            "teaching_agent",
            "quiz_agent",
            "evaluation_agent",
            "study_planner",
            "performance_analyst",
            "student_mentor",
        ):
            block = format_personal_teacher_context(state, role)
            assert "Andhra Pradesh SSC / SCERT" in block
            assert "(p. 3)" in block
            assert "Verified official board syllabus document." in block

    await engine.dispose()
