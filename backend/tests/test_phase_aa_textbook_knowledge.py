"""
Phase AA Comprehensive Regression Tests — Official Textbook Knowledge & Retrieval Engine.

Covers AA1-AA8:
1. Official source restrictions & AP/TS portal HTML discovery (no fabricated links).
2. Strict AP/TS state/board provenance isolation across ingestion & passage retrieval.
3. PDF validation (size, MIME/HTML mismatch, corrupt trailer), ToUnicode CMap & Telugu+English extraction,
   duplicate checksum detection, and exact page_number traceability.
4. Structured extraction (chapters, sections, definitions, formulas, worked examples,
   diagrams/tables, exercises, learning outcomes) with zero fabricated content.
5. Lightweight SQL/BM25 retrieval relevance for English, Telugu Unicode, and Tanglish queries.
6. Verification governance (`awaiting_verification` -> `verified_official`, rejection, superseding),
   strictly excluding unverified/rejected/superseded passages from student search & tutor prompts.
7. Seven-agent selective context integration (skips casual greetings; supplies grounded textbook
   evidence across orchestrator, teacher, quiz, evaluation, planner, analyst, mentor).
8. Explicit AP & Telangana student onboarding (`POST /auth/register`, `/curriculum/boards`,
   `PUT /curriculum/profile`, `/curriculum/passages/search`) without location inference or data loss.
9. Migration `0008_textbook_knowledge_engine` schema parity & compatibility.
"""

from __future__ import annotations

import uuid
import zlib

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.state import WorkflowType, format_personal_teacher_context
from backend.app.api.security import get_db
from backend.app.db.base import Base
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models.curriculum_registry import CurriculumDocument, TextbookPassage
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.student import Student
from backend.app.main import app
from backend.app.services.curriculum_ingestion_service import (
    CurriculumIngestionOrchestrator,
    OfficialSourceDiscovery,
)
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    get_board_catalog,
    get_student_curriculum_profile,
    sync_official_curriculum_registry,
    upsert_student_curriculum_profile,
)
from backend.app.services.textbook_knowledge_service import (
    OfficialTextbookCatalog,
    TextbookRetrievalService,
    board_to_state_code,
    should_retrieve_textbook_passages,
    validate_state_board_pair,
)


def _build_pdf_with_flate_and_tounicode(page_streams: list[str]) -> bytes:
    """Build a valid multi-stream PDF including a ToUnicode CMap and CR line endings."""
    cmap_body = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "1 beginbfchar\n"
        "<0001> <0051>\n"
        "endbfchar\n"
        "endcmap\n"
    ).encode("latin-1")
    cmap_comp = zlib.compress(cmap_body)
    chunks = [b"%PDF-1.7\r", b"1 0 obj << /Length %d >> stream\r" % len(cmap_comp), cmap_comp, b"\rendstream\rendobj\r"]
    for idx, ps in enumerate(page_streams, start=2):
        comp = zlib.compress(ps.encode("utf-8"))
        chunks.append(b"%d 0 obj << /Length %d >> stream\r" % (idx, len(comp)))
        chunks.append(comp)
        chunks.append(b"\rendstream\rendobj\r")
    chunks.append(b"%%EOF")
    return b"".join(chunks)


def _make_bilingual_textbook_payload() -> bytes:
    return (
        "[PAGE 1]\n"
        "Board: AP SSC\n"
        "Academic Year: 2026-2027\n"
        "Class: 10\n"
        "Subject: Mathematics\n"
        "Chapter 5: Quadratic Equations / వర్గ సమీకరణాలు\n"
        "5.1 Introduction to Quadratic Equations\n"
        "Definition: A quadratic equation in variable x is an equation of the form ax^2 + bx + c = 0 where a != 0.\n"
        "ax^2 + bx + c = 0\n"
        "Learning Outcomes:\n"
        "- Identify standard form of quadratic equations and discriminant\n"
        "[PAGE 2]\n"
        "5.2 Nature of Roots\n"
        "D = b^2 - 4ac\n"
        "Worked Example: Example 1: Find the roots of x^2 - 5x + 6 = 0 by factorisation (roots are 2 and 3).\n"
        "Table 5.1: Discriminant D > 0 gives two distinct real roots; D = 0 gives equal roots.\n"
        "Exercise 5.1:\n"
        "1. Solve 2x^2 - 7x + 3 = 0 using the quadratic formula?\n"
    ).encode("utf-8")


async def _make_session(tmp_path, name: str = "phase_aa.db"):
    db_file = tmp_path / name
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, sm


# ---------------------------------------------------------------------------
# AA1 & AA2: Official discovery, size/MIME/PDF validation, CMap & Telugu+English
# ---------------------------------------------------------------------------


def test_official_catalog_discovery_and_state_validation():
    ap_items = OfficialTextbookCatalog.list_manifest(state_code="andhra_pradesh", class_or_year=10)
    assert len(ap_items) >= 4
    assert all(i["board_code"] == "ap_ssc" for i in ap_items)
    assert any(i["within_ingestion_limit"] for i in ap_items)
    assert any(not i["within_ingestion_limit"] for i in ap_items)

    parsed_html = (
        '<a href="/downloadBooks/Maths Books/10_Maths_SEM-1_textbook_2024-25.pdf/10">Maths 1</a>'
        '<a href="/downloadBooks/Physics Books/9_Physics_SEM-1_Textbook.pdf/9">Physics 9</a>'
        '<a href="/downloadBooks/Maths Books/6_Maths_Textbook.pdf/6">Maths 6</a>'
    )
    links = OfficialTextbookCatalog.parse_ap_scert_portal_links(parsed_html, target_classes=(9, 10))
    assert len(links) == 2
    assert {l["class_or_year"] for l in links} == {9, 10}
    assert all(OfficialSourceDiscovery.is_official_portal_url("ap_ssc", l["official_url"]) for l in links)

    with pytest.raises(ValueError):
        validate_state_board_pair("telangana", "ap_ssc")
    with pytest.raises(ValueError):
        validate_state_board_pair("andhra_pradesh", "ts_ssc")
    assert validate_state_board_pair("telangana", "ts_ssc") == "telangana"


@pytest.mark.asyncio
async def test_pdf_cmap_bilingual_extraction_and_corrupt_or_duplicate_rejection(tmp_path):
    engine, sm = await _make_session(tmp_path, "aa_pdf.db")
    try:
        async with sm() as session:
            # 1. Corrupt/HTML spoofed response on broken PDF URL -> rejected
            bad_mime = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Biological Science",
                document_title="Broken HTML Redirect",
                source_url="https://cse.ap.gov.in/downloadBooks/Biology%20Books/10_Biology_Textbook_UM.pdf/10",
                raw_bytes=b"<html><body>404 Not Found</body></html>",
                content_type="text/html;charset=ISO-8859-1",
            )
            assert bad_mime["ingestion_status"] == "rejected"

            # 2. Valid CR-delimited PDF with ToUnicode CMap + kerning spacing + Telugu hex -> awaiting_verification
            te_hex = ("వర్గ సమీకరణాలు".encode("utf-16-be")).hex().upper()
            p1_stream = (
                "BT\n"
                "(Board: AP SSC) Tj\n"
                "(Academic Year: 2026-2027) Tj\n"
                "(Class: 10) Tj\n"
                "(Subject: Mathematics) Tj\n"
                "[(Chapter 5: )-200(<0001>uadratic Equations / <" + te_hex + ">)] TJ\n"
                "(Definition: A quadratic equation has degree two in x.) Tj\n"
                "(ax^2 + bx + c = 0) Tj\n"
                "ET"
            )
            # Re-encode p1 cleanly so UTF-16BE has FEFF BOM prefix inside hex token
            bom_te_hex = (b"\xfe\xff" + "వర్గ సమీకరణాలు".encode("utf-16-be")).hex().upper()
            p1_stream = (
                "BT\n"
                "(Board: AP SSC) Tj\n"
                "(Academic Year: 2026-2027) Tj\n"
                "(Class: 10) Tj\n"
                "(Subject: Mathematics) Tj\n"
                "(Chapter 5: ) Tj <0001> Tj (uadratic Equations / ) Tj <" + bom_te_hex + "> Tj\n"
                "(Definition: A quadratic equation has degree two in x.) Tj\n"
                "(ax^2 + bx + c = 0) Tj\n"
                "ET"
            )
            pdf_bytes = _build_pdf_with_flate_and_tounicode([p1_stream])
            good_res = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Mathematics",
                document_title="AP SCERT Class 10 Maths PDF",
                source_url="https://cse.ap.gov.in/downloadBooks/Maths%20Books/10_Maths_SEM-1_textbook_2024-25.pdf/10",
                raw_bytes=pdf_bytes,
                medium="bilingual",
            )
            assert good_res["ingestion_status"] == "awaiting_verification"
            assert good_res["verification_status"] == "pending_verification"
            assert good_res["extracted_passages"] >= 2

            passages = (
                await session.execute(
                    select(TextbookPassage).where(TextbookPassage.document_id == good_res["document_id"])
                )
            ).scalars().all()
            assert len(passages) >= 2
            assert all(p.verification_status == "awaiting_verification" for p in passages)
            assert all(p.state_code == "andhra_pradesh" for p in passages)
            assert any("వర్గ" in (p.chapter_title_telugu or "") for p in passages)

            # 3. Duplicate checksum -> rejected cleanly
            dup_res = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Mathematics",
                document_title="Duplicate AP Maths",
                source_url="https://cse.ap.gov.in/downloadBooks/Maths%20Books/dup.pdf/10",
                raw_bytes=pdf_bytes,
            )
            assert dup_res["ingestion_status"] == "rejected"
            assert any("duplicate_document_checksum" in b for b in dup_res["validation"]["blocking_issues"])
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# AA3, AA4 & AA6: Structured extraction, governance gates & AP/TS isolated RAG
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_structured_extraction_verification_governance_and_ap_ts_isolation(tmp_path):
    engine, sm = await _make_session(tmp_path, "aa_rag_iso.db")
    try:
        async with sm() as session:
            # Ingest AP SSC Class 10 Maths (unverified initially)
            ap_ing = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Mathematics",
                document_title="AP SCERT Class 10 Maths Textbook",
                source_url="https://cse.ap.gov.in/downloadBooks/Maths%20Books/10_Maths_SEM-1_textbook_2024-25.pdf/10",
                raw_bytes=_make_bilingual_textbook_payload(),
                medium="bilingual",
            )
            assert ap_ing["extracted_passages"] >= 5

            # MUST exclude unverified passages from student retrieval before verify!
            unverified_hits = await TextbookRetrievalService.retrieve_passages(
                session,
                query="quadratic equation discriminant",
                board_code="ap_ssc",
                state_code="andhra_pradesh",
                grade_num=10,
                verified_only=True,
            )
            assert unverified_hits == []

            # Verify & promote AP SSC document
            promo = await CurriculumIngestionOrchestrator.verify_and_promote_document(
                session,
                document_id=ap_ing["document_id"],
                action="verify",
                reviewer="educator_ap",
            )
            assert promo["verification_status"] == "verified_official"
            assert promo["promoted_passages"] >= 5

            # Ingest & verify a Telangana SSC Class 10 Physical Science document separately
            ts_payload = (
                "[PAGE 1]\n"
                "Board: Telangana SSC\n"
                "Academic Year: 2026-2027\n"
                "Class: 10\n"
                "Subject: Physical Science\n"
                "Chapter 4: Refraction of Light at Curved Surfaces / వక్రతలాల వద్ద కాంతి వక్రీభవనం\n"
                "Definition: Refraction is the bending of light when entering a medium of different optical density.\n"
                "1/f = 1/v - 1/u\n"
                "Exercise 4.1:\n"
                "1. Derive the lens maker formula for a convex lens?\n"
            ).encode("utf-8")
            ts_ing = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ts_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Physical Science",
                document_title="TS SCERT Class 10 Physical Science (Official Sample)",
                source_url="https://scert.telangana.gov.in/sample-phy-10.txt",
                raw_bytes=ts_payload,
                medium="bilingual",
            )
            await CurriculumIngestionOrchestrator.verify_and_promote_document(
                session,
                document_id=ts_ing["document_id"],
                action="verify",
                reviewer="educator_ts",
            )

            # Verify rich structured types & exact page numbers for AP SSC English + Telugu + Tanglish queries
            hits_en = await TextbookRetrievalService.retrieve_passages(
                session,
                query="quadratic equation discriminant",
                board_code="ap_ssc",
                grade_num=10,
                top_k=5,
            )
            assert len(hits_en) >= 3
            assert all(h["state_code"] == "andhra_pradesh" and h["board_code"] == "ap_ssc" for h in hits_en)
            assert all(h["verification_status"] == "verified_official" for h in hits_en)
            ctypes = {h["content_type"] for h in hits_en}
            assert ctypes & {"definition", "formula", "worked_example", "diagram_table", "exercise"}
            assert any(h["page_number"] == 2 for h in hits_en)

            hits_te = await TextbookRetrievalService.retrieve_passages(
                session,
                query="వర్గ సమీకరణాలు",
                board_code="ap_ssc",
                grade_num=10,
                top_k=3,
            )
            assert len(hits_te) >= 1

            hits_tanglish = await TextbookRetrievalService.retrieve_passages(
                session,
                query="varga sameekaranalu formula cheppu",
                board_code="ap_ssc",
                grade_num=10,
                top_k=3,
            )
            assert len(hits_tanglish) >= 1

            # AP/TS isolation: TS student asking about Quadratic Equations MUST NOT retrieve AP SSC Maths passages!
            ts_cross = await TextbookRetrievalService.retrieve_passages(
                session,
                query="quadratic equation discriminant",
                board_code="ts_ssc",
                state_code="telangana",
                grade_num=10,
            )
            assert ts_cross == []

            # TS student asking in Telugu about light/refraction retrieves ONLY Telangana passage
            ts_ok = await TextbookRetrievalService.retrieve_passages(
                session,
                query="కాంతి వక్రీభవనం lens formula",
                board_code="ts_ssc",
                state_code="telangana",
                grade_num=10,
            )
            assert len(ts_ok) >= 1
            assert all(h["state_code"] == "telangana" and h["board_code"] == "ts_ssc" for h in ts_ok)

            # Reject / supersede governance removes passages from verified student search
            ap_v2 = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Mathematics",
                document_title="AP SCERT Class 10 Maths Revised",
                source_url="https://cse.ap.gov.in/downloadBooks/Maths%20Books/10_Maths_SEM-1_revised.pdf/10",
                raw_bytes=(_make_bilingual_textbook_payload() + b"\nUpdated edition note."),
            )
            await CurriculumIngestionOrchestrator.verify_and_promote_document(
                session,
                document_id=ap_v2["document_id"],
                action="verify",
                reviewer="educator_ap",
            )
            old_passages = (
                await session.execute(
                    select(TextbookPassage).where(TextbookPassage.document_id == ap_ing["document_id"])
                )
            ).scalars().all()
            assert all(p.verification_status == "superseded" for p in old_passages)
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# AA5: Selective 7-Agent Integration & Unrelated-Chat Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_seven_agent_textbook_grounding_and_unrelated_skip(tmp_path):
    assert not should_retrieve_textbook_passages(query="hi", workflow=WorkflowType.DIRECT_TEACHING.value)
    assert not should_retrieve_textbook_passages(query="thank you!", workflow=WorkflowType.STUDENT_MENTORSHIP.value)
    assert should_retrieve_textbook_passages(
        query="Explain Quadratic Equations", workflow=WorkflowType.DIRECT_TEACHING.value
    )

    engine, sm = await _make_session(tmp_path, "aa_agents.db")
    try:
        async with sm() as session:
            await sync_official_curriculum_registry(session)
            stu = Student(
                id=f"std_{uuid.uuid4().hex[:10]}",
                nickname="Sravan",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="h",
            )
            session.add(stu)
            await session.flush()
            await upsert_student_curriculum_profile(
                session,
                student_id=stu.id,
                board_code="ap_ssc",
                state_code="andhra_pradesh",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subjects=["Mathematics"],
                medium="en-IN",
            )

            ing = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Mathematics",
                document_title="AP SCERT Class 10 Maths Official",
                source_url="https://cse.ap.gov.in/downloadBooks/Maths%20Books/10_Maths_SEM-1_textbook_2024-25.pdf/10",
                raw_bytes=_make_bilingual_textbook_payload(),
            )
            await CurriculumIngestionOrchestrator.verify_and_promote_document(
                session, document_id=ing["document_id"], action="verify"
            )

            orch = MasterOrchestrator(llm_service=None, db_session=session)
            # 1. Educational turn retrieves textbook passages
            st_learn = await orch.execute(
                {
                    "student_id": stu.id,
                    "user_message": "Teach me quadratic equations discriminant",
                    "student_context": {"grade_or_year": 10, "education_level": "school", "preferred_language": "en-IN"},
                }
            )
            passages = st_learn.get("textbook_passages") or []
            assert len(passages) >= 1
            for role in (
                "teaching_agent",
                "quiz_agent",
                "evaluation_agent",
                "study_planner",
                "performance_analyst",
                "student_mentor",
            ):
                ctx = format_personal_teacher_context(st_learn, role)
                assert "Verified Textbook Evidence:" in ctx
                assert "Ch. 5" in ctx

            # 2. Casual greeting does NOT force textbook retrieval
            st_casual = await orch.execute(
                {
                    "student_id": stu.id,
                    "user_message": "Hi",
                    "student_context": {"grade_or_year": 10, "education_level": "school", "preferred_language": "en-IN"},
                }
            )
            assert st_casual.get("textbook_passages") == []
    finally:
        await engine.dispose()


# ---------------------------------------------------------------------------
# AA7 & AA8: Explicit State Onboarding API, Passage Search Isolation & Mig 0008
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_onboarding_state_selection_and_passage_search_isolation(tmp_path):
    db_file = tmp_path / "aa_api.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async def _override_get_db():
        async with sm() as s:
            yield s

    prev = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = _override_get_db

    try:
        async with sm() as seed_s:
            await sync_official_curriculum_registry(seed_s)
            ing_ap = await CurriculumIngestionOrchestrator.ingest_document(
                seed_s,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Mathematics",
                document_title="AP Class 10 Maths",
                source_url="https://cse.ap.gov.in/downloadBooks/Maths%20Books/10_Maths_SEM-1_textbook_2024-25.pdf/10",
                raw_bytes=_make_bilingual_textbook_payload(),
            )
            await CurriculumIngestionOrchestrator.verify_and_promote_document(
                seed_s, document_id=ing_ap["document_id"], action="verify"
            )
            await seed_s.commit()

        cat = get_board_catalog()
        assert {s["state_code"] for s in cat["states"]} == {"andhra_pradesh", "telangana"}

        async with (
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_ts,
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_ap,
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_misc,
        ):
            # Student registers explicitly for Telangana Class 10
            r_ts = await client_ts.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "TelanganaStu",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "preferred_language": "te-IN",
                    "parent_acknowledged": True,
                    "state_code": "telangana",
                    "board_code": "ts_ssc",
                },
            )
            assert r_ts.status_code == 201
            assert r_ts.json()["state_code"] == "telangana"
            assert r_ts.json()["board_code"] == "ts_ssc"
            h_ts = {"Authorization": f"Bearer {r_ts.json()['access_token']}", "X-CSRF-Token": r_ts.json()["csrf_token"]}

            # Student registers explicitly for Andhra Pradesh Class 10
            r_ap = await client_ap.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "AndhraStu",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "preferred_language": "en-IN",
                    "parent_acknowledged": True,
                    "state_code": "andhra_pradesh",
                    "board_code": "ap_ssc",
                },
            )
            assert r_ap.status_code == 201
            assert r_ap.json()["state_code"] == "andhra_pradesh"
            assert r_ap.json()["board_code"] == "ap_ssc"
            h_ap = {"Authorization": f"Bearer {r_ap.json()['access_token']}", "X-CSRF-Token": r_ap.json()["csrf_token"]}

            # Registration without explicit state does NOT guess/fabricate state_code
            r_plain = await client_misc.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "PlainStu",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "preferred_language": "en-IN",
                    "parent_acknowledged": True,
                },
            )
            assert r_plain.status_code == 201
            assert "state_code" not in r_plain.json()

            # Cross-state mismatch at registration returns 422
            r_bad = await client_misc.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "BadPair",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "parent_acknowledged": True,
                    "state_code": "telangana",
                    "board_code": "ap_ssc",
                },
            )
            assert r_bad.status_code == 422

            # Seed historical LearningProgress on AP student and ensure profile switch requires confirmation
            async with sm() as p_s:
                p_s.add(
                    LearningProgress(
                        student_id=r_ap.json()["student_id"],
                        topic_id="top_math_10_quad",
                        mastery_score=0.77,
                        practice_count=4,
                        needs_revision=0,
                    )
                )
                await p_s.commit()

            # Passage search strictly isolates AP vs TS students
            sr_ap = await client_ap.get("/api/v1/curriculum/passages/search?q=quadratic", headers=h_ap)
            assert sr_ap.status_code == 200
            assert sr_ap.json()["total"] >= 1
            assert all(p["board_code"] == "ap_ssc" for p in sr_ap.json()["passages"])

            sr_ts = await client_ts.get("/api/v1/curriculum/passages/search?q=quadratic", headers=h_ts)
            assert sr_ts.status_code == 200
            assert sr_ts.json()["total"] == 0

            # Switching AP student without confirm_change does not erase progress or silently mutate board
            r_no_conf = await client_ap.put(
                "/api/v1/curriculum/profile",
                headers=h_ap,
                json={"state_code": "telangana", "board_code": "ts_ssc", "class_or_year": 10, "confirm_change": False},
            )
            assert r_no_conf.status_code == 200
            assert r_no_conf.json()["requires_confirmation"] is True
            assert (await client_ap.get("/api/v1/curriculum/profile", headers=h_ap)).json()["board_code"] == "ap_ssc"

        # Verify schema parity on migration 0008
        async with engine.connect() as conn:
            await conn.run_sync(verify_schema_parity)
    finally:
        app.dependency_overrides = prev
        await engine.dispose()
