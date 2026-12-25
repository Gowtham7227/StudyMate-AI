"""
Phase Z Regression Tests — Telangana Curriculum Foundation & AP/TS Provenance Separation.

Covers:
1. AP/TS provenance isolation (AP SSC & AP Intermediate never reference TS SCERT / combined sources;
   healing pre-existing contaminated rows safely without deleting history).
2. `ts_ssc` registration across Classes 1-10, class-appropriate subjects (1-2 foundational,
   3-5 EVS, 6-8 General Science, 9-10 Physical + Biological Science), and Telugu/English/bilingual mediums.
3. Official-source allowlist enforcement for `scert.telangana.gov.in` and `tgbie.cgg.gov.in`,
   strictly rejecting cross-state and unofficial third-party domains.
4. Separate `ts_intermediate` (`tgbie.cgg.gov.in`) future scope cleanly isolated from `ts_ssc` and `ap_intermediate`.
5. Questionable legacy records (NCERT + TS translation stubs, combined TSBIE/BIEAP source)
   explicitly flagged (`requires_provenance_review`) instead of silently deleted or falsely certified.
6. Existing AP SSC / AP Intermediate resolution & registry behavior preserved.
7. Dry-run SCERT Telangana portal discovery captures structured metadata without downloading PDFs,
   creating unverified chapter rows, or promoting `verification_status` to `verified_official`.
8. Telangana query parsing & grounding honesty (`pending_verification` until official PDFs are ingested).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.db.base import Base
from backend.app.db.models.curriculum import CurriculumSource
from backend.app.db.models.curriculum_registry import (
    CurriculumDocument,
    CurriculumEntry,
    CurriculumIngestionRecord,
)
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import (
    LEGACY_PROVENANCE_REVIEW_FLAGS,
    VERIFIED_SOURCES,
    seed_curriculum,
)
from backend.app.services.curriculum_ingestion_service import (
    OFFICIAL_ALLOWED_HOSTS,
    CurriculumIngestionOrchestrator,
    OfficialSourceDiscovery,
)
from backend.app.services.curriculum_intelligence_service import (
    BOARD_REGISTRY,
    CURRENT_ACADEMIC_YEAR,
    OFFICIAL_PORTALS,
    audit_curriculum_provenance_isolation,
    derive_board_pathway,
    format_class_label,
    format_curriculum_grounding_context,
    get_board_catalog,
    get_student_curriculum_profile,
    get_subjects_for_board_class_stream,
    list_curriculum_documents,
    parse_curriculum_query,
    resolve_board_aware_curriculum_context,
    sync_official_curriculum_registry,
    upsert_student_curriculum_profile,
    validate_curriculum_selection,
)


def _make_student(
    nickname: str = "Kiran",
    edu: str = "school",
    grade: int = 10,
    stream: str | None = None,
    lang: str = "te-IN",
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


async def _make_session(tmp_path, name: str = "phase_z.db"):
    db_file = tmp_path / name
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, SessionFactory


@pytest.mark.asyncio
async def test_ap_ts_provenance_isolation_and_healing(tmp_path):
    engine, SessionFactory = await _make_session(tmp_path, "prov_iso.db")
    try:
        async with SessionFactory() as session:
            await seed_curriculum(session)
            await sync_official_curriculum_registry(session)

            # AP SSC documents must NEVER reference src_scert_telangana_2024 or scert.telangana.gov.in
            ap_docs = (
                await session.execute(
                    select(CurriculumDocument).where(CurriculumDocument.board_code == "ap_ssc")
                )
            ).scalars().all()
            assert len(ap_docs) >= 2
            for doc in ap_docs:
                assert doc.legacy_source_id != "src_scert_telangana_2024"
                assert "telangana" not in (doc.legacy_source_id or "").lower()
                assert "scert.telangana.gov.in" not in (doc.official_url or "").lower()
                assert doc.legacy_source_id == "src_scert_ap_2026"

            # AP Intermediate must use independent BIEAP source, not combined TSBIE/BIEAP
            ap_inter_docs = (
                await session.execute(
                    select(CurriculumDocument).where(CurriculumDocument.board_code == "ap_intermediate")
                )
            ).scalars().all()
            assert len(ap_inter_docs) >= 2
            for doc in ap_inter_docs:
                assert doc.legacy_source_id == "src_bieap_inter_2026"

            # Telangana documents have independent Telangana source IDs & await verification
            ts_docs = (
                await session.execute(
                    select(CurriculumDocument).where(
                        CurriculumDocument.board_code.in_(["ts_ssc", "ts_intermediate"])
                    )
                )
            ).scalars().all()
            assert len(ts_docs) == 2
            for doc in ts_docs:
                assert doc.verification_status == "pending_verification"
                assert doc.lifecycle_status == "awaiting_verification"
                assert doc.legacy_source_id in ("src_scert_telangana_2026", "src_tgbie_inter_2026")
                assert "scert.ap" not in (doc.official_url or "").lower()
                assert "cse.ap.gov.in" not in (doc.official_url or "").lower()
                assert "bieap.apcfss.in" not in (doc.official_url or "").lower()

            # Simulate a pre-Phase-Z DB with contaminated cdoc_ap_ssc_current and verify self-healing
            ap_cur = await session.get(CurriculumDocument, "cdoc_ap_ssc_current")
            assert ap_cur is not None
            ap_cur.legacy_source_id = "src_scert_telangana_2024"
            await session.flush()

            audit_bad = await audit_curriculum_provenance_isolation(session)
            # sync inside audit heals pre-Phase-Z AP SSC contamination automatically
            assert audit_bad["clean"] is True
            assert audit_bad["contamination_errors"] == []
            assert (await session.get(CurriculumDocument, "cdoc_ap_ssc_current")).legacy_source_id == "src_scert_ap_2026"
    finally:
        await engine.dispose()


def test_ts_ssc_registration_classes_subjects_and_mediums():
    assert "ts_ssc" in BOARD_REGISTRY
    ts = BOARD_REGISTRY["ts_ssc"]
    assert ts["official_url"] == "https://scert.telangana.gov.in/"
    assert ts["classes"] == list(range(1, 11))
    assert set(ts["mediums"]) == {"te-IN", "en-IN", "bilingual"}

    # Classes 1-2: foundational subjects without EVS/Social Studies
    for cls in (1, 2):
        subjs = get_subjects_for_board_class_stream("ts_ssc", cls)
        assert set(subjs) == {"Telugu", "English", "Mathematics"}
        assert "Environmental Studies (EVS)" not in subjs
        assert "Physical Science" not in subjs
        pw, _ = derive_board_pathway("ts_ssc", cls)
        assert pw == "ts_ssc_foundational"

    # Classes 3-5: adds EVS, still no bifurcated Physics/Bio
    for cls in (3, 4, 5):
        subjs = get_subjects_for_board_class_stream("ts_ssc", cls)
        assert "Environmental Studies (EVS)" in subjs
        assert "Physical Science" not in subjs

    # Classes 6-8: adds Hindi, General Science, Social Studies
    for cls in (6, 7, 8):
        subjs = get_subjects_for_board_class_stream("ts_ssc", cls)
        assert "General Science" in subjs
        assert "Social Studies" in subjs
        assert "Physical Science" not in subjs

    # Classes 9-10: Physical Science & Biological Science + Social Studies + Languages
    for cls in (9, 10):
        subjs = get_subjects_for_board_class_stream("ts_ssc", cls)
        assert "Physical Science" in subjs
        assert "Biological Science" in subjs
        assert "General Science" not in subjs

    # Validation checks: Class 11 invalid for ts_ssc; Physical Science invalid for Class 4
    with pytest.raises(ValueError):
        validate_curriculum_selection(board_code="ts_ssc", academic_year=CURRENT_ACADEMIC_YEAR, class_or_year=11)
    with pytest.raises(ValueError):
        validate_curriculum_selection(
            board_code="ts_ssc",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=4,
            subjects=["Physical Science"],
        )

    sel_c10 = validate_curriculum_selection(
        board_code="ts_ssc",
        academic_year=CURRENT_ACADEMIC_YEAR,
        class_or_year=10,
        subjects=["Mathematics", "Physical Science"],
        medium="te-IN",
    )
    assert sel_c10["board_code"] == "ts_ssc"
    assert sel_c10["medium"] == "te-IN"
    assert sel_c10["official_url"] == "https://scert.telangana.gov.in/"


@pytest.mark.asyncio
async def test_ts_official_allowlist_and_cross_state_domain_rejection():
    assert "scert.telangana.gov.in" in OFFICIAL_ALLOWED_HOSTS["ts_ssc"]
    assert "tgbie.cgg.gov.in" in OFFICIAL_ALLOWED_HOSTS["ts_intermediate"]

    # Valid TS URLs
    assert OfficialSourceDiscovery.is_official_portal_url("ts_ssc", "https://scert.telangana.gov.in/")
    assert OfficialSourceDiscovery.is_official_portal_url(
        "ts_ssc", "https://scert.telangana.gov.in/Worksheets-2026/index.html"
    )
    assert OfficialSourceDiscovery.is_official_portal_url("ts_intermediate", "https://tgbie.cgg.gov.in/")

    # Cross-state domains MUST be rejected cleanly
    assert not OfficialSourceDiscovery.is_official_portal_url("ap_ssc", "https://scert.telangana.gov.in/")
    assert not OfficialSourceDiscovery.is_official_portal_url(
        "ts_ssc", "https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual"
    )
    assert not OfficialSourceDiscovery.is_official_portal_url("ap_intermediate", "https://tgbie.cgg.gov.in/")
    assert not OfficialSourceDiscovery.is_official_portal_url("ts_intermediate", "https://bieap.apcfss.in/")

    # Third-party unofficial site rejected
    assert not OfficialSourceDiscovery.is_official_portal_url(
        "ts_ssc", "https://unofficial-ts-notes.example.com/class10.pdf"
    )


def test_ts_intermediate_separated_as_future_scope():
    assert "ts_intermediate" in BOARD_REGISTRY
    ts_inter = BOARD_REGISTRY["ts_intermediate"]
    assert ts_inter["future_scope"] is True
    assert ts_inter["official_url"] == OFFICIAL_PORTALS["ts_intermediate"]
    assert ts_inter["classes"] == [1, 2]
    assert ts_inter["streams_by_grade"] == {1: ["MPC", "BiPC"], 2: ["MPC", "BiPC"]}

    # Year 1 vs Year 2 & MPC vs BiPC separation preserved
    mpc_y1 = get_subjects_for_board_class_stream("ts_intermediate", 1, "MPC")
    bipc_y2 = get_subjects_for_board_class_stream("ts_intermediate", 2, "BiPC")
    assert "Mathematics (Year 1)" in mpc_y1
    assert "Botany (Year 2)" in bipc_y2 and "Mathematics (Year 2)" not in bipc_y2
    assert format_class_label("ts_intermediate", 1) == "First Year"
    assert format_class_label("ts_intermediate", 2) == "Second Year"

    cat = get_board_catalog()
    by_code = {b["board_code"]: b for b in cat["boards"]}
    assert set(by_code.keys()) == {
        "ap_ssc",
        "ts_ssc",
        "cbse",
        "cisce",
        "ap_intermediate",
        "ts_intermediate",
    }
    assert by_code["ts_intermediate"]["future_scope"] is True
    assert by_code["ts_ssc"]["future_scope"] is False
    assert "ts_intermediate" in cat["extensible_future_boards"]


@pytest.mark.asyncio
async def test_legacy_questionable_provenance_flagged_and_preserved(tmp_path):
    engine, SessionFactory = await _make_session(tmp_path, "legacy_flags.db")
    try:
        async with SessionFactory() as session:
            await seed_curriculum(session)
            await sync_official_curriculum_registry(session)

            # Historical sources preserved (NOT silently deleted)
            src_ids = {s.id for s in (await session.execute(select(CurriculumSource))).scalars().all()}
            expected_ids = {s["id"] for s in VERIFIED_SOURCES}
            assert expected_ids.issubset(src_ids)
            assert "src_scert_ap_2026" in src_ids
            assert "src_scert_telangana_2026" in src_ids
            assert "src_telugu_akademi_inter_2024" in src_ids
            assert "src_telugu_akademi_inter_2024" in LEGACY_PROVENANCE_REVIEW_FLAGS

            audit = await audit_curriculum_provenance_isolation(session)
            assert audit["clean"] is True
            assert audit["flagged_count"] > 0

            flagged_reasons = {r["reason"] for r in audit["flagged_legacy_records"]}
            assert "combined_ap_ts_source_needs_board_separation" in flagged_reasons
            assert "ncert_english_with_telangana_translation_stub_needs_state_specific_verification" in flagged_reasons
            assert "ap_ssc_entry_links_legacy_ncert_telangana_stub" in flagged_reasons
            # Explicitly verify flagged records are NOT auto-certified
            assert all(r["auto_certified"] is False for r in audit["flagged_legacy_records"])
            assert all(r["status"] == "requires_provenance_review" for r in audit["flagged_legacy_records"])
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_dry_run_scert_telangana_discovery_does_not_ingest_or_promote(tmp_path):
    engine, SessionFactory = await _make_session(tmp_path, "dry_run_ts.db")
    try:
        async with SessionFactory() as session:
            await sync_official_curriculum_registry(session)
            before_entries = len((await session.execute(select(CurriculumEntry))).scalars().all())
            before_ing = len((await session.execute(select(CurriculumIngestionRecord))).scalars().all())

            sample_html = (
                '<a href="./pdf/publication/general/academic calendar 2026-27_ (1).pdf">Academic Calendar</a>'
                '<a href="./Displaycontent.aspx?encry=XYZ123">Text Books</a>'
                '<a href="./Worksheets-2026/index.html">Worksheets 2026</a>'
            )
            dry = OfficialSourceDiscovery.discover_telangana_scert_dry_run(portal_html=sample_html)
            assert dry["board_code"] == "ts_ssc"
            assert dry["portal_url"] == "https://scert.telangana.gov.in/"
            assert dry["is_official_domain"] is True
            assert dry["dry_run"] is True
            assert dry["pdf_downloaded"] is False
            assert dry["ingested"] is False
            assert dry["auto_promoted"] is False
            assert dry["total_class_subject_medium_slots"] > 0
            assert len(dry["observed_portal_links"]) == 3

            # Verify every required metadata field exists on catalog entries & status stays pending
            for item in dry["catalog_entries"]:
                assert item["official_url"] == "https://scert.telangana.gov.in/"
                assert 1 <= item["class_or_year"] <= 10
                assert item["subject"]
                assert item["medium"] in ("te-IN", "en-IN")
                assert item["academic_year"] == CURRENT_ACADEMIC_YEAR
                assert item["document_format"] == "html_portal_index"
                assert item["discovery_timestamp"]
                assert item["source_title"]
                assert item["availability"]
                assert item["extraction_readiness"]
                assert item["verification_status"] == "pending_verification"
                assert item["pdf_downloaded"] is False
                assert item["ingested"] is False

            # Zero DB mutation: no CurriculumEntry or CurriculumIngestionRecord created, TS doc stays pending
            after_entries = len((await session.execute(select(CurriculumEntry))).scalars().all())
            after_ing = len((await session.execute(select(CurriculumIngestionRecord))).scalars().all())
            assert after_entries == before_entries
            assert after_ing == before_ing

            ts_doc = await session.get(CurriculumDocument, "cdoc_ts_ssc_pending_2026")
            assert ts_doc is not None
            assert ts_doc.verification_status == "pending_verification"
            assert ts_doc.lifecycle_status == "awaiting_verification"

            # Verify ingestion pipeline rejects unofficial third-party domain & blocks promotion for TS
            bad_res = await CurriculumIngestionOrchestrator.ingest_document(
                session,
                board_code="ts_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subject_name="Physical Science",
                document_title="Third Party Notes",
                source_url="https://fake-telangana-notes.example.org/phy.pdf",
                raw_bytes=b"Fake",
            )
            assert bad_res["ingestion_status"] == "rejected"
            assert bad_res["verification_status"] == "third_party_discovery_unverified"
            assert "unverified_non_official_source_domain" in bad_res["validation"]["blocking_issues"]
            with pytest.raises(ValueError):
                await CurriculumIngestionOrchestrator.verify_and_promote_document(
                    session,
                    document_id=bad_res["document_id"],
                    action="verify",
                )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ts_profile_query_resolution_and_ap_regression_preserved(tmp_path):
    engine, SessionFactory = await _make_session(tmp_path, "ts_resolve.db")
    try:
        async with SessionFactory() as session:
            await seed_curriculum(session)
            await sync_official_curriculum_registry(session)

            stu_ts = _make_student("Harsha", "school", 10, None, "te-IN")
            stu_ap = _make_student("Divya", "school", 10, None, "te-IN")
            session.add_all([stu_ts, stu_ap])
            await session.flush()

            # Save TS SSC Class 10 student profile
            res_ts = await upsert_student_curriculum_profile(
                session,
                student_id=stu_ts.id,
                board_code="ts_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subjects=["Mathematics", "Physical Science", "Biological Science"],
                medium="te-IN",
            )
            assert res_ts["updated"] is True
            prof_ts = await get_student_curriculum_profile(session, student_id=stu_ts.id)
            assert prof_ts["board_code"] == "ts_ssc"
            assert prof_ts["pathway"] == "ts_ssc_secondary"

            # Query parsing cleanly separates Telangana vs AP boards
            assert parse_curriculum_query("Explain TS SSC Class 10 Physical Science")["board_hint"] == "ts_ssc"
            assert parse_curriculum_query("SCERT Telangana Class 4 EVS")["board_hint"] == "ts_ssc"
            assert parse_curriculum_query("TGBIE First Year MPC Trigonometry")["board_hint"] == "ts_intermediate"
            assert parse_curriculum_query("AP SSC Class 10 Quadratic Equations")["board_hint"] == "ap_ssc"
            assert parse_curriculum_query("BIEAP First Year MPC Trigonometry")["board_hint"] == "ap_intermediate"

            # TS query MUST stay pending_verification honestly (never falsely verified from legacy NCERT stubs)
            ctx_ts = await resolve_board_aware_curriculum_context(
                session,
                student_id=stu_ts.id,
                query="Explain Quadratic Equations for TS SSC Class 10",
                student_context={"grade_or_year": 10, "education_level": "school"},
            )
            assert ctx_ts["source_board"] == "ts_ssc"
            assert ctx_ts["verification_status"] == "pending_verification"
            block_ts = format_curriculum_grounding_context({"board_curriculum_context": ctx_ts}, "teaching_agent")
            assert "pending verification" in block_ts.lower()
            assert "Telangana SSC / SCERT" in block_ts

            # AP SSC regression preserved: resolves cleanly to AP SSC entry
            await upsert_student_curriculum_profile(
                session,
                student_id=stu_ap.id,
                board_code="ap_ssc",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year=10,
                subjects=["Mathematics", "Physical Science"],
                medium="bilingual",
            )
            ctx_ap = await resolve_board_aware_curriculum_context(
                session,
                student_id=stu_ap.id,
                query="Explain AP SSC Class 10 Quadratic Equations",
                student_context={"grade_or_year": 10, "education_level": "school"},
            )
            assert ctx_ap["status"] == "resolved"
            assert ctx_ap["source_board"] == "ap_ssc"
            assert ctx_ap["verification_status"] == "verified_official"
            assert ctx_ap["official_url"] == "https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual"
    finally:
        await engine.dispose()
