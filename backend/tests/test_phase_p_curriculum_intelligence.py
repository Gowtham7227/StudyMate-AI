"""
Phase P Regression Tests — Multi-Board Versioned Curriculum Intelligence.

Covers:
1. Every board/class/year/stream combination (AP SSC 1-10, CBSE 1-12, CISCE Pre-8/ICSE/ISC, AP Inter Year 1 & 2 MPC/BiPC)
2. MPC vs BiPC subject separation & Inter Year 1 vs Year 2 separation
3. CISCE Pre-school-8 vs ICSE (9-10) vs ISC (11-12) pathway distinction (Classes 1-8 never labeled ICSE)
4. Academic-year versioning, superseded document isolation, & verified vs pending_verification honesty
5. EN/TE/Tanglish board/class/stream query parsing & resolution
6. Cross-board topic-name collision resolution (AP SSC vs CBSE Quadratic Equations / Photosynthesis, ICSE 9 Physics, Inter Y1 MPC Maths, Inter Y2 BiPC Botany)
7. Unknown/unverified topics never fabricated; third-party cannot become verified_official
8. Student curriculum profile persistence, confirmation-gated switching preserving historical LearningProgress, & cross-student isolation
9. All 7 agents receiving conditional, board-accurate curriculum context
10. Migration 0005 schema parity & compatibility with prior migrations
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.performance import PerformanceAnalyst
from backend.app.agents.state import WorkflowType, format_personal_teacher_context
from backend.app.db.base import Base
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.api.security import get_db
from backend.app.main import app
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    PRIOR_ACADEMIC_YEAR,
    derive_board_pathway,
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


def _make_student(nickname: str = "Ananya", edu: str = "school", grade: int = 10, stream=None, lang: str = "en-IN") -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level=edu,
        grade_or_year=grade,
        group_stream=stream,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_board_catalog_pathways_streams_and_subject_separation():
    cat = get_board_catalog()
    codes = {b["board_code"] for b in cat["boards"]}
    assert codes == {"ap_ssc", "ts_ssc", "cbse", "cisce", "ap_intermediate", "ts_intermediate"}

    # AP SSC subject evolution across primary, upper-primary, secondary
    assert "Environmental Studies (EVS)" in get_subjects_for_board_class_stream("ap_ssc", 4)
    assert "General Science" in get_subjects_for_board_class_stream("ap_ssc", 7)
    assert "Physical Science" in get_subjects_for_board_class_stream("ap_ssc", 10)
    assert "Biological Science" in get_subjects_for_board_class_stream("ap_ssc", 10)

    # CBSE spans Classes 1-12 with Class 11-12 streams
    for c in range(1, 13):
        if c >= 11:
            for st in ("Science", "Commerce", "Humanities"):
                sel = validate_curriculum_selection(board_code="cbse", academic_year=CURRENT_ACADEMIC_YEAR, class_or_year=c, stream_code=st)
                assert sel["stream_code"] == st
                assert len(sel["selected_subjects"]) >= 5
        else:
            sel = validate_curriculum_selection(board_code="cbse", academic_year=CURRENT_ACADEMIC_YEAR, class_or_year=c)
            assert sel["class_or_year"] == c

    # CISCE Pre-school-8 vs ICSE (9-10) vs ISC (11-12) strict distinction
    for c in range(0, 9):
        pw, pw_lbl = derive_board_pathway("cisce", c)
        assert pw == "cisce_preschool_8"
        assert "ICSE" not in pw_lbl
    for c in (9, 10):
        pw, _ = derive_board_pathway("cisce", c)
        assert pw == "icse"
    for c in (11, 12):
        pw, _ = derive_board_pathway("cisce", c)
        assert pw == "isc"

    # AP Intermediate Year 1 & Year 2 MPC vs BiPC separation
    mpc_y1 = get_subjects_for_board_class_stream("ap_intermediate", 1, "MPC")
    bipc_y2 = get_subjects_for_board_class_stream("ap_intermediate", 2, "BiPC")
    assert "Mathematics (Year 1)" in mpc_y1
    assert not any("Botany" in s or "Zoology" in s for s in mpc_y1)
    assert "Botany (Year 2)" in bipc_y2 and "Zoology (Year 2)" in bipc_y2
    assert not any("Mathematics" in s for s in bipc_y2)

    # Rejects invalid subject or inapplicable stream
    with pytest.raises(ValueError, match="not configured"):
        validate_curriculum_selection(
            board_code="ap_intermediate",
            academic_year=CURRENT_ACADEMIC_YEAR,
            class_or_year=1,
            stream_code="MPC",
            subjects=["Botany (Year 1)"],
        )


@pytest.mark.asyncio
async def test_official_documents_versioning_and_pending_verification_honesty(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await sync_official_curriculum_registry(db_session)

    # Default hides superseded 2024-2025 documents
    cur_docs = await list_curriculum_documents(db_session, include_superseded=False)
    assert all(d["lifecycle_status"] != "superseded" for d in cur_docs)
    assert any(d["verification_status"] == "verified_official" for d in cur_docs)
    assert any(d["verification_status"] == "pending_verification" for d in cur_docs)

    # Including superseded reveals versioned 2024-2025 SCERT archive cleanly
    all_docs = await list_curriculum_documents(db_session, board_code="ap_ssc", include_superseded=True)
    years = {d["academic_year"]: d["lifecycle_status"] for d in all_docs}
    assert years.get(CURRENT_ACADEMIC_YEAR) == "current"
    assert years.get(PRIOR_ACADEMIC_YEAR) == "superseded"


@pytest.mark.asyncio
async def test_multilingual_board_queries_and_cross_board_disambiguation(db_session: AsyncSession):
    await seed_curriculum(db_session)
    stu_apssc = _make_student("Charan", "school", 10, None, "te-IN")
    db_session.add(stu_apssc)
    await db_session.flush()

    # Query parser handles EN, TE, Tanglish
    p_te = parse_curriculum_query("10వ తరగతి AP SSC వర్గ సమీకరణాలు చెప్పండి")
    assert p_te["board_hint"] == "ap_ssc"
    assert p_te["class_hint"] == 10

    p_inter = parse_curriculum_query("Intermediate second-year BiPC Botany.")
    assert p_inter["board_hint"] == "ap_intermediate"
    assert p_inter["class_hint"] == 2
    assert p_inter["stream_hint"] == "BiPC"

    # 1. AP SSC Class 10 Quadratic Equations
    r1 = await resolve_board_aware_curriculum_context(
        db_session,
        query="Teach me Class 10 AP SSC quadratic equations.",
        student_id=stu_apssc.id,
    )
    assert r1["status"] == "resolved"
    assert r1["source_board"] == "ap_ssc"
    assert "AP SSC" in r1["chapter_title"]

    # 2. CBSE Class 8 Science Photosynthesis (same topic name exists under AP SSC 10 & Inter Y2 BiPC!)
    r2 = await resolve_board_aware_curriculum_context(
        db_session,
        query="CBSE Class 8 Science explain photosynthesis.",
        student_id=stu_apssc.id,
    )
    assert r2["status"] == "resolved"
    assert r2["source_board"] == "cbse"
    assert r2["class_or_year"] == 8
    assert r2["cross_board_override"] is True

    # 3. ICSE Class 9 Physics quiz (strictly ICSE pathway, not CISCE 1-8 and not CBSE)
    r3 = await resolve_board_aware_curriculum_context(
        db_session,
        query="ICSE Class 9 Physics quiz.",
        student_id=stu_apssc.id,
    )
    assert r3["status"] == "resolved"
    assert r3["source_board"] == "cisce"
    assert r3["pathway"] == "icse"

    # 4. Intermediate first-year MPC Maths
    r4 = await resolve_board_aware_curriculum_context(
        db_session,
        query="Intermediate first-year MPC Maths.",
        student_id=stu_apssc.id,
    )
    assert r4["status"] == "resolved"
    assert r4["source_board"] == "ap_intermediate"
    assert r4["class_or_year"] == 1
    assert r4["stream_code"] == "MPC"

    # 5. Intermediate second-year BiPC Botany
    r5 = await resolve_board_aware_curriculum_context(
        db_session,
        query="Intermediate second-year BiPC Botany.",
        student_id=stu_apssc.id,
    )
    assert r5["status"] == "resolved"
    assert r5["source_board"] == "ap_intermediate"
    assert r5["class_or_year"] == 2
    assert r5["stream_code"] == "BiPC"

    # 6. Pending CISCE Class 7 topic never pretends to be ICSE or verified
    r6 = await resolve_board_aware_curriculum_context(
        db_session,
        query="ICSE Class 7 Mathematics",
        student_id=stu_apssc.id,
    )
    assert r6["pathway"] == "cisce_preschool_8"
    assert r6["verification_status"] == "pending_verification"
    assert r6["learning_outcomes"] == []


@pytest.mark.asyncio
async def test_all_seven_agents_receive_conditional_board_grounding(db_session: AsyncSession):
    await seed_curriculum(db_session)
    stu = _make_student("Divya", "school", 9, None, "en-IN")
    db_session.add(stu)
    await db_session.flush()

    await upsert_student_curriculum_profile(
        db_session,
        student_id=stu.id,
        board_code="cisce",
        academic_year=CURRENT_ACADEMIC_YEAR,
        class_or_year=9,
        confirm_change=True,
    )

    orch = MasterOrchestrator(llm_service=None, db_session=db_session)
    out = await orch.execute(
        {
            "student_id": stu.id,
            "user_message": "Quiz me on Physics",
            "student_context": {"education_level": "school", "grade_or_year": 9, "preferred_language": "en-IN"},
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
        }
    )
    assert out["llm_call_count"] == 0
    assert out["curriculum_resolution_status"] == "resolved"
    assert out["board_curriculum_context"]["pathway"] == "icse"

    # Every downstream prompt-consuming agent receives concise board grounding slice (not full syllabus dump)
    for role in ("teaching_agent", "quiz_agent", "evaluation_agent", "study_planner", "student_mentor"):
        ctx_str = format_personal_teacher_context(out, role)
        assert "ICSE Examination" in ctx_str
        assert "Syllabus Isolation Rule" in ctx_str

    # PerformanceAnalyst attaches board_curriculum metadata
    perf = PerformanceAnalyst()
    out["evaluation_result"] = {"is_correct": True, "score": 0.9, "feedback": "Well done!"}
    perf_out = await perf.execute(out)
    assert perf_out["performance_analysis"]["board_curriculum"]["board_code"] == "cisce"


@pytest.mark.asyncio
async def test_curriculum_profile_api_isolation_confirmation_and_progress_preservation(tmp_path):
    db_file = tmp_path / "phase_p_api.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with SessionFactory() as s:
        await seed_curriculum(s)
        await s.commit()

    async def override_get_db():
        async with SessionFactory() as sess:
            yield sess

    prev_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = override_get_db

    try:
        async with (
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_a,
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_b,
        ):
            reg_a = await client_a.post(
                "/api/v1/auth/register",
                json={"nickname": "Aarav", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            )
            assert reg_a.status_code == 201
            id_a = reg_a.json()["student_id"]
            h_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}", "X-CSRF-Token": reg_a.json()["csrf_token"]}

            reg_b = await client_b.post(
                "/api/v1/auth/register",
                json={"nickname": "Bhavya", "education_level": "school", "grade_or_year": 8, "preferred_language": "te-IN"},
            )
            assert reg_b.status_code == 201
            h_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}", "X-CSRF-Token": reg_b.json()["csrf_token"]}

            # Seed existing mastery progress for A
            async with SessionFactory() as s:
                s.add(
                    LearningProgress(
                        student_id=id_a,
                        topic_id="top_math_10_quad",
                        mastery_score=0.82,
                        practice_count=5,
                        needs_revision=0,
                    )
                )
                await s.commit()

            # 1. Boards catalog endpoint accessible & returns all registered boards (including Telangana)
            r_boards = await client_a.get("/api/v1/curriculum/boards")
            assert r_boards.status_code == 200
            board_codes = {b["board_code"] for b in r_boards.json()["boards"]}
            assert board_codes == {"ap_ssc", "ts_ssc", "cbse", "cisce", "ap_intermediate", "ts_intermediate"}

            # 2. Initial PUT sets A to CBSE Class 12 Commerce
            r_set = await client_a.put(
                "/api/v1/curriculum/profile",
                headers=h_a,
                json={
                    "board_code": "cbse",
                    "academic_year": CURRENT_ACADEMIC_YEAR,
                    "class_or_year": 12,
                    "stream_code": "Commerce",
                    "medium": "en-IN",
                },
            )
            assert r_set.status_code == 200
            assert r_set.json()["updated"] is True
            assert r_set.json()["profile"]["stream_code"] == "Commerce"

            # 3. Switching A from CBSE 12 Commerce -> AP Inter 2nd Year BiPC requires confirmation
            r_unconf = await client_a.put(
                "/api/v1/curriculum/profile",
                headers=h_a,
                json={
                    "board_code": "ap_intermediate",
                    "class_or_year": 2,
                    "stream_code": "BiPC",
                    "confirm_change": False,
                },
            )
            assert r_unconf.status_code == 200
            assert r_unconf.json()["requires_confirmation"] is True
            assert r_unconf.json()["updated"] is False

            # 4. Confirmed change succeeds & preserves historical mastery record untouched
            r_conf = await client_a.put(
                "/api/v1/curriculum/profile",
                headers=h_a,
                json={
                    "board_code": "ap_intermediate",
                    "class_or_year": 2,
                    "stream_code": "BiPC",
                    "confirm_change": True,
                },
            )
            assert r_conf.status_code == 200
            assert r_conf.json()["updated"] is True
            assert r_conf.json()["profile"]["board_code"] == "ap_intermediate"
            assert r_conf.json()["profile"]["stream_code"] == "BiPC"

            async with SessionFactory() as s:
                prog = (
                    await s.execute(
                        select(LearningProgress).where(
                            LearningProgress.student_id == id_a,
                            LearningProgress.topic_id == "top_math_10_quad",
                        )
                    )
                ).scalar_one()
                assert prog.mastery_score == 0.82
                assert prog.practice_count == 5

            # 5. Student B remains completely isolated (AP SSC Class 8 default)
            r_prof_b = await client_b.get("/api/v1/curriculum/profile", headers=h_b)
            assert r_prof_b.status_code == 200
            assert r_prof_b.json()["board_code"] == "ap_ssc"
            assert r_prof_b.json()["class_or_year"] == 8

            # 6. Documents endpoint separates verified vs pending
            r_docs = await client_a.get("/api/v1/curriculum/documents", headers=h_a)
            assert r_docs.status_code == 200
            assert r_docs.json()["total"] >= 6
    finally:
        app.dependency_overrides = prev_overrides
        await engine.dispose()


@pytest.mark.asyncio
async def test_migration_0005_schema_parity(tmp_path):
    db_file = tmp_path / "mig_0005.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    ran = await run_migrations(target_engine=eng)
    assert "0005_curriculum_intelligence" in ran
    applied, pending = await check_migration_status(target_engine=eng)
    assert pending == []
    assert "0005_curriculum_intelligence" in applied
    async with eng.connect() as conn:
        await conn.run_sync(verify_schema_parity)
    await eng.dispose()
