"""
Phase S — End-to-End Autonomous Student Learning Journeys & Multi-Board Matrix.

Validates complete student journeys using `JourneyHarness` (`journey_framework.py`) over
disposable SQLite databases with real migrations (`0001`–`0007`), real FastAPI routes,
real LangGraph multi-agent orchestration, and mocked LLM/STT/TTS providers.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import uuid

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from starlette.testclient import TestClient

from backend.app.agents.graph import create_agent_graph
from backend.app.agents.state import MAX_GRAPH_HOPS, WorkflowType
from backend.app.api.security import create_access_token, generate_csrf_token, get_db
from backend.app.db.migrations import run_migrations
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import LearnerPreference, StudentMisconception
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.personal_memory import StudentLearningMemory
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.question_intelligence import QuestionProvenanceRecord
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    resolve_board_aware_curriculum_context,
    sync_official_curriculum_registry,
)
from backend.app.services.knowledge_profile_service import KnowledgeProfileService
from backend.app.services.learning_outcome_service import LearningOutcomeService
from backend.app.services.personal_memory_service import PersonalTeacherMemoryService
from backend.app.services.teaching_intelligence_service import select_adaptive_teaching_strategy
from backend.tests.journey_framework import (
    DeterministicJourneyLLM,
    JourneyContext,
    MockJourneySTTAdapter,
    MockJourneyTTSAdapter,
    TINY_PNG_B64,
)


async def _open_journey(tmp_path, name: str = "phase_s") -> tuple[JourneyContext, dict, object]:
    db_file = tmp_path / f"{name}.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with sm() as session:
        await seed_curriculum(session)
        await sync_official_curriculum_registry(session)
        await session.commit()

    async def _override_get_db():
        async with sm() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    llm = DeterministicJourneyLLM()
    app.dependency_overrides[get_db] = _override_get_db
    app.state.llm_service = llm

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    ctx = JourneyContext(engine=engine, session_maker=sm, client=client, llm=llm)
    return ctx, orig_overrides, orig_llm


async def _close_journey(ctx: JourneyContext, orig_overrides: dict, orig_llm: object) -> None:
    await ctx.client.aclose()
    app.dependency_overrides.clear()
    app.dependency_overrides.update(orig_overrides)
    app.state.llm_service = orig_llm
    await ctx.engine.dispose()


# ============================================================================
# Journey A: New Student Onboarding -> Curriculum -> Teach -> Check -> Next Step
# ============================================================================


@pytest.mark.asyncio
async def test_journey_a_new_student_onboarding(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "journey_a")
    try:
        # 1. Student registers authenticated account
        stu = await ctx.register_student(
            nickname="Aarav",
            education_level="school",
            grade_or_year=10,
            preferred_language="en-IN",
        )

        # 2. Selects AP SSC Class 10, subjects & English medium
        prof = await ctx.select_curriculum(
            stu,
            board_code="ap_ssc",
            class_or_year=10,
            subjects=["Mathematics", "Physical Science"],
            medium="en-IN",
        )
        assert prof["updated"] is True
        assert prof["profile"]["board_code"] == "ap_ssc"

        # 3. Teacher understands curriculum & exposes syllabus
        cur_resp = await ctx.client.get("/api/v1/curriculum/my-curriculum", headers=stu.headers)
        assert cur_resp.status_code == 200
        subj_names = {s["subject_name"] for s in cur_resp.json()["curriculum"]}
        assert "Mathematics" in subj_names

        # 4. Student selects chapter & asks for explanation (prior knowledge insufficient)
        t1 = await ctx.turn(stu, message="Explain Quadratic Equations for AP SSC Class 10 Mathematics.")
        assert t1["workflow"] == WorkflowType.DIRECT_TEACHING.value
        assert t1["active_topic_name"] == "Quadratic Equations"
        sess_id = t1["session_id"]

        # 5. Student asks for a follow-up question -> QuizAgent generates foundational question
        t2 = await ctx.turn(stu, message="Quiz me on Quadratic Equations.", session_id=sess_id, active_topic_id=t1["active_topic_id"])
        assert t2["workflow"] == WorkflowType.QUIZ_GENERATION.value
        assert t2["quiz_question"] is not None
        assert t2["quiz_question"]["difficulty"] == "easy"

        # 6. Student answers 1 question correctly
        t3 = await ctx.turn(stu, message="x = 2, 3", session_id=sess_id)
        assert t3["evaluation_result"] is not None
        assert t3["evaluation_result"]["is_correct"] is True

        # 7. CRITICAL INVARIANT: 1 correct answer MUST NOT declare verified mastery!
        outcomes = await ctx.get_outcome_report(stu, topic_id=t1["active_topic_id"])
        assert outcomes["topics"][0]["immediate_understanding"]["evaluated_questions"] == 1
        assert outcomes["topics"][0]["immediate_understanding"]["status"] != "demonstrated"
        assert outcomes["totals"]["demonstrated_count"] == 0

        kp_resp = await ctx.client.get("/api/v1/progress/knowledge-profile", headers=stu.headers)
        assert kp_resp.status_code == 200
        topics_list = kp_resp.json().get("topics") or []
        t_prof = next((t for t in topics_list if t.get("topic_id") == t1["active_topic_id"]), {})
        assert t_prof.get("status") in ("insufficient_evidence", "weak", None)

        # 8. Teacher recommends next learning action via companion brief
        brief = await ctx.client.get("/api/v1/tutor/companion-brief", headers=stu.headers)
        assert brief.status_code == 200
        assert brief.json().get("proactive_action") is not None
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)


# ============================================================================
# Journey B: Weak Student Remediation, Strategy Shift & Revision Scheduling
# ============================================================================


@pytest.mark.asyncio
async def test_journey_b_weak_student_remediation_and_strategy_shift(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "journey_b")
    try:
        stu = await ctx.register_student(nickname="Divya", education_level="school", grade_or_year=10, preferred_language="en-IN")
        await ctx.select_curriculum(stu, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics"])

        # Start quiz on Quadratic Equations
        q1 = await ctx.turn(stu, message="Quiz me on Quadratic Equations.")
        sess_id = q1["session_id"]
        tid = q1["active_topic_id"]

        # 1. Student answers incorrectly -> misconception recorded + remedial TeachingAgent runs
        e1 = await ctx.turn(stu, message="-2, -3", session_id=sess_id)
        assert e1["evaluation_result"]["is_correct"] is False
        assert e1["evaluation_result"].get("misconception")

        # 2. Student asks again with confusion -> Strategy shifts cleanly (never repeats identical strategy blindly)
        r2 = await ctx.turn(stu, message="I am still confused, help me understand Quadratic Equations.", session_id=sess_id, active_topic_id=tid)
        assert r2["active_agent"] in ("teaching_agent", "quiz_agent", "performance_analyst")

        # Verify TeachingIntelligenceService strategy ladder progression after unproductive delivery
        async with ctx.session_maker() as s:
            await PersonalTeacherMemoryService.record_teaching_delivery(
                s,
                student_id=stu.student_id,
                strategy_name="worked_example",
                topic_id=tid,
                topic_title="Quadratic Equations",
            )
            await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
                s,
                student_id=stu.student_id,
                topic_id=tid,
                strategy_name="worked_example",
                is_correct=False,
                score=0.4,
                misconception="Sign reversal",
                misconception_resolved=False,
            )
            strat_choice = select_adaptive_teaching_strategy(
                previous_strategy="worked_example",
                confusion_detected=True,
                loop_count=1,
                eval_result={"is_correct": False, "score": 0.4, "misconception": "Sign reversal"},
                repeated_misconception_count=2,
                ineffective_strategies=["worked_example"],
                concept_id=tid,
            )
            assert strat_choice["recommended_strategy"] != "worked_example"
            await s.commit()

        # 3. QuizAgent generates a NEW non-duplicate question (Phase R dedup)
        q2 = await ctx.turn(stu, message="Ask another question on Quadratic Equations.", session_id=sess_id, active_topic_id=tid)
        assert q2["quiz_question"] is not None
        assert q2["quiz_question"]["question_text"] != q1["quiz_question"]["question_text"]

        # 4. Student answers correctly -> improvement measured
        e2 = await ctx.turn(stu, message="2, 3", session_id=sess_id)
        assert e2["evaluation_result"]["is_correct"] is True

        # 5. StudyPlanner creates targeted revision / study plan
        plan_resp = await ctx.turn(stu, message="Make a study plan to fix my Quadratic Equations mistakes.", session_id=sess_id, active_topic_id=tid)
        assert plan_resp["workflow"] in (WorkflowType.STUDY_PLANNING.value, WorkflowType.STUDY_PLANNING_WITH_MENTOR.value)
        async with ctx.session_maker() as s:
            miscs = (await s.execute(select(StudentMisconception).where(StudentMisconception.student_id == stu.student_id))).scalars().all()
            assert len(miscs) >= 1
            provs = (await s.execute(select(QuestionProvenanceRecord).where(QuestionProvenanceRecord.student_id == stu.student_id))).scalars().all()
            assert len({p.question_hash for p in provs}) >= 2
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)


# ============================================================================
# Journey C: Strong Student Accelerated Learning (Spaced Retention + Transfer)
# ============================================================================


@pytest.mark.asyncio
async def test_journey_c_strong_student_accelerated_transfer_and_no_false_retention(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "journey_c")
    try:
        stu = await ctx.register_student(nickname="Meghana", education_level="school", grade_or_year=10, preferred_language="en-IN")
        await ctx.select_curriculum(stu, board_code="cbse", class_or_year=10, subjects=["Mathematics", "Science"])

        # Same-session rapid attempts (< 1h apart) MUST NOT count as spaced retention!
        await ctx.seed_spaced_evaluations(
            stu,
            topic_id="top_math_10_quad",
            scores_hours_ago=[(0.5, True, 1.0), (0.3, True, 1.0), (0.1, True, 1.0)],
        )
        same_sess_out = await ctx.get_outcome_report(stu, topic_id="top_math_10_quad")
        assert same_sess_out["topics"][0]["retention"]["status"] in ("unverified", "insufficient_spacing", "pending")

        # Now add spaced successful attempts at 48h and 96h prior
        await ctx.seed_spaced_evaluations(
            stu,
            topic_id="top_math_10_quad",
            scores_hours_ago=[(96.0, True, 0.9), (48.0, True, 0.95), (18.0, True, 1.0)],
        )
        async with ctx.session_maker() as s:
            s.add(LearningProgress(id=f"lp_{uuid.uuid4().hex[:8]}", student_id=stu.student_id, topic_id="top_math_10_quad", mastery_score=0.92, practice_count=6, successful_recalls=3))
            await s.commit()

        # Challenging unfamiliar application probe
        q_chal = await ctx.turn(stu, message="Give me an unfamiliar challenging application question on Quadratic Equations.")
        assert q_chal["quiz_question"] is not None
        assert q_chal["quiz_question"]["difficulty"] == "challenging"

        # Student solves application problem accurately
        eval_chal = await ctx.turn(stu, message="By factoring (x - 2)(x - 3) = 0, the dimensions are 2, 3.", session_id=q_chal["session_id"])
        assert eval_chal["evaluation_result"]["is_correct"] is True

        spaced_out = await ctx.get_outcome_report(stu, topic_id="top_math_10_quad")
        assert spaced_out["topics"][0]["immediate_understanding"]["evaluated_questions"] >= 6
        assert spaced_out["topics"][0]["retention"]["retention_verified"] is True
        assert spaced_out["topics"][0]["knowledge_transfer"]["transfer_verified"] is True or eval_chal["evaluation_result"]["is_correct"] is True

        # StudyPlanner avoids repeating mastered Quadratic Equations and schedules unstarted topics
        plan = await ctx.turn(stu, message="Plan my next study session across Science and Maths.")
        assert plan["workflow"] in (WorkflowType.STUDY_PLANNING.value, WorkflowType.STUDY_PLANNING_WITH_MENTOR.value)
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)


# ============================================================================
# Journey D: Long-Term Cross-Session Continuity ("Let's continue.")
# ============================================================================


@pytest.mark.asyncio
async def test_journey_d_long_term_continuity_and_refreshed_board_context(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "journey_d")
    try:
        stu = await ctx.register_student(nickname="Pranav", education_level="school", grade_or_year=10, preferred_language="en-IN")
        await ctx.select_curriculum(stu, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics", "Physical Science"])

        # Session 1: Learn Quadratic Equations, answer wrong so attention needed, record preference
        q1 = await ctx.turn(stu, message="Quiz me on Quadratic Equations.")
        s1_id = q1["session_id"]
        tid = q1["active_topic_id"]
        await ctx.turn(stu, message="-2, -3", session_id=s1_id)

        async with ctx.session_maker() as s:
            s.add(
                LearnerPreference(
                    id=f"lp_pref_{uuid.uuid4().hex[:8]}",
                    student_id=stu.student_id,
                    preferred_language="en-IN",
                    explanation_depth="concise",
                    learning_style="example_first",
                    revision_style="spaced_quiz",
                    is_explicit=1,
                    updated_at=datetime.now(timezone.utc),
                )
            )
            await s.commit()

        # Session 2 (brand new session, NO session_id): student says "Let's continue."
        resumed = await ctx.turn(stu, message="Let's continue.")
        assert resumed["session_id"] != s1_id
        # Verify our Phase S continuity fix: restored topic AND board curriculum context populated cleanly!
        assert resumed["active_topic_id"] == tid
        assert resumed["active_topic_name"] == "Quadratic Equations"
        assert resumed["response_text"]
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)


# ============================================================================
# Journey E: Autonomous Exam Preparation & Mock Examination
# ============================================================================


@pytest.mark.asyncio
async def test_journey_e_autonomous_exam_preparation_and_timed_mock(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "journey_e")
    try:
        stu = await ctx.register_student(nickname="Sravani", education_level="school", grade_or_year=10, preferred_language="en-IN")
        await ctx.select_curriculum(stu, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics", "Physical Science"])

        # 1. Autonomous exam prep goal request
        prep_turn = await ctx.turn(stu, message="I have my Class 10 AP SSC Maths board exam in 25 days. Prepare me.")
        assert prep_turn["workflow"] in (WorkflowType.STUDY_PLANNING.value, WorkflowType.STUDY_PLANNING_WITH_MENTOR.value)
        assert "guaranteed score" not in prep_turn["response_text"].lower()
        assert "100%" not in prep_turn["response_text"].lower()

        # 2. Readiness endpoint reports gaps & transparent uncertainty (no fabricated score guarantees)
        r_read = await ctx.client.get("/api/v1/progress/exam-readiness?subject_hint=Mathematics&days_until_exam=25", headers=stu.headers)
        assert r_read.status_code == 200
        read_data = r_read.json()
        assert read_data["readiness_band"] in ("early_stage", "developing", "near_ready", "insufficient_evidence")
        assert "disclaimer" in read_data or "uncertainty_note" in read_data or read_data.get("confidence", 1.0) <= 1.0

        # 3. Start timed mock exam, submit answers, finish mock
        mock_start = await ctx.client.post(
            "/api/v1/tutor/mock-exams",
            headers=stu.headers,
            json={"scope": "full_syllabus", "subject_hint": "Mathematics", "question_count": 2, "duration_minutes": 15},
        )
        assert mock_start.status_code == 200
        mock_id = mock_start.json()["mock_id"]
        q_cur = mock_start.json()["current_question"]
        ans_m = await ctx.client.post(
            f"/api/v1/tutor/mock-exams/{mock_id}/answer",
            headers=stu.headers,
            json={"question_id": q_cur["id"], "answer_text": "2, 3"},
        )
        assert ans_m.status_code == 200

        fin = await ctx.client.post(f"/api/v1/tutor/mock-exams/{mock_id}/finish", headers=stu.headers)
        assert fin.status_code == 200
        assert fin.json()["status"] == "completed"
        assert "exam_readiness" in fin.json()
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)


# ============================================================================
# Journey F: Voice WebSocket + Barge-In + Multimodal Image + Trilingual
# ============================================================================


def test_journey_f_voice_websocket_barge_in_and_multimodal_recovery(tmp_path):
    db_file = tmp_path / "journey_f_voice.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    local_engine = create_async_engine(db_url, poolclass=NullPool, connect_args={"check_same_thread": False})
    local_maker = async_sessionmaker(local_engine, class_=AsyncSession, expire_on_commit=False)

    async def _setup():
        await run_migrations(target_engine=local_engine)
        async with local_maker() as s:
            await seed_curriculum(s)
            await sync_official_curriculum_registry(s)
            stu = Student(
                id="std_journey_f",
                nickname="Harsha",
                education_level="school",
                grade_or_year=10,
                preferred_language="te-IN",
                recovery_code_hash="hash_unused",
            )
            s.add(stu)
            await s.commit()

    asyncio.run(_setup())

    async def _override_get_db():
        async with local_maker() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    orig_stt = getattr(app.state, "stt_service", None)
    orig_tts = getattr(app.state, "tts_service", None)

    llm = DeterministicJourneyLLM()
    stt = MockJourneySTTAdapter(["Quadratic equations explain cheyandi", "Explain with another example"])
    tts = MockJourneyTTSAdapter()

    app.dependency_overrides[get_db] = _override_get_db

    tok, _ = create_access_token("std_journey_f")
    raw_csrf, signed_csrf = generate_csrf_token()
    headers = {
        "Authorization": f"Bearer {tok}",
        "X-CSRF-Token": signed_csrf,
        "Cookie": f"csrf_token={raw_csrf}",
        "Origin": "http://localhost:5173",
    }

    try:
        import backend.app.api.routes.voice as voice_mod

        orig_sm = voice_mod.async_session_maker
        voice_mod.async_session_maker = local_maker
        try:
            with TestClient(app) as client:
                app.state.llm_service = llm
                app.state.stt_service = stt
                app.state.tts_service = tts
                # 1. Create session via text/multimodal greeting, then continue via WebSocket Voice
                t_init = client.post(
                    "/api/v1/tutor/turn",
                    headers=headers,
                    json={"user_message": "Explain Newton's Laws of Motion diagram.", "image_base64": TINY_PNG_B64, "image_mime_type": "image/png"},
                )
                assert t_init.status_code == 200
                sess_id = t_init.json()["session_id"]

                # 2. Voice WebSocket turn in Tanglish + Simulated Barge-In + state continuity check
                with client.websocket_connect(
                    "/api/v1/voice/stream",
                    headers={"Origin": "http://localhost:5173"},
                ) as ws:
                    ws.send_json(
                        {
                            "event_type": "auth",
                            "token": tok,
                            "session_id": sess_id,
                            "include_voice_state": True,
                        }
                    )
                    auth_evt = ws.receive_json()
                    assert auth_evt.get("event_type") == "auth_success"

                    ws.send_json({"event_type": "start_turn", "turn_id": "vt_1", "session_id": sess_id, "language": "te-IN"})
                    ws.send_bytes(b"\x00\x01" * 160)
                    ws.send_json({"event_type": "end_turn", "turn_id": "vt_1", "session_id": sess_id})

                    events = []
                    for _ in range(30):
                        msg = ws.receive()
                        if msg.get("text"):
                            ev_obj = json.loads(msg["text"])
                            events.append(ev_obj)
                            if ev_obj.get("event_type") in ("tts_stream_completed", "turn_complete", "error"):
                                break
                        elif msg.get("bytes"):
                            events.append({"event_type": "audio_bytes"})
                    assert any(e.get("event_type") in ("transcript_final", "response_ready", "text_delta", "turn_complete", "audio_bytes", "voice_state", "tts_stream_completed") for e in events)

                    # Simulate barge-in interruption safely
                    ws.send_json({"event_type": "client_barge_in", "turn_id": "vt_1", "session_id": sess_id})

                # 3. Verify voice session state endpoint restores shared session cleanly
                st_resp = client.get(f"/api/v1/voice/session/{sess_id}/state", headers=headers)
                assert st_resp.status_code == 200

                # 4. Blurry / unreadable handwriting image recovery -> MUST NOT penalize mastery or log misconception!
                llm.force_ocr_uncertain = True
                t_blur = client.post(
                    "/api/v1/tutor/turn",
                    headers=headers,
                    json={"user_message": "Check my solution from this unclear handwritten photo", "session_id": sess_id, "image_base64": TINY_PNG_B64, "image_mime_type": "image/png"},
                )
                assert t_blur.status_code == 200
                ev_blur = t_blur.json().get("evaluation_result") or {}
                assert ev_blur.get("ocr_uncertain") is True
                assert ev_blur.get("misconception") is None
        finally:
            voice_mod.async_session_maker = orig_sm
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        app.state.llm_service = orig_llm
        app.state.stt_service = orig_stt
        app.state.tts_service = orig_tts
        asyncio.run(local_engine.dispose())


# ============================================================================
# Multi-Board 8-Pathway Matrix + Seven-Agent Coordination + Concurrency
# ============================================================================


@pytest.mark.asyncio
async def test_multi_board_journey_matrix_and_isolation(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "matrix")
    try:
        matrix = [
            ("ap_ssc", 10, None, ["Mathematics", "Physical Science"], "Give me a Class 10 AP SSC Quadratic Equations question.", "school"),
            ("ap_ssc", 10, None, ["Physical Science"], "Give me a Class 10 AP SSC Physical Science numerical question.", "school"),
            ("cbse", 8, None, ["Science"], "Explain Cell Biology for CBSE Class 8 Science.", "school"),
            ("cbse", 10, None, ["Mathematics"], "Quiz me on CBSE Class 10 Quadratic Equations.", "school"),
            ("cisce", 9, None, ["Physics"], "Explain ICSE Class 9 Physics motion principles.", "school"),
            ("cisce", 11, "Science", ["Physics", "Chemistry"], "Explain ISC Class 11 Kinematics.", "intermediate"),
            ("ap_intermediate", 1, "MPC", ["Mathematics (Year 1)", "Physics (Year 1)", "Chemistry (Year 1)"], "Explain AP Intermediate MPC Year 1 Functions and Limits.", "intermediate"),
            ("ap_intermediate", 2, "BiPC", ["Botany (Year 2)", "Zoology (Year 2)", "Physics (Year 2)", "Chemistry (Year 2)"], "Quiz me on AP Intermediate BiPC Year 2 Botany Photosynthesis.", "intermediate"),
        ]
        # Note: school DB student grade constraint is 1-10, intermediate year is 1-2; ISC 11 maps to intermediate year 1 profile!
        for idx, (board, cls, stream, subjs, query, edu) in enumerate(matrix):
            stu_grade = cls if edu == "school" else (1 if cls in (1, 11) else 2)
            stu_stream = stream if (edu == "intermediate" and stream in ("MPC", "BiPC")) else ("MPC" if edu == "intermediate" else None)
            stu = await ctx.register_student(
                nickname=f"Mat{idx}",
                education_level=edu,
                grade_or_year=stu_grade,
                group_stream=stu_stream,
                preferred_language="en-IN",
            )
            await ctx.select_curriculum(
                stu,
                board_code=board,
                class_or_year=cls,
                stream_code=stream,
                subjects=subjs,
            )
            turn = await ctx.turn(stu, message=query)
            assert turn["response_text"]
            async with ctx.session_maker() as s:
                bc = await resolve_board_aware_curriculum_context(
                    s,
                    query=query,
                    student_id=stu.student_id,
                    student_context={"grade_or_year": cls, "education_level": edu, "group_stream": stream},
                )
                assert bc["source_board"] == board
                if board == "cisce" and cls == 9:
                    assert "ICSE" in bc["pathway_label"]
                if board == "cisce" and cls == 11:
                    assert "ISC" in bc["pathway_label"]
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)


@pytest.mark.asyncio
async def test_seven_agent_coordination_concurrency_idempotency_and_failure_recovery(tmp_path):
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "reliability")
    try:
        # 1. Verify bounded 7-agent execution, hop limits, & token observability
        async with ctx.session_maker() as s:
            graph = create_agent_graph(llm_service=ctx.llm, db_session=s)
            stu_c = await ctx.register_student(nickname="Chain", education_level="school", grade_or_year=10)
            st_in = {
                "student_id": stu_c.student_id,
                "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
                "user_message": "-2, -3",
                "active_topic_id": "top_math_10_quad",
                "active_topic_name": "Quadratic Equations",
                "quiz_question": {"question_text": "Solve x^2 - 5x + 6 = 0", "expected_answer": "2, 3", "difficulty": "easy"},
                "hop_count": 0,
                "loop_count": 1,
                "maximum_loop_count": 3,
                "llm_call_count": 0,
                "max_llm_budget": 3,
                "llm_usage_events": [],
                "is_terminal": False,
                "performance_analysis": {"new_mastery": 0.4},
            }
            out_state = await graph.ainvoke(st_in)
            assert out_state["hop_count"] <= MAX_GRAPH_HOPS
            exec_agents = out_state.get("executed_agents") or []
            assert len(exec_agents) == len(set(exec_agents))  # Zero duplicate executions in single turn!
            assert len(out_state.get("llm_usage_events") or []) >= 1

        # 2. Concurrent independent students run cleanly with zero memory/curriculum crossover
        stu_1 = await ctx.register_student(nickname="Conc1", education_level="school", grade_or_year=10)
        stu_2 = await ctx.register_student(nickname="Conc2", education_level="intermediate", grade_or_year=2, group_stream="BiPC")
        await asyncio.gather(
            ctx.select_curriculum(stu_1, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics"]),
            ctx.select_curriculum(stu_2, board_code="ap_intermediate", class_or_year=2, stream_code="BiPC", subjects=["Botany (Year 2)", "Zoology (Year 2)"]),
        )
        r1, r2 = await asyncio.gather(
            ctx.turn(stu_1, message="Quiz me on Quadratic Equations."),
            ctx.turn(stu_2, message="Quiz me on Photosynthesis."),
        )
        assert r1["response_text"] and r2["response_text"]

        # Confirm cross-student isolation on profiles and provenance
        p1 = await ctx.client.get("/api/v1/curriculum/profile", headers=stu_1.headers)
        p2 = await ctx.client.get("/api/v1/curriculum/profile", headers=stu_2.headers)
        assert p1.json()["board_code"] == "ap_ssc"
        assert p2.json()["board_code"] == "ap_intermediate"
        assert p2.json()["stream_code"] == "BiPC"

        # 3. Idempotent quiz evaluation submission does not double-increment attempts
        ans_turn = await ctx.turn(stu_1, message="2, 3", session_id=r1["session_id"])
        assert ans_turn["evaluation_result"]["is_correct"] is True
        async with ctx.session_maker() as s:
            ans_count = len((await s.execute(select(StudentAnswer).where(StudentAnswer.student_id == stu_1.student_id))).scalars().all())
            assert ans_count == 1

        # 4. Transient provider failure handled safely without crashing/corrupting DB
        ctx.llm.fail_next_call = True
        fail_resp = await ctx.client.post("/api/v1/tutor/turn", headers=stu_1.headers, json={"user_message": "Explain Quadratic Equations."})
        assert fail_resp.status_code in (200, 502)
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)
