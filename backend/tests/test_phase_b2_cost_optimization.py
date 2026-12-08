"""
Phase B2 Regression Tests — Intelligent LLM Cost Optimization.

Covers:
- Task A: Eliminating duplicate TeachingAgent remediation LLM calls when
  EvaluationAgent already supplies a sufficient explanation, while preserving
  TeachingAgent for insufficient explanations, explicit detail requests,
  repeated struggles, concept remediation, HTTP DB lifecycle, and voice streaming.
- Task B: Deterministic student-scoped handling of simple progress metric queries
  in English and Telugu without fabricating missing metrics or leaking peer data,
  while preserving StudentMentor LLM mentorship for advice and emotional support.
- Task C: Dynamic grade/stream-specific prompt construction in TeachingAgent and
  StudyPlanner retaining universal rules and safe missing-metadata fallbacks.
- Task D & Token Observability: Allowlisted per-call model routing in GeminiAdapter /
  MockStreamingLLMAdapter with circuit-breaker fallback, accurate `by_model` and zero-call
  token accounting, unconfigured unknown cost, and privacy-safe operational telemetry.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.evaluation import EvaluationResultSchema
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.mentor import StudentMentor
from backend.app.agents.planner import StudyPlanner, build_planner_system_instruction
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.state import WorkflowType, resolve_student_tier_profile
from backend.app.agents.teacher import TeachingAgent, build_teacher_system_instruction
from backend.app.api.routes import voice as voice_route
from backend.app.api.security import create_access_token, get_db, hash_secret
from backend.app.db.models import Base
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.llm_service import (
    GeminiAdapter,
    LLMResponse,
    MockStreamingLLMAdapter,
    TokenUsage,
    resolve_task_model_preference,
)
from backend.app.services.observability import LocalOperationalTelemetrySink
from backend.app.services.token_observability import record_usage_telemetry, summarize_llm_usage
from backend.app.services.tts_service import MockStreamingTTSAdapter
from starlette.websockets import WebSocketState


def _base_b2_state(user_message: str, **overrides: Any) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "student_id": "std_b2_01",
        "conversation_id": "sess_b2_01",
        "session_id": "sess_b2_01",
        "student_context": {
            "nickname": "Ananya",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "preferred_language": "en-IN",
        },
        "active_topic_id": "top_math_10_quad",
        "active_topic_name": "Quadratic Equations",
        "verified_formulas_json": json.dumps(["D = b^2 - 4ac", "x = (-b +- sqrt(b^2 - 4ac)) / (2a)"]),
        "learning_objectives_json": json.dumps(["Compute the discriminant and classify roots"]),
        "user_message": user_message,
        "conversation_history": [],
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": 2,
        "llm_usage_events": [],
        "is_terminal": False,
        "agent_execution_history": [],
    }
    state.update(overrides)
    return state


def _make_eval_response(
    *,
    is_correct: bool,
    score: float,
    feedback: str,
    step_by_step_solution: str | None,
    misconception: str | None = None,
    model: str = "gemini-3.5-flash",
) -> LLMResponse:
    return LLMResponse(
        content=feedback,
        model=model,
        usage=TokenUsage(prompt_tokens=95, candidate_tokens=55, total_tokens=150),
        latency_ms=32.0,
        parsed_json=EvaluationResultSchema(
            is_correct=is_correct,
            score=score,
            misconception=misconception,
            step_by_step_solution=step_by_step_solution,
            feedback=feedback,
        ),
    )


# ============================================================================
# Task A — Eliminate Duplicate Remediation Generation
# ============================================================================


@pytest.mark.asyncio
async def test_task_a_incorrect_with_sufficient_eval_skips_duplicate_teacher_llm():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=_make_eval_response(
            is_correct=False,
            score=0.4,
            misconception="Wrong sign before 4ac",
            feedback="The discriminant subtracts 4ac rather than adding it because the root formula has b^2 - 4ac.",
            step_by_step_solution=(
                "Step 1: Recall $ax^2 + bx + c = 0$.\n"
                "Step 2: Discriminant $D = b^2 - 4ac$ (with a minus sign)."
            ),
        )
    )
    graph = create_agent_graph(llm_service=mock_llm)
    res = await graph.ainvoke(
        _base_b2_state(
            user_message="D = b^2 + 4ac",
            quiz_question={
                "question_text": "What is the discriminant formula?",
                "expected_answer": "D = b^2 - 4ac",
            },
        )
    )

    assert res["workflow"] == WorkflowType.EVALUATION_WITH_REMEDIATION.value
    assert res["evaluation_result"]["is_correct"] is False
    assert res["evaluation_result"]["score"] == 0.4
    assert res["evaluation_result"]["misconception"] == "Wrong sign before 4ac"
    assert res["current_agent"] == "performance_analyst"
    assert [e["agent"] for e in res["agent_execution_history"]] == [
        "orchestrator",
        "evaluation_agent",
        "performance_analyst",
    ]
    assert mock_llm.generate.call_count == 1
    assert res["llm_call_count"] == 1
    assert "D = b^2 - 4ac" in res["final_response"]
    assert res["structured_content"] is not None
    assert res["speech_text"]
    assert res["performance_analysis"]["deeper_teaching_needed"] is False
    assert res["performance_analysis"]["remediation_routing_reason"] == "evaluation_explanation_sufficient"

    usage = summarize_llm_usage(res)
    assert usage["llm_calls"] == 1
    assert "teaching_agent" not in usage["by_agent"]


@pytest.mark.asyncio
async def test_task_a_incorrect_insufficient_explanation_invokes_teacher():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        side_effect=[
            _make_eval_response(
                is_correct=False,
                score=0.2,
                misconception="Sign error",
                feedback="Sign error in discriminant formula.",
                step_by_step_solution=None,
            ),
            LLMResponse(
                content="Let us walk through why $D = b^2 - 4ac$ uses subtraction.",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=110, candidate_tokens=70, total_tokens=180),
                latency_ms=40.0,
            ),
        ]
    )
    graph = create_agent_graph(llm_service=mock_llm)
    res = await graph.ainvoke(
        _base_b2_state(
            user_message="D = b^2 + 4ac",
            quiz_question={"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
        )
    )

    assert mock_llm.generate.call_count == 2
    assert res["current_agent"] == "teaching_agent"
    assert res["llm_call_count"] == 2
    assert res["performance_analysis"]["deeper_teaching_needed"] is True


@pytest.mark.asyncio
async def test_task_a_explicit_detail_request_invokes_teacher_even_when_eval_is_detailed():
    def _detailed_eval():
        return _make_eval_response(
            is_correct=False,
            score=0.3,
            misconception="Used plus sign",
            feedback="Notice the sign should be negative so D = b^2 - 4ac determines real roots cleanly.",
            step_by_step_solution="Step 1: Start from completing the square.\nStep 2: Obtain D = b^2 - 4ac.",
        )

    def _teacher_reply():
        return LLMResponse(
            content="Detailed derivation from completing the square: $$D = b^2 - 4ac$$.",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=120, candidate_tokens=80, total_tokens=200),
            latency_ms=42.0,
        )

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=[_detailed_eval(), _teacher_reply()])
    graph = create_agent_graph(llm_service=mock_llm)

    res_detail = await graph.ainvoke(
        _base_b2_state(
            user_message="D = b^2 + 4ac explain in detail",
            quiz_question={"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
        )
    )
    assert res_detail["current_agent"] == "teaching_agent"
    assert res_detail["llm_call_count"] == 2
    assert "teaching_agent" in [e["agent"] for e in res_detail["agent_execution_history"]]

    # "please teach me again" routes through EVALUATION_REMEDIATION_AND_QUIZ (Teacher + follow-up Quiz)
    mock_llm.generate = AsyncMock(
        side_effect=[
            _detailed_eval(),
            _teacher_reply(),
            LLMResponse(
                content='{"question_text": "Sign in D?", "expected_answer": "minus", "hint": "b^2 - 4ac", "difficulty": "easy"}',
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=60, candidate_tokens=30, total_tokens=90),
                latency_ms=20.0,
                parsed_json=QuizQuestionSchema(
                    question_text="Sign in D?", expected_answer="minus", hint="b^2 - 4ac", difficulty="easy"
                ),
            ),
        ]
    )
    res_again = await graph.ainvoke(
        _base_b2_state(
            user_message="D = b^2 + 4ac please teach me again",
            quiz_question={"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
        )
    )
    assert "teaching_agent" in [e["agent"] for e in res_again["agent_execution_history"]]
    assert res_again["llm_call_count"] == 3


@pytest.mark.asyncio
async def test_task_a_repeated_struggle_or_active_misconception_preserves_teacher():
    for extra in (
        {"loop_count": 1},
        {"active_misconceptions": [{"title": "Discriminant sign confusion", "description": "Adds 4ac instead of subtracting"}]},
    ):
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            side_effect=[
                _make_eval_response(
                    is_correct=False,
                    score=0.3,
                    misconception="Used plus sign",
                    feedback="Remember D = b^2 - 4ac subtracts 4ac when checking real vs imaginary roots.",
                    step_by_step_solution="Step 1: Write ax^2+bx+c=0.\nStep 2: Apply D = b^2 - 4ac.",
                ),
                LLMResponse(
                    content="Deep remedial scaffolding for repeated struggle on discriminant sign.",
                    model="gemini-3.5-flash",
                    usage=TokenUsage(prompt_tokens=100, candidate_tokens=60, total_tokens=160),
                    latency_ms=35.0,
                ),
            ]
        )
        graph = create_agent_graph(llm_service=mock_llm)
        res = await graph.ainvoke(
            _base_b2_state(
                user_message="D = b^2 + 4ac",
                quiz_question={"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
                **extra,
            )
        )
        assert mock_llm.generate.call_count == 2
        assert res["current_agent"] == "teaching_agent"


@pytest.mark.asyncio
async def test_task_a_correct_answer_never_invokes_teacher():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock()
    graph = create_agent_graph(llm_service=mock_llm)
    res = await graph.ainvoke(
        _base_b2_state(
            user_message="D = b^2 - 4ac",
            quiz_question={"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
        )
    )
    assert res["evaluation_result"]["is_correct"] is True
    assert res["current_agent"] == "performance_analyst"
    assert mock_llm.generate.call_count == 0
    assert summarize_llm_usage(res)["llm_calls"] == 0


@pytest.mark.asyncio
async def test_task_a_voice_turn_simple_incorrect_skips_teacher_stream_and_preserves_tts(tmp_path):
    db_file = tmp_path / "phase_b2_voice.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False, autocommit=False, autoflush=False)
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)

    async with maker() as s:
        await seed_curriculum(s)
        s.add(
            Student(
                id="std_b2_voice",
                nickname="Kiran",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash=hash_secret("voice_secret_b2"),
            )
        )
        s.add(
            ConversationSession(
                id="sess_b2_voice",
                student_id="std_b2_voice",
                active_subject="Mathematics",
                active_topic="Quadratic Equations",
                remediation_count=0,
                remediation_topic_id="top_math_10_quad",
            )
        )
        s.add(
            Quiz(
                id="quiz_b2_v",
                session_id="sess_b2_voice",
                student_id="std_b2_voice",
                topic_id="top_math_10_quad",
                difficulty="medium",
                score_percentage=0.0,
                status="in_progress",
            )
        )
        qq = QuizQuestion(
            id="qq_b2_v",
            quiz_id="quiz_b2_v",
            student_id="std_b2_voice",
            question_text="What is the discriminant?",
            expected_answer="b^2 - 4ac",
            hint="Minus 4ac",
            difficulty="medium",
        )
        s.add(qq)
        await s.flush()
        sess_row = await s.get(ConversationSession, "sess_b2_voice")
        sess_row.active_quiz_id = "quiz_b2_v"
        sess_row.active_question_id = "qq_b2_v"
        await s.commit()

    def _json_factory(schema):
        if schema is EvaluationResultSchema:
            return EvaluationResultSchema(
                is_correct=False,
                score=0.35,
                misconception="Added 4ac instead of subtracting",
                feedback="Use subtraction: b^2 - 4ac determines whether quadratic roots are real and distinct.",
                step_by_step_solution="Step 1: Compare with ax^2+bx+c=0.\nStep 2: Discriminant D = b^2 - 4ac.",
                speech_text="Use subtraction b squared minus 4 a c.",
            )
        raise AssertionError(f"Unexpected schema {schema}")

    llm = MockStreamingLLMAdapter(json_response_factory=_json_factory)
    tts = MockStreamingTTSAdapter()

    class _FakeWS:
        def __init__(self):
            self.client_state = WebSocketState.CONNECTED
            self.events: List[Dict[str, Any]] = []

        async def send_text(self, payload: str):
            self.events.append(json.loads(payload))

        async def send_bytes(self, data: bytes):
            pass

    ws = _FakeWS()
    q: asyncio.Queue = asyncio.Queue(maxsize=32)

    orig_maker = voice_route.async_session_maker
    voice_route.async_session_maker = maker
    try:
        await voice_route._execute_cognitive_turn(
            student_id="std_b2_voice",
            session_id="sess_b2_voice",
            turn_id="turn_b2_v1",
            turn_gen_id=1,
            user_message="b^2 + 4ac",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: "turn_b2_v1",
            get_active_gen_fn=lambda: 1,
            tts_out_queue=q,
            start_tts_sender_fn=lambda: None,
        )
    finally:
        voice_route.async_session_maker = orig_maker

    ready = [e for e in ws.events if e.get("event_type") == "tutor_response_ready"]
    assert len(ready) == 1
    assert ready[0]["evaluation_result"]["is_correct"] is False
    assert llm.generate_calls == 1
    assert llm.stream_calls == 0  # TeachingAgent stream skipped cleanly!
    assert "b^2 - 4ac" in (ready[0].get("response_text") or "")

    async with maker() as s:
        conv_after = await s.get(ConversationSession, "sess_b2_voice")
        assert conv_after.remediation_count == 1
        turn_row = (
            await s.execute(select(ConversationTurn).where(ConversationTurn.id == "turn_b2_v1"))
        ).scalar_one()
        assert "subtraction" in (turn_row.spoken_response or "")
        assert json.loads(turn_row.token_usage_json)["llm_calls"] == 1
    await engine.dispose()


# ============================================================================
# Task B — Deterministic Simple Progress Questions + Student Isolation
# ============================================================================


@pytest.mark.asyncio
async def test_task_b_simple_progress_queries_skip_llm_with_real_db_metrics(tmp_path):
    db_file = tmp_path / "phase_b2_progress.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False, autocommit=False, autoflush=False)
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)

    async with maker() as s:
        await seed_curriculum(s)
        s.add_all(
            [
                Student(
                    id="std_b2_p1",
                    nickname="Meera",
                    education_level="school",
                    grade_or_year=10,
                    preferred_language="en-IN",
                    recovery_code_hash=hash_secret("p1_sec"),
                ),
                Student(
                    id="std_b2_p2",
                    nickname="Peer",
                    education_level="school",
                    grade_or_year=10,
                    preferred_language="en-IN",
                    recovery_code_hash=hash_secret("p2_sec"),
                ),
            ]
        )
        # Quiz + answers for Student 1 ONLY (2 answers: 1.0 and 0.5 -> 75%)
        s.add(
            Quiz(
                id="quiz_p1",
                student_id="std_b2_p1",
                topic_id="top_math_10_quad",
                difficulty="medium",
                score_percentage=75.0,
                status="completed",
            )
        )
        s.add_all(
            [
                QuizQuestion(id="qq_p1_1", quiz_id="quiz_p1", student_id="std_b2_p1", question_text="Q1", expected_answer="A1", hint="H1", difficulty="medium"),
                QuizQuestion(id="qq_p1_2", quiz_id="quiz_p1", student_id="std_b2_p1", question_text="Q2", expected_answer="A2", hint="H2", difficulty="medium"),
            ]
        )
        s.add_all(
            [
                StudentAnswer(id="ans_p1_1", quiz_id="quiz_p1", question_id="qq_p1_1", student_id="std_b2_p1", transcript="A1"),
                StudentAnswer(id="ans_p1_2", quiz_id="quiz_p1", question_id="qq_p1_2", student_id="std_b2_p1", transcript="partial"),
                # Peer student answer must NEVER leak into Student 1 counts or Student 2 counts!
                Quiz(id="quiz_p2", student_id="std_b2_p2", topic_id="top_math_10_quad", difficulty="medium", score_percentage=100.0, status="completed"),
            ]
        )
        await s.flush()
        s.add(QuizQuestion(id="qq_p2_1", quiz_id="quiz_p2", student_id="std_b2_p2", question_text="QP", expected_answer="AP", hint="HP", difficulty="medium"))
        await s.flush()
        s.add(StudentAnswer(id="ans_p2_1", quiz_id="quiz_p2", question_id="qq_p2_1", student_id="std_b2_p2", transcript="AP"))
        await s.flush()
        s.add_all(
            [
                EvaluationResult(id="ev_p1_1", answer_id="ans_p1_1", student_id="std_b2_p1", is_correct=1, score=1.0, feedback_text="OK"),
                EvaluationResult(id="ev_p1_2", answer_id="ans_p1_2", student_id="std_b2_p1", is_correct=0, score=0.5, feedback_text="Half"),
                EvaluationResult(id="ev_p2_1", answer_id="ans_p2_1", student_id="std_b2_p2", is_correct=1, score=1.0, feedback_text="OK"),
                LearningProgress(id="lp_p1", student_id="std_b2_p1", topic_id="top_math_10_quad", mastery_score=0.82, practice_count=4, successful_recalls=3, needs_revision=0),
            ]
        )
        await s.commit()

    async with maker() as db:
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                content="Keep practicing 45m blocks with tips!",
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=60, candidate_tokens=30, total_tokens=90),
                latency_ms=20.0,
            )
        )
        graph = create_agent_graph(llm_service=mock_llm, db_session=db)

        # 1. Simple English metric queries -> 0 LLM calls
        res_score = await graph.ainvoke(_base_b2_state("What is my score?", student_id="std_b2_p1"))
        assert res_score["current_agent"] == "student_mentor"
        assert "75%" in res_score["final_response"]
        assert mock_llm.generate.call_count == 0
        assert summarize_llm_usage(res_score)["llm_calls"] == 0

        res_count = await graph.ainvoke(_base_b2_state("How many questions did I answer?", student_id="std_b2_p1"))
        assert "**2**" in res_count["final_response"]
        assert mock_llm.generate.call_count == 0

        res_topic = await graph.ainvoke(_base_b2_state("How am I doing in this topic?", student_id="std_b2_p1"))
        assert "82%" in res_topic["final_response"]
        assert "Quadratic Equations" in res_topic["final_response"]
        assert mock_llm.generate.call_count == 0

        # 2. Telugu score query preserves Telugu response with 0 LLM calls
        res_te = await graph.ainvoke(
            _base_b2_state(
                "నా స్కోర్ ఎంత?",
                student_id="std_b2_p1",
                student_context={"nickname": "Meera", "education_level": "school", "grade_or_year": 10, "preferred_language": "te-IN"},
            )
        )
        assert "75%" in res_te["final_response"]
        assert "స్కోర్" in res_te["final_response"]
        assert mock_llm.generate.call_count == 0

        # 3. Third student with 0 attempts does NOT invent 50% or expose peer data
        s3 = Student(
            id="std_b2_empty",
            nickname="Neha",
            education_level="school",
            grade_or_year=10,
            preferred_language="en-IN",
            recovery_code_hash=hash_secret("p3_sec"),
        )
        db.add(s3)
        await db.commit()
        res_empty = await graph.ainvoke(_base_b2_state("What is my score?", student_id="std_b2_empty", active_topic_id=None, active_topic_name=None))
        assert "50%" not in res_empty["final_response"]
        assert "haven't answered" in res_empty["final_response"].lower()
        assert mock_llm.generate.call_count == 0

        # 4. Advice / emotional support / complex mentoring STILL invokes StudentMentor LLM
        res_advice = await graph.ainvoke(_base_b2_state("How can I improve my score? Give me study tips", student_id="std_b2_p1"))
        assert res_advice["current_agent"] == "student_mentor"
        assert mock_llm.generate.call_count == 1
        assert summarize_llm_usage(res_advice)["llm_calls"] == 1

    await engine.dispose()


@pytest.mark.asyncio
async def test_task_b_unverified_state_never_invents_question_count():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Please complete a quiz session so I can review your recorded progress!",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(prompt_tokens=50, candidate_tokens=20, total_tokens=70),
            latency_ms=15.0,
        )
    )
    graph = create_agent_graph(llm_service=mock_llm, db_session=None)
    # Without DB or verified metrics in state, never fabricate "0 questions" or fake percentages!
    res = await graph.ainvoke(_base_b2_state("How many questions did I answer?"))
    assert res["current_agent"] == "student_mentor"
    assert mock_llm.generate.call_count == 1


# ============================================================================
# Task C — Dynamic Grade / Stream Prompts
# ============================================================================


def test_task_c_dynamic_tier_prompts_and_missing_metadata_fallback():
    school_ctx = {"education_level": "school", "grade_or_year": 10, "group_stream": None}
    primary_ctx = {"education_level": "school", "grade_or_year": 4, "group_stream": None}
    mpc_ctx = {"education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC"}
    bipc_ctx = {"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC"}

    # 1. School prompts include school rule + universal rules, exclude MPC/BiPC/Classes 1-5
    t_sec = build_teacher_system_instruction(school_ctx)
    p_sec = build_planner_system_instruction(school_ctx)
    assert "Classes 6-10" in t_sec and "Classes 6-10" in p_sec
    assert "MPC" not in t_sec and "BiPC" not in t_sec and "Classes 1-5" not in t_sec
    assert "MPC" not in p_sec and "BiPC" not in p_sec and "Classes 1-5" not in p_sec

    t_pri = build_teacher_system_instruction(primary_ctx)
    assert "Classes 1-5" in t_pri
    assert "Classes 6-10" not in t_pri and "MPC" not in t_pri and "BiPC" not in t_pri

    # 2. MPC prompts include MPC rule, exclude BiPC and school tiers
    t_mpc = build_teacher_system_instruction(mpc_ctx)
    p_mpc = build_planner_system_instruction(mpc_ctx)
    assert "Intermediate MPC" in t_mpc and "Intermediate MPC" in p_mpc
    assert "BiPC" not in t_mpc and "Classes 1-5" not in t_mpc and "Classes 6-10" not in t_mpc
    assert "BiPC" not in p_mpc and "Classes 1-5" not in p_mpc and "Classes 6-10" not in p_mpc

    # 3. BiPC prompts include BiPC rule, exclude MPC and school tiers
    t_bipc = build_teacher_system_instruction(bipc_ctx)
    p_bipc = build_planner_system_instruction(bipc_ctx)
    assert "Intermediate BiPC" in t_bipc and "Intermediate BiPC" in p_bipc
    assert "MPC" not in t_bipc and "Classes 1-5" not in t_bipc and "Classes 6-10" not in t_bipc
    assert "MPC" not in p_bipc and "Classes 1-5" not in p_bipc and "Classes 6-10" not in p_bipc

    # 4. Missing grade/stream never assumes Class 10, MPC, or BiPC
    for empty_ctx in ({}, None, {"preferred_language": "te-IN"}):
        profile = resolve_student_tier_profile(empty_ctx)
        assert profile["tier_key"] == "general_fallback"
        assert profile["grade_or_year"] is None
        assert profile["group_stream"] is None
        t_fb = build_teacher_system_instruction(empty_ctx)
        p_fb = build_planner_system_instruction(empty_ctx)
        assert "General Syllabus Fallback" in t_fb
        assert "General Study Guidance" in p_fb
        assert "MPC" not in t_fb and "BiPC" not in t_fb and "Classes 6-10" not in t_fb
        assert "MPC" not in p_fb and "BiPC" not in p_fb and "Classes 6-10" not in p_fb

    # 5. Universal instructions preserved in every tier
    for ctx in (school_ctx, primary_ctx, mpc_ctx, bipc_ctx, {}):
        ti = build_teacher_system_instruction(ctx)
        pi = build_planner_system_instruction(ctx)
        assert "ALWAYS preserve exact LaTeX formatting" in ti
        assert "Telugu / English" in ti
        assert "never teach college" in ti.lower()
        assert "45-minute focused sessions" in pi
        assert "Telugu and English" in pi
        assert "Never recommend college" in pi


@pytest.mark.asyncio
async def test_task_c_teacher_and_planner_pass_dynamic_prompts_and_grounding():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Grounded MPC explanation with $$F = ma$$.",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=90, candidate_tokens=45, total_tokens=135),
            latency_ms=25.0,
        )
    )
    teacher = TeachingAgent(llm_service=mock_llm)
    state_mpc = _base_b2_state(
        "Explain Laws of Motion",
        student_context={"nickname": "Arjun", "education_level": "intermediate", "grade_or_year": 1, "group_stream": "MPC", "preferred_language": "en-IN"},
        active_topic_name="Laws of Motion",
        verified_formulas_json=json.dumps(["F = dp/dt", "F = ma"]),
        learning_objectives_json=json.dumps(["State Newton's three laws"]),
    )
    await teacher.execute(state_mpc)
    t_call = mock_llm.generate.call_args.kwargs
    assert "Intermediate MPC" in t_call["system_instruction"]
    assert "BiPC" not in t_call["system_instruction"]
    assert "F = ma" in t_call["prompt"]
    assert "State Newton's three laws" in t_call["prompt"]

    planner = StudyPlanner(llm_service=mock_llm)
    out_p = await planner.execute(_base_b2_state("Plan my study week", student_context={"education_level": "intermediate", "grade_or_year": 2, "group_stream": "BiPC", "preferred_language": "te-IN"}))
    p_call = mock_llm.generate.call_args.kwargs
    assert "Intermediate BiPC" in p_call["system_instruction"]
    assert "MPC" not in p_call["system_instruction"]
    assert out_p["study_plan_output"]["tier"] == "intermediate"
    assert out_p["study_plan_output"]["stream"] == "BiPC"


# ============================================================================
# Task D — Safe Allowlisted Model Routing & Telemetry Integrity
# ============================================================================


@pytest.mark.asyncio
async def test_task_d_gemini_adapter_allowlisted_routing_and_fallback():
    called_models: List[str] = []

    class _FakeGenAIClient:
        def __init__(self):
            self.models = SimpleNamespace(generate_content=self._gen)

        def _gen(self, *, model: str, contents: str, config: Any = None):
            called_models.append(model)
            if model == "gemini-3.5-flash-lite" and "fail-lite" in contents:
                raise RuntimeError("Lite transient failure")
            return SimpleNamespace(
                text='{"question_text": "Q?", "expected_answer": "4", "hint": "2+2", "difficulty": "easy"}'
                if "schema" in contents
                else "Routed output",
                usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=20, total_token_count=60),
            )

    adapter = GeminiAdapter(
        api_key="dummy-test-key",
        primary_model="gemini-3.5-flash",
        fallback_models=["gemini-3.5-flash-lite", "gemini-3.6-flash"],
        lightweight_model="gemini-3.5-flash-lite",
        client=_FakeGenAIClient(),
    )

    # 1. Policy picks lightweight model for mentor/planner/standard quiz, primary for teacher/eval/high quiz
    assert resolve_task_model_preference(adapter, "student_mentor") == "gemini-3.5-flash-lite"
    assert resolve_task_model_preference(adapter, "study_planner") == "gemini-3.5-flash-lite"
    assert resolve_task_model_preference(adapter, "quiz_agent", complexity="standard") == "gemini-3.5-flash-lite"
    assert resolve_task_model_preference(adapter, "quiz_agent", complexity="high") is None
    assert resolve_task_model_preference(adapter, "teaching_agent", complexity="high") is None
    assert resolve_task_model_preference(adapter, "evaluation_agent", complexity="high") is None

    # 2. Planner + Mentor use lightweight model and record it accurately in token observability
    mentor_res = await StudentMentor(llm_service=adapter).execute(
        _base_b2_state("I feel anxious about exams", workflow=WorkflowType.STUDENT_MENTORSHIP.value)
    )
    planner_res = await StudyPlanner(llm_service=adapter).execute(
        _base_b2_state("Build my daily study schedule", workflow=WorkflowType.STUDY_PLANNING.value)
    )
    teacher_res = await TeachingAgent(llm_service=adapter).execute(
        _base_b2_state("Explain quadratic formula")
    )
    assert called_models[:3] == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash"]

    assert summarize_llm_usage(mentor_res)["by_model"]["gemini-3.5-flash-lite"]["calls"] == 1
    assert summarize_llm_usage(planner_res)["by_model"]["gemini-3.5-flash-lite"]["calls"] == 1
    assert summarize_llm_usage(teacher_res)["by_model"]["gemini-3.5-flash"]["calls"] == 1

    # 3. Unconfigured preferred_model NEVER switches to an unallowlisted model
    unconf_res = await adapter.generate("hello", preferred_model="unconfigured-expensive-model")
    assert unconf_res.model == "gemini-3.5-flash"

    # 4. Failure on lightweight model triggers health fallback cleanly to primary model!
    fallback_res = await adapter.generate("fail-lite test", preferred_model="gemini-3.5-flash-lite")
    assert fallback_res.model == "gemini-3.5-flash"


@pytest.mark.asyncio
async def test_task_d_telemetry_records_routed_models_unknown_cost_and_no_pii():
    adapter = MockStreamingLLMAdapter(
        chunks=["Step-by-step response."],
        model_name="gemini-3.5-flash",
        lightweight_model="gemini-3.5-flash-lite",
        candidate_models=["gemini-3.5-flash", "gemini-3.5-flash-lite"],
    )
    sink = LocalOperationalTelemetrySink(max_events=50)

    # Complex teaching stays on primary model; planner uses lightweight model
    t_state = await TeachingAgent(llm_service=adapter).execute(
        _base_b2_state("Secret student personal prompt: Ravi Kumar physics question")
    )
    p_state = await StudyPlanner(llm_service=adapter).execute(
        _base_b2_state("Secret planner note: Ravi Kumar")
    )

    combined = _base_b2_state("combined")
    combined["llm_usage_events"] = list(t_state["llm_usage_events"]) + list(p_state["llm_usage_events"])
    summary = summarize_llm_usage(combined, pricing_map={})

    assert summary["llm_calls"] == 2
    assert summary["by_model"]["gemini-3.5-flash"]["calls"] == 1
    assert summary["by_model"]["gemini-3.5-flash-lite"]["calls"] == 1
    assert summary["totals"]["cost_status"] == "unknown"
    assert summary["totals"]["estimated_cost_usd"] is None

    record_usage_telemetry(sink, summary, component="tutor", correlation_id="corr_b2_1")
    snap = {"events": sink.get_recent_events(), "summary": sink.get_summary()}
    serialized = json.dumps(snap)
    assert "Ravi Kumar" not in serialized
    assert "Secret student" not in serialized
    assert "gemini-3.5-flash-lite" in serialized


@pytest.mark.asyncio
async def test_task_a_http_lifecycle_dedup_and_repeated_struggle_escalation(tmp_path):
    db_file = tmp_path / "phase_b2_http_rem.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False, autocommit=False, autoflush=False)
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)

    async with maker() as s:
        await seed_curriculum(s)
        s.add(
            Student(
                id="std_b2_http",
                nickname="Sita",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash=hash_secret("b2_http_sec"),
            )
        )
        await s.commit()

    async def override_get_db():
        async with maker() as s:
            yield s

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        side_effect=[
            LLMResponse(
                content='{"question_text": "Discriminant?", "expected_answer": "b^2 - 4ac", "hint": "Minus 4ac", "difficulty": "medium"}',
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=60, candidate_tokens=30, total_tokens=90),
                latency_ms=20.0,
                parsed_json=QuizQuestionSchema(
                    question_text="Discriminant?", expected_answer="b^2 - 4ac", hint="Minus 4ac", difficulty="medium"
                ),
            ),
            # Turn 2: sufficient EvaluationAgent explanation skips Teacher
            _make_eval_response(
                is_correct=False,
                score=0.35,
                misconception="Added 4ac",
                feedback="The discriminant uses a minus sign (b^2 - 4ac), not a plus sign.",
                step_by_step_solution="Step 1: Compare to ax^2+bx+c=0.\nStep 2: D = b^2 - 4ac determines real roots.",
            ),
            # Turn 3 (Quiz 2 + repeated struggle with loop_count==1 -> MUST invoke Teacher!)
            LLMResponse(
                content='{"question_text": "Try D again?", "expected_answer": "b^2 - 4ac", "hint": "Minus", "difficulty": "easy"}',
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=50, candidate_tokens=25, total_tokens=75),
                latency_ms=15.0,
                parsed_json=QuizQuestionSchema(
                    question_text="Try D again?", expected_answer="b^2 - 4ac", hint="Minus", difficulty="easy"
                ),
            ),
            _make_eval_response(
                is_correct=False,
                score=0.25,
                misconception="Repeated sign error",
                feedback="You still wrote + 4ac instead of - 4ac in the quadratic formula discriminant.",
                step_by_step_solution="Step 1: Recall quadratic roots.\nStep 2: Discriminant D = b^2 - 4ac.",
            ),
            LLMResponse(
                content="Let us practice why subtraction keeps the square-root real when 4ac is smaller than b^2.",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=110, candidate_tokens=60, total_tokens=170),
                latency_ms=30.0,
            ),
        ]
    )

    missing = object()
    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", missing)
    app.dependency_overrides[get_db] = override_get_db
    app.state.llm_service = mock_llm
    token, _ = create_access_token("std_b2_http")
    headers = {"Authorization": f"Bearer {token}"}

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            r1 = await ac.post("/api/v1/tutor/turn", json={"user_message": "Quiz me on Quadratic Equations."}, headers=headers)
            assert r1.status_code == 200
            sess_id = r1.json()["session_id"]

            r2 = await ac.post("/api/v1/tutor/turn", json={"session_id": sess_id, "user_message": "b^2 + 4ac"}, headers=headers)
            assert r2.status_code == 200
            assert r2.json()["evaluation_result"]["is_correct"] is False
            assert mock_llm.generate.call_count == 2  # Turn 2 skipped duplicate Teacher LLM!

            r3 = await ac.post("/api/v1/tutor/turn", json={"session_id": sess_id, "user_message": "Quiz me on Quadratic Equations."}, headers=headers)
            assert r3.status_code == 200

            r4 = await ac.post("/api/v1/tutor/turn", json={"session_id": sess_id, "user_message": "b^2 + 2ac"}, headers=headers)
            assert r4.status_code == 200
            assert mock_llm.generate.call_count == 5  # Turn 4 (remediation_count == 1) escalated to Teacher!
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        if orig_llm is missing:
            app.state.__dict__.pop("llm_service", None)
        else:
            app.state.llm_service = orig_llm
        await engine.dispose()
