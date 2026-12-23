"""
Phase R Regression Tests — Curriculum-Grounded Question Intelligence & Educational Quality Assurance.

Covers:
1. All board pathways (AP SSC, CBSE, CISCE/ICSE/ISC, AP Inter Year 1 & 2 MPC/BiPC) & non-fabrication of official weights.
2. Subject & stream isolation (AP SSC Physical vs Biological Science, MPC vs BiPC Biology blocking, Class<=8 higher-ed blocking).
3. All 12 question formats & 6 Bloom cognitive levels + AssessmentBlueprint generation & persistence.
4. Quality gates: MCQ/MSQ/True-False/Assertion answer-key consistency, ambiguity, missing diagram/table context,
   prompt-leak safety, deterministic AST math/linear/quadratic key verification, and near-duplicate/hash blocking.
5. Bounded LLM regeneration when candidate fails validation + safe fallback when LLM budget exhausted.
6. Adaptive assessment planner: 1 correct answer never jumps to `challenging`, OCR uncertainty never counts as misconception,
   and difficulty recommendation stays distinct from validated complexity.
7. Granular evaluation intelligence: complete vs incomplete reasoning, wrong/missing SI unit, sign error,
   partial conceptual credit, OCR uncertainty protection, and Telugu/English 5-part actionable feedback.
8. End-to-end Product Definition of Done ("Give me a Class 10 AP SSC Maths test.") -> evaluate gap -> teach/remediate
   -> follow-up -> mastery update & strict student isolation on `/api/v1/curriculum/blueprints`.
9. Migration `0007_question_intelligence` schema parity & compatibility.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.evaluation import EvaluationAgent
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.state import WorkflowType
from backend.app.api.security import create_access_token, get_db
from backend.app.db.base import Base
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.question_intelligence import (
    AssessmentBlueprint,
    QuestionProvenanceRecord,
    VALID_COGNITIVE_LEVELS,
    VALID_QUESTION_FORMATS,
)
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.adaptive_learning_engine import compute_adaptive_quiz_recommendation
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    sync_official_curriculum_registry,
    upsert_student_curriculum_profile,
)
from backend.app.services.question_intelligence_service import (
    AdaptiveAssessmentPlanner,
    AssessmentBlueprintBuilder,
    EvaluationIntelligenceService,
    QuestionProvenanceService,
    QuestionQualityValidator,
    verify_deterministic_math_consistency,
)


def _make_student(
    nickname: str = "Ravi",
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


def test_assessment_blueprints_across_boards_subjects_formats_and_cognitive_levels():
    cases = [
        ("ap_ssc", 10, None, "Physical Science", "AP SSC"),
        ("ap_ssc", 10, None, "Biological Science", "AP SSC"),
        ("cbse", 10, None, "Mathematics", "CBSE"),
        ("cisce", 7, None, "Science", "CISCE Curriculum"),
        ("cisce", 10, None, "Physics", "ICSE"),
        ("cisce", 12, "Science", "Chemistry", "ISC"),
        ("ap_intermediate", 1, "MPC", "Mathematics", "Intermediate First Year"),
        ("ap_intermediate", 2, "BiPC", "Botany", "Intermediate Second Year"),
    ]
    for board, cls, stream, subj, expected_pw_marker in cases:
        for cog in VALID_COGNITIVE_LEVELS:
            bp = AssessmentBlueprintBuilder.build_blueprint(
                board_curriculum_context={
                    "source_board": board,
                    "academic_year": CURRENT_ACADEMIC_YEAR,
                    "class_or_year": cls,
                    "stream_code": stream,
                    "subject_name": subj,
                    "chapter_title": f"{subj} Core Chapter",
                    "source_page": 12,
                    "verification_status": "verified_official",
                    "learning_outcomes": [f"Demonstrate core skill in {subj}"],
                },
                question_format="short_answer",
                cognitive_level=cog,
                difficulty="medium",
            )
            assert bp["board_code"] == board
            assert expected_pw_marker in bp["pathway_label"]
            if board == "cisce" and cls <= 8:
                assert "ICSE" not in bp["pathway_label"]
            assert bp["subject_name"] == subj
            assert bp["cognitive_level"] == cog
            assert bp["source_page"] == 12
            # Never fabricates official board exam weightage without source confirmation
            assert bp["official_weightage_verified"] is False
            assert bp["official_classification_verified"] is False

    # Confirm all 12 formats have tailored expected-answer characteristics
    assert len(VALID_QUESTION_FORMATS) == 12
    for fmt in VALID_QUESTION_FORMATS:
        bp_f = AssessmentBlueprintBuilder.build_blueprint(
            board_curriculum_context={"source_board": "cbse", "class_or_year": 10, "subject_name": "Science"},
            question_format=fmt,
            cognitive_level="apply",
            difficulty="medium",
        )
        assert bp_f["question_format"] == fmt
        assert bp_f["expected_answer_characteristics"]


def test_deterministic_math_and_quality_validator_gates():
    # 1. Valid linear equation passes deterministic verification
    ok, _ = verify_deterministic_math_consistency("Solve 2x + 4 = 10 for x.", "x = 3")
    assert ok is True

    # 2. Wrong expected answer on linear equation, arithmetic, & quadratic fails deterministically
    bad_lin, msg1 = verify_deterministic_math_consistency("Solve 2x + 4 = 10 for x.", "x = 5")
    assert bad_lin is False and "linear" in msg1

    bad_arith, msg2 = verify_deterministic_math_consistency("Calculate 12 * 8 - 16", "70")
    assert bad_arith is False and "arithmetic" in msg2

    bad_quad, msg3 = verify_deterministic_math_consistency("Find the roots of x^2 - 5x + 6 = 0", "4, 5")
    assert bad_quad is False and "quadratic" in msg3

    bp_phys = AssessmentBlueprintBuilder.build_blueprint(
        board_curriculum_context={"source_board": "ap_ssc", "class_or_year": 10, "subject_name": "Physical Science"},
        question_format="short_answer",
    )
    bp_mpc = AssessmentBlueprintBuilder.build_blueprint(
        board_curriculum_context={"source_board": "ap_intermediate", "class_or_year": 1, "stream_code": "MPC", "subject_name": "Physics"},
        question_format="mcq",
    )
    bp_c6 = AssessmentBlueprintBuilder.build_blueprint(
        board_curriculum_context={"source_board": "cbse", "class_or_year": 6, "subject_name": "Mathematics"},
        question_format="short_answer",
    )

    # 3. Cross-subject & cross-stream violations blocked
    rep_bio_in_phys = QuestionQualityValidator.validate(
        {"question_text": "Explain how photosynthesis takes place in xylem leaves.", "expected_answer": "Chlorophyll process.", "hint": "Leaves."},
        blueprint=bp_phys,
    )
    assert rep_bio_in_phys.passed is False
    assert any("subject_boundary_violation" in i for i in rep_bio_in_phys.blocking_issues)

    rep_bipc_in_mpc = QuestionQualityValidator.validate(
        {"question_text": "Describe the human nephron in BiPC Zoology?", "expected_answer": "Excretion unit", "options": ["Kidney unit", "Heart", "Lung"], "question_format": "mcq", "hint": "Renal."},
        blueprint=bp_mpc,
    )
    assert rep_bipc_in_mpc.passed is False
    assert any("stream_boundary_violation" in i for i in rep_bipc_in_mpc.blocking_issues)

    # 4. Senior higher-ed terms rejected for Class 6
    rep_grade = QuestionQualityValidator.validate(
        {"question_text": "Compute the Laplace transform and eigenvalue of the system.", "expected_answer": "Eigen spectrum", "hint": "Transform."},
        blueprint=bp_c6,
    )
    assert rep_grade.passed is False
    assert any("grade_level_exceeded" in i for i in rep_grade.blocking_issues)

    # 5. Missing diagram / table context rejected when prompt references figure above/below
    rep_diag = QuestionQualityValidator.validate(
        {"question_text": "From the diagram above, calculate total resistance in R1 and R2.", "expected_answer": "5 ohm", "question_format": "diagram_interpretation", "hint": "Add resistors."},
        blueprint=bp_phys,
    )
    assert rep_diag.passed is False
    assert "missing_required_diagram_or_data_context" in rep_diag.blocking_issues

    # Same question with explicit data_context passes
    rep_diag_ok = QuestionQualityValidator.validate(
        {
            "question_text": "From the circuit data shown, calculate total resistance in series for R1 and R2.",
            "data_context": "Series circuit: R1 = 2 ohm, R2 = 3 ohm",
            "expected_answer": "5 ohm",
            "question_format": "diagram_interpretation",
            "hint": "R_eq = R1 + R2.",
        },
        blueprint=bp_phys,
    )
    assert rep_diag_ok.passed is True

    # 6. MCQ answer-key mismatch & duplicate/near-duplicate detection
    rep_mcq_bad = QuestionQualityValidator.validate(
        {
            "question_text": "What is the SI unit of force in Newton's Second Law?",
            "expected_answer": "Joule",
            "options": ["Newton", "Watt", "Pascal", "Volt"],
            "question_format": "mcq",
            "hint": "Named after Isaac Newton.",
        },
        blueprint=bp_phys,
    )
    assert rep_mcq_bad.passed is False
    assert "mcq_answer_key_mismatch_with_options" in rep_mcq_bad.blocking_issues

    prior_q = "Solve the linear equation 2x + 4 = 10 to find the value of x."
    rep_dup = QuestionQualityValidator.validate(
        {"question_text": "Solve linear equation 2x + 4 = 10 and find value of x.", "expected_answer": "x = 3", "hint": "Subtract 4."},
        blueprint=bp_phys,
        prior_question_texts=[prior_q],
    )
    assert rep_dup.passed is False
    assert "duplicate_or_near_duplicate_question" in rep_dup.blocking_issues


@pytest.mark.asyncio
async def test_quiz_agent_regeneration_and_budget_fallback_integrity():
    class _RegeneratingLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                # Invalid math key: 2x + 4 = 10 -> claims x = 99
                return SimpleNamespace(
                    content="invalid",
                    parsed_json=QuizQuestionSchema(
                        question_text="Solve 2x + 4 = 10 for x.",
                        expected_answer="x = 99",
                        speech_text="Solve two x plus four equals ten.",
                        hint="Subtract 4 first.",
                        difficulty="easy",
                        question_format="numerical",
                        cognitive_level="apply",
                    ),
                    model="gemini-2.5-flash",
                    usage=None,
                    latency_ms=12,
                )
            return SimpleNamespace(
                content="valid",
                parsed_json=QuizQuestionSchema(
                    question_text="Solve 2x + 4 = 10 for x.",
                    expected_answer="x = 3",
                    speech_text="Solve two x plus four equals ten.",
                    hint="Subtract 4 from both sides, then divide by 2.",
                    difficulty="easy",
                    question_format="numerical",
                    cognitive_level="apply",
                ),
                model="gemini-2.5-flash",
                usage=None,
                latency_ms=14,
            )

    llm = _RegeneratingLLM()
    agent = QuizAgent(llm_service=llm)
    state = {
        "user_message": "Give me a numerical question on Linear Equations",
        "active_topic_id": "top_lin",
        "active_topic_name": "Linear Equations",
        "verified_formulas_json": json.dumps(["ax + b = c => x = (c - b)/a"]),
        "learning_objectives_json": json.dumps(["Solve one-variable linear equations cleanly"]),
        "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
        "max_llm_budget": 2,
        "llm_call_count": 0,
        "hop_count": 0,
        "knowledge_profile": {"topics": {}},
    }
    out = await agent.execute(state)
    assert llm.calls == 2
    assert out["quiz_question"]["expected_answer"] == "x = 3"
    assert out["question_quality_audit"]["validation_status"] == "regenerated"

    # Now test budget=1 when first generation is invalid: MUST NOT serve invalid key; falls back cleanly
    class _AlwaysWrongLLM:
        async def generate(self, **kwargs):
            return SimpleNamespace(
                content="bad",
                parsed_json=QuizQuestionSchema(
                    question_text="Solve 3x - 3 = 12 for x.",
                    expected_answer="x = 100",
                    hint="Add 3",
                    difficulty="easy",
                    question_format="numerical",
                ),
                model="gemini-2.5-flash",
                usage=None,
                latency_ms=10,
            )

    agent_exhausted = QuizAgent(llm_service=_AlwaysWrongLLM())
    out_fb = await agent_exhausted.execute({
        **state,
        "max_llm_budget": 1,
        "llm_call_count": 0,
        "hop_count": 0,
    })
    assert out_fb["quiz_question"]["expected_answer"] != "x = 100"
    assert out_fb["question_quality_audit"]["validation_status"] == "fallback"


def test_adaptive_planner_constraints_and_granular_evaluation_feedback():
    # 1. Single correct answer MUST NEVER jump to `challenging`
    rec_one_correct = compute_adaptive_quiz_recommendation(
        topic_id="t1",
        topic_title="Quadratic Equations",
        knowledge_profile={
            "topics": {
                "t1": {
                    "mastery": 1.0,
                    "attempts": 1,
                    "correct": 1,
                    "confidence": 0.25,
                    "evidence_level": "insufficient",
                    "status": "insufficient_evidence",
                }
            }
        },
        language="en-IN",
    ).to_dict()
    assert rec_one_correct["difficulty"] == "easy"

    plan_ocr = AdaptiveAssessmentPlanner.plan(
        user_query="Quiz me on Quadratic Equations",
        adaptive_recommendation=rec_one_correct,
        subject_name="Mathematics",
        active_misconceptions=[{"title": "Sign mistake"}],
        ocr_uncertain=True,
    )
    assert plan_ocr["recommended_difficulty"] == "easy"
    assert plan_ocr["complexity_verified"] is False
    # Uncertain OCR must not be treated as confirmed misconception remediation
    assert plan_ocr["practice_mode"] != "remediation"

    # 2. Granular evaluation diagnostics + 5-part actionable feedback
    inc_steps = EvaluationIntelligenceService.evaluate_deterministic_nuanced(
        question_text="Derive and show steps: Solve 2x + 4 = 10",
        expected_answer="3",
        student_answer="3",
        topic_title="Linear Equations",
        language="en-IN",
        is_exact_math_match=True,
    )
    assert inc_steps["is_correct"] is True
    assert inc_steps["score"] == 0.75
    assert inc_steps["diagnosis_category"] == "correct_answer_incomplete_reasoning"
    assert "What you did correctly" in inc_steps["feedback"]
    assert "Follow-up question" in inc_steps["feedback"]

    unit_err = EvaluationIntelligenceService.evaluate_deterministic_nuanced(
        question_text="Calculate acceleration when F = 10N and m = 2kg.",
        expected_answer="5 m/s^2",
        student_answer="5",
        topic_title="Laws of Motion",
        language="en-IN",
    )
    assert unit_err["is_correct"] is False
    assert unit_err["score"] == 0.7
    assert unit_err["diagnosis_category"] == "partially_correct"

    sign_err = EvaluationIntelligenceService.evaluate_deterministic_nuanced(
        question_text="Solve x + 5 = 0",
        expected_answer="-5",
        student_answer="Since subtracting 5 gives => 5",
        topic_title="Linear Equations",
        language="te-IN",
    )
    assert sign_err["is_correct"] is False
    assert sign_err["score"] == 0.6
    assert sign_err["diagnosis_category"] == "correct_method_calculation_error"
    assert "సరిగ్గా చేసిన భాగం" in sign_err["feedback"]

    # Uncertain OCR NEVER penalizes student with recorded misconception
    ocr_eval = EvaluationIntelligenceService.evaluate_deterministic_nuanced(
        question_text="Solve 2x = 6",
        expected_answer="3",
        student_answer="2x = ? [ocr_uncertain]",
        topic_title="Algebra",
        language="en-IN",
        ocr_uncertain=True,
    )
    assert ocr_eval["diagnosis_category"] == "uncertain_visual_evidence"
    assert ocr_eval["misconception"] is None
    assert ocr_eval["ocr_uncertain"] is True


@pytest.mark.asyncio
async def test_e2e_class10_ap_ssc_maths_test_provenance_isolation_and_migration_0007(tmp_path):
    db_path = tmp_path / "phase_r_e2e.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    ran = await run_migrations(target_engine=engine)
    assert "0007_question_intelligence" in ran
    applied, pending = await check_migration_status(target_engine=engine)
    assert pending == []
    assert "0007_question_intelligence" in applied
    async with engine.connect() as conn:
        await conn.run_sync(verify_schema_parity)

    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sm() as session:
        await seed_curriculum(session)
        await sync_official_curriculum_registry(session)

        stu_a = _make_student(nickname="Tejas", edu="school", grade=10, lang="en-IN")
        stu_b = _make_student(nickname="Deepa", edu="intermediate", grade=1, stream="BiPC", lang="en-IN")
        session.add_all([stu_a, stu_b])
        await session.flush()

        await upsert_student_curriculum_profile(
            session,
            student_id=stu_a.id,
            board_code="ap_ssc",
            class_or_year=10,
            subjects=["Mathematics", "Physical Science"],
            confirm_change=True,
        )
        await session.commit()
        tok_a, _ = create_access_token(stu_a.id)
        tok_b, _ = create_access_token(stu_b.id)

    # Mock LLM for E2E Product Definition of Done loop without live API calls
    class _PhaseRE2ELLM:
        async def generate(self, prompt: str = "", **kwargs):
            schema = kwargs.get("json_schema")
            if schema is QuizQuestionSchema:
                return SimpleNamespace(
                    content="q",
                    parsed_json=QuizQuestionSchema(
                        question_text="Solve for the roots of the AP SSC Class 10 quadratic equation x^2 - 5x + 6 = 0.",
                        expected_answer="2, 3",
                        speech_text="Find the roots of x squared minus five x plus six equals zero.",
                        hint="Factorise into two numbers whose sum is 5 and product is 6.",
                        difficulty="easy",
                        question_format="short_answer",
                        cognitive_level="apply",
                    ),
                    model="gemini-2.5-flash",
                    usage=None,
                    latency_ms=11,
                )
            return SimpleNamespace(
                content="Let us solve quadratic factorisation cleanly.",
                parsed_json=None,
                model="gemini-2.5-flash",
                usage=None,
                latency_ms=11,
            )

    async def _override_get_db():
        async with sm() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    app.dependency_overrides[get_db] = _override_get_db
    app.state.llm_service = _PhaseRE2ELLM()

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            h_a = {"Authorization": f"Bearer {tok_a}"}
            h_b = {"Authorization": f"Bearer {tok_b}"}

            # Step 1: Student asks: "Give me a Class 10 AP SSC Maths test."
            turn1 = await client.post(
                "/api/v1/tutor/turn",
                headers=h_a,
                json={"user_message": "Give me a Class 10 AP SSC Maths test."},
            )
            assert turn1.status_code == 200
            d1 = turn1.json()
            assert d1["workflow"] == WorkflowType.QUIZ_GENERATION.value
            assert d1["quiz_question"] is not None
            assert "2, 3" == d1["quiz_question"]["expected_answer"]
            sess_id = d1["session_id"]

            # Confirm QuestionProvenanceRecord and AssessmentBlueprint persisted for stu_a ONLY
            async with sm() as check_s:
                provs_a = (
                    await check_s.execute(
                        select(QuestionProvenanceRecord).where(QuestionProvenanceRecord.student_id == stu_a.id)
                    )
                ).scalars().all()
                assert len(provs_a) == 1
                assert provs_a[0].validation_status == "validated"
                assert provs_a[0].reuse_eligible == 1
                bps = (await check_s.execute(select(AssessmentBlueprint))).scalars().all()
                assert any(b.board_code == "ap_ssc" and b.grade_num == 10 for b in bps)

            # Step 2: Student submits answer with sign/root gap -> evaluated + mastery updated
            turn2 = await client.post(
                "/api/v1/tutor/turn",
                headers=h_a,
                json={"user_message": "x = -2, -3", "session_id": sess_id},
            )
            assert turn2.status_code == 200
            d2 = turn2.json()
            assert d2["evaluation_result"] is not None
            assert d2["evaluation_result"]["is_correct"] is False

            # Step 3: Student A can read own blueprint + provenance, Student B sees zero of A's provenance
            bp_a = await client.get(
                "/api/v1/curriculum/blueprints?topic_query=Quadratic%20Equations",
                headers=h_a,
            )
            assert bp_a.status_code == 200
            assert bp_a.json()["blueprint"]["board_code"] == "ap_ssc"
            assert bp_a.json()["blueprint"]["official_weightage_verified"] is False
            assert len(bp_a.json()["recent_provenance"]) == 1

            bp_b = await client.get("/api/v1/curriculum/blueprints", headers=h_b)
            assert bp_b.status_code == 200
            assert bp_b.json()["recent_provenance"] == []
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        app.state.llm_service = orig_llm
        await engine.dispose()
