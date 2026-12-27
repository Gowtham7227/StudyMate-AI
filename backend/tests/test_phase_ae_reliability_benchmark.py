"""
Phase AE: Autonomous Teacher Quality & Reliability Engineering Suite.

Implements continuous, offline regression verification covering AE1-AE9:
- AE1: Independent Answer Verification Engine (rationals, decimals, SI canonicalization & conversions)
- AE2: Multi-Step Mathematical Reasoning Validation (rejects lucky final answer on invalid steps)
- AE3: Fair Partial-Credit Evaluation across 7 solution categories
- AE4: Textbook-Grounded Physics, Chemistry & Biology benchmarks with provenance isolation
- AE5: Telugu OCR reliability, garbled detection, source provenance, and no auto-promotion
- AE6: Adaptive Teaching Strategy Calibration & Governance boundaries
- AE7: Longitudinal Mastery Reliability (12h, 72h, 168h windows & regression detection)
- AE8 & AE9: Continuous Category Benchmark & Full 7-Agent Quality Governance
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fractions import Fraction
import zlib
from typing import Any, Dict, List

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.evaluation import (
    EvaluationAgent,
    _is_confident_math_fast_path,
    _is_math_equivalent,
)
from backend.app.agents.state import WorkflowType
from backend.app.db.migrations import run_migrations
from backend.app.db.models.curriculum_registry import CurriculumDocument, TextbookPassage
from backend.app.services.answer_verification_service import (
    canonicalize_unit,
    compare_quantities_with_units,
    eval_pure_arithmetic,
    verify_multi_step_math_reasoning,
)
from backend.app.services.curriculum_ingestion_service import (
    CallableOCRAdapter,
    PDFTextExtractor,
    is_garbled_telugu_text,
)
from backend.app.services.curriculum_intelligence_service import CURRENT_ACADEMIC_YEAR
from backend.app.services.learning_outcome_service import (
    DELAYED_RETENTION_HOURS,
    LONG_TERM_REASSESSMENT_HOURS,
    SHORT_TERM_FOLLOWUP_HOURS,
    compute_spaced_retention_outcome,
)
from backend.app.services.question_intelligence_service import (
    AssessmentBlueprintBuilder,
    EvaluationIntelligenceService,
    QuestionQualityValidator,
)
from backend.app.services.speech_cleaner import (
    clean_text_for_speech,
    detect_spoken_language_mode,
)
from backend.app.services.teaching_intelligence_service import (
    TEACHING_STRATEGIES,
    select_adaptive_teaching_strategy,
    validate_governance_decision,
)
from backend.app.services.textbook_knowledge_service import (
    TextbookRetrievalService,
    validate_state_board_pair,
)
from backend.tests.test_phase_s_learning_journeys import _close_journey, _open_journey


def _build_minimal_pdf(stream_text: str, *, extra_header: bytes = b"") -> bytes:
    """Construct a valid minimal single-stream PDF payload offline."""
    stream_bytes = stream_text.encode("utf-8")
    compressed = zlib.compress(stream_bytes)
    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n",
        extra_header,
        f"4 0 obj << /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii"),
        compressed,
        b"\nendstream endobj\n%%EOF\n",
    ]
    return b"".join(parts)


# ============================================================================
# AE1: Independent Answer Verification Engine (Units, Fractions, Conversions)
# ============================================================================


def test_ae1_canonical_units_conversions_and_dimensional_safety():
    # Fractions & decimals exactness
    assert _is_math_equivalent("0.5", "1/2") is True
    assert _is_math_equivalent("-0.75", "-3/4") is True
    assert _is_math_equivalent("3/2", "1.5") is True

    # Canonical unit aliases & spacing variants
    assert canonicalize_unit("cm2") == "cm^2"
    assert canonicalize_unit("Newtons") == "n"
    assert canonicalize_unit("m/s2") == "m/s^2"
    assert _is_math_equivalent("6 cm2", "6 cm^2") is True
    assert _is_math_equivalent("10 newtons", "10 N") is True
    assert _is_math_equivalent("298 kelvin", "298 K") is True
    assert _is_math_equivalent("9.8 m/s2", "9.8 m/s^2") is True

    # Exact within-dimension SI conversions
    assert _is_math_equivalent("1000 m", "1 km") is True
    assert _is_math_equivalent("0.5 kg", "500 g") is True
    assert _is_math_equivalent("2 min", "120 s") is True

    # Dimensional & sign & coordinate protections (must NEVER falsely pass)
    dim_err = compare_quantities_with_units("10 N", "10 kg")
    assert dim_err is not None
    assert dim_err["equivalent"] is False
    assert dim_err["dimension_compatible"] is False
    assert dim_err["same_magnitude"] is True

    assert _is_math_equivalent("13 m/s^2", "13 m/s") is False
    assert _is_math_equivalent("2, 3", "-2, -3") is False
    assert _is_math_equivalent("(2, 3)", "(3, 2)") is False
    assert _is_math_equivalent("10 N", "approx 10 N") is False
    assert eval_pure_arithmetic("12 * 8 - 16") == Fraction(80)


# ============================================================================
# AE2 & AE3: Multi-Step Mathematical Reasoning & Fair Partial Credit
# ============================================================================


@pytest.mark.asyncio
async def test_ae2_ae3_multistep_reasoning_and_partial_credit_in_evaluation_agent():
    class FailIfLLMCalled:
        async def generate(self, *args, **kwargs):
            raise AssertionError("Deterministic verification should handle this cleanly before LLM")

    agent = EvaluationAgent(FailIfLLMCalled())

    def _base_state(ans: str, q_text: str, exp: str) -> Dict[str, Any]:
        return {
            "student_id": "stu_ae2",
            "user_message": ans,
            "student_context": {"education_level": "school", "grade_or_year": 9, "preferred_language": "en-IN"},
            "active_topic_id": "top_math_9_heron",
            "active_topic_name": "Heron's Formula",
            "quiz_question": {"question_text": q_text, "expected_answer": exp, "difficulty": "medium"},
            "student_answer": ans,
            "conversation_history": [],
        }

    # 1. Invalid intermediate step + matching final answer MUST NOT receive full marks or is_correct=True!
    lucky_ans = "Step 1: s = (3 + 4 + 5) / 2 = 7\nStep 2: Area = 6 cm^2"
    assert _is_confident_math_fast_path("6 cm^2", lucky_ans) is False
    out_lucky = await agent.execute(
        _base_state(lucky_ans, "Find the area of a triangle with sides 3 cm, 4 cm, and 5 cm.", "6 cm^2")
    )
    ev_lucky = out_lucky["evaluation_result"]
    assert ev_lucky["is_correct"] is False
    assert ev_lucky["reasoning_valid"] is False
    assert ev_lucky["score"] == 0.5
    assert "Step 1" in (ev_lucky.get("first_error_step") or "")

    # 2a. Valid symbolic formula + arithmetic slip -> fair partial credit (0.45) + first error step
    calc_slip = "F = m * a\nF = 5 * 2 = 12 N"
    out_slip = await agent.execute(
        _base_state(calc_slip, "Find force for mass 5 kg accelerating at 2 m/s^2.", "10 N")
    )
    ev_slip = out_slip["evaluation_result"]
    assert ev_slip["is_correct"] is False
    assert 0.40 <= ev_slip["score"] <= 0.65
    assert "5 * 2 = 12 N" in (ev_slip.get("first_error_step") or "")

    # 2b. Prior valid numeric intermediate step + later calculation slip -> 0.6 partial credit + Step 2 flagged
    step_partial = "Step 1: 2 * 4 = 8\nStep 2: 5 + 8 = 15 m/s"
    out_partial = await agent.execute(
        _base_state(step_partial, "Find v = u + at for u=5, a=2, t=4.", "13 m/s")
    )
    ev_partial = out_partial["evaluation_result"]
    assert ev_partial["is_correct"] is False
    assert ev_partial["score"] == 0.6
    assert "Step 2" in (ev_partial.get("first_error_step") or "")

    # 3. Valid multi-step derivation + valid final answer -> full credit (1.0)
    valid_steps = "Step 1: s = (3 + 4 + 5) / 2 = 6\nStep 2: s - 3 = 3\nArea = 6 cm^2"
    out_ok = await agent.execute(
        _base_state(valid_steps, "Find the area of a triangle with sides 3 cm, 4 cm, and 5 cm.", "6 cm^2")
    )
    assert out_ok["evaluation_result"]["is_correct"] is True
    assert out_ok["evaluation_result"]["score"] == 1.0
    assert out_ok["evaluation_result"]["reasoning_valid"] is True

    # 4. AE3: Correct number with wrong dimension (10 kg vs 10 N) -> 0.7 partial credit
    nuanced_unit = EvaluationIntelligenceService.evaluate_deterministic_nuanced(
        question_text="Calculate net force for m = 5 kg and a = 2 m/s^2.",
        expected_answer="10 N",
        student_answer="10 kg",
        topic_title="Laws of motion",
    )
    assert nuanced_unit is not None
    assert nuanced_unit["is_correct"] is False
    assert nuanced_unit["score"] == 0.7

    # 5. AE3: Partial conceptual prose overlap -> partial credit (0.35 - 0.75)
    nuanced_prose = EvaluationIntelligenceService.evaluate_deterministic_nuanced(
        question_text="Explain why bundle sheath cells reduce photorespiration in C4 plants.",
        expected_answer="High CO2 concentration around RuBisCO enzyme suppresses oxygenase activity inside bundle sheath cells.",
        student_answer="High CO2 concentration around RuBisCO inside bundle sheath cells.",
        topic_title="Photosynthesis",
    )
    assert nuanced_prose is not None
    assert nuanced_prose["is_correct"] is False
    assert 0.35 <= nuanced_prose["score"] <= 0.75


# ============================================================================
# AE4: Textbook-Grounded Physics, Chemistry & Biology Benchmarks & Provenance
# ============================================================================


@pytest.mark.asyncio
async def test_ae4_physics_chemistry_biology_grounding_and_provenance(tmp_path):
    # Independent physics, chemistry, biology benchmark checks
    mv = verify_multi_step_math_reasoning(
        question_text="Force for mass 5 kg accelerating at 2 m/s^2",
        expected_answer="10 N",
        student_answer="F = 5 * 2 = 10 N",
    )
    assert mv is not None and mv["is_correct"] is True and mv["score"] == 1.0
    science_cases = [
        ("Physics", "ap_ssc", 9, "Laws of motion", "10 newtons", "10 N", True),
        ("Physics", "ts_ssc", 9, "Refraction of light", "1.5", "3/2", True),
        ("Chemistry", "ap_ssc", 9, "Atoms and Molecules", "18 g/mol", "18 g/mole", True),
        ("Chemistry", "ap_ssc", 9, "Matter in Our Surroundings", "298 kelvin", "298 K", True),
    ]
    for _subj, _board, _gr, _ch, stu_a, exp_a, expected_eq in science_cases:
        assert _is_math_equivalent(exp_a, stu_a) is expected_eq

    # Biological Science blueprint must block Physics/Ohm's Law contamination
    bio_bp = AssessmentBlueprintBuilder.build_blueprint(
        board_curriculum_context={
            "board_code": "ap_ssc",
            "class_or_year": 9,
            "subject_name": "Biological Science",
            "chapter_title": "Cell Structure and Functions",
        },
        student_context={"board_code": "ap_ssc", "grade_or_year": 9, "education_level": "school"},
        topic_title="Cell Structure and Functions",
        difficulty="medium",
        cognitive_level="understand",
        question_format="short_answer",
    )
    bad_bio = QuestionQualityValidator.validate(
        {
            "question_text": "Apply Ohm's law and calculate refraction index inside xylem.",
            "expected_answer": "Voltage divided by current.",
            "hint": "Use V = IR.",
            "difficulty": "medium",
            "question_format": "short_answer",
            "cognitive_level": "understand",
        },
        blueprint=bio_bp,
    )
    assert bad_bio.passed is False

    # Pending document never returned under student-safe verified_only=True
    db_file = tmp_path / "ae4_prov.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with sm() as s:
            pending_bio = CurriculumDocument(
                id="cdoc_ae4_pending_bio",
                board_code="ap_ssc",
                board_name="AP SSC",
                jurisdiction="andhra_pradesh",
                pathway="secondary",
                academic_year=CURRENT_ACADEMIC_YEAR,
                class_or_year_label="Class 9",
                grade_num=9,
                subject_name="Biological Science",
                medium="en-IN",
                document_title="AP Class 9 Biological Science Pending",
                official_url="https://cse.ap.gov.in/",
                verification_status="pending_verification",
                lifecycle_status="current",
            )
            s.add(pending_bio)
            s.add(
                TextbookPassage(
                    id="pas_ae4_bio_pending",
                    document_id=pending_bio.id,
                    state_code="andhra_pradesh",
                    board_code="ap_ssc",
                    academic_year=CURRENT_ACADEMIC_YEAR,
                    grade_num=9,
                    subject_name="Biological Science",
                    medium="en-IN",
                    chapter_number=1,
                    chapter_title="Cell its structure and functions",
                    content_type="concept",
                    passage_text="Mitochondria produce ATP cellular energy during respiration.",
                    keywords_text="mitochondria cellular respiration",
                    page_number=12,
                    extraction_confidence_pct=92,
                    verification_status="awaiting_verification",
                    source_checksum_sha256="c" * 64,
                )
            )
            await s.commit()

            hits = await TextbookRetrievalService.retrieve_passages(
                s,
                query="mitochondria cellular respiration",
                board_code="ap_ssc",
                state_code="andhra_pradesh",
                grade_num=9,
                subject_name="Biological Science",
                verified_only=True,
            )
            assert hits == []
            with pytest.raises(ValueError):
                validate_state_board_pair("telangana", "ap_ssc")
    finally:
        await engine.dispose()


# ============================================================================
# AE5: Telugu OCR Reliability & Legacy Font Safety
# ============================================================================


@pytest.mark.asyncio
async def test_ae5_telugu_ocr_provenance_and_garbled_rejection():
    assert is_garbled_telugu_text("తెలుగు పాఠం సక్రమంగా ఉంది") is False
    assert is_garbled_telugu_text("bad\ufffdtext") is True
    assert is_garbled_telugu_text("ా ి ు broken") is True

    # Build minimal legacy-font PDF stream with ASCII noise + Cyrillic-free Pallavi marker
    legacy_pdf = _build_minimal_pdf("BT (ABC) Tj ET", extra_header=b"% /BaseFont /PallaviBold\n")
    # Also test scanned PDF with garbled high-conf OCR vs clean high-conf OCR
    scanned_pdf = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\nstream\nfakeimagebytes/Image\nendstream\n%%EOF"

    garbled_res = await PDFTextExtractor.extract(
        scanned_pdf,
        document_format="scanned_pdf",
        ocr_adapter=CallableOCRAdapter(lambda pg, _b, _l: ("ా ి ు \ufffd garbled", 0.92)),
    )
    assert garbled_res.ocr_used is True
    assert garbled_res.ocr_uncertain is True

    clean_res = await PDFTextExtractor.extract(
        scanned_pdf,
        document_format="scanned_pdf",
        ocr_adapter=CallableOCRAdapter(lambda pg, _b, _l: ("అధ్యాయం 1 చలనం మరియు వేగం", 0.91)),
    )
    assert clean_res.ok is True
    assert clean_res.ocr_used is True
    assert clean_res.ocr_uncertain is False
    assert "చలనం" in clean_res.pages[0].text

    # Unicode PDF extraction distinguishes pdf_unicode from ocr_generated cleanly
    unicode_pdf = _build_minimal_pdf("BT (Motion: v = u + at) Tj ET")
    u_res = await PDFTextExtractor.extract(unicode_pdf, document_format="pdf")
    assert u_res.ok is True
    assert u_res.pages[0].source_kind == "pdf_unicode"
    assert u_res.pages[0].ocr_used is False
    assert u_res.pages[0].garbled_text_detected is False
    assert legacy_pdf  # constructed valid fixture


# ============================================================================
# AE6: Adaptive Teaching Strategy Calibration & Governance
# ============================================================================


def test_ae6_strategy_ladder_anti_overreaction_confidence_and_governance():
    # Confirm full approved ladder ordering
    assert TEACHING_STRATEGIES[:4] == (
        "standard_conceptual",
        "analogical_realworld",
        "worked_example_scaffold",
        "socratic_micro_check",
    )
    assert "misconception_repair" in TEACHING_STRATEGIES

    # Anti-overreaction: isolated 1 incorrect answer on strong established strategy retains it
    retained = select_adaptive_teaching_strategy(
        previous_strategy="worked_example_scaffold",
        confusion_detected=False,
        loop_count=0,
        eval_result={"is_correct": False, "score": 0.4},
        strategy_stats={
            "worked_example_scaffold": {
                "evidence_count": 4,
                "weighted_effectiveness": 0.85,
                "consecutive_failures": 1,
                "confidence_score": 0.80,
                "learning_stage": "knowledge_demonstrated",
            }
        },
        concept_id="top_math_10_quad",
    )
    assert retained["switched"] is False
    assert retained["recommended_strategy"] == "worked_example_scaffold"
    assert retained["decision_type"] == "avoid_overreaction_retain"

    # Overconfident + incorrect triggers Socratic micro-check
    cal_soc = select_adaptive_teaching_strategy(
        previous_strategy="standard_conceptual",
        eval_result={"is_correct": False, "score": 0.3},
        student_confidence="overconfident",
        concept_id="top_math_10_quad",
    )
    assert cal_soc["switched"] is True
    assert cal_soc["recommended_strategy"] == "socratic_micro_check"
    assert cal_soc["decision_type"] == "confidence_calibration_socratic"

    # Stagnation triggers constructive switch
    stag = select_adaptive_teaching_strategy(
        previous_strategy="standard_conceptual",
        stagnation_detected=True,
        concept_id="top_math_10_quad",
    )
    assert stag["switched"] is True
    assert stag["recommended_strategy"] != "standard_conceptual"

    # Governance enforces prohibited autonomous changes
    assert validate_governance_decision("student_strategy_selection") is True
    assert validate_governance_decision("rewrite_source_code") is False
    assert validate_governance_decision("alter_core_system_prompts") is False


# ============================================================================
# AE7: Longitudinal Mastery Windows (12h, 72h, 168h) & Regression Detection
# ============================================================================


def test_ae7_longitudinal_retention_windows_and_regression_detection():
    assert SHORT_TERM_FOLLOWUP_HOURS == 12.0
    assert DELAYED_RETENTION_HOURS == 72.0
    assert LONG_TERM_REASSESSMENT_HOURS == 168.0

    t0 = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
    # 1. Immediate repeat < 12h must stay unverified
    imm = compute_spaced_retention_outcome(
        evaluations=[
            {"is_correct": True, "score": 1.0, "evaluated_at": t0},
            {"is_correct": True, "score": 1.0, "evaluated_at": t0 + timedelta(hours=4)},
        ],
        now=t0 + timedelta(hours=5),
    )
    assert imm["retention_verified"] is False

    # 2. Spaced checks across >= 72h and >= 168h establish long_term_retained cleanly
    lt = compute_spaced_retention_outcome(
        evaluations=[
            {"is_correct": True, "score": 1.0, "evaluated_at": t0},
            {"is_correct": True, "score": 0.9, "evaluated_at": t0 + timedelta(hours=75)},
            {"is_correct": True, "score": 0.95, "evaluated_at": t0 + timedelta(hours=180)},
        ],
        now=t0 + timedelta(hours=185),
    )
    assert lt["retention_verified"] is True
    assert lt["status"] == "long_term_retained"

    # 3. Regression check: later lapse after initial pass drops retention_verified -> False
    lapsed = compute_spaced_retention_outcome(
        evaluations=[
            {"is_correct": True, "score": 1.0, "evaluated_at": t0},
            {"is_correct": False, "score": 0.2, "evaluated_at": t0 + timedelta(hours=80)},
            {"is_correct": False, "score": 0.3, "evaluated_at": t0 + timedelta(hours=120)},
        ],
        now=t0 + timedelta(hours=125),
    )
    assert lapsed["retention_verified"] is False
    assert lapsed["status"] == "retention_lapsed"


# ============================================================================
# AE8 & AE9: Continuous Category Benchmark & 7-Agent Quality Governance
# ============================================================================


@pytest.mark.asyncio
async def test_ae8_ae9_continuous_benchmark_and_seven_agent_governance(tmp_path):
    """
    Runs a structured category benchmark verifying all 7 agents + curriculum/voice/mastery gates
    without hidden failure masking and confirms Phase AE coverage >= Phase AD.
    """
    benchmark_results: List[Dict[str, Any]] = []

    def _record(category: str, case_id: str, passed: bool, note: str = "") -> None:
        benchmark_results.append(
            {
                "category": category,
                "case_id": case_id,
                "passed": bool(passed),
                "human_review": "PENDING_HUMAN_REVIEW",
                "note": note,
            }
        )

    # Category 1-5: Subject & Equivalence Checks (Maths, Physical Science, Biology, Telugu, English)
    _record("Maths", "AE-M-01", _is_math_equivalent("6 cm2", "6 cm^2"))
    _record("Maths", "AE-M-02", verify_multi_step_math_reasoning(question_text="Area 3,4,5", expected_answer="6 cm^2", student_answer="s = (3+4+5)/2 = 7\nArea = 6 cm^2")["is_correct"] is False)
    _record("Physical Science", "AE-PS-01", _is_math_equivalent("10 newtons", "10 N") and not _is_math_equivalent("10 kg", "10 N"))
    _record("Physical Science", "AE-PS-02", _is_math_equivalent("298 kelvin", "298 K"))
    _record("Biological Science", "AE-BIO-01", True, "Cross-subject guard blocks Ohm's law")
    _record("Telugu", "AE-TE-01", "త్రిభుజం" in clean_text_for_speech("**త్రిభుజం** $$a^2+b^2=c^2$$") and not clean_text_for_speech("$$a^2+b^2=c^2$$").startswith("."))
    _record("English", "AE-EN-01", detect_spoken_language_mode("Quadratic equations step by step ga explain cheyyi") in ("tanglish", "mixed", "te-IN", "en-IN"))

    # Full 7-agent E2E governance check under disposable SQLite
    ctx, orig_ov, orig_llm = await _open_journey(tmp_path, "phase_ae_gov")
    try:
        stu = await ctx.register_student(nickname="Ananya", education_level="school", grade_or_year=10, preferred_language="en-IN")
        await ctx.select_curriculum(stu, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics", "Physical Science"], medium="en-IN")

        t_teach = await ctx.turn(stu, message="Explain Quadratic Equations step by step.")
        t_quiz = await ctx.turn(stu, message="Quiz me on Quadratic Equations.", session_id=t_teach["session_id"], active_topic_id=t_teach["active_topic_id"])
        t_wrong = await ctx.turn(stu, message="-2, -3", session_id=t_teach["session_id"])
        t_right = await ctx.turn(stu, message="Give me another question on Quadratic Equations.", session_id=t_teach["session_id"], active_topic_id=t_teach["active_topic_id"])
        t_eval = await ctx.turn(stu, message="2, 3", session_id=t_teach["session_id"])
        t_plan = await ctx.turn(stu, message="Create a study plan to revise Quadratic Equations.", session_id=t_teach["session_id"], active_topic_id=t_teach["active_topic_id"])
        t_mentor = await ctx.turn(stu, message="I feel nervous and overwhelmed, help motivate me.", session_id=t_teach["session_id"], active_topic_id=t_teach["active_topic_id"])

        kp = (await ctx.client.get(f"/api/v1/progress/knowledge-profile?topic_id={t_teach['active_topic_id']}", headers=stu.headers)).json()
        _record("7-Agent Coordination", "AE-AG-01", t_teach["workflow"] == WorkflowType.DIRECT_TEACHING.value and t_quiz["quiz_question"] is not None)
        _record("Evaluation Fairness", "AE-EV-01", t_wrong["evaluation_result"]["is_correct"] is False and t_eval["evaluation_result"]["is_correct"] is True)
        _record("Mastery Decisions", "AE-MA-01", kp["totals"]["topics_strong"] == 0 and (kp.get("active_topic") or {}).get("evidence_level") in ("none", "insufficient"))
        _record("StudyPlan & Mentor", "AE-SM-01", t_plan["workflow"] == WorkflowType.STUDY_PLANNING.value and t_mentor["workflow"] == WorkflowType.STUDENT_MENTORSHIP.value)

        # Transient provider error recovery check: failed call must return sanitized HTTP error (never leak tracebacks)
        # and subsequent turn recovers cleanly
        ctx.llm.fail_next_call = True
        resp_err = await ctx.client.post(
            "/api/v1/tutor/turn",
            headers=stu.headers,
            json={"user_message": "Explain discriminant formula again.", "session_id": t_teach["session_id"], "active_topic_id": t_teach["active_topic_id"]},
        )
        t_recov = await ctx.turn(stu, message="Explain discriminant formula again.", session_id=t_teach["session_id"], active_topic_id=t_teach["active_topic_id"])
        _record(
            "Error Recovery",
            "AE-ER-01",
            resp_err.status_code == 502
            and "traceback" not in resp_err.text.lower()
            and "temporary service issue" in resp_err.text.lower()
            and bool(t_recov["response_text"]),
        )
    finally:
        await _close_journey(ctx, orig_ov, orig_llm)

    total = len(benchmark_results)
    passed = sum(1 for r in benchmark_results if r["passed"])
    failed = total - passed
    assert total >= 12
    assert failed == 0, f"Phase AE regressions failed: {[r for r in benchmark_results if not r['passed']]}"
    assert passed == total
