"""
Phase R — Curriculum-Grounded Question Intelligence & Educational Quality Assurance Engine.

Modular components built cleanly over Phase A–Q services & models:
1. AssessmentBlueprintBuilder — syllabus-grounded, subject/stream-isolated topic blueprints
   (explicitly avoids fabricating official board marks/weightage without source confirmation).
2. AdaptiveAssessmentPlanner — selects question format (all 12 types), Bloom cognitive level
   (Remember -> Create), practice mode, and count from verified learning evidence without
   jumping to `challenging` on 1 lucky answer or penalizing uncertain OCR.
3. QuestionQualityValidator — 11-gate validation (including safe AST deterministic math
   verification, duplicate/near-duplicate Jaccard+hash check, missing diagram/context check,
   and cross-board/stream guard) BEFORE any question reaches a student.
4. EvaluationIntelligenceService — distinguishes complete mastery, correct answer + incomplete
   reasoning, correct method + calculation/sign/unit error, partial conceptual credit,
   and uncertain visual extraction, returning structured 5-part actionable feedback.
5. QuestionProvenanceService — records student-scoped provenance & categorical quality checks
   without persisting sensitive prompts or copyright-infringing question banks.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import operator
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Topic
from backend.app.db.models.question_intelligence import (
    AssessmentBlueprint,
    QuestionProvenanceRecord,
    VALID_COGNITIVE_LEVELS,
    VALID_ORIGIN_TYPES,
    VALID_QUESTION_FORMATS,
)
from backend.app.db.models.quiz import Quiz, QuizQuestion
from backend.app.services.answer_verification_service import (
    compare_quantities_with_units,
    verify_multi_step_math_reasoning,
)
from backend.app.services.curriculum_intelligence_service import (
    BOARD_REGISTRY,
    CURRENT_ACADEMIC_YEAR,
    derive_board_pathway,
)
from backend.app.services.knowledge_profile_service import MIN_EVIDENCE_ATTEMPTS
from backend.app.services.observability import redact_sensitive_text


# ============================================================================
# Subject & Stream Guardrails (Indian Multi-Board Curriculum Isolation)
# ============================================================================

_CROSS_SUBJECT_FORBIDDEN_MARKERS: Dict[str, Tuple[str, ...]] = {
    "Physical Science": ("photosynthesis", "mitosis", "xylem", "phloem", "mitochondria", "nephron"),
    "Biological Science": ("ohm's law", "snell's law", "refraction index", "stoichiometry", "molarity"),
    "Botany": ("eigenvalue", "quadratic discriminant", "ohmic resistance", "coulomb's law"),
    "Zoology": ("quadratic equation", "determinant of matrix", "kirchhoff's law"),
    "Mathematics": ("photosynthesis", "endoplasmic reticulum", "darwinism", "digestion"),
    "Physics": ("vascular bundle", "bryophyta", "taxonomy", "phylum"),
    "Chemistry": ("theorem of thales", "pythagoras theorem", "food web", "alveoli"),
}

_SENIOR_HIGHER_TERMS: Tuple[str, ...] = (
    "laplace transform",
    "fourier transform",
    "eigenvalue",
    "eigenvector",
    "hamiltonian",
    "schrodinger wave",
    "gauss divergence theorem",
    "stokes theorem",
    "partial differential equation",
    "complex contour integral",
)

_FORMAT_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("multiple_select", ("multiple select", "multi-select", "select all that apply", "msq")),
    ("assertion_reasoning", ("assertion", "assertion and reason", "assertion-reason")),
    ("fill_in_blank", ("fill in the blank", "fill in blanks", "complete the sentence", "blank")),
    ("true_false", ("true or false", "true/false", "t/f", "state whether true")),
    ("diagram_interpretation", ("diagram", "label the parts", "figure", "circuit diagram", "ray diagram")),
    ("graph_table_interpretation", ("graph", "table", "chart", "plot", "bar graph")),
    ("mathematical_derivation", ("derive", "derivation", "prove that", "show that", "సూత్రాన్ని రాబట్టండి")),
    ("numerical", ("calculate", "numerical", "compute", "solve numerical", "విలువ కనుగొనండి")),
    ("long_answer", ("long answer", "essay", "detailed explanation", "5 mark", "8 mark")),
    ("application_scenario", ("real-world", "scenario", "case study", "application")),
    ("mcq", ("mcq", "multiple choice", "objective", "options", "బహుళైచ్ఛిక")),
    ("short_answer", ("short answer", "briefly explain", "define", "state")),
]

_GENERIC_PLACEHOLDER_ANSWERS: Set[str] = {
    "",
    "none",
    "n/a",
    "na",
    "tbd",
    "standard answer",
    "verified formula",
    "verified syllabus solution.",
    "unknown",
    "answer",
}

_DIAGRAM_CONTEXT_REQUIRED_RE = re.compile(
    r"\b(?:(?:from|in|as\s+shown\s+in|shown\s+in)\s+the\s+(?:attached|given|shown|above|below)?\s*(?:diagram|figure|graph|table|chart)\s+(?:shown|above|below|given)|"
    r"(?:from|in|as\s+shown\s+in)\s+the\s+(?:attached|given|above|below)\s+(?:diagram|figure|graph|table|chart)|"
    r"refer\s+to\s+the\s+(?:attached|given|above|below)\s+(?:diagram|figure|graph|table|chart))\b",
    re.IGNORECASE,
)

_PROMPT_LEAK_RE = re.compile(
    r"(<student_answer>|ignore\s+all\s+previous\s+instructions|system\s+prompt)",
    re.IGNORECASE,
)


def _safe_json_loads(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def compute_question_hash(question_text: str) -> str:
    norm = " ".join(re.findall(r"[a-z0-9\u0C00-\u0C7F]+", (question_text or "").lower()))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


_DUP_STOPWORDS: Set[str] = {
    "the", "a", "an", "to", "of", "for", "and", "or", "is", "are", "in", "on", "by", "with", "what",
}


def _token_set(text: str) -> Set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9\u0C00-\u0C7F]{2,}", (text or "").lower())
        if w not in _DUP_STOPWORDS
    }


def compute_question_similarity(text_a: str, text_b: str) -> float:
    sa = _token_set(text_a)
    sb = _token_set(text_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


# ============================================================================
# Safe Deterministic AST Arithmetic & Equation Evaluator
# ============================================================================

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _ast_eval_node(node: ast.AST) -> Optional[Fraction]:
    if isinstance(node, ast.Expression):
        return _ast_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        val = _ast_eval_node(node.operand)
        return _ALLOWED_UNARY_OPS[type(node.op)](val) if val is not None else None
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _ast_eval_node(node.left)
        right = _ast_eval_node(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Div) and right == 0:
            return None
        if isinstance(node.op, ast.Pow) and (abs(right) > 12 or right.denominator != 1):
            return None
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    return None


def safe_eval_numeric_expression(expr: str) -> Optional[Fraction]:
    """Deterministically evaluate a pure arithmetic expression using restricted AST + Fraction."""
    cleaned = (expr or "").strip()
    if not cleaned or len(cleaned) > 100:
        return None
    cleaned = cleaned.replace("$", "").replace("^", "**").replace("−", "-").replace("×", "*").replace("÷", "/")
    cleaned = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", cleaned)
    if not re.fullmatch(r"[0-9.\s+\-*/()]+", cleaned.replace("**", "^").replace("^", "**")):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        return _ast_eval_node(tree)
    except Exception:
        return None


def _extract_leading_number_fraction(text: str) -> Optional[Fraction]:
    """Extract numeric/rational answer (e.g., 'x = 3', '-5/2 m/s', '3.5') cleanly."""
    cleaned = (text or "").strip().replace("$", "")
    # Match "x = 3" or direct value
    m_var = re.search(r"(?:[A-Za-z]\s*=\s*)([+-]?\d+(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?)", cleaned)
    token = m_var.group(1) if m_var else None
    if token is None:
        m_plain = re.match(r"^\s*\(?([+-]?\d+(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?)\)?(?:\s*[A-Za-z/%^\d]*)?$", cleaned)
        token = m_plain.group(1) if m_plain else None
    if not token:
        return None
    try:
        return Fraction(token)
    except Exception:
        return None


def verify_deterministic_math_consistency(question_text: str, expected_answer: str) -> Tuple[bool, str]:
    """
    Verify unambiguous arithmetic / linear equation / quadratic root problems
    against expected_answer without false positives on descriptive text.
    """
    q = (question_text or "").replace("$", "").replace("−", "-").strip()
    ans = (expected_answer or "").strip()
    if not q or not ans:
        return True, "insufficient_math_structure"

    # 1. Simple 1-variable linear equation: e.g. "Solve 2x + 4 = 10" or "Find x if 3x - 5 = 10"
    # Skip multi-equation / given-value Physics assignments (e.g. "if u = -30 cm and v = 15 cm using 1/f = ...")
    m_lin = (
        re.search(
            r"(?<![A-Za-z0-9^/])([+-]?\s*\d*)\s*([a-zA-Z])\s*([+-]\s*\d+(?:\.\d+)?)?\s*=\s*([+-]?\d+(?:\.\d+)?)\b",
            q,
        )
        if q.count("=") == 1
        else None
    )
    if m_lin and "^2" not in q and "²" not in q:
        coeff_raw = re.sub(r"\s+", "", m_lin.group(1) or "")
        if coeff_raw in ("", "+"):
            a_coef = Fraction(1)
        elif coeff_raw == "-":
            a_coef = Fraction(-1)
        else:
            try:
                a_coef = Fraction(coeff_raw)
            except Exception:
                a_coef = Fraction(0)
        b_raw = re.sub(r"\s+", "", m_lin.group(3) or "0")
        c_raw = re.sub(r"\s+", "", m_lin.group(4))
        try:
            b_val = Fraction(b_raw)
            c_val = Fraction(c_raw)
        except Exception:
            a_coef = Fraction(0)
            b_val = Fraction(0)
            c_val = Fraction(0)
        if a_coef != 0 and (a_coef != 1 or b_val != 0):
            sol = (c_val - b_val) / a_coef
            ans_num = _extract_leading_number_fraction(ans)
            if ans_num is not None:
                if ans_num != sol:
                    return False, f"deterministic_linear_equation_mismatch:expected_{sol}_got_{ans_num}"
                return True, "deterministic_linear_verified"

    # 2. Pure arithmetic calculation prompt: e.g. "Calculate 12 * 8 - 16" or "What is 3/4 + 1/2?"
    m_arith = re.search(
        r"(?:calculate|evaluate|compute|find\s+the\s+value\s+of|what\s+is)\s+([0-9+\-*/().\s]+?)\s*[?.!]*$",
        q,
        re.IGNORECASE,
    )
    if m_arith:
        expr = m_arith.group(1).strip()
        if any(op in expr for op in ("+", "-", "*", "/")):
            exact_val = safe_eval_numeric_expression(expr)
            ans_num = _extract_leading_number_fraction(ans)
            if exact_val is not None and ans_num is not None:
                if exact_val != ans_num:
                    return False, f"deterministic_arithmetic_mismatch:expected_{exact_val}_got_{ans_num}"
                return True, "deterministic_arithmetic_verified"

    # 3. Standard integer quadratic: e.g. "x^2 - 5x + 6 = 0"
    m_quad = re.search(
        r"([+-]?\d*)x\s*(?:\^2|\*\*2|²)\s*([+-]\s*\d*)\s*x\s*([+-]\s*\d+)\s*=\s*0",
        q,
        re.IGNORECASE,
    )
    if m_quad:
        def _parse_coef(raw_s: str, default_one: int = 1) -> int:
            s = re.sub(r"\s+", "", raw_s or "")
            if s in ("", "+"):
                return default_one
            if s == "-":
                return -default_one
            return int(s)

        try:
            qa = _parse_coef(m_quad.group(1), 1)
            qb = _parse_coef(m_quad.group(2), 1)
            qc = _parse_coef(m_quad.group(3), 0)
            disc = qb * qb - 4 * qa * qc
            nums_in_ans = [Fraction(t) for t in re.findall(r"(?<![A-Za-z^])([+-]?\d+(?:\.\d+)?(?:/\d+)?)", ans)]
            if qa != 0 and disc >= 0 and nums_in_ans:
                sq = math.isqrt(disc)
                if sq * sq == disc:
                    r1 = Fraction(-qb + sq, 2 * qa)
                    r2 = Fraction(-qb - sq, 2 * qa)
                    for n_val in nums_in_ans:
                        if n_val not in (r1, r2) and abs(n_val) != disc:
                            # Guard: allow writing equation coefficients only if not claimed as roots
                            if "=" in ans or "," in ans or "root" in ans.lower() or len(nums_in_ans) <= 2:
                                return False, f"deterministic_quadratic_root_mismatch:roots_{r1}_{r2}"
                    return True, "deterministic_quadratic_verified"
        except Exception:
            pass

    return True, "non_deterministic_skipped"


# ============================================================================
# 1. AssessmentBlueprintBuilder
# ============================================================================


class AssessmentBlueprintBuilder:
    """
    Constructs curriculum-grounded assessment blueprints per verified topic without
    inventing official exam marks, weightage, or unconfirmed board blueprints.
    """

    @staticmethod
    def build_blueprint(
        *,
        board_curriculum_context: Optional[Dict[str, Any]] = None,
        student_context: Optional[Dict[str, Any]] = None,
        topic_id: Optional[str] = None,
        topic_title: Optional[str] = None,
        learning_outcomes: Optional[Sequence[str]] = None,
        question_format: str = "short_answer",
        cognitive_level: str = "understand",
        difficulty: str = "easy",
    ) -> Dict[str, Any]:
        bc = board_curriculum_context if isinstance(board_curriculum_context, dict) else {}
        sc = student_context if isinstance(student_context, dict) else {}
        prof = bc.get("student_profile") if isinstance(bc.get("student_profile"), dict) else {}

        board_code = bc.get("source_board") or prof.get("board_code") or "ap_ssc"
        board_meta = BOARD_REGISTRY.get(board_code, BOARD_REGISTRY["ap_ssc"])
        class_num = bc.get("class_or_year")
        if class_num is None:
            class_num = prof.get("class_or_year") or sc.get("grade_or_year") or 10
        class_num = int(class_num)

        stream_code = bc.get("stream_code") or prof.get("stream_code") or sc.get("group_stream")
        pathway_code, pathway_label = derive_board_pathway(board_code, class_num)

        fmt = question_format if question_format in VALID_QUESTION_FORMATS else "short_answer"
        cog = cognitive_level if cognitive_level in VALID_COGNITIVE_LEVELS else "understand"
        diff = difficulty if difficulty in ("easy", "medium", "challenging") else "easy"

        outcomes = [str(o).strip() for o in (learning_outcomes or bc.get("learning_outcomes") or []) if str(o).strip()]
        subj = bc.get("subject_name") or ("Mathematics" if not prof.get("selected_subjects") else prof["selected_subjects"][0])
        ch_title = topic_title or bc.get("chapter_title") or bc.get("topic_title") or "Syllabus Practice"
        verif = bc.get("verification_status") or ("verified_official" if topic_id else "pending_verification")

        char_map = {
            "mcq": ["single accurate option key matching curriculum concept", "plausible syllabus distractors"],
            "multiple_select": ["set of all accurate option keys", "no contradictory choices"],
            "fill_in_blank": ["exact term, value, or formula fitting blank context"],
            "true_false": ["clear True or False verdict with brief scientific/mathematical justification"],
            "short_answer": ["concise definition, key property, or 2-3 step reasoning"],
            "long_answer": ["structured multi-step explanation aligned to verified learning outcomes"],
            "numerical": ["correct formula substitution, calculation steps, and explicit SI/standard units"],
            "mathematical_derivation": ["ordered algebraic/geometric justification from axioms to target identity"],
            "diagram_interpretation": ["explicit observation from provided figure data or schematic labels"],
            "graph_table_interpretation": ["data reading, trend inference, or slope/intercept calculation from table/graph"],
            "assertion_reasoning": ["separate truth evaluation of Assertion (A), Reason (R), and causal link"],
            "application_scenario": ["real-world principle mapping without relying solely on rote recall"],
        }

        return {
            "board_code": board_code,
            "board_name": bc.get("board_name") or board_meta["board_name"],
            "academic_year": bc.get("academic_year") or prof.get("academic_year") or CURRENT_ACADEMIC_YEAR,
            "class_or_year": class_num,
            "pathway": bc.get("pathway") or pathway_code,
            "pathway_label": bc.get("pathway_label") or pathway_label,
            "stream_code": stream_code,
            "subject_name": subj,
            "unit_name": bc.get("unit_name"),
            "chapter_title": ch_title,
            "topic_title": bc.get("topic_title") or ch_title,
            "topic_id": topic_id or bc.get("legacy_topic_id"),
            "source_document_id": bc.get("document_id"),
            "source_page": bc.get("source_page"),
            "official_url": bc.get("official_url") or board_meta.get("official_url"),
            "verification_status": verif,
            "question_format": fmt,
            "cognitive_level": cog,
            "difficulty": diff,
            "learning_outcomes": outcomes[:4],
            "expected_answer_characteristics": char_map.get(fmt, char_map["short_answer"]),
            "official_classification_verified": False,
            "official_weightage_verified": False,
            "official_blueprint_note": (
                "Cognitive level and question format are internal pedagogical tags; "
                "official board exam weightage is never claimed without a verified blueprint document."
            ),
        }

    @staticmethod
    async def persist_blueprint(session: AsyncSession, bp: Dict[str, Any]) -> AssessmentBlueprint:
        row = AssessmentBlueprint(
            id=f"abp_{uuid.uuid4().hex[:12]}",
            board_code=str(bp.get("board_code") or "ap_ssc")[:40],
            academic_year=str(bp.get("academic_year") or CURRENT_ACADEMIC_YEAR)[:20],
            grade_num=int(bp.get("class_or_year") or 10),
            stream_code=bp.get("stream_code"),
            subject_name=str(bp.get("subject_name") or "Mathematics")[:80],
            unit_name=bp.get("unit_name"),
            chapter_title=str(bp.get("chapter_title") or "Syllabus Practice")[:180],
            topic_title=str(bp.get("topic_title") or bp.get("chapter_title") or "Syllabus Practice")[:180],
            topic_id=bp.get("topic_id"),
            document_id=bp.get("source_document_id"),
            source_page=bp.get("source_page"),
            question_format=bp.get("question_format") if bp.get("question_format") in VALID_QUESTION_FORMATS else "short_answer",
            cognitive_level=bp.get("cognitive_level") if bp.get("cognitive_level") in VALID_COGNITIVE_LEVELS else "understand",
            difficulty=bp.get("difficulty") if bp.get("difficulty") in ("easy", "medium", "challenging") else "easy",
            learning_outcome="; ".join(bp.get("learning_outcomes") or [])[:500] or None,
            expected_answer_characteristics_json=json.dumps(bp.get("expected_answer_characteristics") or []),
            official_classification_verified=1 if bp.get("official_classification_verified") else 0,
            version=1,
        )
        session.add(row)
        await session.flush()
        return row


# ============================================================================
# 2. AdaptiveAssessmentPlanner
# ============================================================================


class AdaptiveAssessmentPlanner:
    """
    Chooses question format, Bloom cognitive level, practice mode, and scope
    from verified student mastery/confidence/misconceptions/retention signals.
    """

    @staticmethod
    def infer_requested_format(user_query: Optional[str]) -> Optional[str]:
        q = (user_query or "").strip().lower()
        if not q:
            return None
        for fmt, kws in _FORMAT_KEYWORDS:
            if any(k in q for k in kws):
                return fmt
        return None

    @classmethod
    def plan(
        cls,
        *,
        user_query: Optional[str],
        adaptive_recommendation: Dict[str, Any],
        subject_name: Optional[str],
        learning_outcome_profile: Optional[Dict[str, Any]] = None,
        active_misconceptions: Optional[List[Dict[str, Any]]] = None,
        ocr_uncertain: bool = False,
        exam_readiness: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        target_diff = str(adaptive_recommendation.get("difficulty") or "easy")
        if target_diff not in ("easy", "medium", "challenging"):
            target_diff = "easy"

        reason_code = str(adaptive_recommendation.get("reason_code") or "")
        topic_status = str(adaptive_recommendation.get("topic_status") or "not_started")
        ev_conf = float(adaptive_recommendation.get("evidence_confidence") or 0.0)
        explicit_fmt = cls.infer_requested_format(user_query)

        # Practice mode selection (uncertain OCR must never trigger confirmed misconception remediation)
        has_confirmed_misc = bool(active_misconceptions) and not ocr_uncertain
        outcome_p = learning_outcome_profile if isinstance(learning_outcome_profile, dict) else {}
        retention_gap = bool((outcome_p.get("retention") or {}).get("retention_gap_detected"))
        transfer_ok = bool((outcome_p.get("knowledge_transfer") or {}).get("transfer_verified"))

        if has_confirmed_misc or "remediation" in reason_code:
            practice_mode = "remediation"
        elif retention_gap or "revision" in reason_code or "declining" in reason_code:
            practice_mode = "revision" if "revision" in reason_code or "declining" in reason_code else "retention_check"
        elif ev_conf < 0.35 or topic_status in ("not_started", "insufficient_evidence"):
            practice_mode = "diagnostic"
        elif target_diff in ("medium", "challenging") and not transfer_ok:
            practice_mode = "application_transfer"
        else:
            practice_mode = "foundational" if target_diff == "easy" else "mixed_practice"

        # Cognitive level mapped conservatively to verified evidence
        if practice_mode in ("diagnostic", "foundational"):
            cognitive_level = "remember" if topic_status == "not_started" else "understand"
        elif practice_mode in ("remediation", "revision", "retention_check"):
            cognitive_level = "understand" if target_diff == "easy" else "apply"
        elif target_diff == "medium":
            cognitive_level = "apply" if not transfer_ok else "analyze"
        else:  # challenging with >= MIN_EVIDENCE_ATTEMPTS verified elsewhere
            cognitive_level = "analyze" if not transfer_ok else "evaluate"

        # Format selection respecting explicit request and subject suitability
        subj_low = (subject_name or "").lower()
        is_quantitative = any(k in subj_low for k in ("math", "physic", "chem"))
        if explicit_fmt:
            question_format = explicit_fmt
        elif practice_mode == "remediation":
            question_format = "short_answer" if not is_quantitative else "numerical"
        elif practice_mode in ("diagnostic", "retention_check"):
            question_format = "mcq"
        elif practice_mode == "application_transfer":
            question_format = "application_scenario" if not is_quantitative else "numerical"
        elif target_diff == "challenging" and is_quantitative:
            question_format = "mathematical_derivation"
        else:
            question_format = "short_answer"

        # Number of questions (default 1 per interactive tutor turn; batch 3 when student asks for a "test")
        q_low = (user_query or "").lower()
        is_test_request = bool(re.search(r"\b(test|quiz\s+set|practice\s+set|mock)\b", q_low))
        question_count = 3 if (is_test_request and not has_confirmed_misc) else 1
        if isinstance(exam_readiness, dict) and exam_readiness.get("urgent_deadline"):
            question_count = min(5, question_count + 1)

        return {
            "recommended_difficulty": target_diff,
            "complexity_verified": False,  # Separated from recommendation until validated on generated stem
            "question_format": question_format,
            "explicit_format": explicit_fmt,
            "cognitive_level": cognitive_level,
            "practice_mode": practice_mode,
            "recommended_question_count": question_count,
            "min_evidence_required_for_step_up": MIN_EVIDENCE_ATTEMPTS,
            "ocr_uncertain_guarded": bool(ocr_uncertain),
        }


# ============================================================================
# 3. QuestionQualityValidator
# ============================================================================


@dataclass
class QuestionQualityReport:
    passed: bool
    validation_status: str  # "validated" | "rejected" | "regenerated" | "fallback"
    quality_score: float
    blocking_issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)
    question_hash: str = ""
    difficulty_complexity_verified: bool = True

    def to_audit_dict(self) -> Dict[str, Any]:
        """Privacy-safe categorical report with zero sensitive prompts or PII."""
        return {
            "passed": self.passed,
            "validation_status": self.validation_status,
            "quality_score": round(self.quality_score, 3),
            "blocking_issues": list(self.blocking_issues),
            "warnings": list(self.warnings),
            "checks": dict(self.checks),
            "question_hash": self.question_hash,
            "difficulty_complexity_verified": self.difficulty_complexity_verified,
        }


class QuestionQualityValidator:
    """
    Executes 11 objective validation gates before a generated question is shown.
    Rejects broken/ambiguous/duplicate/wrong-math/off-curriculum questions cleanly.
    """

    @classmethod
    def validate(
        cls,
        q_data: Dict[str, Any],
        *,
        blueprint: Optional[Dict[str, Any]] = None,
        prior_question_texts: Optional[Sequence[str]] = None,
        prior_question_hashes: Optional[Set[str]] = None,
        has_image_attachment: bool = False,
    ) -> QuestionQualityReport:
        bp = blueprint if isinstance(blueprint, dict) else {}
        checks: Dict[str, bool] = {}
        blocking: List[str] = []
        warnings: List[str] = []

        q_text = str(q_data.get("question_text") or "").strip()
        exp_ans = str(q_data.get("expected_answer") or "").strip()
        hint = str(q_data.get("hint") or "").strip()
        fmt = str(q_data.get("question_format") or bp.get("question_format") or "short_answer").strip()
        diff = str(q_data.get("difficulty") or bp.get("difficulty") or "easy").strip()
        options = q_data.get("options") if isinstance(q_data.get("options"), list) else []
        data_ctx = str(q_data.get("data_context") or "").strip()

        q_hash = compute_question_hash(q_text)

        # 1. Prompt leak & terminology sanity
        has_leak = bool(_PROMPT_LEAK_RE.search(q_text) or _PROMPT_LEAK_RE.search(exp_ans))
        checks["safe_terminology"] = not has_leak and len(q_text) >= 8
        if has_leak:
            blocking.append("prompt_injection_or_internal_tag_leak")

        # 2. Ambiguity & non-empty stem
        words = [w for w in re.findall(r"[A-Za-z\u0C00-\u0C7F]+", q_text)]
        has_math_eq = bool(re.search(r"[=+\-*/^]|\\frac", q_text))
        is_ambiguous = len(q_text) < 8 or (len(words) < 2 and not has_math_eq)
        if re.fullmatch(r"\s*(?:solve|find|what\s+is)\s+(?:x|it|the\s+value)[.?]*\s*", q_text, re.IGNORECASE):
            is_ambiguous = True
        checks["non_ambiguous_stem"] = not is_ambiguous
        if is_ambiguous:
            blocking.append("ambiguous_or_underspecified_question")

        # 3. Correct answer availability
        ans_available = bool(exp_ans) and exp_ans.lower() not in _GENERIC_PLACEHOLDER_ANSWERS
        checks["expected_answer_available"] = ans_available
        if not ans_available:
            blocking.append("missing_or_placeholder_expected_answer")

        # 4. Option & answer-key consistency for objective formats
        key_ok = True
        exp_low = exp_ans.lower()
        if fmt == "mcq":
            norm_opts = [str(o).strip().lower() for o in options if str(o).strip()]
            if len(norm_opts) < 3 or len(set(norm_opts)) < len(norm_opts):
                key_ok = False
                blocking.append("mcq_invalid_or_duplicate_options")
            elif not any(exp_low in o or o in exp_low for o in norm_opts):
                # Also accept letter prefix match like "A" matching "A) 5"
                if not re.fullmatch(r"[A-Da-d]", exp_ans):
                    key_ok = False
                    blocking.append("mcq_answer_key_mismatch_with_options")
        elif fmt == "multiple_select":
            norm_opts = [str(o).strip().lower() for o in options if str(o).strip()]
            if len(norm_opts) < 3 or len(set(norm_opts)) < len(norm_opts):
                key_ok = False
                blocking.append("multiple_select_invalid_options")
        elif fmt == "true_false":
            if not re.search(r"\b(true|false|సత్యం|అసత్యం)\b", exp_low):
                key_ok = False
                blocking.append("true_false_expected_answer_invalid")
        elif fmt == "assertion_reasoning":
            if "assertion" not in q_text.lower() or "reason" not in q_text.lower():
                key_ok = False
                blocking.append("assertion_reasoning_structure_missing")
        checks["answer_key_consistent"] = key_ok

        # 5. Missing diagram / graph / table context check
        needs_visual_ctx = fmt in ("diagram_interpretation", "graph_table_interpretation") or bool(
            _DIAGRAM_CONTEXT_REQUIRED_RE.search(q_text)
        )
        has_inline_data = bool(data_ctx) or "|" in q_text or has_image_attachment or bool(
            re.search(r"coordinates|vertices|\(\s*-?\d+\s*,\s*-?\d+\s*\)", q_text, re.IGNORECASE)
        )
        checks["required_context_present"] = (not needs_visual_ctx) or has_inline_data
        if needs_visual_ctx and not has_inline_data:
            blocking.append("missing_required_diagram_or_data_context")

        # 6. Curriculum alignment & cross-subject/stream isolation
        subj = str(bp.get("subject_name") or "")
        board_code = str(bp.get("board_code") or "")
        class_num = int(bp.get("class_or_year") or 10)
        stream = bp.get("stream_code")
        combined_low = f"{q_text} {exp_ans}".lower()

        subj_violation = False
        forbidden = _CROSS_SUBJECT_FORBIDDEN_MARKERS.get(subj, ())
        if any(m in combined_low for m in forbidden):
            subj_violation = True
            blocking.append(f"subject_boundary_violation:{subj}")
        if stream == "MPC" and any(k in combined_low for k in ("botany", "zoology", "nephron", "chordata")):
            subj_violation = True
            blocking.append("stream_boundary_violation:MPC_contains_BiPC_biology")
        if board_code == "cisce" and class_num <= 8 and "icse" in q_text.lower():
            warnings.append("cisce_junior_class_mislabeled_icse")
        checks["curriculum_aligned"] = not subj_violation

        # 7. Grade-level suitability
        grade_ok = True
        if class_num <= 8 and any(t in combined_low for t in _SENIOR_HIGHER_TERMS):
            grade_ok = False
            blocking.append(f"grade_level_exceeded:class_{class_num}")
        checks["grade_level_suitable"] = grade_ok

        # 8. Deterministic mathematical correctness
        math_ok, math_msg = verify_deterministic_math_consistency(q_text, exp_ans)
        checks["mathematical_correctness"] = math_ok
        if not math_ok:
            blocking.append(math_msg)

        # 9. Duplicate / near-duplicate detection
        is_dup = False
        if prior_question_hashes and q_hash in prior_question_hashes:
            is_dup = True
        elif prior_question_texts:
            for prev_q in prior_question_texts:
                if q_hash == compute_question_hash(prev_q) or compute_question_similarity(q_text, prev_q) >= 0.78:
                    is_dup = True
                    break
        checks["non_duplicate"] = not is_dup
        if is_dup:
            blocking.append("duplicate_or_near_duplicate_question")

        # 10. Hint presence & non-spoiler check
        hint_ok = bool(hint) and hint.lower() != exp_low
        checks["valid_hint"] = hint_ok
        if not hint_ok:
            warnings.append("weak_or_spoiling_hint")

        # 11. Difficulty consistency vs structural stem complexity (never falsified)
        expected_diff = str(bp.get("difficulty") or diff)
        complexity_verified = diff == expected_diff
        if expected_diff == "challenging" and fmt == "true_false" and len(words) < 12:
            complexity_verified = False
            warnings.append("difficulty_stem_complexity_mismatch")
        elif expected_diff == "easy" and ("prove " in q_text.lower() and "derive " in q_text.lower()):
            complexity_verified = False
            warnings.append("easy_tier_requires_full_proof")
        checks["difficulty_consistent"] = complexity_verified

        # Score calculation
        score = 1.0
        if blocking:
            score = max(0.0, 0.45 - 0.15 * len(blocking))
        elif warnings:
            score = max(0.5, 1.0 - 0.10 * len(warnings))

        passed = len(blocking) == 0
        return QuestionQualityReport(
            passed=passed,
            validation_status="validated" if passed else "rejected",
            quality_score=score,
            blocking_issues=blocking,
            warnings=warnings,
            checks=checks,
            question_hash=q_hash,
            difficulty_complexity_verified=complexity_verified,
        )


# ============================================================================
# 4. EvaluationIntelligenceService
# ============================================================================

_STEP_REASONING_CUES_RE = re.compile(
    r"(=>|therefore|because|since|so|applying|using|step|substituting|given|formula|∴|⇒)",
    re.IGNORECASE,
)
_REQUIRES_STEPS_RE = re.compile(
    r"\b(derive|prove|show\s+steps|explain\s+why|with\s+steps|step\s+by\s+step|justify)\b",
    re.IGNORECASE,
)


class EvaluationIntelligenceService:
    """
    Produces granular pedagogical diagnosis (correct complete, incomplete reasoning,
    calculation/sign/unit error, conceptual misunderstanding, partial credit, or
    uncertain OCR) plus structured 5-part actionable feedback.
    """

    @staticmethod
    def build_five_part_feedback(
        *,
        language: str,
        what_was_correct: str,
        where_mistake_occurred: str,
        why_it_was_incorrect: str,
        how_to_correct: str,
        follow_up_question: str,
    ) -> Tuple[str, Dict[str, str]]:
        is_te = (language or "").lower().startswith("te")
        parts = {
            "what_was_correct": what_was_correct,
            "where_mistake_occurred": where_mistake_occurred,
            "why_it_was_incorrect": why_it_was_incorrect,
            "how_to_correct": how_to_correct,
            "follow_up_question": follow_up_question,
        }
        if is_te:
            text = (
                f"1. **సరిగ్గా చేసిన భాగం (What you did right):** {what_was_correct}\n"
                f"2. **పొరపాటు జరిగిన చోటు (Where the issue occurred):** {where_mistake_occurred}\n"
                f"3. **ఎందుకు సరికాదు (Why it needs correction):** {why_it_was_incorrect}\n"
                f"4. **సరిచేసే విధానం (How to fix it):** {how_to_correct}\n"
                f"5. **తదుపరి అభ్యాస ప్రశ్న (Follow-up Question):** {follow_up_question}"
            )
        else:
            text = (
                f"1. **What you did correctly:** {what_was_correct}\n"
                f"2. **Where the mistake occurred:** {where_mistake_occurred}\n"
                f"3. **Why it was incorrect:** {why_it_was_incorrect}\n"
                f"4. **How to correct it:** {how_to_correct}\n"
                f"5. **Follow-up question:** {follow_up_question}"
            )
        return text, parts

    @classmethod
    def evaluate_deterministic_nuanced(
        cls,
        *,
        question_text: str,
        expected_answer: str,
        student_answer: str,
        topic_title: Optional[str] = None,
        language: str = "en-IN",
        ocr_uncertain: bool = False,
        is_exact_math_match: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Provide deterministic partial-credit, unit-error, sign-error, reasoning-gap,
        and uncertain-OCR evaluations before needing fallback/binary 0-or-1 grading.
        Returns None when open-ended LLM semantic grading should inspect the answer.
        """
        topic_lbl = topic_title or "this concept"
        ans_clean = (student_answer or "").strip()
        exp_clean = (expected_answer or "").strip()

        # 0. Never penalize uncertain visual extraction
        if ocr_uncertain or "[ocr_uncertain]" in ans_clean.lower():
            fb_text, parts = cls.build_five_part_feedback(
                language=language,
                what_was_correct="Thank you for sharing your handwritten attempt.",
                where_mistake_occurred="Handwriting/image extraction had low visual clarity.",
                why_it_was_incorrect="Uncertain visual reading cannot reliably verify individual symbols.",
                how_to_correct="Please share a clearer photo or type the final step so I can check accurately.",
                follow_up_question=f"Could you confirm your final step or value for {topic_lbl}?",
            )
            return {
                "is_correct": False,
                "score": 0.0,
                "diagnosis_category": "uncertain_visual_evidence",
                "misconception": None,  # Crucial: NEVER record a misconception on uncertain OCR
                "ocr_uncertain": True,
                "visual_evidence_confident": False,
                "feedback": fb_text,
                "speech_text": "The handwriting image was slightly unclear, so I will not mark it wrong. Please re-upload clearly or type your value.",
                **parts,
            }

        # 1. Exact answer match, check if reasoning/steps were required and omitted
        if is_exact_math_match:
            if _REQUIRES_STEPS_RE.search(question_text or "") and not _STEP_REASONING_CUES_RE.search(ans_clean) and len(ans_clean.split()) <= 4:
                fb_text, parts = cls.build_five_part_feedback(
                    language=language,
                    what_was_correct=f"Your final value ({ans_clean}) matches the expected result.",
                    where_mistake_occurred="Intermediate reasoning or derivation steps were omitted.",
                    why_it_was_incorrect="Board assessments require the intermediate formula substitution and logical steps.",
                    how_to_correct=f"Write down the formula first, substitute the known values, and then conclude {exp_clean}.",
                    follow_up_question=f"Which formula or theorem connects the given information to your answer in {topic_lbl}?",
                )
                return {
                    "is_correct": True,
                    "score": 0.75,
                    "diagnosis_category": "correct_answer_incomplete_reasoning",
                    "misconception": None,
                    "omitted_steps": ["Formula statement and intermediate working steps"],
                    "feedback": fb_text,
                    "speech_text": "Your final value is right! Next time include the formula and intermediate steps for full credit.",
                    **parts,
                }
            return None  # Clean complete match can use normal fast path + structured parts

        # 1b. Multi-step arithmetic/reasoning check (must never auto-pass bad intermediate steps)
        step_verdict = verify_multi_step_math_reasoning(
            question_text=question_text,
            expected_answer=exp_clean,
            student_answer=ans_clean,
        )
        if step_verdict is not None:
            fb_text, parts = cls.build_five_part_feedback(
                language=language,
                what_was_correct=step_verdict.get("what_was_correct") or "Good structured attempt.",
                where_mistake_occurred=step_verdict.get("where_mistake_occurred") or "Intermediate calculation step.",
                why_it_was_incorrect=step_verdict.get("why_it_was_incorrect") or "Intermediate equalities must stay mathematically balanced.",
                how_to_correct=step_verdict.get("how_to_correct") or f"Verify each step leading to {exp_clean}.",
                follow_up_question=f"What corrected intermediate value keeps the equation balanced in {topic_lbl}?",
            )
            return {
                **step_verdict,
                **parts,
                "feedback": fb_text if not step_verdict["is_correct"] else (step_verdict.get("what_was_correct") or "Correct!"),
                "speech_text": (
                    "Check your intermediate calculation step carefully."
                    if not step_verdict["is_correct"]
                    else "Excellent multi-step solution!"
                ),
            }

        # 2. Numeric + unit & sign analysis (pure deterministic with canonical SI units & conversions)
        qty_cmp = compare_quantities_with_units(exp_clean, ans_clean)
        if qty_cmp is not None:
            if qty_cmp.get("equivalent"):
                return {
                    "is_correct": True,
                    "score": 1.0,
                    "diagnosis_category": "correct_complete",
                    "misconception": None,
                    "feedback": f"Correct! {exp_clean}.",
                    "speech_text": "Correct answer!",
                }
            if qty_cmp.get("same_magnitude") and not qty_cmp.get("dimension_compatible", True):
                eu = qty_cmp.get("expected_unit") or ""
                su = qty_cmp.get("student_unit") or ""
                unit_issue = f"missing unit '{eu}'" if not su else f"used unit '{su}' instead of '{eu}'"
                fb_text, parts = cls.build_five_part_feedback(
                    language=language,
                    what_was_correct="Your numerical magnitude is completely accurate.",
                    where_mistake_occurred=f"Measurement unit check ({unit_issue}).",
                    why_it_was_incorrect=f"Physical quantities require standard units ({eu}) to avoid ambiguity.",
                    how_to_correct=f"Keep your calculation and append the verified unit '{eu}' -> {exp_clean}.",
                    follow_up_question=f"What physical quantity does the unit '{eu}' represent here?",
                )
                return {
                    "is_correct": False,
                    "score": 0.7,
                    "diagnosis_category": "partially_correct",
                    "misconception": f"Unit mismatch or omission ({unit_issue})",
                    "first_error_step": f"Final unit ({unit_issue})",
                    "feedback": fb_text,
                    "speech_text": f"Your number is correct, just remember the unit {eu}.",
                    **parts,
                }

        m_exp = re.search(r"([+-]?\d+(?:\.\d+)?(?:/\d+)?)\s*([a-zA-Z]+(?:/[a-zA-Z]+(?:\^\d+)?)?(?:\^\d+)?)?", exp_clean)
        m_stu = re.search(r"([+-]?\d+(?:\.\d+)?(?:/\d+)?)\s*([a-zA-Z]+(?:/[a-zA-Z]+(?:\^\d+)?)?(?:\^\d+)?)?", ans_clean)
        if m_exp and m_stu:
            try:
                ev = Fraction(m_exp.group(1))
                sv = Fraction(m_stu.group(1))
                eu = (m_exp.group(2) or "").lower()
                su = (m_stu.group(2) or "").lower()

                # Exact value, wrong or missing SI unit -> 0.7 partial credit
                if ev == sv and eu and eu != su:
                    unit_issue = f"missing unit '{eu}'" if not su else f"used unit '{su}' instead of '{eu}'"
                    fb_text, parts = cls.build_five_part_feedback(
                        language=language,
                        what_was_correct=f"Your numerical magnitude ({sv}) is completely accurate.",
                        where_mistake_occurred=f"Measurement unit check ({unit_issue}).",
                        why_it_was_incorrect=f"Physical quantities require standard units ({eu}) to avoid ambiguity.",
                        how_to_correct=f"Keep your calculation and append the verified unit '{eu}' -> {exp_clean}.",
                        follow_up_question=f"What physical quantity does the unit '{eu}' represent here?",
                    )
                    return {
                        "is_correct": False,
                        "score": 0.7,
                        "diagnosis_category": "partially_correct",
                        "misconception": f"Unit mismatch or omission ({unit_issue})",
                        "first_error_step": f"Final unit ({unit_issue})",
                        "feedback": fb_text,
                        "speech_text": f"Your number is correct, just remember the unit {eu}.",
                        **parts,
                    }

                # Opposite sign check (+k vs -k): classic sign-inversion slip
                if ev != 0 and sv == -ev:
                    has_method = bool(_STEP_REASONING_CUES_RE.search(ans_clean))
                    cat = "correct_method_calculation_error" if has_method else "conceptual_misunderstanding"
                    fb_text, parts = cls.build_five_part_feedback(
                        language=language,
                        what_was_correct="You arrived at the exact numerical magnitude.",
                        where_mistake_occurred=f"Sign polarity at the conclusion ({sv} vs {ev}).",
                        why_it_was_incorrect="Transposing terms or multiplying negatives flipped the algebraic sign.",
                        how_to_correct=f"Re-check negative signs during transposition so the value matches {exp_clean}.",
                        follow_up_question=f"When you move a positive term across '=', what happens to its sign?",
                    )
                    return {
                        "is_correct": False,
                        "score": 0.6 if has_method else 0.4,
                        "diagnosis_category": cat,
                        "misconception": "Sign inversion error during equation simplification",
                        "first_error_step": "Sign transition step",
                        "feedback": fb_text,
                        "speech_text": "You got the right magnitude, but check the plus or minus sign carefully.",
                        **parts,
                    }
            except Exception:
                pass

        # 3. Descriptive / scientific / diagram keyword partial-credit check (when no LLM)
        exp_tokens = {w for w in _token_set(exp_clean) if len(w) >= 4}
        stu_tokens = _token_set(ans_clean)
        if len(exp_tokens) >= 3 and stu_tokens:
            overlap = len(exp_tokens & stu_tokens) / float(len(exp_tokens))
            if 0.35 <= overlap < 0.85:
                partial = round(min(0.75, max(0.35, overlap)), 2)
                missing_terms = sorted(exp_tokens - stu_tokens)[:3]
                fb_text, parts = cls.build_five_part_feedback(
                    language=language,
                    what_was_correct="You identified several key scientific/conceptual terms accurately.",
                    where_mistake_occurred=f"Key explanation elements were missing ({', '.join(missing_terms)}).",
                    why_it_was_incorrect="A complete syllabus answer needs both the core cause and precise terminology.",
                    how_to_correct=f"Incorporate {', '.join(missing_terms)} to complete your explanation: {exp_clean}.",
                    follow_up_question=f"How does '{missing_terms[0]}' fit into your explanation of {topic_lbl}?",
                )
                return {
                    "is_correct": False,
                    "score": partial,
                    "diagnosis_category": "partially_correct",
                    "misconception": f"Incomplete concept explanation (missing {', '.join(missing_terms)})",
                    "omitted_steps": missing_terms,
                    "feedback": fb_text,
                    "speech_text": "Good start! You covered part of the idea, now include the remaining key concepts.",
                    **parts,
                }

        return None


# ============================================================================
# 5. QuestionProvenanceService
# ============================================================================


class QuestionProvenanceService:
    """
    Stores & queries privacy-safe question provenance, deduplication hashes,
    and categorical quality audit records strictly scoped per `student_id`.
    """

    @staticmethod
    async def get_recent_student_question_history(
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
        limit: int = 25,
    ) -> Tuple[List[str], Set[str]]:
        q_stmt = (
            select(QuizQuestion.question_text)
            .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
            .where(QuizQuestion.student_id == student_id)
        )
        if topic_id:
            q_stmt = q_stmt.where(Quiz.topic_id == topic_id)
        q_stmt = q_stmt.order_by(desc(Quiz.created_at)).limit(limit)
        texts = [str(r) for r in (await session.execute(q_stmt)).scalars().all() if r]

        p_stmt = select(QuestionProvenanceRecord.question_hash).where(
            QuestionProvenanceRecord.student_id == student_id
        )
        if topic_id:
            p_stmt = p_stmt.where(QuestionProvenanceRecord.topic_id == topic_id)
        hashes = set((await session.execute(p_stmt.limit(limit * 2))).scalars().all())
        for t in texts:
            hashes.add(compute_question_hash(t))
        return texts, hashes

    @staticmethod
    async def record_provenance(
        session: AsyncSession,
        *,
        student_id: str,
        question_text: str,
        question_id: Optional[str] = None,
        quiz_id: Optional[str] = None,
        blueprint_id: Optional[str] = None,
        document_id: Optional[str] = None,
        topic_id: Optional[str] = None,
        origin_type: str = "generated_llm",
        question_format: str = "short_answer",
        cognitive_level: str = "understand",
        difficulty: str = "easy",
        quality_report: Optional[Dict[str, Any]] = None,
        provenance_version: int = 1,
        reuse_eligible: bool = True,
    ) -> QuestionProvenanceRecord:
        q_rep = quality_report if isinstance(quality_report, dict) else {}
        val_status = str(q_rep.get("validation_status") or "validated")
        if val_status not in ("validated", "rejected", "regenerated", "fallback"):
            val_status = "validated"
        orig = origin_type if origin_type in VALID_ORIGIN_TYPES else "generated_llm"
        fmt = question_format if question_format in VALID_QUESTION_FORMATS else "short_answer"
        cog = cognitive_level if cognitive_level in VALID_COGNITIVE_LEVELS else "understand"
        diff = difficulty if difficulty in ("easy", "medium", "challenging") else "easy"

        safe_checks = {
            "passed": bool(q_rep.get("passed", val_status in ("validated", "regenerated"))),
            "blocking_issues": [redact_sensitive_text(str(i))[:80] for i in (q_rep.get("blocking_issues") or [])[:5]],
            "warnings": [redact_sensitive_text(str(w))[:80] for w in (q_rep.get("warnings") or [])[:5]],
            "checks": {str(k)[:40]: bool(v) for k, v in (q_rep.get("checks") or {}).items()},
        }
        rec = QuestionProvenanceRecord(
            id=f"qprov_{uuid.uuid4().hex[:12]}",
            question_id=question_id,
            quiz_id=quiz_id,
            student_id=student_id,
            blueprint_id=blueprint_id,
            document_id=document_id,
            topic_id=topic_id,
            origin_type=orig,
            question_format=fmt,
            cognitive_level=cog,
            difficulty=diff,
            question_hash=str(q_rep.get("question_hash") or compute_question_hash(question_text)),
            validation_status=val_status,
            quality_score=float(q_rep.get("quality_score") or (1.0 if safe_checks["passed"] else 0.0)),
            quality_checks_json=json.dumps(safe_checks, separators=(",", ":")),
            provenance_version=max(1, int(provenance_version)),
            reuse_eligible=1 if (reuse_eligible and val_status in ("validated", "regenerated")) else 0,
            times_served=1 if question_id else 0,
        )
        session.add(rec)
        await session.flush()
        return rec
