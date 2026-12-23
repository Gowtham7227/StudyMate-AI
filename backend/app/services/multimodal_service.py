"""
Multimodal Autonomous Teaching Intelligence Service (Phase M).

Provides bounded, privacy-safe helpers layered cleanly onto existing Phase D image
attachment validation (`validate_and_decode_image_attachment`) and existing
7-agent LangGraph orchestration:
- Deterministic visual request classification (handwritten solution check vs
  textbook question vs diagram vs formula vs graph/table).
- Focused pedagogical prompt guidance preserving math operators, units, diagram
  labels, and refusing to fabricate unreadable symbols.
- Handwritten solution evaluation safeguards distinguishing OCR uncertainty from
  verifiable mathematical/conceptual mistakes (strictly gating misconception
  persistence on confident visual evidence).
- Bounded non-binary visual context extraction shared across agents without
  re-encoding images or making duplicate vision LLM calls.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_HANDWRITTEN_EVAL_RE = re.compile(
    r"\b("
    r"check\s+(?:my\s+)?(?:answer|solution|working|steps|work|homework)"
    r"|is\s+(?:this|my\s+(?:answer|solution|working))\s+(?:correct|right)"
    r"|did\s+i\s+(?:solve|do)\s+(?:this|it)\s+(?:correctly|right)"
    r"|(?:find|spot|where\s+is)\s+(?:the\s+|my\s+)?(?:mistake|error|bug)"
    r"|where\s+did\s+i\s+go\s+wrong"
    r"|grade\s+(?:this|my\s+(?:answer|work))"
    r"|verify\s+(?:my\s+)?(?:steps|solution|working)"
    r"|idhi\s+na\s+(?:answer|solution)"
    r"|adhi\s+correct|nenu\s+chesina|thappu\s+(?:ekkada|undi|ento)"
    r")\b",
    re.IGNORECASE,
)
_HANDWRITTEN_EVAL_TELUGU = (
    "నా సమాధానం",
    "నా వర్కింగ్",
    "తప్పు ఎక్కడ",
    "సరైనదా",
    "పరిశీలించు",
    "పరిశీలించండి",
    "చెక్ చేయండి",
)

_DIAGRAM_CUES_RE = re.compile(
    r"\b(diagram|figure|fig\.|illustration|labeled|labelled|circuit|ray\s+diagram|cell|organ|anatomy|triangle|geometry|angle)\b",
    re.IGNORECASE,
)
_GRAPH_TABLE_CUES_RE = re.compile(
    r"\b(graph|chart|plot|axis|axes|table|data\s+table|histogram|slope|curve)\b",
    re.IGNORECASE,
)
_FORMULA_CUES_RE = re.compile(
    r"\b(formula|equation|derivation|expression|simplify|solve\s+for)\b",
    re.IGNORECASE,
)
_OCR_UNCERTAINTY_TEXT_RE = re.compile(
    r"\b(unclear|unreadable|blurry|illegible|hard\s+to\s+read|cannot\s+read\s+(?:the\s+)?(?:handwriting|step|symbol)|retake\s+(?:the\s+)?photo)\b",
    re.IGNORECASE,
)


def classify_visual_request(
    user_message: Optional[str],
    *,
    has_image: bool,
    has_pending_quiz: bool = False,
) -> Dict[str, Any]:
    """
    Deterministically classify a student turn with optional image attachment
    without triggering any extra LLM call.
    """
    text = (user_message or "").strip()
    lower = text.lower()
    if not has_image:
        return {
            "has_image": False,
            "visual_mode": "none",
            "is_handwritten_eval": False,
        }

    is_handwritten_eval = bool(
        has_pending_quiz
        or _HANDWRITTEN_EVAL_RE.search(lower)
        or any(marker in text for marker in _HANDWRITTEN_EVAL_TELUGU)
    )
    if is_handwritten_eval:
        visual_mode = "handwritten_solution"
    elif _GRAPH_TABLE_CUES_RE.search(lower):
        visual_mode = "graph_table"
    elif _DIAGRAM_CUES_RE.search(lower):
        visual_mode = "diagram_explanation"
    elif _FORMULA_CUES_RE.search(lower):
        visual_mode = "equation_solve"
    else:
        visual_mode = "textbook_question"

    return {
        "has_image": True,
        "visual_mode": visual_mode,
        "is_handwritten_eval": is_handwritten_eval,
    }


def build_multimodal_teaching_prompt_block(
    *,
    visual_mode: str,
    preferred_language: str,
) -> str:
    """Build concise, structured visual-teaching guidelines for TeachingAgent."""
    mode_focus = {
        "handwritten_solution": (
            "The student shared handwritten working or a solved attempt. "
            "Read each written step carefully, point out the exact step where reasoning holds or diverges, "
            "show Student Working vs Corrected Working using exact LaTeX ($$...$$), and preserve valid steps."
        ),
        "diagram_explanation": (
            "The student shared a scientific diagram or geometry figure. "
            "Identify visible labels, relationships, direction arrows, or angles accurately without inventing unseen labels, "
            "then connect the diagram to curriculum principles."
        ),
        "graph_table": (
            "The student shared a chart, graph, or table. "
            "Read axes labels, units, scale, and key points carefully before interpreting trends or calculating values."
        ),
        "equation_solve": (
            "The student shared a formula or mathematical equation. "
            "Preserve every sign, exponent, fraction, and unit accurately, and explain each algebraic transformation line by line."
        ),
    }.get(
        visual_mode,
        "Read the textbook problem, equations, question numbering, and diagram labels carefully from the attached image.",
    )

    return (
        "\nMultimodal Note: The student attached a textbook/notebook photo or camera snapshot.\n"
        "Multimodal Visual Intelligence Guidelines:\n"
        f"- Focus ({visual_mode}): {mode_focus}\n"
        "- Never fabricate unreadable symbols, cropped numbers, or blurry diagram labels.\n"
        "- If any essential symbol, exponent, or label in the image is unclear or cropped, explicitly say which part is unreadable "
        "and ask the student to share a clearer photo or type that missing value before assuming a mistake.\n"
        f"- Keep mathematical and scientific terminology accurate while explaining naturally in {preferred_language}.\n"
    )


def build_multimodal_evaluation_prompt_block(
    *,
    has_expected_answer: bool,
    question_text: str,
) -> str:
    """Build handwritten/visual solution grading guidelines distinguishing OCR uncertainty from math mistakes."""
    anchor = (
        f"Verify the student's visual working against Question '{question_text}' and Expected Answer."
        if has_expected_answer
        else "Read the problem and handwritten solution steps directly from the attached image to verify each mathematical/scientific step."
    )
    return (
        "\nMultimodal Handwritten Solution Evaluation Rules:\n"
        f"- {anchor}\n"
        "- Carefully inspect visible steps, operators, signs, algebraic transformations, and units.\n"
        "- Identify `first_error_step` (exact step where the first verifiable mistake happens) and any `omitted_steps` when clear.\n"
        "- CRITICAL FAIRNESS RULE: If handwriting, cropping, or image blur makes key symbols ambiguous, set `ocr_uncertain=true`, "
        "`handwriting_legibility='uncertain'` (or `'unreadable'`), `visual_evidence_confident=false`, leave `misconception=null`, "
        "and ask the student to clarify rather than penalizing or marking a misconception from unreadable handwriting.\n"
        "- Grant partial credit (`score` between 0.2 and 0.9) whenever initial formula setup or intermediate working is valid.\n"
    )


def should_persist_visual_misconception(eval_res: Optional[Dict[str, Any]]) -> bool:
    """
    Strict gate ensuring speculative OCR guesses or low-confidence visual reads are
    NEVER persisted as verified StudentMisconception records.
    """
    if not isinstance(eval_res, dict):
        return False
    if eval_res.get("ocr_uncertain") is True:
        return False
    if eval_res.get("visual_evidence_confident") is False:
        return False
    legibility = str(eval_res.get("handwriting_legibility") or "clear").strip().lower()
    if legibility in {"uncertain", "unreadable", "blurry"}:
        return False
    diag_misc = (eval_res.get("misconception") or "").strip()
    if not diag_misc:
        return False
    ev_correct = bool(eval_res.get("is_correct", False))
    ev_score = float(eval_res.get("score", 0.0) or 0.0)
    return (not ev_correct) or (ev_score < 0.6)


def should_persist_visual_evaluation_metrics(eval_res: Optional[Dict[str, Any]]) -> bool:
    """
    Do not penalize mastery or count a definitive failure when OCR legibility prevented
    confident verification of the student's handwritten attempt.
    """
    if not isinstance(eval_res, dict):
        return False
    if eval_res.get("ocr_uncertain") is True:
        return False
    if eval_res.get("visual_evidence_confident") is False:
        return False
    legibility = str(eval_res.get("handwriting_legibility") or "").strip().lower()
    if legibility in {"uncertain", "unreadable", "blurry"}:
        return False
    return True


def build_compact_visual_context_summary(
    *,
    visual_mode: str,
    response_text: Optional[str] = None,
    eval_res: Optional[Dict[str, Any]] = None,
    topic_title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Construct a bounded, privacy-safe non-binary visual context summary shared across
    agents (QuizAgent, PerformanceAnalyst, StudentMentor) with zero raw image bytes.
    """
    snippet = re.sub(r"\s+", " ", (response_text or "").strip())
    if len(snippet) > 220:
        snippet = snippet[:217].rstrip() + "..."

    ocr_uncertain = False
    legibility = "clear"
    first_error_step: Optional[str] = None
    omitted_steps: List[str] = []
    evidence_confident = True

    if isinstance(eval_res, dict):
        ocr_uncertain = bool(eval_res.get("ocr_uncertain", False))
        legibility = str(eval_res.get("handwriting_legibility") or ("uncertain" if ocr_uncertain else "clear"))
        first_error_step = eval_res.get("first_error_step")
        raw_omitted = eval_res.get("omitted_steps")
        if isinstance(raw_omitted, list):
            omitted_steps = [str(s)[:120] for s in raw_omitted[:3] if s]
        evidence_confident = bool(eval_res.get("visual_evidence_confident", not ocr_uncertain))
    elif snippet and _OCR_UNCERTAINTY_TEXT_RE.search(snippet):
        ocr_uncertain = True
        legibility = "uncertain"
        evidence_confident = False

    return {
        "has_image": True,
        "visual_mode": visual_mode,
        "topic_title": topic_title,
        "handwriting_legibility": legibility,
        "ocr_uncertain": ocr_uncertain,
        "visual_evidence_confident": evidence_confident,
        "clarification_needed": ocr_uncertain or (not evidence_confident),
        "first_error_step": str(first_error_step)[:160] if first_error_step else None,
        "omitted_steps": omitted_steps,
        "visual_summary": snippet or None,
    }
