"""
Phase AE — Independent Answer Verification & Multi-Step Reasoning Engine.

Provides conservative, deterministic verification without LLM calls for:
- Exact fractions, decimals, and scientific quantities (`1/2 == 0.5 == 3/6`)
- SI unit canonicalization (`cm2 -> cm^2`, `newtons -> n`, `kelvin -> k`)
- Dimensional safety & within-dimension exact conversions (`1 km == 1000 m`, `10 kg != 10 N`)
- Multi-step equation chain verification distinguishing:
  * Valid reasoning + correct final answer (`score = 1.0`, `reasoning_valid = True`)
  * Invalid intermediate step + lucky/matching final answer (`is_correct = False`, `score = 0.5`, `reasoning_valid = False`)
  * Valid formula/substitution + final arithmetic error (`is_correct = False`, `score = 0.6`, identifies `first_error_step`)
  * Sign/transposition error on intermediate step (`is_correct = False`, `score = 0.45`, identifies `first_error_step`)

Never auto-accepts uncertain answers (`?`, `~`, `approx`, `maybe`), wrong signs,
permuted coordinate tuples, or ambiguous prose.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import operator
import re
from typing import Any, Dict, List, Optional, Tuple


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

# Canonical unit normalization map -> lowercase canonical symbol
_UNIT_ALIAS_MAP: Dict[str, str] = {
    # Mass
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "g": "g",
    "gm": "g",
    "gram": "g",
    "grams": "g",
    "mg": "mg",
    "u": "u",
    "amu": "u",
    # Length
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "mm": "mm",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    # Area
    "cm^2": "cm^2",
    "cm2": "cm^2",
    "sqcm": "cm^2",
    "m^2": "m^2",
    "m2": "m^2",
    "sqm": "m^2",
    # Volume
    "cm^3": "cm^3",
    "cm3": "cm^3",
    "cc": "cm^3",
    "m^3": "m^3",
    "m3": "m^3",
    "l": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    # Time
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    # Kinematics & Mechanics
    "m/s": "m/s",
    "ms^-1": "m/s",
    "m/s^2": "m/s^2",
    "m/s2": "m/s^2",
    "ms^-2": "m/s^2",
    "n": "n",
    "newton": "n",
    "newtons": "n",
    "j": "j",
    "joule": "j",
    "joules": "j",
    "w": "w",
    "watt": "w",
    "watts": "w",
    "pa": "pa",
    "pascal": "pa",
    "pascals": "pa",
    # Thermodynamics & Chemistry
    "k": "k",
    "kelvin": "k",
    "g/mol": "g/mol",
    "g/mole": "g/mol",
    "mol": "mol",
    "mole": "mol",
    "moles": "mol",
}

# Physical dimension group + exact base SI scaling factor (rational)
_UNIT_DIMENSION_SCALE: Dict[str, Tuple[str, Fraction]] = {
    "mm": ("length", Fraction(1, 1000)),
    "cm": ("length", Fraction(1, 100)),
    "m": ("length", Fraction(1)),
    "km": ("length", Fraction(1000)),
    "cm^2": ("area", Fraction(1, 10000)),
    "m^2": ("area", Fraction(1)),
    "cm^3": ("volume", Fraction(1, 1000000)),
    "m^3": ("volume", Fraction(1)),
    "mg": ("mass", Fraction(1, 1000000)),
    "g": ("mass", Fraction(1, 1000)),
    "kg": ("mass", Fraction(1)),
    "s": ("time", Fraction(1)),
    "min": ("time", Fraction(60)),
    "h": ("time", Fraction(3600)),
    "m/s": ("speed", Fraction(1)),
    "m/s^2": ("acceleration", Fraction(1)),
    "n": ("force", Fraction(1)),
    "j": ("energy", Fraction(1)),
    "w": ("power", Fraction(1)),
    "pa": ("pressure", Fraction(1)),
    "k": ("temperature", Fraction(1)),
    "u": ("atomic_mass", Fraction(1)),
    "g/mol": ("molar_mass", Fraction(1)),
    "mol": ("amount", Fraction(1)),
    "l": ("volume", Fraction(1, 1000)),
}

_QTY_RE = re.compile(
    r"^\s*\(?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)?(?:/\(?([+-]?\d+(?:\.\d+)?)\)?)?"
    r"(?:\s*([A-Za-z][A-Za-z0-9/^*\-\s]{0,18}))?\s*$"
)


def canonicalize_unit(raw_unit: Optional[str]) -> str:
    """Normalize unit spelling/exponent variants into canonical SI form cleanly."""
    if not raw_unit:
        return ""
    u = (
        str(raw_unit)
        .strip()
        .lower()
        .replace("\u00b2", "^2")
        .replace("\u00b3", "^3")
        .replace(" ", "")
    )
    if not u:
        return ""
    if u in _UNIT_ALIAS_MAP:
        return _UNIT_ALIAS_MAP[u]
    # Handle "sqcm" / "sqm" variants cleanly
    u_sq = re.sub(r"^sq\.?", "sq", u)
    if u_sq in _UNIT_ALIAS_MAP:
        return _UNIT_ALIAS_MAP[u_sq]
    return u


def _parse_scalar_fraction(num_str: str, den_str: Optional[str] = None) -> Optional[Fraction]:
    try:
        n = Fraction(num_str)
        if den_str is None:
            return n
        d = Fraction(den_str)
        if d == 0:
            return None
        return n / d
    except Exception:
        return None


def parse_quantity_and_unit(expr: str) -> Tuple[Optional[Fraction], str]:
    """Parse scalar/fraction quantity + canonical unit if present."""
    cleaned = (expr or "").strip().replace("$", "")
    cleaned = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", cleaned)
    m = _QTY_RE.fullmatch(cleaned)
    if not m:
        return None, ""
    val = _parse_scalar_fraction(m.group(1), m.group(2))
    if val is None:
        return None, ""
    return val, canonicalize_unit(m.group(3))


def compare_quantities_with_units(expected: str, student: str) -> Optional[Dict[str, Any]]:
    """
    Deterministically compare two scalar physical/mathematical quantities with SI units.
    Returns structured verdict when both inputs parse cleanly; else None.
    """
    ev, eu = parse_quantity_and_unit(expected)
    sv, su = parse_quantity_and_unit(student)
    if ev is None or sv is None:
        return None

    # Exact match with canonicalized matching units (e.g. '6 cm2' == '6 cm^2', '10 newtons' == '10 N')
    if eu == su:
        return {
            "equivalent": ev == sv,
            "reason": "exact_match" if ev == sv else ("opposite_sign" if ev != 0 and sv == -ev else "value_mismatch"),
            "expected_unit": eu,
            "student_unit": su,
            "dimension_compatible": True,
        }

    # Same physical dimension conversion check (e.g., 1 km == 1000 m, 1 m^2 == 10000 cm^2)
    e_dim = _UNIT_DIMENSION_SCALE.get(eu)
    s_dim = _UNIT_DIMENSION_SCALE.get(su)
    if e_dim is not None and s_dim is not None:
        if e_dim[0] == s_dim[0]:
            eq = (ev * e_dim[1]) == (sv * s_dim[1])
            return {
                "equivalent": eq,
                "reason": "exact_si_conversion" if eq else "scaled_value_mismatch",
                "expected_unit": eu,
                "student_unit": su,
                "dimension_compatible": True,
            }
        # Incompatible dimensions (e.g. kg vs N, m/s vs m/s^2)
        return {
            "equivalent": False,
            "reason": "dimensional_mismatch",
            "expected_unit": eu,
            "student_unit": su,
            "dimension_compatible": False,
            "same_magnitude": ev == sv,
        }

    # One side omitted or used unknown/mismatched unit
    if eu and not su:
        return {
            "equivalent": False,
            "reason": "missing_unit",
            "expected_unit": eu,
            "student_unit": "",
            "dimension_compatible": False,
            "same_magnitude": ev == sv,
        }
    return {
        "equivalent": False,
        "reason": "unit_mismatch",
        "expected_unit": eu,
        "student_unit": su,
        "dimension_compatible": False,
        "same_magnitude": ev == sv,
    }


def _safe_eval_ast(node: ast.AST) -> Optional[Fraction]:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        v = _safe_eval_ast(node.operand)
        return _ALLOWED_UNARY_OPS[type(node.op)](v) if v is not None else None
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        l = _safe_eval_ast(node.left)
        r = _safe_eval_ast(node.right)
        if l is None or r is None:
            return None
        if isinstance(node.op, ast.Div) and r == 0:
            return None
        if isinstance(node.op, ast.Pow) and (abs(r) > 12 or r.denominator != 1):
            return None
        return _ALLOWED_BIN_OPS[type(node.op)](l, r)
    return None


def eval_pure_arithmetic(expr: str) -> Optional[Fraction]:
    """Safely evaluate pure numeric expressions using restricted AST + Fraction."""
    cleaned = (expr or "").strip().replace("$", "")
    cleaned = cleaned.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/").replace("^", "**")
    cleaned = re.sub(r"\\(?:cdot|times)\b", "*", cleaned)
    cleaned = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", cleaned)
    # Implicit multiplication right before parenthesis: 2(3+4) -> 2*(3+4)
    cleaned = re.sub(r"(\d)\s*\(", r"\1*(", cleaned)
    # Strip trailing units from RHS if numeric + unit
    cleaned = re.sub(r"\s+(?:[a-zA-Z]+(?:/[a-zA-Z^0-9]+)?)$", "", cleaned.strip())
    if not cleaned or len(cleaned) > 120:
        return None
    # Disallow variables or identifiers here
    if re.search(r"[a-zA-Z_]", cleaned):
        return None
    try:
        return _safe_eval_ast(ast.parse(cleaned, mode="eval"))
    except Exception:
        return None


def has_multi_step_working(student_answer: str) -> bool:
    """Detect whether a student supplied multi-step reasoning/equations rather than a final token only."""
    s = (student_answer or "").strip()
    if not s:
        return False
    if "\n" in s or ";" in s or "=>" in s or "->" in s:
        return True
    if s.count("=") >= 2:
        return True
    if re.search(r"\bstep\s*\d+\b", s, re.IGNORECASE):
        return True
    return False


def verify_multi_step_math_reasoning(
    *,
    question_text: str,
    expected_answer: str,
    student_answer: str,
) -> Optional[Dict[str, Any]]:
    """
    Validate intermediate equality chains (`LHS = RHS`) inside multi-step student solutions.
    Ensures matching a final answer NEVER passes if an intermediate arithmetic step is invalid,
    and identifies the first incorrect step deterministically for partial credit.
    Returns None when no verifiable numeric equality steps are present.
    """
    ans = (student_answer or "").strip()
    if not ans or not has_multi_step_working(ans):
        return None

    # Split into logical steps cleanly by newline, semicolon, arrows, or comma between equations
    raw_lines = re.split(r"[\r\n;]+|=>|->", ans)
    step_texts = [re.sub(r"^\s*(?:step\s*\d+\s*[:.\-]?)\s*", "", ln, flags=re.IGNORECASE).strip() for ln in raw_lines]
    step_texts = [s for s in step_texts if s]
    if not step_texts:
        return None

    checked_equalities = 0
    invalid_steps: List[Dict[str, str]] = []
    valid_steps: List[str] = []

    for idx, step in enumerate(step_texts, start=1):
        # Ignore purely descriptive labels like "Area = 6 cm^2" unless multiple '=' exist or both sides are numeric
        parts = [p.strip() for p in step.split("=") if p.strip()]
        if len(parts) < 2:
            continue
        # Compare adjacent pairs a = b = c
        step_had_numeric_check = False
        step_failed = False
        for i in range(len(parts) - 1):
            lhs_raw, rhs_raw = parts[i], parts[i + 1]
            # Strip variable prefix like "F:" or "2x =" on leftmost chunk ONLY if RHS is also numeric
            lhs_val = eval_pure_arithmetic(lhs_raw)
            rhs_val = eval_pure_arithmetic(rhs_raw)
            if lhs_val is not None and rhs_val is not None:
                checked_equalities += 1
                step_had_numeric_check = True
                if lhs_val != rhs_val:
                    step_failed = True
                    invalid_steps.append(
                        {
                            "step_index": str(idx),
                            "step_text": step,
                            "detail": f"Step {idx}: `{lhs_raw} = {rhs_raw}` is mathematically unequal ({lhs_val} != {rhs_val}).",
                        }
                    )
                    break
        if step_had_numeric_check and not step_failed:
            valid_steps.append(step)

    if checked_equalities == 0:
        return None

    # Compare final expression / last step value against expected_answer cleanly
    final_segment = step_texts[-1]
    final_rhs = final_segment.split("=")[-1].strip() if "=" in final_segment else final_segment
    qty_cmp = compare_quantities_with_units(expected_answer, final_rhs)
    final_matches = bool(qty_cmp and qty_cmp.get("equivalent"))
    if not final_matches:
        exp_val, exp_u = parse_quantity_and_unit(expected_answer)
        fin_val, fin_u = parse_quantity_and_unit(final_rhs)
        if exp_val is not None and fin_val is not None and not exp_u and not fin_u:
            final_matches = (exp_val == fin_val)

    if invalid_steps:
        first_err = invalid_steps[0]
        if final_matches:
            # AE2 Critical Rule: matching final answer NEVER proves valid reasoning!
            return {
                "is_correct": False,
                "score": 0.5,
                "reasoning_valid": False,
                "final_answer_matches": True,
                "diagnosis_category": "partially_correct",
                "first_error_step": first_err["detail"],
                "misconception": "Invalid intermediate calculation despite matching final value",
                "what_was_correct": f"Your final result ({final_rhs}) matches the target magnitude.",
                "where_mistake_occurred": first_err["detail"],
                "why_it_was_incorrect": "Each equality step in a mathematical solution must remain algebraically true, not just the final line.",
                "how_to_correct": f"Recompute '{first_err['step_text']}' carefully so every step follows logically.",
                "checked_equalities": checked_equalities,
                "valid_step_count": len(valid_steps),
            }
        # Wrong final answer, inspect whether formula/earlier step was valid (partial credit)
        had_valid_earlier = len(valid_steps) >= 1 or checked_equalities >= 1
        return {
            "is_correct": False,
            "score": 0.6 if len(valid_steps) >= 1 else 0.45,
            "reasoning_valid": False,
            "final_answer_matches": False,
            "diagnosis_category": "correct_method_calculation_error" if had_valid_earlier else "conceptual_misunderstanding",
            "first_error_step": first_err["detail"],
            "misconception": "Intermediate calculation or sign slip in multi-step working",
            "what_was_correct": "Good structured attempt setting up intermediate calculation steps." if len(valid_steps) >= 1 else "Attempted multi-step derivation.",
            "where_mistake_occurred": first_err["detail"],
            "why_it_was_incorrect": "An arithmetic or sign error in an earlier step carried forward to the final result.",
            "how_to_correct": f"Fix {first_err['detail']} and re-evaluate the remaining steps.",
            "checked_equalities": checked_equalities,
            "valid_step_count": len(valid_steps),
        }

    # All checked intermediate arithmetic steps were valid!
    if final_matches:
        return {
            "is_correct": True,
            "score": 1.0,
            "reasoning_valid": True,
            "final_answer_matches": True,
            "diagnosis_category": "correct_complete",
            "first_error_step": None,
            "misconception": None,
            "what_was_correct": f"All {checked_equalities} intermediate calculation step(s) and final result are accurate.",
            "checked_equalities": checked_equalities,
            "valid_step_count": len(valid_steps),
        }

    if qty_cmp and qty_cmp.get("same_magnitude") and not qty_cmp.get("dimension_compatible", True):
        return {
            "is_correct": False,
            "score": 0.7,
            "reasoning_valid": True,
            "final_answer_matches": False,
            "diagnosis_category": "partially_correct",
            "first_error_step": f"Final step unit mismatch ({qty_cmp.get('student_unit') or 'missing'} vs {qty_cmp.get('expected_unit')})",
            "misconception": f"Unit mismatch or omission ({qty_cmp.get('student_unit') or 'missing'} vs {qty_cmp.get('expected_unit')})",
            "what_was_correct": "Your intermediate calculations and final numerical magnitude are accurate.",
            "where_mistake_occurred": "Final measurement unit.",
            "why_it_was_incorrect": "Scientific/mathematical quantities require consistent units.",
            "how_to_correct": f"Keep your working and express the answer with '{qty_cmp.get('expected_unit')}'.",
            "checked_equalities": checked_equalities,
            "valid_step_count": len(valid_steps),
        }

    # Intermediate arithmetic valid, final result still differs (e.g. wrong formula substitution)
    return None
