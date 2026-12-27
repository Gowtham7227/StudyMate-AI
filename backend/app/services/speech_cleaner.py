"""
Speech Cleaner Service for Gnani Timbre TTS.
Translates mathematical and scientific LaTeX formulas into spoken natural language
while stripping Markdown formatting and preserving Telugu/English text.
"""

import os
import re
from typing import Optional

MAX_TTS_SPEECH_CHARS = int(os.getenv("MAX_TTS_SPEECH_CHARS", "600"))

# Common formula phonetic replacements
KNOWN_FORMULA_MAP = {
    r"F\s*=\s*m\s*a": "Force equals mass multiplied by acceleration",
    r"F\s*=\s*m\s*\\cdot\s*a": "Force equals mass times acceleration",
    r"E\s*=\s*m\s*c\^2": "E equals m c squared",
    r"v\s*=\s*u\s*\+\s*a\s*t": "v equals u plus a t",
    r"s\s*=\s*u\s*t\s*\+\s*\\frac\{1\}\{2\}\s*a\s*t\^2": "s equals u t plus half a t squared",
    r"v\^2\s*-\s*u\^2\s*=\s*2\s*a\s*s": "v squared minus u squared equals 2 a s",
    r"a\^2\s*\+\s*b\^2\s*=\s*c\^2": "a squared plus b squared equals c squared",
    r"\\text\{KE\}\s*=\s*\\frac\{1\}\{2\}\s*m\s*v\^2": "Kinetic energy equals half m v squared",
    r"\\text\{PE\}\s*=\s*m\s*g\s*h": "Potential energy equals m g h",
    r"P\s*V\s*=\s*n\s*R\s*T": "P V equals n R T",
    r"W\s*=\s*F\s*\\cdot\s*s": "Work equals Force times displacement",
}

GREEK_LETTERS = {
    r"\\alpha": "alpha",
    r"\\beta": "beta",
    r"\\gamma": "gamma",
    r"\\delta": "delta",
    r"\\Delta": "Delta",
    r"\\epsilon": "epsilon",
    r"\\theta": "theta",
    r"\\lambda": "lambda",
    r"\\mu": "mu",
    r"\\pi": "pi",
    r"\\rho": "rho",
    r"\\sigma": "sigma",
    r"\\tau": "tau",
    r"\\phi": "phi",
    r"\\omega": "omega",
    r"\\Omega": "Omega",
}

def clean_latex_math_for_speech(formula: str) -> str:
    """Convert an individual LaTeX formula string into pronounceable natural speech text."""
    if not formula:
        return ""

    text = formula.strip()

    # Check known formulas
    for pattern, spoken in KNOWN_FORMULA_MAP.items():
        if re.search(pattern, text, re.IGNORECASE):
            text = re.sub(pattern, spoken, text, flags=re.IGNORECASE)

    # Normalize unicode subscripts (e.g. H₂O -> H2O)
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))

    # Remove LaTeX formatting wrappers early so chemical/math terms like \text{H}_2\text{O} unpack to H_2O
    text = re.sub(r"\\(text|mathbf|mathit|mathrm|ce)\{([^{}]+)\}", r"\2", text)

    # Units pronunciation when preceded by numbers: 10 N -> 10 Newtons, 5 kg -> 5 kilograms, etc.
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*N\b", r"\1 Newtons", text)
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*kg\b", r"\1 kilograms", text)
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*m/s\^2\b", r"\1 meters per second squared", text)
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*m/s\b", r"\1 meters per second", text)
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*J\b", r"\1 Joules", text)
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*W\b", r"\1 Watts", text)
    text = re.sub(r"(\b\d+(?:\.\d+)?)\s*Pa\b", r"\1 Pascals", text)

    # Fractions: \frac{a}{b} -> a divided by b
    # Special fraction: \frac{1}{2} -> half, \frac{1}{4} -> quarter
    text = re.sub(r"\\frac\{1\}\{2\}", "half", text)
    text = re.sub(r"\\frac\{1\}\{4\}", "one fourth", text)
    text = re.sub(r"\\frac\{3\}\{4\}", "three fourths", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1 divided by \2", text)

    # Square roots: \sqrt{x} -> square root of x, \sqrt[n]{x} -> n-th root of x
    text = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]+)\}", r"root \1 of \2", text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"square root of \1", text)

    # Powers / Superscripts: x^2 -> x squared, x^3 -> x cubed, x^n -> x to the power n
    text = re.sub(r"([a-zA-Z0-9\)])\^2\b", r"\1 squared", text)
    text = re.sub(r"([a-zA-Z0-9\)])\^3\b", r"\1 cubed", text)
    text = re.sub(r"([a-zA-Z0-9\)])\^\{?([a-zA-Z0-9\+\-]+)\}?", r"\1 to the power \2", text)

    # Subscripts: x_1 -> x 1, H_2O -> H 2 O, v_{max} -> v max
    def _sub_repl(m):
        base = m.group(1)
        sub = m.group(2) or m.group(3)
        return f"{base} {sub} "

    text = re.sub(r"([a-zA-Z])\s*_\s*(?:\{([^{}]+)\}|([a-zA-Z0-9]))", _sub_repl, text)

    # Chemical / molecular formulas with numbers: H2O -> H 2 O, CO2 -> CO 2, O2 -> O 2
    text = re.sub(r"([A-Z][a-z]?)([2-9])(?=[A-Z]|\b)", r"\1 \2 ", text)

    # Greek letters
    for symbol, word in GREEK_LETTERS.items():
        text = re.sub(symbol + r"\b", word, text)

    # Operators & symbols
    text = re.sub(r"\\cdot|\\times", " times ", text)
    text = re.sub(r"\\div", " divided by ", text)
    text = re.sub(r"\\pm", " plus or minus ", text)
    text = re.sub(r"\\neq", " is not equal to ", text)
    text = re.sub(r"\\leq", " is less than or equal to ", text)
    text = re.sub(r"\\geq", " is greater than or equal to ", text)
    text = re.sub(r"\\approx", " approximately equals ", text)
    text = re.sub(r"\\rightarrow|\\to", " yields ", text)
    text = re.sub(r"\\degree|\^\\circ", " degrees ", text)
    text = re.sub(r"\\sum", " sum of ", text)
    text = re.sub(r"\\int", " integral of ", text)
    text = re.sub(r"\\infty", " infinity ", text)

    # ASCII inequalities and explicit multiplication inside formulas
    text = text.replace("<=", " is less than or equal to ")
    text = text.replace(">=", " is greater than or equal to ")
    text = text.replace("!=", " is not equal to ")
    text = re.sub(r"\s*\*\s*", " times ", text)

    # Basic arithmetic and relation operators
    text = re.sub(r"\s*\+\s*", " plus ", text)
    text = re.sub(r"\s*-\s*", " minus ", text)
    text = re.sub(r"\s*=\s*", " equals ", text)

    # Remove LaTeX formatting wrappers: \text{...}, \mathbf{...}, \mathit{...}, \left, \right
    text = re.sub(r"\\(text|mathbf|mathit|mathrm|ce)\{([^{}]+)\}", r"\2", text)
    text = re.sub(r"\\(left|right|big|Big|cdot)", " ", text)

    # Clean remaining backslashes
    text = re.sub(r"\\[a-zA-Z]+", " ", text)

    # Clean curly braces
    text = text.replace("{", " ").replace("}", " ")

    # Clean multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text_for_speech(text: str) -> str:
    """
    Transform full markdown/educational text into natural, spoken-friendly text for Gnani Timbre TTS:
    1. Extracts and phonetically converts display ($$...$$) and inline ($...$) LaTeX formulas.
    2. Strips Markdown formatting (###, **, *, >, `, tables).
    3. Preserves Telugu and English speech.
    """
    if not text:
        return ""

    cleaned = text

    # 0. Strip code fences (including JSON payload blocks) and raw JSON objects before math/markdown passes
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*\n?.*?```", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\{\s*\"[A-Za-z0-9_]+\"\s*:\s*.*?\}", " ", cleaned, flags=re.DOTALL)

    # 0b. Convert Markdown links [label](https://...) -> label and strip raw URLs / HTML tags
    cleaned = re.sub(r"\[([^\]]+)\]\((?:https?://|/)[^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^>]*)?>", " ", cleaned)

    # 1. Convert Display Equations: $$ ... $$ and \[ ... \]
    def replace_display_equation(match):
        formula = match.group(1)
        spoken = clean_latex_math_for_speech(formula)
        if not spoken:
            return ""
        prefix = match.string[: match.start()].rstrip()
        suffix = match.string[match.end() :].lstrip()
        need_leading_sep = bool(prefix) and not prefix.endswith((".", "!", "?", "।", ":", ";"))
        need_trailing_sep = bool(suffix) and not suffix.startswith((".", "!", "?", "।", ",", ";", ":"))
        leading = " . " if need_leading_sep else ""
        trailing = " . " if need_trailing_sep else (" " if suffix else "")
        return f"{leading}{spoken}{trailing}"

    cleaned = re.sub(r"\$\$(.*?)\$\$", replace_display_equation, cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\\\[(.*?)\\\]", replace_display_equation, cleaned, flags=re.DOTALL)

    # 2. Convert Inline Math: $ ... $ and \( ... \)
    def replace_inline_math(match):
        formula = match.group(1)
        spoken = clean_latex_math_for_speech(formula)
        return f" {spoken} " if spoken else ""

    cleaned = re.sub(r"\$([^\$\n]+)\$", replace_inline_math, cleaned)
    cleaned = re.sub(r"\\\((.*?)\\\)", replace_inline_math, cleaned)

    # 3. Strip Markdown headers: ### Heading -> Heading
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)

    # 4. Strip Markdown bold/italic: **text** -> text, *text* -> text
    cleaned = re.sub(r"\*\*([^\*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^\*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)

    # 5. Strip blockquotes, bullet points, numbered lists
    cleaned = re.sub(r"^[>\-\*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\d+[\.\)]\s+", "", cleaned, flags=re.MULTILINE)

    # 6. Strip Markdown tables (| ... |)
    lines = cleaned.split("\n")
    non_table_lines = [line for line in lines if not (line.strip().startswith("|") and line.strip().endswith("|"))]
    cleaned = "\n".join(non_table_lines)

    # 7. Strip code fences (``` ... ```)
    cleaned = re.sub(r"```[a-zA-Z]*\n?.*?```", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)

    # 8. Clean up extra whitespace, newlines, and boundary punctuation artifacts (DEF-05)
    cleaned = re.sub(r"\n+", " . ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"([.!?।:;])\s*\.\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"\s+([.!?,;:।])(?!\d)", r"\1", cleaned)
    cleaned = re.sub(r"^(?:\s*[.,;:]+\s*)+", "", cleaned)

    # 9. Clean bare LaTeX wrappers and normalize chemical formulas & units in text
    cleaned = cleaned.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    cleaned = re.sub(r"\\(text|mathbf|mathit|mathrm|ce)\{([^{}]+)\}", r"\2", cleaned)
    def _sub_repl_text(m):
        base = m.group(1)
        sub = m.group(2) or m.group(3)
        return f"{base} {sub} "

    cleaned = re.sub(r"([a-zA-Z])\s*_\s*(?:\{([^{}]+)\}|([a-zA-Z0-9]))", _sub_repl_text, cleaned)
    cleaned = re.sub(r"([A-Z][a-z]?)([2-9])(?=[A-Z]|\b)", r"\1 \2 ", cleaned)
    cleaned = re.sub(r"(\b\d+(?:\.\d+)?)\s*N\b", r"\1 Newtons", cleaned)
    cleaned = re.sub(r"(\b\d+(?:\.\d+)?)\s*kg\b", r"\1 kilograms", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"^(?:\s*[.,;:]+\s*)+", "", cleaned)

    return cleaned.strip()


_TANGLISH_MARKERS_RE = re.compile(
    r"\b("
    r"mawa|cheppu|cheppandi|ardham|ento|enduku|ela|naku|naaku|meeru|nuvvu|"
    r"chala|ledhu|ledu|kaadu|kadu|avunu|konchem|bagundi|telugu\s+lo|malli"
    r")\b",
    re.IGNORECASE,
)


def detect_spoken_language_mode(
    text: Optional[str],
    preferred_language: Optional[str] = None,
) -> str:
    """
    Classify student/tutor text into spoken interaction mode:
    - 'te-IN' when Telugu Unicode script is present
    - 'tanglish' when romanized Telugu conversational markers appear
    - 'en-IN' otherwise (or preferred non-auto locale if script matches)
    """
    sample = (text or "").strip()
    if any("\u0C00" <= ch <= "\u0C7F" for ch in sample):
        return "te-IN"
    if sample and _TANGLISH_MARKERS_RE.search(sample):
        return "tanglish"
    if preferred_language and preferred_language not in {"indic-auto", "auto"}:
        pref_low = preferred_language.lower()
        if pref_low.startswith("te") and not sample:
            return "te-IN"
        if pref_low.startswith("te") and any(ord(c) > 127 for c in sample):
            return "te-IN"
    return "en-IN"


def resolve_tts_language_for_speech(
    speech_text: Optional[str],
    preferred_language: Optional[str] = None,
) -> str:
    """
    Resolve TTS synthesis locale matching the actual script of `speech_text`:
    Gnani Timbre requires 'te-IN' for Telugu script and 'en-IN' for English/Tanglish Latin text.
    """
    sample = speech_text or ""
    if any("\u0C00" <= ch <= "\u0C7F" for ch in sample):
        return "te-IN"
    if sample.strip():
        return "en-IN"
    if preferred_language and preferred_language.lower().startswith("te"):
        return "te-IN"
    return "en-IN"


def truncate_speech_text_safely(speech_text: str, max_chars: int = MAX_TTS_SPEECH_CHARS) -> str:
    """
    Ensure speech_text sent to Gnani Timbre TTS does not exceed provider payload limits
    while preserving complete conceptual explanation and clean sentence boundaries.
    """
    if not speech_text or len(speech_text) <= max_chars:
        return speech_text

    # Split into sentences or clauses around punctuation (. ! ? or Telugu poorna virama)
    sentences = re.split(r"(?<=[.!?।])\s+", speech_text)
    selected: list[str] = []
    current_len = 0

    for s in sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
        add_len = len(s_clean) + (1 if selected else 0)
        if current_len + add_len <= max_chars:
            selected.append(s_clean)
            current_len += add_len
        else:
            break

    if not selected:
        # Fallback to word-boundary truncation
        truncated = speech_text[:max_chars].rsplit(" ", 1)[0]
        return truncated + "."

    concise = " ".join(selected).strip()
    return concise


def clean_section_title(raw_title: str) -> str:
    """Clean markdown header syntax and formatting from a section title."""
    if not raw_title:
        return "Lesson Section"
    t = raw_title.strip()
    t = re.sub(r"^#{1,6}\s*", "", t)
    t = re.sub(r"\*\*([^\*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^\*]+)\*", r"\1", t)
    t = re.sub(r"^>\s*", "", t)
    t = t.strip()
    return t or "Lesson Section"


def split_markdown_into_speech_sections(
    markdown_text: str,
    max_chunk_chars: int = 500,
) -> list[dict[str, str]]:
    """
    Convert full educational explanation Markdown into ordered, natural-speech sections
    respecting Gnani Timbre TTS provider payload boundaries (<= max_chunk_chars).

    Preserves all essential pedagogical sections:
    - Learning objective
    - Introduction and analogy
    - Core concept
    - Formula explanation
    - Mathematical derivation
    - Variable meanings and units
    - Worked numerical example
    - Real-life application
    - Common misconceptions
    - Recap and knowledge check

    Never cuts off in the middle of sentences or mathematical statements.
    Returns: List of {"title": str, "speech_text": str}
    """
    if not markdown_text or not markdown_text.strip():
        return []

    lines = markdown_text.strip().split("\n")
    raw_sections: list[tuple[str, list[str]]] = []
    current_title = "🎯 పరిచయం (Introduction & Objective)"
    current_lines: list[str] = []

    for line in lines:
        header_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if header_match:
            if current_lines:
                raw_sections.append((current_title, current_lines))
                current_lines = []
            current_title = clean_section_title(header_match.group(2))
        else:
            current_lines.append(line)

    if current_lines:
        raw_sections.append((current_title, current_lines))

    # If no headers were found at all, split on double newlines (paragraphs)
    if len(raw_sections) == 1 and not any(re.match(r"^#{1,6}\s+", l.strip()) for l in lines):
        raw_paragraphs = [p.strip() for p in markdown_text.strip().split("\n\n") if p.strip()]
        if len(raw_paragraphs) > 1:
            raw_sections = [
                (f"భాగం {idx + 1} (Section {idx + 1})", [p])
                for idx, p in enumerate(raw_paragraphs)
            ]

    # Process each raw section: clean to speech and subdivide if > max_chunk_chars
    final_sections: list[dict[str, str]] = []

    for title, sec_lines in raw_sections:
        sec_text = "\n".join(sec_lines).strip()
        if not sec_text:
            continue

        clean_speech = clean_text_for_speech(sec_text)
        if not clean_speech:
            continue

        # If clean speech fits within max_chunk_chars, keep as single section
        if len(clean_speech) <= max_chunk_chars:
            final_sections.append({
                "title": title,
                "speech_text": clean_speech,
            })
        else:
            # Subdivide along sentence boundaries (. ! ? ।)
            sentences = re.split(r"(?<=[.!?।])\s+", clean_speech)
            chunks: list[str] = []
            current_chunk: list[str] = []
            current_len = 0

            for sent in sentences:
                s = sent.strip()
                if not s:
                    continue
                add_len = len(s) + (1 if current_chunk else 0)
                if current_chunk and (current_len + add_len > max_chunk_chars):
                    chunks.append(" ".join(current_chunk).strip())
                    current_chunk = [s]
                    current_len = len(s)
                else:
                    current_chunk.append(s)
                    current_len += add_len

            if current_chunk:
                chunks.append(" ".join(current_chunk).strip())

            # Fallback if any single chunk is still > max_chunk_chars
            normalized_chunks: list[str] = []
            for ch in chunks:
                if len(ch) <= max_chunk_chars:
                    normalized_chunks.append(ch)
                else:
                    words = ch.split(" ")
                    w_chunk: list[str] = []
                    w_len = 0
                    for w in words:
                        if w_chunk and (w_len + len(w) + 1 > max_chunk_chars):
                            normalized_chunks.append(" ".join(w_chunk))
                            w_chunk = [w]
                            w_len = len(w)
                        else:
                            w_chunk.append(w)
                            w_len += len(w) + (1 if w_chunk else 0)
                    if w_chunk:
                        normalized_chunks.append(" ".join(w_chunk))

            if len(normalized_chunks) == 1:
                final_sections.append({
                    "title": title,
                    "speech_text": normalized_chunks[0],
                })
            else:
                for p_idx, chunk_text in enumerate(normalized_chunks):
                    final_sections.append({
                        "title": f"{title} (Part {p_idx + 1})",
                        "speech_text": chunk_text,
                    })

    return final_sections
