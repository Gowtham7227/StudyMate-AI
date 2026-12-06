"""
Incremental Markdown/LaTeX-Aware Sentence Accumulator & Typed Teaching Stream Sink.
Buffers streaming LLM token deltas, preserves exact raw Markdown verbatim, and
emits complete, speech-cleaned sentence segments once delimiters and abbreviations
have stabilized.
"""

import asyncio
import re
from typing import Any, List, Optional, Protocol, Tuple, runtime_checkable
from pydantic import BaseModel

from backend.app.services.speech_cleaner import clean_text_for_speech
from backend.app.services.tts_service import split_sentences_for_speech

DEFAULT_MIN_SPEECH_CHARS = 15
DEFAULT_MAX_PAREN_HOLD_CHARS = 240

_ABBREVIATION_RE = re.compile(
    r"\b(?:e\.g|i\.e|eq|fig|dr|mr|mrs|prof|vs|approx|etc|no|st)\.$",
    re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"(?:^|[\s(])[A-Za-z]\.$")
_ORDERED_LIST_NUM_RE = re.compile(r"^\s*\d+\.$")
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+\S")
_SENTENCE_END_CHARS = frozenset({".", "?", "!", "।", "॥"})


class TeachingStreamDeltaEvent(BaseModel):
    """Incremental text delta emitted by TeachingAgent during streaming."""

    delta_text: str
    sequence_index: int = 0


class TeachingSentenceReadyEvent(BaseModel):
    """Completed, speech-cleaned segment ready for downstream streaming TTS."""

    speech_text: str
    raw_text: str = ""
    sentence_index: int = 0
    is_eval_prefix: bool = False
    is_final: bool = False


class TeachingStreamErrorEvent(BaseModel):
    """Non-success notification emitted to stream sink on mid-stream failure."""

    error_code: str = "TEACHING_STREAM_ERROR"
    message: str
    partial_text_len: int = 0


@runtime_checkable
class TutorStreamSink(Protocol):
    """Typed sink interface passed via RunnableConfig['configurable']['stream_sink']."""

    async def on_text_delta(self, event: TeachingStreamDeltaEvent) -> None:
        """Handle an incremental raw Markdown token delta."""
        ...

    async def on_sentence_ready(self, event: TeachingSentenceReadyEvent) -> None:
        """Handle a complete speech-ready sentence segment."""
        ...


class QueueTutorStreamSink:
    """
    Lightweight reference TutorStreamSink bridging emitted deltas and speech
    sentences onto asyncio queues for consumer tasks and tests.
    """

    def __init__(
        self,
        text_delta_queue: Optional[asyncio.Queue] = None,
        sentence_queue: Optional[asyncio.Queue] = None,
    ):
        self.text_delta_queue = text_delta_queue
        self.sentence_queue = sentence_queue
        self.text_deltas: List[TeachingStreamDeltaEvent] = []
        self.sentences: List[TeachingSentenceReadyEvent] = []
        self.errors: List[TeachingStreamErrorEvent] = []

    async def on_text_delta(self, event: TeachingStreamDeltaEvent) -> None:
        self.text_deltas.append(event)
        if self.text_delta_queue is not None:
            await self.text_delta_queue.put(event)

    async def on_sentence_ready(self, event: TeachingSentenceReadyEvent) -> None:
        self.sentences.append(event)
        if self.sentence_queue is not None:
            await self.sentence_queue.put(event.speech_text)

    async def on_stream_error(self, event: TeachingStreamErrorEvent) -> None:
        self.errors.append(event)


def _is_escaped(text: str, idx: int) -> bool:
    """Return True if character at `idx` is preceded by an odd number of backslashes."""
    backslashes = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        backslashes += 1
        j -= 1
    return (backslashes % 2) == 1


def _sanitize_unclosed_delimiters_for_speech(text: str) -> str:
    """
    Strip unmatched trailing code fences or math delimiters on a speech-only copy
    during final flush so clean_text_for_speech() handles malformed LLM outputs safely.
    """
    sanitized = text

    # Remove unclosed trailing triple-backtick fence if odd count
    fence_positions = [
        m.start()
        for m in re.finditer(r"```", sanitized)
        if not _is_escaped(sanitized, m.start())
    ]
    if len(fence_positions) % 2 == 1:
        pos = fence_positions[-1]
        sanitized = sanitized[:pos] + " " + sanitized[pos + 3 :]

    # Neutralize unmatched display math delimiter ($$) if odd count
    display_positions = [
        m.start()
        for m in re.finditer(r"\$\$", sanitized)
        if not _is_escaped(sanitized, m.start())
    ]
    if len(display_positions) % 2 == 1:
        pos = display_positions[-1]
        sanitized = sanitized[:pos] + " " + sanitized[pos + 2 :]

    # Neutralize unmatched inline $ (excluding $$) if odd count
    inline_positions: List[int] = []
    i = 0
    n = len(sanitized)
    while i < n:
        if sanitized[i] == "$" and not _is_escaped(sanitized, i):
            if i + 1 < n and sanitized[i + 1] == "$":
                i += 2
                continue
            inline_positions.append(i)
        i += 1
    if len(inline_positions) % 2 == 1:
        pos = inline_positions[-1]
        sanitized = sanitized[:pos] + " " + sanitized[pos + 1 :]

    return sanitized


def _split_speech_respecting_brackets(
    text: str,
    max_hold_chars: int = DEFAULT_MAX_PAREN_HOLD_CHARS,
) -> List[str]:
    """
    Reuse `split_sentences_for_speech()` while temporarily shielding balanced
    parenthetical/bracketed clauses (including nested ones) up to `max_hold_chars`
    so interior punctuation like `(see Eq. 1! or [Fig. 2?])` is not split.
    """
    placeholders: List[str] = []
    out_chars: List[str] = []
    n = len(text)
    i = 0
    span_start = -1
    paren_depth = 0
    bracket_depth = 0

    while i < n:
        ch = text[i]
        total_depth = paren_depth + bracket_depth
        if total_depth == 0:
            if ch in ("(", "["):
                span_start = i
                if ch == "(":
                    paren_depth += 1
                else:
                    bracket_depth += 1
            else:
                out_chars.append(ch)
        else:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)

            if paren_depth == 0 and bracket_depth == 0:
                span_text = text[span_start : i + 1]
                if len(span_text) <= max_hold_chars:
                    token = f"__PAREN_BLOCK_{len(placeholders)}__"
                    placeholders.append(span_text)
                    out_chars.append(token)
                else:
                    out_chars.append(span_text)
                span_start = -1
        i += 1

    if span_start != -1:
        out_chars.append(text[span_start:])

    shielded = "".join(out_chars)
    parts = split_sentences_for_speech(shielded)
    if not placeholders:
        return parts

    restored: List[str] = []
    for p in parts:
        item = p
        for idx, orig in enumerate(placeholders):
            item = item.replace(f"__PAREN_BLOCK_{idx}__", orig)
        restored.append(item)
    return restored


class StreamingSentenceAccumulator:
    """
    Accumulates incremental LLM text deltas while preserving raw Markdown verbatim
    and emitting speech-cleaned complete sentences as structural boundaries settle.
    """

    def __init__(
        self,
        min_sentence_chars: int = DEFAULT_MIN_SPEECH_CHARS,
        max_paren_hold_chars: int = DEFAULT_MAX_PAREN_HOLD_CHARS,
    ):
        self.min_sentence_chars = max(1, min_sentence_chars)
        self.max_paren_hold_chars = max(40, max_paren_hold_chars)

        self._raw_parts: List[str] = []
        self._pending: str = ""
        self._short_carry_speech: str = ""
        self._short_carry_raw: str = ""
        self._emitted_segments: List[str] = []

    @property
    def raw_text(self) -> str:
        """Exact raw Markdown accumulated across all deltas so far."""
        return "".join(self._raw_parts)

    @property
    def emitted_segments(self) -> List[str]:
        """Ordered list of emitted clean speech segments."""
        return list(self._emitted_segments)

    def _scan_safe_break(self, text: str) -> Optional[int]:
        """
        Scan `text` and return the highest safe character index up to which content
        has reached a complete sentence/paragraph/heading boundary with balanced
        LaTeX, code fences, Markdown tables, parentheses, and abbreviations.
        """
        n = len(text)
        if n == 0:
            return None

        in_code_fence = False
        in_display_math = False
        in_inline_math = False
        in_table = False
        at_line_start = True
        line_start = 0
        paren_depth = 0
        bracket_depth = 0
        open_span_chars = 0
        last_safe_break: Optional[int] = None

        i = 0
        while i < n:
            ch = text[i]

            if paren_depth > 0 or bracket_depth > 0:
                open_span_chars += 1
            else:
                open_span_chars = 0

            # 1. Fenced code block protection (``` ... ```)
            if in_code_fence:
                if text.startswith("```", i) and not _is_escaped(text, i):
                    in_code_fence = False
                    i += 3
                    at_line_start = False
                    continue
                if ch == "\n":
                    at_line_start = True
                    line_start = i + 1
                else:
                    at_line_start = False
                i += 1
                continue

            if text.startswith("```", i) and not _is_escaped(text, i):
                in_code_fence = True
                i += 3
                at_line_start = False
                continue

            # 2. Display math protection ($$ ... $$), including multi-line display math
            if in_display_math:
                if text.startswith("$$", i) and not _is_escaped(text, i):
                    in_display_math = False
                    i += 2
                    at_line_start = False
                    continue
                if ch == "\n":
                    at_line_start = True
                    line_start = i + 1
                else:
                    at_line_start = False
                i += 1
                continue

            if not in_inline_math and text.startswith("$$", i) and not _is_escaped(text, i):
                in_display_math = True
                i += 2
                at_line_start = False
                continue

            # 3. Inline math protection ($ ... $)
            if in_inline_math:
                if ch == "$" and not _is_escaped(text, i):
                    in_inline_math = False
                    i += 1
                    at_line_start = False
                    continue
                if ch == "\n":
                    if i + 1 < n and text[i + 1] == "\n":
                        # Unclosed inline $ cannot span a blank paragraph break
                        in_inline_math = False
                    at_line_start = True
                    line_start = i + 1
                    i += 1
                    continue
                at_line_start = False
                i += 1
                continue

            if ch == "$" and not _is_escaped(text, i):
                in_inline_math = True
                i += 1
                at_line_start = False
                continue

            # 4. Line-start Markdown table detection (buffer tables until blank/non-table line)
            if at_line_start:
                k = i
                while k < n and text[k] in (" ", "\t"):
                    k += 1
                if k < n:
                    if text[k] == "|":
                        in_table = True
                    elif text[k] == "\n":
                        if in_table:
                            in_table = False
                            if paren_depth == 0 and bracket_depth == 0:
                                last_safe_break = max(last_safe_break or 0, k + 1)
                    else:
                        if in_table:
                            in_table = False
                            if paren_depth == 0 and bracket_depth == 0:
                                last_safe_break = max(last_safe_break or 0, i)
                at_line_start = False

            # 5. Parentheses / square brackets depth tracking
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)

            span_clear = (
                (paren_depth == 0 and bracket_depth == 0)
                or open_span_chars > self.max_paren_hold_chars
            )

            # 6. Check structural boundaries when not inside any protected block
            if not in_table and span_clear:
                # 6a. Paragraph break (\n\n)
                if ch == "\n" and i + 1 < n and text[i + 1] == "\n":
                    j = i + 2
                    while j < n and text[j] == "\n":
                        j += 1
                    last_safe_break = max(last_safe_break or 0, j)
                    at_line_start = True
                    line_start = j
                    i = j
                    continue

                # 6b. Markdown heading line end (# Heading\n)
                if ch == "\n":
                    line_slice = text[line_start:i]
                    if _HEADING_LINE_RE.match(line_slice):
                        last_safe_break = max(last_safe_break or 0, i + 1)
                    at_line_start = True
                    line_start = i + 1
                    i += 1
                    continue

                # 6c. Sentence punctuation followed by whitespace
                if ch in _SENTENCE_END_CHARS and i + 1 < n and text[i + 1].isspace():
                    is_protected = False
                    if ch == ".":
                        line_prefix = text[line_start : i + 1]
                        if i > 0 and text[i - 1] == ".":
                            # Wait for trailing whitespace only after ellipsis completes; ok if next is space
                            is_protected = False
                        if _ORDERED_LIST_NUM_RE.match(line_prefix):
                            is_protected = True
                        elif _ABBREVIATION_RE.search(line_prefix):
                            is_protected = True
                        elif _INITIAL_RE.search(line_prefix):
                            is_protected = True
                    if not is_protected:
                        end_idx = i + 1
                        while end_idx < n and text[end_idx] in (" ", "\t"):
                            end_idx += 1
                        if end_idx < n and text[end_idx] == "\n":
                            at_line_start = True
                            line_start = end_idx + 1
                            end_idx += 1
                        last_safe_break = max(last_safe_break or 0, end_idx)
                        i = end_idx
                        continue

            if ch == "\n":
                at_line_start = True
                line_start = i + 1
            i += 1

        return last_safe_break

    def _emit_cleaned_segments(
        self, raw_slice: str, is_final: bool = False
    ) -> List[Tuple[str, str]]:
        """
        Convert a complete raw slice into zero or more (speech_text, raw_slice) pairs,
        reusing `clean_text_for_speech()` and `split_sentences_for_speech()` while
        honoring `min_sentence_chars`.
        """
        source_for_speech = (
            _sanitize_unclosed_delimiters_for_speech(raw_slice)
            if is_final
            else raw_slice
        )
        cleaned = clean_text_for_speech(source_for_speech)

        if not cleaned:
            if is_final and self._short_carry_speech:
                flushed = (self._short_carry_speech, (self._short_carry_raw + raw_slice).strip())
                self._short_carry_speech = ""
                self._short_carry_raw = ""
                self._emitted_segments.append(flushed[0])
                return [flushed]
            if self._short_carry_raw:
                self._short_carry_raw += raw_slice
            return []

        combined_speech = (
            f"{self._short_carry_speech} {cleaned}".strip()
            if self._short_carry_speech
            else cleaned
        )
        combined_raw = (
            f"{self._short_carry_raw}{raw_slice}"
            if self._short_carry_raw
            else raw_slice
        )

        # Reuse tts_service.split_sentences_for_speech while protecting balanced brackets
        sub_sentences = _split_speech_respecting_brackets(
            combined_speech, max_hold_chars=self.max_paren_hold_chars
        )
        emitted: List[Tuple[str, str]] = []

        if len(sub_sentences) <= 1:
            candidate = sub_sentences[0] if sub_sentences else combined_speech
            if not is_final and len(candidate) < self.min_sentence_chars:
                self._short_carry_speech = candidate
                self._short_carry_raw = combined_raw
                return []
            self._short_carry_speech = ""
            self._short_carry_raw = ""
            if candidate:
                self._emitted_segments.append(candidate)
                emitted.append((candidate, combined_raw))
            return emitted

        # Multiple sentences extracted from combined_speech
        self._short_carry_speech = ""
        self._short_carry_raw = ""
        for idx, sub in enumerate(sub_sentences):
            is_last = idx == (len(sub_sentences) - 1)
            if not is_final and is_last and len(sub) < self.min_sentence_chars:
                self._short_carry_speech = sub
                self._short_carry_raw = ""
                break
            self._emitted_segments.append(sub)
            emitted.append((sub, combined_raw if idx == 0 else ""))

        return emitted

    def add_delta(self, delta_text: str) -> List[str]:
        """
        Append an incremental text delta and return newly completed clean speech segments.
        Preserves exact raw Markdown in `self.raw_text`.
        """
        return [speech for speech, _ in self.add_delta_with_raw(delta_text)]

    def add_delta_with_raw(self, delta_text: str) -> List[Tuple[str, str]]:
        """
        Append an incremental text delta and return `(speech_text, raw_slice)` pairs
        for any newly completed speech segments.
        """
        if not delta_text:
            return []

        self._raw_parts.append(delta_text)
        self._pending += delta_text

        break_idx = self._scan_safe_break(self._pending)
        if break_idx is None or break_idx <= 0:
            return []

        ready_raw = self._pending[:break_idx]
        self._pending = self._pending[break_idx:]
        return self._emit_cleaned_segments(ready_raw, is_final=False)

    def flush(self) -> List[str]:
        """Flush any buffered text or carried fragment cleanly at stream completion."""
        return [speech for speech, _ in self.flush_with_raw()]

    def flush_with_raw(self) -> List[Tuple[str, str]]:
        """Flush all remaining buffered content at stream completion with raw slices."""
        tail = self._pending
        self._pending = ""
        if not tail and not self._short_carry_speech:
            return []
        return self._emit_cleaned_segments(tail, is_final=True)
