"""
Lightweight, Privacy-Safe Per-Turn Telemetry for the Streaming Voice Pipeline.

Records monotonic timestamps (`time.monotonic()`) keyed strictly by `(turn_id, turn_gen_id)`
so concurrent or rapidly superseded turns never mix metrics. All duration metrics distinguish
measured numeric values (`float >= 0.0`) from unavailable metrics (`None`).

Privacy guarantees:
- NEVER stores raw audio bytes, user transcripts, LLM prompts, model outputs, stack traces,
  or student PII.
- Keeps transient per-turn timing records in bounded in-memory WebSocket session state,
  preserving `ConversationTurn.latency_breakdown_json` semantics.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable, Dict, Literal, Optional, Tuple


TurnOutcome = Literal["in_progress", "completed", "cancelled", "failed"]

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.:-]+")


def _sanitize_code(value: Optional[str], default: Optional[str] = None) -> Optional[str]:
    """Clamp short non-sensitive status/reason codes so arbitrary text cannot leak into telemetry."""
    if not value:
        return default
    cleaned = _SAFE_TOKEN_RE.sub("_", str(value).strip())[:64].strip("_")
    return cleaned or default


def _diff_ms(start: Optional[float], end: Optional[float]) -> Optional[float]:
    """Compute non-negative elapsed milliseconds when both monotonic timestamps exist."""
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start) * 1000.0), 2)


@dataclass
class StreamingTurnTelemetry:
    """Per-turn monotonic milestone timestamps and derived latency measurements."""

    turn_id: str
    turn_gen_id: Optional[int] = None
    is_llm_streamed: bool = False
    is_tts_streamed: bool = False
    outcome: TurnOutcome = "in_progress"
    error_code: Optional[str] = None
    cancel_reason: Optional[str] = None
    deltas_emitted: int = 0
    deltas_dropped: int = 0
    sentences_enqueued: int = 0
    tts_chunks_produced: int = 0
    audio_frames_sent: int = 0
    _clock: Callable[[], float] = field(default=time.monotonic, repr=False, compare=False)

    # 10+ pipeline monotonic timestamps (None == unavailable / stage not reached)
    voice_turn_accepted_at: Optional[float] = None
    stt_final_at: Optional[float] = None
    llm_started_at: Optional[float] = None
    first_llm_token_at: Optional[float] = None
    first_text_delta_sent_at: Optional[float] = None
    first_sentence_ready_at: Optional[float] = None
    llm_finished_at: Optional[float] = None
    tts_started_at: Optional[float] = None
    first_tts_chunk_at: Optional[float] = None
    first_audio_frame_sent_at: Optional[float] = None
    turn_finished_at: Optional[float] = None

    def mark_turn_accepted(self, ts: Optional[float] = None) -> None:
        if self.voice_turn_accepted_at is None:
            self.voice_turn_accepted_at = ts if ts is not None else self._clock()

    def mark_stt_final(self, ts: Optional[float] = None) -> None:
        if self.stt_final_at is None:
            self.stt_final_at = ts if ts is not None else self._clock()

    def mark_llm_started(self, *, is_streamed: bool = False, ts: Optional[float] = None) -> None:
        self.is_llm_streamed = bool(is_streamed)
        if self.llm_started_at is None:
            self.llm_started_at = ts if ts is not None else self._clock()

    def mark_first_llm_token(self, ts: Optional[float] = None) -> None:
        if self.first_llm_token_at is None:
            self.first_llm_token_at = ts if ts is not None else self._clock()

    def mark_text_delta_sent(self, ts: Optional[float] = None) -> None:
        self.deltas_emitted += 1
        if self.first_text_delta_sent_at is None:
            self.first_text_delta_sent_at = ts if ts is not None else self._clock()

    def mark_delta_dropped(self) -> None:
        self.deltas_dropped += 1

    def mark_sentence_ready(self, ts: Optional[float] = None) -> None:
        self.sentences_enqueued += 1
        if self.first_sentence_ready_at is None:
            self.first_sentence_ready_at = ts if ts is not None else self._clock()

    def mark_llm_finished(self, ts: Optional[float] = None) -> None:
        if self.llm_finished_at is None:
            self.llm_finished_at = ts if ts is not None else self._clock()

    def mark_tts_started(self, *, is_streamed: bool = True, ts: Optional[float] = None) -> None:
        self.is_tts_streamed = bool(is_streamed)
        if self.tts_started_at is None:
            self.tts_started_at = ts if ts is not None else self._clock()

    def mark_tts_chunk_produced(self, ts: Optional[float] = None) -> None:
        self.tts_chunks_produced += 1
        if self.first_tts_chunk_at is None:
            self.first_tts_chunk_at = ts if ts is not None else self._clock()

    def mark_audio_frame_sent(self, ts: Optional[float] = None) -> None:
        self.audio_frames_sent += 1
        if self.first_audio_frame_sent_at is None:
            self.first_audio_frame_sent_at = ts if ts is not None else self._clock()

    def mark_completed(self, ts: Optional[float] = None) -> None:
        if self.outcome == "in_progress":
            self.outcome = "completed"
            self.turn_finished_at = ts if ts is not None else self._clock()

    def mark_cancelled(self, reason: Optional[str] = None, ts: Optional[float] = None) -> None:
        if self.outcome == "in_progress":
            self.outcome = "cancelled"
            self.cancel_reason = _sanitize_code(reason, "cancelled")
            self.turn_finished_at = ts if ts is not None else self._clock()

    def mark_failed(self, error_code: Optional[str] = None, ts: Optional[float] = None) -> None:
        if self.outcome == "in_progress":
            self.outcome = "failed"
            self.error_code = _sanitize_code(error_code, "turn_error")
            self.turn_finished_at = ts if ts is not None else self._clock()

    def compute_metrics(self) -> Dict[str, Optional[float]]:
        """Return derived duration measurements in ms; unavailable endpoints stay None."""
        return {
            "stt_finalization_latency_ms": _diff_ms(self.voice_turn_accepted_at, self.stt_final_at),
            "llm_ttft_ms": _diff_ms(self.llm_started_at, self.first_llm_token_at),
            "llm_generation_duration_ms": _diff_ms(self.llm_started_at, self.llm_finished_at),
            "time_to_first_text_delta_ms": _diff_ms(
                self.voice_turn_accepted_at, self.first_text_delta_sent_at
            ),
            "time_to_first_audio_chunk_ms": _diff_ms(
                self.voice_turn_accepted_at, self.first_tts_chunk_at
            ),
            "time_to_first_audio_frame_ms": _diff_ms(
                self.voice_turn_accepted_at, self.first_audio_frame_sent_at
            ),
            "sentence_to_first_tts_chunk_ms": _diff_ms(
                self.first_sentence_ready_at, self.first_tts_chunk_at
            ),
            "sentence_to_audio_delay_ms": _diff_ms(
                self.first_sentence_ready_at, self.first_audio_frame_sent_at
            ),
            "total_voice_turn_duration_ms": _diff_ms(
                self.voice_turn_accepted_at, self.turn_finished_at
            ),
        }

    def to_summary_dict(self) -> Dict[str, Any]:
        """Privacy-safe structured dictionary containing only IDs, counts, outcome, and durations."""
        metrics = self.compute_metrics()
        return {
            "turn_id": self.turn_id,
            "turn_gen_id": self.turn_gen_id,
            "outcome": self.outcome,
            "error_code": self.error_code,
            "cancel_reason": self.cancel_reason,
            "is_llm_streamed": self.is_llm_streamed,
            "is_tts_streamed": self.is_tts_streamed,
            "counts": {
                "deltas_emitted": self.deltas_emitted,
                "deltas_dropped": self.deltas_dropped,
                "sentences_enqueued": self.sentences_enqueued,
                "tts_chunks_produced": self.tts_chunks_produced,
                "audio_frames_sent": self.audio_frames_sent,
            },
            "metrics_ms": metrics,
            "available_timestamps": {
                "voice_turn_accepted": self.voice_turn_accepted_at is not None,
                "stt_final": self.stt_final_at is not None,
                "llm_started": self.llm_started_at is not None,
                "first_llm_token": self.first_llm_token_at is not None,
                "first_text_delta_sent": self.first_text_delta_sent_at is not None,
                "first_sentence_ready": self.first_sentence_ready_at is not None,
                "llm_finished": self.llm_finished_at is not None,
                "tts_started": self.tts_started_at is not None,
                "first_tts_chunk": self.first_tts_chunk_at is not None,
                "first_audio_frame_sent": self.first_audio_frame_sent_at is not None,
                "turn_finished": self.turn_finished_at is not None,
            },
        }


class StreamingTelemetryStore:
    """
    Bounded in-memory per-session store isolating telemetry records strictly by
    `(turn_id, turn_gen_id)` so concurrent or sequential turns never mix metrics.
    """

    def __init__(
        self,
        max_entries: int = 100,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._clock = clock
        self._records: "OrderedDict[Tuple[str, Optional[int]], StreamingTurnTelemetry]" = OrderedDict()
        self._by_gen: Dict[int, StreamingTurnTelemetry] = {}

    def start_turn(
        self,
        turn_id: str,
        turn_gen_id: Optional[int] = None,
    ) -> StreamingTurnTelemetry:
        key = (turn_id, turn_gen_id)
        record = self._records.get(key)
        if record is None:
            record = StreamingTurnTelemetry(
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                _clock=self._clock,
            )
            self._records[key] = record
            if turn_gen_id is not None:
                self._by_gen[turn_gen_id] = record
            while len(self._records) > self._max_entries:
                _, evicted = self._records.popitem(last=False)
                if evicted.turn_gen_id is not None and self._by_gen.get(evicted.turn_gen_id) is evicted:
                    self._by_gen.pop(evicted.turn_gen_id, None)
        else:
            self._records.move_to_end(key)
        record.mark_turn_accepted()
        return record

    def get(
        self,
        turn_id: str,
        turn_gen_id: Optional[int] = None,
    ) -> Optional[StreamingTurnTelemetry]:
        return self._records.get((turn_id, turn_gen_id))

    def get_by_gen(self, turn_gen_id: Optional[int]) -> Optional[StreamingTurnTelemetry]:
        if turn_gen_id is None:
            return None
        return self._by_gen.get(turn_gen_id)

    def __len__(self) -> int:
        return len(self._records)
