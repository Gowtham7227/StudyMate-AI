"""
Deterministic Voice Conversation State Machine & Session Registry (Phase L).

Maintains explicit, auditable conversational turn state per `(student_id, session_id)`
voice session:
- idle
- listening
- processing
- thinking
- speaking
- interrupted
- waiting_for_response
- evaluating_response
- recovering

Design guarantees:
- Prevents duplicate turn processing for already-active or completed turn IDs.
- Rejects stale audio frames and out-of-order turn completions via monotonic turn generation.
- Supports safe recovery transitions without inventing student state or leaking transcripts/PII.
- Enforces strict `(student_id, session_id)` key isolation in the live registry.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple


class VoiceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    WAITING_FOR_RESPONSE = "waiting_for_response"
    EVALUATING_RESPONSE = "evaluating_response"
    RECOVERING = "recovering"


ALLOWED_VOICE_TRANSITIONS: Dict[VoiceState, FrozenSet[VoiceState]] = {
    VoiceState.IDLE: frozenset({
        VoiceState.IDLE,
        VoiceState.LISTENING,
        VoiceState.THINKING,
        VoiceState.EVALUATING_RESPONSE,
        VoiceState.SPEAKING,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.RECOVERING,
    }),
    VoiceState.LISTENING: frozenset({
        VoiceState.LISTENING,
        VoiceState.PROCESSING,
        VoiceState.THINKING,
        VoiceState.EVALUATING_RESPONSE,
        VoiceState.INTERRUPTED,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.IDLE,
        VoiceState.RECOVERING,
    }),
    VoiceState.PROCESSING: frozenset({
        VoiceState.THINKING,
        VoiceState.EVALUATING_RESPONSE,
        VoiceState.INTERRUPTED,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.IDLE,
        VoiceState.LISTENING,
        VoiceState.RECOVERING,
    }),
    VoiceState.THINKING: frozenset({
        VoiceState.THINKING,
        VoiceState.SPEAKING,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.IDLE,
        VoiceState.INTERRUPTED,
        VoiceState.LISTENING,
        VoiceState.RECOVERING,
    }),
    VoiceState.EVALUATING_RESPONSE: frozenset({
        VoiceState.EVALUATING_RESPONSE,
        VoiceState.THINKING,
        VoiceState.SPEAKING,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.IDLE,
        VoiceState.INTERRUPTED,
        VoiceState.LISTENING,
        VoiceState.RECOVERING,
    }),
    VoiceState.SPEAKING: frozenset({
        VoiceState.SPEAKING,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.IDLE,
        VoiceState.INTERRUPTED,
        VoiceState.LISTENING,
        VoiceState.RECOVERING,
    }),
    VoiceState.INTERRUPTED: frozenset({
        VoiceState.IDLE,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.LISTENING,
        VoiceState.THINKING,
        VoiceState.EVALUATING_RESPONSE,
        VoiceState.SPEAKING,
        VoiceState.RECOVERING,
    }),
    VoiceState.WAITING_FOR_RESPONSE: frozenset({
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.LISTENING,
        VoiceState.THINKING,
        VoiceState.EVALUATING_RESPONSE,
        VoiceState.IDLE,
        VoiceState.INTERRUPTED,
        VoiceState.RECOVERING,
    }),
    VoiceState.RECOVERING: frozenset({
        VoiceState.RECOVERING,
        VoiceState.IDLE,
        VoiceState.WAITING_FOR_RESPONSE,
        VoiceState.LISTENING,
        VoiceState.INTERRUPTED,
    }),
}


@dataclass(frozen=True)
class TransitionResult:
    accepted: bool
    state: VoiceState
    previous_state: VoiceState
    reason: Optional[str] = None
    turn_id: Optional[str] = None
    turn_gen_id: Optional[int] = None


class VoiceConversationStateMachine:
    """
    Deterministic per-session conversational FSM guarding turn lifecycle,
    duplicate turn rejection, stale audio drops, interruption, and recovery.
    """

    def __init__(
        self,
        *,
        student_id: str,
        session_id: str,
        initial_awaits_response: bool = False,
        preferred_language: str = "en-IN",
        max_remembered_turns: int = 128,
    ) -> None:
        self.student_id = student_id
        self.session_id = session_id
        self.state: VoiceState = (
            VoiceState.WAITING_FOR_RESPONSE
            if initial_awaits_response
            else VoiceState.IDLE
        )
        self.awaits_student_response: bool = bool(initial_awaits_response)
        self.preferred_language: str = preferred_language or "en-IN"
        self.active_turn_id: Optional[str] = None
        self.active_turn_gen_id: Optional[int] = None
        self.last_completed_turn_id: Optional[str] = None
        self.audio_input_closed: bool = False
        self.last_reason: Optional[str] = None
        self.last_error_code: Optional[str] = None
        self.recovery_attempts: int = 0
        self.updated_at: float = time.time()
        self._max_remembered_turns = max(16, int(max_remembered_turns))
        self._seen_turn_ids: "OrderedDict[str, int]" = OrderedDict()
        self._dispatched_stt_keys: "OrderedDict[Tuple[str, Optional[int]], float]" = OrderedDict()
        self._cancelled_turns: Set[str] = set()

    def _remember_turn(self, turn_id: str, gen_id: Optional[int]) -> None:
        self._seen_turn_ids[turn_id] = int(gen_id or 0)
        self._seen_turn_ids.move_to_end(turn_id)
        while len(self._seen_turn_ids) > self._max_remembered_turns:
            old_turn, _ = self._seen_turn_ids.popitem(last=False)
            self._cancelled_turns.discard(old_turn)

    def _transition(self, target: VoiceState, *, reason: Optional[str] = None) -> TransitionResult:
        prev = self.state
        if target not in ALLOWED_VOICE_TRANSITIONS.get(prev, frozenset()):
            return TransitionResult(
                accepted=False,
                state=prev,
                previous_state=prev,
                reason=f"invalid_transition:{prev.value}->{target.value}",
                turn_id=self.active_turn_id,
                turn_gen_id=self.active_turn_gen_id,
            )
        self.state = target
        self.last_reason = reason
        self.updated_at = time.time()
        return TransitionResult(
            accepted=True,
            state=target,
            previous_state=prev,
            reason=reason,
            turn_id=self.active_turn_id,
            turn_gen_id=self.active_turn_gen_id,
        )

    def is_duplicate_turn(self, turn_id: Optional[str]) -> bool:
        if not turn_id:
            return False
        if turn_id == self.active_turn_id:
            return True
        return turn_id in self._seen_turn_ids

    def start_turn(
        self,
        *,
        turn_id: str,
        turn_gen_id: int,
        text_only: bool = False,
        language: Optional[str] = None,
    ) -> TransitionResult:
        """
        Accept a new voice or text turn unless `turn_id` is a duplicate.
        Supersedes any previous incomplete turn deterministically.
        """
        prev = self.state
        if self.is_duplicate_turn(turn_id):
            return TransitionResult(
                accepted=False,
                state=prev,
                previous_state=prev,
                reason="duplicate_turn",
                turn_id=self.active_turn_id,
                turn_gen_id=self.active_turn_gen_id,
            )

        if self.active_turn_id and self.active_turn_id != turn_id:
            self._cancelled_turns.add(self.active_turn_id)

        self.active_turn_id = turn_id
        self.active_turn_gen_id = turn_gen_id
        self.audio_input_closed = bool(text_only)
        self.last_error_code = None
        if language and language != "indic-auto":
            self.preferred_language = language
        self._remember_turn(turn_id, turn_gen_id)

        target = (
            VoiceState.EVALUATING_RESPONSE
            if (text_only and self.awaits_student_response)
            else (VoiceState.THINKING if text_only else VoiceState.LISTENING)
        )
        return self._transition(target, reason="start_turn")

    def can_accept_audio(self, frame_turn_gen_id: Optional[int]) -> Tuple[bool, Optional[str]]:
        """Verify inbound audio frame belongs to active listening turn and generation."""
        if not self.active_turn_id:
            return False, "no_active_turn"
        if self.audio_input_closed or self.state != VoiceState.LISTENING:
            return False, "turn_audio_closed"
        if (
            frame_turn_gen_id is not None
            and self.active_turn_gen_id is not None
            and frame_turn_gen_id < self.active_turn_gen_id
        ):
            return False, "stale_turn_generation"
        return True, None

    def end_listening(self, turn_id: str) -> TransitionResult:
        """Close audio input for active turn and advance cleanly to `processing`."""
        prev = self.state
        if not self.active_turn_id or turn_id != self.active_turn_id:
            return TransitionResult(
                accepted=False,
                state=prev,
                previous_state=prev,
                reason="stale_end_turn",
                turn_id=self.active_turn_id,
                turn_gen_id=self.active_turn_gen_id,
            )
        if self.audio_input_closed:
            return TransitionResult(
                accepted=False,
                state=prev,
                previous_state=prev,
                reason="duplicate_end_turn",
                turn_id=self.active_turn_id,
                turn_gen_id=self.active_turn_gen_id,
            )
        self.audio_input_closed = True
        return self._transition(VoiceState.PROCESSING, reason="end_turn")

    def mark_stt_dispatched(self, turn_id: str, turn_gen_id: Optional[int]) -> bool:
        """Guard against duplicate cognitive turn launch from repeated STT completion events."""
        if not self.active_turn_id or turn_id != self.active_turn_id:
            return False
        if turn_gen_id is not None and self.active_turn_gen_id is not None and turn_gen_id != self.active_turn_gen_id:
            return False
        key = (turn_id, turn_gen_id)
        if key in self._dispatched_stt_keys:
            return False
        self._dispatched_stt_keys[key] = time.time()
        while len(self._dispatched_stt_keys) > self._max_remembered_turns:
            self._dispatched_stt_keys.popitem(last=False)
        self.audio_input_closed = True
        return True

    def begin_thinking(
        self,
        *,
        turn_id: str,
        turn_gen_id: Optional[int],
        is_evaluating: bool = False,
    ) -> TransitionResult:
        prev = self.state
        if turn_id != self.active_turn_id:
            return TransitionResult(accepted=False, state=prev, previous_state=prev, reason="stale_turn")
        if turn_gen_id is not None and self.active_turn_gen_id is not None and turn_gen_id != self.active_turn_gen_id:
            return TransitionResult(accepted=False, state=prev, previous_state=prev, reason="stale_turn_generation")
        target = (
            VoiceState.EVALUATING_RESPONSE
            if (is_evaluating or self.awaits_student_response)
            else VoiceState.THINKING
        )
        return self._transition(target, reason="cognitive_started")

    def begin_speaking(
        self,
        *,
        turn_id: str,
        turn_gen_id: Optional[int],
    ) -> TransitionResult:
        prev = self.state
        if turn_id != self.active_turn_id:
            return TransitionResult(accepted=False, state=prev, previous_state=prev, reason="stale_turn")
        if turn_gen_id is not None and self.active_turn_gen_id is not None and turn_gen_id != self.active_turn_gen_id:
            return TransitionResult(accepted=False, state=prev, previous_state=prev, reason="stale_turn_generation")
        if prev == VoiceState.SPEAKING:
            return TransitionResult(
                accepted=True,
                state=VoiceState.SPEAKING,
                previous_state=prev,
                reason="already_speaking",
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
            )
        return self._transition(VoiceState.SPEAKING, reason="tts_streaming")

    def finish_turn(
        self,
        *,
        turn_id: str,
        turn_gen_id: Optional[int],
        awaits_student_response: bool = False,
        language: Optional[str] = None,
    ) -> TransitionResult:
        prev = self.state
        if turn_id != self.active_turn_id:
            return TransitionResult(accepted=False, state=prev, previous_state=prev, reason="stale_turn")
        if turn_gen_id is not None and self.active_turn_gen_id is not None and turn_gen_id != self.active_turn_gen_id:
            return TransitionResult(accepted=False, state=prev, previous_state=prev, reason="stale_turn_generation")
        if language and language != "indic-auto":
            self.preferred_language = language
        self.awaits_student_response = bool(awaits_student_response)
        self.last_completed_turn_id = turn_id
        self.active_turn_id = None
        target = (
            VoiceState.WAITING_FOR_RESPONSE
            if awaits_student_response
            else VoiceState.IDLE
        )
        return self._transition(target, reason="turn_completed")

    def complete_empty_speech(self) -> TransitionResult:
        """Reset cleanly when STT ends with empty/silence transcript."""
        self.active_turn_id = None
        self.audio_input_closed = False
        target = (
            VoiceState.WAITING_FOR_RESPONSE
            if self.awaits_student_response
            else VoiceState.IDLE
        )
        return self._transition(target, reason="empty_speech")

    def interrupt(
        self,
        *,
        turn_id: Optional[str] = None,
        reason: str = "client_barge_in",
    ) -> TransitionResult:
        cancelled_turn = self.active_turn_id or turn_id
        if cancelled_turn:
            self._cancelled_turns.add(cancelled_turn)
        self.active_turn_id = None
        self.audio_input_closed = False
        return self._transition(VoiceState.INTERRUPTED, reason=reason)

    def enter_recovering(self, *, error_code: Optional[str] = None) -> TransitionResult:
        self.recovery_attempts += 1
        self.last_error_code = error_code
        self.active_turn_id = None
        self.audio_input_closed = False
        return self._transition(VoiceState.RECOVERING, reason=error_code or "recovering")

    def recover_ready(self, *, awaits_student_response: Optional[bool] = None) -> TransitionResult:
        if awaits_student_response is not None:
            self.awaits_student_response = bool(awaits_student_response)
        target = (
            VoiceState.WAITING_FOR_RESPONSE
            if self.awaits_student_response
            else VoiceState.IDLE
        )
        return self._transition(target, reason="recovered")

    def to_public_state(self) -> Dict[str, Any]:
        """Return strictly privacy-safe non-transcript session FSM snapshot."""
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "active_turn_id": self.active_turn_id,
            "active_turn_gen_id": self.active_turn_gen_id,
            "last_completed_turn_id": self.last_completed_turn_id,
            "awaits_student_response": self.awaits_student_response,
            "preferred_language": self.preferred_language,
            "recovery_attempts": self.recovery_attempts,
            "last_error_code": self.last_error_code,
            "updated_at": round(self.updated_at, 3),
        }


def determine_turn_awaits_response(result_state: Optional[Dict[str, Any]]) -> bool:
    """
    Determine whether the tutor's reply leaves an active prompt awaiting the
    student's response (quiz question, understanding check, or active clarification).
    """
    if not isinstance(result_state, dict):
        return False
    if isinstance(result_state.get("quiz_question"), dict) and result_state["quiz_question"]:
        return True
    wf = str(result_state.get("workflow") or "").upper()
    if wf in {
        "QUIZ_REQUEST",
        "EVALUATION_REMEDIATION_AND_QUIZ",
        "CONCEPT_REMEDIATION",
    }:
        return True
    if result_state.get("needs_clarification"):
        return True
    reply = (result_state.get("final_response") or "").strip()
    if reply.endswith("?") and len(reply) >= 12:
        return True
    return False


class LiveVoiceStateRegistry:
    """Thread-safe bounded registry of live session FSM snapshots keyed by `(student_id, session_id)`."""

    def __init__(self, max_entries: int = 500) -> None:
        self._max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._states: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()

    def update(self, fsm: VoiceConversationStateMachine) -> None:
        key = (fsm.student_id, fsm.session_id)
        snapshot = fsm.to_public_state()
        with self._lock:
            self._states[key] = snapshot
            self._states.move_to_end(key)
            while len(self._states) > self._max_entries:
                self._states.popitem(last=False)

    def get(self, student_id: str, session_id: str) -> Optional[Dict[str, Any]]:
        key = (student_id, session_id)
        with self._lock:
            snap = self._states.get(key)
            return dict(snap) if snap is not None else None

    def remove(self, student_id: str, session_id: str) -> None:
        with self._lock:
            self._states.pop((student_id, session_id), None)


live_voice_state_registry = LiveVoiceStateRegistry()
