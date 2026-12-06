import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.agents.state import WorkflowType
from backend.app.agents.teacher import TeachingAgent
from backend.app.services.llm_service import (
    LLMResponse,
    LLMService,
    MockStreamingLLMAdapter,
    TokenUsage,
)
from backend.app.services.streaming_sentence_accumulator import (
    QueueTutorStreamSink,
    TeachingSentenceReadyEvent,
    TeachingStreamDeltaEvent,
)


def _base_teacher_state(**overrides):
    state = {
        "user_message": "Explain Newton's second law",
        "workflow": WorkflowType.DIRECT_TEACHING.value,
        "active_topic_name": "Laws of Motion",
        "verified_formulas_json": "F = m * a",
        "student_context": {
            "education_level": "school",
            "grade_or_year": 9,
            "preferred_language": "en-IN",
        },
        "hop_count": 1,
        "llm_call_count": 0,
        "max_llm_budget": 1,
        "agent_execution_history": [],
    }
    state.update(overrides)
    return state


@pytest.mark.asyncio
async def test_teacher_streaming_emits_ordered_deltas_and_sentences():
    chunks = [
        "### Newton's Second Law\n",
        "Force is proportional to mass and acceleration. ",
        "The standard equation is $F = m \\cdot a$. ",
        "Here $m$ is measured in kilograms.",
    ]
    adapter = MockStreamingLLMAdapter(chunks=chunks, chunk_delay_seconds=0.002)
    agent = TeachingAgent(llm_service=adapter)

    delta_q: asyncio.Queue = asyncio.Queue()
    sent_q: asyncio.Queue = asyncio.Queue()
    sink = QueueTutorStreamSink(text_delta_queue=delta_q, sentence_queue=sent_q)

    res_state = await agent.execute(
        _base_teacher_state(),
        config={"configurable": {"stream_sink": sink}},
    )

    assert adapter.stream_calls == 1
    assert adapter.generate_calls == 0
    assert [d.delta_text for d in sink.text_deltas] == chunks
    assert [d.sequence_index for d in sink.text_deltas] == [0, 1, 2, 3]
    assert [s.sentence_index for s in sink.sentences] == list(range(len(sink.sentences)))
    assert len(sink.sentences) >= 2
    assert sink.sentences[-1].is_final is True
    assert all(not s.is_eval_prefix for s in sink.sentences)

    # Raw markdown and structured content populated accurately
    expected_raw = "".join(chunks)
    assert res_state["final_response"] == expected_raw
    assert res_state["explanation"] == expected_raw
    assert res_state["visual_content"] == expected_raw
    assert res_state["structured_content"]["title"] == "Laws of Motion"
    assert len(res_state["structured_content"]["blocks"]) >= 2


@pytest.mark.asyncio
async def test_teacher_batch_and_streaming_produce_identical_structured_content():
    chunks = [
        "## Gravity Basics\n",
        "Near Earth's surface, $g = 9.8$ m/s^2. ",
        "Weight equals mass times gravitational acceleration: $$W = m \\cdot g$$",
    ]
    batch_adapter = MockStreamingLLMAdapter(chunks=chunks)
    stream_adapter = MockStreamingLLMAdapter(chunks=chunks)

    batch_state = await TeachingAgent(llm_service=batch_adapter).execute(_base_teacher_state())
    sink = QueueTutorStreamSink()
    stream_state = await TeachingAgent(llm_service=stream_adapter).execute(
        _base_teacher_state(),
        config={"configurable": {"stream_sink": sink}},
    )

    assert batch_adapter.generate_calls == 1
    assert stream_adapter.stream_calls == 1
    assert stream_state["final_response"] == batch_state["final_response"]
    assert stream_state["explanation"] == batch_state["explanation"]
    assert stream_state["visual_content"] == batch_state["visual_content"]
    assert stream_state["structured_content"] == batch_state["structured_content"]
    assert stream_state["speech_text"] == batch_state["speech_text"]


@pytest.mark.asyncio
async def test_teacher_falls_back_to_batch_without_sink_or_streaming_capability():
    class _BatchOnlyLLM(LLMService):
        def __init__(self):
            self.calls = 0

        async def generate(
            self,
            prompt,
            system_instruction=None,
            temperature=0.7,
            json_schema=None,
            timeout=45.0,
        ) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content="Batch response text.",
                model="batch-only",
                usage=TokenUsage(total_tokens=10),
                latency_ms=1.0,
            )

    # 1. No stream_sink supplied -> uses batch generate() even with streaming-capable adapter
    streaming_adapter = MockStreamingLLMAdapter(chunks=["Should use batch."])
    res_no_sink = await TeachingAgent(llm_service=streaming_adapter).execute(
        _base_teacher_state(),
        config=None,
    )
    assert streaming_adapter.generate_calls == 1
    assert streaming_adapter.stream_calls == 0
    assert res_no_sink["final_response"] == "Should use batch."

    # 2. Stream sink provided, but LLM adapter does not support streaming
    batch_only = _BatchOnlyLLM()
    sink = QueueTutorStreamSink()
    res_batch_only = await TeachingAgent(llm_service=batch_only).execute(
        _base_teacher_state(),
        config={"configurable": {"stream_sink": sink}},
    )
    assert batch_only.calls == 1
    assert sink.text_deltas == []
    assert sink.sentences == []
    assert res_batch_only["final_response"] == "Batch response text."

    # 3. MagicMock safety (MOCK_AI_SERVICES=1 shape): must reject false streaming truthiness
    magic_llm = MagicMock()
    magic_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="MagicMock batch safe.",
            model="mock",
            usage=TokenUsage(total_tokens=5),
            latency_ms=1.0,
        )
    )
    res_magic = await TeachingAgent(llm_service=magic_llm).execute(
        _base_teacher_state(),
        config={"configurable": {"stream_sink": sink}},
    )
    assert magic_llm.generate.call_count == 1
    assert res_magic["final_response"] == "MagicMock batch safe."


@pytest.mark.asyncio
async def test_teacher_streaming_remediation_emits_eval_feedback_once():
    chunks = [
        "Always multiply mass by acceleration: $$F = m \\cdot a$$. ",
        "Remember Force is measured in Newtons.",
    ]
    adapter = MockStreamingLLMAdapter(chunks=chunks)
    agent = TeachingAgent(llm_service=adapter)
    sink = QueueTutorStreamSink()

    eval_feedback_md = "### 🎯 Evaluation: ❌ Needs Practice\nCheck the formula carefully."
    state = _base_teacher_state(
        workflow=WorkflowType.EVALUATION_WITH_REMEDIATION.value,
        quiz_question={"question_text": "What is the formula for Force?"},
        student_answer="F = m / a",
        evaluation_result={
            "is_correct": False,
            "score": 0.2,
            "misconception": "Divided instead of multiplying",
            "feedback": "Check the formula carefully.",
            "speech_text": "Check the formula carefully.",
        },
        final_response=eval_feedback_md,
    )

    res_state = await agent.execute(state, config={"configurable": {"stream_sink": sink}})

    # First sentence is eval feedback prefix, spoken exactly once
    eval_prefix_events = [s for s in sink.sentences if s.is_eval_prefix]
    assert len(eval_prefix_events) == 1
    assert eval_prefix_events[0].speech_text == "Check the formula carefully."
    assert eval_prefix_events[0].sentence_index == 0

    # Remaining spoken segments cover only explanation without duplicating eval feedback
    non_prefix = [s.speech_text for s in sink.sentences if not s.is_eval_prefix]
    assert len(non_prefix) >= 1
    assert all("Check the formula carefully" not in seg for seg in non_prefix)

    # Final raw response matches batch prefix + remediation structure
    assert res_state["final_response"].startswith(eval_feedback_md)
    assert "Always multiply mass by acceleration" in res_state["final_response"]
    assert res_state["explanation"] == "".join(chunks)


@pytest.mark.asyncio
async def test_teacher_streaming_cancellation_closes_llm_stream():
    adapter = MockStreamingLLMAdapter(
        chunks=["First token ", "Second token ", "Third token."],
        chunk_delay_seconds=0.2,
    )
    agent = TeachingAgent(llm_service=adapter)
    first_delta_seen = asyncio.Event()

    class _CancelWatchSink:
        def __init__(self):
            self.deltas = []

        async def on_text_delta(self, event: TeachingStreamDeltaEvent):
            self.deltas.append(event)
            first_delta_seen.set()

        async def on_sentence_ready(self, event: TeachingSentenceReadyEvent):
            pass

    sink = _CancelWatchSink()
    task = asyncio.create_task(
        agent.execute(
            _base_teacher_state(),
            config={"configurable": {"stream_sink": sink}},
        )
    )

    await first_delta_seen.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert adapter.cancelled_count == 1
    assert adapter.closed_count == 1
    assert len(sink.deltas) == 1


@pytest.mark.asyncio
async def test_teacher_mid_stream_error_records_error_instead_of_false_success():
    failing_adapter = MockStreamingLLMAdapter(
        chunks=["Partial explanation sentence. ", "Unreached second chunk."],
        fail_after_chunk=1,
        error_code="MOCK_MID_STREAM_DROP",
        error_message="Simulated network drop mid-stream",
    )
    agent = TeachingAgent(llm_service=failing_adapter)
    sink = QueueTutorStreamSink()

    res_state = await agent.execute(
        _base_teacher_state(),
        config={"configurable": {"stream_sink": sink}},
    )

    assert len(sink.errors) == 1
    assert sink.errors[0].error_code == "MOCK_MID_STREAM_DROP"
    assert res_state.get("error") is not None
    assert "Simulated network drop mid-stream" in res_state["error"]
    assert res_state["agent_execution_history"][-1]["outcome"] == "error"
    # Must NOT claim partial explanation as successful lesson
    assert "Partial explanation sentence" not in res_state["final_response"]


@pytest.mark.asyncio
async def test_existing_tutor_rest_batch_turn_remains_unchanged(client, db_session):
    from backend.app.api.security import create_access_token, hash_secret
    from backend.app.db.models.student import Student

    student = Student(
        id="stu_step2_rest_test",
        nickname="Step2 Tester",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash=hash_secret("rec_secret"),
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)
    resp = await client.post(
        "/api/v1/tutor/turn",
        headers={"Authorization": f"Bearer {token}"},
        json={"user_message": "Explain force"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["active_agent"] == "teaching_agent"
    assert body["response_text"]
