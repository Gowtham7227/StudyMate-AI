import asyncio
import contextlib
import threading
import types as py_types
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, TypeAdapter

from backend.app.services.llm_service import (
    GeminiAdapter,
    LLMResponse,
    LLMService,
    LLMStreamCompleted,
    LLMStreamError,
    LLMStreamEventUnion,
    LLMTokenDelta,
    MockStreamingLLMAdapter,
    TokenUsage,
    supports_llm_streaming,
)


class _SampleQuizModel(BaseModel):
    question: str
    answer: str


class _BatchOnlyLLM(LLMService):
    async def generate(
        self,
        prompt: str,
        system_instruction=None,
        temperature: float = 0.7,
        json_schema=None,
        timeout: float = 45.0,
    ) -> LLMResponse:
        return LLMResponse(
            content="batch-only",
            model="batch-model",
            usage=TokenUsage(total_tokens=5),
            latency_ms=1.0,
        )


def _make_chunk(text=None, prompt_tokens=None, candidate_tokens=None, total_tokens=None):
    usage = None
    if prompt_tokens is not None or candidate_tokens is not None or total_tokens is not None:
        usage = py_types.SimpleNamespace(
            prompt_token_count=prompt_tokens or 0,
            candidates_token_count=candidate_tokens or 0,
            total_token_count=total_tokens or 0,
        )
    return py_types.SimpleNamespace(text=text, usage_metadata=usage)


# ============================================================================
# 1. Capability Detection & MagicMock Safety
# ============================================================================


@pytest.mark.asyncio
async def test_supports_llm_streaming_rejects_magicmock_and_batch_adapters():
    # Exact shape created by main.py (MOCK_AI_SERVICES=1) and tests/conftest.py
    bare_mock = MagicMock()
    bare_mock.generate = AsyncMock(return_value="ok")
    assert supports_llm_streaming(bare_mock) is False

    # Even if stream_generate exists on MagicMock without explicit `supports_streaming = True`
    partial_mock = MagicMock()
    partial_mock.stream_generate = MagicMock()
    assert supports_llm_streaming(partial_mock) is False

    # Explicit opt-in on a mock works
    explicit_mock = MagicMock()
    explicit_mock.supports_streaming = True
    explicit_mock.stream_generate = AsyncMock()
    assert supports_llm_streaming(explicit_mock) is True

    assert supports_llm_streaming(None) is False

    batch_only = _BatchOnlyLLM()
    assert batch_only.supports_streaming is False
    assert supports_llm_streaming(batch_only) is False
    with pytest.raises(NotImplementedError):
        async for _ in batch_only.stream_generate("hi"):
            pass

    mock_streaming = MockStreamingLLMAdapter()
    assert mock_streaming.supports_streaming is True
    assert supports_llm_streaming(mock_streaming) is True

    gemini = GeminiAdapter(api_key="dummy", client=MagicMock())
    assert gemini.supports_streaming is True
    assert supports_llm_streaming(gemini) is True


# ============================================================================
# 2. GeminiAdapter Async Streaming (google-genai 3.3.0 coroutine->AsyncIterator)
# ============================================================================


@pytest.mark.asyncio
async def test_gemini_async_stream_coroutine_returning_async_iterator():
    closed = {"flag": False}

    class _FakeSDKAsyncStream:
        def __init__(self, items):
            self._items = iter(items)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._items)
            except StopIteration:
                raise StopAsyncIteration

        async def aclose(self):
            closed["flag"] = True

    class _FakeAsyncModels:
        def __init__(self):
            self.calls = []

        async def generate_content_stream(self, *, model, contents, config=None):
            self.calls.append((model, contents, config))
            return _FakeSDKAsyncStream(
                [
                    _make_chunk("Newton's ", prompt_tokens=10, candidate_tokens=2, total_tokens=12),
                    _make_chunk("second law: "),
                    _make_chunk(None),  # metadata-only or empty part chunk
                    _make_chunk("$F = ma$.", prompt_tokens=10, candidate_tokens=9, total_tokens=19),
                ]
            )

    fake_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_FakeAsyncModels()),
        models=py_types.SimpleNamespace(),
    )

    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-3.5-flash",
        client=fake_client,
    )

    events = [
        ev
        async for ev in adapter.stream_generate(
            prompt="Explain F=ma",
            system_instruction="Be concise",
            temperature=0.3,
        )
    ]

    deltas = [e for e in events if isinstance(e, LLMTokenDelta)]
    completed = [e for e in events if isinstance(e, LLMStreamCompleted)]

    assert [d.delta_text for d in deltas] == ["Newton's ", "second law: ", "$F = ma$."]
    assert [d.sequence_index for d in deltas] == [0, 1, 2]
    assert [d.accumulated_chars for d in deltas] == [9, 21, 30]
    assert len(completed) == 1
    assert completed[0].full_text == "Newton's second law: $F = ma$."
    assert completed[0].model == "gemini-3.5-flash"
    assert completed[0].usage.prompt_tokens == 10
    assert completed[0].usage.candidate_tokens == 9
    assert completed[0].usage.total_tokens == 19
    assert completed[0].first_token_ms is not None
    assert completed[0].latency_ms >= 0.0
    assert closed["flag"] is True
    assert len(fake_client.aio.models.calls) == 1


@pytest.mark.asyncio
async def test_gemini_sync_stream_fallback_when_aio_unconfigured_on_magicmock():
    mock_client = MagicMock()
    # Notice `mock_client.aio` was NOT touched, mimicking legacy MagicMock clients
    mock_client.models.generate_content_stream.return_value = iter(
        [
            _make_chunk("Hello "),
            _make_chunk("Telugu "),
            _make_chunk("student!", prompt_tokens=4, candidate_tokens=3, total_tokens=7),
        ]
    )

    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-3.5-flash",
        client=mock_client,
    )

    events = [ev async for ev in adapter.stream_generate("Hi")]
    deltas = [e for e in events if isinstance(e, LLMTokenDelta)]
    completed = [e for e in events if isinstance(e, LLMStreamCompleted)]

    assert "".join(d.delta_text for d in deltas) == "Hello Telugu student!"
    assert len(completed) == 1
    assert completed[0].full_text == "Hello Telugu student!"
    assert completed[0].usage.total_tokens == 7
    assert mock_client.models.generate_content_stream.call_count == 1


# ============================================================================
# 3. Fallback & Mid-Stream Failure / Timeout Handling
# ============================================================================


@pytest.mark.asyncio
async def test_gemini_stream_pre_token_fallback_to_secondary_model():
    calls = []

    class _FakeAsyncModels:
        async def generate_content_stream(self, *, model, contents, config=None):
            calls.append(model)
            if model == "gemini-primary":
                raise RuntimeError("503 primary unavailable")

            async def _gen():
                yield _make_chunk("Recovered ")
                yield _make_chunk("stream.", prompt_tokens=3, candidate_tokens=2, total_tokens=5)

            return _gen()

    fake_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_FakeAsyncModels()),
        models=py_types.SimpleNamespace(),
    )
    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-primary",
        fallback_models=["gemini-secondary"],
        client=fake_client,
    )

    events = [ev async for ev in adapter.stream_generate("Test")]
    assert calls == ["gemini-primary", "gemini-secondary"]
    assert not any(isinstance(e, LLMStreamError) for e in events)
    completed = events[-1]
    assert isinstance(completed, LLMStreamCompleted)
    assert completed.model == "gemini-secondary"
    assert completed.full_text == "Recovered stream."
    assert adapter._is_model_suppressed("gemini-primary") is True
    assert adapter._is_model_suppressed("gemini-secondary") is False


@pytest.mark.asyncio
async def test_gemini_stream_mid_stream_error_does_not_replay_fallback():
    calls = []
    closed = {"flag": False}

    class _FakeAsyncModels:
        async def generate_content_stream(self, *, model, contents, config=None):
            calls.append(model)

            async def _gen():
                try:
                    yield _make_chunk("Partial ")
                    raise ConnectionResetError("connection dropped mid-stream")
                finally:
                    closed["flag"] = True

            return _gen()

    fake_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_FakeAsyncModels()),
        models=py_types.SimpleNamespace(),
    )
    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-primary",
        fallback_models=["gemini-secondary"],
        client=fake_client,
    )

    events = [ev async for ev in adapter.stream_generate("Test")]
    assert calls == ["gemini-primary"]  # Must NOT replay prompt onto secondary after delta 0
    assert closed["flag"] is True
    assert isinstance(events[0], LLMTokenDelta)
    assert events[0].delta_text == "Partial "
    assert isinstance(events[-1], LLMStreamError)
    assert events[-1].error_code == "LLM_STREAM_ERROR"
    assert events[-1].partial_text_len == len("Partial ")
    assert not any(isinstance(e, LLMStreamCompleted) for e in events)


@pytest.mark.asyncio
async def test_gemini_stream_chunk_idle_timeout_and_overall_timeout():
    closed_flags = []

    class _SlowAsyncModels:
        async def generate_content_stream(self, *, model, contents, config=None):
            closed = {"flag": False}
            closed_flags.append(closed)

            async def _gen():
                try:
                    yield _make_chunk("First chunk ")
                    await asyncio.sleep(0.5)
                    yield _make_chunk("Never reached")
                finally:
                    closed["flag"] = True

            return _gen()

    fake_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_SlowAsyncModels()),
        models=py_types.SimpleNamespace(),
    )
    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-primary",
        fallback_models=["gemini-secondary"],
        client=fake_client,
    )

    # Chunk idle timeout shorter than total timeout triggers LLM_CHUNK_TIMEOUT
    events = [
        ev
        async for ev in adapter.stream_generate(
            "Test",
            timeout=2.0,
            chunk_idle_timeout=0.03,
        )
    ]
    assert len(closed_flags) == 1
    assert closed_flags[0]["flag"] is True
    assert isinstance(events[0], LLMTokenDelta)
    assert isinstance(events[-1], LLMStreamError)
    assert events[-1].error_code == "LLM_CHUNK_TIMEOUT"
    assert events[-1].partial_text_len == len("First chunk ")

    # Clear negative health entry to test overall stream timeout
    adapter.mark_model_status("gemini-primary", True)
    events_total = [
        ev
        async for ev in adapter.stream_generate(
            "Test",
            timeout=0.03,
            chunk_idle_timeout=1.0,
        )
    ]
    assert isinstance(events_total[-1], LLMStreamError)
    assert events_total[-1].error_code == "LLM_STREAM_TIMEOUT"


# ============================================================================
# 4. Cooperative Cancellation Propagation & Resource Cleanup
# ============================================================================


@pytest.mark.asyncio
async def test_gemini_stream_cancellation_propagates_and_closes_stream():
    closed = {"flag": False}
    started = asyncio.Event()

    class _BlockingAsyncModels:
        async def generate_content_stream(self, *, model, contents, config=None):
            async def _gen():
                try:
                    yield _make_chunk("Start ")
                    started.set()
                    await asyncio.sleep(5.0)
                    yield _make_chunk("Unreachable")
                finally:
                    closed["flag"] = True

            return _gen()

    fake_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_BlockingAsyncModels()),
        models=py_types.SimpleNamespace(),
    )
    adapter = GeminiAdapter(api_key="dummy", primary_model="gemini-primary", client=fake_client)

    received = []

    async def _consume():
        async for ev in adapter.stream_generate("Cancel test"):
            received.append(ev)

    task = asyncio.create_task(_consume())
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(received) == 1
    assert isinstance(received[0], LLMTokenDelta)
    assert closed["flag"] is True


# ============================================================================
# 5. MockStreamingLLMAdapter & Backward Compatibility
# ============================================================================


@pytest.mark.asyncio
async def test_mock_streaming_llm_adapter_happy_error_timeout_cancel_and_batch():
    # Happy path
    adapter = MockStreamingLLMAdapter(
        chunks=["First ", "second ", "third."],
        chunk_delay_seconds=0.005,
        json_response_factory=lambda schema: schema(question="Q1", answer="A1"),
    )
    stream_events = [ev async for ev in adapter.stream_generate("Explain gravity")]
    deltas = [e for e in stream_events if isinstance(e, LLMTokenDelta)]
    assert [d.delta_text for d in deltas] == ["First ", "second ", "third."]
    assert isinstance(stream_events[-1], LLMStreamCompleted)
    assert stream_events[-1].full_text == "First second third."
    assert adapter.stream_calls == 1
    assert adapter.closed_count == 1

    # Batch generate + JSON schema still preserved
    batch_res = await adapter.generate("Quiz prompt", json_schema=_SampleQuizModel)
    assert isinstance(batch_res.parsed_json, _SampleQuizModel)
    assert batch_res.parsed_json.question == "Q1"
    assert batch_res.parsed_json.answer == "A1"
    assert adapter.generate_calls == 1

    # Simulated mid-stream error
    failing = MockStreamingLLMAdapter(chunks=["One ", "Two "], fail_after_chunk=1)
    fail_events = [ev async for ev in failing.stream_generate("Fail test")]
    assert isinstance(fail_events[0], LLMTokenDelta)
    assert isinstance(fail_events[-1], LLMStreamError)
    assert fail_events[-1].partial_text_len == len("One ")
    assert not any(isinstance(e, LLMStreamCompleted) for e in fail_events)

    # Pre-token error (fail_after_chunk=0)
    pre_fail = MockStreamingLLMAdapter(chunks=["One "], fail_after_chunk=0)
    pre_events = [ev async for ev in pre_fail.stream_generate("Fail early")]
    assert len(pre_events) == 1
    assert isinstance(pre_events[0], LLMStreamError)
    assert pre_events[0].partial_text_len == 0

    # Timeout
    slow = MockStreamingLLMAdapter(chunks=["Slow"], chunk_delay_seconds=0.2)
    timeout_events = [ev async for ev in slow.stream_generate("Slow", timeout=0.02)]
    assert isinstance(timeout_events[-1], LLMStreamError)
    assert timeout_events[-1].error_code == "LLM_STREAM_TIMEOUT"

    # Cancellation
    cancellable = MockStreamingLLMAdapter(chunks=["A", "B", "C"], chunk_delay_seconds=0.2)

    async def _run_cancel():
        async for _ in cancellable.stream_generate("Cancel"):
            pass

    cancel_task = asyncio.create_task(_run_cancel())
    await asyncio.sleep(0.03)
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task
    assert cancellable.cancelled_count == 1
    assert cancellable.closed_count == 1


@pytest.mark.asyncio
async def test_gemini_adapter_batch_generate_and_json_schema_preserved():
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = '{"question": "2+2?", "answer": "4"}'
    mock_resp.usage_metadata.prompt_token_count = 5
    mock_resp.usage_metadata.candidates_token_count = 6
    mock_resp.usage_metadata.total_token_count = 11
    mock_client.models.generate_content.return_value = mock_resp

    adapter = GeminiAdapter(api_key="dummy", primary_model="gemini-3.5-flash", client=mock_client)
    res = await adapter.generate("Math quiz", json_schema=_SampleQuizModel)

    assert isinstance(res.parsed_json, _SampleQuizModel)
    assert res.parsed_json.answer == "4"
    assert res.usage.total_tokens == 11
    assert adapter._sync_generate.__name__ == "_sync_generate"


@pytest.mark.asyncio
async def test_gemini_sync_stream_cancellation_closes_sync_iterator():
    sync_closed = threading.Event()
    release_worker = threading.Event()
    first_chunk_seen = asyncio.Event()

    def _slow_sync_gen(**kwargs):
        try:
            yield _make_chunk("Sync-1 ")
            release_worker.wait(timeout=2.0)
            yield _make_chunk("Sync-unreachable")
        finally:
            sync_closed.set()

    mock_client = MagicMock()
    mock_client.models.generate_content_stream.side_effect = _slow_sync_gen

    adapter = GeminiAdapter(api_key="dummy", primary_model="gemini-3.5-flash", client=mock_client)
    seen = []

    async def _consume():
        async for ev in adapter.stream_generate("Hi", timeout=5.0, chunk_idle_timeout=5.0):
            seen.append(ev)
            first_chunk_seen.set()

    task = asyncio.create_task(_consume())
    await first_chunk_seen.wait()
    await asyncio.sleep(0)  # Yield so _consume() suspends awaiting next queue item
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    release_worker.set()
    closed_ok = await asyncio.to_thread(sync_closed.wait, 1.0)
    assert len(seen) >= 1
    assert isinstance(seen[0], LLMTokenDelta)
    assert closed_ok is True


@pytest.mark.asyncio
async def test_gemini_async_stream_early_aclose_and_yield_cancel_close_sdk_stream():
    closed_aclose = {"flag": False}

    class _InfiniteAsyncModels:
        async def generate_content_stream(self, *, model, contents, config=None):
            async def _gen():
                try:
                    while True:
                        yield _make_chunk("Token ")
                        await asyncio.sleep(0.01)
                finally:
                    closed_aclose["flag"] = True

            return _gen()

    fake_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_InfiniteAsyncModels()),
        models=py_types.SimpleNamespace(),
    )
    adapter = GeminiAdapter(api_key="dummy", primary_model="gemini-primary", client=fake_client)

    # 1. Explicit early aclose() after first yielded LLMTokenDelta
    gen = adapter.stream_generate("Early close")
    first_ev = await gen.__anext__()
    assert isinstance(first_ev, LLMTokenDelta)
    await gen.aclose()
    assert closed_aclose["flag"] is True

    # 2. Cancellation while suspended inside caller's loop (using contextlib.aclosing per PEP 525)
    closed_aclose["flag"] = False
    yielded_event = asyncio.Event()

    async def _consume_paused():
        async with contextlib.aclosing(adapter.stream_generate("Pause cancel")) as stream:
            async for ev in stream:
                assert isinstance(ev, LLMTokenDelta)
                yielded_event.set()
                await asyncio.sleep(5.0)

    pause_task = asyncio.create_task(_consume_paused())
    await yielded_event.wait()
    pause_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pause_task
    assert closed_aclose["flag"] is True


def test_llm_stream_event_union_discriminated_validation():
    adapter = TypeAdapter(LLMStreamEventUnion)
    delta = adapter.validate_python(
        {"event_type": "llm_token_delta", "delta_text": "hi", "accumulated_chars": 2}
    )
    completed = adapter.validate_python(
        {"event_type": "llm_stream_completed", "full_text": "hi"}
    )
    err = adapter.validate_python(
        {"event_type": "llm_stream_error", "message": "boom"}
    )
    assert isinstance(delta, LLMTokenDelta)
    assert isinstance(completed, LLMStreamCompleted)
    assert isinstance(err, LLMStreamError)
    assert err.error_code == "LLM_STREAM_ERROR"


@pytest.mark.asyncio
async def test_gemini_all_candidates_failed_or_suppressed_emits_stream_error():
    mock_client = MagicMock()
    mock_client.models.generate_content_stream.side_effect = RuntimeError("404 unavailable")

    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="m1",
        fallback_models=["m2"],
        client=mock_client,
    )

    events = [ev async for ev in adapter.stream_generate("Hi")]
    assert len(events) == 1
    assert isinstance(events[0], LLMStreamError)
    assert events[0].partial_text_len == 0
    assert mock_client.models.generate_content_stream.call_count == 2

    # Subsequent call while both models are within negative retry TTL yields suppression error cleanly
    suppressed_events = [ev async for ev in adapter.stream_generate("Hi again")]
    assert len(suppressed_events) == 1
    assert isinstance(suppressed_events[0], LLMStreamError)
    assert "suppressed" in suppressed_events[0].message.lower()
    assert mock_client.models.generate_content_stream.call_count == 2
