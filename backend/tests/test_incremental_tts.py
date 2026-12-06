import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.websockets import WebSocketState

from backend.app.api.routes import voice as voice_route
from backend.app.services.tts_service import (
    GnaniTimbreAdapter,
    MockStreamingTTSAdapter,
)
from backend.app.services.voice_contracts import (
    AudioChunkReady,
    AudioChunkStarted,
    AudioStreamCompleted,
    TTSCapabilities,
    TTSException,
    UnsupportedVoiceCapabilityException,
)
from backend.app.services.voice_framing import (
    AITU_MAGIC,
    CODEC_RAW_PCM,
    FLAG_IS_FINAL_CHUNK,
    FLAG_IS_FIRST_CHUNK,
    FLAG_IS_SENTENCE_END,
    HEADER_SIZE_BYTES,
    PROTOCOL_VERSION,
    unpack_audio_frame,
)


def _fake_websocket():
    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.sent_texts = []
    ws.closed_codes = []

    async def _send_text(msg: str):
        ws.sent_texts.append(msg)

    async def _close(code: int = 1000):
        ws.closed_codes.append(code)
        ws.client_state = WebSocketState.DISCONNECTED

    ws.send_text = AsyncMock(side_effect=_send_text)
    ws.close = AsyncMock(side_effect=_close)
    return ws


async def _drain_queue_items(q: asyncio.Queue):
    items = []
    while True:
        item = await q.get()
        if item is None:
            break
        items.append(item)
    return items


# ============================================================================
# 1. MockStreamingTTSAdapter Incremental Tests
# ============================================================================


@pytest.mark.asyncio
async def test_mock_tts_string_input_compatibility_and_flags():
    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    events = [
        ev
        async for ev in adapter.stream_synthesize(
            "Force equals mass times acceleration. Acceleration grows with net force.",
            session_id="s1",
            turn_id="t1",
            turn_gen_id=42,
        )
    ]

    started = [e for e in events if isinstance(e, AudioChunkStarted)]
    ready = [e for e in events if isinstance(e, AudioChunkReady)]
    completed = [e for e in events if isinstance(e, AudioStreamCompleted)]

    assert len(started) == 2
    assert len(ready) == 4
    assert len(completed) == 1
    assert completed[0].total_chunks == 4

    # Sentence-end and final-chunk flags
    assert ready[0].is_sentence_end is False
    assert ready[0].is_final_chunk is False
    assert ready[1].is_sentence_end is True
    assert ready[1].is_final_chunk is False
    assert ready[2].is_sentence_end is False
    assert ready[2].is_final_chunk is False
    assert ready[3].is_sentence_end is True
    assert ready[3].is_final_chunk is True


@pytest.mark.asyncio
async def test_mock_tts_async_iterator_emits_sentence0_before_delayed_sentence1():
    """CRITICAL: Proves eager `[... async for s in text_stream]` buffering is eliminated."""
    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    sentence1_produced = asyncio.Event()

    async def slow_sentence_gen():
        yield "First immediate sentence is ready now."
        await asyncio.sleep(0.5)
        sentence1_produced.set()
        yield "Second delayed sentence arrives much later."

    t0 = time.perf_counter()
    first_started_elapsed = None
    first_ready_elapsed = None
    first_ready_saw_sentence1 = None
    events = []

    async for ev in adapter.stream_synthesize(slow_sentence_gen(), turn_gen_id=9):
        events.append(ev)
        if isinstance(ev, AudioChunkStarted) and ev.sentence_index == 0 and first_started_elapsed is None:
            first_started_elapsed = time.perf_counter() - t0
            assert sentence1_produced.is_set() is False
        elif (
            isinstance(ev, AudioChunkReady)
            and ev.sentence_index == 0
            and ev.chunk_index == 0
            and first_ready_elapsed is None
        ):
            first_ready_elapsed = time.perf_counter() - t0
            first_ready_saw_sentence1 = sentence1_produced.is_set()

    assert first_started_elapsed is not None and first_started_elapsed < 0.2
    assert first_ready_elapsed is not None and first_ready_elapsed < 0.2
    assert first_ready_saw_sentence1 is False
    assert isinstance(events[-1], AudioStreamCompleted)
    assert events[-1].total_chunks == 4


@pytest.mark.asyncio
async def test_mock_tts_empty_segments_cleaning_and_long_segment_splitting():
    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    async def mixed_gen():
        yield "   "
        yield ""
        yield "### "  # Header marker only -> stripped to empty cleanly
        yield "Formula is $F = m \\cdot a$. Second clear sentence here."

    events = [ev async for ev in adapter.stream_synthesize(mixed_gen())]
    started = [e for e in events if isinstance(e, AudioChunkStarted)]
    ready = [e for e in events if isinstance(e, AudioChunkReady)]

    # Empty/header-only segments skipped; multi-sentence segment splits into 2 sentences cleanly
    assert len(started) == 2
    assert "F = m * a" in started[0].text
    assert "$" not in started[0].text
    assert "Second clear sentence here." in started[1].text
    assert ready[-1].is_final_chunk is True

    # Purely empty async stream yields zero events cleanly
    async def all_empty():
        yield "   "
        yield ""

    empty_events = [ev async for ev in adapter.stream_synthesize(all_empty())]
    assert empty_events == []


@pytest.mark.asyncio
async def test_mock_tts_upstream_generator_closure_on_aclose_cancel_and_error():
    # 1. Consumer early aclose() closes upstream iterator
    upstream_closed_aclose = asyncio.Event()

    async def infinite_gen():
        try:
            while True:
                yield "Continuous streaming sentence."
                await asyncio.sleep(0.05)
        finally:
            upstream_closed_aclose.set()

    adapter = MockStreamingTTSAdapter()
    gen = adapter.stream_synthesize(infinite_gen())
    first_ev = await anext(gen)
    assert isinstance(first_ev, AudioChunkStarted)
    await gen.aclose()
    assert upstream_closed_aclose.is_set() is True

    # 2. Task cancellation closes upstream iterator and propagates CancelledError
    upstream_closed_cancel = asyncio.Event()
    started_evt = asyncio.Event()

    async def slow_gen():
        try:
            yield "Initial sentence before cancellation."
            started_evt.set()
            await asyncio.sleep(5.0)
        finally:
            upstream_closed_cancel.set()

    async def _consume():
        async for _ in adapter.stream_synthesize(slow_gen()):
            pass

    task = asyncio.create_task(_consume())
    await started_evt.wait()
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert upstream_closed_cancel.is_set() is True

    # 3. Simulated provider error closes upstream iterator cleanly
    upstream_closed_err = asyncio.Event()

    async def two_sent_gen():
        try:
            yield "Sentence zero works cleanly."
            yield "Sentence one triggers error."
        finally:
            upstream_closed_err.set()

    failing_adapter = MockStreamingTTSAdapter(error_at_sentence=1)
    with pytest.raises(TTSException, match="sentence 1"):
        async for _ in failing_adapter.stream_synthesize(two_sent_gen()):
            pass
    assert upstream_closed_err.is_set() is True


# ============================================================================
# 2. Generalized _tts_worker & 32-Byte AITU Binary Framing Tests
# ============================================================================


@pytest.mark.asyncio
async def test_tts_worker_batch_string_and_aitu_header_flags():
    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    out_q: asyncio.Queue = asyncio.Queue(maxsize=20)
    ws = _fake_websocket()

    await voice_route._tts_worker(
        tts_adapter=adapter,
        text="Sentence zero is complete. Sentence one is final.",
        tts_out_queue=out_q,
        websocket=ws,
        session_id="sess_batch",
        turn_id="turn_batch",
        turn_gen_id=1234567890123,
        voice="Pranav",
        language="en-IN",
        sample_rate=16000,
        get_active_turn_fn=lambda: "turn_batch",
        get_active_gen_fn=lambda: 1234567890123,
    )

    items = await _drain_queue_items(out_q)
    frames = [item for item in items if isinstance(item, bytes)]
    completed = [item for item in items if isinstance(item, AudioStreamCompleted)]

    assert len(frames) == 4
    assert len(completed) == 1
    assert isinstance(items[-1], AudioStreamCompleted)  # Strict FIFO completion after frames

    unpacked = [unpack_audio_frame(f) for f in frames]
    for hdr, pcm in unpacked:
        assert hdr.magic == AITU_MAGIC
        assert hdr.version == PROTOCOL_VERSION
        assert hdr.header_size == HEADER_SIZE_BYTES
        assert hdr.codec_id == CODEC_RAW_PCM
        assert hdr.sample_rate == 16000
        assert hdr.channels == 1
        assert hdr.bit_depth == 16
        assert hdr.turn_gen_id == 1234567890123
        assert len(pcm) == hdr.payload_len
        assert len(pcm) > 0

    assert unpacked[0][0].flags == FLAG_IS_FIRST_CHUNK
    assert unpacked[1][0].flags == FLAG_IS_SENTENCE_END
    assert unpacked[2][0].flags == 0
    assert unpacked[3][0].flags == (FLAG_IS_SENTENCE_END | FLAG_IS_FINAL_CHUNK)


@pytest.mark.asyncio
async def test_tts_worker_async_iterator_incremental_emission_and_flags():
    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    out_q: asyncio.Queue = asyncio.Queue(maxsize=20)
    ws = _fake_websocket()
    sentence1_produced = asyncio.Event()

    async def sentence_stream():
        yield "Sentence zero plays first."
        await asyncio.sleep(0.4)
        sentence1_produced.set()
        yield "Sentence one follows later."

    worker_task = asyncio.create_task(
        voice_route._tts_worker(
            tts_adapter=adapter,
            text=sentence_stream(),
            tts_out_queue=out_q,
            websocket=ws,
            session_id="sess_inc",
            turn_id="turn_inc",
            turn_gen_id=55,
            voice="Ananya",
            language="te-IN",
            sample_rate=16000,
            get_active_turn_fn=lambda: "turn_inc",
            get_active_gen_fn=lambda: 55,
        )
    )

    # First AITU frame must arrive in out_q BEFORE sentence 1 is produced
    first_item = await asyncio.wait_for(out_q.get(), timeout=0.25)
    assert isinstance(first_item, bytes)
    assert sentence1_produced.is_set() is False
    hdr0, _ = unpack_audio_frame(first_item)
    assert hdr0.is_first_chunk is True
    assert hdr0.turn_gen_id == 55
    assert hdr0.sentence_index == 0
    assert hdr0.chunk_in_sentence == 0

    rest = await _drain_queue_items(out_q)
    await worker_task

    frames = [first_item] + [i for i in rest if isinstance(i, bytes)]
    headers = [unpack_audio_frame(f)[0] for f in frames]
    assert [h.is_first_chunk for h in headers] == [True, False, False, False]
    assert [h.is_sentence_end for h in headers] == [False, True, False, True]
    assert [h.is_final_chunk for h in headers] == [False, False, False, True]


@pytest.mark.asyncio
async def test_tts_worker_first_chunk_flag_independent_of_sequence_number_and_multichunk():
    """Proves old `sequence_number <= 2` heuristic is gone even with high seq numbers and 3 chunks/sentence."""

    class _CustomThreeChunkAdapter:
        async def stream_synthesize(self, **kwargs):
            yield AudioChunkStarted(sentence_index=0, sequence_number=9, text="Multi chunk")
            for idx in range(3):
                yield AudioChunkReady(
                    sentence_index=0,
                    chunk_index=idx,
                    chunk_in_sentence=idx,
                    audio_bytes=b"\x01\x00" * 160,
                    sequence_number=10 + idx,  # Notice all seq > 2!
                    is_sentence_end=(idx == 2),
                    is_final_chunk=(idx == 2),
                )
            yield AudioStreamCompleted(total_chunks=3, sequence_number=13)

    out_q: asyncio.Queue = asyncio.Queue(maxsize=10)
    ws = _fake_websocket()

    await voice_route._tts_worker(
        tts_adapter=_CustomThreeChunkAdapter(),
        text=None,
        text_stream="Multi chunk",
        tts_out_queue=out_q,
        websocket=ws,
        session_id="s_multi",
        turn_id="t_multi",
        turn_gen_id=88,
        voice=None,
        language="en-IN",
        sample_rate=16000,
        get_active_turn_fn=lambda: "t_multi",
        get_active_gen_fn=lambda: 88,
    )

    items = await _drain_queue_items(out_q)
    frames = [i for i in items if isinstance(i, bytes)]
    headers = [unpack_audio_frame(f)[0] for f in frames]

    assert len(headers) == 3
    assert [h.chunk_in_sentence for h in headers] == [0, 1, 2]
    assert [h.is_first_chunk for h in headers] == [True, False, False]
    assert [h.is_sentence_end for h in headers] == [False, False, True]
    assert [h.is_final_chunk for h in headers] == [False, False, True]


@pytest.mark.asyncio
async def test_tts_worker_turn_fencing_and_cancellation_close_upstream_stream():
    upstream_closed_fence = asyncio.Event()
    active_gen = {"val": 10}

    async def fenced_stream():
        try:
            yield "Sentence zero."
            active_gen["val"] = 11  # Supersede turn_gen_id!
            yield "Sentence one should be fenced."
        finally:
            upstream_closed_fence.set()

    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    out_q: asyncio.Queue = asyncio.Queue(maxsize=20)
    ws = _fake_websocket()

    await voice_route._tts_worker(
        tts_adapter=adapter,
        text=fenced_stream(),
        tts_out_queue=out_q,
        websocket=ws,
        session_id="s_fence",
        turn_id="t_fence",
        turn_gen_id=10,
        voice=None,
        language="en-IN",
        sample_rate=16000,
        get_active_turn_fn=lambda: "t_fence",
        get_active_gen_fn=lambda: active_gen["val"],
    )
    assert upstream_closed_fence.is_set() is True
    drained = await _drain_queue_items(out_q)
    assert not any(isinstance(i, AudioStreamCompleted) for i in drained)

    # Explicit task cancellation closes upstream AsyncIterator and propagates CancelledError
    upstream_closed_cancel = asyncio.Event()
    started = asyncio.Event()

    async def cancel_stream():
        try:
            yield "Sentence before worker cancel."
            started.set()
            await asyncio.sleep(5.0)
        finally:
            upstream_closed_cancel.set()

    out_q2: asyncio.Queue = asyncio.Queue(maxsize=20)
    ws2 = _fake_websocket()
    before_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    worker_task = asyncio.create_task(
        voice_route._tts_worker(
            tts_adapter=adapter,
            text=cancel_stream(),
            tts_out_queue=out_q2,
            websocket=ws2,
            session_id="s_can",
            turn_id="t_can",
            turn_gen_id=12,
            voice=None,
            language="en-IN",
            sample_rate=16000,
            get_active_turn_fn=lambda: "t_can",
            get_active_gen_fn=lambda: 12,
        )
    )
    await started.wait()
    await asyncio.sleep(0.02)
    worker_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker_task

    assert upstream_closed_cancel.is_set() is True
    after_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    assert after_tasks <= before_tasks


@pytest.mark.asyncio
async def test_tts_worker_backpressure_stall_warning_and_hard_abort():
    adapter = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    # Pre-fill maxsize=1 queue so put_nowait raises QueueFull immediately
    full_q: asyncio.Queue = asyncio.Queue(maxsize=1)
    full_q.put_nowait(b"pre-existing-full-slot")
    ws = _fake_websocket()

    async def _fast_timeout_wait_for(awaitable, timeout):
        # Close/cancel the awaitable immediately and simulate stall TimeoutError
        task = asyncio.ensure_future(awaitable)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        raise asyncio.TimeoutError()

    with patch.object(voice_route.asyncio, "wait_for", side_effect=_fast_timeout_wait_for):
        await voice_route._tts_worker(
            tts_adapter=adapter,
            text="Sentence triggering backpressure.",
            tts_out_queue=full_q,
            websocket=ws,
            session_id="s_stall",
            turn_id="t_stall",
            turn_gen_id=20,
            voice=None,
            language="en-IN",
            sample_rate=16000,
            get_active_turn_fn=lambda: "t_stall",
            get_active_gen_fn=lambda: 20,
        )

    assert any("CLIENT_STALLED" in txt for txt in ws.sent_texts)
    assert any("client_stall_timeout" in txt for txt in ws.sent_texts)
    assert ws.closed_codes == [1008]


@pytest.mark.asyncio
async def test_gnani_timbre_adapter_remains_strictly_batch_only():
    gnani = GnaniTimbreAdapter(api_key="dummy_key")
    assert gnani.capabilities.supports_streaming is False
    with pytest.raises(UnsupportedVoiceCapabilityException):
        async for _ in gnani.stream_synthesize("Hello student."):
            pass
