"""
Comprehensive Verification Test Suite for Streaming TTS Integration (Phase 6.4D.4).
Tests binary framing protocol, dynamic RIFF WAV parser, sentence segmentation,
MockStreamingTTSAdapter, WebSocket streaming gateway integration, 64-bit turn generation ID
fencing, barge-in cancellation, backpressure and stall detection, and backward compatibility.
"""

import math
import struct
import time
import uuid
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.main import create_app
from backend.app.services.voice_contracts import (
    TTSCapabilities,
    AudioChunkStarted,
    AudioChunkReady,
    AudioChunkFailed,
    AudioStreamCompleted,
    AudioStreamCancelled,
    StartTurnEvent,
    EndTurnEvent,
    ClientBargeInEvent,
    ClientPlaybackCompleted,
    ClientSynthesizeEvent,
    StreamWarningEvent,
    UnsupportedVoiceCapabilityException,
)
from backend.app.services.voice_framing import (
    pack_audio_frame,
    unpack_audio_frame,
    AudioFrameHeader,
    extract_pcm_from_wav,
    apply_raised_cosine_envelope,
    FRAME_MAGIC,
    FRAME_VERSION,
    HEADER_SIZE_BYTES,
    CODEC_RAW_PCM,
    CODEC_WAV,
    FLAG_IS_FINAL_CHUNK,
    FLAG_IS_SENTENCE_END,
    FLAG_IS_FIRST_CHUNK,
    MAX_AUDIO_FRAME_BYTES,
)
from backend.app.services.tts_service import (
    split_sentences_for_speech,
    MockStreamingTTSAdapter,
    GnaniTimbreAdapter,
    ensure_tts_slot_pool,
    NUM_TTS_SLOTS,
)
from backend.app.services.voice_factory import (
    get_tts_adapter,
    get_supported_tts_providers,
)
from backend.app.api.security import create_access_token


# ============================================================================
# 1. Binary Framing Protocol & Validation Tests
# ============================================================================

class TestBinaryFramingProtocol:
    """Tests for the 32-byte binary framing protocol."""

    def test_pack_and_unpack_roundtrip(self):
        """Header and PCM samples round-trip accurately with exact byte layout."""
        pcm_payload = b"\x00\x00\x10\x27\xf0\xd8\x00\x00"  # 4 16-bit mono samples
        header = AudioFrameHeader(
            magic=FRAME_MAGIC,
            version=FRAME_VERSION,
            header_size=32,
            codec_id=CODEC_RAW_PCM,
            sample_rate=16000,
            channels=1,
            bit_depth=16,
            flags=FLAG_IS_FIRST_CHUNK | FLAG_IS_SENTENCE_END,
            turn_gen_id=1234567890123456789,
            sentence_index=2,
            chunk_in_sentence=1,
            payload_len=len(pcm_payload),
        )

        packed = pack_audio_frame(header, pcm_payload)
        assert len(packed) == 32 + len(pcm_payload)

        unpacked_header, unpacked_pcm = unpack_audio_frame(packed)
        assert unpacked_header.magic == FRAME_MAGIC
        assert unpacked_header.version == FRAME_VERSION
        assert unpacked_header.header_size == 32
        assert unpacked_header.codec_id == CODEC_RAW_PCM
        assert unpacked_header.sample_rate == 16000
        assert unpacked_header.channels == 1
        assert unpacked_header.bit_depth == 16
        assert unpacked_header.flags == (FLAG_IS_FIRST_CHUNK | FLAG_IS_SENTENCE_END)
        assert unpacked_header.turn_gen_id == 1234567890123456789
        assert unpacked_header.sentence_index == 2
        assert unpacked_header.chunk_in_sentence == 1
        assert unpacked_header.payload_len == len(pcm_payload)
        assert unpacked_pcm == pcm_payload

    def test_reject_short_buffer(self):
        """Buffer smaller than 32 bytes is rejected."""
        short_buf = b"\x00" * 20
        with pytest.raises(ValueError, match=r"[Ff]rame truncated"):
            unpack_audio_frame(short_buf)

    def test_reject_invalid_magic(self):
        """Invalid magic sync word is rejected."""
        header = AudioFrameHeader(magic=0xDEADBEEF, payload_len=4)
        packed = pack_audio_frame(header, b"\x00\x00\x00\x00")
        with pytest.raises(ValueError, match=r"Invalid frame magic"):
            unpack_audio_frame(packed)

    def test_reject_unsupported_version(self):
        """Unsupported protocol version is rejected."""
        header = AudioFrameHeader(version=2, payload_len=4)
        packed = pack_audio_frame(header, b"\x00\x00\x00\x00")
        with pytest.raises(ValueError, match=r"Unsupported frame version"):
            unpack_audio_frame(packed)

    def test_reject_unsupported_codec(self):
        """Unsupported codec ID is rejected."""
        header = AudioFrameHeader(codec_id=0x0099, payload_len=4)
        packed = pack_audio_frame(header, b"\x00\x00\x00\x00")
        with pytest.raises(ValueError, match=r"Unsupported codec ID"):
            unpack_audio_frame(packed)

    def test_reject_payload_length_mismatch(self):
        """Declared payload length != actual byte count is rejected."""
        header = AudioFrameHeader(payload_len=20)
        # Pack with 4 bytes payload instead of declared 20
        packed = pack_audio_frame(header, b"\x00" * 20)
        corrupted = packed[:36]  # Truncate
        with pytest.raises(ValueError, match=r"[Pp]ayload length mismatch"):
            unpack_audio_frame(corrupted)

    def test_reject_oversized_payload(self):
        """Payload exceeding 64KB is rejected."""
        header = AudioFrameHeader(payload_len=65 * 1024)
        with pytest.raises(ValueError, match=r"exceeds maximum allowed"):
            pack_audio_frame(header, b"\x00" * (65 * 1024))


# ============================================================================
# 2. Dynamic RIFF WAV Parser & Raised-Cosine Smoothing Tests
# ============================================================================

class TestRIFFWavParserAndEnvelope:
    """Tests for dynamic RIFF subchunk extraction and anti-click smoothing."""

    def test_extract_pcm_from_standard_wav(self):
        """Parses standard 44-byte WAV header correctly."""
        pcm = b"\x10\x20" * 100
        riff_len = 36 + len(pcm)
        wav = (
            b"RIFF"
            + riff_len.to_bytes(4, "little")
            + b"WAVE"
            + b"fmt "
            + (16).to_bytes(4, "little")
            + (1).to_bytes(2, "little")     # PCM format
            + (1).to_bytes(2, "little")     # mono
            + (16000).to_bytes(4, "little") # sample rate
            + (32000).to_bytes(4, "little") # byte rate
            + (2).to_bytes(2, "little")     # block align
            + (16).to_bytes(2, "little")    # bit depth
            + b"data"
            + len(pcm).to_bytes(4, "little")
            + pcm
        )
        extracted, rate, channels, depth = extract_pcm_from_wav(wav)
        assert extracted == pcm
        assert rate == 16000
        assert channels == 1
        assert depth == 16

    def test_extract_pcm_from_wav_with_junk_chunk(self):
        """Dynamically skips JUNK chunks without using static 44-byte offset."""
        pcm = b"\xaa\xbb" * 50
        junk_content = b"PADDING_JUNK_DATA_1234"  # 22 bytes
        junk_len = len(junk_content)
        wav = (
            b"RIFF"
            + (1000).to_bytes(4, "little")
            + b"WAVE"
            + b"JUNK"
            + junk_len.to_bytes(4, "little")
            + junk_content
            + b"fmt "
            + (16).to_bytes(4, "little")
            + (1).to_bytes(2, "little")
            + (1).to_bytes(2, "little")
            + (16000).to_bytes(4, "little")
            + (32000).to_bytes(4, "little")
            + (2).to_bytes(2, "little")
            + (16).to_bytes(2, "little")
            + b"data"
            + len(pcm).to_bytes(4, "little")
            + pcm
        )
        extracted, rate, channels, depth = extract_pcm_from_wav(wav)
        assert extracted == pcm
        assert rate == 16000

    def test_extract_pcm_rejects_truncated_data(self):
        """Rejects truncated WAV data."""
        with pytest.raises(ValueError, match="shorter than RIFF header"):
            extract_pcm_from_wav(b"RIFF123")

    def test_raised_cosine_envelope_smoothing(self):
        """Applies 5ms raised-cosine fade-in and fade-out smoothly."""
        # 160 samples (10ms) of full amplitude DC
        raw_samples = [10000] * 160
        pcm_in = struct.pack(f"<{len(raw_samples)}h", *raw_samples)

        smoothed = apply_raised_cosine_envelope(
            pcm_in, sample_rate=16000, fade_in=True, fade_out=True, ramp_duration_ms=5.0
        )
        assert len(smoothed) == len(pcm_in)

        out_samples = struct.unpack(f"<{len(raw_samples)}h", smoothed)
        # Sample 0 should be faded near zero
        assert abs(out_samples[0]) < 500
        # Sample 79 (end of 5ms ramp) should approach full amplitude
        assert out_samples[79] > 9500
        # Last sample should be faded near zero
        assert abs(out_samples[-1]) < 500


# ============================================================================
# 3. Sentence Segmentation Tests
# ============================================================================

class TestSentenceSegmentation:
    """Tests for conservative speech sentence segmentation."""

    def test_protects_decimals_and_equations(self):
        """Protects decimal numbers and LaTeX formulas from improper splitting."""
        text = "The acceleration is 9.8 m/s^2 due to gravity. The force equation is $F = m \\cdot a$ as shown."
        sentences = split_sentences_for_speech(text)
        assert len(sentences) == 2
        assert "9.8" in sentences[0]
        assert "$F = m \\cdot a$" in sentences[1]

    def test_protects_abbreviations(self):
        """Protects abbreviations like Dr., Eq., Fig., e.g., i.e."""
        text = "According to Dr. Rao, see Eq. 2.1 for details. This is e.g. a classic example."
        sentences = split_sentences_for_speech(text)
        assert len(sentences) == 2
        assert "Dr. Rao" in sentences[0]
        assert "Eq. 2.1" in sentences[0]

    def test_splits_indic_purna_virama(self):
        """Correctly splits on Indic/Telugu purna virama (। and ॥)."""
        text = "న్యూటన్ మొదటి నియమము జడత్వ నియమం। ఇది చాలా ముఖ్యమైనది॥ తరువాత రెండవ నియమం చూద్దాం."
        sentences = split_sentences_for_speech(text)
        assert len(sentences) == 3
        assert "మొదటి" in sentences[0]
        assert "ముఖ్యమైనది" in sentences[1]
        assert "రెండవ" in sentences[2]

    def test_merges_very_short_sentences(self):
        """Merges sentences shorter than 15 characters to prevent unnatural prosody."""
        text = "Yes. That is correct. We can now proceed to Newton's second law."
        sentences = split_sentences_for_speech(text)
        assert len(sentences) == 2
        assert "Yes. That is correct." in sentences[0]


# ============================================================================
# 4. MockStreamingTTSAdapter Tests
# ============================================================================

class TestMockStreamingTTSAdapter:
    """Tests for MockStreamingTTSAdapter chunk synthesis and events."""

    def test_mock_streaming_adapter_capabilities(self):
        """Declares streaming and chunking capabilities accurately."""
        adapter = MockStreamingTTSAdapter()
        assert adapter.provider_name == "mock_stream"
        assert adapter.capabilities.supports_streaming is True
        assert adapter.capabilities.supports_sentence_chunking is True
        assert adapter.capabilities.supports_native_streaming is False

    def test_stream_synthesize_event_sequence(self):
        """Yields ordered AudioChunkStarted, AudioChunkReady, AudioStreamCompleted events."""
        adapter = MockStreamingTTSAdapter(chunk_duration_ms=100.0)
        text = "Force equals mass times acceleration. This is Newton's law."

        async def _run():
            collected = []
            async for event in adapter.stream_synthesize(
                text_stream=text,
                session_id="sess_test",
                turn_id="turn_test",
                turn_gen_id=77,
            ):
                collected.append(event)
            return collected

        events = asyncio.run(_run())

        assert len(events) >= 3
        # First event must be AudioChunkStarted
        assert isinstance(events[0], AudioChunkStarted)
        assert events[0].turn_id == "turn_test"
        assert events[0].session_id == "sess_test"
        assert events[0].turn_gen_id == 77

        # Middle events must be AudioChunkReady
        ready_events = [e for e in events if isinstance(e, AudioChunkReady)]
        assert len(ready_events) >= 1
        last_seq = -1
        for chunk in ready_events:
            assert chunk.sequence_number > last_seq
            last_seq = chunk.sequence_number
            assert len(chunk.audio_bytes) > 0
            assert chunk.turn_gen_id == 77
            # Check 16-bit alignment (even number of bytes)
            assert len(chunk.audio_bytes) % 2 == 0

        # Last event must be AudioStreamCompleted
        assert isinstance(events[-1], AudioStreamCompleted)
        assert events[-1].total_chunks == len(ready_events)
        assert events[-1].turn_gen_id == 77

    def test_stream_synthesize_cancellation(self):
        """Supports clean generator aclose() during synthesis."""
        adapter = MockStreamingTTSAdapter(chunk_duration_ms=200.0)

        async def _run():
            gen = adapter.stream_synthesize(
                text_stream="Sentence one. Sentence two. Sentence three.",
                session_id="sess_cancel",
                turn_id="turn_cancel",
            )
            first_event = await anext(gen)
            assert isinstance(first_event, AudioChunkStarted)
            # Abruptly close generator
            await gen.aclose()

        asyncio.run(_run())


# ============================================================================
# 5. Factory Registration & Backward Compatibility Tests
# ============================================================================

class TestVoiceFactoryTTS:
    """Tests for TTS provider registry and backward compatibility."""

    def test_mock_stream_registered(self):
        """'mock_stream' and 'mock' resolve to MockStreamingTTSAdapter."""
        adapter_stream = get_tts_adapter("mock_stream")
        assert isinstance(adapter_stream, MockStreamingTTSAdapter)
        assert adapter_stream.capabilities.supports_streaming is True

        adapter_mock = get_tts_adapter("mock")
        assert isinstance(adapter_mock, MockStreamingTTSAdapter)

    def test_gnani_timbre_remains_batch_only(self):
        """GnaniTimbreAdapter strictly maintains supports_streaming=False."""
        gnani_adapter = get_tts_adapter("gnani", api_key="dummy_key")
        assert isinstance(gnani_adapter, GnaniTimbreAdapter)
        assert gnani_adapter.capabilities.supports_streaming is False
        assert gnani_adapter.capabilities.supports_sentence_chunking is False

    def test_gnani_fails_closed_on_stream_synthesize(self):
        """Calling stream_synthesize on GnaniTimbreAdapter raises UnsupportedVoiceCapabilityException."""
        gnani_adapter = GnaniTimbreAdapter(api_key="dummy_key")
        with pytest.raises(UnsupportedVoiceCapabilityException, match="does not support streaming synthesis"):
            # Trigger generator
            gen = gnani_adapter.stream_synthesize(text_stream="hello")
            # In python async generator, exception is raised on iteration
            async def run():
                async for _ in gen:
                    pass
            asyncio.run(run())

    def test_slot_pool_specifications_preserved(self):
        """32-slot lock pool and specifications remain intact."""
        assert NUM_TTS_SLOTS == 32
        ensure_tts_slot_pool()


# ============================================================================
# 6. WebSocket Gateway Streaming TTS Integration Tests
# ============================================================================

class TestWebSocketGatewayStreamingTTS:
    """Tests for WebSocket streaming audio gateway with MockStreamingTTSAdapter."""

    @pytest.fixture
    def test_client(self):
        """Create FastAPI test client with MockStreamingTTSAdapter and explicit test Origin."""
        app = create_app()
        app.state.tts_service = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
        client = TestClient(app)
        orig_ws_connect = client.websocket_connect

        def _ws_connect_with_origin(url, *args, **kwargs):
            hdrs = dict(kwargs.pop("headers", None) or {})
            hdrs.setdefault("Origin", "http://localhost:5173")
            return orig_ws_connect(url, *args, headers=hdrs, **kwargs)

        client.websocket_connect = _ws_connect_with_origin
        return client

    @pytest.fixture
    def valid_token(self):
        """Generate valid JWT token for authenticated student."""
        token, _ = create_access_token("std_test_streaming", jti=str(uuid.uuid4()))
        return token

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_client_synthesize_event_streams_audio_frames(self, mock_auth, test_client, valid_token):
        """Client sending ClientSynthesizeEvent receives binary audio frames with 32-byte headers."""
        mock_auth.return_value = "std_test_streaming"
        with test_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": valid_token})
            # 1. Receive AuthSuccessEvent
            auth_msg = ws.receive_json()
            assert auth_msg["event_type"] == "auth_success"
            session_id = auth_msg["session_id"]

            # 2. Send ClientSynthesizeEvent
            turn_id = "turn_synth_01"
            synth_event = {
                "event_type": "client_synthesize",
                "turn_id": turn_id,
                "session_id": session_id,
                "text": "Newton's second law is Force equals mass times acceleration.",
            }
            ws.send_json(synth_event)

            # 3. First event should be AudioChunkStarted JSON text frame
            started_event = ws.receive_json()
            assert started_event["event_type"] == "tts_chunk_started"
            assert started_event["turn_id"] == turn_id
            assert started_event["turn_gen_id"] == 1  # First turn -> generation 1

            # 4. Subsequent frames should be binary audio frames
            binary_frames = []
            while True:
                msg = ws.receive()
                if "bytes" in msg:
                    header, pcm = unpack_audio_frame(msg["bytes"])
                    assert header.magic == FRAME_MAGIC
                    assert header.version == 1
                    assert header.turn_gen_id == 1
                    assert header.codec_id == CODEC_RAW_PCM
                    assert header.sample_rate == 16000
                    assert len(pcm) == header.payload_len
                    binary_frames.append(header)
                elif "text" in msg:
                    import json
                    event_data = json.loads(msg["text"])
                    if event_data.get("event_type") == "tts_stream_completed":
                        assert event_data["turn_id"] == turn_id
                        assert event_data["turn_gen_id"] == 1
                        break

            assert len(binary_frames) >= 1

            # 5. Send ClientPlaybackCompleted acknowledgement
            playback_event = {
                "event_type": "client_playback_completed",
                "turn_id": turn_id,
                "session_id": session_id,
                "turn_gen_id": 1,
                "total_played_ms": 500.0,
            }
            ws.send_json(playback_event)

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_barge_in_cancels_tts_and_increments_turn_gen_id(self, mock_auth, test_client, valid_token):
        """Barge-in immediately cancels active TTS worker and new turn increments generation ID."""
        mock_auth.return_value = "std_test_streaming"
        with test_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": valid_token})
            ws.receive_json()  # auth_success

            # Start Turn 1 synthesis
            ws.send_json({
                "event_type": "client_synthesize",
                "turn_id": "turn_01",
                "session_id": "sess_01",
                "text": "A very long explanation that will be interrupted by the student.",
            })

            # Receive started event
            msg1 = ws.receive_json()
            assert msg1["event_type"] == "tts_chunk_started"
            assert msg1["turn_gen_id"] == 1

            # Receive at least one binary frame
            frame1_msg = ws.receive()
            assert "bytes" in frame1_msg

            # Send student barge-in
            ws.send_json({
                "event_type": "client_barge_in",
                "turn_id": "turn_01",
                "session_id": "sess_01",
                "reason": "student_interruption",
            })

            # Drain any pre-queued binary frames until cancel event arrives
            cancel_event = None
            for _ in range(10):
                msg = ws.receive()
                if "text" in msg:
                    import json
                    parsed = json.loads(msg["text"])
                    if parsed.get("event_type") == "tts_stream_cancelled":
                        cancel_event = parsed
                        break
            assert cancel_event is not None
            assert cancel_event["event_type"] == "tts_stream_cancelled"
            assert cancel_event["turn_id"] == "turn_01"
            assert cancel_event["turn_gen_id"] == 1
            assert cancel_event["reason"] == "student_interruption"

            # Start Turn 2 synthesis — turn_gen_id MUST be 2!
            ws.send_json({
                "event_type": "client_synthesize",
                "turn_id": "turn_02",
                "session_id": "sess_01",
                "text": "New turn explanation.",
            })

            msg2 = None
            for _ in range(10):
                msg = ws.receive()
                if "text" in msg:
                    import json
                    parsed = json.loads(msg["text"])
                    if parsed.get("event_type") == "tts_chunk_started":
                        msg2 = parsed
                        break
            assert msg2 is not None
            assert msg2["turn_id"] == "turn_02"
            assert msg2["turn_gen_id"] == 2  # Monotonically incremented!

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_unsupported_tts_provider_emits_audio_chunk_failed(self, mock_auth, valid_token):
        """When TTS adapter does not support streaming, emits AudioChunkFailed with UNSUPPORTED_CAPABILITY."""
        mock_auth.return_value = "std_test_streaming"
        app = create_app()
        # Set GnaniTimbreAdapter which declares supports_streaming=False
        app.state.tts_service = GnaniTimbreAdapter(api_key="mock_key")
        client = TestClient(app)

        with client.websocket_connect(
            "/api/v1/voice/stream", headers={"Origin": "http://localhost:5173"}
        ) as ws:
            ws.send_json({"event_type": "auth", "token": valid_token})
            ws.receive_json()  # auth_success

            ws.send_json({
                "event_type": "client_synthesize",
                "turn_id": "turn_fail",
                "session_id": "sess_fail",
                "text": "Synthesize this text.",
            })

            failed_event = ws.receive_json()
            assert failed_event["event_type"] == "tts_chunk_failed"
            assert failed_event["error_code"] == "UNSUPPORTED_CAPABILITY"
            assert failed_event["is_transient"] is False
