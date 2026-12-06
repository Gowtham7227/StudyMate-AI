"""
Binary Audio Framing and RIFF WAV Parser for Streaming Voice.
Implements the approved deterministic 32-byte binary frame header,
standards-compliant RIFF subchunk extraction, and raised-cosine envelope smoothing.
"""

import math
import struct
from dataclasses import dataclass
from typing import Tuple, Optional

# Protocol Constants
AITU_MAGIC: int = 0x41495455          # ASCII 'AITU' (AI Tutor Audio Frame - Outbound TTS)
FRAME_MAGIC: int = AITU_MAGIC          # Alias
AITM_MAGIC: int = 0x4149544D          # ASCII 'AITM' (AI Tutor Mic Frame - Inbound Microphone)
MIC_FRAME_MAGIC: int = AITM_MAGIC      # Alias
PROTOCOL_VERSION: int = 0x0001         # Version 1
FRAME_VERSION: int = PROTOCOL_VERSION  # Alias
MIC_PROTOCOL_VERSION: int = 0x0001     # Inbound Mic Protocol Version 1
HEADER_SIZE_BYTES: int = 32            # Exact fixed header size (Outbound TTS)
MIC_HEADER_SIZE_BYTES: int = 24        # Exact fixed header size (Inbound Microphone)
MAX_AUDIO_FRAME_BYTES: int = 64 * 1024 # 64 KB maximum payload

# Codec Identifiers
CODEC_RAW_PCM: int = 0x0001            # 16-bit signed Linear PCM, Little-Endian
CODEC_WAV: int = 0x0002                # Chunked WAV container

# Header Flags Bitmask (Outbound TTS)
FLAG_IS_FINAL_CHUNK: int = 0x0001      # Bit 0: Last audio chunk of the turn
FLAG_IS_SENTENCE_END: int = 0x0002     # Bit 1: Final chunk of the current sentence
FLAG_IS_FIRST_CHUNK: int = 0x0004      # Bit 2: First chunk of the turn

# Outbound TTS struct format string: big-endian, exactly 32 bytes
# >I (4B magic)
#  H (2B version)
#  H (2B header_size)
#  H (2B codec_id)
#  H (2B sample_rate)
#  B (1B channels)
#  B (1B bit_depth)
#  H (2B flags)
#  Q (8B turn_gen_id)
#  H (2B sentence_index)
#  H (2B chunk_in_sentence)
#  I (4B payload_len)
# Total = 4 + 2 + 2 + 2 + 2 + 1 + 1 + 2 + 8 + 2 + 2 + 4 = 32 bytes
HEADER_STRUCT_FORMAT: str = ">IHHHHBBHQHHI"
assert struct.calcsize(HEADER_STRUCT_FORMAT) == 32, "HEADER_STRUCT_FORMAT must be exactly 32 bytes"

# Inbound Microphone struct format string: big-endian, exactly 24 bytes
# >I (4B magic: 'AITM' = 0x4149544D)
#  H (2B version: 0x0001)
#  H (2B codec_id: 0x0001)
#  Q (8B turn_gen_id: uint64)
#  I (4B sequence_number: uint32)
#  I (4B payload_len: uint32)
# Total = 4 + 2 + 2 + 8 + 4 + 4 = 24 bytes
MIC_HEADER_STRUCT_FORMAT: str = ">IHHQII"
assert struct.calcsize(MIC_HEADER_STRUCT_FORMAT) == 24, "MIC_HEADER_STRUCT_FORMAT must be exactly 24 bytes"


@dataclass
class AudioFrameHeader:
    """Header metadata for a streaming binary audio frame."""
    magic: int = AITU_MAGIC
    version: int = PROTOCOL_VERSION
    header_size: int = HEADER_SIZE_BYTES
    codec_id: int = CODEC_RAW_PCM
    sample_rate: int = 16000
    channels: int = 1
    bit_depth: int = 16
    flags: int = 0
    turn_gen_id: int = 0
    sentence_index: int = 0
    chunk_in_sentence: int = 0
    payload_len: int = 0

    @property
    def is_final_chunk(self) -> bool:
        return bool(self.flags & FLAG_IS_FINAL_CHUNK)

    @property
    def is_sentence_end(self) -> bool:
        return bool(self.flags & FLAG_IS_SENTENCE_END)

    @property
    def is_first_chunk(self) -> bool:
        return bool(self.flags & FLAG_IS_FIRST_CHUNK)


def pack_audio_frame(header: AudioFrameHeader, payload: bytes) -> bytes:
    """
    Serialize an AudioFrameHeader and audio payload into a binary frame.
    Enforces payload length validation and exact 32-byte big-endian packing.
    """
    if len(payload) > MAX_AUDIO_FRAME_BYTES:
        raise ValueError(
            f"Payload size {len(payload)} exceeds maximum allowed {MAX_AUDIO_FRAME_BYTES} bytes."
        )
    header_bytes = struct.pack(
        HEADER_STRUCT_FORMAT,
        int(header.magic or 0),
        int(header.version or 0),
        int(header.header_size or 32),
        int(header.codec_id or 1),
        int(header.sample_rate or 16000),
        int(header.channels or 1),
        int(header.bit_depth or 16),
        int(header.flags or 0),
        int(header.turn_gen_id or 0),
        int(header.sentence_index or 0),
        int(header.chunk_in_sentence or 0),
        len(payload),
    )
    return header_bytes + payload


def unpack_audio_frame(data: bytes) -> Tuple[AudioFrameHeader, bytes]:
    """
    Deserialize and validate an incoming binary audio frame.
    Performs strict validation against magic, version, header size, codec, sample rate,
    truncation, oversized payloads, and framing length mismatches.

    Returns:
        Tuple of (AudioFrameHeader, payload_bytes).
    """
    if len(data) < HEADER_SIZE_BYTES:
        raise ValueError(
            f"Frame truncated: received {len(data)} bytes, expected at least {HEADER_SIZE_BYTES} bytes."
        )

    (
        magic,
        version,
        header_size,
        codec_id,
        sample_rate,
        channels,
        bit_depth,
        flags,
        turn_gen_id,
        sentence_index,
        chunk_in_sentence,
        payload_len,
    ) = struct.unpack_from(HEADER_STRUCT_FORMAT, data, 0)

    if magic != AITU_MAGIC:
        raise ValueError(f"Invalid frame magic: 0x{magic:08X} (expected 0x{AITU_MAGIC:08X}).")

    if version != PROTOCOL_VERSION:
        raise ValueError(f"Unsupported frame version: {version} (expected {PROTOCOL_VERSION}).")

    if header_size != HEADER_SIZE_BYTES:
        raise ValueError(f"Invalid header size: {header_size} (expected {HEADER_SIZE_BYTES}).")

    if codec_id not in (CODEC_RAW_PCM, CODEC_WAV):
        raise ValueError(f"Unsupported codec ID: {codec_id}.")

    if sample_rate != 16000:
        raise ValueError(f"Unsupported sample rate: {sample_rate} Hz (expected 16000 Hz).")

    if payload_len > MAX_AUDIO_FRAME_BYTES:
        raise ValueError(f"Oversized audio payload: {payload_len} bytes (max {MAX_AUDIO_FRAME_BYTES}).")

    expected_total_len = HEADER_SIZE_BYTES + payload_len
    if len(data) != expected_total_len:
        raise ValueError(
            f"Framing payload length mismatch: header declares {payload_len} bytes (total {expected_total_len}), "
            f"but received {len(data)} bytes."
        )

    header = AudioFrameHeader(
        magic=magic,
        version=version,
        header_size=header_size,
        codec_id=codec_id,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        flags=flags,
        turn_gen_id=turn_gen_id,
        sentence_index=sentence_index,
        chunk_in_sentence=chunk_in_sentence,
        payload_len=payload_len,
    )
    payload = data[HEADER_SIZE_BYTES:expected_total_len]
    return header, payload


@dataclass
class MicFrameHeader:
    """Header metadata for a 24-byte inbound streaming microphone frame."""
    magic: int = AITM_MAGIC
    version: int = MIC_PROTOCOL_VERSION
    codec_id: int = CODEC_RAW_PCM
    turn_gen_id: int = 0
    sequence_number: int = 0
    payload_len: int = 0


def pack_mic_frame(header: MicFrameHeader, payload: bytes) -> bytes:
    """
    Serialize a MicFrameHeader and audio payload into a 24-byte header binary frame.
    Enforces payload length validation and exact 24-byte big-endian packing (>IHHQII).
    """
    if len(payload) > MAX_AUDIO_FRAME_BYTES:
        raise ValueError(
            f"Mic payload size {len(payload)} exceeds maximum allowed {MAX_AUDIO_FRAME_BYTES} bytes."
        )
    header_bytes = struct.pack(
        MIC_HEADER_STRUCT_FORMAT,
        int(header.magic or AITM_MAGIC),
        int(header.version or MIC_PROTOCOL_VERSION),
        int(header.codec_id or CODEC_RAW_PCM),
        int(header.turn_gen_id or 0),
        int(header.sequence_number or 0),
        len(payload),
    )
    return header_bytes + payload


def unpack_mic_frame(data: bytes) -> Tuple[MicFrameHeader, bytes]:
    """
    Deserialize and validate an incoming 24-byte binary microphone frame.
    Performs strict validation against magic, version, codec, truncation,
    oversized payloads, and payload length mismatches.
    Never silently reinterprets malformed AITM frames as legacy raw PCM.

    Returns:
        Tuple of (MicFrameHeader, payload_bytes).
    """
    if len(data) < MIC_HEADER_SIZE_BYTES:
        raise ValueError(
            f"Mic frame truncated: received {len(data)} bytes, expected at least {MIC_HEADER_SIZE_BYTES} bytes."
        )

    (
        magic,
        version,
        codec_id,
        turn_gen_id,
        sequence_number,
        payload_len,
    ) = struct.unpack_from(MIC_HEADER_STRUCT_FORMAT, data, 0)

    if magic != AITM_MAGIC:
        raise ValueError(f"Invalid mic frame magic: 0x{magic:08X} (expected 0x{AITM_MAGIC:08X}).")

    if version != MIC_PROTOCOL_VERSION:
        raise ValueError(f"Unsupported mic frame version: {version} (expected {MIC_PROTOCOL_VERSION}).")

    if codec_id != CODEC_RAW_PCM:
        raise ValueError(f"Unsupported mic codec ID: {codec_id} (expected {CODEC_RAW_PCM}).")

    if payload_len > MAX_AUDIO_FRAME_BYTES:
        raise ValueError(f"Oversized mic audio payload: {payload_len} bytes (max {MAX_AUDIO_FRAME_BYTES}).")

    expected_total_len = MIC_HEADER_SIZE_BYTES + payload_len
    if len(data) != expected_total_len:
        raise ValueError(
            f"Mic framing payload length mismatch: header declares {payload_len} bytes (total {expected_total_len}), "
            f"but received {len(data)} bytes."
        )

    header = MicFrameHeader(
        magic=magic,
        version=version,
        codec_id=codec_id,
        turn_gen_id=turn_gen_id,
        sequence_number=sequence_number,
        payload_len=payload_len,
    )
    payload = data[MIC_HEADER_SIZE_BYTES:expected_total_len]
    return header, payload


def is_mic_frame(data: bytes) -> bool:
    """Check if the incoming binary buffer begins with AITM magic (0x4149544D)."""
    return len(data) >= 4 and data[:4] == b"AITM"


def unpack_inbound_audio_frame(data: bytes) -> Tuple[Optional[MicFrameHeader], bytes]:
    """
    Parses inbound audio frame with backward compatibility:
    - If buffer starts with 'AITM' (0x4149544D), parses as 24-byte framed MicFrameHeader.
      Any framing errors raise ValueError and are never silently treated as raw PCM.
    - If buffer does not start with 'AITM', treats as legacy unheadered raw PCM (header=None).
    """
    if is_mic_frame(data):
        header, payload = unpack_mic_frame(data)
        return header, payload
    return None, data


def extract_pcm_from_wav(wav_bytes: bytes) -> Tuple[bytes, int, int, int]:
    """
    Standards-compliant dynamic RIFF WAV parser.
    Navigates subchunks dynamically ('fmt ', 'data', 'JUNK', 'LIST', 'bext', etc.)
    without assuming a static 44-byte header.

    Returns:
        (raw_pcm_bytes, sample_rate, channels, bit_depth)
    """
    if len(wav_bytes) < 12:
        raise ValueError("Audio data truncated: shorter than RIFF header (12 bytes).")

    magic, riff_len, wave_id = struct.unpack_from("<4sI4s", wav_bytes, 0)
    if magic != b"RIFF" or wave_id != b"WAVE":
        raise ValueError(f"Invalid WAV file: magic={magic!r}, format={wave_id!r}")

    offset = 12
    fmt_found = False
    sample_rate = 16000
    channels = 1
    bit_depth = 16

    while offset + 8 <= len(wav_bytes):
        chunk_id, chunk_size = struct.unpack_from("<4sI", wav_bytes, offset)
        chunk_data_offset = offset + 8

        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise ValueError(f"Corrupt fmt chunk: size {chunk_size} < 16")
            audio_format, channels, sample_rate, _, _, bit_depth = struct.unpack_from(
                "<HHIIHH", wav_bytes, chunk_data_offset
            )
            if audio_format not in (1, 3):  # 1 = PCM, 3 = IEEE float
                raise ValueError(f"Unsupported WAV audio format code: {audio_format}")
            fmt_found = True

        elif chunk_id == b"data":
            if not fmt_found:
                raise ValueError("Encountered 'data' chunk before 'fmt ' chunk in WAV file.")
            actual_data_len = min(chunk_size, len(wav_bytes) - chunk_data_offset)
            pcm_bytes = wav_bytes[chunk_data_offset : chunk_data_offset + actual_data_len]
            return pcm_bytes, sample_rate, channels, bit_depth

        # RIFF chunks are word-aligned (padded to 2 bytes)
        padded_size = chunk_size + (chunk_size % 2)
        offset = chunk_data_offset + padded_size

    raise ValueError("Valid 'data' chunk not found in WAV stream.")


def apply_raised_cosine_envelope(
    pcm_bytes: bytes,
    fade_in: bool = True,
    fade_out: bool = True,
    sample_rate: int = 16000,
    fade_duration_ms: float = 5.0,
    ramp_duration_ms: Optional[float] = None,
) -> bytes:
    """
    Applies a 5ms raised-cosine cross-fade envelope to raw 16-bit signed PCM audio
    to eliminate boundary phase discontinuities and prevent audible clicks.
    """
    effective_duration = ramp_duration_ms if ramp_duration_ms is not None else fade_duration_ms
    if len(pcm_bytes) % 2 != 0:
        pcm_bytes = pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)]

    total_samples = len(pcm_bytes) // 2
    fade_samples = int(sample_rate * (effective_duration / 1000.0))
    if total_samples < fade_samples * 2:
        return pcm_bytes

    samples = list(struct.unpack(f"<{total_samples}h", pcm_bytes))

    # Apply 5ms fade-in: 0.5 * (1 - cos(pi * n / T))
    if fade_in:
        for n in range(fade_samples):
            factor = 0.5 * (1.0 - math.cos(math.pi * n / fade_samples))
            samples[n] = int(round(samples[n] * factor))

    # Apply 5ms fade-out: 0.5 * (1 + cos(pi * n / T))
    if fade_out:
        for n in range(fade_samples):
            idx = total_samples - fade_samples + n
            factor = 0.5 * (1.0 + math.cos(math.pi * n / fade_samples))
            samples[idx] = int(round(samples[idx] * factor))

    return struct.pack(f"<{total_samples}h", *samples)
