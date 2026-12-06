/**
 * Low-Latency Streaming Audio Player for Bidirectional Voice Interaction.
 *
 * Ingests 32-byte framed binary PCM audio chunks over WebSocket,
 * validates 64-bit turn generation IDs to enforce strict turn fencing,
 * normalizes 16-bit linear PCM to Float32Array samples, and coordinates
 * gapless Web Audio API playback with closed-loop completion acknowledgment.
 */

export const FRAME_MAGIC = 0x41495455; // 'AITU'
export const FRAME_VERSION = 1;
export const HEADER_SIZE_BYTES = 32;
export const CODEC_RAW_PCM = 0x0001;
export const CODEC_WAV = 0x0002;
export const DEFAULT_SAMPLE_RATE = 16000;
export const MAX_PAYLOAD_BYTES = 64 * 1024; // 64 KB

export const FLAG_IS_FINAL_CHUNK = 0x0001;
export const FLAG_IS_SENTENCE_END = 0x0002;
export const FLAG_IS_FIRST_CHUNK = 0x0004;

export interface AudioFrameHeader {
  magic: number;
  version: number;
  headerSize: number;
  codecId: number;
  sampleRate: number;
  channels: number;
  bitDepth: number;
  flags: number;
  turnGenId: bigint;
  sentenceIndex: number;
  chunkInSentence: number;
  payloadLen: number;
  isFinalChunk: boolean;
  isSentenceEnd: boolean;
  isFirstChunk: boolean;
}

export interface UnpackedAudioFrame {
  header: AudioFrameHeader;
  pcmBytes: Uint8Array;
  floatSamples: Float32Array<ArrayBuffer>;
}

export interface PlaybackCompletionEvent {
  event_type: 'client_playback_completed';
  turn_id: string;
  session_id: string;
  turn_gen_id: string; // Serialized string for 64-bit uint
  total_played_ms: number;
  timestamp: number;
}

export interface StreamingAudioPlayerOptions {
  audioContext?: AudioContext;
  onPlaybackComplete?: (event: PlaybackCompletionEvent) => void;
  onPlaybackCompleted?: (event: PlaybackCompletionEvent) => void;
  onPlaybackStarted?: (turnId: string, turnGenId: bigint) => void;
  onFrameDropped?: (reason: string, turnGenId: bigint, activeGenId: bigint | null) => void;
  onError?: (error: Error) => void;
}

/**
 * Unpacks and strictly validates a 32-byte binary audio frame from an ArrayBuffer.
 * Throws an Error with explicit rejection code on malformed or invalid headers.
 */
export function unpackAudioFrame(buffer: ArrayBuffer): UnpackedAudioFrame {
  if (buffer.byteLength < HEADER_SIZE_BYTES) {
    throw new Error(`INVALID_HEADER_SIZE: Buffer length ${buffer.byteLength} is less than ${HEADER_SIZE_BYTES} bytes`);
  }

  const view = new DataView(buffer);

  const magic = view.getUint32(0, false);
  if (magic !== FRAME_MAGIC) {
    throw new Error(`INVALID_FRAME_MAGIC: Expected 0x${FRAME_MAGIC.toString(16)}, got 0x${magic.toString(16)}`);
  }

  const version = view.getUint16(4, false);
  if (version !== FRAME_VERSION) {
    throw new Error(`UNSUPPORTED_FRAME_VERSION: Version ${version} not supported (expected ${FRAME_VERSION})`);
  }

  const headerSize = view.getUint16(6, false);
  if (headerSize !== HEADER_SIZE_BYTES) {
    throw new Error(`INVALID_HEADER_SIZE: Header declared size ${headerSize} != ${HEADER_SIZE_BYTES}`);
  }

  const codecId = view.getUint16(8, false);
  if (codecId !== CODEC_RAW_PCM && codecId !== CODEC_WAV) {
    throw new Error(`UNSUPPORTED_CODEC: Codec ID 0x${codecId.toString(16)} not supported`);
  }

  const sampleRate = view.getUint16(10, false);
  if (sampleRate !== DEFAULT_SAMPLE_RATE) {
    throw new Error(`UNSUPPORTED_SAMPLE_RATE: Sample rate ${sampleRate} Hz not supported (expected ${DEFAULT_SAMPLE_RATE})`);
  }

  const channels = view.getUint8(12);
  const bitDepth = view.getUint8(13);
  const flags = view.getUint16(14, false);
  const turnGenId = view.getBigUint64(16, false);
  const sentenceIndex = view.getUint16(24, false);
  const chunkInSentence = view.getUint16(26, false);
  const payloadLen = view.getUint32(28, false);

  if (payloadLen > MAX_PAYLOAD_BYTES) {
    throw new Error(`INVALID_FRAME_SIZE: Payload length ${payloadLen} exceeds maximum ${MAX_PAYLOAD_BYTES} bytes`);
  }

  const expectedTotalLen = HEADER_SIZE_BYTES + payloadLen;
  if (buffer.byteLength !== expectedTotalLen) {
    throw new Error(
      `PAYLOAD_LENGTH_MISMATCH: Declared payload length ${payloadLen} (+32 = ${expectedTotalLen}) != buffer size ${buffer.byteLength}`
    );
  }

  const isFinalChunk = (flags & FLAG_IS_FINAL_CHUNK) !== 0;
  const isSentenceEnd = (flags & FLAG_IS_SENTENCE_END) !== 0;
  const isFirstChunk = (flags & FLAG_IS_FIRST_CHUNK) !== 0;

  const header: AudioFrameHeader = {
    magic,
    version,
    headerSize,
    codecId,
    sampleRate,
    channels,
    bitDepth,
    flags,
    turnGenId,
    sentenceIndex,
    chunkInSentence,
    payloadLen,
    isFinalChunk,
    isSentenceEnd,
    isFirstChunk,
  };

  const pcmBytes = new Uint8Array(buffer, HEADER_SIZE_BYTES, payloadLen);

  // Normalize 16-bit signed PCM (LE) to Float32 [-1.0, 1.0]
  const sampleCount = Math.floor(payloadLen / 2);
  const int16View = new Int16Array(buffer, HEADER_SIZE_BYTES, sampleCount);
  const floatSamples: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(sampleCount * 4));
  for (let i = 0; i < sampleCount; i++) {
    floatSamples[i] = int16View[i] / 32768.0;
  }

  return { header, pcmBytes, floatSamples };
}

/**
 * Browser Streaming Audio Player coordinating Web Audio API scheduling,
 * turn fencing suppression, and playback completion acknowledgment.
 */
export class StreamingAudioPlayer {
  private audioCtx: AudioContext | null = null;
  private activeTurnId: string | null = null;
  private activeSessionId: string | null = null;
  private activeTurnGenId: bigint | null = null;
  private interruptedTurnGenIds: Set<bigint> = new Set();
  private isDestroyed: boolean = false;

  private nextStartTime: number = 0;
  private totalPlayedDurationSec: number = 0;
  private hasPendingFinalChunk: boolean = false;
  private activeSources: AudioBufferSourceNode[] = [];
  private completionTimer: ReturnType<typeof setTimeout> | null = null;

  public onPlaybackCompleted?: (event: PlaybackCompletionEvent) => void;
  public onPlaybackStarted?: (turnId: string, turnGenId: bigint) => void;
  public onFrameDropped?: (reason: string, turnGenId: bigint, activeGenId: bigint | null) => void;
  public onError?: (error: Error) => void;

  constructor(audioContextOrOptions?: AudioContext | StreamingAudioPlayerOptions) {
    if (audioContextOrOptions) {
      if (
        typeof (audioContextOrOptions as AudioContext).createBuffer === 'function' ||
        'destination' in audioContextOrOptions
      ) {
        this.audioCtx = audioContextOrOptions as AudioContext;
      } else {
        const opts = audioContextOrOptions as StreamingAudioPlayerOptions;
        if (opts.audioContext) {
          this.audioCtx = opts.audioContext;
        }
        this.onPlaybackCompleted = opts.onPlaybackCompleted || opts.onPlaybackComplete;
        this.onPlaybackStarted = opts.onPlaybackStarted;
        this.onFrameDropped = opts.onFrameDropped;
        this.onError = opts.onError;
      }
    }
  }

  /**
   * Initialize or resume the Web Audio API AudioContext. Safe across repeated calls and reinitialization.
   */
  public async initialize(): Promise<void> {
    this.isDestroyed = false;
    try {
      const ctx = this.getAudioContext();
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        await ctx.resume();
      }
    } catch (err: any) {
      const error = err instanceof Error ? err : new Error(String(err));
      this.onError?.(error);
      throw error;
    }
  }

  /**
   * Initialize or retrieve the active Web Audio API AudioContext.
   */
  public getAudioContext(): AudioContext {
    if (!this.audioCtx || this.audioCtx.state === 'closed') {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      this.audioCtx = new AudioCtx({ sampleRate: DEFAULT_SAMPLE_RATE });
    }
    return this.audioCtx;
  }

  /**
   * Start a new audio turn. Flushes any prior audio, registers active generation ID.
   */
  public startTurn(turnId: string, sessionId: string, turnGenId: bigint): void {
    if (this.isDestroyed || this.interruptedTurnGenIds.has(turnGenId)) {
      return;
    }
    this.flush();
    this.activeTurnId = turnId;
    this.activeSessionId = sessionId;
    this.activeTurnGenId = turnGenId;
    this.hasPendingFinalChunk = false;
    this.totalPlayedDurationSec = 0;

    const ctx = this.getAudioContext();
    this.nextStartTime = ctx.currentTime;
    this.onPlaybackStarted?.(turnId, turnGenId);
  }

  /**
   * Compatibility alias invoked by StreamingVoiceSession for inbound binary AITU frames.
   */
  public enqueueFrame(buffer: ArrayBuffer): boolean {
    if (this.isDestroyed) {
      return false;
    }
    try {
      return this.ingestAudioFrame(buffer);
    } catch (err: any) {
      this.onError?.(err instanceof Error ? err : new Error(String(err)));
      return false;
    }
  }

  /**
   * Immediately interrupt active playback, fence against stale chunks for the interrupted turn, and flush audio sources.
   */
  public interrupt(): void {
    if (this.activeTurnGenId !== null) {
      this.interruptedTurnGenIds.add(this.activeTurnGenId);
    }
    this.flush();
  }

  /**
   * Returns true while audio buffer sources are actively scheduled or playing.
   */
  public isPlayingAudio(): boolean {
    return this.activeSources.length > 0;
  }

  /**
   * Ingest and validate a raw binary audio frame from the WebSocket.
   * Returns true if frame was accepted and queued, false if rejected/dropped.
   */
  public ingestAudioFrame(buffer: ArrayBuffer): boolean {
    if (this.isDestroyed) {
      return false;
    }
    const unpacked = unpackAudioFrame(buffer);
    const { header, floatSamples } = unpacked;

    // Reject chunks belonging to explicitly interrupted turn generations
    if (this.interruptedTurnGenIds.has(header.turnGenId)) {
      this.onFrameDropped?.('TURN_INTERRUPTED', header.turnGenId, this.activeTurnGenId);
      return false;
    }

    // Turn fencing: Reject frames from previous or mismatched turn generation IDs
    if (this.activeTurnGenId === null || header.turnGenId !== this.activeTurnGenId) {
      this.onFrameDropped?.('TURN_GEN_ID_MISMATCH', header.turnGenId, this.activeTurnGenId);
      return false;
    }

    if (floatSamples.length === 0) {
      return false;
    }

    const ctx = this.getAudioContext();
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }

    // Create AudioBuffer
    const audioBuffer = ctx.createBuffer(1, floatSamples.length, header.sampleRate);
    audioBuffer.copyToChannel(floatSamples, 0);

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(ctx.destination);

    const now = ctx.currentTime;
    const startTime = Math.max(now, this.nextStartTime);
    source.start(startTime);

    const chunkDuration = floatSamples.length / header.sampleRate;
    this.nextStartTime = startTime + chunkDuration;
    this.totalPlayedDurationSec += chunkDuration;
    this.activeSources.push(source);

    source.onended = () => {
      const idx = this.activeSources.indexOf(source);
      if (idx !== -1) {
        this.activeSources.splice(idx, 1);
      }
      this.checkCompletion();
    };

    if (header.isFinalChunk) {
      this.hasPendingFinalChunk = true;
      this.scheduleCompletionCheck(startTime + chunkDuration);
    }

    return true;
  }

  /**
   * Check if playback of the final chunk has concluded, and emit completion event.
   */
  private checkCompletion(): void {
    if (this.hasPendingFinalChunk && this.activeSources.length === 0) {
      this.emitPlaybackCompleted();
    }
  }

  private scheduleCompletionCheck(endTime: number): void {
    if (this.completionTimer) {
      clearTimeout(this.completionTimer);
    }
    const ctx = this.getAudioContext();
    const delayMs = Math.max(0, (endTime - ctx.currentTime) * 1000) + 50; // 50ms buffer

    this.completionTimer = setTimeout(() => {
      this.checkCompletion();
    }, delayMs);
  }

  private emitPlaybackCompleted(): void {
    if (this.completionTimer) {
      clearTimeout(this.completionTimer);
      this.completionTimer = null;
    }
    if (!this.activeTurnId || !this.activeSessionId || this.activeTurnGenId === null) {
      return;
    }

    const event: PlaybackCompletionEvent = {
      event_type: 'client_playback_completed',
      turn_id: this.activeTurnId,
      session_id: this.activeSessionId,
      turn_gen_id: this.activeTurnGenId.toString(),
      total_played_ms: Math.round(this.totalPlayedDurationSec * 1000),
      timestamp: Date.now() / 1000.0,
    };

    this.hasPendingFinalChunk = false;
    this.onPlaybackCompleted?.(event);
  }

  /**
   * Immediately stops audio hardware rendering, clears buffer queue,
   * cancels timers, and invalidates turn state (barge-in / interruption).
   */
  public flush(): void {
    if (this.completionTimer) {
      clearTimeout(this.completionTimer);
      this.completionTimer = null;
    }

    for (const source of this.activeSources) {
      try {
        source.onended = null;
        source.stop();
        source.disconnect();
      } catch {}
    }
    this.activeSources = [];

    if (this.audioCtx) {
      this.nextStartTime = this.audioCtx.currentTime;
    } else {
      this.nextStartTime = 0;
    }

    this.hasPendingFinalChunk = false;
    this.activeTurnId = null;
    this.activeSessionId = null;
    this.activeTurnGenId = null;
    this.totalPlayedDurationSec = 0;
  }

  /**
   * Stop playback, clear active turn state, and close AudioContext cleanly. Safe across repeated calls.
   */
  public destroy(): void {
    this.isDestroyed = true;
    this.flush();
    this.interruptedTurnGenIds.clear();
    if (this.audioCtx) {
      if (this.audioCtx.state !== 'closed' && typeof this.audioCtx.close === 'function') {
        try {
          const closeResult = this.audioCtx.close();
          if (closeResult && typeof (closeResult as Promise<void>).catch === 'function') {
            (closeResult as Promise<void>).catch(() => {});
          }
        } catch {}
      }
      this.audioCtx = null;
    }
  }

  /**
   * Current active turn ID.
   */
  public get currentTurnId(): string | null {
    return this.activeTurnId;
  }

  /**
   * Current active turn generation ID.
   */
  public get currentTurnGenId(): bigint | null {
    return this.activeTurnGenId;
  }
}
