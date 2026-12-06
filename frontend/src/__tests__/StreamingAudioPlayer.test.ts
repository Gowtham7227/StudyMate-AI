import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  StreamingAudioPlayer,
  unpackAudioFrame,
  FRAME_MAGIC,
  FRAME_VERSION,
  HEADER_SIZE_BYTES,
  CODEC_RAW_PCM,
  DEFAULT_SAMPLE_RATE,
  FLAG_IS_FINAL_CHUNK,
  FLAG_IS_SENTENCE_END,
  FLAG_IS_FIRST_CHUNK,
} from '../services/StreamingAudioPlayer';

function createMockFrame(options: {
  magic?: number;
  version?: number;
  headerSize?: number;
  codecId?: number;
  sampleRate?: number;
  flags?: number;
  turnGenId?: bigint;
  sentenceIndex?: number;
  chunkInSentence?: number;
  pcmSamples?: number[];
  payloadLenOverride?: number;
}): ArrayBuffer {
  const {
    magic = FRAME_MAGIC,
    version = FRAME_VERSION,
    headerSize = HEADER_SIZE_BYTES,
    codecId = CODEC_RAW_PCM,
    sampleRate = DEFAULT_SAMPLE_RATE,
    flags = 0,
    turnGenId = 1n,
    sentenceIndex = 0,
    chunkInSentence = 0,
    pcmSamples = [0, 1000, -1000, 2000],
    payloadLenOverride,
  } = options;

  const payloadLen = payloadLenOverride !== undefined ? payloadLenOverride : pcmSamples.length * 2;
  const buffer = new ArrayBuffer(HEADER_SIZE_BYTES + payloadLen);
  const view = new DataView(buffer);

  view.setUint32(0, magic, false);
  view.setUint16(4, version, false);
  view.setUint16(6, headerSize, false);
  view.setUint16(8, codecId, false);
  view.setUint16(10, sampleRate, false);
  view.setUint8(12, 1); // channels
  view.setUint8(13, 16); // bit depth
  view.setUint16(14, flags, false);
  view.setBigUint64(16, turnGenId, false);
  view.setUint16(24, sentenceIndex, false);
  view.setUint16(26, chunkInSentence, false);
  view.setUint32(28, payloadLen, false);

  if (payloadLenOverride === undefined) {
    const int16View = new Int16Array(buffer, HEADER_SIZE_BYTES, pcmSamples.length);
    for (let i = 0; i < pcmSamples.length; i++) {
      int16View[i] = pcmSamples[i];
    }
  }

  return buffer;
}

describe('StreamingAudioPlayer & Binary Framing', () => {
  it('correctly unpacks valid 32-byte binary frame and normalizes PCM samples', () => {
    const samples = [0, 16384, -16384, 32767, -32768];
    const frame = createMockFrame({
      turnGenId: 42n,
      sentenceIndex: 1,
      chunkInSentence: 2,
      flags: FLAG_IS_FIRST_CHUNK | FLAG_IS_SENTENCE_END,
      pcmSamples: samples,
    });

    const unpacked = unpackAudioFrame(frame);
    expect(unpacked.header.magic).toBe(FRAME_MAGIC);
    expect(unpacked.header.version).toBe(FRAME_VERSION);
    expect(unpacked.header.headerSize).toBe(32);
    expect(unpacked.header.codecId).toBe(CODEC_RAW_PCM);
    expect(unpacked.header.sampleRate).toBe(16000);
    expect(unpacked.header.channels).toBe(1);
    expect(unpacked.header.bitDepth).toBe(16);
    expect(unpacked.header.turnGenId).toBe(42n);
    expect(unpacked.header.sentenceIndex).toBe(1);
    expect(unpacked.header.chunkInSentence).toBe(2);
    expect(unpacked.header.isFirstChunk).toBe(true);
    expect(unpacked.header.isSentenceEnd).toBe(true);
    expect(unpacked.header.isFinalChunk).toBe(false);

    expect(unpacked.floatSamples.length).toBe(5);
    expect(unpacked.floatSamples[0]).toBeCloseTo(0.0, 4);
    expect(unpacked.floatSamples[1]).toBeCloseTo(0.5, 4);
    expect(unpacked.floatSamples[2]).toBeCloseTo(-0.5, 4);
    expect(unpacked.floatSamples[3]).toBeCloseTo(32767 / 32768, 4);
    expect(unpacked.floatSamples[4]).toBeCloseTo(-1.0, 4);
  });

  it('rejects frame with buffer length < 32 bytes', () => {
    const shortBuffer = new ArrayBuffer(24);
    expect(() => unpackAudioFrame(shortBuffer)).toThrow(/INVALID_HEADER_SIZE/);
  });

  it('rejects frame with invalid magic sync word', () => {
    const badMagic = createMockFrame({ magic: 0xdeadbeef });
    expect(() => unpackAudioFrame(badMagic)).toThrow(/INVALID_FRAME_MAGIC/);
  });

  it('rejects frame with unsupported version', () => {
    const badVersion = createMockFrame({ version: 99 });
    expect(() => unpackAudioFrame(badVersion)).toThrow(/UNSUPPORTED_FRAME_VERSION/);
  });

  it('rejects frame with unsupported sample rate', () => {
    const badRate = createMockFrame({ sampleRate: 44100 });
    expect(() => unpackAudioFrame(badRate)).toThrow(/UNSUPPORTED_SAMPLE_RATE/);
  });

  it('rejects frame with payload length mismatch', () => {
    // Buffer has 8 bytes of audio (40 bytes total), but header claims 100 bytes
    const frame = createMockFrame({});
    const view = new DataView(frame);
    view.setUint32(28, 100, false); // declared 100 bytes != 8 actual payload bytes
    expect(() => unpackAudioFrame(frame)).toThrow(/PAYLOAD_LENGTH_MISMATCH/);
  });

  describe('Turn Fencing & Playback Lifecycle', () => {
    let mockContext: any;
    let mockSource: any;
    let player: StreamingAudioPlayer;

    beforeEach(() => {
      mockSource = {
        buffer: null,
        connect: vi.fn(),
        disconnect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        onended: null,
      };

      mockContext = {
        currentTime: 10.0,
        state: 'running',
        createBuffer: vi.fn().mockReturnValue({
          copyToChannel: vi.fn(),
        }),
        createBufferSource: vi.fn().mockReturnValue(mockSource),
        destination: {},
        resume: vi.fn().mockResolvedValue(undefined),
        close: vi.fn().mockResolvedValue(undefined),
      };

      player = new StreamingAudioPlayer(mockContext as unknown as AudioContext);
    });

    it('accepts frames matching active turn generation ID', () => {
      player.startTurn('turn_001', 'sess_001', 5n);
      expect(player.currentTurnId).toBe('turn_001');
      expect(player.currentTurnGenId).toBe(5n);

      const frame = createMockFrame({ turnGenId: 5n });
      const accepted = player.ingestAudioFrame(frame);
      expect(accepted).toBe(true);
      expect(mockSource.start).toHaveBeenCalledWith(10.0);
    });

    it('suppresses and drops late chunks from previous turn generation ID', () => {
      const dropSpy = vi.fn();
      player.onFrameDropped = dropSpy;

      player.startTurn('turn_002', 'sess_001', 10n);

      // Stale frame from generation 9
      const staleFrame = createMockFrame({ turnGenId: 9n });
      const accepted = player.ingestAudioFrame(staleFrame);

      expect(accepted).toBe(false);
      expect(dropSpy).toHaveBeenCalledWith('TURN_GEN_ID_MISMATCH', 9n, 10n);
      expect(mockSource.start).not.toHaveBeenCalled();
    });

    it('flushes and halts audio immediately on barge-in / cancellation', () => {
      player.startTurn('turn_003', 'sess_001', 15n);
      const frame = createMockFrame({ turnGenId: 15n });
      player.ingestAudioFrame(frame);

      expect(player.currentTurnId).toBe('turn_003');
      player.flush();

      expect(player.currentTurnId).toBeNull();
      expect(player.currentTurnGenId).toBeNull();
      expect(mockSource.stop).toHaveBeenCalled();
      expect(mockSource.disconnect).toHaveBeenCalled();
    });

    it('emits playback completion acknowledgement when final chunk finishes', () => {
      const completionSpy = vi.fn();
      player.onPlaybackCompleted = completionSpy;

      player.startTurn('turn_004', 'sess_001', 20n);
      const finalFrame = createMockFrame({
        turnGenId: 20n,
        flags: FLAG_IS_FINAL_CHUNK,
        pcmSamples: [0, 1, 2, 3],
      });

      player.ingestAudioFrame(finalFrame);
      expect(completionSpy).not.toHaveBeenCalled();

      // Trigger source onended
      mockSource.onended?.();

      expect(completionSpy).toHaveBeenCalledTimes(1);
      const event = completionSpy.mock.calls[0][0];
      expect(event.event_type).toBe('client_playback_completed');
      expect(event.turn_id).toBe('turn_004');
      expect(event.session_id).toBe('sess_001');
      expect(event.turn_gen_id).toBe('20');
      expect(player.isPlayingAudio()).toBe(false);
    });

    it('supports options constructor, repeated initialize(), and resumes suspended AudioContext', async () => {
      const suspendedCtx = {
        ...mockContext,
        state: 'suspended',
        resume: vi.fn().mockImplementation(function (this: any) {
          this.state = 'running';
          return Promise.resolve();
        }),
      };
      (window as any).AudioContext = vi.fn().mockImplementation(function () {
        return suspendedCtx;
      });
      const completeSpy = vi.fn();

      const optsPlayer = new StreamingAudioPlayer({
        onPlaybackComplete: completeSpy,
        onError: vi.fn(),
      });

      await optsPlayer.initialize();
      await optsPlayer.initialize(); // Repeated initialization is safe

      expect((window as any).AudioContext).toHaveBeenCalledTimes(1);
      expect(suspendedCtx.resume).toHaveBeenCalledTimes(1);

      optsPlayer.startTurn('turn_init', 'sess_init', 30n);
      expect(optsPlayer.enqueueFrame(createMockFrame({ turnGenId: 30n, flags: FLAG_IS_FINAL_CHUNK }))).toBe(true);
      expect(optsPlayer.isPlayingAudio()).toBe(true);

      mockSource.onended?.();
      expect(completeSpy).toHaveBeenCalledTimes(1);
      expect(optsPlayer.isPlayingAudio()).toBe(false);
    });

    it('tracks isPlayingAudio accurately, interrupts active playback, and rejects stale interrupted chunks', () => {
      const dropSpy = vi.fn();
      player.onFrameDropped = dropSpy;

      expect(player.isPlayingAudio()).toBe(false);

      player.startTurn('turn_int', 'sess_001', 25n);
      const frame1 = createMockFrame({ turnGenId: 25n, pcmSamples: [100, -100, 200, -200] });
      expect(player.enqueueFrame(frame1)).toBe(true);
      expect(player.isPlayingAudio()).toBe(true);

      // Interrupt halts sources immediately and updates playback state
      player.interrupt();
      expect(player.isPlayingAudio()).toBe(false);
      expect(player.currentTurnId).toBeNull();
      expect(player.currentTurnGenId).toBeNull();
      expect(mockSource.stop).toHaveBeenCalledTimes(1);
      expect(mockSource.disconnect).toHaveBeenCalledTimes(1);

      // Late chunks or late startTurn for interrupted generation 25n are rejected
      expect(player.enqueueFrame(createMockFrame({ turnGenId: 25n }))).toBe(false);
      expect(dropSpy).toHaveBeenCalledWith('TURN_INTERRUPTED', 25n, null);

      player.startTurn('turn_int', 'sess_001', 25n);
      expect(player.currentTurnGenId).toBeNull();
      expect(player.enqueueFrame(createMockFrame({ turnGenId: 25n }))).toBe(false);

      // Subsequent new turn generation 26n plays cleanly
      player.startTurn('turn_next', 'sess_001', 26n);
      expect(player.enqueueFrame(createMockFrame({ turnGenId: 26n }))).toBe(true);
      expect(player.isPlayingAudio()).toBe(true);
    });

    it('cleans up cleanly on repeated destroy() and supports reinitialization', async () => {
      const createdContexts: any[] = [];
      (window as any).AudioContext = vi.fn().mockImplementation(function () {
        const ctx = {
          currentTime: 0,
          state: 'running',
          createBuffer: vi.fn().mockReturnValue({ copyToChannel: vi.fn() }),
          createBufferSource: vi.fn().mockReturnValue(mockSource),
          destination: {},
          resume: vi.fn().mockResolvedValue(undefined),
          close: vi.fn().mockImplementation(function (this: any) {
            this.state = 'closed';
            return Promise.resolve();
          }),
        };
        createdContexts.push(ctx);
        return ctx;
      });

      const lifecyclePlayer = new StreamingAudioPlayer({ onError: vi.fn() });
      await lifecyclePlayer.initialize();
      lifecyclePlayer.startTurn('turn_d1', 'sess_d', 40n);
      expect(lifecyclePlayer.enqueueFrame(createMockFrame({ turnGenId: 40n }))).toBe(true);
      expect(lifecyclePlayer.isPlayingAudio()).toBe(true);

      lifecyclePlayer.destroy();
      lifecyclePlayer.destroy(); // Repeated destroy is safe

      expect(lifecyclePlayer.isPlayingAudio()).toBe(false);
      expect(createdContexts[0].close).toHaveBeenCalledTimes(1);
      // Frames dropped while destroyed
      expect(lifecyclePlayer.enqueueFrame(createMockFrame({ turnGenId: 40n }))).toBe(false);

      // Reinitialize cleanly creates a fresh AudioContext
      await lifecyclePlayer.initialize();
      lifecyclePlayer.startTurn('turn_d2', 'sess_d', 41n);
      expect(createdContexts.length).toBe(2);
      expect(lifecyclePlayer.enqueueFrame(createMockFrame({ turnGenId: 41n }))).toBe(true);
      expect(lifecyclePlayer.isPlayingAudio()).toBe(true);
      lifecyclePlayer.destroy();
    });
  });
});
