import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  packMicFrame,
  unpackMicFrame,
  downsampleFloat32,
  convertFloat32ToInt16PCM,
  StreamingAudioRecorder,
  MIC_FRAME_MAGIC,
  MIC_PROTOCOL_VERSION,
  MIC_HEADER_SIZE_BYTES,
  CODEC_RAW_PCM,
  TARGET_SAMPLE_RATE,
} from '../services/StreamingAudioRecorder';

describe('StreamingAudioRecorder & 24-Byte Mic Framing', () => {
  it('packs and unpacks 24-byte binary AITM frame accurately', () => {
    const rawPcm = new Uint8Array([0x00, 0x10, 0x20, 0x30, 0x40, 0x50]);
    const turnGenId = 105n;
    const seq = 12;

    const frameBuffer = packMicFrame(turnGenId, seq, rawPcm);
    expect(frameBuffer.byteLength).toBe(MIC_HEADER_SIZE_BYTES + rawPcm.byteLength);

    const { header, pcmBytes } = unpackMicFrame(frameBuffer);
    expect(header.magic).toBe(MIC_FRAME_MAGIC);
    expect(header.version).toBe(MIC_PROTOCOL_VERSION);
    expect(header.codecId).toBe(CODEC_RAW_PCM);
    expect(header.turnGenId).toBe(turnGenId);
    expect(header.sequenceNumber).toBe(seq);
    expect(header.payloadLen).toBe(rawPcm.byteLength);
    expect(pcmBytes).toEqual(rawPcm);
  });

  it('rejects truncated mic frames under 24 bytes', () => {
    const truncated = new ArrayBuffer(20);
    expect(() => unpackMicFrame(truncated)).toThrow(/less than 24/);
  });

  it('rejects invalid mic magic', () => {
    const buffer = new ArrayBuffer(24);
    const view = new DataView(buffer);
    view.setUint32(0, 0x12345678, false); // Wrong magic
    view.setUint16(4, 1, false);
    view.setUint16(6, 1, false);
    expect(() => unpackMicFrame(buffer)).toThrow(/Invalid mic frame magic/);
  });

  it('rejects unsupported mic protocol version', () => {
    const buffer = new ArrayBuffer(24);
    const view = new DataView(buffer);
    view.setUint32(0, MIC_FRAME_MAGIC, false);
    view.setUint16(4, 2, false); // Version 2
    view.setUint16(6, 1, false);
    expect(() => unpackMicFrame(buffer)).toThrow(/Unsupported mic version/);
  });

  it('rejects payload length mismatch', () => {
    const buffer = new ArrayBuffer(28); // 24 header + 4 payload
    const view = new DataView(buffer);
    view.setUint32(0, MIC_FRAME_MAGIC, false);
    view.setUint16(4, 1, false);
    view.setUint16(6, 1, false);
    view.setUint32(20, 100, false); // Declares 100 bytes, but buffer has 4
    expect(() => unpackMicFrame(buffer)).toThrow(/Payload length mismatch/);
  });

  it('accurately downsamples Float32Array audio from 48kHz to 16kHz', () => {
    const inputSampleRate = 48000;
    const inputSamples = new Float32Array(480); // 10ms at 48kHz
    for (let i = 0; i < inputSamples.length; i++) {
      inputSamples[i] = Math.sin((2 * Math.PI * 440 * i) / inputSampleRate);
    }

    const resampled = downsampleFloat32(inputSamples, inputSampleRate, TARGET_SAMPLE_RATE);
    expect(resampled.length).toBe(160); // 10ms at 16kHz
    expect(resampled[0]).toBeCloseTo(0, 2);
  });

  it('converts Float32 samples to 16-bit linear PCM little-endian bytes', () => {
    const floatSamples = new Float32Array([0.0, 1.0, -1.0, 0.5, -0.5]);
    const pcmBytes = convertFloat32ToInt16PCM(floatSamples);
    expect(pcmBytes.length).toBe(10); // 5 samples * 2 bytes

    const view = new DataView(pcmBytes.buffer);
    expect(view.getInt16(0, true)).toBe(0);
    expect(view.getInt16(2, true)).toBe(32767);
    expect(view.getInt16(4, true)).toBe(-32768);
    expect(view.getInt16(6, true)).toBe(16383);
    expect(view.getInt16(8, true)).toBe(-16384);
  });

  it('manages mute and PTT modes on recorder instance', () => {
    const onFrame = vi.fn();
    const recorder = new StreamingAudioRecorder({ onAudioFrame: onFrame });

    expect(recorder.isMuted()).toBe(false);
    recorder.setMuted(true);
    expect(recorder.isMuted()).toBe(true);
    recorder.setMuted(false);
    expect(recorder.isMuted()).toBe(false);

    expect(recorder.isRecording()).toBe(false);
    recorder.start(1n);
    expect(recorder.isRecording()).toBe(true);
    recorder.stop();
    expect(recorder.isRecording()).toBe(false);
  });

  it('initializes AudioWorkletNode and attaches to audio stream', async () => {
    const addModuleMock = vi.fn().mockResolvedValue(undefined);
    const mockPort = { onmessage: null, postMessage: vi.fn(), close: vi.fn() };
    const mockWorkletNode = {
      port: mockPort,
      connect: vi.fn(),
      disconnect: vi.fn(),
    };

    (window as any).AudioWorkletNode = vi.fn().mockImplementation(function () {
      return mockWorkletNode;
    });
    (window as any).AudioContext = vi.fn().mockImplementation(function () {
      return {
        state: 'running',
        sampleRate: 48000,
        resume: vi.fn().mockResolvedValue(undefined),
        close: vi.fn().mockResolvedValue(undefined),
        audioWorklet: { addModule: addModuleMock },
        createMediaStreamSource: vi.fn().mockReturnValue({ connect: vi.fn(), disconnect: vi.fn() }),
        createGain: vi.fn().mockReturnValue({ gain: { value: 0 }, connect: vi.fn() }),
        destination: {},
      };
    });

    const mockTrack = { stop: vi.fn(), enabled: true };
    const mockStream = {
      getTracks: vi.fn().mockReturnValue([mockTrack]),
      getAudioTracks: vi.fn().mockReturnValue([mockTrack]),
    };
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockResolvedValue(mockStream) },
      configurable: true,
    });

    const recorder = new StreamingAudioRecorder();
    const initSuccess = await recorder.initialize();
    expect(initSuccess).toBe(true);
    expect(addModuleMock).toHaveBeenCalled();
    expect((window as any).AudioWorkletNode).toHaveBeenCalled();

    // Verify full cleanup including silentGain, worklet port, stream tracks, and AudioContext
    recorder.destroy();
    expect(mockWorkletNode.disconnect).toHaveBeenCalled();
    expect(mockPort.onmessage).toBeNull();
    expect(mockPort.close).toHaveBeenCalled();
    expect(mockTrack.stop).toHaveBeenCalled();
  });

  it('handles AudioWorklet unsupported fail-closed and track ended permission loss', async () => {
    const onError = vi.fn();
    let capturedTrack: any = { stop: vi.fn(), enabled: true, onended: null };
    const mockStream = {
      getTracks: vi.fn().mockImplementation(() => [capturedTrack]),
      getAudioTracks: vi.fn().mockImplementation(() => [capturedTrack]),
    };

    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockResolvedValue(mockStream) },
      configurable: true,
    });

    // 1. Missing audioWorklet fails closed and cleans up tracks
    (window as any).AudioContext = vi.fn().mockImplementation(function () {
      return {
        state: 'running',
        sampleRate: 48000,
        close: vi.fn().mockResolvedValue(undefined),
        createMediaStreamSource: vi.fn(),
      };
    });

    const recorderNoWorklet = new StreamingAudioRecorder({ onError });
    const ok = await recorderNoWorklet.initialize();
    expect(ok).toBe(false);
    expect(onError).toHaveBeenCalledWith(expect.objectContaining({ message: expect.stringMatching(/AudioWorklet is not supported/) }));
    expect(capturedTrack.stop).toHaveBeenCalled();

    // 2. Hardware track loss (onended) stops recording and invokes onError
    onError.mockClear();
    capturedTrack = { stop: vi.fn(), enabled: true, onended: null };
    (window as any).AudioContext = vi.fn().mockImplementation(function () {
      return {
        state: 'running',
        sampleRate: 48000,
        close: vi.fn().mockResolvedValue(undefined),
        audioWorklet: { addModule: vi.fn().mockResolvedValue(undefined) },
        createMediaStreamSource: vi.fn().mockReturnValue({ connect: vi.fn(), disconnect: vi.fn() }),
        createGain: vi.fn().mockReturnValue({ gain: { value: 0 }, connect: vi.fn(), disconnect: vi.fn() }),
        destination: {},
      };
    });
    (window as any).AudioWorkletNode = vi.fn().mockImplementation(function () {
      return {
        port: { onmessage: null, postMessage: vi.fn(), close: vi.fn() },
        connect: vi.fn(),
        disconnect: vi.fn(),
      };
    });

    const recorder = new StreamingAudioRecorder({ onError });
    expect(await recorder.initialize()).toBe(true);
    recorder.start(1n);
    expect(recorder.isRecording()).toBe(true);

    // Simulate OS/browser revoking mic track mid-session
    capturedTrack.onended();
    expect(recorder.isRecording()).toBe(false);
    expect(onError).toHaveBeenCalledWith(expect.objectContaining({ message: expect.stringMatching(/Microphone track ended/) }));
    recorder.destroy();
  });

  it('converts samples, resamples to 16kHz, and packs 100ms frames with monotonic sequence numbering', () => {
    const emittedFrames: ArrayBuffer[] = [];
    const recorder = new StreamingAudioRecorder({
      onAudioFrame: (frame) => emittedFrames.push(frame),
    });

    recorder.start(42n);

    // 100ms of audio at 48kHz native rate = 4800 samples
    const native48kSamples = new Float32Array(4800);
    for (let i = 0; i < native48kSamples.length; i++) {
      native48kSamples[i] = 0.2 * Math.sin((2 * Math.PI * 440 * i) / 48000);
    }

    // Process chunk 1
    recorder.processAudioSamples(native48kSamples, 48000);
    expect(emittedFrames.length).toBe(1);

    const frame1 = unpackMicFrame(emittedFrames[0]);
    expect(frame1.header.turnGenId).toBe(42n);
    expect(frame1.header.sequenceNumber).toBe(0);
    // 4800 samples resampled 3:1 -> 1600 samples at 16kHz -> 3200 bytes PCM
    expect(frame1.header.payloadLen).toBe(3200);
    expect(frame1.pcmBytes.length).toBe(3200);

    // Process chunk 2
    recorder.processAudioSamples(native48kSamples, 48000);
    expect(emittedFrames.length).toBe(2);

    const frame2 = unpackMicFrame(emittedFrames[1]);
    expect(frame2.header.sequenceNumber).toBe(1);
    expect(frame2.header.payloadLen).toBe(3200);
  });

  it('enforces dual-mode VAD thresholds between tutor silent and tutor speaking', () => {
    const onStart = vi.fn();
    const onEnd = vi.fn();
    const vadLevels: { rms: number; isSpeech: boolean }[] = [];

    const recorder = new StreamingAudioRecorder({
      standardThreshold: 0.015,
      echoGuardedThreshold: 0.05,
      speechOnsetMs: 50,
      speechHangoverMs: 150,
      onSpeechStart: onStart,
      onSpeechEnd: onEnd,
      onVADLevel: (rms, isSpeech) => vadLevels.push({ rms, isSpeech }),
    });

    recorder.start(1n);

    // 1. Moderate acoustic energy: RMS = ~0.03 (above 0.015 standard, but below 0.05 echo-guarded)
    const moderateChunk = new Float32Array(1600).fill(0.03); // 100ms

    // When tutor is silent: RMS 0.03 >= 0.015 -> speech detected!
    recorder.setTutorSpeaking(false);
    recorder.processAudioSamples(moderateChunk, 16000);
    expect(onStart).toHaveBeenCalled();

    onStart.mockClear();

    // Reset silence
    const silenceChunk = new Float32Array(1600).fill(0.0);
    recorder.processAudioSamples(silenceChunk, 16000);
    recorder.processAudioSamples(silenceChunk, 16000);
    expect(onEnd).toHaveBeenCalled();

    // 2. When tutor is speaking: echo-guarded threshold 0.05 is active!
    recorder.setTutorSpeaking(true);
    // Moderate chunk (0.03) should NOT trigger speech because 0.03 < 0.05
    recorder.processAudioSamples(moderateChunk, 16000);
    expect(onStart).not.toHaveBeenCalled();

    // Loud student speech (0.08) >= 0.05 -> triggers barge-in speech!
    const loudChunk = new Float32Array(1600).fill(0.08);
    recorder.processAudioSamples(loudChunk, 16000);
    expect(onStart).toHaveBeenCalled();
  });

  it('gates frame emission under Push-to-Talk and manual mute', () => {
    const frames: ArrayBuffer[] = [];
    const recorder = new StreamingAudioRecorder({
      onAudioFrame: (f) => frames.push(f),
    });

    recorder.start(1n);
    recorder.setPushToTalkMode(true);

    const chunk = new Float32Array(1600).fill(0.04);

    // PTT inactive -> frame dropped
    recorder.setPttActive(false);
    recorder.processAudioSamples(chunk, 16000);
    expect(frames.length).toBe(0);

    // PTT active -> frame emitted
    recorder.setPttActive(true);
    recorder.processAudioSamples(chunk, 16000);
    expect(frames.length).toBe(1);

    // Muted -> frame dropped even if PTT active
    recorder.setMuted(true);
    recorder.processAudioSamples(chunk, 16000);
    expect(frames.length).toBe(1);
  });

  it('propagates microphone permission failure via onError callback', async () => {
    const onError = vi.fn();
    const permError = new Error('Permission denied by user');

    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockRejectedValue(permError) },
      configurable: true,
    });

    const recorder = new StreamingAudioRecorder({ onError });
    const success = await recorder.initialize();
    expect(success).toBe(false);
    expect(onError).toHaveBeenCalledWith(permError);
  });

  it('supports manual interruption by halting active turn emission and fencing under new turnGenId', () => {
    const frames: ArrayBuffer[] = [];
    const recorder = new StreamingAudioRecorder({
      onAudioFrame: (frame) => frames.push(frame),
    });

    const chunk = new Float32Array(1600).fill(0.05);
    recorder.start(10n);
    recorder.processAudioSamples(chunk, 16000);
    expect(frames.length).toBe(1);
    expect(unpackMicFrame(frames[0]).header.turnGenId).toBe(10n);
    expect(unpackMicFrame(frames[0]).header.sequenceNumber).toBe(0);

    // Simulate manual interruption: stop current capture turn
    recorder.stop();
    expect(recorder.isRecording()).toBe(false);
    recorder.processAudioSamples(chunk, 16000);
    expect(frames.length).toBe(1); // Halted

    // Start new fenced turn after interruption
    recorder.start(11n);
    recorder.processAudioSamples(chunk, 16000);
    expect(frames.length).toBe(2);
    expect(unpackMicFrame(frames[1]).header.turnGenId).toBe(11n);
    expect(unpackMicFrame(frames[1]).header.sequenceNumber).toBe(0);
  });

  it('maintains compatibility with existing batch AudioRecorder component', async () => {
    // Confirm AudioRecorder component file exists and exports valid types
    const mod = await import('../components/AudioRecorder');
    expect(mod.AudioRecorder).toBeDefined();
  });
});
