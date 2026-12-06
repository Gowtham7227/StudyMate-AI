/**
 * Low-Latency Streaming Audio Recorder for Full-Duplex Voice Interaction.
 *
 * Captures microphone audio using Web Audio API with echoCancellation and noiseSuppression,
 * resamples from native AudioContext sample rate to 16,000 Hz 16-bit linear PCM,
 * packs chunks into the approved 24-byte 'AITM' binary frame header,
 * and coordinates dual-mode energy-based Voice Activity Detection (VAD):
 * - Standard threshold when tutor is silent.
 * - Echo-guarded threshold when tutor is speaking to avoid acoustic feedback.
 */

export const MIC_FRAME_MAGIC = 0x4149544D; // 'AITM'
export const MIC_PROTOCOL_VERSION = 1;
export const MIC_HEADER_SIZE_BYTES = 24;
export const CODEC_RAW_PCM = 0x0001;
export const TARGET_SAMPLE_RATE = 16000;
export const MAX_AUDIO_FRAME_BYTES = 64 * 1024; // 64 KB
export const MIC_WORKLET_PROCESSOR_NAME = 'aitutor-mic-processor';

/**
 * AudioWorkletProcessor definition loaded into AudioWorkletGlobalScope.
 * Accumulates input samples into ~100ms frames (sampleRate * 0.1) and posts Float32Array chunks to the main thread.
 */
export const MIC_WORKLET_CODE = `
class MicAudioProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const durationMs = (options && options.processorOptions && options.processorOptions.chunkDurationMs) || 100;
    this.targetChunkSize = Math.floor(sampleRate * (durationMs / 1000)) || 1600;
    this.buffer = new Float32Array(this.targetChunkSize);
    this.bufferIndex = 0;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }
    const channelData = input[0];
    if (!channelData || channelData.length === 0) {
      return true;
    }

    for (let i = 0; i < channelData.length; i++) {
      this.buffer[this.bufferIndex++] = channelData[i];
      if (this.bufferIndex >= this.targetChunkSize) {
        this.port.postMessage(this.buffer.slice(0, this.targetChunkSize));
        this.bufferIndex = 0;
      }
    }
    return true;
  }
}
registerProcessor('${MIC_WORKLET_PROCESSOR_NAME}', MicAudioProcessor);
`;

export interface MicFrameHeader {
  magic: number;
  version: number;
  codecId: number;
  turnGenId: bigint;
  sequenceNumber: number;
  payloadLen: number;
}

export interface RecorderOptions {
  onAudioFrame?: (frame: ArrayBuffer) => void;
  onSpeechStart?: () => void;
  onSpeechEnd?: () => void;
  onVADLevel?: (rms: number, isSpeech: boolean) => void;
  onError?: (error: Error) => void;
  sampleRate?: number;
  chunkDurationMs?: number;
  standardThreshold?: number; // RMS threshold when tutor is silent (default 0.015)
  echoGuardedThreshold?: number; // RMS threshold when tutor is speaking (default 0.05)
  speechOnsetMs?: number; // Duration above threshold before speech start (default 150ms)
  speechHangoverMs?: number; // Duration of silence before speech end (default 800ms)
}

/**
 * Packs raw 16-bit signed linear PCM into a 24-byte binary AITM frame.
 */
export function packMicFrame(
  turnGenId: bigint,
  sequenceNumber: number,
  pcmBytes: Uint8Array
): ArrayBuffer {
  if (pcmBytes.byteLength > MAX_AUDIO_FRAME_BYTES) {
    throw new Error(`Payload size ${pcmBytes.byteLength} exceeds maximum allowed ${MAX_AUDIO_FRAME_BYTES} bytes`);
  }

  const totalLength = MIC_HEADER_SIZE_BYTES + pcmBytes.byteLength;
  const buffer = new ArrayBuffer(totalLength);
  const view = new DataView(buffer);

  // Offset 0: 4B Magic (AITM = 0x4149544D)
  view.setUint32(0, MIC_FRAME_MAGIC, false);
  // Offset 4: 2B Version (0x0001)
  view.setUint16(4, MIC_PROTOCOL_VERSION, false);
  // Offset 6: 2B Codec ID (0x0001 Linear PCM)
  view.setUint16(6, CODEC_RAW_PCM, false);
  // Offset 8: 8B Turn Generation ID (uint64)
  view.setBigUint64(8, turnGenId, false);
  // Offset 16: 4B Sequence Number (uint32)
  view.setUint32(16, sequenceNumber, false);
  // Offset 20: 4B Payload Length (uint32)
  view.setUint32(20, pcmBytes.byteLength, false);

  // Offset 24: Audio Payload
  new Uint8Array(buffer, MIC_HEADER_SIZE_BYTES).set(pcmBytes);

  return buffer;
}

/**
 * Unpacks and strictly validates a 24-byte binary AITM frame.
 */
export function unpackMicFrame(buffer: ArrayBuffer): { header: MicFrameHeader; pcmBytes: Uint8Array } {
  if (buffer.byteLength < MIC_HEADER_SIZE_BYTES) {
    throw new Error(`Buffer length ${buffer.byteLength} less than ${MIC_HEADER_SIZE_BYTES}`);
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, false);
  if (magic !== MIC_FRAME_MAGIC) {
    throw new Error(`Invalid mic frame magic: 0x${magic.toString(16)} (expected 0x${MIC_FRAME_MAGIC.toString(16)})`);
  }
  const version = view.getUint16(4, false);
  if (version !== MIC_PROTOCOL_VERSION) {
    throw new Error(`Unsupported mic version: ${version} (expected ${MIC_PROTOCOL_VERSION})`);
  }
  const codecId = view.getUint16(6, false);
  if (codecId !== CODEC_RAW_PCM) {
    throw new Error(`Unsupported mic codec: ${codecId} (expected ${CODEC_RAW_PCM})`);
  }
  const turnGenId = view.getBigUint64(8, false);
  const sequenceNumber = view.getUint32(16, false);
  const payloadLen = view.getUint32(20, false);

  if (buffer.byteLength !== MIC_HEADER_SIZE_BYTES + payloadLen) {
    throw new Error(`Payload length mismatch: expected ${payloadLen}, buffer has ${buffer.byteLength - MIC_HEADER_SIZE_BYTES}`);
  }

  const pcmBytes = new Uint8Array(buffer, MIC_HEADER_SIZE_BYTES, payloadLen);
  return {
    header: {
      magic,
      version,
      codecId,
      turnGenId,
      sequenceNumber,
      payloadLen,
    },
    pcmBytes,
  };
}

/**
 * Downsamples Float32Array audio samples from native rate to target rate (16,000 Hz)
 * using linear interpolation.
 */
export function downsampleFloat32(
  inputSamples: Float32Array,
  inputSampleRate: number,
  outputSampleRate: number = TARGET_SAMPLE_RATE
): Float32Array {
  if (inputSampleRate === outputSampleRate || inputSamples.length === 0) {
    return inputSamples;
  }
  if (inputSampleRate < outputSampleRate) {
    return inputSamples;
  }

  const ratio = inputSampleRate / outputSampleRate;
  const outputLength = Math.round(inputSamples.length / ratio);
  const output = new Float32Array(outputLength);

  for (let i = 0; i < outputLength; i++) {
    const srcIndex = i * ratio;
    const lower = Math.floor(srcIndex);
    const upper = Math.min(lower + 1, inputSamples.length - 1);
    const weight = srcIndex - lower;
    output[i] = inputSamples[lower] * (1 - weight) + inputSamples[upper] * weight;
  }
  return output;
}

/**
 * Converts Float32 audio samples [-1.0, 1.0] to 16-bit signed Linear PCM (little-endian bytes).
 */
export function convertFloat32ToInt16PCM(floatSamples: Float32Array): Uint8Array {
  const pcmBytes = new Uint8Array(floatSamples.length * 2);
  const view = new DataView(pcmBytes.buffer);

  for (let i = 0; i < floatSamples.length; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    const intSample = s < 0 ? s * 0x8000 : s * 0x7fff;
    view.setInt16(i * 2, intSample, true);
  }
  return pcmBytes;
}

export class StreamingAudioRecorder {
  private audioContext: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private silentGainNode: GainNode | null = null;

  private options: Required<RecorderOptions>;
  private isRecordingActive = false;
  private isMutedState = false;
  private isTutorSpeakingState = false;
  private isPushToTalkMode = false;
  private isPttActive = false;

  private currentTurnGenId: bigint = 0n;
  private sequenceNumber = 0;

  // VAD state tracking
  private isUserSpeaking = false;
  private speechDurationMs = 0;
  private silenceDurationMs = 0;

  constructor(options: RecorderOptions = {}) {
    this.options = {
      onAudioFrame: options.onAudioFrame || (() => {}),
      onSpeechStart: options.onSpeechStart || (() => {}),
      onSpeechEnd: options.onSpeechEnd || (() => {}),
      onVADLevel: options.onVADLevel || (() => {}),
      onError: options.onError || (() => {}),
      sampleRate: options.sampleRate || TARGET_SAMPLE_RATE,
      chunkDurationMs: options.chunkDurationMs || 100,
      standardThreshold: options.standardThreshold || 0.015,
      echoGuardedThreshold: options.echoGuardedThreshold || 0.05,
      speechOnsetMs: options.speechOnsetMs || 150,
      speechHangoverMs: options.speechHangoverMs || 800,
    };
  }

  /**
   * Initializes microphone stream with echo cancellation, noise suppression, and AudioWorklet.
   */
  async initialize(): Promise<boolean> {
    if (this.audioContext && this.audioContext.state !== 'closed') {
      return true;
    }

    try {
      if (typeof window === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
        throw new Error('Web Audio API or getUserMedia is not supported in this environment.');
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: { ideal: 1 },
          sampleRate: { ideal: TARGET_SAMPLE_RATE },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      this.mediaStream = stream;
      stream.getTracks().forEach((track) => {
        track.onended = () => {
          this.stop();
          this.options.onError(new Error('Microphone track ended or permission lost.'));
        };
      });

      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      this.audioContext = new AudioCtx();

      if (this.audioContext.state === 'suspended') {
        await this.audioContext.resume();
      }

      if (!this.audioContext.audioWorklet) {
        throw new Error('AudioWorklet is not supported in this browser environment.');
      }

      this.sourceNode = this.audioContext.createMediaStreamSource(stream);

      // Register and instantiate AudioWorkletNode
      if (typeof Blob !== 'undefined' && typeof URL !== 'undefined' && URL.createObjectURL) {
        const blob = new Blob([MIC_WORKLET_CODE], { type: 'application/javascript' });
        const workletUrl = URL.createObjectURL(blob);
        try {
          await this.audioContext.audioWorklet.addModule(workletUrl);
        } finally {
          URL.revokeObjectURL(workletUrl);
        }
      } else {
        await this.audioContext.audioWorklet.addModule(MIC_WORKLET_PROCESSOR_NAME);
      }

      const WorkletNodeClass = (window as any).AudioWorkletNode || AudioWorkletNode;
      const workletNode: AudioWorkletNode = new WorkletNodeClass(this.audioContext, MIC_WORKLET_PROCESSOR_NAME, {
        processorOptions: { chunkDurationMs: this.options.chunkDurationMs },
      });
      this.workletNode = workletNode;
      workletNode.port.onmessage = (event: MessageEvent) => {
        const inputData: Float32Array = event.data;
        this.processAudioSamples(inputData, this.audioContext?.sampleRate || TARGET_SAMPLE_RATE);
      };

      this.sourceNode.connect(workletNode);
      this.silentGainNode = this.audioContext.createGain();
      this.silentGainNode.gain.value = 0;
      workletNode.connect(this.silentGainNode);
      this.silentGainNode.connect(this.audioContext.destination);

      return true;
    } catch (err: any) {
      this.destroy();
      this.options.onError(err);
      return false;
    }
  }

  /**
   * Starts recording audio frames for a specific turn generation ID.
   */
  start(turnGenId: bigint): void {
    this.currentTurnGenId = turnGenId;
    this.sequenceNumber = 0;
    this.isRecordingActive = true;
    this.isUserSpeaking = false;
    this.speechDurationMs = 0;
    this.silenceDurationMs = 0;
  }

  /**
   * Stops recording audio frames.
   */
  stop(): void {
    this.isRecordingActive = false;
    this.isUserSpeaking = false;
    this.speechDurationMs = 0;
    this.silenceDurationMs = 0;
  }

  /**
   * Sets whether the tutor is currently outputting speech.
   * Switches VAD between standard and echo-guarded thresholds.
   */
  setTutorSpeaking(speaking: boolean): void {
    this.isTutorSpeakingState = speaking;
  }

  /**
   * Toggles microphone mute. When muted, no audio frames are emitted.
   */
  setMuted(muted: boolean): void {
    this.isMutedState = muted;
    if (this.mediaStream) {
      this.mediaStream.getAudioTracks().forEach((track) => {
        track.enabled = !muted;
      });
    }
  }

  isMuted(): boolean {
    return this.isMutedState;
  }

  isRecording(): boolean {
    return this.isRecordingActive;
  }

  /**
   * Configure Push-to-Talk (PTT) mode.
   */
  setPushToTalkMode(enabled: boolean): void {
    this.isPushToTalkMode = enabled;
  }

  setPttActive(active: boolean): void {
    this.isPttActive = active;
  }

  /**
   * Processes incoming Float32Array audio samples from the AudioWorklet node.
   * Performs VAD evaluation, downsampling to 16kHz, 16-bit PCM conversion, and AITM binary framing.
   */
  processAudioSamples(inputData: Float32Array, inputSampleRate: number): void {
    if (this.isMutedState) {
      return;
    }

    const durationMs = (inputData.length / inputSampleRate) * 1000;

    // 1. Calculate energy / RMS for Voice Activity Detection
    let sumSquares = 0;
    for (let i = 0; i < inputData.length; i++) {
      sumSquares += inputData[i] * inputData[i];
    }
    const rms = Math.sqrt(sumSquares / inputData.length);

    // 2. Select dual-mode VAD threshold
    const threshold = this.isTutorSpeakingState
      ? this.options.echoGuardedThreshold
      : this.options.standardThreshold;

    const isSpeechFrame = rms >= threshold;

    // 3. Update VAD state machine
    if (isSpeechFrame) {
      this.speechDurationMs += durationMs;
      this.silenceDurationMs = 0;
      if (!this.isUserSpeaking && this.speechDurationMs >= this.options.speechOnsetMs) {
        this.isUserSpeaking = true;
        this.options.onSpeechStart();
      }
    } else {
      this.silenceDurationMs += durationMs;
      this.speechDurationMs = 0;
      if (this.isUserSpeaking && this.silenceDurationMs >= this.options.speechHangoverMs) {
        this.isUserSpeaking = false;
        this.options.onSpeechEnd();
      }
    }

    this.options.onVADLevel(rms, this.isUserSpeaking);

    // 4. If recording is active and PTT check passes, serialize and emit frame
    if (!this.isRecordingActive) {
      return;
    }

    if (this.isPushToTalkMode && !this.isPttActive) {
      return;
    }

    // Resample to 16kHz Float32
    const resampled = downsampleFloat32(inputData, inputSampleRate, TARGET_SAMPLE_RATE);

    // Convert to 16-bit linear PCM little-endian
    const pcmBytes = convertFloat32ToInt16PCM(resampled);

    // Pack into 24-byte AITM frame
    const framed = packMicFrame(this.currentTurnGenId, this.sequenceNumber++, pcmBytes);
    this.options.onAudioFrame(framed);
  }

  /**
   * Releases AudioWorklet, disconnects nodes, stops tracks, and closes AudioContext.
   */
  destroy(): void {
    this.stop();
    if (this.silentGainNode) {
      if (typeof this.silentGainNode.disconnect === 'function') {
        this.silentGainNode.disconnect();
      }
      this.silentGainNode = null;
    }
    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      try {
        this.workletNode.port.close();
      } catch (_) {}
      this.workletNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
    }
    if (this.audioContext && this.audioContext.state !== 'closed') {
      this.audioContext.close();
      this.audioContext = null;
    }
  }
}
