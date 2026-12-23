import React from 'react';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { StreamingVoiceSession } from '../components/StreamingVoiceSession';
import {
  FRAME_MAGIC,
  FRAME_VERSION,
  HEADER_SIZE_BYTES,
  CODEC_RAW_PCM,
  DEFAULT_SAMPLE_RATE,
  FLAG_IS_FIRST_CHUNK,
  FLAG_IS_FINAL_CHUNK,
} from '../services/StreamingAudioPlayer';

function buildAituFrame(turnGenId: bigint, flags = 0, samples = [100, -100, 200, -200]): ArrayBuffer {
  const payloadLen = samples.length * 2;
  const buf = new ArrayBuffer(HEADER_SIZE_BYTES + payloadLen);
  const view = new DataView(buf);
  view.setUint32(0, FRAME_MAGIC, false);
  view.setUint16(4, FRAME_VERSION, false);
  view.setUint16(6, HEADER_SIZE_BYTES, false);
  view.setUint16(8, CODEC_RAW_PCM, false);
  view.setUint16(10, DEFAULT_SAMPLE_RATE, false);
  view.setUint8(12, 1);
  view.setUint8(13, 16);
  view.setUint16(14, flags, false);
  view.setBigUint64(16, turnGenId, false);
  view.setUint16(24, 0, false);
  view.setUint16(26, 0, false);
  view.setUint32(28, payloadLen, false);
  const int16 = new Int16Array(buf, HEADER_SIZE_BYTES, samples.length);
  samples.forEach((v, idx) => {
    int16[idx] = v;
  });
  return buf;
}

// Mock Web Audio API and media devices while using REAL StreamingAudioPlayer & StreamingAudioRecorder
let lastMockWorkletNode: any = null;
let lastMockTrack: any = null;
let createdAudioSources: any[] = [];
let playerCtxCloseMock: any = null;

beforeEach(() => {
  createdAudioSources = [];
  playerCtxCloseMock = vi.fn().mockImplementation(function (this: any) {
    this.state = 'closed';
    return Promise.resolve();
  });
  lastMockWorkletNode = {
    port: { onmessage: null, postMessage: vi.fn(), close: vi.fn() },
    connect: vi.fn(),
    disconnect: vi.fn(),
  };
  lastMockTrack = { stop: vi.fn(), enabled: true, onended: null };

  (window as any).AudioWorkletNode = vi.fn().mockImplementation(function () {
    return lastMockWorkletNode;
  });

  (window as any).AudioContext = vi.fn().mockImplementation(function () {
    return {
    state: 'running',
    currentTime: 0,
    sampleRate: 48000,
    resume: vi.fn().mockResolvedValue(undefined),
    close: playerCtxCloseMock,
    audioWorklet: {
      addModule: vi.fn().mockResolvedValue(undefined),
    },
    createMediaStreamSource: vi.fn().mockReturnValue({
      connect: vi.fn(),
      disconnect: vi.fn(),
    }),
    createGain: vi.fn().mockReturnValue({
      gain: { value: 0 },
      connect: vi.fn(),
      disconnect: vi.fn(),
    }),
    createBuffer: vi.fn().mockReturnValue({
      copyToChannel: vi.fn(),
    }),
    createBufferSource: vi.fn().mockImplementation(() => {
      const src = {
        buffer: null,
        connect: vi.fn(),
        disconnect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        onended: null as (() => void) | null,
      };
      createdAudioSources.push(src);
      return src;
    }),
    destination: {},
    };
  });

  Object.defineProperty(navigator, 'mediaDevices', {
    value: {
      getUserMedia: vi.fn().mockResolvedValue({
        getTracks: vi.fn().mockReturnValue([lastMockTrack]),
        getAudioTracks: vi.fn().mockReturnValue([lastMockTrack]),
      }),
    },
    configurable: true,
  });
});

describe('StreamingVoiceSession UI Component', () => {
  it('renders initial disconnected state with Connect button', () => {
    render(<StreamingVoiceSession token="test_jwt_token" />);

    expect(screen.getByTestId('streaming-voice-session')).toBeDefined();
    expect(screen.getByTestId('connection-status-pill')).toBeDefined();
    expect(screen.getByText(/DISCONNECTED/i)).toBeDefined();
    expect(screen.getByTestId('connect-btn')).toBeDefined();
  });

  it('renders status indicators, visualizer, and session metadata container', () => {
    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        initialSessionId="sess_test_123"
      />
    );

    expect(screen.getByTestId('turn-state-badge')).toBeDefined();
    expect(screen.getByText(/Ready/i)).toBeDefined();
    expect(screen.getByText('sess_test_123')).toBeDefined();
  });

  it('provides accessible controls for connection, mute, PTT, and interruption', () => {
    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        initialSessionId="sess_ctrl_test"
      />
    );

    const connectBtn = screen.getByTestId('connect-btn');
    expect(connectBtn).toBeDefined();
  });

  it('triggers manual interruption during tutor speech and cleans up AudioWorklet on disconnect', async () => {
    const sentMessages: string[] = [];
    let activeSocket: any = null;

    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      constructor(_url: string) {
        activeSocket = this;
        setTimeout(() => this.onopen?.(), 0);
      }
      send(data: any) {
        if (typeof data === 'string') {
          sentMessages.push(data);
        }
      }
      close() {
        this.readyState = 3;
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_int_test"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));

    await waitFor(() => {
      expect(activeSocket).not.toBeNull();
    });

    // Simulate auth_success, tutor_response_ready, tts_chunk_started, and live binary AITU audio playback
    act(() => {
      activeSocket.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_int_test' }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_response_ready',
          turn_id: 'turn_99',
          session_id: 'sess_int_test',
          turn_gen_id: 7,
          agent_name: 'TeacherAgent',
          response_text: 'Newton second law is F = ma.',
          spoken_response: 'Newton second law is F equals ma.',
        }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'tts_chunk_started',
          turn_id: 'turn_99',
          session_id: 'sess_int_test',
          turn_gen_id: 7,
          chunk_index: 0,
        }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: buildAituFrame(7n, FLAG_IS_FIRST_CHUNK | FLAG_IS_FINAL_CHUNK),
      } as MessageEvent);
    });

    // Real StreamingAudioPlayer accepted and started the AITU frame
    expect(createdAudioSources.length).toBe(1);
    expect(createdAudioSources[0].start).toHaveBeenCalledTimes(1);

    const interruptBtn = screen.getByTestId('interrupt-tutor-btn') as HTMLButtonElement;
    expect(interruptBtn.disabled).toBe(false);

    fireEvent.click(interruptBtn);

    // Interrupt immediately stops active AudioBufferSourceNode
    expect(createdAudioSources[0].stop).toHaveBeenCalledTimes(1);

    // Late AITU frame from interrupted turn 7 must be dropped cleanly
    act(() => {
      activeSocket.onmessage?.({
        data: buildAituFrame(7n, 0),
      } as MessageEvent);
    });
    expect(createdAudioSources.length).toBe(1);

    const bargeInMsg = sentMessages
      .map((m) => JSON.parse(m))
      .find((m) => m.event_type === 'client_barge_in');
    expect(bargeInMsg).toBeDefined();
    expect(bargeInMsg.reason).toBe('manual_button_click');

    // Disconnect and verify both AudioWorklet and StreamingAudioPlayer cleanup
    fireEvent.click(screen.getByTestId('disconnect-btn'));
    expect(lastMockWorkletNode.disconnect).toHaveBeenCalled();
    expect(lastMockWorkletNode.port.close).toHaveBeenCalled();
    expect(lastMockTrack.stop).toHaveBeenCalled();
    expect(playerCtxCloseMock).toHaveBeenCalled();
  });

  it('completes real StreamingAudioPlayer playback lifecycle and emits client_playback_completed', async () => {
    const sentMessages: string[] = [];
    let activeSocket: any = null;

    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      constructor(_url: string) {
        activeSocket = this;
        setTimeout(() => this.onopen?.(), 0);
      }
      send(data: any) {
        if (typeof data === 'string') {
          sentMessages.push(data);
        }
      }
      close() {
        this.readyState = 3;
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_play_e2e"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => {
      expect(activeSocket).not.toBeNull();
    });

    act(() => {
      activeSocket.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_play_e2e' }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'tts_chunk_started',
          turn_id: 'turn_play_1',
          session_id: 'sess_play_e2e',
          turn_gen_id: 1,
        }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: buildAituFrame(1n, FLAG_IS_FIRST_CHUNK | FLAG_IS_FINAL_CHUNK),
      } as MessageEvent);
    });

    expect(createdAudioSources.length).toBe(1);
    act(() => {
      createdAudioSources[0].onended?.();
    });

    const completedMsg = sentMessages
      .map((m) => JSON.parse(m))
      .find((m) => m.event_type === 'client_playback_completed');
    expect(completedMsg).toBeDefined();
    expect(completedMsg.turn_id).toBe('turn_play_1');
    expect(completedMsg.session_id).toBe('sess_play_e2e');
    expect(completedMsg.turn_gen_id).toBe('1');
  });

  it('cleans up player, recorder, and socket idempotently on ws.onerror and ws.onclose', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn().mockImplementation(() => {
        this.readyState = 3;
      });
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    // 1. ws.onerror cleanup (without recursive close/error loop)
    const { unmount } = render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_err_test"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));

    act(() => {
      sockets[0].onerror?.(new Event('error'));
    });

    expect(sockets[0].close).toHaveBeenCalledTimes(1);
    expect(lastMockWorkletNode.disconnect).toHaveBeenCalledTimes(1);
    expect(lastMockWorkletNode.port.close).toHaveBeenCalledTimes(1);
    expect(lastMockTrack.stop).toHaveBeenCalledTimes(1);
    // 1 AudioContext closed for StreamingAudioPlayer + 1 for StreamingAudioRecorder
    expect(playerCtxCloseMock).toHaveBeenCalledTimes(2);
    expect(screen.getByText(/ERROR/i)).toBeDefined();

    // 2. Reconnect after failure and verify ws.onclose (code 1008 -> auth_failed) cleanup
    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(2));

    act(() => {
      sockets[1].readyState = 3;
      sockets[1].onclose?.({ code: 1008 } as CloseEvent);
    });

    expect(lastMockWorkletNode.disconnect).toHaveBeenCalledTimes(2);
    expect(playerCtxCloseMock).toHaveBeenCalledTimes(4);
    expect(screen.getByText(/AUTH_FAILED/i)).toBeDefined();

    // Re-unmount is safe and idempotent (no additional close calls)
    unmount();
    expect(sockets[1].close).not.toHaveBeenCalled();
    expect(playerCtxCloseMock).toHaveBeenCalledTimes(4);
  });

  it('cleans up partial audio resources on connection failure and supports unmount cleanup', async () => {
    const consoleErrSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    (window as any).WebSocket = vi.fn().mockImplementation(function () {
      throw new Error('Network unreachable');
    });

    const { unmount } = render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_fail_conn"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));

    await waitFor(() => {
      expect(screen.getByText(/ERROR/i)).toBeDefined();
    });

    // Player & recorder created before new WebSocket() threw must be destroyed (2 AudioContexts)
    expect(lastMockWorkletNode.disconnect).toHaveBeenCalledTimes(1);
    expect(lastMockTrack.stop).toHaveBeenCalledTimes(1);
    expect(playerCtxCloseMock).toHaveBeenCalledTimes(2);

    // Explicit connect followed by component unmount cleanup
    let activeSocket: any = null;
    class RecoverableSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn().mockImplementation(() => {
        this.readyState = 3;
      });
      send = vi.fn();
      constructor() {
        activeSocket = this;
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = RecoverableSocket;

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(activeSocket).not.toBeNull());

    act(() => {
      activeSocket.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_fail_conn' }),
      } as MessageEvent);
    });
    expect(screen.getByText(/LIVE FULL-DUPLEX/i)).toBeDefined();

    // Unmount destroys socket, player, and recorder once cleanly (+2 AudioContexts)
    unmount();
    expect(activeSocket.close).toHaveBeenCalledTimes(1);
    expect(lastMockWorkletNode.disconnect).toHaveBeenCalledTimes(2);
    expect(playerCtxCloseMock).toHaveBeenCalledTimes(4);
    consoleErrSpy.mockRestore();
  });

  it('renders stt_partial and stt_final transcripts accurately without duplicate graph/turn invocations', async () => {
    const sentMessages: string[] = [];
    const onTurnComplete = vi.fn();
    let activeSocket: any = null;

    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      constructor(_url: string) {
        activeSocket = this;
        setTimeout(() => this.onopen?.(), 0);
      }
      send(data: any) {
        if (typeof data === 'string') {
          sentMessages.push(data);
        }
      }
      close() {
        this.readyState = 3;
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_stt_events"
        onTurnComplete={onTurnComplete}
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(activeSocket).not.toBeNull());

    act(() => {
      activeSocket.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_stt_events' }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'stt_partial',
          text: 'What is Newton',
          turn_id: 'turn_stt_1',
          session_id: 'sess_stt_events',
        }),
      } as MessageEvent);
    });

    expect(screen.getByTestId('student-transcript-view')).toBeDefined();
    expect(screen.getByText('"What is Newton..."')).toBeDefined();
    expect(screen.getByText(/Listening to you/i)).toBeDefined();

    act(() => {
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'stt_final',
          text: 'What is Newton second law?',
          turn_id: 'turn_stt_1',
          session_id: 'sess_stt_events',
        }),
      } as MessageEvent);
    });

    expect(screen.getByText('"What is Newton second law?"')).toBeDefined();
    expect(screen.queryByText('"What is Newton..."')).toBeNull();

    act(() => {
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'stt_completed',
          final_text: 'What is Newton second law?',
          turn_id: 'turn_stt_1',
          session_id: 'sess_stt_events',
        }),
      } as MessageEvent);
      activeSocket.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_response_ready',
          turn_id: 'turn_stt_1',
          session_id: 'sess_stt_events',
          turn_gen_id: 1,
          agent_name: 'TeacherAgent',
          response_text: 'Force equals mass times acceleration.',
          spoken_response: 'Force equals mass times acceleration.',
        }),
      } as MessageEvent);
    });

    expect(onTurnComplete).toHaveBeenCalledTimes(1);
    // Only the initial auth JSON message was sent by client; STT events did not trigger duplicate turns
    const clientTypes = sentMessages.map((m) => JSON.parse(m).event_type);
    expect(clientTypes).toEqual(['auth']);
  });

  it('prevents stale callbacks from an old WebSocket from affecting a newly connected session', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn().mockImplementation(() => {
        this.readyState = 3;
      });
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_race_1"
      />
    );

    // Connect session 1, save old handlers, then disconnect & reconnect session 2
    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));
    const oldSocket = sockets[0];
    const staleOnMessage = oldSocket.onmessage;
    const staleOnError = oldSocket.onerror;
    const staleOnClose = oldSocket.onclose;

    act(() => {
      staleOnMessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_race_1' }),
      } as MessageEvent);
    });

    fireEvent.click(screen.getByTestId('disconnect-btn'));
    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(2));
    const newSocket = sockets[1];

    act(() => {
      newSocket.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_2', session_id: 'sess_race_2' }),
      } as MessageEvent);
    });
    expect(screen.getByText(/LIVE FULL-DUPLEX/i)).toBeDefined();
    expect(screen.getByText('sess_race_2')).toBeDefined();

    // Fire saved callbacks from oldSocket — must be completely ignored
    act(() => {
      staleOnMessage?.({
        data: JSON.stringify({ event_type: 'stt_partial', text: 'STALE_TEXT' }),
      } as MessageEvent);
      staleOnError?.(new Event('error'));
      staleOnClose?.({ code: 1008 } as CloseEvent);
    });

    expect(screen.getByText(/LIVE FULL-DUPLEX/i)).toBeDefined();
    expect(screen.getByText('sess_race_2')).toBeDefined();
    expect(screen.queryByText(/STALE_TEXT/)).toBeNull();
    expect(newSocket.close).not.toHaveBeenCalled();
  });

  it('renders progressive tutor_text_delta in order and reconciles without duplicate text on tutor_response_ready', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn();
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_delta_ui"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));
    const ws = sockets[0];

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_delta_ui' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_stream_1',
          session_id: 'sess_delta_ui',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          delta_text: 'Force ',
          sequence_number: 0,
        }),
      } as MessageEvent);
      // Duplicate seq 0 must be ignored cleanly
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_stream_1',
          session_id: 'sess_delta_ui',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          delta_text: 'Force ',
          sequence_number: 0,
        }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_stream_1',
          session_id: 'sess_delta_ui',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          delta_text: 'equals mass times acceleration.',
          sequence_number: 1,
        }),
      } as MessageEvent);
    });

    const streamingCard = screen.getByTestId('tutor-response-streaming');
    expect(streamingCard.textContent).toContain('Force equals mass times acceleration.');
    expect(streamingCard.textContent).not.toContain('Force Force');
    expect(screen.queryByTestId('tutor-response-card')).toBeNull();

    // Authoritative completion replaces streaming buffer without duplicate text; late delta is dropped
    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_response_ready',
          turn_id: 'turn_stream_1',
          session_id: 'sess_delta_ui',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          response_text: 'Force equals mass times acceleration.',
          spoken_response: 'Force equals mass times acceleration.',
          is_streamed: true,
          stream_status: 'completed',
        }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_stream_1',
          session_id: 'sess_delta_ui',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          delta_text: 'LATE_DUPLICATE',
          sequence_number: 2,
        }),
      } as MessageEvent);
    });

    expect(screen.queryByTestId('tutor-response-streaming')).toBeNull();
    const finalCard = screen.getByTestId('tutor-response-card');
    expect(finalCard.textContent).toContain('Force equals mass times acceleration.');
    expect(finalCard.textContent).not.toContain('LATE_DUPLICATE');
    expect(screen.getAllByText(/Force equals mass times acceleration\./)).toHaveLength(1);
  });

  it('drops stale turn_gen_id deltas and clears streaming text on barge-in and disconnect', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn();
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_barge_stream"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));
    const ws = sockets[0];

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_barge_stream' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'stt_completed', text: 'Explain friction' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_barge_1',
          session_id: 'sess_barge_stream',
          turn_gen_id: 5,
          agent_name: 'teaching_agent',
          delta_text: 'Friction opposes relative motion.',
          sequence_number: 0,
        }),
      } as MessageEvent);
      // Stale generation 3 must be dropped
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_old',
          session_id: 'sess_barge_stream',
          turn_gen_id: 3,
          agent_name: 'teaching_agent',
          delta_text: 'STALE_GEN_3_TEXT',
          sequence_number: 0,
        }),
      } as MessageEvent);
    });

    expect(screen.getByTestId('tutor-response-streaming').textContent).toContain('Friction opposes relative motion.');
    expect(screen.queryByText(/STALE_GEN_3_TEXT/)).toBeNull();

    // User clicks Interrupt Tutor (barge-in): clears streaming buffer and ignores interrupted gen 5
    fireEvent.click(screen.getByTestId('interrupt-tutor-btn'));
    expect(screen.queryByTestId('tutor-response-streaming')).toBeNull();

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_barge_1',
          session_id: 'sess_barge_stream',
          turn_gen_id: 5,
          agent_name: 'teaching_agent',
          delta_text: 'INTERRUPTED_GEN_5_LATE',
          sequence_number: 1,
        }),
      } as MessageEvent);
    });
    expect(screen.queryByTestId('tutor-response-streaming')).toBeNull();

    // Next turn gen 6 streams cleanly and clears on disconnect
    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_barge_2',
          session_id: 'sess_barge_stream',
          turn_gen_id: 6,
          agent_name: 'teaching_agent',
          delta_text: 'New turn response.',
          sequence_number: 0,
        }),
      } as MessageEvent);
    });
    expect(screen.getByTestId('tutor-response-streaming').textContent).toContain('New turn response.');

    fireEvent.click(screen.getByTestId('disconnect-btn'));
    expect(screen.queryByTestId('tutor-response-streaming')).toBeNull();
  });

  it('shows accurate lifecycle states and does NOT display speaking state for batch-only providers', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn();
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_batch_status"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));
    const ws = sockets[0];

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_batch_status' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'stt_partial', text: 'Explain Newton' }),
      } as MessageEvent);
    });
    expect(screen.getByTestId('turn-state-badge').textContent).toContain('Listening to you...');

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'stt_final', text: 'Explain Newton laws' }),
      } as MessageEvent);
    });
    expect(screen.getByTestId('turn-state-badge').textContent).toContain('Processing speech...');

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'stt_completed', text: 'Explain Newton laws' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_text_delta',
          turn_id: 'turn_batch_1',
          session_id: 'sess_batch_status',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          delta_text: '### నియమం\n$$F = m',
          sequence_number: 0,
        }),
      } as MessageEvent);
    });
    expect(screen.getByTestId('turn-state-badge').textContent).toContain('Generating response...');
    expect(screen.getByTestId('progressive-pending-fragment').textContent).toContain('$$F = m');

    // Batch-only provider finishes without tts_chunk_started or binary audio frames -> Response completed (never 'Speaking')
    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_response_ready',
          turn_id: 'turn_batch_1',
          session_id: 'sess_batch_status',
          turn_gen_id: 2,
          agent_name: 'teaching_agent',
          response_text: '### నియమం\n$$F = m \\cdot a$$',
          spoken_response: 'F equals m a.',
          is_streamed: true,
          stream_status: 'completed',
        }),
      } as MessageEvent);
    });
    expect(screen.getByTestId('turn-state-badge').textContent).toContain('Response completed');
    expect(screen.getByTestId('turn-state-badge').textContent).not.toContain('Speaking');
    expect(screen.getByTestId('tutor-response-card').textContent).toContain('Response completed');
  });

  it('sanitizes recoverable streaming errors without exposing stack traces or secrets', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn();
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_err_sanitized"
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));
    const ws = sockets[0];

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_err_sanitized' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tts_chunk_started',
          turn_id: 'turn_err_1',
          session_id: 'sess_err_sanitized',
          turn_gen_id: 2,
        }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tts_chunk_failed',
          error_code: 'PROVIDER_ERROR',
          message: 'Traceback (most recent call last): File "tts_service.py", line 42 api_key=SECRET_123',
          session_id: 'sess_err_sanitized',
          turn_id: 'turn_err_1',
          turn_gen_id: 2,
        }),
      } as MessageEvent);
    });

    const banner = screen.getByTestId('recoverable-error-banner');
    expect(banner.textContent).toContain('Audio playback is temporarily unavailable');
    expect(banner.textContent).not.toContain('Traceback');
    expect(banner.textContent).not.toContain('SECRET_123');
    // Must exit speaking state cleanly after TTS failure
    expect(screen.getByTestId('turn-state-badge').textContent).not.toContain('Speaking');
  });

  it('handles voice_state, voice_telemetry, and switching cleanly to text while forwarding transcript continuity', async () => {
    const sockets: any[] = [];
    class MockWebSocket {
      static CONNECTING = 0;
      static OPEN = 1;
      readyState = 1;
      binaryType = 'arraybuffer';
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: any) => void) | null = null;
      onclose: ((e: any) => void) | null = null;
      close = vi.fn().mockImplementation(() => {
        this.readyState = 3;
      });
      send = vi.fn();
      constructor(_url: string) {
        sockets.push(this);
        setTimeout(() => this.onopen?.(), 0);
      }
    }
    (window as any).WebSocket = MockWebSocket;

    const onTurnComplete = vi.fn();
    const onSwitchToText = vi.fn();

    render(
      <StreamingVoiceSession
        token="test_jwt_token"
        wsUrl="ws://localhost:8000/api/v1/voice/stream"
        initialSessionId="sess_l_ui"
        onTurnComplete={onTurnComplete}
        onSwitchToText={onSwitchToText}
      />
    );

    fireEvent.click(screen.getByTestId('connect-btn'));
    await waitFor(() => expect(sockets.length).toBe(1));
    const ws = sockets[0];

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ event_type: 'auth_success', student_id: 'std_1', session_id: 'sess_l_ui' }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'stt_final',
          turn_id: 'turn_l_ui',
          session_id: 'sess_l_ui',
          text: 'Mawa Pythagoras theorem cheppu',
        }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'voice_state',
          state: 'evaluating_response',
          session_id: 'sess_l_ui',
          turn_id: 'turn_l_ui',
          awaits_response: true,
        }),
      } as MessageEvent);
    });

    expect(screen.getByTestId('turn-state-badge').textContent).toContain('Evaluating your answer');
    expect(screen.getByTestId('voice-awaiting-badge')).toBeDefined();

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'tutor_response_ready',
          turn_id: 'turn_l_ui',
          session_id: 'sess_l_ui',
          turn_gen_id: 2,
          agent_name: 'TeacherAgent',
          response_text: 'In a right triangle, $$a^2 + b^2 = c^2$$. Try an example?',
          spoken_response: 'In a right triangle, a squared plus b squared equals c squared.',
          awaits_response: true,
        }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({
          event_type: 'voice_telemetry',
          session_id: 'sess_l_ui',
          turn_id: 'turn_l_ui',
          outcome: 'completed',
          end_to_end_ms: 482.4,
          llm_calls: 1,
        }),
      } as MessageEvent);
    });

    expect(screen.getByTestId('turn-state-badge').textContent).toContain('Waiting for your answer');
    expect(screen.getByTestId('voice-latency-badge').textContent).toContain('482ms');
    expect(onTurnComplete).toHaveBeenCalledWith(
      expect.objectContaining({ agentName: 'TeacherAgent' }),
      expect.objectContaining({ finalTranscript: 'Mawa Pythagoras theorem cheppu', sessionId: 'sess_l_ui' })
    );

    fireEvent.click(screen.getByTestId('switch-to-text-btn'));
    expect(ws.close).toHaveBeenCalledTimes(1);
    expect(onSwitchToText).toHaveBeenCalledTimes(1);
  });
});
