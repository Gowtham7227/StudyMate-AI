import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  StreamingAudioPlayer,
  PlaybackCompletionEvent,
} from '../services/StreamingAudioPlayer';
import {
  StreamingAudioRecorder,
  TARGET_SAMPLE_RATE,
} from '../services/StreamingAudioRecorder';
import { StructuredContentRenderer } from './StructuredContentRenderer';
import { ProgressiveMarkdownView } from './ProgressiveMarkdownView';
import { MathRenderer } from './MathRenderer';
import { StructuredContent } from '../services/api';

export type ConnectionState =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'auth_failed'
  | 'error';

export type TurnState =
  | 'idle'
  | 'listening'
  | 'processing_speech'
  | 'generating'
  | 'speaking'
  | 'completed'
  | 'interrupted'
  | 'waiting_for_response'
  | 'evaluating_response'
  | 'recovering';

export interface VoiceLatencySummary {
  endToEndMs?: number | null;
  sttLatencyMs?: number | null;
  ttsTtfbMs?: number | null;
  outcome?: string;
}

function sanitizeUserErrorMessage(code?: string, rawMessage?: string): string {
  const normalized = (code || '').toUpperCase();
  switch (normalized) {
    case 'UNSUPPORTED_CAPABILITY':
      return 'Voice audio streaming is unavailable for the current voice provider. Text responses remain active.';
    case 'TIMEOUT':
      return 'The response took longer than expected. Please try again.';
    case 'RATE_LIMITED':
      return 'The tutor service is busy right now. Please wait a moment and try again.';
    case 'AUTHENTICATION_FAILED':
    case 'AUTH_ERROR':
      return 'Your voice session expired. Please reconnect to continue.';
    case 'UNSUPPORTED_AUDIO':
    case 'MALFORMED_MIC_FRAME':
    case 'INVALID_FRAME_SIZE':
      return 'Audio input could not be processed. Please check your microphone and try speaking again.';
    case 'BUFFER_OVERFLOW':
    case 'CLIENT_STALLED':
      return 'Network buffering fell behind briefly; audio playback may adjust automatically.';
    case 'TTS_STREAM_ERROR':
    case 'PROVIDER_ERROR':
    case 'AUDIO_DEGRADED':
      return 'Audio playback is temporarily unavailable. You can continue reading the tutor response below.';
    case 'COGNITIVE_TURN_ERROR':
      return 'Tutor response generation hit a temporary hiccup. Please try asking again.';
    case 'STT_STREAM_ERROR':
      return 'Speech recognition hit a temporary interruption. Please speak again.';
    default:
      break;
  }

  const msg = (rawMessage || '').trim();
  const containsInternalLeak =
    /traceback|file\s+"|line\s+\d+|exception|stack|api[_-]?key|token|secret|gemini|gnani|sqlalchemy|http/i.test(
      msg
    );
  if (!msg || containsInternalLeak || msg.length > 180) {
    return 'A recoverable streaming issue occurred. You can continue using the session or try again.';
  }
  return msg;
}

export interface TutorResponseData {
  agentName: string;
  responseText: string;
  spokenResponse: string;
  structuredContent?: StructuredContent;
  quizQuestion?: Record<string, any>;
  evaluationResult?: Record<string, any>;
}

export interface StreamWarning {
  id: string;
  code: string;
  message: string;
  timestamp: number;
}

export interface StreamingVoiceSessionProps {
  token: string;
  wsUrl?: string;
  initialSessionId?: string;
  isTeluguUi?: boolean;
  languageCode?: string;
  onSwitchToText?: () => void;
  onTurnComplete?: (
    tutorResponse: TutorResponseData,
    meta?: { finalTranscript?: string; sessionId?: string }
  ) => void;
  className?: string;
}

export const StreamingVoiceSession: React.FC<StreamingVoiceSessionProps> = ({
  token,
  wsUrl,
  initialSessionId,
  isTeluguUi = false,
  languageCode = 'indic-auto',
  onSwitchToText,
  onTurnComplete,
  className = '',
}) => {
  // Session & Connection State
  const [connectionState, setConnectionState] = useState<ConnectionState>('disconnected');
  const [sessionId, setSessionId] = useState<string>(initialSessionId || '');
  const [studentId, setStudentId] = useState<string>('');
  const [turnState, setTurnState] = useState<TurnState>('idle');
  const [activeTurnId, setActiveTurnId] = useState<string>('');
  const [turnGenId, setTurnGenId] = useState<bigint>(1n);

  // Audio Controls & VAD
  const [isMuted, setIsMuted] = useState(false);
  const [isPushToTalk, setIsPushToTalk] = useState(false);
  const [isPttPressed, setIsPttPressed] = useState(false);
  const [audioLevel, setAudioLevel] = useState<number>(0);

  // Transcripts & Response
  const [partialTranscript, setPartialTranscript] = useState<string>('');
  const [finalTranscript, setFinalTranscript] = useState<string>('');
  const [streamingTutorText, setStreamingTutorText] = useState<string>('');
  const [streamingAgentName, setStreamingAgentName] = useState<string>('TeacherAgent');
  const [tutorResponse, setTutorResponse] = useState<TutorResponseData | null>(null);
  const [warnings, setWarnings] = useState<StreamWarning[]>([]);
  const [lastTurnLatency, setLastTurnLatency] = useState<VoiceLatencySummary | null>(null);
  const [awaitsStudentAnswer, setAwaitsStudentAnswer] = useState<boolean>(false);

  // Refs for audio instances, socket, and lifecycle fencing
  const wsRef = useRef<WebSocket | null>(null);
  const playerRef = useRef<StreamingAudioPlayer | null>(null);
  const recorderRef = useRef<StreamingAudioRecorder | null>(null);
  const turnGenIdRef = useRef<bigint>(1n);
  const activeTurnIdRef = useRef<string>('');
  const sessionIdRef = useRef<string>(sessionId);
  const turnStateRef = useRef<TurnState>('idle');
  const finalTranscriptRef = useRef<string>('');
  const awaitsResponseRef = useRef<boolean>(false);
  const tutorResponseRef = useRef<TutorResponseData | null>(null);
  const isMountedRef = useRef<boolean>(true);
  const connectionSeqRef = useRef<number>(0);
  const cleanupInProgressRef = useRef<boolean>(false);
  const streamingTextRef = useRef<string>('');
  const activeStreamKeyRef = useRef<string | null>(null);
  const lastDeltaSeqRef = useRef<number>(-1);
  const highestServerGenIdRef = useRef<bigint>(-1n);
  const interruptedServerGenIdsRef = useRef<Set<string>>(new Set());
  const completedTurnKeysRef = useRef<Set<string>>(new Set());

  turnGenIdRef.current = turnGenId;
  activeTurnIdRef.current = activeTurnId;
  sessionIdRef.current = sessionId;
  turnStateRef.current = turnState;
  tutorResponseRef.current = tutorResponse;

  const updateTurnState = useCallback((next: TurnState) => {
    turnStateRef.current = next;
    setTurnState(next);
  }, []);

  const updateTutorResponse = useCallback((next: TutorResponseData | null) => {
    tutorResponseRef.current = next;
    setTutorResponse(next);
  }, []);

  const resetStreamingTextState = useCallback(() => {
    streamingTextRef.current = '';
    activeStreamKeyRef.current = null;
    lastDeltaSeqRef.current = -1;
    if (isMountedRef.current) {
      setStreamingTutorText('');
      setStreamingAgentName('TeacherAgent');
    }
  }, []);

  /**
   * Idempotent cleanup of WebSocket, player, and recorder resources without recursive close/error firing.
   */
  const cleanupSessionResources = useCallback((nextConnectionState: ConnectionState = 'disconnected') => {
    if (cleanupInProgressRef.current) {
      return;
    }
    cleanupInProgressRef.current = true;
    try {
      const ws = wsRef.current;
      wsRef.current = null;
      if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        try {
          if (ws.readyState === WebSocket.OPEN || ws.readyState === (WebSocket.CONNECTING ?? 0)) {
            ws.close();
          }
        } catch (_) {}
      }

      if (playerRef.current) {
        playerRef.current.destroy();
        playerRef.current = null;
      }

      if (recorderRef.current) {
        recorderRef.current.destroy();
        recorderRef.current = null;
      }

      highestServerGenIdRef.current = -1n;
      interruptedServerGenIdsRef.current.clear();
      completedTurnKeysRef.current.clear();
      resetStreamingTextState();

      if (isMountedRef.current) {
        setConnectionState(nextConnectionState);
        updateTurnState('idle');
      }
    } finally {
      cleanupInProgressRef.current = false;
    }
  }, [resetStreamingTextState, updateTurnState]);

  /**
   * Disconnects WebSocket and stops audio capture/playback.
   */
  const disconnect = useCallback(() => {
    connectionSeqRef.current += 1;
    cleanupSessionResources('disconnected');
  }, [cleanupSessionResources]);

  // Cleanup on unmount
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      disconnect();
    };
  }, [disconnect]);

  /**
   * Generates a new unique turn ID.
   */
  const generateTurnId = () => `turn_${Date.now()}_${Math.random().toString(36).substring(2, 8)}`;

  /**
   * Initializes the WebSocket connection and audio components.
   */
  const connect = useCallback(async () => {
    if (
      wsRef.current &&
      (wsRef.current.readyState === WebSocket.OPEN ||
        wsRef.current.readyState === (WebSocket.CONNECTING ?? 0))
    ) {
      return;
    }

    const seq = ++connectionSeqRef.current;
    setConnectionState('connecting');

    try {
      // 1. Initialize Streaming Audio Player
      if (!playerRef.current) {
        playerRef.current = new StreamingAudioPlayer({
          onPlaybackComplete: (event: PlaybackCompletionEvent) => {
            if (connectionSeqRef.current !== seq) {
              return;
            }
            // Forward playback completion event to server
            if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
              wsRef.current.send(JSON.stringify(event));
            }
            if (recorderRef.current) {
              recorderRef.current.setTutorSpeaking(false);
            }
            if (isMountedRef.current) {
              updateTurnState(
                awaitsResponseRef.current
                  ? 'waiting_for_response'
                  : tutorResponseRef.current
                    ? 'completed'
                    : 'idle'
              );
            }
          },
          onError: (err) => {
            console.error('[StreamingAudioPlayer Error]', err);
          },
        });
        await playerRef.current.initialize();
      }

      if (!isMountedRef.current || connectionSeqRef.current !== seq) {
        cleanupSessionResources('disconnected');
        return;
      }

      // 2. Initialize Streaming Audio Recorder with VAD
      if (!recorderRef.current) {
        recorderRef.current = new StreamingAudioRecorder({
          onAudioFrame: (frame: ArrayBuffer) => {
            if (connectionSeqRef.current !== seq) {
              return;
            }
            if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
              wsRef.current.send(frame);
            }
          },
          onSpeechStart: () => {
            if (connectionSeqRef.current !== seq) {
              return;
            }
            // Check if tutor is currently speaking: Trigger Barge-in Interruption!
            if (playerRef.current && playerRef.current.isPlayingAudio()) {
              handleBargeIn('student_speaking_detected');
            } else {
              startUserTurn();
            }
          },
          onSpeechEnd: () => {
            if (connectionSeqRef.current !== seq) {
              return;
            }
            endUserTurn();
          },
          onVADLevel: (rms: number) => {
            if (connectionSeqRef.current !== seq || !isMountedRef.current) {
              return;
            }
            setAudioLevel(Math.min(1.0, rms * 8));
          },
          onError: (err) => {
            console.error('[StreamingAudioRecorder Error]', err);
          },
        });
        await recorderRef.current.initialize();
      }

      if (!isMountedRef.current || connectionSeqRef.current !== seq) {
        cleanupSessionResources('disconnected');
        return;
      }

      // 3. Open WebSocket
      const defaultUrl = `ws://${window.location.host}/api/v1/voice/stream`;
      const targetUrl = wsUrl || defaultUrl;
      const ws = new WebSocket(targetUrl);
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;

      ws.onopen = () => {
        if (connectionSeqRef.current !== seq || wsRef.current !== ws) {
          return;
        }
        // Send client authentication frame
        const authEvent = {
          event_type: 'auth',
          token,
          session_id: sessionIdRef.current || undefined,
          include_voice_state: true,
        };
        ws.send(JSON.stringify(authEvent));
      };

      ws.onmessage = (event: MessageEvent) => {
        if (connectionSeqRef.current !== seq || wsRef.current !== ws) {
          return;
        }
        handleSocketMessage(event);
      };

      ws.onerror = (err) => {
        if (connectionSeqRef.current !== seq || wsRef.current !== ws) {
          return;
        }
        console.error('[WebSocket Error]', err);
        cleanupSessionResources('error');
      };

      ws.onclose = (event) => {
        if (connectionSeqRef.current !== seq || wsRef.current !== ws) {
          return;
        }
        const nextState: ConnectionState = event.code === 1008 ? 'auth_failed' : 'disconnected';
        cleanupSessionResources(nextState);
      };
    } catch (err) {
      console.error('[Voice Connection Failure]', err);
      if (connectionSeqRef.current === seq) {
        cleanupSessionResources('error');
      }
    }
  }, [token, wsUrl, cleanupSessionResources]);

  /**
   * Handles inbound WebSocket messages (both binary audio frames and JSON control events).
   */
  const handleSocketMessage = useCallback((event: MessageEvent) => {
    // 1. Binary Audio Frame (Outbound TTS from backend)
    if (event.data instanceof ArrayBuffer) {
      if (playerRef.current) {
        playerRef.current.enqueueFrame(event.data);
        updateTurnState('speaking');
        if (recorderRef.current) {
          recorderRef.current.setTutorSpeaking(true);
        }
      }
      return;
    }

    // 2. JSON Control Event
    try {
      const data = JSON.parse(event.data);
      const ensurePlayerTurnStarted = () => {
        if (
          playerRef.current &&
          data.turn_id &&
          data.turn_gen_id !== undefined &&
          data.turn_gen_id !== null
        ) {
          const genId = BigInt(data.turn_gen_id);
          if (playerRef.current.currentTurnGenId !== genId) {
            playerRef.current.startTurn(
              data.turn_id,
              data.session_id || sessionIdRef.current,
              genId
            );
          }
        }
      };

      switch (data.event_type) {
        case 'auth_success':
          setStudentId(data.student_id);
          setSessionId(data.session_id);
          setConnectionState('connected');
          break;

        case 'session_config':
          // Parameter confirmation from server
          break;

        case 'stt_partial':
          setPartialTranscript(data.text);
          updateTurnState('listening');
          break;

        case 'stt_final':
          finalTranscriptRef.current = data.text || '';
          setFinalTranscript(data.text);
          setPartialTranscript('');
          updateTurnState('processing_speech');
          break;

        case 'stt_completed':
          updateTurnState(awaitsResponseRef.current ? 'evaluating_response' : 'generating');
          if (recorderRef.current) {
            recorderRef.current.stop();
          }
          break;

        case 'voice_state': {
          const nextAwaits = Boolean(data.awaits_response);
          awaitsResponseRef.current = nextAwaits;
          setAwaitsStudentAnswer(nextAwaits);
          const srvState = String(data.state || '').toLowerCase();
          if (srvState === 'waiting_for_response') {
            if (!playerRef.current?.isPlayingAudio() && turnStateRef.current !== 'speaking') {
              updateTurnState('waiting_for_response');
            }
          } else if (srvState === 'evaluating_response') {
            updateTurnState('evaluating_response');
          } else if (srvState === 'recovering') {
            updateTurnState('recovering');
          } else if (srvState === 'thinking') {
            if (turnStateRef.current !== 'speaking') {
              updateTurnState('generating');
            }
          } else if (srvState === 'processing') {
            updateTurnState('processing_speech');
          } else if (srvState === 'listening') {
            updateTurnState('listening');
          } else if (srvState === 'interrupted') {
            updateTurnState('interrupted');
          }
          break;
        }

        case 'voice_telemetry':
          setLastTurnLatency({
            endToEndMs: typeof data.end_to_end_ms === 'number' ? data.end_to_end_ms : null,
            sttLatencyMs: typeof data.stt_latency_ms === 'number' ? data.stt_latency_ms : null,
            ttsTtfbMs: typeof data.tts_ttfb_ms === 'number' ? data.tts_ttfb_ms : null,
            outcome: data.outcome,
          });
          break;

        case 'tutor_text_delta': {
          const rawTurnId = data.turn_id;
          const rawGen = data.turn_gen_id;
          const deltaText = data.delta_text;
          const seqNum = Number(data.sequence_number);
          if (
            !rawTurnId ||
            rawGen === undefined ||
            rawGen === null ||
            typeof deltaText !== 'string' ||
            deltaText.length === 0
          ) {
            break;
          }
          const genId = BigInt(rawGen);
          const genKey = genId.toString();
          const turnKey = `${rawTurnId}:${genKey}`;

          if (
            interruptedServerGenIdsRef.current.has(genKey) ||
            highestServerGenIdRef.current > genId ||
            completedTurnKeysRef.current.has(turnKey)
          ) {
            break;
          }

          if (genId > highestServerGenIdRef.current) {
            highestServerGenIdRef.current = genId;
          }
          if (activeStreamKeyRef.current !== turnKey) {
            activeStreamKeyRef.current = turnKey;
            lastDeltaSeqRef.current = -1;
            streamingTextRef.current = '';
          }

          if (!Number.isInteger(seqNum) || seqNum <= lastDeltaSeqRef.current) {
            break;
          }

          lastDeltaSeqRef.current = seqNum;
          streamingTextRef.current += deltaText;
          setStreamingAgentName(data.agent_name || 'TeacherAgent');
          setStreamingTutorText(streamingTextRef.current);
          if (turnStateRef.current !== 'speaking') {
            updateTurnState('generating');
          }
          break;
        }

        case 'tutor_response_ready': {
          const rawTurnId = data.turn_id;
          const rawGen = data.turn_gen_id;
          if (rawTurnId && rawGen !== undefined && rawGen !== null) {
            const genId = BigInt(rawGen);
            const genKey = genId.toString();
            const turnKey = `${rawTurnId}:${genKey}`;
            if (
              interruptedServerGenIdsRef.current.has(genKey) ||
              highestServerGenIdRef.current > genId
            ) {
              break;
            }
            if (genId > highestServerGenIdRef.current) {
              highestServerGenIdRef.current = genId;
            }
            completedTurnKeysRef.current.add(turnKey);
          }

          resetStreamingTextState();
          ensurePlayerTurnStarted();
          const resp: TutorResponseData = {
            agentName: data.agent_name || 'TeacherAgent',
            responseText: data.response_text || '',
            spokenResponse: data.spoken_response || '',
            structuredContent: data.structured_content,
            quizQuestion: data.quiz_question,
            evaluationResult: data.evaluation_result,
          };
          const nextAwaitsFromReady = Boolean(data.awaits_response);
          awaitsResponseRef.current = nextAwaitsFromReady;
          setAwaitsStudentAnswer(nextAwaitsFromReady);
          updateTutorResponse(resp);
          // For batch-only TTS providers or text-only turns, mark completed (or waiting_for_response) without claiming 'speaking'
          if (turnStateRef.current !== 'speaking' && !playerRef.current?.isPlayingAudio()) {
            updateTurnState(nextAwaitsFromReady ? 'waiting_for_response' : 'completed');
          }
          if (onTurnComplete) {
            onTurnComplete(resp, {
              finalTranscript: finalTranscriptRef.current || undefined,
              sessionId: data.session_id || sessionIdRef.current || undefined,
            });
          }
          break;
        }

        case 'tts_chunk_started':
          ensurePlayerTurnStarted();
          updateTurnState('speaking');
          if (recorderRef.current) {
            recorderRef.current.setTutorSpeaking(true);
          }
          break;

        case 'tts_stream_completed':
          if (!playerRef.current?.isPlayingAudio() && turnStateRef.current === 'speaking') {
            updateTurnState(awaitsResponseRef.current ? 'waiting_for_response' : 'completed');
          }
          break;

        case 'tts_stream_cancelled':
          if (data.turn_gen_id !== undefined && data.turn_gen_id !== null) {
            interruptedServerGenIdsRef.current.add(BigInt(data.turn_gen_id).toString());
          }
          resetStreamingTextState();
          if (playerRef.current) {
            playerRef.current.interrupt();
          }
          if (recorderRef.current) {
            recorderRef.current.setTutorSpeaking(false);
          }
          updateTurnState('interrupted');
          break;

        case 'stt_error': {
          const safeMsg = sanitizeUserErrorMessage(data.error_code, data.message);
          setWarnings((prev) => [
            {
              id: `warn_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
              code: data.error_code || 'STT_STREAM_ERROR',
              message: safeMsg,
              timestamp: data.timestamp || Date.now(),
            },
            ...prev.slice(0, 4),
          ]);
          if (turnStateRef.current === 'listening' || turnStateRef.current === 'processing_speech') {
            updateTurnState('idle');
          }
          break;
        }

        case 'tts_chunk_failed': {
          const safeMsg = sanitizeUserErrorMessage(data.error_code, data.message);
          setWarnings((prev) => [
            {
              id: `warn_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
              code: data.error_code || 'AUDIO_DEGRADED',
              message: safeMsg,
              timestamp: data.timestamp || Date.now(),
            },
            ...prev.slice(0, 4),
          ]);
          if (recorderRef.current) {
            recorderRef.current.setTutorSpeaking(false);
          }
          if (turnStateRef.current === 'speaking') {
            updateTurnState(
              tutorResponseRef.current ? 'completed' : streamingTextRef.current ? 'generating' : 'idle'
            );
          }
          break;
        }

        case 'stream_warning': {
          const newWarn: StreamWarning = {
            id: `warn_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
            code: data.warning_code,
            message: sanitizeUserErrorMessage(data.warning_code, data.message),
            timestamp: data.timestamp || Date.now(),
          };
          setWarnings((prev) => [newWarn, ...prev.slice(0, 4)]);
          if (data.warning_code === 'COGNITIVE_TURN_ERROR' && turnStateRef.current === 'generating') {
            updateTurnState('idle');
          }
          break;
        }

        default:
          break;
      }
    } catch (parseErr) {
      console.warn('[Voice Gateway JSON Parse Error]', parseErr);
    }
  }, [onTurnComplete]);

  /**
   * Starts an audio turn when the user begins speaking.
   */
  const startUserTurn = useCallback(() => {
    const newTurnId = generateTurnId();
    const nextGenId = turnGenIdRef.current + 1n;
    setTurnGenId(nextGenId);
    setActiveTurnId(newTurnId);
    setPartialTranscript('');
    finalTranscriptRef.current = '';
    setFinalTranscript('');
    resetStreamingTextState();
    updateTurnState('listening');

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      const startTurnEvent = {
        event_type: 'start_turn',
        turn_id: newTurnId,
        session_id: sessionIdRef.current,
        language_code: languageCode || 'indic-auto',
        sample_rate: TARGET_SAMPLE_RATE,
      };
      wsRef.current.send(JSON.stringify(startTurnEvent));
    }

    if (recorderRef.current) {
      recorderRef.current.start(nextGenId);
    }
  }, [resetStreamingTextState, updateTurnState]);

  /**
   * Ends an audio turn when the user stops speaking.
   */
  const endUserTurn = useCallback(() => {
    updateTurnState('processing_speech');
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN && activeTurnIdRef.current) {
      const endTurnEvent = {
        event_type: 'end_turn',
        turn_id: activeTurnIdRef.current,
        session_id: sessionIdRef.current,
      };
      wsRef.current.send(JSON.stringify(endTurnEvent));
    }
  }, [updateTurnState]);

  /**
   * Triggers barge-in cancellation when the student interrupts the speaking tutor.
   */
  const handleBargeIn = useCallback((reason: string = 'client_barge_in') => {
    const nextGenId = turnGenIdRef.current + 1n;
    setTurnGenId(nextGenId);
    if (highestServerGenIdRef.current >= 0n) {
      interruptedServerGenIdsRef.current.add(highestServerGenIdRef.current.toString());
    }
    resetStreamingTextState();

    // 1. Immediately mute and flush speaker playback
    if (playerRef.current) {
      playerRef.current.interrupt();
    }
    if (recorderRef.current) {
      recorderRef.current.setTutorSpeaking(false);
    }

    // 2. Dispatch cancellation frame to server
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      const bargeInEvent = {
        event_type: 'client_barge_in',
        turn_id: activeTurnIdRef.current,
        session_id: sessionIdRef.current,
        reason,
      };
      wsRef.current.send(JSON.stringify(bargeInEvent));
    }

    updateTurnState('interrupted');

    // 3. Immediately transition into listening to student's new speech
    startUserTurn();
  }, [startUserTurn, updateTurnState]);

  /**
   * Mute toggle handler.
   */
  const toggleMute = () => {
    const nextMuted = !isMuted;
    setIsMuted(nextMuted);
    if (recorderRef.current) {
      recorderRef.current.setMuted(nextMuted);
    }
  };

  /**
   * Push-to-Talk handlers.
   */
  const handlePttDown = () => {
    if (!isPushToTalk) return;
    setIsPttPressed(true);
    if (recorderRef.current) {
      recorderRef.current.setPttActive(true);
    }
    if (playerRef.current?.isPlayingAudio()) {
      handleBargeIn('ptt_press_barge_in');
    } else {
      startUserTurn();
    }
  };

  const handlePttUp = () => {
    if (!isPushToTalk) return;
    setIsPttPressed(false);
    if (recorderRef.current) {
      recorderRef.current.setPttActive(false);
    }
    endUserTurn();
  };

  return (
    <div className={`streaming-voice-session ${className}`} data-testid="streaming-voice-session">
      {/* 1. Header Bar: Status & Connection Indicator */}
      <div className="voice-header-card">
        <div className="voice-status-group">
          <div
            className={`status-pill ${connectionState}`}
            data-testid="connection-status-pill"
            role="status"
            aria-live="polite"
          >
            <span className="status-dot" />
            <span className="status-label">
              {connectionState === 'connected'
                ? 'Live Full-Duplex'
                : connectionState === 'error'
                  ? 'Connection lost (Error)'
                  : connectionState.toUpperCase()}
            </span>
          </div>

          <div
            className={`turn-state-badge ${turnState}`}
            data-testid="turn-state-badge"
            role="status"
            aria-live="polite"
          >
            {turnState === 'listening' && (isTeluguUi ? '🎤 వింటున్నాను...' : '🎤 Listening to you...')}
            {turnState === 'processing_speech' && (isTeluguUi ? '🗣️ మాటను గుర్తిస్తున్నాను...' : '🗣️ Processing speech...')}
            {turnState === 'evaluating_response' && (isTeluguUi ? '📝 మీ సమాధానాన్ని పరిశీలిస్తున్నాను...' : '📝 Evaluating your answer...')}
            {turnState === 'generating' && (isTeluguUi ? '🧠 సమాధానం సిద్ధం చేస్తున్నాను...' : '🧠 Generating response...')}
            {turnState === 'speaking' && (isTeluguUi ? '🔊 మాట్లాడుతున్నాను...' : '🔊 Speaking response...')}
            {turnState === 'waiting_for_response' && (isTeluguUi ? '⏳ మీ సమాధానం కోసం వేచి ఉన్నాను...' : '⏳ Waiting for your answer...')}
            {turnState === 'completed' && (isTeluguUi ? '✅ సమాధానం పూర్తయింది' : '✅ Response completed')}
            {turnState === 'interrupted' && (isTeluguUi ? '⚡ ఆపివేశాము' : '⚡ Interrupted')}
            {turnState === 'recovering' && (isTeluguUi ? '🔄 కనెక్షన్ పునరుద్ధరిస్తున్నాను...' : '🔄 Recovering voice connection...')}
            {turnState === 'idle' && (isTeluguUi ? '✨ సిద్ధంగా ఉన్నాను' : '✨ Ready')}
          </div>
        </div>

        <div className="session-meta">
          {sessionId && <span className="meta-item">Session: <code>{sessionId}</code></span>}
          {studentId && <span className="meta-item">Student: <code>{studentId}</code></span>}
          {typeof lastTurnLatency?.endToEndMs === 'number' && (
            <span className="meta-item" data-testid="voice-latency-badge">
              Latency: <code>{Math.round(lastTurnLatency.endToEndMs)}ms</code>
            </span>
          )}
          {awaitsStudentAnswer && (
            <span className="meta-item" data-testid="voice-awaiting-badge">
              {isTeluguUi ? 'సమాధానం చెప్పండి' : 'Your turn to answer'}
            </span>
          )}
        </div>
      </div>

      {/* 2. Audio Energy Visualizer */}
      <div className="audio-visualizer-container">
        <div className="visualizer-bar-track">
          <div
            className={`visualizer-bar-fill ${turnState === 'speaking' ? 'tutor-active' : ''}`}
            style={{ width: `${Math.round(audioLevel * 100)}%` }}
          />
        </div>
        <div className="visualizer-subtext">
          {turnState === 'speaking' ? 'Echo-Guarded VAD Active' : 'Adaptive Voice Detection'}
        </div>
      </div>

      {/* 3. Controls Bar */}
      <div className="voice-controls-bar">
        {connectionState !== 'connected' ? (
          <button
            type="button"
            className="btn btn-primary btn-connect"
            onClick={connect}
            disabled={connectionState === 'connecting'}
            data-testid="connect-btn"
          >
            {connectionState === 'connecting'
              ? 'Connecting...'
              : connectionState === 'error'
                ? 'Reconnect Voice Session'
                : 'Connect Voice Session'}
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-secondary btn-disconnect"
            onClick={disconnect}
            data-testid="disconnect-btn"
          >
            End Voice Session
          </button>
        )}

        {connectionState === 'connected' && (
          <>
            <button
              type="button"
              className={`btn btn-control ${isMuted ? 'btn-danger' : 'btn-secondary'}`}
              onClick={toggleMute}
              data-testid="mute-toggle-btn"
            >
              {isMuted ? '🔇 Unmute' : '🎙️ Mute'}
            </button>

            <button
              type="button"
              className={`btn btn-control ${isPushToTalk ? 'btn-active' : 'btn-secondary'}`}
              onClick={() => {
                const next = !isPushToTalk;
                setIsPushToTalk(next);
                recorderRef.current?.setPushToTalkMode(next);
              }}
              data-testid="ptt-mode-btn"
            >
              {isPushToTalk ? 'PTT Mode: ON' : 'PTT Mode: OFF'}
            </button>

            {isPushToTalk && (
              <button
                type="button"
                className={`btn btn-ptt ${isPttPressed ? 'pressed' : ''}`}
                onMouseDown={handlePttDown}
                onMouseUp={handlePttUp}
                onTouchStart={handlePttDown}
                onTouchEnd={handlePttUp}
                data-testid="ptt-action-btn"
              >
                {isPttPressed ? 'Release to Send' : 'Hold to Speak'}
              </button>
            )}

            {/* Prominent Barge-in / Interrupt Tutor Button */}
            <button
              type="button"
              className="btn btn-warning btn-interrupt"
              onClick={() => handleBargeIn('manual_button_click')}
              disabled={
                turnState !== 'speaking' &&
                turnState !== 'generating' &&
                turnState !== 'processing_speech' &&
                turnState !== 'evaluating_response'
              }
              data-testid="interrupt-tutor-btn"
            >
              🛑 Interrupt Tutor
            </button>
          </>
        )}

        {onSwitchToText && (
          <button
            type="button"
            className="btn btn-secondary btn-switch-text"
            onClick={() => {
              disconnect();
              onSwitchToText();
            }}
            data-testid="switch-to-text-btn"
          >
            {isTeluguUi ? '💬 టైప్ చేసి సమాధానం ఇవ్వండి' : '💬 Type Instead'}
          </button>
        )}
      </div>

      {/* 4. Stream Warnings & Recoverable Error Banner */}
      {warnings.length > 0 && (
        <div
          className="stream-warnings-container"
          data-testid="recoverable-error-banner"
          role="status"
          aria-live="polite"
        >
          {warnings.map((w) => (
            <div key={w.id} className="warning-toast">
              <span className="warning-icon" aria-hidden="true">⚠️</span>
              <span className="warning-text">{w.message}</span>
              <button
                type="button"
                className="warning-dismiss"
                aria-label="Dismiss notice"
                onClick={() => setWarnings((prev) => prev.filter((item) => item.id !== w.id))}
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      )}

      {/* 5. Live Speech Transcript Display */}
      {(partialTranscript || finalTranscript) && (
        <div className="student-speech-card" data-testid="student-transcript-view">
          <div className="speech-sender-tag">🧑‍🎓 Student Speech</div>
          {partialTranscript && <div className="transcript-partial">"{partialTranscript}..."</div>}
          {finalTranscript && <div className="transcript-final">"{finalTranscript}"</div>}
        </div>
      )}

      {/* 6. Tutor Multimodal Content & Pedagogical Blocks */}
      {streamingTutorText && (
        <div
          className="tutor-response-container tutor-response-streaming"
          data-testid="tutor-response-streaming"
          aria-live="polite"
        >
          <div className="tutor-agent-header">
            <span className="agent-avatar" aria-hidden="true">🤖</span>
            <span className="agent-name">{streamingAgentName}</span>
            <span className="streaming-status-pill">✍️ Generating response...</span>
          </div>
          <ProgressiveMarkdownView content={streamingTutorText} />
        </div>
      )}

      {!streamingTutorText && tutorResponse && (
        <div className="tutor-response-container" data-testid="tutor-response-card">
          <div className="tutor-agent-header">
            <span className="agent-avatar" aria-hidden="true">🤖</span>
            <span className="agent-name">{tutorResponse.agentName}</span>
            {turnState === 'speaking' && (
              <span className="audio-wave-anim">🔊 Speaking response...</span>
            )}
            {turnState === 'completed' && (
              <span className="completed-status-pill">✅ Response completed</span>
            )}
          </div>

          {tutorResponse.structuredContent ? (
            <StructuredContentRenderer content={tutorResponse.structuredContent} />
          ) : (
            <div className="tutor-plain-response">
              <MathRenderer content={tutorResponse.responseText} />
            </div>
          )}

          {tutorResponse.quizQuestion && (
            <div className="quiz-challenge-box" data-testid="embedded-quiz-box">
              <h4>📝 Active Knowledge Check</h4>
              <p>{tutorResponse.quizQuestion.question_text || tutorResponse.quizQuestion.question}</p>
            </div>
          )}

          {tutorResponse.evaluationResult && (
            <div className="evaluation-result-box" data-testid="embedded-eval-box">
              <h4>🎯 Evaluation</h4>
              <p>Score: {tutorResponse.evaluationResult.score ?? 'Evaluated'}</p>
              <p>{tutorResponse.evaluationResult.feedback}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
