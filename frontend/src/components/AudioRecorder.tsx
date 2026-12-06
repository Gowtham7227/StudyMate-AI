import React, { useState, useRef, useEffect } from 'react';

export interface AudioRecorderProps {
  onRecordingComplete: (blob: Blob, mimeType: string) => void;
  onCancel?: () => void;
  disabled?: boolean;
}

export type RecorderState =
  | 'unsupported'
  | 'permission_idle'
  | 'permission_prompt'
  | 'permission_denied'
  | 'ready'
  | 'recording'
  | 'stopped';

export const AudioRecorder: React.FC<AudioRecorderProps> = ({
  onRecordingComplete,
  onCancel,
  disabled = false,
}) => {
  const [recorderState, setRecorderState] = useState<RecorderState>('permission_idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [mimeType, setMimeType] = useState<string>('audio/wav');

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const timerIntervalRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    // Check browser support
    if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setRecorderState('unsupported');
      setErrorMessage('Your browser does not support audio recording. Please use Chrome, Edge, or Firefox.');
    }
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const requestMicrophonePermission = async () => {
    setRecorderState('permission_prompt');
    setErrorMessage(null);

    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: { ideal: 1 },
            sampleRate: { ideal: 16000 },
            echoCancellation: true,
            noiseSuppression: true,
          },
        });
      } catch (err: any) {
        if (err.name === 'OverconstrainedError' || err.name === 'ConstraintNotSatisfiedError') {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        } else {
          throw err;
        }
      }
      streamRef.current = stream;
      setRecorderState('ready');
    } catch (err: any) {
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        setRecorderState('permission_denied');
        setErrorMessage('Microphone access was denied. Please allow microphone permissions in your browser settings.');
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        setRecorderState('permission_denied');
        setErrorMessage('No microphone device found on this system. Please connect an audio input device.');
      } else {
        setRecorderState('permission_denied');
        setErrorMessage(`Microphone error: ${err.message || 'Unable to access microphone'}`);
      }
    }
  };

  const startRecording = async () => {
    if (!streamRef.current) {
      await requestMicrophonePermission();
      if (!streamRef.current) return;
    }

    try {
      // Determine best supported mime type
      let selectedMime = '';
      if (typeof MediaRecorder !== 'undefined') {
        const candidates = [
          'audio/webm;codecs=opus',
          'audio/webm',
          'audio/ogg;codecs=opus',
          'audio/ogg',
          'audio/mp4',
          'audio/wav',
        ];
        for (const candidate of candidates) {
          if (typeof MediaRecorder.isTypeSupported === 'function' && MediaRecorder.isTypeSupported(candidate)) {
            selectedMime = candidate;
            break;
          }
        }
      }

      const recorder = selectedMime
        ? new MediaRecorder(streamRef.current, { mimeType: selectedMime })
        : new MediaRecorder(streamRef.current);

      const effectiveMime = recorder.mimeType || selectedMime || 'audio/webm';
      setMimeType(effectiveMime);
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const actualType = recorder.mimeType || effectiveMime;
        const audioBlob = new Blob(audioChunksRef.current, { type: actualType });
        setRecordedBlob(audioBlob);
        const url = URL.createObjectURL(audioBlob);
        setPreviewUrl(url);
        setRecorderState('stopped');
      };

      recorder.start(250); // Collect data every 250ms
      setRecorderState('recording');
      setRecordingSeconds(0);
      setPreviewUrl(null);

      timerIntervalRef.current = window.setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err: any) {
      setErrorMessage(`Failed to start recording: ${err.message}`);
      setRecorderState('ready');
    }
  };

  const stopRecording = () => {
    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }

    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.stop();
    }
  };

  const cancelRecording = () => {
    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }

    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.stop();
    }

    audioChunksRef.current = [];
    setRecordedBlob(null);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
    }
    setRecordingSeconds(0);
    setRecorderState(streamRef.current ? 'ready' : 'permission_idle');
    if (onCancel) {
      onCancel();
    }
  };

  const confirmAndProceed = () => {
    if (recordedBlob) {
      onRecordingComplete(recordedBlob, mimeType);
    }
  };

  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="audio-recorder-card">
      <div className="recorder-header">
        <h3 className="recorder-title">🎙️ Voice Input (Telugu / English)</h3>
        <span className={`status-pill status-${recorderState}`}>
          {recorderState === 'recording' && '🔴 Recording Live'}
          {recorderState === 'ready' && '🟢 Microphone Ready'}
          {recorderState === 'stopped' && '⏹️ Clip Recorded'}
          {recorderState === 'permission_idle' && '⚪ Mic Inactive'}
          {recorderState === 'permission_prompt' && '🟡 Requesting Permission'}
          {recorderState === 'permission_denied' && '❌ Permission Denied'}
          {recorderState === 'unsupported' && '⚠️ Unsupported Browser'}
        </span>
      </div>

      {errorMessage && (
        <div className="alert-box alert-error" role="alert">
          <p>{errorMessage}</p>
          {recorderState === 'permission_denied' && (
            <button
              className="btn btn-secondary btn-sm"
              onClick={requestMicrophonePermission}
              style={{ marginTop: '0.5rem' }}
            >
              🔄 Retry Permission Request
            </button>
          )}
        </div>
      )}

      {/* Permission Request State */}
      {recorderState === 'permission_idle' && (
        <div className="recorder-action-box">
          <p className="recorder-instruction">
            Click below to grant microphone access so you can speak your questions in Telugu or English.
          </p>
          <button
            className="btn btn-primary"
            onClick={requestMicrophonePermission}
            disabled={disabled}
            data-testid="enable-mic-btn"
          >
            🎤 Enable Microphone Access
          </button>
        </div>
      )}

      {/* Ready State */}
      {recorderState === 'ready' && (
        <div className="recorder-action-box">
          <p className="recorder-instruction">
            Microphone connected. Click the record button and speak clearly.
          </p>
          <button
            className="btn btn-danger btn-pulse"
            onClick={startRecording}
            disabled={disabled}
            data-testid="start-recording-btn"
          >
            🔴 Start Recording
          </button>
        </div>
      )}

      {/* Live Recording State */}
      {recorderState === 'recording' && (
        <div className="recording-active-view">
          <div className="pulse-visualizer">
            <span className="pulse-circle"></span>
            <span className="recording-timer" aria-live="polite">
              {formatTime(recordingSeconds)}
            </span>
          </div>
          <p className="recording-hint">Listening to your question... Speak in Telugu, English or Tanglish.</p>
          <div className="recorder-btn-group">
            <button className="btn btn-warning" onClick={stopRecording} data-testid="stop-recording-btn">
              ⏹️ Stop & Review
            </button>
            <button className="btn btn-outline" onClick={cancelRecording} data-testid="cancel-recording-btn">
              ❌ Cancel
            </button>
          </div>
        </div>
      )}

      {/* Stopped / Preview State */}
      {recorderState === 'stopped' && previewUrl && (
        <div className="preview-container">
          <p className="preview-label">🎧 Listen to your recording before sending:</p>
          <audio controls src={previewUrl} className="audio-preview-element" data-testid="audio-preview" />
          <div className="preview-meta">
            <span>Duration: {formatTime(recordingSeconds)}</span>
            <span>Size: {recordedBlob ? `${(recordedBlob.size / 1024).toFixed(1)} KB` : '0 KB'}</span>
          </div>
          <div className="recorder-btn-group">
            <button className="btn btn-primary" onClick={confirmAndProceed} disabled={disabled} data-testid="confirm-recording-btn">
              🚀 Transcribe & Ask Tutor
            </button>
            <button className="btn btn-secondary" onClick={startRecording} disabled={disabled} data-testid="re-record-btn">
              🔄 Re-record
            </button>
            <button className="btn btn-outline" onClick={cancelRecording} disabled={disabled} data-testid="discard-recording-btn">
              ❌ Discard
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
