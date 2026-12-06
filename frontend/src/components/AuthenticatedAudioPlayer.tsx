import React, { useState, useEffect, useRef } from 'react';
import { fetchAuthenticatedAudio, StudentAuthContext } from '../services/api';

export interface AuthenticatedAudioPlayerProps {
  audioUrl: string;
  auth?: StudentAuthContext;
  autoPlay?: boolean;
  title?: string;
  fetchAudioBlob?: (url: string) => Promise<Blob>;
}

export const AuthenticatedAudioPlayer: React.FC<AuthenticatedAudioPlayerProps> = ({
  audioUrl,
  auth,
  autoPlay = false,
  title = 'Tutor Spoken Explanation (Gnani Timbre TTS)',
  fetchAudioBlob,
}) => {
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);

  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    let active = true;
    setIsLoading(true);
    setError(null);
    setBlobUrl(null);

    const loadAudioBlob = async () => {
      try {
        const blob = fetchAudioBlob
          ? await fetchAudioBlob(audioUrl)
          : await fetchAuthenticatedAudio(audioUrl, auth);
        if (!active) return;
        const objectUrl = URL.createObjectURL(blob);
        setBlobUrl(objectUrl);
        setIsLoading(false);
      } catch (err: any) {
        if (!active) return;
        setError(err.message || 'Failed to load authenticated audio');
        setIsLoading(false);
      }
    };

    loadAudioBlob();

    return () => {
      active = false;
      if (blobUrl) {
        URL.revokeObjectURL(blobUrl);
      }
    };
  }, [audioUrl, auth?.token]);

  useEffect(() => {
    if (blobUrl && autoPlay && audioRef.current) {
      audioRef.current.play().catch(() => {
        // Autoplay may be blocked by browser policy; user can click play
      });
    }
  }, [blobUrl, autoPlay]);

  const togglePlayPause = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
    } else {
      audioRef.current.play();
    }
  };

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime);
    }
  };

  const handleLoadedMetadata = () => {
    if (audioRef.current) {
      setDuration(audioRef.current.duration);
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const time = parseFloat(e.target.value);
    if (audioRef.current) {
      audioRef.current.currentTime = time;
      setCurrentTime(time);
    }
  };

  const handleReplay = () => {
    if (audioRef.current) {
      audioRef.current.currentTime = 0;
      audioRef.current.play();
    }
  };

  const formatTime = (secs: number) => {
    if (isNaN(secs)) return '0:00';
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m}:${s.toString().padStart(2, '0')}`;
  };

  return (
    <div className="audio-player-card">
      <div className="player-header">
        <span className="player-icon">🔊</span>
        <div className="player-info">
          <h4 className="player-title">{title}</h4>
          <span className="player-sub">Neural voice synthesized in real-time</span>
        </div>
      </div>

      {isLoading && (
        <div className="player-loading">
          <div className="spinner-sm"></div>
          <span>Loading secure audio stream...</span>
        </div>
      )}

      {error && (
        <div className="player-error" role="alert">
          <span>⚠️ {error}</span>
        </div>
      )}

      {blobUrl && (
        <div className="player-controls">
          <audio
            ref={audioRef}
            src={blobUrl}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onEnded={() => setIsPlaying(false)}
            onTimeUpdate={handleTimeUpdate}
            onLoadedMetadata={handleLoadedMetadata}
            data-testid="auth-audio-element"
          />

          <div className="control-bar">
            <button
              className="play-btn"
              onClick={togglePlayPause}
              aria-label={isPlaying ? 'Pause speech' : 'Play speech'}
            >
              {isPlaying ? '⏸️' : '▶️'}
            </button>
            <button
              className="replay-btn"
              onClick={handleReplay}
              aria-label="Replay from start"
            >
              🔄
            </button>

            <span className="time-display">{formatTime(currentTime)}</span>
            <input
              type="range"
              className="seek-slider"
              min={0}
              max={duration || 100}
              step={0.1}
              value={currentTime}
              onChange={handleSeek}
              aria-label="Audio scrubber"
            />
            <span className="time-display">{formatTime(duration)}</span>
          </div>
        </div>
      )}
    </div>
  );
};
