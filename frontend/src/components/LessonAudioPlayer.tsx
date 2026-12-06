import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  AudioSectionMetadata,
  StudentAuthContext,
  fetchAuthenticatedAudio,
  synthesizeSpeech,
} from '../services/api';

export interface LessonAudioPlayerProps {
  sections: AudioSectionMetadata[];
  auth?: StudentAuthContext;
  autoPlay?: boolean;
  onSectionChange?: (sectionIndex: number) => void;
  onLessonComplete?: () => void;
  fetchAudioBlob?: (url: string) => Promise<Blob>;
  onSynthesizeSpeech?: (text: string, lang: string) => Promise<{ audio_id: string; audio_url: string }>;
}

export const LessonAudioPlayer: React.FC<LessonAudioPlayerProps> = ({
  sections,
  auth,
  autoPlay = false,
  onSectionChange,
  onLessonComplete,
  fetchAudioBlob,
  onSynthesizeSpeech,
}) => {
  const [localSections, setLocalSections] = useState<AudioSectionMetadata[]>(sections);
  const [currentIndex, setCurrentIndex] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isRetrying, setIsRetrying] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);
  const [isCompleted, setIsCompleted] = useState<boolean>(false);

  // Cache of fetched blob object URLs keyed by section index
  const blobUrlsRef = useRef<Map<number, string>>(new Map());
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playRequestedRef = useRef<boolean>(autoPlay);

  // Synchronize localSections if parent updates sections prop
  useEffect(() => {
    setLocalSections(sections);
  }, [sections]);

  // Cleanup all allocated object URLs and pause audio on unmount
  useEffect(() => {
    const audioEl = audioRef.current;
    return () => {
      if (audioEl) {
        try {
          audioEl.pause();
          audioEl.src = '';
        } catch {}
      }
      blobUrlsRef.current.forEach((url) => {
        try {
          URL.revokeObjectURL(url);
        } catch {}
      });
      blobUrlsRef.current.clear();
    };
  }, []);

  const currentSection = localSections[currentIndex] || null;

  // Load and prepare audio blob for a specific section
  const loadSectionAudio = useCallback(
    async (index: number): Promise<string | null> => {
      const sec = localSections[index];
      if (!sec) return null;

      // Check if already in cache
      if (blobUrlsRef.current.has(index)) {
        return blobUrlsRef.current.get(index)!;
      }

      if (!sec.audio_url || sec.status === 'failed') {
        setError(`Audio for section ${index + 1} (${sec.title}) is not available.`);
        return null;
      }

      try {
        setIsLoading(true);
        setError(null);
        const blob = fetchAudioBlob
          ? await fetchAudioBlob(sec.audio_url)
          : await fetchAuthenticatedAudio(sec.audio_url, auth);
        const objectUrl = URL.createObjectURL(blob);
        blobUrlsRef.current.set(index, objectUrl);
        setIsLoading(false);
        return objectUrl;
      } catch (err: any) {
        setIsLoading(false);
        setError(err.message || 'Failed to stream authenticated audio section.');
        return null;
      }
    },
    [localSections, auth]
  );

  // Effect to load and switch audio when currentIndex changes
  useEffect(() => {
    let cancelled = false;

    const prepareAndPlay = async () => {
      if (!currentSection) return;

      setCurrentTime(0);
      setDuration(0);
      setIsCompleted(false);

      if (currentSection.status === 'failed' || !currentSection.audio_url) {
        setError(`విభాగం ${currentIndex + 1} (${currentSection.title}) ఆడియో అందుబాటులో లేదు.`);
        setIsPlaying(false);
        if (audioRef.current) {
          audioRef.current.pause();
          audioRef.current.src = '';
        }
        return;
      }

      setError(null);
      const url = await loadSectionAudio(currentIndex);
      if (cancelled) return;

      if (url && audioRef.current) {
        audioRef.current.src = url;
        audioRef.current.load();

        if (playRequestedRef.current) {
          audioRef.current
            .play()
            .then(() => {
              if (!cancelled) setIsPlaying(true);
            })
            .catch(() => {
              // Autoplay policy blocked; user must click play
              if (!cancelled) setIsPlaying(false);
            });
        }
      }
    };

    prepareAndPlay();
    onSectionChange?.(currentIndex);

    return () => {
      cancelled = true;
    };
  }, [currentIndex, currentSection?.audio_url, currentSection?.status, loadSectionAudio, onSectionChange]);

  // Play / Pause toggle
  const togglePlayPause = () => {
    if (!audioRef.current) return;

    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
      playRequestedRef.current = false;
    } else {
      playRequestedRef.current = true;
      audioRef.current
        .play()
        .then(() => setIsPlaying(true))
        .catch((err) => {
          console.warn('Audio play failed:', err);
          setIsPlaying(false);
        });
    }
  };

  // Auto-advance to next section on audio finish
  const handleEnded = () => {
    setIsPlaying(false);
    if (currentIndex < localSections.length - 1) {
      const nextIdx = currentIndex + 1;
      playRequestedRef.current = true;
      setCurrentIndex(nextIdx);
    } else {
      setIsCompleted(true);
      playRequestedRef.current = false;
      onLessonComplete?.();
    }
  };

  // Next section navigation
  const handleNext = () => {
    if (currentIndex < localSections.length - 1) {
      playRequestedRef.current = isPlaying;
      setCurrentIndex((prev) => prev + 1);
    }
  };

  // Previous section navigation
  const handlePrev = () => {
    if (currentIndex > 0) {
      playRequestedRef.current = isPlaying;
      setCurrentIndex((prev) => prev - 1);
    }
  };

  // Replay current section
  const handleReplay = () => {
    if (audioRef.current) {
      audioRef.current.currentTime = 0;
      setCurrentTime(0);
      playRequestedRef.current = true;
      audioRef.current
        .play()
        .then(() => setIsPlaying(true))
        .catch(() => setIsPlaying(false));
    }
  };

  // Seek within current section
  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const time = parseFloat(e.target.value);
    if (audioRef.current) {
      audioRef.current.currentTime = time;
      setCurrentTime(time);
    }
  };

  // Jump to specific section
  const handleSelectSection = (idx: number) => {
    if (idx >= 0 && idx < localSections.length) {
      playRequestedRef.current = true;
      setCurrentIndex(idx);
    }
  };

  // Retry generating audio for a failed section
  const handleRetryFailedSection = async () => {
    if (!currentSection) return;

    try {
      setIsRetrying(true);
      setError(null);

      const textToSynthesize = currentSection.speech_text || currentSection.title;
      const res = onSynthesizeSpeech
        ? await onSynthesizeSpeech(textToSynthesize, 'te-IN')
        : await synthesizeSpeech(textToSynthesize, 'te-IN', auth);

      // Invalidate blob cache for this index
      if (blobUrlsRef.current.has(currentIndex)) {
        URL.revokeObjectURL(blobUrlsRef.current.get(currentIndex)!);
        blobUrlsRef.current.delete(currentIndex);
      }

      // Update local state with newly synthesized audio
      setLocalSections((prev) =>
        prev.map((s, idx) =>
          idx === currentIndex
            ? { ...s, audio_url: res.audio_url, audio_id: res.audio_id, status: 'completed' }
            : s
        )
      );

      playRequestedRef.current = true;
      setIsRetrying(false);
    } catch (err: any) {
      setIsRetrying(false);
      setError(`Retry failed: ${err.message || 'Could not synthesize section audio'}`);
    }
  };

  const formatTime = (secs: number) => {
    if (!secs || isNaN(secs)) return '0:00';
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m}:${s < 10 ? '0' : ''}${s}`;
  };

  const overallProgressPercent = localSections.length > 0
    ? Math.round(((currentIndex + (duration > 0 ? currentTime / duration : 0)) / localSections.length) * 100)
    : 0;

  if (!localSections || localSections.length === 0) {
    return null;
  }

  return (
    <div className="lesson-audio-player-card" data-testid="lesson-audio-player">
      <audio
        ref={audioRef}
        data-testid="lesson-audio-element"
        onTimeUpdate={() => audioRef.current && setCurrentTime(audioRef.current.currentTime)}
        onLoadedMetadata={() => audioRef.current && setDuration(audioRef.current.duration)}
        onEnded={handleEnded}
        onError={() => {
          setError('Failed to play audio stream.');
          setIsPlaying(false);
        }}
      />

      {/* Header & Overall Progress */}
      <div className="player-main-header">
        <div className="header-meta">
          <span className="player-badge">🎧 Full Lesson Audio</span>
          <span className="player-provider-tag">Gnani Timbre TTS</span>
        </div>
        <div className="overall-progress-box">
          <div className="progress-info-text">
            <span>Overall Lesson Progress</span>
            <span className="progress-percent-label">{overallProgressPercent}%</span>
          </div>
          <div className="progress-track-bg">
            <div
              className="progress-fill-bar"
              style={{ width: `${Math.min(100, Math.max(0, overallProgressPercent))}%` }}
            />
          </div>
        </div>
      </div>

      {/* Current Section Info */}
      <div className="current-section-banner">
        <div className="section-step-indicator">
          <span className="step-tag">Section {currentIndex + 1} of {localSections.length}</span>
          {currentSection && (
            <span
              className={`section-status-pill ${
                currentSection.status === 'failed'
                  ? 'status-failed'
                  : isCompleted && currentIndex === localSections.length - 1
                  ? 'status-complete'
                  : isPlaying
                  ? 'status-playing'
                  : 'status-ready'
              }`}
            >
              {currentSection.status === 'failed'
                ? '⚠️ Generation Failed'
                : isPlaying
                ? '🔊 Now Playing'
                : 'Ready'}
            </span>
          )}
        </div>
        <h4 className="active-section-title" data-testid="active-section-title">
          {currentSection ? currentSection.title : 'Loading section...'}
        </h4>
      </div>

      {/* Error or Retry Display */}
      {error && (
        <div className="player-error-alert" role="alert">
          <span className="error-icon">⚠️</span>
          <span className="error-msg">{error}</span>
          {currentSection && currentSection.status === 'failed' && (
            <button
              type="button"
              className="retry-section-btn"
              onClick={handleRetryFailedSection}
              disabled={isRetrying}
              data-testid="retry-section-btn"
            >
              {isRetrying ? '🔄 Retrying...' : '🔄 Retry Section Audio'}
            </button>
          )}
        </div>
      )}

      {/* Lesson Completed Celebration Banner */}
      {isCompleted && (
        <div className="lesson-completed-banner" data-testid="lesson-completed-banner">
          <span className="completed-icon">🎉</span>
          <div className="completed-text">
            <strong>పాఠ్యాంశ వివరణ పూర్తయింది! (Lesson Audio Completed)</strong>
            <p>You have listened to the complete lesson including formulas, examples, and recap.</p>
          </div>
          <button
            type="button"
            className="replay-lesson-btn"
            onClick={() => handleSelectSection(0)}
          >
            ↺ Replay Lesson
          </button>
        </div>
      )}

      {/* Player Controls Bar */}
      <div className="playback-controls-bar">
        <button
          type="button"
          className="nav-btn prev-btn"
          onClick={handlePrev}
          disabled={currentIndex === 0 || isLoading}
          title="Previous section"
          aria-label="Previous section"
          data-testid="prev-section-btn"
        >
          ⏮️
        </button>

        <button
          type="button"
          className={`primary-play-btn ${isPlaying ? 'is-playing' : ''}`}
          onClick={togglePlayPause}
          disabled={isLoading || (currentSection?.status === 'failed' && !currentSection.audio_url)}
          title={isPlaying ? 'Pause' : 'Play'}
          aria-label={isPlaying ? 'Pause speech' : 'Play speech'}
          data-testid="play-pause-btn"
        >
          {isLoading ? (
            <span className="spinner-xs"></span>
          ) : isPlaying ? (
            '⏸️'
          ) : (
            '▶️'
          )}
        </button>

        <button
          type="button"
          className="nav-btn next-btn"
          onClick={handleNext}
          disabled={currentIndex === localSections.length - 1 || isLoading}
          title="Next section"
          aria-label="Next section"
          data-testid="next-section-btn"
        >
          ⏭️
        </button>

        <button
          type="button"
          className="nav-btn replay-btn"
          onClick={handleReplay}
          disabled={isLoading || !currentSection?.audio_url}
          title="Replay current section"
          aria-label="Replay current section"
          data-testid="replay-section-btn"
        >
          ↺
        </button>

        {/* Section Seek Slider */}
        <div className="seek-container">
          <input
            type="range"
            min={0}
            max={duration || 100}
            step={0.1}
            value={currentTime}
            onChange={handleSeek}
            className="section-seek-bar"
            aria-label="Audio progress slider"
            disabled={!duration || isLoading}
          />
          <div className="section-time-stamps">
            <span>{formatTime(currentTime)}</span>
            <span>/</span>
            <span>{formatTime(duration)}</span>
          </div>
        </div>
      </div>

      {/* Ordered Section Navigation Playlist */}
      <div className="sections-playlist-container">
        <div className="playlist-heading">
          <span>📚 Lesson Sections ({localSections.length})</span>
        </div>
        <div className="sections-pill-grid" data-testid="sections-pill-grid">
          {localSections.map((sec, idx) => {
            const isCurrent = idx === currentIndex;
            const isFailed = sec.status === 'failed';
            return (
              <button
                key={idx}
                type="button"
                className={`section-pill-item ${isCurrent ? 'active' : ''} ${
                  isFailed ? 'failed' : ''
                }`}
                onClick={() => handleSelectSection(idx)}
                data-testid={`section-pill-${idx}`}
              >
                <span className="pill-index">{idx + 1}</span>
                <span className="pill-title">{sec.title}</span>
                <span className="pill-icon">
                  {isCurrent && isPlaying ? '🔊' : isFailed ? '⚠️' : '✓'}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
