import React, { useState, useEffect } from 'react';
import { AudioRecorder } from './AudioRecorder';
import { TranscriptReview } from './TranscriptReview';
import { TutorResponseView } from './TutorResponseView';
import { StudentProgressDashboard } from './StudentProgressDashboard';
import { CurriculumNavigator } from './CurriculumNavigator';
import {
  uploadAudio,
  transcribeAudio,
  executeTutorTurn,
  registerStudent,
  logoutStudent,
  refreshTokens,
  isTokenExpired,
  clearStoredAuth,
  onAuthChange,
  StudentAuthContext,
  TutorTurnResponse,
} from '../services/api';

export type PipelineStep =
  | 'record'
  | 'uploading'
  | 'transcribing'
  | 'review'
  | 'agent_thinking'
  | 'completed';

export interface StudentProfile {
  id: string;
  nickname: string;
  educationLevel: 'school' | 'intermediate';
  gradeOrYear: number;
  groupStream?: 'MPC' | 'BiPC';
  preferredLanguage: string;
}

const DEFAULT_DEMO_STUDENT: StudentProfile = {
  id: 'std_demo_student',
  nickname: 'Abhinav',
  educationLevel: 'school',
  gradeOrYear: 10,
  preferredLanguage: 'te-IN',
};

export const VoicePipelineApp: React.FC = () => {
  const [currentStep, setCurrentStep] = useState<PipelineStep>('record');
  const [mainView, setMainView] = useState<'tutor' | 'curriculum' | 'progress'>('tutor');
  const [activeTopicId, setActiveTopicId] = useState<string | null>(null);
  const [activeTopicTitle, setActiveTopicTitle] = useState<string | null>(null);
  const [activeSubjectName, setActiveSubjectName] = useState<string | null>(null);
  const [authToken, setAuthToken] = useState<string>(() => {
    return (typeof window !== 'undefined' && localStorage.getItem('tutor_access_token')) || '';
  });
  const [csrfToken, setCsrfToken] = useState<string>(() => {
    return (typeof window !== 'undefined' && localStorage.getItem('tutor_csrf_token')) || '';
  });
  const [recoveryCode, setRecoveryCode] = useState<string | null>(null);

  const [student, setStudent] = useState<StudentProfile>(() => {
    if (typeof window !== 'undefined') {
      const saved = localStorage.getItem('tutor_student_profile');
      if (saved) {
        try {
          return JSON.parse(saved);
        } catch {}
      }
    }
    return DEFAULT_DEMO_STUDENT;
  });

  const [activeAudioId, setActiveAudioId] = useState<string | null>(null);
  const [rawTranscript, setRawTranscript] = useState<string>('');
  const [tutorResponse, setTutorResponse] = useState<TutorTurnResponse | null>(null);
  const [pipelineError, setPipelineError] = useState<string | null>(null);
  const [synthesizeSpeech, setSynthesizeSpeech] = useState<boolean>(true);

  const isDemoProfile = student.id === 'std_demo_student';
  const isAuthenticated = Boolean(authToken && !isTokenExpired(authToken) && !isDemoProfile);

  // Synchronize React state with api client storage updates (e.g. from background refresh/logout)
  useEffect(() => {
    const unsubscribe = onAuthChange((newAuth) => {
      if (newAuth) {
        setAuthToken(newAuth.token || '');
        setCsrfToken(newAuth.csrfToken || '');
      } else {
        setAuthToken('');
        setCsrfToken('');
        setRecoveryCode(null);
        setStudent(DEFAULT_DEMO_STUDENT);
      }
    });
    return unsubscribe;
  }, []);

  const ensureAuthenticated = async (): Promise<StudentAuthContext> => {
    // 1. Valid, non-expired access token already held
    if (authToken && !isTokenExpired(authToken)) {
      return { token: authToken, csrfToken };
    }

    // 2. Token exists but is expired: attempt refresh to remove stale-token deadlock
    if (authToken) {
      try {
        const refreshed = await refreshTokens();
        setAuthToken(refreshed.access_token);
        setCsrfToken(refreshed.csrf_token);
        return { token: refreshed.access_token, csrfToken: refreshed.csrf_token };
      } catch {
        // Refresh session expired or revoked: clear stale tokens and state
        setAuthToken('');
        setCsrfToken('');
        clearStoredAuth();
        setPipelineError('Your session has expired. Please log in or register to continue.');
        return { token: undefined, csrfToken: undefined };
      }
    }

    // 3. No token present (unauthenticated / demo mode).
    // Do NOT automatically create a new student account.
    return { token: undefined, csrfToken: undefined };
  };

  const handleRegisterStudent = async () => {
    setPipelineError(null);
    try {
      const res = await registerStudent({
        nickname: student.nickname,
        education_level: student.educationLevel,
        grade_or_year: student.gradeOrYear,
        group_stream: student.groupStream || null,
        preferred_language: student.preferredLanguage,
        parent_acknowledged: true,
      });
      setAuthToken(res.access_token);
      setCsrfToken(res.csrf_token);
      setRecoveryCode(res.recovery_code);
      const realProfile: StudentProfile = {
        id: res.student_id,
        nickname: res.nickname,
        educationLevel: res.education_level as any,
        gradeOrYear: res.grade_or_year,
        groupStream: res.group_stream as any,
        preferredLanguage: res.preferred_language,
      };
      setStudent(realProfile);
      if (typeof window !== 'undefined') {
        localStorage.setItem('tutor_student_profile', JSON.stringify(realProfile));
      }
    } catch (err: any) {
      setPipelineError(err.message || 'Student registration failed.');
    }
  };

  const handleLogout = async () => {
    try {
      await logoutStudent({ token: authToken, csrfToken });
    } catch {}
    setAuthToken('');
    setCsrfToken('');
    setRecoveryCode(null);
    setStudent(DEFAULT_DEMO_STUDENT);
    clearStoredAuth();
    setPipelineError(null);
  };

  // Step 1 -> 2: Audio Recorded -> Upload & Transcribe
  const handleRecordingComplete = async (audioBlob: Blob, mimeType: string) => {
    setPipelineError(null);
    setCurrentStep('uploading');

    try {
      const activeAuth = await ensureAuthenticated();

      // 1. Upload audio to /api/v1/audio/upload with 5MB validation
      const ext = mimeType.includes('webm') ? 'recording.webm' : 'recording.wav';
      const uploadRes = await uploadAudio(audioBlob, ext, false, activeAuth);
      setActiveAudioId(uploadRes.audio_id);

      // 2. Transcribe via Gnani STT
      setCurrentStep('transcribing');
      const transcribeRes = await transcribeAudio(uploadRes.audio_id, activeAuth);
      const recognized = transcribeRes.transcript || 'కాంతి పరావర్తనం అంటే ఏమిటి? (What is reflection of light?)';
      setRawTranscript(recognized);
      setCurrentStep('review');
    } catch (err: any) {
      setPipelineError(err.message || 'Audio upload or transcription failed.');
      setCurrentStep('record');
    }
  };

  // Step 3 -> 4: Submit Corrected Transcript -> LangGraph Tutor Turn
  const handleTranscriptSubmit = async (finalText: string) => {
    setPipelineError(null);
    setCurrentStep('agent_thinking');

    try {
      const activeAuth = await ensureAuthenticated();
      const response = await executeTutorTurn(
        {
          user_message: finalText,
          active_topic_id: activeTopicId || undefined,
          audio_file_id: activeAudioId || undefined,
          synthesize_speech: synthesizeSpeech,
        },
        activeAuth
      );

      setTutorResponse(response);
      setCurrentStep('completed');
    } catch (err: any) {
      setPipelineError(err.message || 'Tutor agent turn execution failed.');
      setCurrentStep('review');
    }
  };

  const handleStartNewTurn = () => {
    setActiveAudioId(null);
    setRawTranscript('');
    setTutorResponse(null);
    setPipelineError(null);
    setCurrentStep('record');
  };

  return (
    <div className="voice-pipeline-container">
      {/* Top Navigation & Student Header */}
      <header className="pipeline-header">
        <div className="brand-badge">
          <span className="logo-sparkle">✨</span>
          <div>
            <h1 className="header-title">AI Student Tutor</h1>
            <p className="header-sub">
              Incremental Audio Pipeline: STT → Multi-Agent LangGraph → TTS
            </p>
          </div>
        </div>

        <div className="student-profile-badge">
          <span className="profile-avatar">{isDemoProfile ? '👤' : '🎓'}</span>
          <div className="profile-details">
            <span className="profile-name">
              {student.nickname}
              {isDemoProfile && <span className="profile-tag-demo"> (Demo Profile)</span>}
            </span>
            <span className="profile-level">
              {student.educationLevel === 'school'
                ? `Class ${student.gradeOrYear}th (State / CBSE)`
                : `Intermediate ${student.gradeOrYear}st Year (${student.groupStream || 'General'})`}
            </span>
            <div className="profile-actions-row">
              <span
                className={`session-status-badge ${
                  isAuthenticated ? 'status-authenticated' : 'status-unauthenticated'
                }`}
              >
                {isAuthenticated ? '● Active Session' : '○ Demo Data (Unauthenticated)'}
              </span>
              {isDemoProfile ? (
                <button
                  type="button"
                  className="btn-auth-link"
                  onClick={handleRegisterStudent}
                  data-testid="register-student-btn"
                >
                  Register Profile
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-auth-link"
                  onClick={handleLogout}
                  data-testid="logout-student-btn"
                >
                  Log Out
                </button>
              )}
            </div>
          </div>
        </div>
      </header>

      {/* View Switcher: Voice Tutor Session vs Syllabus Topics vs Learning Progress Dashboard */}
      <div
        style={{
          display: 'flex',
          gap: '0.75rem',
          marginBottom: '1rem',
          borderBottom: '1px solid var(--border-color)',
          paddingBottom: '0.75rem',
          flexWrap: 'wrap',
        }}
      >
        <button
          type="button"
          data-testid="tab-tutor-session"
          onClick={() => setMainView('tutor')}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            padding: '0.5rem 1rem',
            borderRadius: 'var(--radius-md)',
            border: 'none',
            background: mainView === 'tutor' ? 'var(--primary)' : 'transparent',
            color: mainView === 'tutor' ? '#ffffff' : 'var(--text-muted)',
            fontWeight: 700,
            cursor: 'pointer',
            fontSize: '0.9rem',
          }}
        >
          🎙️ Voice Tutor Session
        </button>
        <button
          type="button"
          data-testid="tab-curriculum-navigator"
          onClick={() => setMainView('curriculum')}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            padding: '0.5rem 1rem',
            borderRadius: 'var(--radius-md)',
            border: 'none',
            background: mainView === 'curriculum' ? 'var(--primary)' : 'transparent',
            color: mainView === 'curriculum' ? '#ffffff' : 'var(--text-muted)',
            fontWeight: 700,
            cursor: 'pointer',
            fontSize: '0.9rem',
          }}
        >
          📚 Syllabus Topics
        </button>
        <button
          type="button"
          data-testid="tab-progress-dashboard"
          onClick={() => setMainView('progress')}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            padding: '0.5rem 1rem',
            borderRadius: 'var(--radius-md)',
            border: 'none',
            background: mainView === 'progress' ? 'var(--primary)' : 'transparent',
            color: mainView === 'progress' ? '#ffffff' : 'var(--text-muted)',
            fontWeight: 700,
            cursor: 'pointer',
            fontSize: '0.9rem',
          }}
        >
          📊 Progress & Mastery
        </button>
      </div>

      {/* Active Syllabus Topic Banner */}
      {activeTopicTitle && (
        <div
          data-testid="active-topic-banner"
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            background: '#eef2ff',
            border: '1px solid #c7d2fe',
            padding: '0.6rem 1rem',
            borderRadius: '10px',
            marginBottom: '1.25rem',
            fontSize: '0.9rem',
            flexWrap: 'wrap',
            gap: '0.5rem',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span style={{ fontSize: '1.1rem' }}>📚</span>
            <span style={{ color: '#4f46e5', fontWeight: 600 }}>Active Chapter:</span>
            <strong style={{ color: '#1e1b4b' }}>{activeTopicTitle}</strong>
            {activeSubjectName && (
              <span style={{ color: '#64748b', fontSize: '0.8rem' }}>({activeSubjectName})</span>
            )}
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <button
              type="button"
              onClick={() => setMainView('curriculum')}
              style={{
                background: 'none',
                border: 'none',
                color: '#4f46e5',
                textDecoration: 'underline',
                cursor: 'pointer',
                fontSize: '0.8rem',
                fontWeight: 600,
              }}
            >
              Change Chapter
            </button>
            <button
              type="button"
              data-testid="clear-active-topic-btn"
              onClick={() => {
                setActiveTopicId(null);
                setActiveTopicTitle(null);
                setActiveSubjectName(null);
              }}
              style={{
                background: '#e0e7ff',
                border: 'none',
                borderRadius: '50%',
                width: '20px',
                height: '20px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#4338ca',
                cursor: 'pointer',
                fontSize: '0.75rem',
              }}
              title="Clear active topic"
            >
              ✕
            </button>
          </div>
        </div>
      )}

      {mainView === 'curriculum' ? (
        <CurriculumNavigator
          auth={{ token: authToken, csrfToken }}
          activeTopicId={activeTopicId}
          onBackToTutor={() => setMainView('tutor')}
          onSelectTopic={(topicId, chapterTitle, subjectName) => {
            setActiveTopicId(topicId);
            setActiveTopicTitle(chapterTitle);
            setActiveSubjectName(subjectName);
            setMainView('tutor');
            setRawTranscript(`Please explain ${chapterTitle} and give me a practice question.`);
            setCurrentStep('review');
          }}
        />
      ) : mainView === 'progress' ? (
        <StudentProgressDashboard
          auth={{ token: authToken, csrfToken }}
          onBackToTutor={() => setMainView('tutor')}
          onSelectTopicForPractice={(topicId, topicTitle) => {
            setActiveTopicId(topicId);
            setActiveTopicTitle(topicTitle);
            setMainView('tutor');
            setRawTranscript(`Please explain ${topicTitle} and give me a practice question.`);
            setCurrentStep('review');
          }}
          onStartAdaptiveQuiz={(topicId, topicTitle) => {
            setActiveTopicId(topicId);
            setActiveTopicTitle(topicTitle);
            setMainView('tutor');
            setRawTranscript(`Quiz me on ${topicTitle}.`);
            setCurrentStep('review');
          }}
        />
      ) : (
        <>
          {/* Pipeline Stepper Indicator */}
          <div className="stepper-bar" aria-label="Pipeline progress">
        <div
          className={`step-item ${currentStep === 'record' ? 'active' : ''} ${
            currentStep !== 'record' ? 'done' : ''
          }`}
        >
          <span className="step-num">1</span>
          <span className="step-label">Record Voice</span>
        </div>
        <div className="step-divider"></div>
        <div
          className={`step-item ${
            ['uploading', 'transcribing'].includes(currentStep) ? 'active' : ''
          } ${['review', 'agent_thinking', 'completed'].includes(currentStep) ? 'done' : ''}`}
        >
          <span className="step-num">2</span>
          <span className="step-label">Upload & STT</span>
        </div>
        <div className="step-divider"></div>
        <div
          className={`step-item ${currentStep === 'review' ? 'active' : ''} ${
            ['agent_thinking', 'completed'].includes(currentStep) ? 'done' : ''
          }`}
        >
          <span className="step-num">3</span>
          <span className="step-label">Correct Transcript</span>
        </div>
        <div className="step-divider"></div>
        <div
          className={`step-item ${currentStep === 'agent_thinking' ? 'active' : ''} ${
            currentStep === 'completed' ? 'done' : ''
          }`}
        >
          <span className="step-num">4</span>
          <span className="step-label">7-Agent Reasoning</span>
        </div>
        <div className="step-divider"></div>
        <div className={`step-item ${currentStep === 'completed' ? 'active done' : ''}`}>
          <span className="step-num">5</span>
          <span className="step-label">Read & Listen</span>
        </div>
      </div>

      {pipelineError && (
        <div className="alert-box alert-error" role="alert">
          <strong>Error:</strong> {pipelineError}
        </div>
      )}

      {recoveryCode && (
        <div
          className="alert-box alert-success"
          role="status"
          style={{ background: '#ecfdf5', border: '1px solid #a7f3d0', color: '#065f46' }}
        >
          <strong>🔐 Active Student Session:</strong> Recovery code <code>{recoveryCode}</code>{' '}
          (Save this single-use code to recover your account).
        </div>
      )}

      {/* Main Flow Stage Views */}
      <main className="pipeline-main-content">
        {/* Stage 1: Microphone Capture */}
        {currentStep === 'record' && (
          <div className="stage-card">
            <div className="stage-info">
              <h2>Step 1: Ask Your Question by Voice</h2>
              <p>
                Speak in Telugu, English, or mixed Tanglish. The system captures your voice with
                strict browser isolation.
              </p>
            </div>
            <AudioRecorder onRecordingComplete={handleRecordingComplete} />
          </div>
        )}

        {/* Stage 2: Uploading & Gnani STT Progress */}
        {['uploading', 'transcribing'].includes(currentStep) && (
          <div className="stage-card loading-card">
            <div className="spinner-lg"></div>
            <h3>
              {currentStep === 'uploading'
                ? '📤 Uploading audio to secure backend storage...'
                : '🧠 Transcribing speech with Gnani Prisma STT (indic-auto)...'}
            </h3>
            <p className="loading-subtext">
              Validating 5MB boundary and verifying audio magic bytes.
            </p>
          </div>
        )}

        {/* Stage 3: Transcript Review & Correction */}
        {currentStep === 'review' && (
          <div className="stage-card">
            <div className="stage-info">
              <h2>Step 3: Verify & Correct Spoken Transcript</h2>
              <p>
                Confirm what the AI heard. You can edit any Telugu word, formula, or phrase before
                sending it to the multi-agent system.
              </p>
            </div>

            {activeTopicTitle && (
              <div
                data-testid="topic-context-indicator"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  background: '#f0fdf4',
                  border: '1px solid #bbf7d0',
                  padding: '0.5rem 0.75rem',
                  borderRadius: '8px',
                  marginBottom: '1rem',
                  fontSize: '0.85rem',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                }}
              >
                <span style={{ color: '#166534', fontWeight: 600 }}>
                  📌 Grounded in chapter: <strong>{activeTopicTitle}</strong>
                </span>
                <button
                  type="button"
                  data-testid="detach-topic-btn"
                  onClick={() => {
                    setActiveTopicId(null);
                    setActiveTopicTitle(null);
                    setActiveSubjectName(null);
                  }}
                  style={{
                    background: 'none',
                    border: 'none',
                    color: '#dc2626',
                    cursor: 'pointer',
                    fontSize: '0.8rem',
                    fontWeight: 600,
                    textDecoration: 'underline',
                  }}
                >
                  Remove Topic Grounding
                </button>
              </div>
            )}

            <TranscriptReview
              initialTranscript={rawTranscript}
              isTranscribing={false}
              onSubmit={handleTranscriptSubmit}
              onReRecord={handleStartNewTurn}
              preferredLanguage={student.preferredLanguage}
            />
          </div>
        )}

        {/* Stage 4: LangGraph Multi-Agent Execution Progress */}
        {currentStep === 'agent_thinking' && (
          <div className="stage-card loading-card">
            <div className="spinner-lg"></div>
            <h3>🧑‍🏫 7-Agent LangGraph Pipeline Executing...</h3>
            <p className="loading-subtext">
              MasterOrchestrator routing query → Grounding in curriculum → Synthesizing speech with
              Gnani Timbre TTS...
            </p>
          </div>
        )}

        {/* Stage 5: Response (Text First, Then TTS Playback) */}
        {currentStep === 'completed' && tutorResponse && (
          <div className="stage-card">
            <div className="stage-info">
              <h2>Step 5: Tutor Explanation & Spoken Audio</h2>
              <p>
                Your answer is ready. Review the written explanation and listen to the natural spoken
                voice.
              </p>
            </div>

            <TutorResponseView response={tutorResponse} authToken={authToken} />

            <div className="pipeline-next-actions" style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
              <button
                className="btn btn-primary"
                onClick={handleStartNewTurn}
                data-testid="ask-followup-question-btn"
              >
                {activeTopicTitle ? `🎤 Continue with ${activeTopicTitle}` : '🎤 Ask Another Question'}
              </button>
              {activeTopicTitle && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  data-testid="ask-general-question-btn"
                  onClick={() => {
                    setActiveTopicId(null);
                    setActiveTopicTitle(null);
                    setActiveSubjectName(null);
                    handleStartNewTurn();
                  }}
                  style={{
                    background: '#f8fafc',
                    color: '#475569',
                    border: '1px solid #cbd5e1',
                    borderRadius: 'var(--radius-md)',
                    padding: '0.6rem 1.2rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  Ask Unrelated Question (Clear Chapter)
                </button>
              )}
            </div>
          </div>
        )}
      </main>

      {/* Voice Settings Footer */}
      <footer className="pipeline-footer">
        <label className="toggle-label">
          <input
            type="checkbox"
            checked={synthesizeSpeech}
            onChange={(e) => setSynthesizeSpeech(e.target.checked)}
          />
          <span>Enable real-time voice synthesis (Gnani Timbre TTS)</span>
        </label>
        <span className="security-notice">
          🔒 Voice isolation enabled • Audio retained for 7 days with automated cleanup
        </span>
      </footer>
        </>
      )}
    </div>
  );
};
