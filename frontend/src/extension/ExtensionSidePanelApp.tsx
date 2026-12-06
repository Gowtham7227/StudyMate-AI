import React, { useState, useEffect } from 'react';
import { TutorResponseView } from '../components/TutorResponseView';
import { AudioRecorder } from '../components/AudioRecorder';
import { TranscriptReview } from '../components/TranscriptReview';
import { TutorTurnResponse } from '../services/api';

import {
  registerStudent,
  loginStudent,
  logoutStudent,
  executeTutorTurn,
  uploadAudio,
  transcribeAudio,
  synthesizeSpeech,
  fetchAuthenticatedAudio,
  refreshSessionTokens,
  isTokenExpired,
  ApiError,
} from '../../../extension/services/api.js';

import {
  getAuthSession,
  clearAuthSession,
} from '../../../extension/services/storage.js';

export interface StudentProfileData {
  studentId: string;
  nickname: string;
  educationLevel: 'school' | 'intermediate';
  gradeOrYear: number;
  groupStream?: string;
}

export type AuthMode = 'login' | 'register';
export type InputMode = 'voice' | 'text';

const QUICK_PROMPTS = [
  {
    label: "Newton's 2nd Law",
    prompt: "Explain Newton's second law of motion with mathematical derivation $F = ma$ in Telugu and English.",
  },
  {
    label: "Photosynthesis Eq",
    prompt: "What is the balanced chemical equation for photosynthesis and explain light reactions.",
  },
  {
    label: "Quadratic Quiz",
    prompt: "Ask me a challenging Class 10 quadratic equation quiz question.",
  },
];

export const ExtensionSidePanelApp: React.FC = () => {
  // Auth state - volatile session only (chrome.storage.session)
  const [isInitializing, setIsInitializing] = useState<boolean>(true);
  const [isAuthenticated, setIsAuthenticated] = useState<boolean>(false);
  const [studentProfile, setStudentProfile] = useState<StudentProfileData | null>(null);
  const [recoveryCode, setRecoveryCode] = useState<string | null>(null);
  const [authMode, setAuthMode] = useState<AuthMode>('register');
  const [authError, setAuthError] = useState<string | null>(null);
  const [isSubmittingAuth, setIsSubmittingAuth] = useState<boolean>(false);

  // Registration Form
  const [regNickname, setRegNickname] = useState<string>('Ananya');
  const [regLevel, setRegLevel] = useState<'school' | 'intermediate'>('school');
  const [regGrade, setRegGrade] = useState<number>(10);
  const [regStream, setRegStream] = useState<'MPC' | 'BiPC'>('MPC');

  // Login Form
  const [loginStudentId, setLoginStudentId] = useState<string>('');
  const [loginRecoveryCode, setLoginRecoveryCode] = useState<string>('');

  // Educational Pipeline State
  const [inputMode, setInputMode] = useState<InputMode>('text');
  const [textQuery, setTextQuery] = useState<string>('');
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isTranscribing, setIsTranscribing] = useState<boolean>(false);
  const [isReviewingTranscript, setIsReviewingTranscript] = useState<boolean>(false);
  const [currentTranscript, setCurrentTranscript] = useState<string>('');
  const [activeAudioId, setActiveAudioId] = useState<string | null>(null);
  const [isThinking, setIsThinking] = useState<boolean>(false);
  const [tutorResponse, setTutorResponse] = useState<TutorTurnResponse | null>(null);
  const [pipelineError, setPipelineError] = useState<string | null>(null);
  const [synthesizeTts, setSynthesizeTts] = useState<boolean>(true);
  const [copiedCode, setCopiedCode] = useState<boolean>(false);

  // 1. Initial Auth Check from volatile chrome.storage.session
  useEffect(() => {
    let active = true;

    const checkSession = async () => {
      try {
        const session = await getAuthSession();
        if (!active) return;

        if (session.accessToken && !isTokenExpired(session.accessToken)) {
          setStudentProfile((session.studentProfile as StudentProfileData) || null);
          setIsAuthenticated(true);
        } else if (session.refreshToken) {
          try {
            await refreshSessionTokens();
            const refreshedSession = await getAuthSession();
            if (!active) return;
            setStudentProfile((refreshedSession.studentProfile as StudentProfileData) || null);
            setIsAuthenticated(true);
          } catch {
            if (!active) return;
            await clearAuthSession();
            setIsAuthenticated(false);
          }
        } else {
          setIsAuthenticated(false);
        }
      } catch {
        if (active) setIsAuthenticated(false);
      } finally {
        if (active) setIsInitializing(false);
      }
    };

    checkSession();
    return () => {
      active = false;
    };
  }, []);

  // 2. Registration Handler
  const handleRegister = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setIsSubmittingAuth(true);

    try {
      const payload: any = {
        nickname: regNickname.trim() || 'Student',
        education_level: regLevel,
        grade_or_year: Number(regGrade),
        preferred_language: 'te-IN',
        parent_acknowledged: true,
      };

      if (regLevel === 'intermediate') {
        payload.group_stream = regStream;
      }

      const res = await registerStudent(payload);
      setStudentProfile({
        studentId: res.studentId,
        nickname: res.nickname,
        educationLevel: res.educationLevel as any,
        gradeOrYear: res.gradeOrYear,
        groupStream: res.groupStream,
      });
      setRecoveryCode(res.recoveryCode || null);
      setIsAuthenticated(true);
    } catch (err: any) {
      setAuthError(err.detail || err.message || 'Registration failed. Please check backend connection.');
    } finally {
      setIsSubmittingAuth(false);
    }
  };

  // 3. Login Handler
  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setIsSubmittingAuth(true);

    try {
      const res = await loginStudent({
        studentId: loginStudentId.trim(),
        recoveryCode: loginRecoveryCode.trim(),
      });

      setStudentProfile({
        studentId: res.studentId,
        nickname: res.nickname,
        educationLevel: res.educationLevel as any,
        gradeOrYear: res.gradeOrYear,
        groupStream: res.groupStream,
      });
      setIsAuthenticated(true);
    } catch (err: any) {
      setAuthError(err.detail || err.message || 'Login failed. Verify your Student ID and Recovery Code.');
    } finally {
      setIsSubmittingAuth(false);
    }
  };

  // 4. Logout Handler
  const handleLogout = async () => {
    try {
      await logoutStudent();
    } catch {}
    setIsAuthenticated(false);
    setStudentProfile(null);
    setRecoveryCode(null);
    setTutorResponse(null);
    setCurrentTranscript('');
    setActiveAudioId(null);
    setIsReviewingTranscript(false);
  };

  // 5. Audio Recording Completion -> Upload & Transcribe
  const handleAudioRecorded = async (audioBlob: Blob, _mimeType: string) => {
    setPipelineError(null);
    setIsUploading(true);
    try {
      const uploadRes = await uploadAudio(audioBlob, 'student_voice_input.wav', false);
      setActiveAudioId(uploadRes.audio_id);
      setIsUploading(false);

      setIsTranscribing(true);
      const transcribeRes = await transcribeAudio(uploadRes.audio_id);
      setCurrentTranscript(transcribeRes.transcript || '');
      setIsTranscribing(false);
      setIsReviewingTranscript(true);
    } catch (err: any) {
      setIsUploading(false);
      setIsTranscribing(false);
      setPipelineError(err.detail || err.message || 'Audio upload or transcription failed.');
    }
  };

  // 6. Submit Turn to Multi-Agent Backend
  const handleExecuteTurn = async (messageText: string) => {
    if (!messageText.trim()) return;

    setIsThinking(true);
    setPipelineError(null);

    try {
      const turnReq: any = {
        user_message: messageText.trim(),
        synthesize_speech: synthesizeTts,
      };
      if (activeAudioId) {
        turnReq.audio_file_id = activeAudioId;
      }

      const response = await executeTutorTurn(turnReq);
      setTutorResponse(response);
      setIsReviewingTranscript(false);
      setTextQuery('');
      setActiveAudioId(null);
    } catch (err: any) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        await clearAuthSession();
        setIsAuthenticated(false);
        setAuthError('Your session has expired. Please sign in again.');
      } else {
        setPipelineError(err.detail || err.message || 'Tutor reasoning failed. Please retry.');
      }
    } finally {
      setIsThinking(false);
    }
  };

  const handleCopyRecoveryCode = () => {
    if (recoveryCode) {
      navigator.clipboard.writeText(recoveryCode);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 2500);
    }
  };

  if (isInitializing) {
    return (
      <div className="sidepanel-container loading-centered" data-testid="sidepanel-loading">
        <div className="spinner-lg"></div>
        <p className="loading-caption">Initializing secure extension session...</p>
      </div>
    );
  }

  return (
    <div className="sidepanel-container" data-testid="extension-sidepanel-root">
      {/* Side Panel Header */}
      <header className="sidepanel-header">
        <div className="header-brand">
          <span className="brand-icon">🎓</span>
          <div>
            <h1 className="brand-title">AI Student Tutor</h1>
            <span className="brand-subtitle">Chrome Side Panel</span>
          </div>
        </div>

        {isAuthenticated && studentProfile && (
          <div className="student-header-chip" data-testid="student-header-chip">
            <span className="student-avatar">👤</span>
            <div className="student-meta">
              <span className="student-name">{studentProfile.nickname}</span>
              <span className="student-class">
                {studentProfile.educationLevel === 'intermediate'
                  ? `Inter Year ${studentProfile.gradeOrYear} (${studentProfile.groupStream || 'MPC'})`
                  : `Class ${studentProfile.gradeOrYear}`}
              </span>
            </div>
            <button
              type="button"
              className="logout-mini-btn"
              onClick={handleLogout}
              title="Sign Out"
              data-testid="logout-button"
            >
              🚪
            </button>
          </div>
        )}
      </header>

      {/* Main Body */}
      {!isAuthenticated ? (
        /* Authentication Screen: Register / Login */
        <div className="auth-card" data-testid="auth-card">
          <div className="auth-tab-bar">
            <button
              type="button"
              className={`auth-tab ${authMode === 'register' ? 'active' : ''}`}
              onClick={() => {
                setAuthMode('register');
                setAuthError(null);
              }}
              data-testid="tab-register"
            >
              New Student Onboarding
            </button>
            <button
              type="button"
              className={`auth-tab ${authMode === 'login' ? 'active' : ''}`}
              onClick={() => {
                setAuthMode('login');
                setAuthError(null);
              }}
              data-testid="tab-login"
            >
              Sign In with Recovery Code
            </button>
          </div>

          {authError && (
            <div className="alert-error" role="alert" data-testid="auth-error-alert">
              ⚠️ {authError}
            </div>
          )}

          {authMode === 'register' ? (
            <form onSubmit={handleRegister} className="auth-form" data-testid="register-form">
              <div className="form-group">
                <label htmlFor="reg-nickname">Student Nickname</label>
                <input
                  id="reg-nickname"
                  type="text"
                  className="form-input"
                  value={regNickname}
                  onChange={(e) => setRegNickname(e.target.value)}
                  placeholder="e.g. Ananya, Rahul"
                  required
                  data-testid="input-nickname"
                />
              </div>

              <div className="form-row">
                <div className="form-group flex-1">
                  <label htmlFor="reg-level">Education Level</label>
                  <select
                    id="reg-level"
                    className="form-select"
                    value={regLevel}
                    onChange={(e) => {
                      const lvl = e.target.value as 'school' | 'intermediate';
                      setRegLevel(lvl);
                      setRegGrade(lvl === 'school' ? 10 : 1);
                    }}
                    data-testid="select-level"
                  >
                    <option value="school">School (Classes 1-10)</option>
                    <option value="intermediate">Intermediate (Classes 11-12)</option>
                  </select>
                </div>

                <div className="form-group flex-1">
                  <label htmlFor="reg-grade">
                    {regLevel === 'school' ? 'Class / Grade' : 'Intermediate Year'}
                  </label>
                  <select
                    id="reg-grade"
                    className="form-select"
                    value={regGrade}
                    onChange={(e) => setRegGrade(Number(e.target.value))}
                    data-testid="select-grade"
                  >
                    {regLevel === 'school' ? (
                      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((g) => (
                        <option key={g} value={g}>
                          Class {g}
                        </option>
                      ))
                    ) : (
                      <>
                        <option value={1}>1st Year (Class 11)</option>
                        <option value={2}>2nd Year (Class 12)</option>
                      </>
                    )}
                  </select>
                </div>
              </div>

              {regLevel === 'intermediate' && (
                <div className="form-group">
                  <label htmlFor="reg-stream">Stream / Subject Group</label>
                  <select
                    id="reg-stream"
                    className="form-select"
                    value={regStream}
                    onChange={(e) => setRegStream(e.target.value as any)}
                    data-testid="select-stream"
                  >
                    <option value="MPC">MPC (Mathematics, Physics, Chemistry)</option>
                    <option value="BiPC">BiPC (Biology, Physics, Chemistry)</option>
                  </select>
                </div>
              )}

              <p className="auth-hint">
                🔒 Tokens are stored volatile in memory only (<code>chrome.storage.session</code>). No cookies or persistent disk tokens are used.
              </p>

              <button
                type="submit"
                className="btn-primary full-width"
                disabled={isSubmittingAuth}
                data-testid="btn-submit-register"
              >
                {isSubmittingAuth ? 'Creating Session...' : 'Start Learning with AI Tutor 🚀'}
              </button>
            </form>
          ) : (
            <form onSubmit={handleLogin} className="auth-form" data-testid="login-form">
              <div className="form-group">
                <label htmlFor="login-id">Student ID</label>
                <input
                  id="login-id"
                  type="text"
                  className="form-input"
                  value={loginStudentId}
                  onChange={(e) => setLoginStudentId(e.target.value)}
                  placeholder="e.g. std_3f92a10b"
                  required
                  data-testid="input-student-id"
                />
              </div>

              <div className="form-group">
                <label htmlFor="login-code">Recovery Code</label>
                <input
                  id="login-code"
                  type="text"
                  className="form-input font-mono"
                  value={loginRecoveryCode}
                  onChange={(e) => setLoginRecoveryCode(e.target.value)}
                  placeholder="e.g. brave-lion-4821 or 8-char code"
                  required
                  data-testid="input-recovery-code"
                />
              </div>

              <button
                type="submit"
                className="btn-primary full-width"
                disabled={isSubmittingAuth}
                data-testid="btn-submit-login"
              >
                {isSubmittingAuth ? 'Signing In...' : 'Sign In 🔑'}
              </button>
            </form>
          )}
        </div>
      ) : (
        /* Authenticated Tutor Workspace */
        <main className="sidepanel-main" data-testid="tutor-workspace">
          {/* Recovery Code Banner (if newly registered) */}
          {recoveryCode && (
            <div className="recovery-notice-banner" data-testid="recovery-code-banner">
              <div className="notice-icon">🔐</div>
              <div className="notice-content">
                <strong>Save Your Single-Use Recovery Code:</strong>
                <div className="code-display-row">
                  <code className="recovery-code-val">{recoveryCode}</code>
                  <button
                    type="button"
                    className="copy-code-btn"
                    onClick={handleCopyRecoveryCode}
                    data-testid="btn-copy-recovery-code"
                  >
                    {copiedCode ? '✓ Copied' : 'Copy'}
                  </button>
                </div>
                <small>Use this to sign back in on any browser session.</small>
              </div>
            </div>
          )}

          {/* Pipeline Error Banner */}
          {pipelineError && (
            <div className="alert-error" role="alert" data-testid="pipeline-error-alert">
              ⚠️ {pipelineError}
            </div>
          )}

          {/* Interactive Question Input Box */}
          <section className="input-card" data-testid="question-input-card">
            <div className="input-mode-selector">
              <button
                type="button"
                className={`mode-btn ${inputMode === 'text' ? 'active' : ''}`}
                onClick={() => setInputMode('text')}
                data-testid="mode-text-btn"
              >
                ✏️ Text Question
              </button>
              <button
                type="button"
                className={`mode-btn ${inputMode === 'voice' ? 'active' : ''}`}
                onClick={() => setInputMode('voice')}
                data-testid="mode-voice-btn"
              >
                🎙️ Voice Input (Gnani STT)
              </button>
            </div>

            {inputMode === 'voice' ? (
              <div className="voice-input-container" data-testid="voice-input-container">
                <AudioRecorder
                  onRecordingComplete={handleAudioRecorded}
                  disabled={isUploading || isTranscribing || isThinking}
                />

                {isUploading && (
                  <div className="processing-status" data-testid="status-uploading">
                    <div className="spinner-sm"></div>
                    <span>Uploading audio recording...</span>
                  </div>
                )}

                {isTranscribing && (
                  <div className="processing-status" data-testid="status-transcribing">
                    <div className="spinner-sm"></div>
                    <span>Transcribing with Gnani Prisma STT (Telugu/English)...</span>
                  </div>
                )}

                {isReviewingTranscript && (
                  <div className="transcript-box" data-testid="transcript-review-section">
                    <TranscriptReview
                      initialTranscript={currentTranscript}
                      isTranscribing={isTranscribing}
                      onSubmit={(edited) => handleExecuteTurn(edited)}
                      onReRecord={() => {
                        setIsReviewingTranscript(false);
                        setCurrentTranscript('');
                      }}
                      preferredLanguage="te-IN"
                      disabled={isThinking}
                    />
                  </div>
                )}
              </div>
            ) : (
              <div className="text-input-container" data-testid="text-input-container">
                <textarea
                  className="text-query-area"
                  rows={3}
                  value={textQuery}
                  onChange={(e) => setTextQuery(e.target.value)}
                  placeholder="Ask a question in Telugu, English or Tanglish (e.g., 'Explain Newton's 2nd Law with formulas')..."
                  disabled={isThinking}
                  data-testid="text-query-input"
                />

                <div className="quick-prompts-bar">
                  <span className="quick-title">Curriculum Examples:</span>
                  <div className="prompt-chips">
                    {QUICK_PROMPTS.map((p, idx) => (
                      <button
                        key={idx}
                        type="button"
                        className="prompt-chip"
                        onClick={() => setTextQuery(p.prompt)}
                        disabled={isThinking}
                        data-testid={`prompt-chip-${idx}`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="action-row">
                  <label className="checkbox-toggle">
                    <input
                      type="checkbox"
                      checked={synthesizeTts}
                      onChange={(e) => setSynthesizeTts(e.target.checked)}
                      data-testid="toggle-tts"
                    />
                    <span>🔊 Speak answer with Gnani Timbre TTS</span>
                  </label>

                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => handleExecuteTurn(textQuery)}
                    disabled={isThinking || !textQuery.trim()}
                    data-testid="btn-ask-tutor"
                  >
                    {isThinking ? 'Reasoning with Agents...' : 'Ask AI Tutor 🚀'}
                  </button>
                </div>
              </div>
            )}
          </section>

          {/* Thinking State */}
          {isThinking && (
            <div className="agent-thinking-card" data-testid="agent-thinking-state">
              <div className="spinner-md"></div>
              <div className="thinking-meta">
                <h4>Multi-Agent System at Work...</h4>
                <p>Orchestrator, TeachingAgent, and QuizAgent are formulating your personalized lesson.</p>
              </div>
            </div>
          )}

          {/* Multi-Agent Tutor Response View */}
          {tutorResponse && (
            <section className="response-container" data-testid="tutor-response-container">
              <TutorResponseView
                response={tutorResponse}
                fetchAudioBlob={fetchAuthenticatedAudio}
                onSynthesizeSpeech={synthesizeSpeech}
                isSynthesizingTTS={false}
              />
            </section>
          )}
        </main>
      )}
    </div>
  );
};

export default ExtensionSidePanelApp;
