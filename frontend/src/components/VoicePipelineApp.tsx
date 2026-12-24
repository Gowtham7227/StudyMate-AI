import React, { useState, useEffect, useRef } from 'react';
import { AudioRecorder } from './AudioRecorder';
import { TranscriptReview } from './TranscriptReview';
import { TutorResponseView } from './TutorResponseView';
import { StudentProgressDashboard } from './StudentProgressDashboard';
import { CurriculumNavigator } from './CurriculumNavigator';
import { StreamingVoiceSession } from './StreamingVoiceSession';
import { ValidationOperationsPanel } from './ValidationOperationsPanel';
import {
  CompanionConversationMessage,
  ContextualLearningBar,
  ProactiveTutorHero,
} from './AgentCompanionStage';
import {
  uploadAudio,
  transcribeAudio,
  executeTutorTurn,
  getTutorCompanionBrief,
  confirmLearningGoal,
  startLearningTask,
  snoozeLearningTask,
  dismissLearningTask,
  updateTutorPreferences,
  getMyCurriculumProfile,
  registerStudent,
  logoutStudent,
  refreshTokens,
  isTokenExpired,
  clearStoredAuth,
  onAuthChange,
  CompanionBriefResponse,
  CompanionSuggestedAction,
  ProactiveLearningTask,
  StudentCurriculumProfileResponse,
  UpdateProactivePreferencesRequest,
  StudentAuthContext,
  TutorTurnRequest,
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
  const [mainView, setMainView] = useState<'tutor' | 'curriculum' | 'progress' | 'validation'>('tutor');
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
  const [sessionId, setSessionId] = useState<string>('');
  const [conversationLog, setConversationLog] = useState<CompanionConversationMessage[]>([]);
  const [companionBrief, setCompanionBrief] = useState<CompanionBriefResponse | null>(null);
  const [composerText, setComposerText] = useState<string>('');
  const [attachedImage, setAttachedImage] = useState<{
    base64: string;
    mimeType: string;
    name: string;
    previewUrl: string;
  } | null>(null);
  const [liveVoiceMode, setLiveVoiceMode] = useState<boolean>(false);
  const [confirmingGoal, setConfirmingGoal] = useState<boolean>(false);
  const [busyTaskId, setBusyTaskId] = useState<string | null>(null);
  const [savingPrefs, setSavingPrefs] = useState<boolean>(false);
  const [curriculumProfile, setCurriculumProfile] = useState<StudentCurriculumProfileResponse | null>(null);
  const [isTeluguUi, setIsTeluguUi] = useState<boolean>(() =>
    Boolean(student.preferredLanguage && student.preferredLanguage.toLowerCase().startsWith('te'))
  );
  const imageInputRef = useRef<HTMLInputElement | null>(null);

  const isDemoProfile = student.id === 'std_demo_student';
  const isAuthenticated = Boolean(authToken && !isTokenExpired(authToken) && !isDemoProfile);

  // Load proactive companion brief once authenticated session opens
  useEffect(() => {
    if (!isAuthenticated || !authToken) {
      setCompanionBrief(null);
      setCurriculumProfile(null);
      return;
    }
    let cancelled = false;
    getTutorCompanionBrief({ token: authToken, csrfToken }, activeTopicId || undefined)
      .then((brief) => {
        if (!cancelled) {
          setCompanionBrief(brief);
          if (brief.recent_session?.session_id && !sessionId) {
            setSessionId(brief.recent_session.session_id);
          }
        }
      })
      .catch(() => {
        // Non-blocking: companion greeting falls back cleanly without fake metrics
      });
    getMyCurriculumProfile({ token: authToken, csrfToken })
      .then((prof) => {
        if (!cancelled) setCurriculumProfile(prof);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isAuthenticated, authToken, csrfToken, activeTopicId]);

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

  // Core unified turn submission (shared by voice transcript, direct text, image Q&A, proactive chips, and quick quiz reply)
  const submitTurnToTutor = async (
    finalText: string,
    opts?: {
      topicIdOverride?: string | null;
      preserveAudioId?: boolean;
      returnToStepOnError?: PipelineStep;
    }
  ) => {
    setPipelineError(null);
    setCurrentStep('agent_thinking');
    const effTopicId =
      opts && opts.topicIdOverride !== undefined ? opts.topicIdOverride : activeTopicId;
    const imgSnapshot = attachedImage;

    try {
      const activeAuth = await ensureAuthenticated();
      const payload: TutorTurnRequest = {
        user_message: finalText,
        active_topic_id: effTopicId || undefined,
        audio_file_id:
          opts?.preserveAudioId === false ? undefined : activeAudioId || undefined,
        synthesize_speech: synthesizeSpeech,
        ...(sessionId ? { session_id: sessionId } : {}),
        ...(imgSnapshot
          ? { image_base64: imgSnapshot.base64, image_mime_type: imgSnapshot.mimeType }
          : {}),
      };

      const response = await executeTutorTurn(payload, activeAuth);

      setTutorResponse(response);
      if (response.session_id) {
        setSessionId(response.session_id);
      }
      if (response.active_topic_id && response.active_topic_name) {
        setActiveTopicId(response.active_topic_id);
        setActiveTopicTitle(response.active_topic_name);
      }
      setConversationLog((prev) => [
        ...prev.slice(-8),
        {
          id: `u_${Date.now()}`,
          role: 'student',
          text: finalText,
          hasImage: Boolean(imgSnapshot),
        },
        {
          id: response.turn_id || `t_${Date.now()}`,
          role: 'tutor',
          text: response.response_text,
          topicName: response.active_topic_name || activeTopicTitle,
          uiMode: response.companion_context?.ui_mode,
        },
      ]);
      setAttachedImage(null);
      setComposerText('');
      setActiveAudioId(null);
      setCurrentStep('completed');

      if (response.companion_context?.active_goal && isAuthenticated && authToken) {
        getTutorCompanionBrief({ token: authToken, csrfToken }, effTopicId || undefined)
          .then((brief) => setCompanionBrief(brief))
          .catch(() => {});
      }
    } catch (err: any) {
      setPipelineError(err.message || 'Tutor agent turn execution failed.');
      setCurrentStep(opts?.returnToStepOnError || 'record');
    }
  };

  // Step 3 -> 4: Submit Corrected Transcript -> LangGraph Tutor Turn
  const handleTranscriptSubmit = async (finalText: string) => {
    await submitTurnToTutor(finalText, {
      preserveAudioId: true,
      returnToStepOnError: 'review',
    });
  };

  const handleImageFileSelected = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const allowed = ['image/jpeg', 'image/png', 'image/webp'];
    if (!allowed.includes(file.type)) {
      setPipelineError('Please select a PNG, JPEG, or WebP textbook or notebook photo.');
      e.target.value = '';
      return;
    }
    if (file.size > 4 * 1024 * 1024) {
      setPipelineError('Selected image exceeds 4MB limit. Please choose a smaller photo.');
      e.target.value = '';
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const base64Part = result.includes(',') ? result.split(',')[1] : result;
      if (base64Part) {
        setPipelineError(null);
        setAttachedImage({
          base64: base64Part,
          mimeType: file.type,
          name: file.name,
          previewUrl: result,
        });
      }
    };
    reader.readAsDataURL(file);
  };

  const handleComposerSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const text =
      composerText.trim() ||
      (attachedImage
        ? isTeluguUi
          ? 'ఈ ఫోటోలోని సమస్యను దశలవారీగా వివరించండి.'
          : 'Please read and explain this textbook/notebook image step by step.'
        : '');
    if (!text) return;
    await submitTurnToTutor(text, {
      preserveAudioId: false,
      returnToStepOnError: 'record',
    });
  };

  const handleSelectSuggestion = async (action: CompanionSuggestedAction) => {
    if (action.topic_id && !activeTopicId) {
      setActiveTopicId(action.topic_id);
    }
    await submitTurnToTutor(action.prompt, {
      topicIdOverride: action.topic_id || activeTopicId,
      preserveAudioId: false,
      returnToStepOnError: 'record',
    });
  };

  const handleConfirmGoal = async (planId: string) => {
    if (confirmingGoal || !isAuthenticated) return;
    setConfirmingGoal(true);
    setPipelineError(null);
    try {
      const res = await confirmLearningGoal(planId, { token: authToken, csrfToken });
      setCompanionBrief((prev) =>
        prev
          ? {
              ...prev,
              active_goal: res.active_goal,
            }
          : prev
      );
    } catch (err: any) {
      setPipelineError(err.message || 'Unable to confirm learning goal.');
    } finally {
      setConfirmingGoal(false);
    }
  };

  const handleStartTask = async (task: ProactiveLearningTask) => {
    if (busyTaskId || !isAuthenticated) return;
    setBusyTaskId(task.task_id);
    setPipelineError(null);
    try {
      const res = await startLearningTask(task.task_id, { token: authToken, csrfToken });
      if (res.topic_id && !activeTopicId) {
        setActiveTopicId(res.topic_id);
      }
      await submitTurnToTutor(res.suggested_prompt, {
        topicIdOverride: res.topic_id || activeTopicId,
        preserveAudioId: false,
        returnToStepOnError: 'record',
      });
    } catch (err: any) {
      setPipelineError(err.message || 'Unable to start learning task.');
    } finally {
      setBusyTaskId(null);
    }
  };

  const handleSnoozeTask = async (taskId: string, minutes = 60) => {
    if (busyTaskId || !isAuthenticated) return;
    setBusyTaskId(taskId);
    setPipelineError(null);
    try {
      await snoozeLearningTask(taskId, minutes, { token: authToken, csrfToken });
      setCompanionBrief((prev) =>
        prev
          ? {
              ...prev,
              proactive_tasks: (prev.proactive_tasks || []).filter((t) => t.task_id !== taskId),
            }
          : prev
      );
    } catch (err: any) {
      setPipelineError(err.message || 'Unable to snooze learning task.');
    } finally {
      setBusyTaskId(null);
    }
  };

  const handleUpdateProactivePreferences = async (updates: UpdateProactivePreferencesRequest) => {
    if (savingPrefs || !isAuthenticated) return;
    setSavingPrefs(true);
    setPipelineError(null);
    try {
      const updated = await updateTutorPreferences(updates, { token: authToken, csrfToken });
      const refreshed = await getTutorCompanionBrief(
        { token: authToken, csrfToken },
        activeTopicId || undefined
      );
      setCompanionBrief({
        ...refreshed,
        proactive_preferences: updated,
      });
    } catch (err: any) {
      setPipelineError(err.message || 'Unable to save companion guidance preferences.');
    } finally {
      setSavingPrefs(false);
    }
  };

  const handleDismissTask = async (taskId: string) => {
    if (busyTaskId || !isAuthenticated) return;
    setBusyTaskId(taskId);
    setPipelineError(null);
    try {
      await dismissLearningTask(taskId, { token: authToken, csrfToken });
      setCompanionBrief((prev) =>
        prev
          ? {
              ...prev,
              proactive_tasks: (prev.proactive_tasks || []).filter((t) => t.task_id !== taskId),
            }
          : prev
      );
    } catch (err: any) {
      setPipelineError(err.message || 'Unable to dismiss learning task.');
    } finally {
      setBusyTaskId(null);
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
      {/* Top Navigation & Persistent AI Companion Presence */}
      <header className="pipeline-header">
        <div className="brand-badge">
          <span className="logo-sparkle" aria-hidden="true">✨</span>
          <div>
            <h1 className="header-title">StudyMate AI</h1>
            <p className="header-sub">
              {isTeluguUi
                ? 'వ్యక్తిగత 7-ఏజెంట్ AI గురువు (మాటలు • పాఠ్యం • ఫోటో)'
                : 'Autonomous 7-Agent Personal Tutor (Voice • Chat • Textbook Photo)'}
            </p>
          </div>
        </div>

        <div className="header-right-cluster">
          <div className="spd-lang-switch" role="group" aria-label="Tutor language toggle">
            <button
              type="button"
              data-testid="companion-lang-en"
              className={`spd-lang-btn ${!isTeluguUi ? 'active' : ''}`}
              onClick={() => setIsTeluguUi(false)}
            >
              EN
            </button>
            <button
              type="button"
              data-testid="companion-lang-te"
              className={`spd-lang-btn ${isTeluguUi ? 'active' : ''}`}
              onClick={() => setIsTeluguUi(true)}
            >
              తెలుగు
            </button>
          </div>

          <div className="student-profile-badge">
            <span className="profile-avatar">{isDemoProfile ? '👤' : '🎓'}</span>
            <div className="profile-details">
              <span className="profile-name">
                {student.nickname}
                {isDemoProfile && <span className="profile-tag-demo"> (Demo Profile)</span>}
              </span>
              <span className="profile-level" data-testid="header-curriculum-label">
                {curriculumProfile
                  ? `${curriculumProfile.board_name} • ${curriculumProfile.pathway_label}${
                      curriculumProfile.stream_code ? ` (${curriculumProfile.stream_code})` : ''
                    }`
                  : student.educationLevel === 'school'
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
        </div>
      </header>

      {/* Minimal Navigation: AI Tutor Companion | Syllabus | Progress & Mastery */}
      <nav className="companion-nav-bar" aria-label="Workspace switcher">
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
          {isTeluguUi ? '🎙️ AI గురువు' : '🎙️ AI Tutor'}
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
          {isTeluguUi ? '📚 సిలబస్' : '📚 Syllabus Topics'}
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
          {isTeluguUi ? '📊 ప్రగతి & నైపుణ్యం' : '📊 Progress & Mastery'}
        </button>
        <button
          type="button"
          data-testid="tab-validation-ops"
          onClick={() => setMainView('validation')}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            padding: '0.5rem 0.9rem',
            borderRadius: 'var(--radius-md)',
            border: 'none',
            background: mainView === 'validation' ? 'var(--primary)' : 'transparent',
            color: mainView === 'validation' ? '#ffffff' : 'var(--text-muted)',
            fontWeight: 700,
            cursor: 'pointer',
            fontSize: '0.85rem',
          }}
        >
          {isTeluguUi ? '🧪 ధృవీకరణ ఆప్స్' : '🧪 Validation Ops'}
        </button>
      </nav>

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
          onProfileUpdated={(prof) => setCurriculumProfile(prof)}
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
      ) : mainView === 'validation' ? (
        <ValidationOperationsPanel
          auth={{ token: authToken, csrfToken }}
          isAuthenticated={isAuthenticated}
          isTeluguUi={isTeluguUi}
          onBackToTutor={() => setMainView('tutor')}
        />
      ) : (
        <div className="companion-shell" data-testid="agent-companion-workspace">
          {/* Proactive AI Tutor Presence Banner */}
          <ProactiveTutorHero
            studentName={student.nickname}
            isTeluguUi={isTeluguUi}
            brief={companionBrief}
            isAuthenticated={isAuthenticated}
            activeTopicTitle={activeTopicTitle}
            onSelectSuggestion={handleSelectSuggestion}
            onConfirmGoal={handleConfirmGoal}
            isConfirmingGoal={confirmingGoal}
            onStartTask={handleStartTask}
            onSnoozeTask={handleSnoozeTask}
            onDismissTask={handleDismissTask}
            onUpdatePreferences={handleUpdateProactivePreferences}
            isSavingPrefs={savingPrefs}
            busyTaskId={busyTaskId}
          />

          {/* Previous Conversational History Stream (never duplicates active turn's tutor canvas) */}
          {(() => {
            const visibleHistory =
              currentStep === 'completed' && tutorResponse
                ? conversationLog.slice(-5, -1)
                : conversationLog.slice(-4);
            if (visibleHistory.length === 0) return null;
            return (
              <div className="companion-thread" data-testid="companion-conversation-thread">
                {visibleHistory.map((msg) => (
                  <div
                    key={msg.id}
                    className={`companion-bubble ${msg.role === 'student' ? 'bubble-student' : 'bubble-tutor'}`}
                  >
                    <div className="bubble-role-tag">
                      {msg.role === 'student'
                        ? isTeluguUi
                          ? '🧑‍🎓 మీరు'
                          : '🧑‍🎓 You'
                        : isTeluguUi
                        ? '🧑‍🏫 AI గురువు'
                        : '🧑‍🏫 AI Tutor'}
                      {msg.hasImage && <span className="bubble-img-tag"> • 📷 Photo</span>}
                    </div>
                    <div className="bubble-text">
                      {msg.text.length > 220 ? `${msg.text.slice(0, 217)}...` : msg.text}
                    </div>
                  </div>
                ))}
              </div>
            );
          })()}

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

          {/* Optional Live Hands-Free Duplex Voice Toggle (when authenticated) */}
          {isAuthenticated && (
            <div className="companion-voice-mode-row">
              <button
                type="button"
                className={`companion-mode-toggle ${liveVoiceMode ? 'active' : ''}`}
                data-testid="toggle-live-voice-btn"
                onClick={() => setLiveVoiceMode((prev) => !prev)}
              >
                {liveVoiceMode
                  ? isTeluguUi
                    ? '💬 చాట్ & వాయిస్ టర్న్ మోడ్‌కు మారండి'
                    : '💬 Switch to Turn Voice & Chat'
                  : isTeluguUi
                  ? '🎧 లైవ్ హ్యాండ్స్-ఫ్రీ వాయిస్ సెషన్'
                  : '🎧 Switch to Live Hands-Free Voice'}
              </button>
            </div>
          )}

          {liveVoiceMode && isAuthenticated ? (
            <StreamingVoiceSession
              token={authToken}
              initialSessionId={sessionId || undefined}
              isTeluguUi={isTeluguUi}
              languageCode={student.preferredLanguage || 'indic-auto'}
              onSwitchToText={() => setLiveVoiceMode(false)}
              onTurnComplete={(resp, meta) => {
                if (meta?.sessionId && !sessionId) {
                  setSessionId(meta.sessionId);
                }
                setConversationLog((prev) => {
                  const additions: CompanionConversationMessage[] = [];
                  if (meta?.finalTranscript && meta.finalTranscript.trim()) {
                    additions.push({
                      id: `live_u_${Date.now()}`,
                      role: 'student',
                      text: meta.finalTranscript.trim(),
                    });
                  }
                  additions.push({
                    id: `live_${Date.now() + 1}`,
                    role: 'tutor',
                    text: resp.responseText,
                  });
                  return [...prev, ...additions].slice(-9);
                });
              }}
            />
          ) : (
            <main className="pipeline-main-content">
              <input
                ref={imageInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                capture="environment"
                data-testid="image-upload-input"
                onChange={handleImageFileSelected}
                style={{ display: 'none' }}
              />
              {/* Stage 1: Voice-First + Unified Text & Textbook Camera Capture */}
              {currentStep === 'record' && (
                <div className="stage-card">
                  <div className="stage-info">
                    <h2>Step 1: Ask Your Question by Voice</h2>
                    <p>
                      {isTeluguUi
                        ? 'తెలుగు, ఇంగ్లీష్ లేదా తంగ్లీష్‌లో మాట్లాడండి — లేదా టైప్ చేసి / పాఠ్యపుస్తకం ఫోటో పంపండి.'
                        : 'Speak naturally in Telugu or English—or type a question or snap a textbook photo below.'}
                    </p>
                  </div>

                  <AudioRecorder onRecordingComplete={handleRecordingComplete} />

                  {/* Unified Multimodal Composer: Text + Textbook/Camera Photo */}
                  <form
                    onSubmit={handleComposerSubmit}
                    className="companion-composer"
                    data-testid="multimodal-composer-form"
                  >
                    {attachedImage && (
                      <div className="companion-photo-chip" data-testid="attached-image-preview">
                        <img
                          src={attachedImage.previewUrl}
                          alt="Attached study material preview"
                          data-testid="attached-image-thumbnail"
                          style={{ width: '40px', height: '40px', objectFit: 'cover', borderRadius: '6px' }}
                        />
                        <span>📷 {attachedImage.name}</span>
                        <button
                          type="button"
                          onClick={() => {
                            setAttachedImage(null);
                            if (imageInputRef.current) imageInputRef.current.value = '';
                          }}
                          aria-label="Remove attached image"
                        >
                          ✕
                        </button>
                      </div>
                    )}
                    <div className="companion-composer-row">
                      <button
                        type="button"
                        className="btn-photo-attach"
                        data-testid="attach-photo-btn"
                        onClick={() => imageInputRef.current?.click()}
                        title="Snap or upload textbook/homework photo"
                      >
                        📷 {isTeluguUi ? 'ఫోటో' : 'Photo'}
                      </button>
                      <input
                        type="text"
                        className="companion-text-input"
                        data-testid="companion-text-input"
                        value={composerText}
                        onChange={(e) => setComposerText(e.target.value)}
                        placeholder={
                          isTeluguUi
                            ? 'మీ సందేహం టైప్ చేయండి (ఉదా: వర్గ సమీకరణం వివరించండి)...'
                            : 'Ask anything, solve a doubt, or explain a textbook problem...'
                        }
                      />
                      <button
                        type="submit"
                        className="btn btn-primary"
                        data-testid="companion-text-send-btn"
                        disabled={!composerText.trim() && !attachedImage}
                      >
                        {isTeluguUi ? 'అడగండి' : 'Ask Tutor'}
                      </button>
                    </div>
                  </form>
                </div>
              )}

              {/* Stage 2: Uploading & Gnani STT Progress */}
              {['uploading', 'transcribing'].includes(currentStep) && (
                <div className="stage-card loading-card">
                  <div className="spinner-lg"></div>
                  <h3>
                    {currentStep === 'uploading'
                      ? '📤 Listening & preparing your audio...'
                      : '🧠 Understanding speech (Gnani Prisma STT)...'}
                  </h3>
                  <p className="loading-subtext">
                    Validating audio quality and preparing your tutor turn.
                  </p>
                </div>
              )}

              {/* Stage 3: Transcript Review & Correction */}
              {currentStep === 'review' && (
                <div className="stage-card">
                  <div className="stage-info">
                    <h2>Step 3: Verify & Correct Spoken Transcript</h2>
                    <p>
                      Confirm what the AI heard. You can edit any Telugu word, formula, or phrase
                      before sending it to the tutor.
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

                  {attachedImage && (
                    <div className="companion-photo-chip" data-testid="review-attached-image-preview" style={{ marginBottom: '0.75rem' }}>
                      <img
                        src={attachedImage.previewUrl}
                        alt="Attached study material preview"
                        style={{ width: '40px', height: '40px', objectFit: 'cover', borderRadius: '6px' }}
                      />
                      <span>📷 {attachedImage.name}</span>
                      <button
                        type="button"
                        onClick={() => {
                          setAttachedImage(null);
                          if (imageInputRef.current) imageInputRef.current.value = '';
                        }}
                        aria-label="Remove attached image"
                      >
                        ✕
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

              {/* Stage 4: Autonomous Multi-Agent Thinking */}
              {currentStep === 'agent_thinking' && (
                <div className="stage-card loading-card">
                  <div className="spinner-lg"></div>
                  <h3>
                    {attachedImage
                      ? isTeluguUi
                        ? '🧑‍🏫 మీ ఫోటో మరియు ప్రశ్నను పరిశీలిస్తున్నాను...'
                        : '🧑‍🏫 Analyzing your photo and preparing a step-by-step response...'
                      : '🧑‍🏫 Your AI Tutor is thinking & preparing a response...'}
                  </h3>
                  <p className="loading-subtext">
                    Coordinating curriculum grounding, personalized difficulty, and spoken narration...
                  </p>
                </div>
              )}

              {/* Stage 5: Contextual Learning Canvas */}
              {currentStep === 'completed' && tutorResponse && (
                <div className="stage-card">
                  <div className="stage-info">
                    <h2>Step 5: Tutor Explanation & Spoken Audio</h2>
                    <p>
                      {isTeluguUi
                        ? 'వ్రాతపూర్వక వివరణ, సూత్రాలు మరియు వాయిస్ వివరణ క్రింద అందుబాటులో ఉన్నాయి.'
                        : 'Contextual visual explanation, practice interaction, and natural voice guidance.'}
                    </p>
                  </div>

                  <TutorResponseView response={tutorResponse} authToken={authToken} />

                  <ContextualLearningBar
                    response={tutorResponse}
                    isTeluguUi={isTeluguUi}
                    onQuickAnswer={(answer) =>
                      submitTurnToTutor(answer, {
                        preserveAudioId: false,
                        returnToStepOnError: 'completed',
                      })
                    }
                    onSelectFollowupAction={handleSelectSuggestion}
                  />

                  <div
                    className="pipeline-next-actions"
                    style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginTop: '0.9rem' }}
                  >
                    <button
                      type="button"
                      className="btn-photo-attach"
                      data-testid="followup-attach-photo-btn"
                      onClick={() => {
                        setCurrentStep('record');
                        setTimeout(() => imageInputRef.current?.click(), 0);
                      }}
                    >
                      📷 {isTeluguUi ? 'ఫోటోతో తదుపరి ప్రశ్న అడగండి' : 'Show Solution / Textbook Photo'}
                    </button>
                    <button
                      className="btn btn-primary"
                      onClick={handleStartNewTurn}
                      data-testid="ask-followup-question-btn"
                    >
                      {activeTopicTitle
                        ? `🎤 Continue with ${activeTopicTitle}`
                        : '🎤 Ask Another Question'}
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
          )}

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
        </div>
      )}
    </div>
  );
};
