/**
 * API client for the AI Student Tutor Multi-Agent System.
 * Handles authenticated audio upload, Gnani STT, LangGraph tutor turns, Gnani TTS,
 * and automated single-flight refresh token rotation on HTTP 401 (Access token expired).
 */

export interface StudentAuthContext {
  token?: string;
  csrfToken?: string;
}

export interface AudioUploadResponse {
  audio_id: string;
  byte_size: number;
  mime_type: string;
  transcript?: string;
}

export interface TranscribeResponse {
  audio_id: string;
  transcript: string;
  language?: string;
}

export interface TutorTurnRequest {
  session_id?: string;
  user_message: string;
  active_topic_id?: string;
  audio_file_id?: string;
  synthesize_speech?: boolean;
  image_base64?: string;
  image_mime_type?: string;
}

export interface ContentBlock {
  type:
    | 'heading'
    | 'paragraph'
    | 'bullet_list'
    | 'numbered_steps'
    | 'equation'
    | 'chemical_equation'
    | 'formula'
    | 'table'
    | 'example'
    | 'definition'
    | 'code'
    | 'knowledge_check';
  content?: string;
  level?: number;
  items?: string[];
  latex?: string;
  label?: string;
  explanation?: string;
  variables?: Record<string, string>;
  reactants?: string;
  products?: string;
  title?: string;
  problem?: string;
  steps?: string[];
  solution?: string;
  term?: string;
  definition?: string;
  headers?: string[];
  rows?: string[][];
  code?: string;
  language?: string;
  question?: string;
  hint?: string;
  answer?: string;
}

export interface StructuredContent {
  title?: string;
  learning_objective?: string;
  blocks: ContentBlock[];
  speech_text?: string;
}

export interface AudioSectionMetadata {
  section_index: number;
  total_sections: number;
  title: string;
  audio_url?: string | null;
  audio_id?: string | null;
  speech_text?: string | null;
  status: 'completed' | 'failed' | 'pending';
}

export interface CompanionSuggestedAction {
  id: string;
  label: string;
  prompt: string;
  action_type: string;
  topic_id?: string;
}

export interface LearningGoalMilestone {
  milestone_id: string;
  sequence_order: number;
  topic_id: string;
  topic_title: string;
  target_completion_date?: string | null;
  is_completed: boolean;
  mastery_status?: string;
  calibrated_mastery?: number | null;
  evidence_confidence?: number;
  needs_revision?: boolean;
  active_misconception_count?: number;
}

export interface LearningGoalSummary {
  plan_id: string;
  subject_id?: string | null;
  title: string;
  status: 'active' | 'paused' | 'completed' | string;
  awaiting_confirmation?: boolean;
  completed_milestones: number;
  total_milestones: number;
  completion_ratio?: number;
  next_action?: string;
  focus_topic_id?: string | null;
  focus_topic_title?: string | null;
  focus_milestone?: LearningGoalMilestone | null;
  next_milestone?: LearningGoalMilestone | null;
  milestones?: LearningGoalMilestone[];
}

export interface CompanionLearningObjectiveSummary {
  objective_title?: string | null;
  goal_status?: string | null;
  completed_milestones?: number;
  total_milestones?: number;
  next_action_type?: string | null;
  next_action_label?: string | null;
  target_topic_id?: string | null;
  target_topic_title?: string | null;
  responsible_agent?: string | null;
  reason?: string | null;
  is_stagnant?: boolean;
  revision_count?: number;
}

export interface CompanionExamReadinessSummary {
  readiness_band?: string | null;
  evaluated_topics?: number;
  total_syllabus_topics?: number;
  unassessed_topics?: number;
  summary_text?: string | null;
}

export interface CompanionActiveMockExamSummary {
  mock_id: string;
  status: string;
  scope?: string;
  is_practice_simulation?: boolean;
  duration_minutes?: number;
  remaining_seconds?: number;
  questions_total?: number;
  questions_answered?: number;
  current_question_index?: number;
  current_question?: {
    id?: string;
    topic_title?: string;
    question_text?: string;
    question_number?: number;
    questions_total?: number;
  } | null;
}

export interface CompanionOutcomeSummary {
  demonstrated_count?: number;
  retained_count?: number;
  transfer_verified_count?: number;
  needs_practice_count?: number;
  unverified_evidence_count?: number;
  summary_text?: string | null;
}

export interface MultimodalTurnContext {
  visual_mode?: string | null;
  handwriting_legibility?: string | null;
  ocr_uncertain?: boolean;
  clarification_needed?: boolean;
  first_error_step?: string | null;
  omitted_steps?: string[];
}

export interface CompanionTurnContext {
  ui_mode: 'explanation' | 'quiz' | 'evaluation' | 'remediation' | 'revision' | 'planning' | 'mentorship' | string;
  active_topic_id?: string | null;
  active_topic_name?: string | null;
  has_image_attachment?: boolean;
  multimodal_context?: MultimodalTurnContext | null;
  proactive_followup?: string | null;
  adaptive_recommendation?: AdaptiveQuizRecommendation | null;
  active_goal?: LearningGoalSummary | null;
  learning_objective?: CompanionLearningObjectiveSummary | null;
  active_mock_exam?: CompanionActiveMockExamSummary | null;
  outcome_stage?: string | null;
  teaching_strategy?: string | null;
  strategy_adapted?: boolean;
  suggested_actions?: CompanionSuggestedAction[];
}

export interface ProactiveLearningTask {
  task_id: string;
  task_type: string;
  status: string;
  topic_id?: string | null;
  plan_id?: string | null;
  title: string;
  title_en?: string;
  title_te?: string;
  reason: string;
  reason_en?: string;
  reason_te?: string;
  recommended_agent?: string;
  priority?: number;
  requires_consent?: boolean;
  scheduled_for?: string | null;
  snoozed_until?: string | null;
  expires_at?: string | null;
  difficulty?: string | null;
}

export interface CompanionContinuitySummary {
  last_learned_topic?: string | null;
  unfinished_activity?: string | null;
  attention_concept?: string | null;
  helpful_strategy?: string | null;
  helpful_strategy_label?: string | null;
  improvement_highlight?: string | null;
  recommended_reason?: string | null;
  learning_pace?: string | null;
  continue_prompt?: string | null;
}

export interface ProactiveOpportunitySummary {
  opportunity_type: string;
  topic_id?: string | null;
  topic_title?: string | null;
  plan_id?: string | null;
  goal_title?: string | null;
  source_task_id?: string | null;
  evidence_refs?: string[];
  priority_score: number;
  confidence: number;
  recommended_action: string;
  recommended_agent: string;
  expires_at?: string | null;
  lifecycle_status: string;
  why_recommended: string;
  difficulty?: string | null;
  suggested_prompt?: string | null;
}

export interface ProactiveDecisionSummary {
  decision_mode: 'suggest' | 'wait' | 'no_action';
  should_surface: boolean;
  suppression_reason?: string | null;
  primary_opportunity?: ProactiveOpportunitySummary | null;
  secondary_opportunities?: ProactiveOpportunitySummary[];
  opportunities_considered_count?: number;
  max_tasks_to_surface?: number;
  in_quiet_period?: boolean;
  in_preferred_window?: boolean;
  proactive_opt_in?: boolean;
  proactive_frequency?: 'low' | 'balanced' | 'high';
  preferred_interaction_mode?: 'voice' | 'text' | 'mixed';
  status_note?: string | null;
}

export interface ProactiveCompanionPreferences {
  proactive_opt_in: boolean;
  proactive_frequency: 'low' | 'balanced' | 'high';
  preferred_interaction_mode: 'voice' | 'text' | 'mixed';
  preferred_learning_window: 'morning' | 'afternoon' | 'evening' | 'night' | 'anytime';
  quiet_hours_start?: number | null;
  quiet_hours_end?: number | null;
  timezone_offset_minutes?: number;
  revision_cadence_days?: number | null;
  allow_voice_checkins?: boolean;
  in_quiet_period?: boolean;
  preferred_language?: string;
  explanation_depth?: string;
  learning_style?: string;
  revision_style?: string;
}

export interface UpdateProactivePreferencesRequest {
  preferred_language?: 'te-IN' | 'en-IN' | 'tanglish';
  explanation_depth?: 'concise' | 'standard' | 'detailed_step_by_step';
  learning_style?: 'concept_first' | 'example_first' | 'formula_rigorous';
  revision_style?: 'spaced_quiz' | 'socratic_review' | 'flashcard_prompt';
  proactive_opt_in?: boolean;
  proactive_frequency?: 'low' | 'balanced' | 'high';
  preferred_interaction_mode?: 'voice' | 'text' | 'mixed';
  preferred_learning_window?: 'morning' | 'afternoon' | 'evening' | 'night' | 'anytime';
  quiet_hours_start?: number | null;
  quiet_hours_end?: number | null;
  timezone_offset_minutes?: number;
  revision_cadence_days?: number | null;
  allow_voice_checkins?: boolean;
}

export interface CompanionBriefResponse {
  student_id: string;
  student_nickname: string;
  preferred_language: string;
  greeting: string;
  proactive_action: {
    action_type: string;
    topic_id?: string | null;
    topic_title?: string | null;
    recommended_difficulty?: string | null;
    reason?: string | null;
  };
  pending_activity?: {
    type: string;
    session_id?: string | null;
    quiz_id?: string | null;
    question_id?: string | null;
    topic_id?: string | null;
    difficulty?: string | null;
    question_preview?: string | null;
  } | null;
  adaptive_recommendation?: AdaptiveQuizRecommendation | null;
  next_milestone?: {
    topic_id: string;
    scheduled_date?: string | null;
  } | null;
  active_goal?: LearningGoalSummary | null;
  proactive_tasks?: ProactiveLearningTask[];
  proactive_decision?: ProactiveDecisionSummary | null;
  proactive_preferences?: ProactiveCompanionPreferences | null;
  continuity_summary?: CompanionContinuitySummary | null;
  learning_objective?: CompanionLearningObjectiveSummary | null;
  outcome_summary?: CompanionOutcomeSummary | null;
  exam_readiness_summary?: CompanionExamReadinessSummary | null;
  active_mock_exam?: CompanionActiveMockExamSummary | null;
  knowledge_totals?: {
    topics_started: number;
    topics_strong: number;
    topics_weak: number;
    topics_revision_needed: number;
    evaluated_questions: number;
  };
  recent_session?: {
    session_id: string;
    active_topic?: string | null;
    active_subject?: string | null;
  } | null;
  suggested_prompts: CompanionSuggestedAction[];
}

export interface TutorTurnResponse {
  session_id: string;
  turn_id: string;
  workflow: string;
  active_agent: string;
  response_text: string;
  structured_content?: StructuredContent;
  speech_text?: string;
  quiz_question?: Record<string, any>;
  evaluation_result?: Record<string, any>;
  performance_analysis?: Record<string, any>;
  audio_url?: string;
  audio_sections?: AudioSectionMetadata[];
  active_topic_id?: string | null;
  active_topic_name?: string | null;
  companion_context?: CompanionTurnContext | null;
}

export interface RegisterStudentRequest {
  nickname: string;
  education_level: 'school' | 'intermediate';
  grade_or_year: number;
  group_stream?: 'MPC' | 'BiPC' | null;
  preferred_language?: string;
  parent_acknowledged?: boolean;
  state_code?: string;
  board_code?: string;
  academic_year?: string;
  subjects?: string[];
}

export interface RegisterStudentResponse {
  student_id: string;
  nickname: string;
  education_level: string;
  grade_or_year: number;
  group_stream?: string;
  preferred_language: string;
  state_code?: string;
  board_code?: string;
  access_token: string;
  token_type: string;
  recovery_code: string;
  csrf_token: string;
}

export interface StudentLoginRequest {
  student_id: string;
  recovery_code?: string;
  recovery_phrase?: string;
}

export interface StudentLoginResponse {
  student_id: string;
  nickname: string;
  education_level: string;
  grade_or_year: number;
  group_stream?: string;
  access_token: string;
  token_type: string;
  recovery_code: string;
  recovery_phrase: string;
  csrf_token: string;
}

export interface RefreshResponse {
  access_token: string;
  token_type: string;
  csrf_token: string;
}

export interface SubjectProgress {
  subject_id: string;
  subject_name: string;
  total_topics: number;
  topics_attempted: number;
  topics_mastered: number;
  topics_needing_revision: number;
  average_mastery: number;
  average_mastery_percentage: number;
}

export interface WeakTopicProgress {
  topic_id: string;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  subject_name: string;
  mastery_score: number;
  mastery_percentage: number;
  practice_count: number;
  needs_revision: boolean;
}

export interface RecentActivityProgress {
  topic_id: string;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  subject_name: string;
  mastery_score: number;
  mastery_percentage: number;
  practice_count: number;
  last_practiced_at?: string | null;
}

export interface AdaptiveQuizRecommendation {
  topic_id: string;
  topic_title?: string | null;
  difficulty: 'easy' | 'medium' | 'challenging' | string;
  reason_code: string;
  reason: string;
  evidence_confidence: number;
  evidence_level: string;
  revision_priority: string;
  selection_mode: string;
  topic_status: string;
  target_focus_concept?: string | null;
}

export interface CompactKnowledgeTopicSummary {
  topic_id: string;
  topic_title: string;
  calibrated_mastery?: number | null;
  accuracy?: number | null;
  evaluated_questions: number;
  evidence_level: string;
  status: string;
  trend: string;
  needs_revision: boolean;
  repeated_misconception_count: number;
}

export interface RepeatedMisconceptionSummary {
  topic_id: string;
  topic_title: string;
  title?: string;
  category?: string;
  occurrence_count: number;
  status?: string;
}

export interface KnowledgeProfileData {
  student_id: string;
  strong_topics: CompactKnowledgeTopicSummary[];
  weak_topics: CompactKnowledgeTopicSummary[];
  revision_due_topics: CompactKnowledgeTopicSummary[];
  insufficient_evidence_topics: CompactKnowledgeTopicSummary[];
  improving_topics: CompactKnowledgeTopicSummary[];
  declining_topics: CompactKnowledgeTopicSummary[];
  repeated_misconceptions: RepeatedMisconceptionSummary[];
  totals?: {
    topics_started: number;
    topics_strong: number;
    topics_weak: number;
    topics_revision_needed: number;
    topics_insufficient_evidence: number;
    total_attempted_questions: number;
    total_evaluated_questions: number;
  };
}

export interface ProgressSummaryResponse {
  student_id: string;
  student_nickname: string;
  education_level: string;
  grade_or_year: number;
  group_stream?: string | null;
  preferred_language?: string;
  overall_mastery: number;
  overall_mastery_percentage: number;
  reliable_overall_mastery?: number | null;
  reliable_overall_mastery_percentage?: number | null;
  questions_answered?: number;
  evaluated_questions?: number;
  overall_accuracy?: number | null;
  overall_accuracy_percentage?: number | null;
  overall_confidence_score?: number;
  overall_evidence_level?: string;
  has_sufficient_evidence?: boolean;
  total_curriculum_topics: number;
  topics_attempted: number;
  topics_mastered: number;
  topics_needing_revision: number;
  total_practice_count: number;
  subject_breakdown: SubjectProgress[];
  weak_topics: WeakTopicProgress[];
  recent_activity: RecentActivityProgress[];
  knowledge_profile?: KnowledgeProfileData;
  adaptive_recommendation?: AdaptiveQuizRecommendation | null;
}

export interface TopicProgressItem {
  topic_id: string;
  subject_id: string;
  subject_name: string;
  chapter_number: number;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  section_name?: string | null;
  mastery_score: number;
  mastery_percentage: number;
  practice_count: number;
  needs_revision: boolean;
  last_practiced_at?: string | null;
  status: 'mastered' | 'in_progress' | 'not_started';
  knowledge_status?: 'strong' | 'developing' | 'weak' | 'insufficient_evidence' | 'not_started' | string;
  calibrated_mastery?: number | null;
  calibrated_mastery_percentage?: number | null;
  confidence_score?: number;
  evidence_level?: string;
  trend?: 'improving' | 'declining' | 'stable' | 'insufficient_data' | string;
  trend_delta?: number | null;
  evaluated_questions?: number;
  attempted_questions?: number;
  accuracy?: number | null;
  accuracy_percentage?: number | null;
  repeated_misconception_count?: number;
  active_misconception_count?: number;
}

export interface TopicProgressListResponse {
  student_id: string;
  total_topics: number;
  topics: TopicProgressItem[];
}

export interface EvaluationHistoryItem {
  evaluation_id: string;
  score: number;
  score_percentage: number;
  is_correct: boolean;
  feedback_text: string;
  misconceptions: string[];
  evaluated_at?: string | null;
}

export interface TopicProgressDetailResponse {
  topic_id: string;
  subject_id: string;
  subject_name?: string | null;
  grade_or_year: number;
  chapter_number: number;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  section_name?: string | null;
  mastery_score: number;
  mastery_percentage: number;
  practice_count: number;
  needs_revision: boolean;
  last_practiced_at?: string | null;
  status: 'mastered' | 'in_progress' | 'not_started';
  recent_evaluations: EvaluationHistoryItem[];
}

export interface CurriculumTopic {
  topic_id: string;
  chapter_number: number;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  section_name?: string | null;
  learning_objectives_json: string;
  verified_formulas_json?: string | null;
  concept_summary_json?: string | null;
  source_board?: string | null;
  translation_board?: string | null;
}

export interface CurriculumSubject {
  subject_id: string;
  subject_name: string;
  source_board?: string | null;
  textbook_edition?: string | null;
  document_reference?: string | null;
  topics: CurriculumTopic[];
}

export interface MyCurriculumResponse {
  student_id: string;
  education_level: string;
  grade_or_year: number;
  group_stream?: string | null;
  curriculum: CurriculumSubject[];
}

export interface EnrolledSubjectItem {
  subject_id: string;
  subject_name: string;
  topic_count: number;
  source_board?: string | null;
  textbook_edition?: string | null;
  document_reference?: string | null;
}

export interface MySubjectsResponse {
  student_id: string;
  grade_or_year: number;
  education_level: string;
  group_stream?: string | null;
  total_subjects: number;
  subjects: EnrolledSubjectItem[];
}

export interface SubjectTopicsResponse {
  student_id: string;
  subject_id: string;
  subject_name: string;
  total_topics: number;
  topics: CurriculumTopic[];
}

export interface SynthesizeResponse {
  audio_id: string;
  audio_url: string;
  byte_size: number;
  mime_type: string;
}

const BASE_URL = '/api/v1';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`API Error ${status}: ${detail}`);
    this.status = status;
    this.detail = detail;
    this.name = 'ApiError';
  }
}

// ---------------------------------------------------------------------------
// Client Storage & Auth State Management
// ---------------------------------------------------------------------------

export type AuthChangeListener = (auth: StudentAuthContext | null) => void;
const authChangeListeners = new Set<AuthChangeListener>();

export function onAuthChange(listener: AuthChangeListener): () => void {
  authChangeListeners.add(listener);
  return () => {
    authChangeListeners.delete(listener);
  };
}

export function notifyAuthChange(auth: StudentAuthContext | null): void {
  authChangeListeners.forEach((listener) => {
    try {
      listener(auth);
    } catch {}
  });
}

export function getStoredAuth(): StudentAuthContext {
  if (typeof window === 'undefined') return {};
  return {
    token: localStorage.getItem('tutor_access_token') || undefined,
    csrfToken: localStorage.getItem('tutor_csrf_token') || undefined,
  };
}

export function setStoredAuth(auth: { token: string; csrfToken: string }): void {
  if (typeof window !== 'undefined') {
    localStorage.setItem('tutor_access_token', auth.token);
    localStorage.setItem('tutor_csrf_token', auth.csrfToken);
  }
  notifyAuthChange(auth);
}

export function clearStoredAuth(): void {
  if (typeof window !== 'undefined') {
    localStorage.removeItem('tutor_access_token');
    localStorage.removeItem('tutor_csrf_token');
    localStorage.removeItem('tutor_student_profile');
  }
  notifyAuthChange(null);
}

export function isTokenExpired(token?: string, bufferSeconds = 30): boolean {
  if (!token || typeof token !== 'string') return true;
  try {
    const parts = token.split('.');
    if (parts.length !== 3) return true;
    const base64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const jsonPayload = decodeURIComponent(
      atob(base64)
        .split('')
        .map((c) => '%' + ('00' + c.charCodeAt(0).toString(16)).slice(-2))
        .join('')
    );
    const payload = JSON.parse(jsonPayload);
    if (!payload.exp) return false;
    const nowSec = Math.floor(Date.now() / 1000);
    return payload.exp <= nowSec + bufferSeconds;
  } catch {
    return true;
  }
}

function getCsrfTokenFromCookie(): string | undefined {
  if (typeof document === 'undefined') return undefined;
  const match = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : undefined;
}

function buildHeaders(auth?: StudentAuthContext, isJson = true): HeadersInit {
  const headers: Record<string, string> = {};
  if (isJson) {
    headers['Content-Type'] = 'application/json';
  }
  if (auth?.token) {
    headers['Authorization'] = `Bearer ${auth.token}`;
  }
  const csrf = auth?.csrfToken || getCsrfTokenFromCookie();
  if (csrf) {
    headers['x-csrf-token'] = csrf;
  }
  return headers;
}

// ---------------------------------------------------------------------------
// Single-Flight Token Refresh
// ---------------------------------------------------------------------------

let refreshPromise: Promise<RefreshResponse> | null = null;

export async function refreshTokens(): Promise<RefreshResponse> {
  if (refreshPromise) {
    return refreshPromise;
  }

  refreshPromise = (async () => {
    try {
      const stored = getStoredAuth();
      const csrf = stored.csrfToken || getCsrfTokenFromCookie();
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };
      if (csrf) {
        headers['x-csrf-token'] = csrf;
      }

      const response = await fetch(`${BASE_URL}/auth/refresh`, {
        method: 'POST',
        headers,
        credentials: 'include',
      });

      if (!response.ok) {
        let detail = response.statusText;
        try {
          const errJson = await response.json();
          detail = errJson.detail || detail;
        } catch {}
        // Refresh session expired or revoked: purge stale credentials
        clearStoredAuth();
        throw new ApiError(response.status, detail);
      }

      const data: RefreshResponse = await response.json();
      setStoredAuth({ token: data.access_token, csrfToken: data.csrf_token });
      return data;
    } finally {
      refreshPromise = null;
    }
  })();

  return refreshPromise;
}

// ---------------------------------------------------------------------------
// Centralized Authenticated Fetch Wrapper
// ---------------------------------------------------------------------------

export interface FetchWithAuthOptions extends RequestInit {
  auth?: StudentAuthContext;
  isJson?: boolean;
}

export async function fetchWithAuth(
  url: string,
  options: FetchWithAuthOptions = {}
): Promise<Response> {
  const { auth, isJson = true, ...fetchInit } = options;

  // Resolve active auth: prefer explicit auth object, fallback to localStorage
  const stored = getStoredAuth();
  const currentAuth: StudentAuthContext = {
    token: auth?.token ?? stored.token,
    csrfToken: auth?.csrfToken ?? stored.csrfToken,
  };

  const initialHeaders = {
    ...buildHeaders(currentAuth, isJson),
    ...((fetchInit.headers as Record<string, string>) || {}),
  };

  const initialResponse = await fetch(url, {
    ...fetchInit,
    headers: initialHeaders,
    credentials: 'include',
  });

  // If response is not 401 or this is already the refresh endpoint, return directly
  if (initialResponse.status !== 401 || url.includes('/auth/refresh')) {
    return initialResponse;
  }

  // Inspect error payload to distinguish expired access token from unrelated 401s
  let detail = '';
  try {
    const clone = initialResponse.clone();
    const errJson = await clone.json();
    detail = errJson.detail || '';
  } catch {}

  const isExpired = detail.toLowerCase().includes('expired');
  if (!isExpired) {
    // Unrelated authorization failure (e.g. invalid signature, account deactivated, revoked) -> do not retry
    return initialResponse;
  }

  // Attempt single-flight token refresh
  let refreshed: RefreshResponse;
  try {
    refreshed = await refreshTokens();
  } catch {
    // Refresh failed (refresh token expired/revoked) -> return initial 401 response
    return initialResponse;
  }

  // Update caller's auth reference if supplied
  if (auth) {
    auth.token = refreshed.access_token;
    auth.csrfToken = refreshed.csrf_token;
  }

  // Retry the original request exactly once with new access token and CSRF token
  const retryAuth: StudentAuthContext = {
    token: refreshed.access_token,
    csrfToken: refreshed.csrf_token,
  };

  const retryHeaders = {
    ...buildHeaders(retryAuth, isJson),
    ...((fetchInit.headers as Record<string, string>) || {}),
  };

  return fetch(url, {
    ...fetchInit,
    headers: retryHeaders,
    credentials: 'include',
  });
}

// ---------------------------------------------------------------------------
// Pipeline API Methods
// ---------------------------------------------------------------------------

export async function uploadAudio(
  audioBlob: Blob,
  fileName = 'recording.wav',
  transcribe = false,
  auth?: StudentAuthContext
): Promise<AudioUploadResponse> {
  const MAX_SIZE = 5 * 1024 * 1024; // 5MB
  if (audioBlob.size > MAX_SIZE) {
    throw new ApiError(413, `Audio recording exceeds 5MB size limit (${(audioBlob.size / 1024 / 1024).toFixed(2)}MB).`);
  }

  const formData = new FormData();
  formData.append('file', audioBlob, fileName);

  const url = `${BASE_URL}/audio/upload${transcribe ? '?transcribe=true' : ''}`;
  const response = await fetchWithAuth(url, {
    method: 'POST',
    body: formData,
    auth,
    isJson: false,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function transcribeAudio(
  audioId: string,
  auth?: StudentAuthContext
): Promise<TranscribeResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/audio/${audioId}/transcribe`, {
    method: 'POST',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function executeTutorTurn(
  request: TutorTurnRequest,
  auth?: StudentAuthContext
): Promise<TutorTurnResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/turn`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function synthesizeSpeech(
  text: string,
  language = 'te-IN',
  auth?: StudentAuthContext
): Promise<SynthesizeResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/audio/synthesize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, language }),
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function fetchAuthenticatedAudio(
  audioUrl: string,
  auth?: StudentAuthContext
): Promise<Blob> {
  const response = await fetchWithAuth(audioUrl, {
    method: 'GET',
    auth,
    isJson: false,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.blob();
}

export async function registerStudent(
  req: RegisterStudentRequest
): Promise<RegisterStudentResponse> {
  const response = await fetch(`${BASE_URL}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    credentials: 'include',
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  const res: RegisterStudentResponse = await response.json();
  setStoredAuth({ token: res.access_token, csrfToken: res.csrf_token });
  return res;
}

export async function loginStudent(
  req: StudentLoginRequest
): Promise<StudentLoginResponse> {
  const response = await fetch(`${BASE_URL}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    credentials: 'include',
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  const res: StudentLoginResponse = await response.json();
  setStoredAuth({ token: res.access_token, csrfToken: res.csrf_token });
  return res;
}

export async function logoutStudent(
  auth?: StudentAuthContext
): Promise<{ detail: string }> {
  try {
    const response = await fetchWithAuth(`${BASE_URL}/auth/logout`, {
      method: 'POST',
      auth,
      isJson: true,
    });
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const errJson = await response.json();
        detail = errJson.detail || detail;
      } catch {}
      throw new ApiError(response.status, detail);
    }
    return response.json();
  } finally {
    clearStoredAuth();
  }
}

export async function getProgressSummary(
  auth?: StudentAuthContext
): Promise<ProgressSummaryResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/progress/summary`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function getTopicProgressList(
  auth?: StudentAuthContext
): Promise<TopicProgressListResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/progress/topics`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function getTopicProgressDetail(
  topicId: string,
  auth?: StudentAuthContext
): Promise<TopicProgressDetailResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/progress/topics/${topicId}`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export interface BoardClassOption {
  class_or_year: number;
  class_label: string;
  pathway: string;
  pathway_label: string;
  stream_code?: string | null;
  subjects: string[];
}

export interface CurriculumStateInfo {
  state_code: string;
  state_name: string;
  boards: string[];
  default_school_board: string;
  default_inter_board: string;
}

export interface CurriculumBoardInfo {
  board_code: string;
  board_name: string;
  jurisdiction: string;
  state_code?: string;
  education_level: 'school' | 'intermediate';
  future_scope?: boolean;
  default_academic_year: string;
  academic_years: string[];
  mediums: string[];
  official_url: string;
  class_options: BoardClassOption[];
}

export interface BoardCatalogResponse {
  current_academic_year: string;
  states?: CurriculumStateInfo[];
  boards: CurriculumBoardInfo[];
  extensible_future_boards?: string[];
}

export interface StudentCurriculumProfileResponse {
  student_id: string;
  is_explicit: boolean;
  state_code?: string;
  board_code: string;
  board_name: string;
  academic_year: string;
  class_or_year: number;
  class_label: string;
  pathway: string;
  pathway_label: string;
  stream_code?: string | null;
  selected_subjects: string[];
  available_subjects: string[];
  medium: string;
  official_url?: string | null;
}

export interface UpdateCurriculumProfileRequest {
  board_code: string;
  state_code?: string;
  academic_year?: string;
  class_or_year: number;
  stream_code?: string | null;
  subjects?: string[];
  medium?: string;
  confirm_change?: boolean;
}

export interface UpdateCurriculumProfileResponse {
  updated: boolean;
  requires_confirmation: boolean;
  message?: string;
  profile?: StudentCurriculumProfileResponse;
  current_profile?: StudentCurriculumProfileResponse;
  proposed_profile?: Record<string, any>;
}

export interface CurriculumBoardCoverage {
  board_code: string;
  board_name: string;
  verified_documents: number;
  pending_documents: number;
  superseded_documents: number;
  verified_entries: number;
  pending_entries: number;
  coverage_complete: boolean;
}

export interface CurriculumCoverageResponse {
  student_id: string;
  boards: CurriculumBoardCoverage[];
  total_documents: number;
}

export interface VerifiedChapterItem {
  id: string;
  board_code: string;
  academic_year: string;
  grade_num: number;
  pathway: string;
  stream_code?: string | null;
  subject_name: string;
  medium: string;
  unit_name?: string | null;
  chapter_number: number;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  topic_title: string;
  verification_status: string;
  source_page?: number | null;
  learning_outcomes: string[];
}

export interface VerifiedChaptersResponse {
  student_id: string;
  include_pending: boolean;
  total_chapters: number;
  chapters: VerifiedChapterItem[];
}

export async function getCurriculumCoverage(
  boardCode?: string,
  auth?: StudentAuthContext
): Promise<CurriculumCoverageResponse> {
  const query = boardCode ? `?board_code=${encodeURIComponent(boardCode)}` : '';
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/coverage${query}`, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    throw new ApiError(response.status, response.statusText);
  }
  return response.json();
}

export async function getVerifiedChapters(
  params: {
    board_code?: string;
    class_or_year?: number;
    subject_name?: string;
    include_pending?: boolean;
  } = {},
  auth?: StudentAuthContext
): Promise<VerifiedChaptersResponse> {
  const sp = new URLSearchParams();
  if (params.board_code) sp.set('board_code', params.board_code);
  if (params.class_or_year !== undefined) sp.set('class_or_year', String(params.class_or_year));
  if (params.subject_name) sp.set('subject_name', params.subject_name);
  if (params.include_pending !== undefined) sp.set('include_pending', String(params.include_pending));
  const qs = sp.toString();
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/verified-chapters${qs ? `?${qs}` : ''}`, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    throw new ApiError(response.status, response.statusText);
  }
  return response.json();
}

export async function getSupportedBoards(): Promise<BoardCatalogResponse> {
  const response = await fetch(`${BASE_URL}/curriculum/boards`, { method: 'GET' });
  if (!response.ok) {
    throw new ApiError(response.status, response.statusText);
  }
  return response.json();
}

export async function getMyCurriculumProfile(
  auth?: StudentAuthContext
): Promise<StudentCurriculumProfileResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/profile`, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function updateMyCurriculumProfile(
  payload: UpdateCurriculumProfileRequest,
  auth?: StudentAuthContext
): Promise<UpdateCurriculumProfileResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/profile`, {
    method: 'PUT',
    auth,
    body: JSON.stringify(payload),
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function getMyCurriculum(
  auth?: StudentAuthContext
): Promise<MyCurriculumResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/my-curriculum`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function getMySubjects(
  auth?: StudentAuthContext
): Promise<MySubjectsResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/subjects`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}


export async function getSubjectTopics(
  subjectId: string,
  auth?: StudentAuthContext
): Promise<SubjectTopicsResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/curriculum/subjects/${subjectId}/topics`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

export interface MisconceptionItem {
  id: string;
  topic_id: string;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  concept_key: string;
  title: string;
  description: string;
  category: string;
  occurrence_count: number;
  status: 'active' | 'resolved' | 'revisiting';
  confidence_score: number;
  first_detected_at: string;
  last_observed_at: string;
  resolved_at?: string | null;
  resolution_evidence?: string | null;
}

export interface MisconceptionsResponse {
  student_id: string;
  total_active: number;
  total_resolved: number;
  active_misconceptions: MisconceptionItem[];
  resolved_misconceptions: MisconceptionItem[];
}

export interface RevisionScheduleItem {
  topic_id: string;
  chapter_title: string;
  chapter_title_telugu?: string | null;
  chapter_number?: number;
  mastery_score: number;
  mastery_percentage: number;
  practice_count: number;
  retention_interval_days: number;
  successful_recalls: number;
  needs_revision: boolean;
  next_review_due_at?: string | null;
  last_reviewed_at?: string | null;
  days_overdue: number;
}

export interface RevisionScheduleResponse {
  student_id: string;
  total_due: number;
  total_upcoming: number;
  due_topics: RevisionScheduleItem[];
  upcoming_topics: RevisionScheduleItem[];
}

export interface LearnerPreferences {
  student_id?: string;
  preferred_language: string;
  explanation_depth: string;
  learning_style: string;
  revision_style: string;
  is_explicit?: boolean;
  updated_at?: string;
}

export interface UpdateLearnerPreferencesRequest {
  preferred_language?: string;
  explanation_depth?: string;
  learning_style?: string;
  revision_style?: string;
}

export async function getMisconceptions(
  topicId?: string,
  auth?: StudentAuthContext
): Promise<MisconceptionsResponse> {
  const url = topicId
    ? `${BASE_URL}/progress/misconceptions?topic_id=${encodeURIComponent(topicId)}`
    : `${BASE_URL}/progress/misconceptions`;
  const response = await fetchWithAuth(url, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

export async function getRevisionSchedule(
  auth?: StudentAuthContext
): Promise<RevisionScheduleResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/progress/revision-schedule`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

export async function getLearnerPreferences(
  auth?: StudentAuthContext
): Promise<LearnerPreferences> {
  const response = await fetchWithAuth(`${BASE_URL}/progress/preferences`, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

export async function getTutorCompanionBrief(
  auth?: StudentAuthContext,
  activeTopicId?: string
): Promise<CompanionBriefResponse> {
  const url = activeTopicId
    ? `${BASE_URL}/tutor/companion-brief?active_topic_id=${encodeURIComponent(activeTopicId)}`
    : `${BASE_URL}/tutor/companion-brief`;
  const response = await fetchWithAuth(url, {
    method: 'GET',
    auth,
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

export async function getLearningGoals(
  auth?: StudentAuthContext
): Promise<{ active_goal: LearningGoalSummary | null }> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/goals`, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function createOrProposeLearningGoal(
  payload: { title: string; target_days?: number; topic_id?: string | null; confirm?: boolean },
  auth?: StudentAuthContext
): Promise<{
  created: boolean;
  idempotent_reuse: boolean;
  requires_confirmation: boolean;
  consent_status: string;
  active_goal: LearningGoalSummary | null;
}> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/goals`, {
    method: 'POST',
    auth,
    body: JSON.stringify(payload),
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function confirmLearningGoal(
  planId: string,
  auth?: StudentAuthContext
): Promise<{ status: string; active_goal: LearningGoalSummary | null }> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/goals/${encodeURIComponent(planId)}/confirm`, {
    method: 'POST',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function getLearningTasks(
  auth?: StudentAuthContext,
  includeClosed = false
): Promise<{ tasks: ProactiveLearningTask[] }> {
  const url = includeClosed ? `${BASE_URL}/tutor/tasks?include_closed=true` : `${BASE_URL}/tutor/tasks`;
  const response = await fetchWithAuth(url, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function startLearningTask(
  taskId: string,
  auth?: StudentAuthContext
): Promise<{
  task: ProactiveLearningTask;
  suggested_prompt: string;
  topic_id?: string | null;
  plan_id?: string | null;
  recommended_agent?: string;
}> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/tasks/${encodeURIComponent(taskId)}/start`, {
    method: 'POST',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function snoozeLearningTask(
  taskId: string,
  minutes = 60,
  auth?: StudentAuthContext
): Promise<{ status: string; task: ProactiveLearningTask }> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/tasks/${encodeURIComponent(taskId)}/snooze`, {
    method: 'POST',
    auth,
    body: JSON.stringify({ minutes }),
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function dismissLearningTask(
  taskId: string,
  auth?: StudentAuthContext
): Promise<{ status: string; task: ProactiveLearningTask }> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/tasks/${encodeURIComponent(taskId)}/dismiss`, {
    method: 'POST',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function updateLearnerPreferences(
  prefs: UpdateLearnerPreferencesRequest,
  auth?: StudentAuthContext
): Promise<LearnerPreferences> {
  const response = await fetchWithAuth(`${BASE_URL}/progress/preferences`, {
    method: 'PUT',
    auth,
    body: JSON.stringify(prefs),
    isJson: true,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

export async function getTutorPreferences(
  auth?: StudentAuthContext
): Promise<ProactiveCompanionPreferences> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/preferences`, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export async function updateTutorPreferences(
  prefs: UpdateProactivePreferencesRequest,
  auth?: StudentAuthContext
): Promise<ProactiveCompanionPreferences> {
  const response = await fetchWithAuth(`${BASE_URL}/tutor/preferences`, {
    method: 'PUT',
    auth,
    body: JSON.stringify(prefs),
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export type ValidationCategoryState = 'Verified' | 'Partially verified' | 'Pending' | 'Failed';

export interface ValidationEvidenceItem {
  evidence_id: string;
  category: string;
  requirement: string;
  status: ValidationCategoryState;
  evidence_reference: string;
  verified_at_utc?: string | null;
  reviewer_or_tester?: string | null;
  blocker_priority: string;
  revalidation_required: boolean;
}

export interface ValidationBlockerItem {
  priority: string;
  id: string;
  area: string;
  description: string;
}

export interface ValidationDashboardResponse {
  generated_at_utc: string;
  overall_release_status: string;
  manual_override_permitted: boolean;
  ready_for_production_deployment: boolean;
  causal_claim_prohibited: boolean;
  evidence_items: ValidationEvidenceItem[];
  summary_counts: Record<ValidationCategoryState, number>;
  expired_educator_evidence_count?: number;
  release_blockers: ValidationBlockerItem[];
}

export async function getValidationDashboard(
  auth?: StudentAuthContext
): Promise<ValidationDashboardResponse> {
  const response = await fetchWithAuth(`${BASE_URL}/validation/dashboard`, {
    method: 'GET',
    auth,
    isJson: true,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errJson = await response.json();
      detail = errJson.detail || detail;
    } catch {}
    throw new ApiError(response.status, detail);
  }
  return response.json();
}
