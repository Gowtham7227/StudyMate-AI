import React, { useEffect, useState } from 'react';
import {
  CompanionBriefResponse,
  CompanionSuggestedAction,
  CompanionTurnContext,
  ProactiveCompanionPreferences,
  ProactiveLearningTask,
  TutorTurnResponse,
  UpdateProactivePreferencesRequest,
} from '../services/api';

export interface CompanionConversationMessage {
  id: string;
  role: 'student' | 'tutor';
  text: string;
  topicName?: string | null;
  hasImage?: boolean;
  uiMode?: string;
}

interface ProactiveTutorHeroProps {
  studentName: string;
  isTeluguUi: boolean;
  brief: CompanionBriefResponse | null;
  isAuthenticated: boolean;
  activeTopicTitle: string | null;
  onSelectSuggestion: (action: CompanionSuggestedAction) => void;
  onConfirmGoal?: (planId: string) => void;
  isConfirmingGoal?: boolean;
  onStartTask?: (task: ProactiveLearningTask) => void;
  onSnoozeTask?: (taskId: string, minutes?: number) => void;
  onDismissTask?: (taskId: string) => void;
  onUpdatePreferences?: (updates: UpdateProactivePreferencesRequest) => Promise<void>;
  isSavingPrefs?: boolean;
  busyTaskId?: string | null;
}

export const ProactiveTutorHero: React.FC<ProactiveTutorHeroProps> = ({
  studentName,
  isTeluguUi,
  brief,
  isAuthenticated,
  activeTopicTitle,
  onSelectSuggestion,
  onConfirmGoal,
  isConfirmingGoal = false,
  onStartTask,
  onSnoozeTask,
  onDismissTask,
  onUpdatePreferences,
  isSavingPrefs = false,
  busyTaskId = null,
}) => {
  const [prefsOpen, setPrefsOpen] = useState(false);
  const currentPrefs: ProactiveCompanionPreferences | null | undefined = brief?.proactive_preferences;
  const [optIn, setOptIn] = useState<boolean>(currentPrefs?.proactive_opt_in ?? true);
  const [frequency, setFrequency] = useState<'low' | 'balanced' | 'high'>(
    currentPrefs?.proactive_frequency || 'balanced'
  );
  const [interactionMode, setInteractionMode] = useState<'voice' | 'text' | 'mixed'>(
    currentPrefs?.preferred_interaction_mode || 'mixed'
  );
  const [quietPreset, setQuietPreset] = useState<string>('off');

  useEffect(() => {
    if (!currentPrefs) return;
    setOptIn(currentPrefs.proactive_opt_in ?? true);
    setFrequency(currentPrefs.proactive_frequency || 'balanced');
    setInteractionMode(currentPrefs.preferred_interaction_mode || 'mixed');
    if (currentPrefs.quiet_hours_start === 22 && currentPrefs.quiet_hours_end === 7) {
      setQuietPreset('night');
    } else if (currentPrefs.quiet_hours_start === 13 && currentPrefs.quiet_hours_end === 15) {
      setQuietPreset('afternoon');
    } else if (
      currentPrefs.quiet_hours_start !== null &&
      currentPrefs.quiet_hours_start !== undefined &&
      currentPrefs.quiet_hours_end !== null &&
      currentPrefs.quiet_hours_end !== undefined
    ) {
      setQuietPreset('custom');
    } else {
      setQuietPreset('off');
    }
  }, [
    currentPrefs?.proactive_opt_in,
    currentPrefs?.proactive_frequency,
    currentPrefs?.preferred_interaction_mode,
    currentPrefs?.quiet_hours_start,
    currentPrefs?.quiet_hours_end,
  ]);
  const fallbackGreeting = isTeluguUi
    ? `నమస్కారం ${studentName}! నేను మీ వ్యక్తిగత AI గురువును. మైక్‌తో మాట్లాడండి, ప్రశ్న టైప్ చేయండి లేదా పాఠ్యపుస్తకం ఫోటో అప్‌లోడ్ చేయండి.`
    : `Hi ${studentName}, I'm your personal AI tutor. Speak naturally, ask by text, or snap a textbook photo to explore together.`;

  const fallbackSuggestions: CompanionSuggestedAction[] = isTeluguUi
    ? [
        {
          id: 'default_explain_te',
          label: '📐 వర్గ సమీకరణాలు వివరించండి',
          prompt: 'వర్గ సమీకరణాలు గురించి దశలవారీగా వివరించండి.',
          action_type: 'explain',
        },
        {
          id: 'default_quiz_te',
          label: '❓ నాకు ఒక క్విజ్ ఇవ్వండి',
          prompt: 'నా స్థాయికి తగిన ఒక క్విజ్ ప్రశ్న అడగండి.',
          action_type: 'quiz',
        },
      ]
    : [
        {
          id: 'default_explain_en',
          label: activeTopicTitle ? `📖 Explain ${activeTopicTitle}` : '📐 Explain Quadratic Equations',
          prompt: activeTopicTitle
            ? `Explain ${activeTopicTitle} clearly with a worked example.`
            : 'Explain Quadratic Equations clearly with a worked example.',
          action_type: 'explain',
        },
        {
          id: 'default_quiz_en',
          label: activeTopicTitle ? `❓ Quiz me on ${activeTopicTitle}` : '❓ Give me an adaptive quiz',
          prompt: activeTopicTitle ? `Quiz me on ${activeTopicTitle}.` : 'Quiz me!',
          action_type: 'quiz',
        },
      ];

  const greetingText = brief?.greeting || fallbackGreeting;
  const prompts =
    brief?.suggested_prompts && brief.suggested_prompts.length > 0
      ? brief.suggested_prompts
      : fallbackSuggestions;

  return (
    <div className="companion-hero" data-testid="proactive-tutor-banner">
      <div className="companion-hero-top">
        <div className="companion-avatar" aria-hidden="true">
          🧑‍🏫
        </div>
        <div className="companion-hero-copy">
          <div className="companion-presence-row">
            <span className="companion-presence-badge">
              {isTeluguUi ? '✨ మీ వ్యక్తిగత AI గురువు సిద్ధంగా ఉన్నారు' : '✨ Personal AI Tutor Ready'}
            </span>
            {brief?.pending_activity && (
              <span className="companion-pending-pill" data-testid="pending-quiz-pill">
                {isTeluguUi ? '⏳ పెండింగ్ క్విజ్ ఉంది' : '⏳ Unfinished Quiz Ready'}
              </span>
            )}
            {brief?.proactive_decision?.decision_mode === 'wait' && (
              <span className="companion-quiet-pill" data-testid="proactive-wait-pill">
                {brief.proactive_decision.suppression_reason === 'quiet_period'
                  ? isTeluguUi
                    ? '🌙 ప్రశాంత సమయం'
                    : '🌙 Quiet Hours'
                  : isTeluguUi
                  ? '⏳ విరామం'
                  : '⏳ Paused'}
              </span>
            )}
            {brief?.proactive_decision?.decision_mode === 'no_action' &&
              brief.proactive_decision.suppression_reason === 'opted_out' && (
                <span className="companion-quiet-pill" data-testid="proactive-optout-pill">
                  {isTeluguUi ? '🔕 ప్రోయాక్టివ్ ఆఫ్' : '🔕 Proactive Paused'}
                </span>
              )}
            {isAuthenticated && onUpdatePreferences && (
              <button
                type="button"
                className="companion-prefs-toggle-btn"
                data-testid="toggle-companion-prefs-btn"
                aria-expanded={prefsOpen}
                onClick={() => setPrefsOpen((prev) => !prev)}
              >
                {isTeluguUi ? '⚙️ అమరికలు' : '⚙️ Guidance'}
              </button>
            )}
            {!isAuthenticated && (
              <span className="companion-demo-pill">
                {isTeluguUi ? 'డెమో మోడ్' : 'Guest / Demo Mode'}
              </span>
            )}
          </div>
          <p className="companion-greeting-text">{greetingText}</p>
          {brief?.proactive_decision?.should_surface &&
            brief.proactive_decision.primary_opportunity?.why_recommended && (
              <div className="companion-why-badge" data-testid="proactive-why-recommended">
                <span>
                  💡 <strong>{isTeluguUi ? 'సూచన కారణం:' : 'Why this focus:'}</strong>{' '}
                  {brief.proactive_decision.primary_opportunity.why_recommended}
                </span>
              </div>
            )}
          {prefsOpen && isAuthenticated && onUpdatePreferences && (
            <div className="companion-prefs-panel" data-testid="companion-prefs-panel">
              <div className="companion-prefs-grid">
                <label className="companion-pref-field">
                  <input
                    type="checkbox"
                    data-testid="pref-proactive-opt-in"
                    checked={optIn}
                    onChange={(e) => setOptIn(e.target.checked)}
                  />
                  <span>{isTeluguUi ? 'ప్రోయాక్టివ్ సూచనలు' : 'Proactive guidance'}</span>
                </label>
                <label className="companion-pref-field">
                  <span>{isTeluguUi ? 'సూచనల తరచుదనం:' : 'Frequency:'}</span>
                  <select
                    data-testid="pref-proactive-frequency"
                    value={frequency}
                    onChange={(e) => setFrequency(e.target.value as 'low' | 'balanced' | 'high')}
                  >
                    <option value="low">{isTeluguUi ? 'తక్కువ' : 'Low'}</option>
                    <option value="balanced">{isTeluguUi ? 'సమతుల్య' : 'Balanced'}</option>
                    <option value="high">{isTeluguUi ? 'చురుకుగా' : 'Frequent'}</option>
                  </select>
                </label>
                <label className="companion-pref-field">
                  <span>{isTeluguUi ? 'మాధ్యమం:' : 'Mode:'}</span>
                  <select
                    data-testid="pref-interaction-mode"
                    value={interactionMode}
                    onChange={(e) => setInteractionMode(e.target.value as 'voice' | 'text' | 'mixed')}
                  >
                    <option value="mixed">{isTeluguUi ? 'వాయిస్ & టెక్స్ట్' : 'Voice & Text'}</option>
                    <option value="voice">{isTeluguUi ? 'వాయిస్ ప్రధానం' : 'Voice first'}</option>
                    <option value="text">{isTeluguUi ? 'టెక్స్ట్ ప్రధానం' : 'Text first'}</option>
                  </select>
                </label>
                <label className="companion-pref-field">
                  <span>{isTeluguUi ? 'ప్రశాంత సమయం:' : 'Quiet hours:'}</span>
                  <select
                    data-testid="pref-quiet-hours"
                    value={quietPreset}
                    onChange={(e) => setQuietPreset(e.target.value)}
                  >
                    <option value="off">{isTeluguUi ? 'లేవు' : 'Off'}</option>
                    <option value="night">{isTeluguUi ? 'రాత్రి (22:00-07:00)' : 'Night (22:00-07:00)'}</option>
                    <option value="afternoon">{isTeluguUi ? 'మధ్యాహ్నం (13:00-15:00)' : 'Afternoon (13:00-15:00)'}</option>
                    {quietPreset === 'custom' && (
                      <option value="custom">{isTeluguUi ? 'కస్టమ్' : 'Custom kept'}</option>
                    )}
                  </select>
                </label>
              </div>
              <div className="companion-prefs-actions">
                <button
                  type="button"
                  className="companion-task-start-btn"
                  data-testid="save-companion-prefs-btn"
                  disabled={isSavingPrefs}
                  onClick={async () => {
                    const payload: UpdateProactivePreferencesRequest = {
                      proactive_opt_in: optIn,
                      proactive_frequency: frequency,
                      preferred_interaction_mode: interactionMode,
                    };
                    if (quietPreset === 'off') {
                      payload.quiet_hours_start = null;
                      payload.quiet_hours_end = null;
                    } else if (quietPreset === 'night') {
                      payload.quiet_hours_start = 22;
                      payload.quiet_hours_end = 7;
                    } else if (quietPreset === 'afternoon') {
                      payload.quiet_hours_start = 13;
                      payload.quiet_hours_end = 15;
                    }
                    await onUpdatePreferences(payload);
                    setPrefsOpen(false);
                  }}
                >
                  {isSavingPrefs
                    ? isTeluguUi
                      ? 'సేవ్ చేస్తోంది...'
                      : 'Saving...'
                    : isTeluguUi
                    ? '✓ సేవ్ చేయండి'
                    : '✓ Save Preferences'}
                </button>
              </div>
            </div>
          )}
          {brief?.learning_objective?.next_action_label && (
            <div className="companion-objective-line" data-testid="companion-learning-objective">
              <span>
                🧭 <strong>{brief.learning_objective.objective_title || (isTeluguUi ? 'ప్రస్తుత అభ్యాస లక్ష్యం' : 'Learning Focus')}:</strong>{' '}
                {brief.learning_objective.next_action_label}
              </span>
            </div>
          )}
          {brief?.outcome_summary?.summary_text && (
            <div className="companion-objective-line" data-testid="companion-outcome-summary">
              <span>
                ✅ {brief.outcome_summary.summary_text}
              </span>
            </div>
          )}
          {brief?.exam_readiness_summary?.readiness_band && (
            <div className="companion-objective-line" data-testid="companion-exam-readiness">
              <span>
                🎓 <strong>{isTeluguUi ? 'పరీక్ష సిద్ధత' : 'Exam Readiness'}:</strong>{' '}
                {brief.exam_readiness_summary.evaluated_topics ?? 0}/{brief.exam_readiness_summary.total_syllabus_topics ?? 0}{' '}
                {isTeluguUi ? 'అంశాలు మూల్యాంకనం' : 'topics assessed'} (Practice readiness)
              </span>
            </div>
          )}
          {brief?.active_mock_exam && brief.active_mock_exam.status === 'in_progress' && (
            <div className="companion-objective-line" data-testid="companion-active-mock">
              <span>
                ⏱️ <strong>{isTeluguUi ? 'కొనసాగుతున్న మాక్ పరీక్ష' : 'Active Mock Exam'}:</strong>{' '}
                Q{(brief.active_mock_exam.current_question?.question_number ?? (brief.active_mock_exam.questions_answered ?? 0) + 1)}/
                {brief.active_mock_exam.questions_total ?? 0}{' '}
                • {Math.max(1, Math.ceil((brief.active_mock_exam.remaining_seconds ?? 0) / 60))}m left
              </span>
            </div>
          )}
        </div>
      </div>

      {brief?.active_goal && (
        <div className="companion-goal-strip" data-testid="companion-goal-strip">
          <div className="companion-goal-info">
            <span className="companion-goal-title">
              🎯 {brief.active_goal.title}
            </span>
            <span className="companion-goal-count" data-testid="companion-goal-progress">
              {isTeluguUi
                ? `${brief.active_goal.completed_milestones}/${brief.active_goal.total_milestones} మైలురాళ్ళు`
                : `${brief.active_goal.completed_milestones}/${brief.active_goal.total_milestones} milestones`}
            </span>
            {(brief.active_goal.focus_milestone?.topic_title || brief.active_goal.next_milestone?.topic_title) && (
              <span className="companion-goal-next">
                • {isTeluguUi ? 'తదుపరి:' : 'Next:'}{' '}
                {brief.active_goal.focus_milestone?.topic_title || brief.active_goal.next_milestone?.topic_title}
              </span>
            )}
          </div>
          {brief.active_goal.awaiting_confirmation && onConfirmGoal && (
            <button
              type="button"
              className="companion-goal-confirm-btn"
              data-testid="confirm-goal-btn"
              disabled={isConfirmingGoal}
              onClick={() => onConfirmGoal(brief.active_goal!.plan_id)}
            >
              {isConfirmingGoal
                ? isTeluguUi
                  ? 'నిర్ధారిస్తోంది...'
                  : 'Confirming...'
                : isTeluguUi
                ? '✓ ప్లాన్ ప్రారంభించు'
                : '✓ Confirm Plan'}
            </button>
          )}
        </div>
      )}

      {brief?.continuity_summary && (
        <div className="companion-continuity-strip" data-testid="companion-continuity-strip">
          <div className="companion-continuity-points">
            {brief.continuity_summary.last_learned_topic && (
              <span>
                🕒 {isTeluguUi ? 'మునుపటి అంశం:' : 'Previously studied:'}{' '}
                <strong>{brief.continuity_summary.last_learned_topic}</strong>
              </span>
            )}
            {brief.continuity_summary.attention_concept && (
              <span>
                🎯 {isTeluguUi ? 'దృష్టి పెట్టాల్సింది:' : 'Needs attention:'}{' '}
                <strong>{brief.continuity_summary.attention_concept}</strong>
              </span>
            )}
            {brief.continuity_summary.helpful_strategy_label && (
              <span>
                ✨ {isTeluguUi ? 'సహాయపడిన విధానం:' : 'Helpful approach:'}{' '}
                <strong>{brief.continuity_summary.helpful_strategy_label}</strong>
              </span>
            )}
            {brief.continuity_summary.improvement_highlight && (
              <span className="companion-continuity-gain">
                📈 {brief.continuity_summary.improvement_highlight}
              </span>
            )}
          </div>
          <button
            type="button"
            className="companion-task-start-btn"
            data-testid="continuity-resume-btn"
            onClick={() =>
              onSelectSuggestion({
                id: 'continuity_resume',
                label: isTeluguUi ? 'కొనసాగిద్దాం' : "Let's continue",
                prompt:
                  brief.continuity_summary?.continue_prompt ||
                  (isTeluguUi ? 'కొనసాగిద్దాం.' : "Let's continue."),
                action_type: 'continuity',
                topic_id: brief.proactive_action?.topic_id || undefined,
              })
            }
          >
            {isTeluguUi ? 'కొనసాగిద్దాం' : "Let's continue"}
          </button>
        </div>
      )}

      {brief?.proactive_tasks && brief.proactive_tasks.length > 0 && (
        <div className="companion-tasks-strip" data-testid="proactive-tasks-strip">
          {brief.proactive_tasks.slice(0, 2).map((task) => {
            const taskTitle = isTeluguUi ? (task.title_te || task.title) : (task.title_en || task.title);
            const taskReason = isTeluguUi ? (task.reason_te || task.reason) : (task.reason_en || task.reason);
            const isBusy = busyTaskId === task.task_id;
            return (
              <div key={task.task_id} className="companion-task-row" data-testid={`proactive-task-${task.task_id}`}>
                <div className="companion-task-copy">
                  <strong>{taskTitle}</strong>
                  <span>{taskReason}</span>
                </div>
                <div className="companion-task-actions">
                  {onStartTask && (
                    <button
                      type="button"
                      className="companion-task-start-btn"
                      data-testid={`task-start-btn-${task.task_id}`}
                      disabled={isBusy}
                      onClick={() => onStartTask(task)}
                    >
                      {task.status === 'active'
                        ? (isTeluguUi ? 'కొనసాగించు' : 'Resume')
                        : (isTeluguUi ? 'ప్రారంభించు' : 'Start')}
                    </button>
                  )}
                  {onSnoozeTask && (
                    <button
                      type="button"
                      className="companion-task-sec-btn"
                      data-testid={`task-snooze-btn-${task.task_id}`}
                      disabled={isBusy}
                      onClick={() => onSnoozeTask(task.task_id, 60)}
                    >
                      {isTeluguUi ? 'తర్వాత (1గం)' : 'Snooze 1h'}
                    </button>
                  )}
                  {onSnoozeTask && (
                    <button
                      type="button"
                      className="companion-task-sec-btn"
                      data-testid={`task-defer-tomorrow-btn-${task.task_id}`}
                      disabled={isBusy}
                      onClick={() => onSnoozeTask(task.task_id, 1440)}
                    >
                      {isTeluguUi ? 'రేపు' : 'Tomorrow'}
                    </button>
                  )}
                  {onDismissTask && (
                    <button
                      type="button"
                      className="companion-task-sec-btn"
                      data-testid={`task-dismiss-btn-${task.task_id}`}
                      disabled={isBusy}
                      onClick={() => onDismissTask(task.task_id)}
                      aria-label={isTeluguUi ? 'తొలగించు' : 'Dismiss'}
                    >
                      {isTeluguUi ? 'విస్మరించు' : 'Dismiss'}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {brief?.pending_activity?.question_preview && (
        <div className="companion-pending-preview">
          <strong>{isTeluguUi ? 'గత ప్రశ్న:' : 'Previous question:'}</strong>{' '}
          {brief.pending_activity.question_preview}
        </div>
      )}

      <div className="companion-suggestion-chips" role="group" aria-label="Suggested learning actions">
        {prompts.map((item) => (
          <button
            key={item.id}
            type="button"
            className="companion-chip-btn"
            data-testid={`proactive-chip-${item.id}`}
            onClick={() => onSelectSuggestion(item)}
          >
            {item.label}
          </button>
        ))}
      </div>
    </div>
  );
};

interface ContextualLearningBarProps {
  response: TutorTurnResponse;
  isTeluguUi: boolean;
  onQuickAnswer: (answerText: string) => Promise<void>;
  onSelectFollowupAction: (action: CompanionSuggestedAction) => void;
  isSubmitting?: boolean;
}

export const ContextualLearningBar: React.FC<ContextualLearningBarProps> = ({
  response,
  isTeluguUi,
  onQuickAnswer,
  onSelectFollowupAction,
  isSubmitting = false,
}) => {
  const [quizAnswer, setQuizAnswer] = useState('');

  const ctx: CompanionTurnContext | undefined | null = response.companion_context;
  const inferredMode =
    ctx?.ui_mode ||
    (response.quiz_question
      ? 'quiz'
      : response.evaluation_result
      ? response.evaluation_result.is_correct
        ? 'evaluation'
        : 'remediation'
      : 'explanation');

  const modeLabels: Record<string, { en: string; te: string }> = {
    quiz: { en: '📝 Interactive Quiz Mode', te: '📝 ఇంటరాక్టివ్ క్విజ్' },
    evaluation: { en: '🎯 Evaluation & Mastery Update', te: '🎯 మూల్యాంకనం' },
    remediation: { en: '💡 Step-by-Step Remediation', te: '💡 కాన్సెప్ట్ పునశ్చరణ' },
    revision: { en: '🔁 Guided Revision', te: '🔁 అభ్యాస పునశ్చరణ' },
    planning: { en: '📅 Adaptive Study Plan', te: '📅 స్టడీ ప్లాన్' },
    mentorship: { en: '🌟 Learning Check-In', te: '🌟 అభ్యాస మార్గదర్శకత్వం' },
    explanation: { en: '📖 Visual & Concept Studio', te: '📖 భావన వివరణ' },
  };
  const modeInfo = modeLabels[inferredMode] || modeLabels.explanation;

  const handleQuizSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = quizAnswer.trim();
    if (!trimmed || isSubmitting) return;
    setQuizAnswer('');
    await onQuickAnswer(trimmed);
  };

  return (
    <div className="contextual-stage-footer" data-testid="contextual-learning-surface">
      <div className="contextual-mode-bar">
        <span className="companion-mode-pill" data-testid="companion-ui-mode">
          {isTeluguUi ? modeInfo.te : modeInfo.en}
        </span>
        {ctx?.adaptive_recommendation?.difficulty && (
          <span className="companion-diff-note" data-testid="turn-adaptive-note">
            {isTeluguUi ? 'సూచించిన క్లిష్టత:' : 'Recommended difficulty:'}{' '}
            <strong>{ctx.adaptive_recommendation.difficulty}</strong>
          </span>
        )}
        {ctx?.strategy_adapted && (
          <span className="companion-strategy-pill" data-testid="strategy-adapted-pill">
            {isTeluguUi ? '🔄 కొత్త వివరణ విధానం' : '🔄 Adapted Teaching Strategy'}
          </span>
        )}
        {ctx?.has_image_attachment && (
          <span className="companion-diff-note" data-testid="multimodal-context-badge">
            {ctx.multimodal_context?.clarification_needed
              ? isTeluguUi
                ? '📷 మరింత స్పష్టమైన ఫోటో అవసరం'
                : '📷 Clearer photo needed to verify handwriting'
              : ctx.multimodal_context?.visual_mode === 'handwritten_solution'
              ? isTeluguUi
                ? '📷 చేతిరాత పరిష్కారం పరిశీలించబడింది'
                : '📷 Handwritten solution analyzed'
              : isTeluguUi
              ? '📷 చిత్రం ఆధారిత వివరణ'
              : '📷 Visual context included'}
          </span>
        )}
        {ctx?.active_goal && (
          <span className="companion-diff-note" data-testid="turn-goal-pill">
            🎯 {ctx.active_goal.completed_milestones}/{ctx.active_goal.total_milestones}{' '}
            {ctx.active_goal.awaiting_confirmation
              ? isTeluguUi
                ? '(నిర్ధారణ అవసరం)'
                : '(Awaiting Confirmation)'
              : isTeluguUi
              ? 'మైలురాళ్ళు'
              : 'milestones'}
          </span>
        )}
      </div>

      {inferredMode === 'quiz' && response.quiz_question && (
        <form onSubmit={handleQuizSubmit} className="quiz-quick-reply-form" data-testid="quiz-answer-form">
          <input
            type="text"
            className="quiz-answer-input"
            data-testid="quiz-quick-answer-input"
            value={quizAnswer}
            onChange={(e) => setQuizAnswer(e.target.value)}
            placeholder={
              isTeluguUi
                ? 'మీ సమాధానం ఇక్కడ టైప్ చేయండి లేదా మైక్‌తో చెప్పండి...'
                : 'Type your quiz answer here, speak, or attach your notebook solution...'
            }
            disabled={isSubmitting}
          />
          <button
            type="submit"
            className="btn btn-primary"
            data-testid="quiz-quick-answer-submit"
            disabled={!quizAnswer.trim() || isSubmitting}
          >
            {isTeluguUi ? 'సమాధానం పంపండి' : 'Submit Answer'}
          </button>
        </form>
      )}

      {ctx?.multimodal_context?.clarification_needed && (
        <div
          className="alert-box"
          role="status"
          data-testid="multimodal-clarification-notice"
          style={{ marginTop: '0.5rem', background: '#fffbeb', border: '1px solid #fde68a', color: '#92400e' }}
        >
          {isTeluguUi
            ? 'మీ చేతిరాత లేదా చిత్రంలోని కొన్ని అక్షరాలు స్పష్టంగా లేవు — దయచేసి మరింత స్పష్టమైన ఫోటో అప్‌లోడ్ చేయండి లేదా దశను టైప్ చేయండి.'
            : 'Some handwritten symbols or steps were unclear in the photo — please snap a clearer photo or type the missing step before we score it.'}
        </div>
      )}

      {ctx?.proactive_followup && (
        <div className="proactive-followup-bar" data-testid="proactive-followup-bar">
          <span className="followup-text">💡 {ctx.proactive_followup}</span>
          {ctx.suggested_actions && ctx.suggested_actions.length > 0 && (
            <div className="companion-suggestion-chips">
              {ctx.suggested_actions.map((act) => (
                <button
                  key={act.id}
                  type="button"
                  className="companion-chip-btn"
                  data-testid={`followup-chip-${act.id}`}
                  onClick={() => onSelectFollowupAction(act)}
                  disabled={isSubmitting}
                >
                  {act.label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
