import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  getProgressSummary,
  getTopicProgressList,
  getMisconceptions,
  getRevisionSchedule,
  ProgressSummaryResponse,
  TopicProgressItem,
  MisconceptionsResponse,
  RevisionScheduleResponse,
  StudentAuthContext,
} from '../services/api';
import {
  DashboardLang,
  formatDifficultyLabel,
  formatEvidenceLevel,
  formatMasteryStatusLabel,
  formatTrendLabel,
  getDashboardCopy,
  getSuggestedActionText,
  resolveDashboardLanguage,
} from './dashboard/dashboardI18n';

interface StudentProgressDashboardProps {
  auth?: StudentAuthContext;
  preferredLanguage?: string;
  onSelectTopicForPractice?: (topicId: string, topicTitle: string) => void;
  onStartAdaptiveQuiz?: (topicId: string, topicTitle: string, recommendedDifficulty?: string) => void;
  onBackToTutor?: () => void;
}

const STATUS_BADGE_STYLES: Record<string, { bg: string; color: string; border: string }> = {
  strong: { bg: '#dcfce7', color: '#166534', border: '#86efac' },
  developing: { bg: '#fef3c7', color: '#92400e', border: '#fcd34d' },
  weak: { bg: '#fee2e2', color: '#991b1b', border: '#fca5a5' },
  insufficient_evidence: { bg: '#e0f2fe', color: '#075985', border: '#7dd3fc' },
  not_started: { bg: '#f1f5f9', color: '#475569', border: '#cbd5e1' },
};

const DIFFICULTY_STYLES: Record<string, { bg: string; color: string; border: string }> = {
  easy: { bg: '#dcfce7', color: '#166534', border: '#86efac' },
  medium: { bg: '#fef3c7', color: '#92400e', border: '#fcd34d' },
  challenging: { bg: '#ede9fe', color: '#5b21b6', border: '#c4b5fd' },
};

const TREND_STYLES: Record<string, { bg: string; color: string }> = {
  improving: { bg: '#ecfdf5', color: '#047857' },
  declining: { bg: '#fff1f2', color: '#be123c' },
  stable: { bg: '#f1f5f9', color: '#334155' },
  insufficient_data: { bg: '#f8fafc', color: '#64748b' },
};

export const StudentProgressDashboard: React.FC<StudentProgressDashboardProps> = ({
  auth,
  preferredLanguage,
  onSelectTopicForPractice,
  onStartAdaptiveQuiz,
  onBackToTutor,
}) => {
  const [summary, setSummary] = useState<ProgressSummaryResponse | null>(null);
  const [topicList, setTopicList] = useState<TopicProgressItem[]>([]);
  const [misconceptions, setMisconceptions] = useState<MisconceptionsResponse | null>(null);
  const [revisionSchedule, setRevisionSchedule] = useState<RevisionScheduleResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<{ message: string; isAuthError: boolean } | null>(null);
  const [activeTab, setActiveTab] = useState<'overview' | 'syllabus' | 'misconceptions' | 'revision'>('overview');
  const [subjectFilter, setSubjectFilter] = useState<string>('all');
  const [lang, setLang] = useState<DashboardLang>(() => resolveDashboardLanguage(preferredLanguage));
  const requestSeqRef = useRef(0);

  useEffect(() => {
    if (preferredLanguage) {
      setLang(resolveDashboardLanguage(preferredLanguage));
    }
  }, [preferredLanguage]);

  const authToken = auth?.token;
  const authCsrf = auth?.csrfToken;

  const fetchProgressData = useCallback(async () => {
    const reqId = ++requestSeqRef.current;
    setLoading(true);
    setError(null);

    const authArg: StudentAuthContext | undefined =
      authToken || authCsrf ? { token: authToken, csrfToken: authCsrf } : undefined;

    try {
      const [summaryRes, topicsRes, miscRes, revRes] = await Promise.allSettled([
        getProgressSummary(authArg),
        getTopicProgressList(authArg),
        getMisconceptions(undefined, authArg),
        getRevisionSchedule(authArg),
      ]);

      if (reqId !== requestSeqRef.current) return;

      if (summaryRes.status === 'rejected') {
        const err: any = summaryRes.reason;
        const msg = err?.detail || err?.message || 'Failed to load student progress';
        setError({
          message: msg,
          isAuthError: err?.status === 401 || err?.status === 403,
        });
        return;
      }

      setSummary(summaryRes.value);
      if (!preferredLanguage && summaryRes.value.preferred_language) {
        setLang(resolveDashboardLanguage(summaryRes.value.preferred_language));
      }

      if (topicsRes.status === 'fulfilled') {
        setTopicList(topicsRes.value.topics || []);
      } else {
        setTopicList([]);
      }

      if (miscRes.status === 'fulfilled') {
        setMisconceptions(miscRes.value);
      }
      if (revRes.status === 'fulfilled') {
        setRevisionSchedule(revRes.value);
      }
    } catch (err: any) {
      if (reqId !== requestSeqRef.current) return;
      setError({
        message: err?.detail || err?.message || 'Failed to load student progress',
        isAuthError: err?.status === 401 || err?.status === 403,
      });
    } finally {
      if (reqId === requestSeqRef.current) {
        setLoading(false);
      }
    }
  }, [authToken, authCsrf, preferredLanguage]);

  useEffect(() => {
    fetchProgressData();
  }, [fetchProgressData]);

  const copy = getDashboardCopy(lang);

  const getMasteryColor = (score: number): string => {
    if (score >= 0.8) return '#15803d';
    if (score >= 0.6) return '#b45309';
    return '#b91c1c';
  };

  const renderStatusBadge = (t: TopicProgressItem) => {
    const resolved = formatMasteryStatusLabel(
      t.knowledge_status,
      t.status,
      t.evaluated_questions,
      lang
    );
    const style = STATUS_BADGE_STYLES[resolved.key] || STATUS_BADGE_STYLES.not_started;
    return (
      <span
        className="spd-pill"
        data-testid={`topic-status-${t.topic_id}`}
        style={{
          background: style.bg,
          color: style.color,
          border: `1px solid ${style.border}`,
        }}
      >
        {resolved.label}
      </span>
    );
  };

  const handleLaunchAdaptiveQuiz = (topicId: string, topicTitle: string, difficulty?: string) => {
    if (onStartAdaptiveQuiz) {
      onStartAdaptiveQuiz(topicId, topicTitle, difficulty);
    } else if (onSelectTopicForPractice) {
      onSelectTopicForPractice(topicId, topicTitle);
    }
  };

  if (loading) {
    return (
      <div
        className="spd-dashboard spd-card"
        role="status"
        aria-busy="true"
        data-testid="dashboard-loading"
      >
        <div style={{ textAlign: 'center', padding: '1rem 0 0.5rem' }}>
          <h3 style={{ fontSize: '1.15rem', color: '#0f172a', marginBottom: '0.35rem' }}>
            {copy.loadingTitle}
          </h3>
          <p style={{ color: '#475569', fontSize: '0.9rem' }}>{copy.loadingSub}</p>
        </div>
        <div className="spd-kpi-grid" aria-hidden="true">
          {[0, 1, 2, 3].map((idx) => (
            <div key={idx} className="spd-card" style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
              <div className="spd-skeleton-block" style={{ width: '55%', height: '14px' }} />
              <div className="spd-skeleton-block" style={{ width: '40%', height: '28px' }} />
              <div className="spd-skeleton-block" style={{ width: '80%', height: '10px' }} />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div
        role="alert"
        data-testid="dashboard-error"
        style={{
          padding: '2rem',
          textAlign: 'center',
          background: '#fff1f2',
          borderRadius: '16px',
          border: '1px solid #fecdd3',
        }}
      >
        <div style={{ fontSize: '2rem', marginBottom: '0.5rem' }} aria-hidden="true">⚠️</div>
        <h3 style={{ color: '#9f1239', marginBottom: '0.5rem' }}>{copy.errorTitle}</h3>
        <p style={{ color: '#be123c', fontSize: '0.92rem', marginBottom: '0.75rem' }}>
          {error.message}
        </p>
        {error.isAuthError && (
          <p style={{ color: '#881337', fontSize: '0.85rem', marginBottom: '1rem' }}>
            {copy.authErrorHint}
          </p>
        )}
        <button
          type="button"
          onClick={fetchProgressData}
          className="spd-btn-primary"
        >
          {copy.tryAgain}
        </button>
      </div>
    );
  }

  if (!summary) return null;

  const questionsAnswered = summary.questions_answered ?? summary.total_practice_count;
  const evaluatedQuestions = summary.evaluated_questions;
  const hasExplicitSufficiencyFlag = summary.has_sufficient_evidence !== undefined;
  const isInsufficientOverall =
    (hasExplicitSufficiencyFlag && !summary.has_sufficient_evidence) ||
    (evaluatedQuestions !== undefined && evaluatedQuestions < 3);
  const isEmptyHistory = summary.topics_attempted === 0 && questionsAnswered === 0;

  const kpTotals = summary.knowledge_profile?.totals;
  const repeatedMiscByTopic = new Map<string, number>();
  (summary.knowledge_profile?.repeated_misconceptions || []).forEach((rm) => {
    repeatedMiscByTopic.set(rm.topic_id, Math.max(repeatedMiscByTopic.get(rm.topic_id) || 0, rm.occurrence_count || 1));
  });
  const decliningTopicIds = new Set(
    (summary.knowledge_profile?.declining_topics || []).map((t) => t.topic_id)
  );
  const revisionDueIds = new Set(
    (summary.knowledge_profile?.revision_due_topics || []).map((t) => t.topic_id)
  );

  const adaptiveRec = summary.adaptive_recommendation;
  const adaptiveMatchedTopic = adaptiveRec?.topic_id
    ? topicList.find((t) => t.topic_id === adaptiveRec.topic_id)
    : undefined;
  const adaptiveDisplayTitle =
    adaptiveRec?.topic_title ||
    adaptiveMatchedTopic?.chapter_title ||
    topicList[0]?.chapter_title ||
    '';
  const adaptiveDisplayTelugu = adaptiveMatchedTopic?.chapter_title_telugu;
  const adaptiveDiffKey = (adaptiveRec?.difficulty || 'easy').toLowerCase();
  const adaptiveDiffStyle = DIFFICULTY_STYLES[adaptiveDiffKey] || DIFFICULTY_STYLES.easy;

  const subjects = Array.from(new Set(topicList.map((t) => t.subject_name))).filter(Boolean);
  const filteredTopics =
    subjectFilter === 'all' ? topicList : topicList.filter((t) => t.subject_name === subjectFilter);

  const weakTopicIds = new Set(summary.weak_topics.map((wt) => wt.topic_id));
  const topicById = new Map(topicList.map((t) => [t.topic_id, t]));
  const overviewTopicCards = topicList.filter(
    (t) =>
      !weakTopicIds.has(t.topic_id) &&
      (t.practice_count > 0 ||
        (t.evaluated_questions ?? 0) > 0 ||
        (t.knowledge_status && t.knowledge_status !== 'not_started'))
  );

  const renderTopicMasteryCard = (t: TopicProgressItem) => {
    const statusInfo = formatMasteryStatusLabel(
      t.knowledge_status,
      t.status,
      t.evaluated_questions,
      lang
    );
    const hasCalibrated =
      t.calibrated_mastery !== undefined && t.calibrated_mastery !== null;
    const hasLegacyScore =
      t.calibrated_mastery === undefined &&
      t.knowledge_status === undefined &&
      t.status !== 'not_started';
    const masteryPctDisplay = hasCalibrated
      ? `${Math.round(Number(t.calibrated_mastery) * 100)}%`
      : hasLegacyScore
      ? `${t.mastery_percentage}%`
      : copy.unavailableLabel;
    const numericScoreForColor = hasCalibrated
      ? Number(t.calibrated_mastery)
      : hasLegacyScore
      ? t.mastery_score
      : 0.5;
    const trendKey = t.trend || 'insufficient_data';
    const trendStyle = TREND_STYLES[trendKey] || TREND_STYLES.insufficient_data;
    const confPct =
      t.confidence_score !== undefined ? `${Math.round(t.confidence_score * 100)}%` : null;
    const repCount = t.repeated_misconception_count ?? repeatedMiscByTopic.get(t.topic_id) ?? 0;

    return (
      <div
        key={t.topic_id}
        className="spd-topic-row"
        data-testid={`topic-card-${t.topic_id}`}
        style={{
          background:
            statusInfo.key === 'strong'
              ? '#f0fdf4'
              : statusInfo.key === 'weak'
              ? '#fff1f2'
              : statusInfo.key === 'developing'
              ? '#fefce8'
              : '#ffffff',
        }}
      >
        <div style={{ flex: '1 1 280px', minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap', marginBottom: '0.3rem' }}>
            <span
              className="spd-pill"
              style={{ color: '#3730a3', background: '#eef2ff', border: '1px solid #c7d2fe' }}
            >
              {t.subject_name}
            </span>
            <strong style={{ fontSize: '0.95rem', color: '#0f172a' }}>{t.chapter_title}</strong>
            {t.chapter_title_telugu && (
              <span style={{ fontSize: '0.84rem', color: '#475569' }}>
                ({t.chapter_title_telugu})
              </span>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap', marginTop: '0.35rem' }}>
            {renderStatusBadge(t)}
            <span
              className="spd-pill"
              style={{ background: trendStyle.bg, color: trendStyle.color, border: '1px solid #e2e8f0' }}
            >
              {formatTrendLabel(trendKey, lang)}
            </span>
            {t.evidence_level && (
              <span
                className="spd-pill"
                style={{ background: '#f8fafc', color: '#334155', border: '1px solid #cbd5e1' }}
              >
                {formatEvidenceLevel(t.evidence_level, lang)}
                {confPct ? ` (${confPct})` : ''}
              </span>
            )}
            {repCount > 0 && (
              <span
                className="spd-pill"
                style={{ background: '#ffe4e6', color: '#9f1239', border: '1px solid #fecdd3' }}
              >
                🔁 {copy.repeatedMisconceptionLabel}
              </span>
            )}
            {(t.needs_revision || revisionDueIds.has(t.topic_id)) && (
              <span
                className="spd-pill"
                style={{ background: '#fef3c7', color: '#92400e', border: '1px solid #fde68a' }}
              >
                ⏰ {copy.revisionDueBadge}
              </span>
            )}
          </div>

          <div style={{ fontSize: '0.78rem', color: '#475569', marginTop: '0.4rem' }}>
            {copy.lastPracticedLabel}:{' '}
            {t.last_practiced_at
              ? new Date(t.last_practiced_at).toLocaleDateString()
              : copy.notPracticedYet}
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.9rem', flexWrap: 'wrap' }}>
          <div style={{ textAlign: 'right' }}>
            <div style={{ fontSize: '0.75rem', color: '#475569' }}>{copy.calibratedMasteryLabel}</div>
            <strong
              style={{
                fontSize: '0.95rem',
                color:
                  hasCalibrated || hasLegacyScore
                    ? getMasteryColor(numericScoreForColor)
                    : '#475569',
              }}
            >
              {masteryPctDisplay}
            </strong>
          </div>

          {onSelectTopicForPractice && (
            <button
              type="button"
              onClick={() => onSelectTopicForPractice(t.topic_id, t.chapter_title)}
              className="spd-btn-secondary"
              style={{ padding: '0.4rem 0.85rem', fontSize: '0.82rem' }}
            >
              {statusInfo.key === 'not_started' ? '▶️ Start' : '🔄 Practice'}
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <section
      className="spd-dashboard"
      aria-label="Student Learning Dashboard"
      data-testid="student-learning-dashboard"
    >
      {/* Top Bar */}
      <div className="spd-header">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
            {onBackToTutor && (
              <button
                type="button"
                onClick={onBackToTutor}
                className="spd-btn-secondary"
              >
                {copy.backToTutor}
              </button>
            )}
            <h2 style={{ fontSize: '1.35rem', fontWeight: 700, color: '#0f172a' }}>
              {copy.dashboardTitle}
            </h2>
          </div>
          <p style={{ color: '#475569', fontSize: '0.88rem', marginTop: '0.3rem' }}>
            {copy.studentLabel} <strong style={{ color: '#0f172a' }}>{summary.student_nickname}</strong> • {copy.classLabel} {summary.grade_or_year}{' '}
            {summary.group_stream ? `(${summary.group_stream})` : ''}
          </p>
        </div>

        <div className="spd-header-actions">
          <div className="spd-lang-switch" role="group" aria-label="Dashboard language">
            <button
              type="button"
              data-testid="lang-toggle-en"
              className={`spd-lang-btn ${lang === 'en' ? 'active' : ''}`}
              aria-pressed={lang === 'en'}
              onClick={() => setLang('en')}
            >
              {copy.langToggleEn}
            </button>
            <button
              type="button"
              data-testid="lang-toggle-te"
              className={`spd-lang-btn ${lang === 'te' ? 'active' : ''}`}
              aria-pressed={lang === 'te'}
              onClick={() => setLang('te')}
            >
              {copy.langToggleTe}
            </button>
          </div>
          <button
            type="button"
            onClick={fetchProgressData}
            className="spd-btn-secondary"
          >
            {copy.refresh}
          </button>
        </div>
      </div>

      {/* Empty History Guidance Banner */}
      {isEmptyHistory && (
        <div
          className="spd-card"
          data-testid="empty-history-state"
          style={{ background: '#f8fafc', borderColor: '#cbd5e1', textAlign: 'center' }}
        >
          <h3 style={{ fontSize: '1.1rem', color: '#0f172a', marginBottom: '0.4rem' }}>
            {copy.emptyHistoryTitle}
          </h3>
          <p style={{ color: '#475569', fontSize: '0.9rem', maxWidth: '620px', margin: '0 auto 1rem' }}>
            {copy.emptyHistoryBody}
          </p>
          {(adaptiveRec?.topic_id || topicList[0]?.topic_id) && (onStartAdaptiveQuiz || onSelectTopicForPractice) && (
            <button
              type="button"
              className="spd-btn-primary"
              onClick={() =>
                handleLaunchAdaptiveQuiz(
                  adaptiveRec?.topic_id || topicList[0].topic_id,
                  adaptiveDisplayTitle || topicList[0].chapter_title,
                  adaptiveRec?.difficulty || 'easy'
                )
              }
            >
              {copy.startFirstPractice}
            </button>
          )}
        </div>
      )}

      {/* Section A: Learning Overview KPI Cards (Mastery & Confidence Separated) */}
      <div className="spd-kpi-grid">
        {/* Overall Mastery / Evidence Gate */}
        <div className="spd-card" data-testid="kpi-overall-mastery">
          <div style={{ color: '#475569', fontSize: '0.8rem', fontWeight: 700, marginBottom: '0.45rem' }}>
            {copy.overallProgressLabel}
          </div>
          {isInsufficientOverall ? (
            <>
              <div style={{ marginBottom: '0.5rem' }}>
                <span
                  className="spd-pill"
                  data-testid="overall-insufficient-badge"
                  style={{ background: '#e0f2fe', color: '#075985', border: '1px solid #7dd3fc', fontSize: '0.85rem' }}
                >
                  {copy.insufficientEvidenceBadge}
                </span>
              </div>
              <div style={{ fontSize: '0.8rem', color: '#475569' }}>
                {copy.insufficientEvidenceNote} ({summary.topics_attempted}/{summary.total_curriculum_topics} topics)
              </div>
            </>
          ) : (
            <>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.45rem', marginBottom: '0.65rem', flexWrap: 'wrap' }}>
                <span style={{ fontSize: '2rem', fontWeight: 800, color: getMasteryColor(summary.overall_mastery) }}>
                  {summary.reliable_overall_mastery_percentage ?? summary.overall_mastery_percentage}%
                </span>
                <span style={{ fontSize: '0.82rem', color: '#475569' }}>
                  ({summary.topics_attempted}/{summary.total_curriculum_topics} topics)
                </span>
              </div>
              <div style={{ width: '100%', height: '8px', background: '#f1f5f9', borderRadius: '999px', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${Math.min(100, summary.reliable_overall_mastery_percentage ?? summary.overall_mastery_percentage)}%`,
                    height: '100%',
                    background: getMasteryColor(summary.overall_mastery),
                    borderRadius: '999px',
                  }}
                />
              </div>
            </>
          )}
        </div>

        {/* Topics Mastered + Needs Revision */}
        <div className="spd-card">
          <div style={{ color: '#475569', fontSize: '0.8rem', fontWeight: 700, marginBottom: '0.45rem' }}>
            {copy.topicsMasteredLabel}
          </div>
          <div style={{ fontSize: '2rem', fontWeight: 800, color: '#15803d', marginBottom: '0.2rem' }}>
            {kpTotals ? kpTotals.topics_strong : summary.topics_mastered} <span style={{ fontSize: '1.3rem' }} aria-hidden="true">🏆</span>
          </div>
          <div style={{ fontSize: '0.8rem', color: '#475569' }}>{copy.topicsMasteredSub}</div>
          <div style={{ marginTop: '0.4rem', fontSize: '0.8rem', fontWeight: 600, color: summary.topics_needing_revision > 0 ? '#b91c1c' : '#15803d' }}>
            {copy.needsRevisionLabel}: {summary.topics_needing_revision} {summary.topics_needing_revision > 0 ? '⚠️' : '✅'}
          </div>
        </div>

        {/* Questions Answered & Verified Accuracy */}
        <div className="spd-card" data-testid="kpi-accuracy-questions">
          <div style={{ color: '#475569', fontSize: '0.8rem', fontWeight: 700, marginBottom: '0.45rem' }}>
            {copy.questionsAnsweredLabel}
          </div>
          <div style={{ fontSize: '2rem', fontWeight: 800, color: '#3730a3', marginBottom: '0.2rem' }}>
            {questionsAnswered}
          </div>
          <div style={{ fontSize: '0.8rem', color: '#475569' }}>
            <strong>{copy.accuracyLabel}:</strong>{' '}
            {summary.overall_accuracy_percentage !== undefined && summary.overall_accuracy_percentage !== null
              ? `${summary.overall_accuracy_percentage}%`
              : copy.accuracyInsufficient}
          </div>
        </div>

        {/* Separate Evidence Confidence Card */}
        <div className="spd-card" data-testid="kpi-confidence">
          <div style={{ color: '#475569', fontSize: '0.8rem', fontWeight: 700, marginBottom: '0.45rem' }}>
            {copy.confidenceLabel}
          </div>
          <div style={{ fontSize: '1.15rem', fontWeight: 800, color: '#0f172a', marginBottom: '0.25rem' }}>
            {formatEvidenceLevel(summary.overall_evidence_level, lang)}
          </div>
          {summary.overall_confidence_score !== undefined && (
            <div style={{ fontSize: '0.9rem', fontWeight: 700, color: '#4338ca', marginBottom: '0.2rem' }}>
              {Math.round(summary.overall_confidence_score * 100)}%
            </div>
          )}
          <div style={{ fontSize: '0.78rem', color: '#475569' }}>{copy.confidenceSub}</div>
        </div>
      </div>

      {/* View Switcher Tabs */}
      <div className="spd-tabs" role="tablist" aria-label="Dashboard sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'overview'}
          onClick={() => setActiveTab('overview')}
          className={`spd-tab-btn ${activeTab === 'overview' ? 'active' : ''}`}
        >
          {copy.tabOverview}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'syllabus'}
          onClick={() => setActiveTab('syllabus')}
          className={`spd-tab-btn ${activeTab === 'syllabus' ? 'active' : ''}`}
        >
          {copy.tabSyllabus} ({topicList.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'misconceptions'}
          onClick={() => setActiveTab('misconceptions')}
          className={`spd-tab-btn ${activeTab === 'misconceptions' ? 'active' : ''}`}
        >
          {copy.tabMisconceptions} {misconceptions && misconceptions.total_active > 0 ? `(${misconceptions.total_active})` : ''}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'revision'}
          onClick={() => setActiveTab('revision')}
          className={`spd-tab-btn ${activeTab === 'revision' ? 'active' : ''}`}
        >
          {copy.tabRevision} {revisionSchedule && revisionSchedule.total_due > 0 ? `(${revisionSchedule.total_due} Due)` : ''}
        </button>
      </div>

      {/* Tab 1: Overview & Priorities */}
      {activeTab === 'overview' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Section D: Adaptive Quiz Recommendation */}
          {adaptiveRec && adaptiveRec.topic_id && (
            <div className="spd-adaptive-card" data-testid="adaptive-quiz-recommendation">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '0.85rem' }}>
                <div style={{ flex: '1 1 320px' }}>
                  <div style={{ fontSize: '0.82rem', fontWeight: 700, color: '#3730a3', textTransform: 'uppercase', letterSpacing: '0.03em' }}>
                    {copy.adaptiveTitle}
                  </div>
                  <h3 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#0f172a', margin: '0.3rem 0' }}>
                    {adaptiveDisplayTitle}
                    {adaptiveDisplayTelugu && (
                      <span style={{ fontSize: '0.95rem', fontWeight: 500, color: '#475569', marginLeft: '0.4rem' }}>
                        ({adaptiveDisplayTelugu})
                      </span>
                    )}
                  </h3>
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', margin: '0.5rem 0' }}>
                    <span
                      className="spd-pill"
                      data-testid="recommended-difficulty-pill"
                      style={{
                        background: adaptiveDiffStyle.bg,
                        color: adaptiveDiffStyle.color,
                        border: `1px solid ${adaptiveDiffStyle.border}`,
                      }}
                    >
                      {copy.recommendedDifficultyLabel}: {formatDifficultyLabel(adaptiveRec.difficulty, lang)}
                    </span>
                    <span
                      className="spd-pill"
                      data-testid="recommendation-confidence-pill"
                      style={{ background: '#ffffff', color: '#334155', border: '1px solid #cbd5e1' }}
                    >
                      {copy.evidenceConfidenceLabel}: {formatEvidenceLevel(adaptiveRec.evidence_level, lang)} ({Math.round(adaptiveRec.evidence_confidence * 100)}%)
                    </span>
                  </div>
                  <p style={{ fontSize: '0.88rem', color: '#1e293b', marginTop: '0.35rem' }}>
                    <strong>{copy.selectionReasonLabel}:</strong> {adaptiveRec.reason}
                  </p>
                </div>

                {(onStartAdaptiveQuiz || onSelectTopicForPractice) && (
                  <button
                    type="button"
                    data-testid="start-recommended-quiz-btn"
                    className="spd-btn-primary"
                    onClick={() =>
                      handleLaunchAdaptiveQuiz(
                        adaptiveRec.topic_id,
                        adaptiveDisplayTitle,
                        adaptiveRec.difficulty
                      )
                    }
                  >
                    {copy.startRecommendedQuiz}
                  </button>
                )}
              </div>
              <div className="spd-disclaimer" data-testid="difficulty-disclaimer">
                {copy.difficultyDisclaimer}
              </div>
            </div>
          )}

          {/* Section C: Weak Topics, Repeated Misconceptions & Revision */}
          {summary.weak_topics.length > 0 && (
            <div className="spd-card" style={{ background: '#fffbeb', borderColor: '#fde68a' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.45rem' }}>
                <span style={{ fontSize: '1.15rem' }} aria-hidden="true">⚠️</span>
                <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#92400e' }}>
                  {copy.focusTitle}
                </h3>
              </div>
              <p style={{ fontSize: '0.85rem', color: '#78350f', marginBottom: '0.9rem' }}>
                {copy.focusBody}
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
                {summary.weak_topics.map((t) => {
                  const enriched = topicById.get(t.topic_id);
                  const repMiscCount =
                    enriched?.repeated_misconception_count ??
                    repeatedMiscByTopic.get(t.topic_id) ??
                    0;
                  const isDeclining =
                    decliningTopicIds.has(t.topic_id) || enriched?.trend === 'declining';
                  const suggested = getSuggestedActionText(
                    {
                      statusKey: 'weak',
                      trend: isDeclining ? 'declining' : undefined,
                      needsRevision: t.needs_revision,
                      repeatedMisconceptions: repMiscCount,
                    },
                    lang
                  );
                  return (
                    <div
                      key={t.topic_id}
                      className="spd-topic-row"
                      style={{ background: '#ffffff', borderColor: '#fcd34d' }}
                    >
                      <div style={{ flex: '1 1 260px' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                          <span className="spd-pill" style={{ background: '#fef3c7', color: '#92400e', border: '1px solid #fde68a' }}>
                            {t.subject_name}
                          </span>
                          <strong style={{ fontSize: '0.95rem', color: '#0f172a' }}>{t.chapter_title}</strong>
                          {t.chapter_title_telugu && (
                            <span style={{ fontSize: '0.84rem', color: '#475569' }}>
                              ({t.chapter_title_telugu})
                            </span>
                          )}
                          {enriched?.knowledge_status && renderStatusBadge(enriched)}
                          {enriched?.trend && (
                            <span
                              className="spd-pill"
                              style={{
                                background: (TREND_STYLES[enriched.trend] || TREND_STYLES.insufficient_data).bg,
                                color: (TREND_STYLES[enriched.trend] || TREND_STYLES.insufficient_data).color,
                                border: '1px solid #e2e8f0',
                              }}
                            >
                              {formatTrendLabel(enriched.trend, lang)}
                            </span>
                          )}
                          {repMiscCount > 0 && (
                            <span className="spd-pill" style={{ background: '#ffe4e6', color: '#9f1239', border: '1px solid #fecdd3' }}>
                              🔁 {copy.repeatedMisconceptionLabel} ({repMiscCount}x)
                            </span>
                          )}
                        </div>
                        <div style={{ fontSize: '0.8rem', color: '#475569', marginTop: '0.3rem' }}>
                          Current Mastery: <strong style={{ color: '#b91c1c' }}>{t.mastery_percentage}%</strong> • Practiced {t.practice_count} time{t.practice_count !== 1 ? 's' : ''}
                        </div>
                        <div style={{ fontSize: '0.79rem', color: '#78350f', marginTop: '0.2rem' }}>
                          <strong>{copy.suggestedActionLabel}</strong> {suggested}
                        </div>
                      </div>

                      {onSelectTopicForPractice && (
                        <button
                          type="button"
                          onClick={() => onSelectTopicForPractice(t.topic_id, t.chapter_title)}
                          className="spd-btn-primary"
                          style={{ padding: '0.45rem 0.9rem', fontSize: '0.84rem' }}
                        >
                          {copy.practiceNow}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Section B (Part 1): Responsive Subject Mastery Chart */}
          {summary.subject_breakdown.length > 0 && (
            <div className="spd-card">
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a', marginBottom: '0.9rem' }}>
                {copy.subjectChartTitle}
              </h3>

              <div className="spd-chart-list" role="img" aria-label={copy.subjectChartAria}>
                {summary.subject_breakdown.map((s) => {
                  const pct = Math.max(0, Math.min(100, s.average_mastery_percentage));
                  return (
                    <div key={s.subject_id} className="spd-chart-row">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.88rem', gap: '0.5rem', flexWrap: 'wrap' }}>
                        <strong style={{ color: '#0f172a' }}>{s.subject_name}</strong>
                        <span style={{ color: '#475569', fontSize: '0.8rem' }}>
                          {s.topics_attempted}/{s.total_topics} attempted • <strong style={{ color: getMasteryColor(s.average_mastery) }}>{pct}%</strong>
                        </span>
                      </div>
                      <div style={{ width: '100%', height: '10px', background: '#f1f5f9', borderRadius: '999px', overflow: 'hidden' }}>
                        <div
                          style={{
                            width: `${pct}%`,
                            height: '100%',
                            background: getMasteryColor(s.average_mastery),
                            borderRadius: '999px',
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Section B (Part 2): Topic Mastery & Trends Snapshot */}
          {overviewTopicCards.length > 0 && (
            <div className="spd-card">
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a', marginBottom: '0.85rem' }}>
                {copy.topicMasterySnapshotTitle}
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {overviewTopicCards.map(renderTopicMasteryCard)}
              </div>
            </div>
          )}

          {/* Recent Activity Log */}
          {summary.recent_activity.length > 0 && (
            <div className="spd-card">
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a', marginBottom: '0.75rem' }}>
                {copy.recentActivityTitle}
              </h3>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                {summary.recent_activity.map((a) => (
                  <div
                    key={a.topic_id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      padding: '0.6rem 0.8rem',
                      background: '#f8fafc',
                      borderRadius: '8px',
                      fontSize: '0.85rem',
                      gap: '0.5rem',
                      flexWrap: 'wrap',
                    }}
                  >
                    <div>
                      <strong style={{ color: '#0f172a' }}>{a.chapter_title}</strong>{' '}
                      {a.chapter_title_telugu && (
                        <span style={{ color: '#475569' }}>({a.chapter_title_telugu})</span>
                      )}
                      <div style={{ fontSize: '0.76rem', color: '#64748b' }}>
                        {a.subject_name} • {copy.lastPracticedLabel}:{' '}
                        {a.last_practiced_at ? new Date(a.last_practiced_at).toLocaleString() : 'Recently'}
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <span style={{ fontWeight: 700, color: getMasteryColor(a.mastery_score) }}>
                        {a.mastery_percentage}%
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Tab 2: Full Curriculum Syllabus Topics */}
      {activeTab === 'syllabus' && (
        <div className="spd-card">
          <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={() => setSubjectFilter('all')}
              style={{
                padding: '0.35rem 0.85rem',
                borderRadius: '8px',
                border: '1px solid #cbd5e1',
                background: subjectFilter === 'all' ? '#4338ca' : '#ffffff',
                color: subjectFilter === 'all' ? '#ffffff' : '#334155',
                fontSize: '0.85rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              {copy.allSubjects}
            </button>
            {subjects.map((s) => (
              <button
                type="button"
                key={s}
                onClick={() => setSubjectFilter(s)}
                style={{
                  padding: '0.35rem 0.85rem',
                  borderRadius: '8px',
                  border: '1px solid #cbd5e1',
                  background: subjectFilter === s ? '#4338ca' : '#ffffff',
                  color: subjectFilter === s ? '#ffffff' : '#334155',
                  fontSize: '0.85rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                {s}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {filteredTopics.map(renderTopicMasteryCard)}
          </div>
        </div>
      )}

      {/* Tab 3: Diagnosed Misconceptions */}
      {activeTab === 'misconceptions' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <div className="spd-card">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.6rem' }}>
              <span style={{ fontSize: '1.2rem' }} aria-hidden="true">⚠️</span>
              <h3 style={{ fontSize: '1.08rem', fontWeight: 700, color: '#0f172a' }}>
                {copy.activeMisconceptionsTitle} ({misconceptions?.total_active ?? 0})
              </h3>
            </div>
            <p style={{ fontSize: '0.875rem', color: '#475569', marginBottom: '1rem' }}>
              {copy.activeMisconceptionsDesc}
            </p>

            {(!misconceptions || misconceptions.active_misconceptions.length === 0) ? (
              <div style={{ padding: '1.25rem', textAlign: 'center', background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '10px', color: '#166534', fontWeight: 600 }}>
                {copy.noActiveMisconceptions}
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
                {misconceptions.active_misconceptions.map((m) => (
                  <div
                    key={m.id}
                    style={{
                      border: '1px solid #fecdd3',
                      background: '#fff1f2',
                      borderRadius: '10px',
                      padding: '1rem',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.45rem',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '0.5rem' }}>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.25rem' }}>
                          <span className="spd-pill" style={{ background: '#ffe4e6', color: '#9f1239', border: '1px solid #fecdd3' }}>
                            {m.category.replace(/_/g, ' ').toUpperCase()}
                          </span>
                          <strong style={{ fontSize: '1rem', color: '#881337' }}>{m.title}</strong>
                        </div>
                        <div style={{ fontSize: '0.85rem', color: '#334155' }}>
                          Topic: <strong>{m.chapter_title}</strong> {m.chapter_title_telugu ? `(${m.chapter_title_telugu})` : ''}
                        </div>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
                        <span className="spd-pill" style={{ background: '#fecdd3', color: '#881337' }}>
                          Observed {m.occurrence_count}x
                        </span>
                        {onSelectTopicForPractice && (
                          <button
                            type="button"
                            onClick={() => onSelectTopicForPractice(m.topic_id, m.chapter_title)}
                            className="spd-btn-primary"
                            style={{ background: '#be123c', borderColor: '#9f1239', padding: '0.35rem 0.8rem', fontSize: '0.82rem' }}
                          >
                            {copy.targetPractice}
                          </button>
                        )}
                      </div>
                    </div>
                    <p style={{ fontSize: '0.86rem', color: '#334155', margin: '0.2rem 0' }}>
                      {m.description}
                    </p>
                    <div style={{ fontSize: '0.76rem', color: '#64748b' }}>
                      {copy.lastPracticedLabel}: {new Date(m.last_observed_at).toLocaleDateString()}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="spd-card">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.6rem' }}>
              <span style={{ fontSize: '1.2rem' }} aria-hidden="true">🏆</span>
              <h3 style={{ fontSize: '1.08rem', fontWeight: 700, color: '#0f172a' }}>
                {copy.resolvedMisconceptionsTitle} ({misconceptions?.total_resolved ?? 0})
              </h3>
            </div>
            <p style={{ fontSize: '0.875rem', color: '#475569', marginBottom: '1rem' }}>
              {copy.resolvedMisconceptionsDesc}
            </p>

            {(!misconceptions || misconceptions.resolved_misconceptions.length === 0) ? (
              <div style={{ padding: '1rem', textAlign: 'center', color: '#64748b', fontSize: '0.875rem' }}>
                {copy.noResolvedMisconceptions}
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {misconceptions.resolved_misconceptions.map((m) => (
                  <div
                    key={m.id}
                    style={{
                      border: '1px solid #bbf7d0',
                      background: '#f0fdf4',
                      borderRadius: '8px',
                      padding: '0.75rem 1rem',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '0.5rem',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                        <span style={{ color: '#15803d' }}>✓</span>
                        <strong style={{ fontSize: '0.95rem', color: '#166534' }}>{m.title}</strong>
                        <span style={{ fontSize: '0.8rem', color: '#475569' }}>({m.chapter_title})</span>
                      </div>
                      {m.resolution_evidence && (
                        <div style={{ fontSize: '0.76rem', color: '#15803d', marginTop: '0.2rem' }}>
                          {m.resolution_evidence}
                        </div>
                      )}
                    </div>
                    <div style={{ fontSize: '0.76rem', color: '#475569' }}>
                      Resolved: {m.resolved_at ? new Date(m.resolved_at).toLocaleDateString() : 'Recently'}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Tab 4: Spaced Repetition Review Schedule */}
      {activeTab === 'revision' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <div className="spd-card" style={{ background: '#eef2ff', borderColor: '#c7d2fe' }}>
            <h3 style={{ fontSize: '1.08rem', fontWeight: 700, color: '#3730a3', marginBottom: '0.45rem' }}>
              {copy.spacedRepetitionTitle}
            </h3>
            <p style={{ fontSize: '0.875rem', color: '#312e81', lineHeight: 1.5 }}>
              {copy.spacedRepetitionDesc}
            </p>
          </div>

          <div className="spd-card">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
              <span style={{ fontSize: '1.15rem' }} aria-hidden="true">⏰</span>
              <h3 style={{ fontSize: '1.08rem', fontWeight: 700, color: '#0f172a' }}>
                {copy.dueForReviewTitle} ({revisionSchedule?.total_due ?? 0})
              </h3>
            </div>

            {(!revisionSchedule || revisionSchedule.due_topics.length === 0) ? (
              <div style={{ padding: '1.25rem', textAlign: 'center', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '10px', color: '#475569' }}>
                {copy.allCaughtUp}
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {revisionSchedule.due_topics.map((t) => (
                  <div
                    key={t.topic_id}
                    className="spd-topic-row"
                    style={{ borderColor: '#fde68a', background: '#fffbeb' }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                        <strong style={{ fontSize: '0.95rem', color: '#92400e' }}>{t.chapter_title}</strong>
                        {t.chapter_title_telugu && (
                          <span style={{ fontSize: '0.84rem', color: '#78350f' }}>({t.chapter_title_telugu})</span>
                        )}
                        {t.days_overdue > 0 && (
                          <span className="spd-pill" style={{ background: '#fee2e2', color: '#991b1b' }}>
                            {t.days_overdue}d overdue
                          </span>
                        )}
                      </div>
                      <div style={{ fontSize: '0.8rem', color: '#78350f', marginTop: '0.25rem' }}>
                        Mastery: <strong>{t.mastery_percentage}%</strong> • Recall streak: <strong>{t.successful_recalls}</strong> • Target interval: <strong>{t.retention_interval_days}d</strong>
                      </div>
                    </div>

                    {onSelectTopicForPractice && (
                      <button
                        type="button"
                        onClick={() => onSelectTopicForPractice(t.topic_id, t.chapter_title)}
                        className="spd-btn-primary"
                        style={{ padding: '0.45rem 0.9rem', fontSize: '0.84rem' }}
                      >
                        {copy.reviewNow}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="spd-card">
            <h3 style={{ fontSize: '1.08rem', fontWeight: 700, color: '#0f172a', marginBottom: '0.75rem' }}>
              {copy.upcomingReviewsTitle} ({revisionSchedule?.total_upcoming ?? 0})
            </h3>

            {(!revisionSchedule || revisionSchedule.upcoming_topics.length === 0) ? (
              <div style={{ padding: '1rem', textAlign: 'center', color: '#64748b', fontSize: '0.875rem' }}>
                {copy.noUpcomingReviews}
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                {revisionSchedule.upcoming_topics.map((t) => (
                  <div
                    key={t.topic_id}
                    style={{
                      border: '1px solid #e2e8f0',
                      background: '#f8fafc',
                      borderRadius: '8px',
                      padding: '0.75rem 1rem',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      fontSize: '0.85rem',
                      flexWrap: 'wrap',
                      gap: '0.5rem',
                    }}
                  >
                    <div>
                      <strong style={{ color: '#0f172a' }}>{t.chapter_title}</strong>
                      <div style={{ fontSize: '0.76rem', color: '#475569' }}>
                        Streak: {t.successful_recalls} ({t.retention_interval_days}-day interval) • Mastery: {t.mastery_percentage}%
                      </div>
                    </div>
                    <div style={{ textAlign: 'right', fontSize: '0.8rem', color: '#334155' }}>
                      Due: {t.next_review_due_at ? new Date(t.next_review_due_at).toLocaleDateString() : 'TBD'}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
};

export default StudentProgressDashboard;
