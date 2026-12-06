import React, { useState, useEffect } from 'react';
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

interface StudentProgressDashboardProps {
  auth?: StudentAuthContext;
  onSelectTopicForPractice?: (topicId: string, topicTitle: string) => void;
  onBackToTutor?: () => void;
}

export const StudentProgressDashboard: React.FC<StudentProgressDashboardProps> = ({
  auth,
  onSelectTopicForPractice,
  onBackToTutor,
}) => {
  const [summary, setSummary] = useState<ProgressSummaryResponse | null>(null);
  const [topicList, setTopicList] = useState<TopicProgressItem[]>([]);
  const [misconceptions, setMisconceptions] = useState<MisconceptionsResponse | null>(null);
  const [revisionSchedule, setRevisionSchedule] = useState<RevisionScheduleResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'overview' | 'syllabus' | 'misconceptions' | 'revision'>('overview');
  const [subjectFilter, setSubjectFilter] = useState<string>('all');

  const fetchProgressData = async () => {
    setLoading(true);
    setError(null);
    try {
      const summaryRes = await getProgressSummary(auth);
      setSummary(summaryRes);

      const topicsRes = await getTopicProgressList(auth);
      setTopicList(topicsRes.topics || []);

      try {
        const miscRes = await getMisconceptions(undefined, auth);
        setMisconceptions(miscRes);
      } catch {
        // Graceful non-blocking degradation if endpoint or mock is unavailable
      }

      try {
        const revRes = await getRevisionSchedule(auth);
        setRevisionSchedule(revRes);
      } catch {
        // Graceful non-blocking degradation if endpoint or mock is unavailable
      }
    } catch (err: any) {
      setError(err?.detail || err?.message || 'Failed to load student progress');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchProgressData();
  }, [auth]);

  // Helpers for styling
  const getMasteryColor = (score: number): string => {
    if (score >= 0.8) return '#10b981'; // Green
    if (score >= 0.5) return '#f59e0b'; // Amber
    return '#ef4444'; // Red
  };

  const getStatusBadge = (status: string) => {
    switch (status) {
      case 'mastered':
        return <span style={{ background: '#dcfce7', color: '#15803d', padding: '0.2rem 0.6rem', borderRadius: '12px', fontSize: '0.75rem', fontWeight: 600 }}>Mastered 🏆</span>;
      case 'in_progress':
        return <span style={{ background: '#fef3c7', color: '#b45309', padding: '0.2rem 0.6rem', borderRadius: '12px', fontSize: '0.75rem', fontWeight: 600 }}>In Progress ⏳</span>;
      default:
        return <span style={{ background: '#f1f5f9', color: '#64748b', padding: '0.2rem 0.6rem', borderRadius: '12px', fontSize: '0.75rem', fontWeight: 600 }}>Not Started</span>;
    }
  };

  if (loading) {
    return (
      <div style={{ padding: '2.5rem', textAlign: 'center', background: '#ffffff', borderRadius: '16px', border: '1px solid #e2e8f0', boxShadow: '0 4px 12px rgba(0,0,0,0.05)' }}>
        <div style={{ fontSize: '2rem', marginBottom: '1rem', animation: 'spin 1s linear infinite' }}>⏳</div>
        <h3 style={{ fontSize: '1.2rem', color: '#0f172a', marginBottom: '0.5rem' }}>Loading Learning Progress...</h3>
        <p style={{ color: '#64748b', fontSize: '0.9rem' }}>Analyzing topic mastery and practice records</p>
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', background: '#fff1f2', borderRadius: '16px', border: '1px solid #fecdd3' }}>
        <div style={{ fontSize: '2rem', marginBottom: '0.5rem' }}>⚠️</div>
        <h3 style={{ color: '#9f1239', marginBottom: '0.5rem' }}>Unable to load progress</h3>
        <p style={{ color: '#be123c', fontSize: '0.9rem', marginBottom: '1.5rem' }}>{error}</p>
        <button
          onClick={fetchProgressData}
          style={{
            padding: '0.6rem 1.2rem',
            background: '#4f46e5',
            color: '#ffffff',
            border: 'none',
            borderRadius: '8px',
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          Try Again
        </button>
      </div>
    );
  }

  if (!summary) return null;

  const subjects = Array.from(new Set(topicList.map((t) => t.subject_name))).filter(Boolean);
  const filteredTopics = subjectFilter === 'all'
    ? topicList
    : topicList.filter((t) => t.subject_name === subjectFilter);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Top Bar with Navigation & Title */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            {onBackToTutor && (
              <button
                onClick={onBackToTutor}
                style={{
                  background: '#f1f5f9',
                  border: '1px solid #cbd5e1',
                  borderRadius: '8px',
                  padding: '0.4rem 0.8rem',
                  fontSize: '0.85rem',
                  cursor: 'pointer',
                  fontWeight: 600,
                  color: '#334155',
                }}
              >
                ← Back to Tutor
              </button>
            )}
            <h2 style={{ fontSize: '1.4rem', fontWeight: 700, color: '#0f172a' }}>
              📊 Learning Progress & Mastery
            </h2>
          </div>
          <p style={{ color: '#64748b', fontSize: '0.875rem', marginTop: '0.25rem' }}>
            Student: <strong style={{ color: '#0f172a' }}>{summary.student_nickname}</strong> • Class {summary.grade_or_year} {summary.group_stream ? `(${summary.group_stream})` : ''}
          </p>
        </div>

        <button
          onClick={fetchProgressData}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            borderRadius: '8px',
            padding: '0.4rem 0.8rem',
            fontSize: '0.85rem',
            fontWeight: 600,
            color: '#4f46e5',
            cursor: 'pointer',
          }}
        >
          🔄 Refresh
        </button>
      </div>

      {/* Primary KPI Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem' }}>
        {/* Overall Mastery Card */}
        <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
          <div style={{ color: '#64748b', fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>OVERALL MASTERY</div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <span style={{ fontSize: '2.2rem', fontWeight: 800, color: getMasteryColor(summary.overall_mastery) }}>
              {summary.overall_mastery_percentage}%
            </span>
            <span style={{ fontSize: '0.85rem', color: '#64748b' }}>
              ({summary.topics_attempted}/{summary.total_curriculum_topics} topics)
            </span>
          </div>
          {/* Progress bar */}
          <div style={{ width: '100%', height: '8px', background: '#f1f5f9', borderRadius: '999px', overflow: 'hidden' }}>
            <div
              style={{
                width: `${Math.min(100, summary.overall_mastery_percentage)}%`,
                height: '100%',
                background: getMasteryColor(summary.overall_mastery),
                borderRadius: '999px',
                transition: 'width 0.4s ease-out',
              }}
            />
          </div>
        </div>

        {/* Mastered Topics Card */}
        <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
          <div style={{ color: '#64748b', fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>TOPICS MASTERED</div>
          <div style={{ fontSize: '2.2rem', fontWeight: 800, color: '#10b981', marginBottom: '0.25rem' }}>
            {summary.topics_mastered} <span style={{ fontSize: '1.4rem' }}>🏆</span>
          </div>
          <div style={{ fontSize: '0.8rem', color: '#64748b' }}>
            Mastery score ≥ 80%
          </div>
        </div>

        {/* Topics Needing Revision Card */}
        <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
          <div style={{ color: '#64748b', fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>NEEDS REVISION</div>
          <div style={{ fontSize: '2.2rem', fontWeight: 800, color: summary.topics_needing_revision > 0 ? '#ef4444' : '#10b981', marginBottom: '0.25rem' }}>
            {summary.topics_needing_revision} {summary.topics_needing_revision > 0 ? '⚠️' : '✅'}
          </div>
          <div style={{ fontSize: '0.8rem', color: '#64748b' }}>
            {summary.topics_needing_revision > 0 ? 'Requires concept review' : 'All practiced topics on track'}
          </div>
        </div>

        {/* Total Practices Card */}
        <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
          <div style={{ color: '#64748b', fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>PRACTICE TURNS</div>
          <div style={{ fontSize: '2.2rem', fontWeight: 800, color: '#4f46e5', marginBottom: '0.25rem' }}>
            {summary.total_practice_count}
          </div>
          <div style={{ fontSize: '0.8rem', color: '#64748b' }}>
            Quiz questions & evaluations
          </div>
        </div>
      </div>

      {/* View Switcher Tabs */}
      <div style={{ display: 'flex', gap: '0.5rem', borderBottom: '2px solid #e2e8f0', paddingBottom: '0.5rem' }}>
        <button
          onClick={() => setActiveTab('overview')}
          style={{
            padding: '0.5rem 1rem',
            border: 'none',
            borderBottom: activeTab === 'overview' ? '3px solid #4f46e5' : '3px solid transparent',
            background: 'none',
            fontWeight: 700,
            fontSize: '0.95rem',
            color: activeTab === 'overview' ? '#4f46e5' : '#64748b',
            cursor: 'pointer',
          }}
        >
          📌 Overview & Priorities
        </button>
        <button
          onClick={() => setActiveTab('syllabus')}
          style={{
            padding: '0.5rem 1rem',
            border: 'none',
            borderBottom: activeTab === 'syllabus' ? '3px solid #4f46e5' : '3px solid transparent',
            background: 'none',
            fontWeight: 700,
            fontSize: '0.95rem',
            color: activeTab === 'syllabus' ? '#4f46e5' : '#64748b',
            cursor: 'pointer',
          }}
        >
          📚 Full Curriculum Topics ({topicList.length})
        </button>
        <button
          onClick={() => setActiveTab('misconceptions')}
          style={{
            padding: '0.5rem 1rem',
            border: 'none',
            borderBottom: activeTab === 'misconceptions' ? '3px solid #4f46e5' : '3px solid transparent',
            background: 'none',
            fontWeight: 700,
            fontSize: '0.95rem',
            color: activeTab === 'misconceptions' ? '#4f46e5' : '#64748b',
            cursor: 'pointer',
          }}
        >
          🧠 Misconceptions {misconceptions && misconceptions.total_active > 0 ? `(${misconceptions.total_active})` : ''}
        </button>
        <button
          onClick={() => setActiveTab('revision')}
          style={{
            padding: '0.5rem 1rem',
            border: 'none',
            borderBottom: activeTab === 'revision' ? '3px solid #4f46e5' : '3px solid transparent',
            background: 'none',
            fontWeight: 700,
            fontSize: '0.95rem',
            color: activeTab === 'revision' ? '#4f46e5' : '#64748b',
            cursor: 'pointer',
          }}
        >
          📅 Spaced Repetition {revisionSchedule && revisionSchedule.total_due > 0 ? `(${revisionSchedule.total_due} Due)` : ''}
        </button>
      </div>

      {/* Tab 1: Overview & Priorities */}
      {activeTab === 'overview' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {/* Priority Revision Topics Section */}
          {summary.weak_topics.length > 0 && (
            <div style={{ background: '#fffbeb', border: '1px solid #fde68a', borderRadius: '14px', padding: '1.25rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
                <span style={{ fontSize: '1.2rem' }}>⚠️</span>
                <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#92400e' }}>
                  Recommended Focus & Revision Topics
                </h3>
              </div>
              <p style={{ fontSize: '0.85rem', color: '#78350f', marginBottom: '1rem' }}>
                The AI Tutor identified misconceptions in these topics during your recent quizzes. Review them to boost your mastery:
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {summary.weak_topics.map((t) => (
                  <div
                    key={t.topic_id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      background: '#ffffff',
                      border: '1px solid #fcd34d',
                      borderRadius: '10px',
                      padding: '0.85rem 1rem',
                      flexWrap: 'wrap',
                      gap: '0.75rem',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span style={{ background: '#fef3c7', color: '#b45309', padding: '0.15rem 0.5rem', borderRadius: '6px', fontSize: '0.75rem', fontWeight: 600 }}>
                          {t.subject_name}
                        </span>
                        <strong style={{ fontSize: '0.95rem', color: '#0f172a' }}>{t.chapter_title}</strong>
                        {t.chapter_title_telugu && (
                          <span style={{ fontSize: '0.85rem', color: '#64748b' }}>({t.chapter_title_telugu})</span>
                        )}
                      </div>
                      <div style={{ fontSize: '0.8rem', color: '#64748b', marginTop: '0.25rem' }}>
                        Current Mastery: <strong style={{ color: '#ef4444' }}>{t.mastery_percentage}%</strong> • Practiced {t.practice_count} time{t.practice_count !== 1 ? 's' : ''}
                      </div>
                    </div>

                    {onSelectTopicForPractice && (
                      <button
                        onClick={() => onSelectTopicForPractice(t.topic_id, t.chapter_title)}
                        style={{
                          background: '#4f46e5',
                          color: '#ffffff',
                          border: 'none',
                          borderRadius: '8px',
                          padding: '0.45rem 0.9rem',
                          fontSize: '0.85rem',
                          fontWeight: 600,
                          cursor: 'pointer',
                        }}
                      >
                        🎯 Practice Now
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Subject Breakdown Grid */}
          <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
            <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a', marginBottom: '1rem' }}>
              Subject-Wise Mastery Breakdown
            </h3>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
              {summary.subject_breakdown.map((s) => (
                <div
                  key={s.subject_id}
                  style={{
                    border: '1px solid #e2e8f0',
                    borderRadius: '10px',
                    padding: '1rem',
                    background: '#f8fafc',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
                    <strong style={{ fontSize: '1rem', color: '#0f172a' }}>{s.subject_name}</strong>
                    <span style={{ fontSize: '1.1rem', fontWeight: 800, color: getMasteryColor(s.average_mastery) }}>
                      {s.average_mastery_percentage}%
                    </span>
                  </div>

                  {/* Subject progress bar */}
                  <div style={{ width: '100%', height: '6px', background: '#e2e8f0', borderRadius: '999px', overflow: 'hidden', marginBottom: '0.75rem' }}>
                    <div
                      style={{
                        width: `${Math.min(100, s.average_mastery_percentage)}%`,
                        height: '100%',
                        background: getMasteryColor(s.average_mastery),
                        borderRadius: '999px',
                      }}
                    />
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: '#64748b' }}>
                    <span>Attempted: {s.topics_attempted}/{s.total_topics} topics</span>
                    <span>Mastered: {s.topics_mastered}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Recent Activity Log */}
          {summary.recent_activity.length > 0 && (
            <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#0f172a', marginBottom: '0.75rem' }}>
                🕒 Recent Learning Activity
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
                    }}
                  >
                    <div>
                      <strong style={{ color: '#0f172a' }}>{a.chapter_title}</strong>{' '}
                      {a.chapter_title_telugu && (
                        <span style={{ color: '#64748b' }}>({a.chapter_title_telugu})</span>
                      )}
                      <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                        {a.subject_name} • Last practiced:{' '}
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
        <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
          {/* Subject Filter Bar */}
          <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1.25rem', flexWrap: 'wrap' }}>
            <button
              onClick={() => setSubjectFilter('all')}
              style={{
                padding: '0.35rem 0.8rem',
                borderRadius: '8px',
                border: '1px solid #e2e8f0',
                background: subjectFilter === 'all' ? '#4f46e5' : '#ffffff',
                color: subjectFilter === 'all' ? '#ffffff' : '#475569',
                fontSize: '0.85rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              All Subjects
            </button>
            {subjects.map((s) => (
              <button
                key={s}
                onClick={() => setSubjectFilter(s)}
                style={{
                  padding: '0.35rem 0.8rem',
                  borderRadius: '8px',
                  border: '1px solid #e2e8f0',
                  background: subjectFilter === s ? '#4f46e5' : '#ffffff',
                  color: subjectFilter === s ? '#ffffff' : '#475569',
                  fontSize: '0.85rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                {s}
              </button>
            ))}
          </div>

          {/* Topics List Table / Cards */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {filteredTopics.map((t) => (
              <div
                key={t.topic_id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '0.85rem 1rem',
                  borderRadius: '10px',
                  border: '1px solid #e2e8f0',
                  background: t.status === 'mastered' ? '#f0fdf4' : t.status === 'in_progress' ? '#fefce8' : '#ffffff',
                  flexWrap: 'wrap',
                  gap: '0.75rem',
                }}
              >
                <div style={{ flex: '1 1 300px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.2rem' }}>
                    <span style={{ fontSize: '0.75rem', fontWeight: 600, color: '#4f46e5', background: '#eef2ff', padding: '0.1rem 0.5rem', borderRadius: '4px' }}>
                      {t.subject_name}
                    </span>
                    <strong style={{ fontSize: '0.95rem', color: '#0f172a' }}>{t.chapter_title}</strong>
                    {t.chapter_title_telugu && (
                      <span style={{ fontSize: '0.85rem', color: '#64748b' }}>({t.chapter_title_telugu})</span>
                    )}
                  </div>
                  {t.section_name && (
                    <div style={{ fontSize: '0.8rem', color: '#64748b' }}>{t.section_name}</div>
                  )}
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
                  <div style={{ textAlign: 'right' }}>
                    <div>{getStatusBadge(t.status)}</div>
                    <div style={{ fontSize: '0.8rem', color: '#64748b', marginTop: '0.2rem' }}>
                      Mastery: <strong style={{ color: getMasteryColor(t.mastery_score) }}>{t.mastery_percentage}%</strong>
                    </div>
                  </div>

                  {onSelectTopicForPractice && (
                    <button
                      onClick={() => onSelectTopicForPractice(t.topic_id, t.chapter_title)}
                      style={{
                        padding: '0.4rem 0.8rem',
                        fontSize: '0.8rem',
                        fontWeight: 600,
                        background: '#f8fafc',
                        border: '1px solid #cbd5e1',
                        borderRadius: '6px',
                        cursor: 'pointer',
                        color: '#334155',
                      }}
                    >
                      {t.status === 'not_started' ? '▶️ Start Learning' : '🔄 Practice'}
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Tab 3: Diagnosed Misconceptions */}
      {activeTab === 'misconceptions' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {/* Active Misconceptions */}
          <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
              <span style={{ fontSize: '1.2rem' }}>⚠️</span>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: '#0f172a' }}>
                Active Concept Misconceptions ({misconceptions?.total_active ?? 0})
              </h3>
            </div>
            <p style={{ fontSize: '0.875rem', color: '#64748b', marginBottom: '1rem' }}>
              These are persistent reasoning gaps or formula confusions detected during your quiz answers. The AI Tutor specifically targets these in explanations and follow-ups.
            </p>

            {(!misconceptions || misconceptions.active_misconceptions.length === 0) ? (
              <div style={{ padding: '1.5rem', textAlign: 'center', background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '10px', color: '#166534', fontWeight: 600 }}>
                🎉 No active misconceptions! All evaluated concepts demonstrate correct understanding.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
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
                      gap: '0.5rem',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '0.5rem' }}>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem' }}>
                          <span style={{ background: '#ffe4e6', color: '#be123c', padding: '0.15rem 0.5rem', borderRadius: '6px', fontSize: '0.75rem', fontWeight: 600 }}>
                            {m.category.replace(/_/g, ' ').toUpperCase()}
                          </span>
                          <strong style={{ fontSize: '1rem', color: '#9f1239' }}>{m.title}</strong>
                        </div>
                        <div style={{ fontSize: '0.85rem', color: '#475569' }}>
                          Topic: <strong>{m.chapter_title}</strong> {m.chapter_title_telugu ? `(${m.chapter_title_telugu})` : ''}
                        </div>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <span style={{ fontSize: '0.8rem', background: '#fecdd3', color: '#881337', padding: '0.2rem 0.5rem', borderRadius: '4px', fontWeight: 600 }}>
                          Observed {m.occurrence_count}x
                        </span>
                        {onSelectTopicForPractice && (
                          <button
                            onClick={() => onSelectTopicForPractice(m.topic_id, m.chapter_title)}
                            style={{
                              padding: '0.35rem 0.75rem',
                              background: '#be123c',
                              color: '#ffffff',
                              border: 'none',
                              borderRadius: '6px',
                              fontSize: '0.8rem',
                              fontWeight: 600,
                              cursor: 'pointer',
                            }}
                          >
                            🎯 Target Practice
                          </button>
                        )}
                      </div>
                    </div>
                    <p style={{ fontSize: '0.85rem', color: '#475569', margin: '0.25rem 0' }}>
                      {m.description}
                    </p>
                    <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                      Concept Key: <code>{m.concept_key}</code> • Last observed: {new Date(m.last_observed_at).toLocaleDateString()}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Resolved Misconceptions */}
          <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
              <span style={{ fontSize: '1.2rem' }}>🏆</span>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: '#0f172a' }}>
                Resolved Misconceptions ({misconceptions?.total_resolved ?? 0})
              </h3>
            </div>
            <p style={{ fontSize: '0.875rem', color: '#64748b', marginBottom: '1rem' }}>
              Concepts where you previously had gaps, but successfully overcame them with verified correct answers.
            </p>

            {(!misconceptions || misconceptions.resolved_misconceptions.length === 0) ? (
              <div style={{ padding: '1rem', textAlign: 'center', color: '#94a3b8', fontSize: '0.875rem' }}>
                No resolved misconceptions recorded yet. Keep practicing to clear diagnosed misconceptions!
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
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span style={{ color: '#16a34a' }}>✓</span>
                        <strong style={{ fontSize: '0.95rem', color: '#166534' }}>{m.title}</strong>
                        <span style={{ fontSize: '0.8rem', color: '#64748b' }}>({m.chapter_title})</span>
                      </div>
                      {m.resolution_evidence && (
                        <div style={{ fontSize: '0.75rem', color: '#15803d', marginTop: '0.2rem' }}>
                          Evidence: {m.resolution_evidence}
                        </div>
                      )}
                    </div>
                    <div style={{ fontSize: '0.75rem', color: '#64748b' }}>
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
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {/* Explanation Header */}
          <div style={{ background: '#eef2ff', border: '1px solid #c7d2fe', borderRadius: '14px', padding: '1.25rem' }}>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: '#3730a3', marginBottom: '0.5rem' }}>
              🧠 Spaced Repetition Memory Ladder (1 → 3 → 7 → 14 → 30 Days)
            </h3>
            <p style={{ fontSize: '0.875rem', color: '#4338ca', lineHeight: 1.5 }}>
              Project AITutor uses cognitive science intervals to maximize long-term retention.
              When you pass a concept with mastery (≥ 80%), its review interval advances along the ladder.
              If an answer is incorrect or a misconception is detected, the interval resets to 1 day for reinforcement.
            </p>
          </div>

          {/* Topics Due for Review */}
          <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
              <span style={{ fontSize: '1.2rem' }}>⏰</span>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: '#0f172a' }}>
                Due for Review Now ({revisionSchedule?.total_due ?? 0})
              </h3>
            </div>

            {(!revisionSchedule || revisionSchedule.due_topics.length === 0) ? (
              <div style={{ padding: '1.5rem', textAlign: 'center', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '10px', color: '#64748b' }}>
                ✨ All caught up! No topics currently overdue for review.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {revisionSchedule.due_topics.map((t) => (
                  <div
                    key={t.topic_id}
                    style={{
                      border: '1px solid #fde68a',
                      background: '#fffbeb',
                      borderRadius: '10px',
                      padding: '0.85rem 1rem',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '0.75rem',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <strong style={{ fontSize: '0.95rem', color: '#92400e' }}>{t.chapter_title}</strong>
                        {t.chapter_title_telugu && (
                          <span style={{ fontSize: '0.85rem', color: '#78350f' }}>({t.chapter_title_telugu})</span>
                        )}
                        {t.days_overdue > 0 && (
                          <span style={{ background: '#fef2f2', color: '#b91c1c', fontSize: '0.75rem', padding: '0.1rem 0.4rem', borderRadius: '4px', fontWeight: 600 }}>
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
                        onClick={() => onSelectTopicForPractice(t.topic_id, t.chapter_title)}
                        style={{
                          padding: '0.45rem 0.9rem',
                          background: '#4f46e5',
                          color: '#ffffff',
                          border: 'none',
                          borderRadius: '8px',
                          fontSize: '0.85rem',
                          fontWeight: 600,
                          cursor: 'pointer',
                        }}
                      >
                        ⚡ Review Now
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Upcoming Reviews */}
          <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1.25rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, color: '#0f172a', marginBottom: '0.75rem' }}>
              📅 Upcoming Scheduled Reviews ({revisionSchedule?.total_upcoming ?? 0})
            </h3>

            {(!revisionSchedule || revisionSchedule.upcoming_topics.length === 0) ? (
              <div style={{ padding: '1rem', textAlign: 'center', color: '#94a3b8', fontSize: '0.875rem' }}>
                No future reviews scheduled yet. Complete more practice quizzes to schedule retention reviews!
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
                    }}
                  >
                    <div>
                      <strong style={{ color: '#0f172a' }}>{t.chapter_title}</strong>
                      <div style={{ fontSize: '0.75rem', color: '#64748b' }}>
                        Streak: {t.successful_recalls} ({t.retention_interval_days}-day interval) • Mastery: {t.mastery_percentage}%
                      </div>
                    </div>
                    <div style={{ textAlign: 'right', fontSize: '0.8rem', color: '#475569' }}>
                      Due: {t.next_review_due_at ? new Date(t.next_review_due_at).toLocaleDateString() : 'TBD'}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default StudentProgressDashboard;
