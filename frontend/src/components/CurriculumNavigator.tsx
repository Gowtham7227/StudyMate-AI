import React, { useState, useEffect } from 'react';
import {
  getMyCurriculum,
  CurriculumSubject,
  CurriculumTopic,
  StudentAuthContext,
} from '../services/api';

interface CurriculumNavigatorProps {
  auth?: StudentAuthContext;
  activeTopicId?: string | null;
  onSelectTopic: (topicId: string, chapterTitle: string, subjectName: string) => void;
  onBackToTutor?: () => void;
}

export const CurriculumNavigator: React.FC<CurriculumNavigatorProps> = ({
  auth,
  activeTopicId,
  onSelectTopic,
  onBackToTutor,
}) => {
  const [curriculum, setCurriculum] = useState<CurriculumSubject[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedSubjectId, setSelectedSubjectId] = useState<string>('all');
  const [gradeInfo, setGradeInfo] = useState<{ grade: number; level: string; stream?: string | null }>({
    grade: 10,
    level: 'school',
  });

  const fetchCurriculum = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getMyCurriculum(auth);
      setCurriculum(res.curriculum || []);
      setGradeInfo({
        grade: res.grade_or_year,
        level: res.education_level,
        stream: res.group_stream,
      });
    } catch (err: any) {
      setError(err?.detail || err?.message || 'Failed to load curriculum syllabus');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchCurriculum();
  }, [auth]);

  const getSubjectIcon = (subjectName: string): string => {
    const s = subjectName.toLowerCase();
    if (s.includes('math')) return '📐';
    if (s.includes('phys')) return '⚡';
    if (s.includes('chem')) return '🧪';
    if (s.includes('botan') || s.includes('plant')) return '🌿';
    if (s.includes('zool') || s.includes('animal') || s.includes('living')) return '🐾';
    if (s.includes('sci')) return '🔬';
    if (s.includes('soc')) return '🌍';
    if (s.includes('eng')) return '📖';
    return '📚';
  };

  // Filter subjects and topics based on search and selected subject
  const normalizedQuery = searchQuery.trim().toLowerCase();

  const filteredCurriculum = curriculum
    .filter((subj) => selectedSubjectId === 'all' || subj.subject_id === selectedSubjectId)
    .map((subj) => {
      const matchingTopics = subj.topics.filter((t) => {
        if (!normalizedQuery) return true;
        const titleMatch = t.chapter_title.toLowerCase().includes(normalizedQuery);
        const teluguMatch = (t.chapter_title_telugu || '').toLowerCase().includes(normalizedQuery);
        const sectionMatch = (t.section_name || '').toLowerCase().includes(normalizedQuery);
        return titleMatch || teluguMatch || sectionMatch;
      });
      return { ...subj, topics: matchingTopics };
    })
    .filter((subj) => subj.topics.length > 0 || !normalizedQuery);

  if (loading) {
    return (
      <div style={{ padding: '2.5rem', textAlign: 'center', background: '#ffffff', borderRadius: '16px', border: '1px solid #e2e8f0', boxShadow: '0 4px 12px rgba(0,0,0,0.05)' }}>
        <div style={{ fontSize: '2rem', marginBottom: '1rem', animation: 'spin 1s linear infinite' }}>📚</div>
        <h3 style={{ fontSize: '1.2rem', color: '#0f172a', marginBottom: '0.5rem' }}>Loading Syllabus Curriculum...</h3>
        <p style={{ color: '#64748b', fontSize: '0.9rem' }}>Fetching verified NCERT / SCERT textbooks and chapters</p>
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', background: '#fff1f2', borderRadius: '16px', border: '1px solid #fecdd3' }}>
        <div style={{ fontSize: '2rem', marginBottom: '0.5rem' }}>⚠️</div>
        <h3 style={{ color: '#9f1239', marginBottom: '0.5rem' }}>Unable to load syllabus</h3>
        <p style={{ color: '#be123c', fontSize: '0.9rem', marginBottom: '1.5rem' }}>{error}</p>
        <button
          onClick={fetchCurriculum}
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

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Top Header */}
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
              📚 Curriculum & Chapter Navigator
            </h2>
          </div>
          <p style={{ color: '#64748b', fontSize: '0.875rem', marginTop: '0.25rem' }}>
            Enrolled Syllabus: <strong style={{ color: '#0f172a' }}>Class {gradeInfo.grade}</strong> {gradeInfo.stream ? `(${gradeInfo.stream})` : ''} • Verified Textbook Alignments
          </p>
        </div>

        <button
          onClick={fetchCurriculum}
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

      {/* Search Bar & Subject Filter Buttons */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '14px', padding: '1rem', boxShadow: '0 2px 8px rgba(0,0,0,0.04)' }}>
        <input
          type="text"
          data-testid="curriculum-search-input"
          placeholder="🔍 Search chapters, concepts, or Telugu titles (e.g. Quadratic, కాంతి, Motion)..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          style={{
            width: '100%',
            padding: '0.65rem 1rem',
            borderRadius: '8px',
            border: '1px solid #cbd5e1',
            fontSize: '0.95rem',
            outline: 'none',
          }}
        />

        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <button
            onClick={() => setSelectedSubjectId('all')}
            style={{
              padding: '0.35rem 0.8rem',
              borderRadius: '8px',
              border: '1px solid #e2e8f0',
              background: selectedSubjectId === 'all' ? '#4f46e5' : '#f8fafc',
              color: selectedSubjectId === 'all' ? '#ffffff' : '#475569',
              fontSize: '0.85rem',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            All Subjects ({curriculum.reduce((acc, s) => acc + s.topics.length, 0)})
          </button>
          {curriculum.map((subj) => (
            <button
              key={subj.subject_id}
              onClick={() => setSelectedSubjectId(subj.subject_id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '0.3rem',
                padding: '0.35rem 0.8rem',
                borderRadius: '8px',
                border: '1px solid #e2e8f0',
                background: selectedSubjectId === subj.subject_id ? '#4f46e5' : '#f8fafc',
                color: selectedSubjectId === subj.subject_id ? '#ffffff' : '#475569',
                fontSize: '0.85rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              <span>{getSubjectIcon(subj.subject_name)}</span>
              <span>{subj.subject_name}</span>
              <span style={{ fontSize: '0.75rem', opacity: 0.8 }}>({subj.topics.length})</span>
            </button>
          ))}
        </div>
      </div>

      {/* Curriculum Subject Blocks and Topic Listings */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
        {filteredCurriculum.length === 0 ? (
          <div style={{ padding: '2rem', textAlign: 'center', background: '#ffffff', borderRadius: '12px', border: '1px solid #e2e8f0' }}>
            <p style={{ color: '#64748b' }}>No chapters found matching "{searchQuery}".</p>
          </div>
        ) : (
          filteredCurriculum.map((subj) => (
            <div
              key={subj.subject_id}
              style={{
                background: '#ffffff',
                border: '1px solid #e2e8f0',
                borderRadius: '14px',
                padding: '1.25rem',
                boxShadow: '0 2px 8px rgba(0,0,0,0.04)',
              }}
            >
              {/* Subject Header with Provenance */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', borderBottom: '1px solid #f1f5f9', paddingBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span style={{ fontSize: '1.4rem' }}>{getSubjectIcon(subj.subject_name)}</span>
                  <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#0f172a' }}>
                    {subj.subject_name}
                  </h3>
                  <span style={{ fontSize: '0.8rem', color: '#64748b', background: '#f1f5f9', padding: '0.15rem 0.5rem', borderRadius: '6px' }}>
                    {subj.topics.length} Chapter{subj.topics.length !== 1 ? 's' : ''}
                  </span>
                </div>

                {subj.source_board && (
                  <div style={{ fontSize: '0.75rem', color: '#64748b', textAlign: 'right' }}>
                    <span>📖 {subj.source_board}</span>
                    {subj.textbook_edition && <span> • {subj.textbook_edition}</span>}
                  </div>
                )}
              </div>

              {/* Topics Grid / Cards */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '0.85rem' }}>
                {subj.topics.map((t: CurriculumTopic) => {
                  const isActive = activeTopicId === t.topic_id;
                  return (
                    <div
                      key={t.topic_id}
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        justifyContent: 'space-between',
                        padding: '1rem',
                        borderRadius: '10px',
                        border: isActive ? '2px solid #4f46e5' : '1px solid #e2e8f0',
                        background: isActive ? '#f5f3ff' : '#f8fafc',
                        transition: 'all 0.2s ease',
                      }}
                    >
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.5rem', marginBottom: '0.35rem' }}>
                          <span style={{ fontSize: '0.75rem', fontWeight: 700, color: '#4f46e5', background: '#eef2ff', padding: '0.15rem 0.5rem', borderRadius: '4px' }}>
                            Chapter {t.chapter_number}
                          </span>
                          {isActive && (
                            <span style={{ fontSize: '0.75rem', fontWeight: 700, color: '#15803d', background: '#dcfce7', padding: '0.15rem 0.5rem', borderRadius: '4px' }}>
                              ✓ Active Lesson
                            </span>
                          )}
                        </div>

                        <strong style={{ fontSize: '1rem', color: '#0f172a', display: 'block', marginBottom: '0.2rem' }}>
                          {t.chapter_title}
                        </strong>

                        {t.chapter_title_telugu && (
                          <div style={{ fontSize: '0.85rem', color: '#475569', marginBottom: '0.4rem', fontWeight: 500 }}>
                            {t.chapter_title_telugu}
                          </div>
                        )}

                        {t.section_name && (
                          <div style={{ fontSize: '0.8rem', color: '#64748b', marginBottom: '0.5rem' }}>
                            Sections: {t.section_name}
                          </div>
                        )}

                        {t.verified_formulas_json && (
                          <div style={{ display: 'inline-flex', alignItems: 'center', gap: '0.25rem', fontSize: '0.72rem', color: '#0369a1', background: '#e0f2fe', padding: '0.15rem 0.45rem', borderRadius: '4px', marginBottom: '0.5rem' }}>
                            <span>📐</span>
                            <span>Formulas Grounded</span>
                          </div>
                        )}
                      </div>

                      <div style={{ marginTop: '0.75rem', paddingTop: '0.5rem', borderTop: '1px solid #e2e8f0' }}>
                        <button
                          onClick={() => onSelectTopic(t.topic_id, t.chapter_title, subj.subject_name)}
                          style={{
                            width: '100%',
                            padding: '0.5rem 1rem',
                            borderRadius: '8px',
                            border: 'none',
                            background: isActive ? '#10b981' : '#4f46e5',
                            color: '#ffffff',
                            fontWeight: 600,
                            fontSize: '0.85rem',
                            cursor: 'pointer',
                            display: 'flex',
                            justifyContent: 'center',
                            alignItems: 'center',
                            gap: '0.4rem',
                          }}
                        >
                          {isActive ? '✓ Selected as Active Topic' : '▶️ Start Learning Chapter'}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};

export default CurriculumNavigator;
