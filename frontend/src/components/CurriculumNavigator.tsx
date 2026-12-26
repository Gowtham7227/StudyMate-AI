import React, { useState, useEffect } from 'react';
import {
  BoardCatalogResponse,
  CurriculumBoardCoverage,
  CurriculumBoardInfo,
  CurriculumSubject,
  CurriculumTopic,
  getCurriculumCoverage,
  getMyCurriculum,
  getMyCurriculumProfile,
  getSupportedBoards,
  StudentAuthContext,
  StudentCurriculumProfileResponse,
  updateMyCurriculumProfile,
} from '../services/api';

interface CurriculumNavigatorProps {
  auth?: StudentAuthContext;
  activeTopicId?: string | null;
  onSelectTopic: (topicId: string, chapterTitle: string, subjectName: string) => void;
  onBackToTutor?: () => void;
  onProfileUpdated?: (profile: StudentCurriculumProfileResponse) => void;
}

export const CurriculumNavigator: React.FC<CurriculumNavigatorProps> = ({
  auth,
  activeTopicId,
  onSelectTopic,
  onBackToTutor,
  onProfileUpdated,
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
  const [boardsCatalog, setBoardsCatalog] = useState<BoardCatalogResponse | null>(null);
  const [studentProfile, setStudentProfile] = useState<StudentCurriculumProfileResponse | null>(null);
  const [boardCoverage, setBoardCoverage] = useState<CurriculumBoardCoverage | null>(null);
  const [setupOpen, setSetupOpen] = useState<boolean>(false);
  const [draftState, setDraftState] = useState<string>('andhra_pradesh');
  const [draftBoard, setDraftBoard] = useState<string>('ap_ssc');
  const [draftYear, setDraftYear] = useState<string>('2026-2027');
  const [draftClass, setDraftClass] = useState<number>(10);
  const [draftStream, setDraftStream] = useState<string>('');
  const [draftMedium, setDraftMedium] = useState<string>('en-IN');
  const [draftSubjects, setDraftSubjects] = useState<string[]>([]);
  const [savingSetup, setSavingSetup] = useState<boolean>(false);
  const [setupError, setSetupError] = useState<string | null>(null);
  const [pendingConfirmMsg, setPendingConfirmMsg] = useState<string | null>(null);

  const syncDraftFromBoard = (
    catalog: BoardCatalogResponse | null,
    bCode: string,
    clsNum: number,
    streamVal: string
  ) => {
    const bInfo: CurriculumBoardInfo | undefined = catalog?.boards.find((b) => b.board_code === bCode);
    if (!bInfo) return;
    const matchOpt =
      bInfo.class_options.find(
        (o) =>
          o.class_or_year === clsNum &&
          (!o.stream_code || o.stream_code === streamVal || !streamVal)
      ) || bInfo.class_options[0];
    if (matchOpt) {
      setDraftClass(matchOpt.class_or_year);
      setDraftStream(matchOpt.stream_code || '');
      setDraftSubjects(matchOpt.subjects);
    }
    if (bInfo.mediums.length > 0 && !bInfo.mediums.includes(draftMedium)) {
      setDraftMedium(bInfo.mediums[0]);
    }
  };

  const fetchCurriculum = async () => {
    setLoading(true);
    setError(null);
    try {
      const [res, catRes, profRes, covRes] = await Promise.all([
        getMyCurriculum(auth),
        getSupportedBoards().catch(() => null),
        auth?.token ? getMyCurriculumProfile(auth).catch(() => null) : Promise.resolve(null),
        auth?.token ? getCurriculumCoverage(undefined, auth).catch(() => null) : Promise.resolve(null),
      ]);
      setCurriculum(res.curriculum || []);
      setGradeInfo({
        grade: res.grade_or_year,
        level: res.education_level,
        stream: res.group_stream,
      });
      if (catRes) setBoardsCatalog(catRes);
      if (profRes) {
        setStudentProfile(profRes);
        if (profRes.state_code === 'andhra_pradesh' || profRes.state_code === 'telangana') {
          setDraftState(profRes.state_code);
        } else if (profRes.board_code === 'ts_ssc' || profRes.board_code === 'ts_intermediate') {
          setDraftState('telangana');
        }
        setDraftBoard(profRes.board_code);
        setDraftYear(profRes.academic_year);
        setDraftClass(profRes.class_or_year);
        setDraftStream(profRes.stream_code || '');
        setDraftMedium(profRes.medium);
        setDraftSubjects(profRes.selected_subjects || []);
      }
      if (covRes?.boards?.length) {
        const targetBoard = profRes?.board_code || covRes.boards[0].board_code;
        setBoardCoverage(
          covRes.boards.find((b) => b.board_code === targetBoard) || covRes.boards[0]
        );
      }
    } catch (err: any) {
      setError(err?.detail || err?.message || 'Failed to load curriculum syllabus');
    } finally {
      setLoading(false);
    }
  };

  const handleSaveCurriculumProfile = async (confirmChange: boolean) => {
    if (!auth?.token || savingSetup) return;
    setSavingSetup(true);
    setSetupError(null);
    try {
      const res = await updateMyCurriculumProfile(
        {
          board_code: draftBoard,
          state_code: draftState,
          academic_year: draftYear,
          class_or_year: draftClass,
          stream_code: draftStream || null,
          subjects: draftSubjects,
          medium: draftMedium,
          confirm_change: confirmChange,
        },
        auth
      );
      if (res.requires_confirmation) {
        setPendingConfirmMsg(
          res.message ||
            'Confirm switching board/class? Your existing mastery and quiz history will stay intact.'
        );
      } else if (res.updated && res.profile) {
        setStudentProfile(res.profile);
        setPendingConfirmMsg(null);
        setSetupOpen(false);
        onProfileUpdated?.(res.profile);
        await fetchCurriculum();
      }
    } catch (err: any) {
      setSetupError(err?.detail || err?.message || 'Unable to update curriculum selection.');
    } finally {
      setSavingSetup(false);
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
            {studentProfile ? (
              <span data-testid="enrolled-board-summary">
                Board: <strong style={{ color: '#0f172a' }}>{studentProfile.board_name}</strong> •{' '}
                {studentProfile.pathway_label} ({studentProfile.academic_year})
                {studentProfile.stream_code ? ` • ${studentProfile.stream_code}` : ''}
              </span>
            ) : (
              <span>
                Enrolled Syllabus: <strong style={{ color: '#0f172a' }}>Class {gradeInfo.grade}</strong>{' '}
                {gradeInfo.stream ? `(${gradeInfo.stream})` : ''} • Verified Textbook Alignments
              </span>
            )}
            {boardCoverage && (
              <span
                data-testid="curriculum-coverage-pill"
                style={{
                  display: 'inline-block',
                  marginLeft: '0.5rem',
                  padding: '0.1rem 0.5rem',
                  borderRadius: '999px',
                  fontSize: '0.75rem',
                  fontWeight: 600,
                  background: boardCoverage.coverage_complete ? '#ecfdf5' : '#fef3c7',
                  color: boardCoverage.coverage_complete ? '#065f46' : '#92400e',
                  border: boardCoverage.coverage_complete ? '1px solid #a7f3d0' : '1px solid #fde68a',
                }}
              >
                {boardCoverage.verified_entries} verified • {boardCoverage.pending_entries} pending
              </span>
            )}
          </p>
        </div>

        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          {boardsCatalog && auth?.token && (
            <button
              type="button"
              data-testid="toggle-curriculum-setup-btn"
              onClick={() => {
                setSetupOpen((prev) => !prev);
                setPendingConfirmMsg(null);
                setSetupError(null);
              }}
              style={{
                background: '#eef2ff',
                border: '1px solid #c7d2fe',
                borderRadius: '8px',
                padding: '0.4rem 0.85rem',
                fontSize: '0.85rem',
                fontWeight: 600,
                color: '#3730a3',
                cursor: 'pointer',
              }}
            >
              🎓 Change Board / Class
            </button>
          )}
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
      </div>

      {setupOpen && boardsCatalog && (() => {
        const filteredBoards = boardsCatalog.boards.filter(
          (b) => !b.state_code || b.state_code === 'national' || b.state_code === draftState
        );
        const visibleBoards = filteredBoards.length > 0 ? filteredBoards : boardsCatalog.boards;
        const activeBoard = visibleBoards.find((b) => b.board_code === draftBoard) || visibleBoards[0];
        const uniqueClasses = Array.from(
          new Map(activeBoard.class_options.map((o) => [o.class_or_year, o])).values()
        );
        const streamsForClass = activeBoard.class_options
          .filter((o) => o.class_or_year === draftClass && o.stream_code)
          .map((o) => o.stream_code as string);
        const currentOpt =
          activeBoard.class_options.find(
            (o) =>
              o.class_or_year === draftClass &&
              (!o.stream_code || o.stream_code === draftStream)
          ) || activeBoard.class_options[0];
        return (
          <div
            data-testid="curriculum-setup-bar"
            style={{
              background: '#f8fafc',
              border: '1px solid #cbd5e1',
              borderRadius: '14px',
              padding: '1rem',
              display: 'flex',
              flexDirection: 'column',
              gap: '0.75rem',
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center' }}>
              <label style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                State:{' '}
                <select
                  data-testid="setup-state-select"
                  value={draftState}
                  onChange={(e) => {
                    const ns = e.target.value;
                    setDraftState(ns);
                    setPendingConfirmMsg(null);
                    const stateDefaultBoard = ns === 'telangana' ? 'ts_ssc' : 'ap_ssc';
                    const nextBoard =
                      boardsCatalog.boards.find(
                        (b) =>
                          b.board_code === stateDefaultBoard &&
                          (!b.state_code || b.state_code === ns)
                      )?.board_code ||
                      boardsCatalog.boards.find(
                        (b) => !b.state_code || b.state_code === 'national' || b.state_code === ns
                      )?.board_code ||
                      draftBoard;
                    setDraftBoard(nextBoard);
                    syncDraftFromBoard(boardsCatalog, nextBoard, 10, '');
                  }}
                >
                  <option value="andhra_pradesh">Andhra Pradesh</option>
                  <option value="telangana">Telangana</option>
                </select>
              </label>

              <label style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                Board:{' '}
                <select
                  data-testid="setup-board-select"
                  value={draftBoard}
                  onChange={(e) => {
                    const nb = e.target.value;
                    setDraftBoard(nb);
                    setPendingConfirmMsg(null);
                    syncDraftFromBoard(boardsCatalog, nb, 10, '');
                  }}
                >
                  {visibleBoards.map((b) => (
                    <option key={b.board_code} value={b.board_code}>
                      {b.board_name}
                    </option>
                  ))}
                </select>
              </label>

              <label style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                Session:{' '}
                <select
                  data-testid="setup-year-select"
                  value={draftYear}
                  onChange={(e) => setDraftYear(e.target.value)}
                >
                  {activeBoard.academic_years.map((ay) => (
                    <option key={ay} value={ay}>
                      {ay}
                    </option>
                  ))}
                </select>
              </label>

              <label style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                Class / Year:{' '}
                <select
                  data-testid="setup-class-select"
                  value={draftClass}
                  onChange={(e) => {
                    const nc = Number(e.target.value);
                    setDraftClass(nc);
                    setPendingConfirmMsg(null);
                    syncDraftFromBoard(boardsCatalog, draftBoard, nc, draftStream);
                  }}
                >
                  {uniqueClasses.map((opt) => (
                    <option key={opt.class_or_year} value={opt.class_or_year}>
                      {opt.class_label} — {opt.pathway_label}
                    </option>
                  ))}
                </select>
              </label>

              {streamsForClass.length > 0 && (
                <label style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                  Stream:{' '}
                  <select
                    data-testid="setup-stream-select"
                    value={draftStream || streamsForClass[0]}
                    onChange={(e) => {
                      const ns = e.target.value;
                      setDraftStream(ns);
                      syncDraftFromBoard(boardsCatalog, draftBoard, draftClass, ns);
                    }}
                  >
                    {streamsForClass.map((st) => (
                      <option key={st} value={st}>
                        {st}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              <label style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                Medium:{' '}
                <select
                  data-testid="setup-medium-select"
                  value={draftMedium}
                  onChange={(e) => setDraftMedium(e.target.value)}
                >
                  {activeBoard.mediums.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {currentOpt && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', alignItems: 'center' }}>
                <span style={{ fontSize: '0.8rem', color: '#475569', fontWeight: 600 }}>Subjects:</span>
                {currentOpt.subjects.map((sub) => {
                  const selected = draftSubjects.includes(sub);
                  return (
                    <button
                      key={sub}
                      type="button"
                      onClick={() =>
                        setDraftSubjects((prev) =>
                          prev.includes(sub)
                            ? prev.length > 1
                              ? prev.filter((x) => x !== sub)
                              : prev
                            : [...prev, sub]
                        )
                      }
                      style={{
                        padding: '0.2rem 0.55rem',
                        borderRadius: '999px',
                        border: selected ? '1px solid #4f46e5' : '1px solid #cbd5e1',
                        background: selected ? '#eef2ff' : '#ffffff',
                        color: selected ? '#3730a3' : '#64748b',
                        fontSize: '0.76rem',
                        fontWeight: 600,
                        cursor: 'pointer',
                      }}
                    >
                      {selected ? '✓ ' : ''}
                      {sub}
                    </button>
                  );
                })}
              </div>
            )}

            {setupError && (
              <div role="alert" style={{ color: '#b91c1c', fontSize: '0.82rem' }}>
                {setupError}
              </div>
            )}

            {pendingConfirmMsg && (
              <div
                data-testid="curriculum-change-confirm"
                style={{
                  background: '#fefce8',
                  border: '1px solid #fde047',
                  borderRadius: '8px',
                  padding: '0.6rem 0.8rem',
                  fontSize: '0.82rem',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                }}
              >
                <span>{pendingConfirmMsg}</span>
                <button
                  type="button"
                  data-testid="confirm-curriculum-switch-btn"
                  disabled={savingSetup}
                  onClick={() => handleSaveCurriculumProfile(true)}
                  style={{
                    background: '#4f46e5',
                    color: '#ffffff',
                    border: 'none',
                    borderRadius: '6px',
                    padding: '0.35rem 0.75rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  {savingSetup ? 'Saving...' : '✓ Confirm Curriculum Switch'}
                </button>
              </div>
            )}

            {!pendingConfirmMsg && (
              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <button
                  type="button"
                  data-testid="save-curriculum-profile-btn"
                  disabled={savingSetup}
                  onClick={() => handleSaveCurriculumProfile(false)}
                  style={{
                    background: '#4f46e5',
                    color: '#ffffff',
                    border: 'none',
                    borderRadius: '8px',
                    padding: '0.4rem 0.9rem',
                    fontSize: '0.83rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  {savingSetup ? 'Saving...' : 'Save Curriculum Selection'}
                </button>
              </div>
            )}
          </div>
        );
      })()}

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
