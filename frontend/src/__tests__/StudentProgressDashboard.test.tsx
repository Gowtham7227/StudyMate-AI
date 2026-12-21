import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { StudentProgressDashboard } from '../components/StudentProgressDashboard';
import * as api from '../services/api';

const MOCK_SUMMARY: api.ProgressSummaryResponse = {
  student_id: 'std_test_123',
  student_nickname: 'Abhinav',
  education_level: 'school',
  grade_or_year: 10,
  group_stream: null,
  overall_mastery: 0.75,
  overall_mastery_percentage: 75.0,
  total_curriculum_topics: 3,
  topics_attempted: 2,
  topics_mastered: 1,
  topics_needing_revision: 1,
  total_practice_count: 5,
  subject_breakdown: [
    {
      subject_id: 'subj_school_math',
      subject_name: 'Mathematics',
      total_topics: 1,
      topics_attempted: 1,
      topics_mastered: 1,
      topics_needing_revision: 0,
      average_mastery: 0.9,
      average_mastery_percentage: 90.0,
    },
    {
      subject_id: 'subj_school_sci',
      subject_name: 'Science',
      total_topics: 2,
      topics_attempted: 1,
      topics_mastered: 0,
      topics_needing_revision: 1,
      average_mastery: 0.6,
      average_mastery_percentage: 60.0,
    },
  ],
  weak_topics: [
    {
      topic_id: 'top_sci_10_light',
      chapter_title: 'Light – Reflection and Refraction',
      chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
      subject_name: 'Science',
      mastery_score: 0.55,
      mastery_percentage: 55.0,
      practice_count: 2,
      needs_revision: true,
    },
  ],
  recent_activity: [
    {
      topic_id: 'top_math_10_quad',
      chapter_title: 'Quadratic Equations',
      chapter_title_telugu: 'వర్గ సమీకరణాలు',
      subject_name: 'Mathematics',
      mastery_score: 0.9,
      mastery_percentage: 90.0,
      practice_count: 3,
      last_practiced_at: '2026-11-20T10:00:00Z',
    },
  ],
};

const MOCK_TOPIC_LIST: api.TopicProgressListResponse = {
  student_id: 'std_test_123',
  total_topics: 3,
  topics: [
    {
      topic_id: 'top_math_10_quad',
      subject_id: 'subj_school_math',
      subject_name: 'Mathematics',
      chapter_number: 4,
      chapter_title: 'Quadratic Equations',
      chapter_title_telugu: 'వర్గ సమీకరణాలు',
      section_name: 'Quadratic Formula',
      mastery_score: 0.9,
      mastery_percentage: 90.0,
      practice_count: 3,
      needs_revision: false,
      last_practiced_at: '2026-11-20T10:00:00Z',
      status: 'mastered',
    },
    {
      topic_id: 'top_sci_10_light',
      subject_id: 'subj_school_sci',
      subject_name: 'Science',
      chapter_number: 10,
      chapter_title: 'Light – Reflection and Refraction',
      chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
      section_name: 'Spherical Mirrors',
      mastery_score: 0.55,
      mastery_percentage: 55.0,
      practice_count: 2,
      needs_revision: true,
      last_practiced_at: '2026-11-20T09:00:00Z',
      status: 'in_progress',
    },
    {
      topic_id: 'top_sci_10_chem',
      subject_id: 'subj_school_sci',
      subject_name: 'Science',
      chapter_number: 1,
      chapter_title: 'Chemical Reactions and Equations',
      chapter_title_telugu: 'రసాయన చర్యలు మరియు సమీకరణాలు',
      section_name: 'Types of Reactions',
      mastery_score: 0.0,
      mastery_percentage: 0.0,
      practice_count: 0,
      needs_revision: false,
      last_practiced_at: null,
      status: 'not_started',
    },
  ],
};

describe('StudentProgressDashboard Component', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders loading indicator initially, then displays progress KPIs', async () => {
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(MOCK_SUMMARY);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);

    render(<StudentProgressDashboard />);

    expect(screen.getByText(/Loading Learning Progress.../i)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/75%/i)).toBeInTheDocument();
      expect(screen.getByText(/Abhinav/i)).toBeInTheDocument();
      expect(screen.getByText(/Class 10/i)).toBeInTheDocument();
    });

    // Check KPI Cards
    expect(screen.getByText(/TOPICS MASTERED/i)).toBeInTheDocument();
    expect(screen.getByText(/NEEDS REVISION/i)).toBeInTheDocument();
    expect(screen.getByText(/PRACTICE TURNS/i)).toBeInTheDocument();
  });

  it('handles error state and allows retry', async () => {
    vi.spyOn(api, 'getProgressSummary').mockRejectedValueOnce(new Error('Network error'));

    render(<StudentProgressDashboard />);

    await waitFor(() => {
      expect(screen.getByText(/Unable to load progress/i)).toBeInTheDocument();
      expect(screen.getByText(/Network error/i)).toBeInTheDocument();
    });

    // Mock success on retry
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(MOCK_SUMMARY);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);

    fireEvent.click(screen.getByText(/Try Again/i));

    await waitFor(() => {
      expect(screen.getByText(/75%/i)).toBeInTheDocument();
    });
  });

  it('renders weak topics and fires onSelectTopicForPractice when "Practice Now" is clicked', async () => {
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(MOCK_SUMMARY);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);
    const mockSelectTopic = vi.fn();

    render(<StudentProgressDashboard onSelectTopicForPractice={mockSelectTopic} />);

    await waitFor(() => {
      expect(screen.getByText(/Recommended Focus & Revision Topics/i)).toBeInTheDocument();
      expect(screen.getByText(/Light – Reflection and Refraction/i)).toBeInTheDocument();
      expect(screen.getByText(/కాంతి – పరావర్తనం మరియు వక్రీభవనం/i)).toBeInTheDocument();
    });

    const practiceBtn = screen.getByText(/🎯 Practice Now/i);
    fireEvent.click(practiceBtn);

    expect(mockSelectTopic).toHaveBeenCalledWith(
      'top_sci_10_light',
      'Light – Reflection and Refraction'
    );
  });

  it('switches to syllabus topics tab and displays topic statuses', async () => {
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(MOCK_SUMMARY);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);

    render(<StudentProgressDashboard />);

    await waitFor(() => {
      expect(screen.getByText(/75%/i)).toBeInTheDocument();
    });

    // Switch to syllabus tab
    const syllabusTab = screen.getByText(/Full Curriculum Topics/i);
    fireEvent.click(syllabusTab);

    // Verify all 3 topics rendered with status badges
    expect(screen.getByText(/Chemical Reactions and Equations/i)).toBeInTheDocument();
    expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
    expect(screen.getByText(/Not Started/i)).toBeInTheDocument();
    expect(screen.getByText(/Mastered 🏆/i)).toBeInTheDocument();
  });

  it('calls onBackToTutor when back button is clicked', async () => {
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(MOCK_SUMMARY);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);
    const mockBack = vi.fn();

    render(<StudentProgressDashboard onBackToTutor={mockBack} />);

    await waitFor(() => {
      expect(screen.getByText(/← Back to Tutor/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/← Back to Tutor/i));
    expect(mockBack).toHaveBeenCalledTimes(1);
  });

  it('handles empty student history without fabricating mastery or accuracy', async () => {
    const emptySummary: api.ProgressSummaryResponse = {
      ...MOCK_SUMMARY,
      overall_mastery: 0,
      overall_mastery_percentage: 0,
      reliable_overall_mastery: null,
      reliable_overall_mastery_percentage: null,
      questions_answered: 0,
      evaluated_questions: 0,
      overall_accuracy: null,
      overall_accuracy_percentage: null,
      overall_confidence_score: 0,
      overall_evidence_level: 'none',
      has_sufficient_evidence: false,
      topics_attempted: 0,
      topics_mastered: 0,
      topics_needing_revision: 0,
      total_practice_count: 0,
      weak_topics: [],
      recent_activity: [],
      adaptive_recommendation: {
        topic_id: 'top_math_10_quad',
        topic_title: 'Quadratic Equations',
        difficulty: 'easy',
        reason_code: 'new_student_diagnostic',
        reason: 'Foundational practice: starting with a diagnostic question.',
        evidence_confidence: 0,
        evidence_level: 'none',
        revision_priority: 'low',
        selection_mode: 'personalized_diagnostic',
        topic_status: 'not_started',
      },
    };
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(emptySummary);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);
    const onStartQuiz = vi.fn();

    render(<StudentProgressDashboard onStartAdaptiveQuiz={onStartQuiz} />);

    await waitFor(() => {
      expect(screen.getByTestId('empty-history-state')).toBeInTheDocument();
      expect(screen.getByTestId('overall-insufficient-badge')).toBeInTheDocument();
    });

    expect(screen.getByText(/Needs ≥ 3 evaluated answers/i)).toBeInTheDocument();
    expect(screen.getByTestId('kpi-confidence')).toHaveTextContent(/No Evidence/i);

    fireEvent.click(screen.getByText(/Start Diagnostic Quiz/i));
    expect(onStartQuiz).toHaveBeenCalledWith('top_math_10_quad', 'Quadratic Equations', 'easy');
  });

  it('never labels a topic Mastered with insufficient evidence (< 3 attempts)', async () => {
    const insuffSummary: api.ProgressSummaryResponse = {
      ...MOCK_SUMMARY,
      evaluated_questions: 1,
      questions_answered: 1,
      overall_accuracy: null,
      overall_accuracy_percentage: null,
      overall_confidence_score: 0.15,
      overall_evidence_level: 'insufficient',
      has_sufficient_evidence: false,
      reliable_overall_mastery_percentage: null,
    };
    const insuffTopics: api.TopicProgressListResponse = {
      student_id: 'std_test_123',
      total_topics: 1,
      topics: [
        {
          ...MOCK_TOPIC_LIST.topics[0],
          status: 'mastered', // even if legacy status says mastered, <3 evals must block Mastered label
          knowledge_status: 'insufficient_evidence',
          evaluated_questions: 1,
          calibrated_mastery: 0.62,
          calibrated_mastery_percentage: 62,
          confidence_score: 0.15,
          evidence_level: 'insufficient',
          trend: 'insufficient_data',
        },
      ],
    };
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(insuffSummary);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(insuffTopics);

    render(<StudentProgressDashboard />);

    await waitFor(() => {
      expect(screen.getByTestId('topic-status-top_math_10_quad')).toHaveTextContent(/Insufficient Evidence/i);
    });
    expect(screen.getByTestId('topic-status-top_math_10_quad')).not.toHaveTextContent(/Mastered|Strong/i);
    expect(screen.getByTestId('kpi-confidence')).toHaveTextContent(/15%/);
    expect(screen.getByTestId('kpi-accuracy-questions')).toHaveTextContent(/Needs ≥ 3 evaluated answers/i);
  });

  it('displays Strong, Developing, Weak statuses plus Improving and Declining trends cleanly', async () => {
    const fullSummary: api.ProgressSummaryResponse = {
      ...MOCK_SUMMARY,
      has_sufficient_evidence: true,
      evaluated_questions: 12,
      questions_answered: 12,
      overall_accuracy_percentage: 75,
      overall_confidence_score: 0.92,
      overall_evidence_level: 'high',
      reliable_overall_mastery_percentage: 76,
      knowledge_profile: {
        student_id: 'std_test_123',
        strong_topics: [],
        weak_topics: [],
        revision_due_topics: [],
        insufficient_evidence_topics: [],
        improving_topics: [],
        declining_topics: [
          {
            topic_id: 'top_sci_10_light',
            topic_title: 'Light – Reflection and Refraction',
            evaluated_questions: 4,
            evidence_level: 'moderate',
            status: 'weak',
            trend: 'declining',
            needs_revision: true,
            repeated_misconception_count: 1,
          },
        ],
        repeated_misconceptions: [
          {
            topic_id: 'top_sci_10_light',
            topic_title: 'Light – Reflection and Refraction',
            occurrence_count: 2,
          },
        ],
        totals: {
          topics_started: 3,
          topics_strong: 1,
          topics_weak: 1,
          topics_revision_needed: 1,
          topics_insufficient_evidence: 0,
          total_attempted_questions: 12,
          total_evaluated_questions: 12,
        },
      },
    };
    const multiStatusTopics: api.TopicProgressListResponse = {
      student_id: 'std_test_123',
      total_topics: 3,
      topics: [
        {
          ...MOCK_TOPIC_LIST.topics[0],
          knowledge_status: 'strong',
          calibrated_mastery: 0.92,
          calibrated_mastery_percentage: 92,
          confidence_score: 0.9,
          evidence_level: 'high',
          trend: 'improving',
          evaluated_questions: 6,
          repeated_misconception_count: 0,
        },
        {
          ...MOCK_TOPIC_LIST.topics[1],
          knowledge_status: 'weak',
          calibrated_mastery: 0.42,
          calibrated_mastery_percentage: 42,
          confidence_score: 0.7,
          evidence_level: 'moderate',
          trend: 'declining',
          evaluated_questions: 4,
          repeated_misconception_count: 1,
        },
        {
          ...MOCK_TOPIC_LIST.topics[2],
          status: 'in_progress',
          knowledge_status: 'developing',
          calibrated_mastery: 0.68,
          calibrated_mastery_percentage: 68,
          confidence_score: 0.6,
          evidence_level: 'moderate',
          trend: 'stable',
          evaluated_questions: 3,
          practice_count: 3,
          last_practiced_at: '2026-11-22T10:00:00Z',
        },
      ],
    };
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(fullSummary);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(multiStatusTopics);

    render(<StudentProgressDashboard />);

    await waitFor(() => {
      expect(screen.getByTestId('topic-status-top_math_10_quad')).toHaveTextContent(/Strong/i);
    });
    expect(screen.getByTestId('topic-status-top_sci_10_light')).toHaveTextContent(/Weak/i);
    expect(screen.getByTestId('topic-status-top_sci_10_chem')).toHaveTextContent(/Developing/i);
    expect(screen.getByText(/↗ Improving/i)).toBeInTheDocument();
    expect(screen.getByText(/↘ Declining/i)).toBeInTheDocument();
    expect(screen.getByText(/→ Stable/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Repeated pattern noticed/i).length).toBeGreaterThan(0);
    // Ensure internal DB keys are not surfaced in overview
    expect(screen.queryByText(/Concept Key/i)).not.toBeInTheDocument();
  });

  it('passes student auth context once per load without duplicate requests and handles 401 errors safely', async () => {
    const authCtx: api.StudentAuthContext = { token: 'jwt_tok_abc', csrfToken: 'csrf_xyz' };
    const authErr = new api.ApiError(401, 'Invalid token');
    const summarySpy = vi.spyOn(api, 'getProgressSummary').mockRejectedValueOnce(authErr);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);

    render(<StudentProgressDashboard auth={authCtx} />);

    await waitFor(() => {
      expect(screen.getByTestId('dashboard-error')).toBeInTheDocument();
    });
    expect(summarySpy).toHaveBeenCalledTimes(1);
    expect(summarySpy).toHaveBeenCalledWith(authCtx);
    expect(screen.getByText(/sign in or register/i)).toBeInTheDocument();
    expect(screen.queryByText(/75%/i)).not.toBeInTheDocument();
  });

  it('renders adaptive quiz recommendation card with complexity disclaimer and starts quiz workflow', async () => {
    const recSummary: api.ProgressSummaryResponse = {
      ...MOCK_SUMMARY,
      has_sufficient_evidence: true,
      evaluated_questions: 5,
      questions_answered: 5,
      overall_accuracy_percentage: 80,
      overall_confidence_score: 0.8,
      overall_evidence_level: 'high',
      adaptive_recommendation: {
        topic_id: 'top_math_10_quad',
        topic_title: 'Quadratic Equations',
        difficulty: 'challenging',
        reason_code: 'strong_consistent_challenge',
        reason: 'Challenge practice: consistent strong performance.',
        evidence_confidence: 0.8,
        evidence_level: 'high',
        revision_priority: 'none',
        selection_mode: 'personalized_progression',
        topic_status: 'strong',
      },
    };
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce(recSummary);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);
    const onStartAdaptiveQuiz = vi.fn();

    render(<StudentProgressDashboard onStartAdaptiveQuiz={onStartAdaptiveQuiz} />);

    await waitFor(() => {
      expect(screen.getByTestId('adaptive-quiz-recommendation')).toBeInTheDocument();
    });

    expect(screen.getByTestId('recommended-difficulty-pill')).toHaveTextContent(
      /Recommended Difficulty: Challenging/i
    );
    expect(screen.getByTestId('recommendation-confidence-pill')).toHaveTextContent(/High Confidence \(80%\)/i);
    expect(screen.getByText(/Challenge practice: consistent strong performance\./i)).toBeInTheDocument();
    expect(screen.getByTestId('difficulty-disclaimer')).toHaveTextContent(
      /does not guarantee independent verification of generated question complexity/i
    );

    fireEvent.click(screen.getByTestId('start-recommended-quiz-btn'));
    expect(onStartAdaptiveQuiz).toHaveBeenCalledWith(
      'top_math_10_quad',
      'Quadratic Equations',
      'challenging'
    );
  });

  it('supports Telugu and English localization, mobile-friendly structure, and chart accessibility', async () => {
    vi.spyOn(api, 'getProgressSummary').mockResolvedValueOnce({
      ...MOCK_SUMMARY,
      preferred_language: 'te-IN',
      has_sufficient_evidence: true,
      evaluated_questions: 5,
      questions_answered: 5,
      overall_accuracy_percentage: 80,
    });
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValueOnce(MOCK_TOPIC_LIST);

    render(<StudentProgressDashboard preferredLanguage="te-IN" />);

    await waitFor(() => {
      expect(screen.getByText(/అభ్యాస ప్రగతి & నైపుణ్యం/i)).toBeInTheDocument();
    });

    // Accessible chart and responsive container classes present
    const chart = screen.getByRole('img', { name: /సబ్జెక్టుల వారీ నైపుణ్యం చార్ట్/i });
    expect(chart).toBeInTheDocument();
    const root = screen.getByTestId('student-learning-dashboard');
    expect(root.className).toContain('spd-dashboard');
    expect(screen.getByRole('tablist')).toBeInTheDocument();

    // Toggle back to English
    fireEvent.click(screen.getByTestId('lang-toggle-en'));
    expect(screen.getByText(/Learning Progress & Mastery/i)).toBeInTheDocument();
  });
});
