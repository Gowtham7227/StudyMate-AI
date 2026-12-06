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
  subject_breakdown: [],
  weak_topics: [],
  recent_activity: [],
};

const MOCK_TOPICS: api.TopicProgressItem[] = [
  {
    topic_id: 'top_sci_10_light',
    subject_id: 'subj_school_sci',
    subject_name: 'Science',
    chapter_number: 10,
    chapter_title: 'Light – Reflection and Refraction',
    chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
    mastery_score: 0.55,
    mastery_percentage: 55.0,
    practice_count: 2,
    needs_revision: true,
    last_practiced_at: '2026-11-20T09:00:00Z',
    status: 'in_progress',
  },
];

const MOCK_MISCONCEPTIONS: api.MisconceptionsResponse = {
  student_id: 'std_test_123',
  total_active: 1,
  total_resolved: 1,
  active_misconceptions: [
    {
      id: 'misc_101',
      topic_id: 'top_sci_10_light',
      chapter_title: 'Light – Reflection and Refraction',
      chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
      concept_key: 'concave_mirror_focal_length_sign',
      title: 'Sign Convention Inversion for Concave Mirror',
      description: 'Student used positive focal length for concave mirror instead of negative.',
      category: 'sign_convention_error',
      occurrence_count: 2,
      status: 'active',
      confidence_score: 0.9,
      first_detected_at: '2026-11-20T10:00:00Z',
      last_observed_at: '2026-11-21T12:00:00Z',
    },
  ],
  resolved_misconceptions: [
    {
      id: 'misc_102',
      topic_id: 'top_sci_10_light',
      chapter_title: 'Light – Reflection and Refraction',
      chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
      concept_key: 'snells_law_ratio_confusion',
      title: 'Snell Law Ratio Conflation',
      description: 'Inverted refractive index ratio in refraction calculation.',
      category: 'formula_misapplication',
      occurrence_count: 1,
      status: 'resolved',
      confidence_score: 0.85,
      first_detected_at: '2026-11-19T08:00:00Z',
      last_observed_at: '2026-11-19T08:00:00Z',
      resolved_at: '2026-11-22T14:00:00Z',
      resolution_evidence: 'Turn turn_99: Demonstrated mastery with correct answer (score=1.00)',
    },
  ],
};

const MOCK_REVISION_SCHEDULE: api.RevisionScheduleResponse = {
  student_id: 'std_test_123',
  total_due: 1,
  total_upcoming: 1,
  due_topics: [
    {
      topic_id: 'top_sci_10_light',
      chapter_title: 'Light – Reflection and Refraction',
      chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
      chapter_number: 10,
      mastery_score: 0.55,
      mastery_percentage: 55.0,
      practice_count: 2,
      retention_interval_days: 1,
      successful_recalls: 0,
      needs_revision: true,
      next_review_due_at: '2026-11-24T00:00:00Z',
      last_reviewed_at: '2026-11-23T00:00:00Z',
      days_overdue: 2,
    },
  ],
  upcoming_topics: [
    {
      topic_id: 'top_math_10_quad',
      chapter_title: 'Quadratic Equations',
      chapter_number: 4,
      mastery_score: 0.9,
      mastery_percentage: 90.0,
      practice_count: 3,
      retention_interval_days: 7,
      successful_recalls: 3,
      needs_revision: false,
      next_review_due_at: '2026-11-30T10:00:00Z',
      last_reviewed_at: '2026-11-23T10:00:00Z',
      days_overdue: 0,
    },
  ],
};

describe('Learner Memory & Misconception Engine UI in StudentProgressDashboard', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.spyOn(api, 'getProgressSummary').mockResolvedValue(MOCK_SUMMARY);
    vi.spyOn(api, 'getTopicProgressList').mockResolvedValue({
      student_id: 'std_test_123',
      total_topics: 1,
      topics: MOCK_TOPICS,
    });
    vi.spyOn(api, 'getMisconceptions').mockResolvedValue(MOCK_MISCONCEPTIONS);
    vi.spyOn(api, 'getRevisionSchedule').mockResolvedValue(MOCK_REVISION_SCHEDULE);
  });

  it('renders tabs with active misconception and revision due counts', async () => {
    render(<StudentProgressDashboard />);

    await waitFor(() => {
      expect(screen.getByText(/Misconceptions \(1\)/i)).toBeInTheDocument();
      expect(screen.getByText(/Spaced Repetition \(1 Due\)/i)).toBeInTheDocument();
    });
  });

  it('switches to Misconceptions tab and renders active and resolved misconceptions', async () => {
    const mockPractice = vi.fn();
    render(<StudentProgressDashboard onSelectTopicForPractice={mockPractice} />);

    await waitFor(() => {
      expect(screen.getByText(/Misconceptions \(1\)/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/Misconceptions \(1\)/i));

    // Active misconception displayed
    expect(screen.getByText(/Active Concept Misconceptions \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Sign Convention Inversion for Concave Mirror/i)).toBeInTheDocument();
    expect(screen.getByText(/Observed 2x/i)).toBeInTheDocument();
    expect(screen.getByText(/SIGN CONVENTION ERROR/i)).toBeInTheDocument();

    // Resolved misconception displayed
    expect(screen.getByText(/Resolved Misconceptions \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Snell Law Ratio Conflation/i)).toBeInTheDocument();
    expect(screen.getByText(/Demonstrated mastery with correct answer/i)).toBeInTheDocument();

    // Click Target Practice
    const targetPracticeBtn = screen.getByText(/Target Practice/i);
    fireEvent.click(targetPracticeBtn);
    expect(mockPractice).toHaveBeenCalledWith('top_sci_10_light', 'Light – Reflection and Refraction');
  });

  it('switches to Spaced Repetition tab and allows review now on due topic', async () => {
    const mockPractice = vi.fn();
    render(<StudentProgressDashboard onSelectTopicForPractice={mockPractice} />);

    await waitFor(() => {
      expect(screen.getByText(/Spaced Repetition \(1 Due\)/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/Spaced Repetition \(1 Due\)/i));

    // Spaced repetition ladder explanation
    expect(screen.getByText(/1 → 3 → 7 → 14 → 30 Days/i)).toBeInTheDocument();

    // Due for review topic
    expect(screen.getByText(/Due for Review Now \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/2d overdue/i)).toBeInTheDocument();
    const reviewBtn = screen.getByRole('button', { name: /Review Now/i });
    expect(reviewBtn).toBeInTheDocument();

    // Upcoming topic
    expect(screen.getByText(/Upcoming Scheduled Reviews \(1\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();

    // Click Review Now
    fireEvent.click(reviewBtn);
    expect(mockPractice).toHaveBeenCalledWith('top_sci_10_light', 'Light – Reflection and Refraction');
  });
});
