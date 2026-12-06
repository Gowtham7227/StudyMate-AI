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
});
