import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { CurriculumNavigator } from '../components/CurriculumNavigator';
import * as api from '../services/api';

const MOCK_CURRICULUM: api.MyCurriculumResponse = {
  student_id: 'std_test_curr_10',
  education_level: 'school',
  grade_or_year: 10,
  group_stream: null,
  curriculum: [
    {
      subject_id: 'subj_school_math',
      subject_name: 'Mathematics',
      source_board: 'NCERT / CBSE',
      textbook_edition: '2024 Edition',
      document_reference: 'NCERT-MATH-10',
      topics: [
        {
          topic_id: 'top_math_10_quad',
          chapter_number: 4,
          chapter_title: 'Quadratic Equations',
          chapter_title_telugu: 'వర్గ సమీకరణాలు',
          section_name: 'Standard Form and Roots',
          learning_objectives_json: JSON.stringify(['Solve quadratic equations']),
          verified_formulas_json: JSON.stringify(['ax^2 + bx + c = 0']),
          concept_summary_json: JSON.stringify([{ concept: 'Quadratic Formula' }]),
          source_board: 'NCERT / CBSE',
        },
      ],
    },
    {
      subject_id: 'subj_school_sci',
      subject_name: 'Science',
      source_board: 'NCERT / CBSE',
      textbook_edition: '2024 Edition',
      document_reference: 'NCERT-SCI-10',
      topics: [
        {
          topic_id: 'top_sci_10_light',
          chapter_number: 10,
          chapter_title: 'Light – Reflection and Refraction',
          chapter_title_telugu: 'కాంతి – పరావర్తనం మరియు వక్రీభవనం',
          section_name: 'Spherical Mirrors and Lenses',
          learning_objectives_json: JSON.stringify(['Laws of reflection']),
          verified_formulas_json: JSON.stringify(['1/f = 1/v + 1/u']),
          concept_summary_json: JSON.stringify([{ concept: 'Mirror Formula' }]),
          source_board: 'NCERT / CBSE',
        },
        {
          topic_id: 'top_sci_10_chem',
          chapter_number: 1,
          chapter_title: 'Chemical Reactions and Equations',
          chapter_title_telugu: 'రసాయన చర్యలు మరియు సమీకరణాలు',
          section_name: 'Balancing Chemical Equations',
          learning_objectives_json: JSON.stringify(['Balance reactions']),
          verified_formulas_json: null,
          concept_summary_json: null,
          source_board: 'NCERT / CBSE',
        },
      ],
    },
  ],
};

describe('CurriculumNavigator Component', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders loading indicator initially, then displays subjects and chapters', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);

    render(<CurriculumNavigator onSelectTopic={vi.fn()} />);

    expect(screen.getByText(/Loading Syllabus Curriculum.../i)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/Curriculum & Chapter Navigator/i)).toBeInTheDocument();
      expect(screen.getByText(/Class 10/i)).toBeInTheDocument();
      expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
      expect(screen.getByText(/వర్గ సమీకరణాలు/i)).toBeInTheDocument();
      expect(screen.getByText(/Light – Reflection and Refraction/i)).toBeInTheDocument();
    });

    // Check subject headers
    expect(screen.getByRole('heading', { name: /Mathematics/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Science/i })).toBeInTheDocument();
  });

  it('filters chapters using search input by English title and Telugu script', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);

    render(<CurriculumNavigator onSelectTopic={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
    });

    const searchInput = screen.getByTestId('curriculum-search-input');

    // Search by English keyword
    fireEvent.change(searchInput, { target: { value: 'Light' } });
    expect(screen.getByText(/Light – Reflection and Refraction/i)).toBeInTheDocument();
    expect(screen.queryByText(/Quadratic Equations/i)).not.toBeInTheDocument();

    // Search by Telugu keyword
    fireEvent.change(searchInput, { target: { value: 'రసాయన' } });
    expect(screen.getByText(/Chemical Reactions and Equations/i)).toBeInTheDocument();
    expect(screen.queryByText(/Light – Reflection and Refraction/i)).not.toBeInTheDocument();
  });

  it('filters by subject buttons', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);

    render(<CurriculumNavigator onSelectTopic={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
    });

    // Click Mathematics subject button
    const mathBtn = screen.getByRole('button', { name: /Mathematics/i });
    fireEvent.click(mathBtn);

    expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
    expect(screen.queryByText(/Light – Reflection and Refraction/i)).not.toBeInTheDocument();
  });

  it('fires onSelectTopic when "Start Learning Chapter" is clicked', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);
    const mockSelect = vi.fn();

    render(<CurriculumNavigator onSelectTopic={mockSelect} />);

    await waitFor(() => {
      expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
    });

    const startBtns = screen.getAllByText(/Start Learning Chapter/i);
    fireEvent.click(startBtns[0]);

    expect(mockSelect).toHaveBeenCalledWith(
      'top_math_10_quad',
      'Quadratic Equations',
      'Mathematics'
    );
  });

  it('highlights currently active topic with badge', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);

    render(
      <CurriculumNavigator
        activeTopicId="top_math_10_quad"
        onSelectTopic={vi.fn()}
      />
    );

    await waitFor(() => {
      expect(screen.getByText(/✓ Active Lesson/i)).toBeInTheDocument();
      expect(screen.getByText(/✓ Selected as Active Topic/i)).toBeInTheDocument();
    });
  });

  it('handles error state and allows retry', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockRejectedValueOnce(new Error('Syllabus network error'));

    render(<CurriculumNavigator onSelectTopic={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText(/Unable to load syllabus/i)).toBeInTheDocument();
      expect(screen.getByText(/Syllabus network error/i)).toBeInTheDocument();
    });

    // Retry success
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);
    fireEvent.click(screen.getByText(/Try Again/i));

    await waitFor(() => {
      expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
    });
  });

  it('calls onBackToTutor when back button is clicked', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);
    const mockBack = vi.fn();

    render(<CurriculumNavigator onSelectTopic={vi.fn()} onBackToTutor={mockBack} />);

    await waitFor(() => {
      expect(screen.getByText(/← Back to Tutor/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/← Back to Tutor/i));
    expect(mockBack).toHaveBeenCalledTimes(1);
  });
});
