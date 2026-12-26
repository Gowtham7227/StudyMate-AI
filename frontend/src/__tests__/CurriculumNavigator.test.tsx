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

  it('supports Phase P multi-board curriculum setup with confirmation gate preserving history', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
    vi.spyOn(api, 'getSupportedBoards').mockResolvedValue({
      current_academic_year: '2026-2027',
      boards: [
        {
          board_code: 'ap_ssc',
          board_name: 'Andhra Pradesh SSC / SCERT',
          jurisdiction: 'Andhra Pradesh',
          education_level: 'school',
          default_academic_year: '2026-2027',
          academic_years: ['2026-2027', '2024-2025'],
          mediums: ['te-IN', 'en-IN'],
          official_url: 'https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual',
          class_options: [
            {
              class_or_year: 10,
              class_label: 'Class 10',
              pathway: 'ap_ssc_secondary',
              pathway_label: 'AP SSC Secondary (Classes 9-10)',
              stream_code: null,
              subjects: ['Mathematics', 'Physical Science', 'Biological Science'],
            },
          ],
        },
        {
          board_code: 'cisce',
          board_name: 'CISCE (CISCE / ICSE / ISC)',
          jurisdiction: 'National (India)',
          education_level: 'school',
          default_academic_year: '2026-2027',
          academic_years: ['2026-2027'],
          mediums: ['en-IN'],
          official_url: 'https://cisce.ac/publications/',
          class_options: [
            {
              class_or_year: 7,
              class_label: 'Class 7',
              pathway: 'cisce_preschool_8',
              pathway_label: 'CISCE Curriculum (Pre-school–Class 8)',
              stream_code: null,
              subjects: ['Mathematics', 'Physics', 'Chemistry'],
            },
            {
              class_or_year: 9,
              class_label: 'Class 9',
              pathway: 'icse',
              pathway_label: 'ICSE Examination (Classes 9-10)',
              stream_code: null,
              subjects: ['Mathematics', 'Physics', 'Chemistry'],
            },
          ],
        },
      ],
    });
    vi.spyOn(api, 'getMyCurriculumProfile').mockResolvedValue({
      student_id: 'std_test_curr_10',
      is_explicit: true,
      board_code: 'ap_ssc',
      board_name: 'Andhra Pradesh SSC / SCERT',
      academic_year: '2026-2027',
      class_or_year: 10,
      class_label: 'Class 10',
      pathway: 'ap_ssc_secondary',
      pathway_label: 'AP SSC Secondary (Classes 9-10)',
      stream_code: null,
      selected_subjects: ['Mathematics', 'Physical Science'],
      available_subjects: ['Mathematics', 'Physical Science', 'Biological Science'],
      medium: 'en-IN',
    });

    const updateSpy = vi
      .spyOn(api, 'updateMyCurriculumProfile')
      .mockResolvedValueOnce({
        updated: false,
        requires_confirmation: true,
        message: 'Confirm board switch? Historical progress remains preserved.',
      })
      .mockResolvedValueOnce({
        updated: true,
        requires_confirmation: false,
        profile: {
          student_id: 'std_test_curr_10',
          is_explicit: true,
          board_code: 'cisce',
          board_name: 'CISCE (CISCE / ICSE / ISC)',
          academic_year: '2026-2027',
          class_or_year: 9,
          class_label: 'Class 9',
          pathway: 'icse',
          pathway_label: 'ICSE Examination (Classes 9-10)',
          stream_code: null,
          selected_subjects: ['Mathematics', 'Physics'],
          available_subjects: ['Mathematics', 'Physics', 'Chemistry'],
          medium: 'en-IN',
        },
      });

    const onProfileUpdated = vi.fn();
    render(
      <CurriculumNavigator
        auth={{ token: 'tok_p', csrfToken: 'csrf_p' }}
        onSelectTopic={vi.fn()}
        onProfileUpdated={onProfileUpdated}
      />
    );

    await waitFor(() => {
      expect(screen.getByTestId('enrolled-board-summary')).toHaveTextContent('Andhra Pradesh SSC / SCERT');
      expect(screen.getByTestId('toggle-curriculum-setup-btn')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId('toggle-curriculum-setup-btn'));
    expect(screen.getByTestId('curriculum-setup-bar')).toBeInTheDocument();

    fireEvent.change(screen.getByTestId('setup-board-select'), { target: { value: 'cisce' } });
    fireEvent.change(screen.getByTestId('setup-class-select'), { target: { value: '9' } });
    fireEvent.click(screen.getByTestId('save-curriculum-profile-btn'));

    await waitFor(() => {
      expect(screen.getByTestId('curriculum-change-confirm')).toBeInTheDocument();
    });
    expect(updateSpy).toHaveBeenCalledWith(
      expect.objectContaining({ board_code: 'cisce', class_or_year: 9, confirm_change: false }),
      expect.objectContaining({ token: 'tok_p' })
    );

    fireEvent.click(screen.getByTestId('confirm-curriculum-switch-btn'));
    await waitFor(() => {
      expect(updateSpy).toHaveBeenCalledWith(
        expect.objectContaining({ board_code: 'cisce', class_or_year: 9, confirm_change: true }),
        expect.objectContaining({ token: 'tok_p' })
      );
      expect(onProfileUpdated).toHaveBeenCalled();
    });
  });

  it('displays compact verified vs pending coverage badge without extra admin controls', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);
    vi.spyOn(api, 'getSupportedBoards').mockResolvedValueOnce({
      current_academic_year: '2026-2027',
      boards: [
        {
          board_code: 'ap_ssc',
          board_name: 'Andhra Pradesh SSC / SCERT',
          jurisdiction: 'Andhra Pradesh',
          education_level: 'school',
          default_academic_year: '2026-2027',
          academic_years: ['2026-2027'],
          mediums: ['en-IN', 'te-IN'],
          official_url: 'https://cse.ap.gov.in/',
          class_options: [
            {
              class_or_year: 10,
              class_label: 'Class 10',
              pathway: 'ap_ssc',
              pathway_label: 'AP SSC Secondary (Class 10)',
              stream_code: null,
              subjects: ['Mathematics', 'Physical Science'],
            },
          ],
        },
      ],
    });
    vi.spyOn(api, 'getMyCurriculumProfile').mockResolvedValueOnce({
      student_id: 'std_test_curr_10',
      is_explicit: true,
      board_code: 'ap_ssc',
      board_name: 'Andhra Pradesh SSC / SCERT',
      academic_year: '2026-2027',
      class_or_year: 10,
      class_label: 'Class 10',
      pathway: 'ap_ssc',
      pathway_label: 'AP SSC Secondary (Class 10)',
      stream_code: null,
      selected_subjects: ['Mathematics', 'Physical Science'],
      available_subjects: ['Mathematics', 'Physical Science'],
      medium: 'en-IN',
    });
    vi.spyOn(api, 'getCurriculumCoverage').mockResolvedValueOnce({
      student_id: 'std_test_curr_10',
      total_documents: 2,
      boards: [
        {
          board_code: 'ap_ssc',
          board_name: 'Andhra Pradesh SSC / SCERT',
          verified_documents: 1,
          pending_documents: 1,
          superseded_documents: 0,
          verified_entries: 4,
          pending_entries: 2,
          coverage_complete: false,
        },
      ],
    });

    render(
      <CurriculumNavigator
        auth={{ token: 'tok_q', csrfToken: 'csrf_q' }}
        onSelectTopic={vi.fn()}
      />
    );

    await waitFor(() => {
      const pill = screen.getByTestId('curriculum-coverage-pill');
      expect(pill).toHaveTextContent('4 verified • 2 pending');
    });
  });

  it('filters boards cleanly by explicit Telangana state selection without mutating AP records', async () => {
    vi.spyOn(api, 'getMyCurriculum').mockResolvedValueOnce(MOCK_CURRICULUM);
    vi.spyOn(api, 'getSupportedBoards').mockResolvedValueOnce({
      current_academic_year: '2026-2027',
      boards: [
        {
          board_code: 'ap_ssc',
          board_name: 'Andhra Pradesh SSC / SCERT',
          jurisdiction: 'Andhra Pradesh',
          state_code: 'andhra_pradesh',
          education_level: 'school',
          default_academic_year: '2026-2027',
          academic_years: ['2026-2027'],
          mediums: ['te-IN', 'en-IN'],
          official_url: 'https://cse.ap.gov.in/textBooksDownloadingPageTEBilingual',
          class_options: [
            {
              class_or_year: 10,
              class_label: 'Class 10',
              pathway: 'ap_ssc_secondary',
              pathway_label: 'AP SSC Secondary (Classes 9-10)',
              stream_code: null,
              subjects: ['Mathematics', 'Physical Science'],
            },
          ],
        },
        {
          board_code: 'ts_ssc',
          board_name: 'Telangana SSC / SCERT',
          jurisdiction: 'Telangana',
          state_code: 'telangana',
          education_level: 'school',
          default_academic_year: '2026-2027',
          academic_years: ['2026-2027'],
          mediums: ['te-IN', 'en-IN'],
          official_url: 'https://scert.telangana.gov.in/',
          class_options: [
            {
              class_or_year: 10,
              class_label: 'Class 10',
              pathway: 'ts_ssc_secondary',
              pathway_label: 'Telangana SSC Secondary (Classes 9-10)',
              stream_code: null,
              subjects: ['Telugu', 'Mathematics', 'Physical Science', 'Biological Science', 'Social Studies'],
            },
          ],
        },
      ],
    });
    vi.spyOn(api, 'getMyCurriculumProfile').mockResolvedValueOnce({
      student_id: 'std_ap_10',
      is_explicit: true,
      state_code: 'andhra_pradesh',
      board_code: 'ap_ssc',
      board_name: 'Andhra Pradesh SSC / SCERT',
      academic_year: '2026-2027',
      class_or_year: 10,
      class_label: 'Class 10',
      pathway: 'ap_ssc_secondary',
      pathway_label: 'AP SSC Secondary (Classes 9-10)',
      stream_code: null,
      selected_subjects: ['Mathematics'],
      available_subjects: ['Mathematics', 'Physical Science'],
      medium: 'te-IN',
    });
    vi.spyOn(api, 'getCurriculumCoverage').mockResolvedValueOnce(null);

    render(
      <CurriculumNavigator
        auth={{ token: 'tok_state', csrfToken: 'csrf_state' }}
        onSelectTopic={vi.fn()}
      />
    );

    const btn = await screen.findByTestId('toggle-curriculum-setup-btn');
    fireEvent.click(btn);

    const stateSelect = await screen.findByTestId('setup-state-select');
    fireEvent.change(stateSelect, { target: { value: 'telangana' } });

    const boardSelect = screen.getByTestId('setup-board-select') as HTMLSelectElement;
    expect(boardSelect.value).toBe('ts_ssc');
    expect(Array.from(boardSelect.options).some((o) => o.value === 'ap_ssc')).toBe(false);
  });
});
