import React from 'react';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { VoicePipelineApp } from '../components/VoicePipelineApp';
import * as api from '../services/api';

describe('VoicePipelineApp Full End-to-End Pipeline', () => {
  let mockGetUserMedia: any;
  let mockMediaRecorder: any;

  beforeEach(() => {
    vi.clearAllMocks();

    mockGetUserMedia = vi.fn().mockResolvedValue({
      getTracks: () => [{ stop: vi.fn() }],
    });

    Object.defineProperty(global.navigator, 'mediaDevices', {
      value: {
        getUserMedia: mockGetUserMedia,
      },
      writable: true,
      configurable: true,
    });

    mockMediaRecorder = vi.fn().mockImplementation(function (this: any) {
      this.state = 'inactive';
      this.ondataavailable = null;
      this.onstop = null;
      this.start = vi.fn(() => {
        this.state = 'recording';
      });
      this.stop = vi.fn(() => {
        this.state = 'inactive';
        if (this.ondataavailable) {
          this.ondataavailable({ data: new Blob(['audio-binary'], { type: 'audio/wav' }) });
        }
        if (this.onstop) {
          this.onstop();
        }
      });
    });
    (mockMediaRecorder as any).isTypeSupported = vi.fn().mockReturnValue(true);

    Object.defineProperty(global, 'MediaRecorder', {
      value: mockMediaRecorder,
      writable: true,
      configurable: true,
    });
  });

  it('completes the entire voice pipeline: Record -> Upload -> STT -> Correct -> Agent -> TTS Playback', async () => {
    // 1. Mock API calls
    vi.spyOn(api, 'uploadAudio').mockResolvedValueOnce({
      audio_id: 'aud_test_101',
      byte_size: 1024,
      mime_type: 'audio/wav',
    });

    vi.spyOn(api, 'transcribeAudio').mockResolvedValueOnce({
      audio_id: 'aud_test_101',
      transcript: 'కాంతి పరావర్తనం అంటే ఏమిటి?',
      language: 'te-IN',
    });

    vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
      session_id: 'sess_test_999',
      turn_id: 'turn_test_999',
      workflow: 'DIRECT_TEACHING',
      active_agent: 'teaching_agent',
      response_text: 'కాంతి ఒక ఉపరితలాన్ని తాకి తిరిగి అదే యానకంలోకి ప్రయాణించడాన్ని కాంతి పరావర్తనం అంటారు.',
      audio_url: '/api/v1/audio/aud_tts_synth_888',
    });

    const mockTtsBlob = new Blob(['tts-audio-bytes'], { type: 'audio/wav' });
    vi.spyOn(api, 'fetchAuthenticatedAudio').mockResolvedValueOnce(mockTtsBlob);

    render(<VoicePipelineApp />);

    // Step 1: Enable microphone and record
    expect(screen.getByText(/Step 1: Ask Your Question by Voice/i)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('enable-mic-btn'));

    await waitFor(() => screen.getByTestId('start-recording-btn'));
    fireEvent.click(screen.getByTestId('start-recording-btn'));

    await waitFor(() => screen.getByTestId('stop-recording-btn'));
    fireEvent.click(screen.getByTestId('stop-recording-btn'));

    await waitFor(() => screen.getByTestId('confirm-recording-btn'));
    fireEvent.click(screen.getByTestId('confirm-recording-btn'));

    // Step 2: Upload and STT transcription in progress
    await waitFor(() => {
      expect(api.uploadAudio).toHaveBeenCalledTimes(1);
      expect(api.transcribeAudio).toHaveBeenCalledWith('aud_test_101', expect.any(Object));
    });

    // Step 3: Transcript Review & Correction
    await waitFor(() => {
      expect(screen.getByText(/Step 3: Verify & Correct Spoken Transcript/i)).toBeInTheDocument();
      expect(screen.getByTestId('transcript-input')).toBeInTheDocument();
    });

    // Student corrects the transcript
    const textarea = screen.getByTestId('transcript-input');
    fireEvent.change(textarea, {
      target: { value: 'కాంతి పరావర్తనం అంటే ఏమిటి? దయచేసి ఉదాహరణతో చెప్పండి.' },
    });

    // Submit corrected transcript to tutor
    const sendBtn = screen.getByText(/Send to Tutor Agents/i);
    fireEvent.click(sendBtn);

    // Step 4: Multi-Agent Processing
    await waitFor(() => {
      expect(api.executeTutorTurn).toHaveBeenCalledWith(
        {
          user_message: 'కాంతి పరావర్తనం అంటే ఏమిటి? దయచేసి ఉదాహరణతో చెప్పండి.',
          audio_file_id: 'aud_test_101',
          synthesize_speech: true,
        },
        expect.any(Object)
      );
    });

    // Step 5: Tutor Response View with Text First and Audio Playback
    await waitFor(() => {
      expect(screen.getByText(/Step 5: Tutor Explanation & Spoken Audio/i)).toBeInTheDocument();
      expect(screen.getByTestId('text-response-section')).toBeInTheDocument();
      expect(screen.getByText(/కాంతి ఒక ఉపరితలాన్ని తాకి తిరిగి అదే యానకంలోకి/i)).toBeInTheDocument();
      expect(screen.getByText(/🧑‍🏫 Teaching Agent/i)).toBeInTheDocument();
      expect(screen.getByText(/DIRECT_TEACHING/i)).toBeInTheDocument();
    });

    // Verify audio player loaded
    await waitFor(() => {
      expect(screen.getByTestId('auth-audio-element')).toBeInTheDocument();
      expect(api.fetchAuthenticatedAudio).toHaveBeenCalledWith('/api/v1/audio/aud_tts_synth_888', expect.any(Object));
    });
  });

  it('rejects audio upload exceeding 5MB size limit with friendly error', async () => {
    // Large blob: 6MB
    const bigBlob = new Blob([new Uint8Array(6 * 1024 * 1024)], { type: 'audio/wav' });

    mockMediaRecorder = vi.fn().mockImplementation(function (this: any) {
      this.state = 'inactive';
      this.ondataavailable = null;
      this.onstop = null;
      this.start = vi.fn(() => {
        this.state = 'recording';
      });
      this.stop = vi.fn(() => {
        this.state = 'inactive';
        if (this.ondataavailable) {
          this.ondataavailable({ data: bigBlob });
        }
        if (this.onstop) {
          this.onstop();
        }
      });
    });
    (mockMediaRecorder as any).isTypeSupported = vi.fn().mockReturnValue(true);
    Object.defineProperty(global, 'MediaRecorder', {
      value: mockMediaRecorder,
      writable: true,
      configurable: true,
    });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('enable-mic-btn'));

    await waitFor(() => screen.getByTestId('start-recording-btn'));
    fireEvent.click(screen.getByTestId('start-recording-btn'));

    await waitFor(() => screen.getByTestId('stop-recording-btn'));
    fireEvent.click(screen.getByTestId('stop-recording-btn'));

    await waitFor(() => screen.getByTestId('confirm-recording-btn'));
    fireEvent.click(screen.getByTestId('confirm-recording-btn'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
      expect(screen.getByText(/exceeds 5MB size limit/i)).toBeInTheDocument();
    });
  });

  describe('Topic ID Lifecycle & Isolation Tests', () => {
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
          topics: [
            {
              topic_id: 'top_math_10_quad',
              chapter_number: 4,
              chapter_title: 'Quadratic Equations',
              chapter_title_telugu: 'వర్గ సమీకరణాలు',
              section_name: 'Standard Form and Roots',
              learning_objectives_json: JSON.stringify(['Solve equations']),
              source_board: 'NCERT / CBSE',
            },
          ],
        },
        {
          subject_id: 'subj_school_sci',
          subject_name: 'Science',
          source_board: 'NCERT / CBSE',
          topics: [
            {
              topic_id: 'top_sci_10_light',
              chapter_number: 10,
              chapter_title: 'Light – Reflection and Refraction',
              chapter_title_telugu: 'కాంతి – పరావర్తనం',
              section_name: 'Spherical Mirrors',
              learning_objectives_json: JSON.stringify(['Laws of reflection']),
              source_board: 'NCERT / CBSE',
            },
          ],
        },
      ],
    };

    const MOCK_SUMMARY: api.ProgressSummaryResponse = {
      student_id: 'std_test_curr_10',
      student_nickname: 'Abhinav',
      education_level: 'school',
      grade_or_year: 10,
      group_stream: null,
      overall_mastery: 0.75,
      overall_mastery_percentage: 75.0,
      total_curriculum_topics: 2,
      topics_attempted: 1,
      topics_mastered: 0,
      topics_needing_revision: 1,
      total_practice_count: 2,
      subject_breakdown: [
        {
          subject_id: 'subj_school_math',
          subject_name: 'Mathematics',
          total_topics: 1,
          topics_attempted: 1,
          topics_mastered: 0,
          topics_needing_revision: 1,
          average_mastery: 0.75,
          average_mastery_percentage: 75.0,
        },
      ],
      weak_topics: [
        {
          topic_id: 'top_math_10_quad',
          chapter_title: 'Quadratic Equations',
          chapter_title_telugu: 'వర్గ సమీకరణాలు',
          subject_name: 'Mathematics',
          mastery_score: 0.45,
          mastery_percentage: 45.0,
          practice_count: 2,
          needs_revision: true,
        },
      ],
      recent_activity: [],
    };

    const MOCK_TOPIC_LIST: api.TopicProgressListResponse = {
      student_id: 'std_test_curr_10',
      total_topics: 1,
      topics: [
        {
          topic_id: 'top_math_10_quad',
          subject_id: 'subj_school_math',
          subject_name: 'Mathematics',
          chapter_number: 4,
          chapter_title: 'Quadratic Equations',
          chapter_title_telugu: 'వర్గ సమీకరణాలు',
          section_name: 'Standard Form',
          mastery_score: 0.45,
          mastery_percentage: 45.0,
          practice_count: 2,
          needs_revision: true,
          last_practiced_at: new Date().toISOString(),
          status: 'in_progress',
        },
      ],
    };

    it('1. Selecting Topic A sets actual topic ID and displays chapter banner', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      render(<VoicePipelineApp />);

      // Switch to Curriculum Navigator
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => {
        expect(screen.getByText(/Quadratic Equations/i)).toBeInTheDocument();
      });

      // Click "Start Learning Chapter" for Topic A
      const startBtns = screen.getAllByText(/Start Learning Chapter/i);
      fireEvent.click(startBtns[0]);

      // Returns to tutor tab with Active Chapter Banner
      await waitFor(() => {
        expect(screen.getByTestId('active-topic-banner')).toBeInTheDocument();
        expect(within(screen.getByTestId('active-topic-banner')).getByText(/Quadratic Equations/i)).toBeInTheDocument();
        expect(screen.getByTestId('topic-context-indicator')).toBeInTheDocument();
      });
    });

    it('2. Selecting Topic B replaces Topic A ID and updates banner', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      render(<VoicePipelineApp />);

      // Select Topic A
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Quadratic Equations/i));
      const startBtns = screen.getAllByText(/Start Learning Chapter/i);
      fireEvent.click(startBtns[0]);

      await waitFor(() => screen.getByTestId('active-topic-banner'));

      // Switch to Curriculum and select Topic B
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Light – Reflection and Refraction/i));
      const startBtns2 = screen.getAllByText(/Start Learning Chapter/i);
      fireEvent.click(startBtns2[0]); // Topic B button (Topic A displays "✓ Selected as Active Topic")

      await waitFor(() => {
        expect(screen.getByTestId('active-topic-banner')).toBeInTheDocument();
        expect(within(screen.getByTestId('active-topic-banner')).getByText(/Light – Reflection and Refraction/i)).toBeInTheDocument();
      });
    });

    it('3. Clearing the selected topic clears both ID and title context', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      render(<VoicePipelineApp />);

      // Select Topic A
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Quadratic Equations/i));
      fireEvent.click(screen.getAllByText(/Start Learning Chapter/i)[0]);

      await waitFor(() => screen.getByTestId('active-topic-banner'));

      // Click clear button (✕)
      fireEvent.click(screen.getByTestId('clear-active-topic-btn'));

      // Banner and indicator must disappear
      expect(screen.queryByTestId('active-topic-banner')).not.toBeInTheDocument();
      expect(screen.queryByTestId('topic-context-indicator')).not.toBeInTheDocument();
    });

    it('4. An unrelated query does not silently inherit Topic A when detached', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      const mockExecute = vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
        session_id: 'sess_detach_1',
        turn_id: 'turn_detach_1',
        workflow: 'DIRECT_TEACHING',
        active_agent: 'teaching_agent',
        response_text: 'Cell biology explanation',
      });

      render(<VoicePipelineApp />);

      // Select Topic A
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Quadratic Equations/i));
      fireEvent.click(screen.getAllByText(/Start Learning Chapter/i)[0]);

      await waitFor(() => screen.getByTestId('topic-context-indicator'));

      // Detach topic context via "Remove Topic Grounding"
      fireEvent.click(screen.getByTestId('detach-topic-btn'));
      expect(screen.queryByTestId('topic-context-indicator')).not.toBeInTheDocument();

      // Submit transcript
      const submitBtn = screen.getByText(/Send to Tutor Agents/i);
      fireEvent.click(submitBtn);

      await waitFor(() => {
        expect(mockExecute).toHaveBeenCalledWith(
          expect.objectContaining({
            active_topic_id: undefined,
          }),
          expect.any(Object)
        );
      });
    });

    it('5. Continuing an existing Topic A lesson preserves Topic A context', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
        session_id: 'sess_followup_1',
        turn_id: 'turn_followup_1',
        workflow: 'QUIZ_GENERATION',
        active_agent: 'quiz_agent',
        response_text: 'Here is your quiz question',
        quiz_question: { id: 'qq_1', question_text: 'Solve x^2 = 4' },
      });

      render(<VoicePipelineApp />);

      // Select Topic A and submit turn
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Quadratic Equations/i));
      fireEvent.click(screen.getAllByText(/Start Learning Chapter/i)[0]);

      await waitFor(() => screen.getByText(/Send to Tutor Agents/i));
      fireEvent.click(screen.getByText(/Send to Tutor Agents/i));

      // Wait for turn completion
      await waitFor(() => {
        expect(screen.getByTestId('ask-followup-question-btn')).toBeInTheDocument();
        expect(screen.getByText(/Continue with Quadratic Equations/i)).toBeInTheDocument();
      });

      // Click "Continue with Quadratic Equations"
      fireEvent.click(screen.getByTestId('ask-followup-question-btn'));

      // Active topic banner and context must remain intact
      expect(screen.getByTestId('active-topic-banner')).toBeInTheDocument();
      expect(within(screen.getByTestId('active-topic-banner')).getByText(/Quadratic Equations/i)).toBeInTheDocument();
    });

    it('6. Voice and text tutor requests transmit selected topic ID consistently', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      const mockExecute = vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
        session_id: 'sess_trans_1',
        turn_id: 'turn_trans_1',
        workflow: 'DIRECT_TEACHING',
        active_agent: 'teaching_agent',
        response_text: 'Lesson on quadratic formulas',
      });

      render(<VoicePipelineApp />);

      // Select Topic A
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Quadratic Equations/i));
      fireEvent.click(screen.getAllByText(/Start Learning Chapter/i)[0]);

      await waitFor(() => screen.getByText(/Send to Tutor Agents/i));

      // Submit transcript text
      fireEvent.click(screen.getByText(/Send to Tutor Agents/i));

      await waitFor(() => {
        expect(mockExecute).toHaveBeenCalledWith(
          expect.objectContaining({
            active_topic_id: 'top_math_10_quad',
          }),
          expect.any(Object)
        );
      });
    });

    it('7. Dashboard and navigator tab navigation preserves session and topic state', async () => {
      vi.spyOn(api, 'getMyCurriculum').mockResolvedValue(MOCK_CURRICULUM);
      vi.spyOn(api, 'getProgressSummary').mockResolvedValue(MOCK_SUMMARY);
      vi.spyOn(api, 'getTopicProgressList').mockResolvedValue(MOCK_TOPIC_LIST);

      render(<VoicePipelineApp />);

      // Select Topic A
      fireEvent.click(screen.getByTestId('tab-curriculum-navigator'));
      await waitFor(() => screen.getByText(/Quadratic Equations/i));
      fireEvent.click(screen.getAllByText(/Start Learning Chapter/i)[0]);

      await waitFor(() => screen.getByTestId('active-topic-banner'));

      // Switch to Progress tab
      fireEvent.click(screen.getByTestId('tab-progress-dashboard'));
      await waitFor(() => {
        expect(screen.getByText(/OVERALL MASTERY/i)).toBeInTheDocument();
      });

      // Banner remains visible across tabs
      expect(screen.getByTestId('active-topic-banner')).toBeInTheDocument();

      // Switch back to Tutor tab
      fireEvent.click(screen.getByTestId('tab-tutor-session'));
      expect(screen.getByTestId('active-topic-banner')).toBeInTheDocument();
      expect(within(screen.getByTestId('active-topic-banner')).getByText(/Quadratic Equations/i)).toBeInTheDocument();
    });

    it('8. Practice Now in progress dashboard binds topic and transitions to tutor', async () => {
      vi.spyOn(api, 'getProgressSummary').mockResolvedValue(MOCK_SUMMARY);
      vi.spyOn(api, 'getTopicProgressList').mockResolvedValue(MOCK_TOPIC_LIST);

      render(<VoicePipelineApp />);

      // Open Progress Dashboard
      fireEvent.click(screen.getByTestId('tab-progress-dashboard'));
      await waitFor(() => {
        expect(screen.getByText(/Practice Now/i)).toBeInTheDocument();
      });

      // Click "Practice Now"
      fireEvent.click(screen.getByText(/Practice Now/i));

      // Transitions to tutor tab with Topic A bound
      await waitFor(() => {
        expect(screen.getByTestId('active-topic-banner')).toBeInTheDocument();
        expect(within(screen.getByTestId('active-topic-banner')).getByText(/Quadratic Equations/i)).toBeInTheDocument();
        expect(screen.getByTestId('transcript-input')).toHaveValue(
          'Please explain Quadratic Equations and give me a practice question.'
        );
      });
    });
  });
});
