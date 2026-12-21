import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { VoicePipelineApp } from '../components/VoicePipelineApp';
import * as api from '../services/api';

function makeValidJwt(sub = 'std_phase_d_1') {
  const payload = btoa(JSON.stringify({ sub, exp: Math.floor(Date.now() / 1000) + 3600 }));
  return `header.${payload}.signature`;
}

describe('Phase D — Agent-First AI Companion Workspace', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
  });

  it('renders proactive AI companion greeting in guest/demo mode without unauthorized companion-brief requests', () => {
    const briefSpy = vi.spyOn(api, 'getTutorCompanionBrief');

    render(<VoicePipelineApp />);

    expect(screen.getByTestId('agent-companion-workspace')).toBeInTheDocument();
    expect(screen.getByTestId('proactive-tutor-banner')).toBeInTheDocument();
    expect(screen.getByTestId('multimodal-composer-form')).toBeInTheDocument();
    expect(briefSpy).not.toHaveBeenCalled();
  });

  it('loads authenticated proactive brief, resumes unfinished quiz, and submits contextual text follow-up preserving session_id', async () => {
    const token = makeValidJwt('std_d_auth');
    localStorage.setItem('tutor_access_token', token);
    localStorage.setItem('tutor_csrf_token', 'csrf_d_1');
    localStorage.setItem(
      'tutor_student_profile',
      JSON.stringify({
        id: 'std_d_auth',
        nickname: 'Ananya',
        educationLevel: 'school',
        gradeOrYear: 10,
        preferredLanguage: 'en-IN',
      })
    );

    vi.spyOn(api, 'getTutorCompanionBrief').mockResolvedValueOnce({
      student_id: 'std_d_auth',
      student_nickname: 'Ananya',
      preferred_language: 'en-IN',
      greeting: 'Welcome back, Ananya! You have an unfinished question in Quadratic Equations.',
      proactive_action: {
        action_type: 'resume_quiz',
        topic_id: 'top_math_10_quad',
        topic_title: 'Quadratic Equations',
        recommended_difficulty: 'easy',
      },
      pending_activity: {
        type: 'unfinished_quiz',
        quiz_id: 'qz_open_1',
        question_id: 'qq_open_1',
        topic_id: 'top_math_10_quad',
        question_preview: 'What is the discriminant formula?',
      },
      recent_session: {
        session_id: 'sess_prev_99',
        active_topic: 'Quadratic Equations',
      },
      suggested_prompts: [
        {
          id: 'hint_pending',
          label: '💡 Give me a hint',
          prompt: 'Give me a hint for this question.',
          topic_id: 'top_math_10_quad',
          action_type: 'hint',
        },
      ],
    });

    const turnSpy = vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
      session_id: 'sess_prev_99',
      turn_id: 'turn_101',
      workflow: 'QUIZ_GENERATION',
      active_agent: 'quiz_agent',
      response_text: 'Let us test your understanding: Solve $x^2 - 9 = 0$.',
      quiz_question: { question_text: 'Solve $x^2 - 9 = 0$.', difficulty: 'easy' },
      active_topic_id: 'top_math_10_quad',
      active_topic_name: 'Quadratic Equations',
      companion_context: {
        ui_mode: 'quiz',
        proactive_followup: 'Answer by voice, text, or notebook photo.',
        adaptive_recommendation: {
          topic_id: 'top_math_10_quad',
          topic_title: 'Quadratic Equations',
          difficulty: 'easy',
          reason_code: 'insufficient_evidence',
          reason: 'Foundational practice.',
          evidence_confidence: 0.15,
          evidence_level: 'insufficient',
          revision_priority: 'low',
          selection_mode: 'active_topic',
          topic_status: 'insufficient_evidence',
        },
        suggested_actions: [
          {
            id: 'hint_current',
            label: '💡 Ask for a hint',
            prompt: 'Give me a hint without revealing the answer.',
            action_type: 'hint',
          },
        ],
      },
    });

    render(<VoicePipelineApp />);

    await waitFor(() => {
      expect(screen.getByTestId('pending-quiz-pill')).toBeInTheDocument();
      expect(screen.getByText(/Welcome back, Ananya!/i)).toBeInTheDocument();
    });

    // Submit text question directly through unified companion composer
    const textInput = screen.getByTestId('companion-text-input');
    fireEvent.change(textInput, { target: { value: 'Quiz me on Quadratic Equations' } });
    fireEvent.click(screen.getByTestId('companion-text-send-btn'));

    await waitFor(() => {
      expect(turnSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          session_id: 'sess_prev_99',
          user_message: 'Quiz me on Quadratic Equations',
        }),
        expect.objectContaining({ token })
      );
      expect(screen.getByTestId('contextual-learning-surface')).toBeInTheDocument();
      expect(screen.getByTestId('quiz-answer-form')).toBeInTheDocument();
      expect(screen.getByTestId('companion-ui-mode')).toHaveTextContent(/Interactive Quiz Mode/i);
    });

    // Quick quiz answer input submits within the same session
    turnSpy.mockResolvedValueOnce({
      session_id: 'sess_prev_99',
      turn_id: 'turn_102',
      workflow: 'EVALUATION_ONLY',
      active_agent: 'evaluation_agent',
      response_text: 'Correct! x = 3 or -3.',
      evaluation_result: { is_correct: true, score: 1.0, feedback: 'Well done!' },
      companion_context: {
        ui_mode: 'evaluation',
        proactive_followup: 'Ready for the next adaptive question?',
        suggested_actions: [],
      },
    });

    fireEvent.change(screen.getByTestId('quiz-quick-answer-input'), { target: { value: 'x = 3, -3' } });
    fireEvent.click(screen.getByTestId('quiz-quick-answer-submit'));

    await waitFor(() => {
      expect(screen.getByTestId('companion-ui-mode')).toHaveTextContent(/Evaluation & Mastery Update/i);
      expect(screen.getByTestId('companion-conversation-thread')).toBeInTheDocument();
    });
  });

  it('supports textbook/camera image attachment checks and rejects oversized files cleanly', async () => {
    render(<VoicePipelineApp />);

    const fileInput = screen.getByTestId('image-upload-input') as HTMLInputElement;
    const hugeBytes = new Uint8Array(4 * 1024 * 1024 + 10);
    const oversizedFile = new File([hugeBytes], 'huge_homework.png', { type: 'image/png' });

    fireEvent.change(fileInput, { target: { files: [oversizedFile] } });

    await waitFor(() => {
      const alerts = screen.getAllByRole('alert');
      expect(alerts.some((el) => /exceeds 4MB limit/i.test(el.textContent || ''))).toBe(true);
    });
  });

  it('switches cleanly between English and Telugu companion chrome', () => {
    render(<VoicePipelineApp />);

    // Demo student defaults to te-IN -> switch to English and verify, then back to Telugu
    fireEvent.click(screen.getByTestId('companion-lang-en'));
    expect(screen.getByText(/Autonomous 7-Agent Personal Tutor/i)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId('companion-lang-te'));
    expect(screen.getByText(/వ్యక్తిగత 7-ఏజెంట్ AI గురువు/i)).toBeInTheDocument();
  });

  it('recovers cleanly to composer on tutor turn failure', async () => {
    vi.spyOn(api, 'executeTutorTurn').mockRejectedValueOnce(new Error('Temporary tutor outage'));

    render(<VoicePipelineApp />);
    fireEvent.change(screen.getByTestId('companion-text-input'), {
      target: { value: 'Explain Newton laws' },
    });
    fireEvent.click(screen.getByTestId('companion-text-send-btn'));

    await waitFor(() => {
      const alerts = screen.getAllByRole('alert');
      expect(alerts.some((el) => /Temporary tutor outage/i.test(el.textContent || ''))).toBe(true);
      expect(screen.getByTestId('companion-text-input')).toBeInTheDocument();
    });
  });
});
