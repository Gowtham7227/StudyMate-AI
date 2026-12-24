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
    fireEvent.click(screen.getByTestId('companion-lang-en'));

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
    fireEvent.click(screen.getByTestId('companion-lang-en'));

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
    fireEvent.click(screen.getByTestId('companion-lang-en'));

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
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    // Demo student defaults to te-IN -> switch to English and verify, then back to Telugu
    fireEvent.click(screen.getByTestId('companion-lang-en'));
    expect(screen.getByText(/Autonomous 7-Agent Personal Tutor/i)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId('companion-lang-te'));
    expect(screen.getByText(/వ్యక్తిగత 7-ఏజెంట్ AI గురువు/i)).toBeInTheDocument();
  });

  it('recovers cleanly to composer on tutor turn failure', async () => {
    vi.spyOn(api, 'executeTutorTurn').mockRejectedValueOnce(new Error('Temporary tutor outage'));

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));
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

  it('displays proposed autonomous goal confirmation, confirms with explicit consent, and shows adapted teaching strategy pill', async () => {
    const token = makeValidJwt('std_e_goal');
    localStorage.setItem('tutor_access_token', token);
    localStorage.setItem('tutor_csrf_token', 'csrf_e_1');
    localStorage.setItem(
      'tutor_student_profile',
      JSON.stringify({
        id: 'std_e_goal',
        nickname: 'Divya',
        educationLevel: 'school',
        gradeOrYear: 10,
        preferredLanguage: 'en-IN',
      })
    );

    vi.spyOn(api, 'getTutorCompanionBrief').mockResolvedValueOnce({
      student_id: 'std_e_goal',
      student_nickname: 'Divya',
      preferred_language: 'en-IN',
      greeting: 'Hi Divya! Your goal proposal is ready.',
      proactive_action: { action_type: 'adaptive_progression' },
      active_goal: {
        plan_id: 'plan_e_1',
        title: 'Master Quadratic Equations',
        status: 'paused',
        awaiting_confirmation: true,
        completed_milestones: 0,
        total_milestones: 3,
        focus_milestone: {
          milestone_id: 'ms_1',
          sequence_order: 1,
          topic_id: 'top_math_10_quad',
          topic_title: 'Quadratic Equations',
          is_completed: false,
        },
      },
      suggested_prompts: [],
    });

    const confirmSpy = vi.spyOn(api, 'confirmLearningGoal').mockResolvedValueOnce({
      status: 'confirmed',
      active_goal: {
        plan_id: 'plan_e_1',
        title: 'Master Quadratic Equations',
        status: 'active',
        awaiting_confirmation: false,
        completed_milestones: 0,
        total_milestones: 3,
        focus_milestone: {
          milestone_id: 'ms_1',
          sequence_order: 1,
          topic_id: 'top_math_10_quad',
          topic_title: 'Quadratic Equations',
          is_completed: false,
        },
      },
    });

    vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
      session_id: 'sess_e_1',
      turn_id: 'turn_e_2',
      workflow: 'DIRECT_TEACHING',
      active_agent: 'teaching_agent',
      response_text: 'Let us understand it through a real-world analogy!',
      active_topic_id: 'top_math_10_quad',
      active_topic_name: 'Quadratic Equations',
      companion_context: {
        ui_mode: 'explanation',
        teaching_strategy: 'analogical_realworld',
        strategy_adapted: true,
        active_goal: {
          plan_id: 'plan_e_1',
          title: 'Master Quadratic Equations',
          status: 'active',
          awaiting_confirmation: false,
          completed_milestones: 0,
          total_milestones: 3,
        },
        proactive_followup: 'Try a quick check?',
        suggested_actions: [],
      },
    });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    await waitFor(() => {
      expect(screen.getByTestId('companion-goal-strip')).toBeInTheDocument();
      expect(screen.getByTestId('companion-goal-progress')).toHaveTextContent('0/3 milestones');
      expect(screen.getByTestId('confirm-goal-btn')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId('confirm-goal-btn'));
    await waitFor(() => {
      expect(confirmSpy).toHaveBeenCalledWith('plan_e_1', expect.objectContaining({ token }));
      expect(screen.queryByTestId('confirm-goal-btn')).not.toBeInTheDocument();
    });

    fireEvent.change(screen.getByTestId('companion-text-input'), {
      target: { value: 'I am still confused about Quadratic Equations' },
    });
    fireEvent.click(screen.getByTestId('companion-text-send-btn'));

    await waitFor(() => {
      expect(screen.getByTestId('strategy-adapted-pill')).toHaveTextContent(/Adapted Teaching Strategy/i);
      expect(screen.getByTestId('turn-goal-pill')).toHaveTextContent('0/3');
    });
  });

  it('renders proactive learning tasks with start, snooze, and dismiss student controls', async () => {
    const token = makeValidJwt('std_f_tasks');
    localStorage.setItem('tutor_access_token', token);
    localStorage.setItem('tutor_csrf_token', 'csrf_f_1');
    localStorage.setItem(
      'tutor_student_profile',
      JSON.stringify({
        id: 'std_f_tasks',
        nickname: 'Saanvi',
        educationLevel: 'school',
        gradeOrYear: 10,
        preferredLanguage: 'en-IN',
      })
    );

    vi.spyOn(api, 'getTutorCompanionBrief').mockResolvedValueOnce({
      student_id: 'std_f_tasks',
      student_nickname: 'Saanvi',
      preferred_language: 'en-IN',
      greeting: 'Hi Saanvi! Your revision is due.',
      proactive_action: { action_type: 'spaced_revision' },
      proactive_tasks: [
        {
          task_id: 'tsk_rev_1',
          task_type: 'revision_due',
          status: 'scheduled',
          topic_id: 'top_math_10_quad',
          title: 'Revision due: Quadratic Equations',
          title_en: 'Revision due: Quadratic Equations',
          title_te: 'పునశ్చరణ సమయం: వర్గ సమీకరణాలు',
          reason: 'Your spaced repetition review is due.',
          reason_en: 'Your spaced repetition review is due.',
          reason_te: 'పునశ్చరణ సమయం వచ్చింది.',
          recommended_agent: 'quiz_agent',
        },
        {
          task_id: 'tsk_weak_2',
          task_type: 'revisit_weak_concept',
          status: 'scheduled',
          topic_id: 'top_phy_10_light',
          title: 'Revisit concept: Light',
          title_en: 'Revisit concept: Light',
          title_te: 'భావనను మళ్లీ అభ్యాసం చేయండి: Light',
          reason: 'Reinforce weak fundamentals.',
          recommended_agent: 'teaching_agent',
        },
      ],
      suggested_prompts: [],
    });

    const snoozeSpy = vi.spyOn(api, 'snoozeLearningTask').mockResolvedValueOnce({
      status: 'snoozed',
      task: {
        task_id: 'tsk_rev_1',
        task_type: 'revision_due',
        status: 'scheduled',
        title: 'Revision due: Quadratic Equations',
        reason: 'Your spaced repetition review is due.',
      },
    });
    const dismissSpy = vi.spyOn(api, 'dismissLearningTask').mockResolvedValueOnce({
      status: 'dismissed',
      task: {
        task_id: 'tsk_weak_2',
        task_type: 'revisit_weak_concept',
        status: 'dismissed',
        title: 'Revisit concept: Light',
        reason: 'Reinforce weak fundamentals.',
      },
    });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    await waitFor(() => {
      expect(screen.getByTestId('proactive-tasks-strip')).toBeInTheDocument();
      expect(screen.getByTestId('proactive-task-tsk_rev_1')).toBeInTheDocument();
      expect(screen.getByTestId('proactive-task-tsk_weak_2')).toBeInTheDocument();
    });

    // Snooze first task
    fireEvent.click(screen.getByTestId('task-snooze-btn-tsk_rev_1'));
    await waitFor(() => {
      expect(snoozeSpy).toHaveBeenCalledWith('tsk_rev_1', 60, expect.objectContaining({ token }));
      expect(screen.queryByTestId('proactive-task-tsk_rev_1')).not.toBeInTheDocument();
    });

    // Dismiss second task
    fireEvent.click(screen.getByTestId('task-dismiss-btn-tsk_weak_2'));
    await waitFor(() => {
      expect(dismissSpy).toHaveBeenCalledWith('tsk_weak_2', expect.objectContaining({ token }));
      expect(screen.queryByTestId('proactive-task-tsk_weak_2')).not.toBeInTheDocument();
    });
  });

  it('displays cross-session continuity summary and resumes with Let us continue', async () => {
    const token = makeValidJwt('std_g_cont');
    localStorage.setItem('tutor_access_token', token);
    localStorage.setItem('tutor_csrf_token', 'csrf_g_1');
    localStorage.setItem(
      'tutor_student_profile',
      JSON.stringify({
        id: 'std_g_cont',
        nickname: 'Ananya',
        educationLevel: 'school',
        gradeOrYear: 10,
        preferredLanguage: 'en-IN',
      })
    );

    vi.spyOn(api, 'getTutorCompanionBrief').mockResolvedValueOnce({
      student_id: 'std_g_cont',
      student_nickname: 'Ananya',
      preferred_language: 'en-IN',
      greeting: 'Welcome back, Ananya!',
      proactive_action: {
        action_type: 'weak_topic_practice',
        topic_id: 'top_math_10_quad',
        topic_title: 'Quadratic Equations',
      },
      continuity_summary: {
        last_learned_topic: 'Quadratic Equations',
        attention_concept: 'Sign errors in discriminant',
        helpful_strategy: 'worked_example_scaffold',
        helpful_strategy_label: 'step-by-step worked examples',
        improvement_highlight: 'You showed measurable improvement in Linear Equations.',
        continue_prompt: "Let's continue.",
      },
      learning_objective: {
        objective_title: 'Master Quadratic Equations',
        next_action_type: 'repair_misconception',
        next_action_label: 'Clarify concept gap in Quadratic Equations',
      },
      outcome_summary: {
        demonstrated_count: 1,
        retained_count: 1,
        transfer_verified_count: 0,
        needs_practice_count: 1,
        unverified_evidence_count: 0,
        summary_text: 'Retained reliably over time: Linear Equations. Needs more step-by-step practice: Quadratic Equations.',
      },
      exam_readiness_summary: {
        readiness_band: 'building_readiness',
        evaluated_topics: 2,
        total_syllabus_topics: 4,
        unassessed_topics: 2,
      },
      suggested_prompts: [],
    });

    const turnSpy = vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
      session_id: 'sess_g_1',
      turn_id: 'turn_g_1',
      workflow: 'CONCEPT_REMEDIATION',
      active_agent: 'teaching_agent',
      response_text: 'Picking up right from Quadratic Equations step by step.',
      active_topic_id: 'top_math_10_quad',
      active_topic_name: 'Quadratic Equations',
      companion_context: {
        ui_mode: 'remediation',
        teaching_strategy: 'worked_example_scaffold',
        proactive_followup: 'Ready for a quick check?',
        suggested_actions: [],
      },
    });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    await waitFor(() => {
      const strip = screen.getByTestId('companion-continuity-strip');
      expect(strip).toBeInTheDocument();
      expect(strip).toHaveTextContent('Quadratic Equations');
      expect(strip).toHaveTextContent('step-by-step worked examples');
      expect(strip).toHaveTextContent('Linear Equations');
      expect(screen.getByTestId('companion-learning-objective')).toHaveTextContent(
        'Clarify concept gap in Quadratic Equations'
      );
      expect(screen.getByTestId('companion-outcome-summary')).toHaveTextContent(
        'Retained reliably over time: Linear Equations'
      );
      expect(screen.getByTestId('companion-exam-readiness')).toHaveTextContent(
        '2/4 topics assessed'
      );
    });

    fireEvent.click(screen.getByTestId('continuity-resume-btn'));

    await waitFor(() => {
      expect(turnSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          user_message: "Let's continue.",
          active_topic_id: 'top_math_10_quad',
        }),
        expect.objectContaining({ token })
      );
    });
  });

  it('renders image thumbnail preview, multimodal evaluation badge, and OCR clarification notice cleanly', async () => {
    vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
      session_id: 'sess_m_ui',
      turn_id: 'turn_m_ui_1',
      workflow: 'EVALUATION_WITH_REMEDIATION',
      active_agent: 'evaluation_agent',
      response_text: 'Step 2 looks blurry — could you upload a clearer photo?',
      active_topic_id: 'top_math_10_quad',
      active_topic_name: 'Quadratic Equations',
      companion_context: {
        ui_mode: 'remediation',
        has_image_attachment: true,
        multimodal_context: {
          visual_mode: 'handwritten_solution',
          handwriting_legibility: 'uncertain',
          ocr_uncertain: true,
          clarification_needed: true,
        },
        proactive_followup: 'Share a clearer photo or type step 2.',
        suggested_actions: [],
      },
    });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    // Mock FileReader cleanly to test instant thumbnail preview
    const mockFileReader = {
      result: 'data:image/png;base64,iVBORw0KGgo=',
      onload: null as null | (() => void),
      readAsDataURL: vi.fn(function (this: any) {
        this.onload?.();
      }),
    };
    const origFR = (window as any).FileReader;
    (window as any).FileReader = vi.fn().mockImplementation(function () {
      return mockFileReader;
    });

    try {
      const fileInput = screen.getByTestId('image-upload-input') as HTMLInputElement;
      const validFile = new File(['png-bytes'], 'notebook_work.png', { type: 'image/png' });
      fireEvent.change(fileInput, { target: { files: [validFile] } });

      await waitFor(() => {
        expect(screen.getByTestId('attached-image-preview')).toBeInTheDocument();
        expect(screen.getByTestId('attached-image-thumbnail')).toBeInTheDocument();
      });

      const input = screen.getByTestId('companion-text-input');
      fireEvent.change(input, { target: { value: 'Check my handwritten working' } });
      fireEvent.click(screen.getByTestId('companion-text-send-btn'));

      await waitFor(() => {
        expect(screen.getByTestId('multimodal-context-badge')).toHaveTextContent(
          'Clearer photo needed to verify handwriting'
        );
        expect(screen.getByTestId('multimodal-clarification-notice')).toBeInTheDocument();
        expect(screen.getByTestId('followup-attach-photo-btn')).toBeInTheDocument();
      });
    } finally {
      (window as any).FileReader = origFR;
    }
  });

  it('supports Phase N quiet-period suppression, defer tomorrow, and inline guidance preference updates', async () => {
    const token = makeValidJwt('std_phase_n_ui');
    localStorage.setItem('tutor_access_token', token);
    localStorage.setItem('tutor_csrf_token', 'csrf_n_ui');
    localStorage.setItem(
      'tutor_student_profile',
      JSON.stringify({
        id: 'std_phase_n_ui',
        nickname: 'Ananya',
        educationLevel: 'school',
        gradeOrYear: 10,
        preferredLanguage: 'en-IN',
      })
    );

    vi.spyOn(api, 'getTutorCompanionBrief')
      .mockResolvedValueOnce({
        student_id: 'std_phase_n_ui',
        student_nickname: 'Ananya',
        preferred_language: 'en-IN',
        greeting: 'Hi Ananya! Ready for Quadratic Equations.',
        proactive_action: {
          action_type: 'weak_topic_practice',
          topic_id: 'top_math_10_quad',
          topic_title: 'Quadratic Equations',
          recommended_difficulty: 'easy',
        },
        proactive_decision: {
          decision_mode: 'suggest',
          should_surface: true,
          primary_opportunity: {
            opportunity_type: 'weak_concept',
            topic_id: 'top_math_10_quad',
            topic_title: 'Quadratic Equations',
            priority_score: 86,
            confidence: 0.8,
            recommended_action: 'targeted_practice',
            recommended_agent: 'TeachingAgent',
            lifecycle_status: 'surfacing',
            why_recommended: 'Evidence from 3 evaluated attempts shows Quadratic Equations needs reinforcement.',
          },
        },
        proactive_preferences: {
          proactive_opt_in: true,
          proactive_frequency: 'balanced',
          preferred_interaction_mode: 'mixed',
          preferred_learning_window: 'anytime',
          quiet_hours_start: null,
          quiet_hours_end: null,
        },
        proactive_tasks: [
          {
            task_id: 'task_n_1',
            task_type: 'revisit_weak_concept',
            status: 'pending',
            topic_id: 'top_math_10_quad',
            title: 'Strengthen Quadratic Equations',
            reason: '3 recent attempts below target',
          },
        ],
        suggested_prompts: [],
      })
      .mockResolvedValueOnce({
        student_id: 'std_phase_n_ui',
        student_nickname: 'Ananya',
        preferred_language: 'en-IN',
        greeting: "Hi Ananya! Quiet hours are active, so I won't interrupt.",
        proactive_action: { action_type: 'wait' },
        proactive_decision: {
          decision_mode: 'wait',
          should_surface: false,
          suppression_reason: 'quiet_period',
          in_quiet_period: true,
        },
        proactive_preferences: {
          proactive_opt_in: false,
          proactive_frequency: 'low',
          preferred_interaction_mode: 'voice',
          preferred_learning_window: 'anytime',
          quiet_hours_start: 22,
          quiet_hours_end: 7,
        },
        proactive_tasks: [],
        suggested_prompts: [],
      });

    const snoozeSpy = vi.spyOn(api, 'snoozeLearningTask').mockResolvedValueOnce({
      status: 'snoozed',
      task: {
        task_id: 'task_n_1',
        task_type: 'revisit_weak_concept',
        status: 'scheduled',
        title: 'Strengthen Quadratic Equations',
        reason: '3 recent attempts below target',
      },
    });
    const prefSpy = vi.spyOn(api, 'updateTutorPreferences').mockResolvedValueOnce({
      proactive_opt_in: false,
      proactive_frequency: 'low',
      preferred_interaction_mode: 'voice',
      preferred_learning_window: 'anytime',
      quiet_hours_start: 22,
      quiet_hours_end: 7,
    });

    render(<VoicePipelineApp />);

    await waitFor(() => {
      expect(screen.getByTestId('proactive-why-recommended')).toHaveTextContent(
        'Quadratic Equations needs reinforcement'
      );
      expect(screen.getByTestId('task-defer-tomorrow-btn-task_n_1')).toBeInTheDocument();
    });

    // Defer until tomorrow (1440 minutes)
    fireEvent.click(screen.getByTestId('task-defer-tomorrow-btn-task_n_1'));
    await waitFor(() => {
      expect(snoozeSpy).toHaveBeenCalledWith('task_n_1', 1440, expect.objectContaining({ token }));
      expect(screen.queryByTestId('proactive-task-task_n_1')).not.toBeInTheDocument();
    });

    // Open Guidance settings drawer, switch to voice + low + night quiet hours + opt-out, save
    fireEvent.click(screen.getByTestId('toggle-companion-prefs-btn'));
    expect(screen.getByTestId('companion-prefs-panel')).toBeInTheDocument();

    fireEvent.click(screen.getByTestId('pref-proactive-opt-in'));
    fireEvent.change(screen.getByTestId('pref-proactive-frequency'), { target: { value: 'low' } });
    fireEvent.change(screen.getByTestId('pref-interaction-mode'), { target: { value: 'voice' } });
    fireEvent.change(screen.getByTestId('pref-quiet-hours'), { target: { value: 'night' } });
    fireEvent.click(screen.getByTestId('save-companion-prefs-btn'));

    await waitFor(() => {
      expect(prefSpy).toHaveBeenCalledWith(
        {
          proactive_opt_in: false,
          proactive_frequency: 'low',
          preferred_interaction_mode: 'voice',
          quiet_hours_start: 22,
          quiet_hours_end: 7,
        },
        expect.objectContaining({ token })
      );
      expect(screen.getByTestId('proactive-wait-pill')).toHaveTextContent('Quiet Hours');
    });
  });

  it('preserves Phase O student draft text and attached image for seamless text recovery after turn failure', async () => {
    vi.spyOn(api, 'executeTutorTurn')
      .mockRejectedValueOnce(new Error('Provider temporarily unavailable'))
      .mockResolvedValueOnce({
        session_id: 'sess_o_rec',
        turn_id: 'turn_o_rec_1',
        workflow: 'DIRECT_TEACHING',
        active_agent: 'teaching_agent',
        response_text: 'Recovered seamlessly with your question and formula.',
        companion_context: { ui_mode: 'explanation', suggested_actions: [] },
      });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    const input = screen.getByTestId('companion-text-input') as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'Explain Ohm law step by step' } });
    fireEvent.click(screen.getByTestId('companion-text-send-btn'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Provider temporarily unavailable');
      expect((screen.getByTestId('companion-text-input') as HTMLInputElement).value).toBe(
        'Explain Ohm law step by step'
      );
    });

    // Retrying immediately succeeds without losing typed question
    fireEvent.click(screen.getByTestId('companion-text-send-btn'));
    await waitFor(() => {
      expect(screen.getByText('Recovered seamlessly with your question and formula.')).toBeInTheDocument();
    });
  });

  it('supports Phase S continuity resume action, Telugu localization toggle, and accessible composer controls', async () => {
    const token = makeValidJwt('std_phase_s_ui');
    localStorage.setItem('tutor_access_token', token);
    localStorage.setItem('tutor_csrf_token', 'csrf_s_ui');
    localStorage.setItem(
      'tutor_student_profile',
      JSON.stringify({
        id: 'std_phase_s_ui',
        nickname: 'Lakshmi',
        educationLevel: 'school',
        gradeOrYear: 10,
        preferredLanguage: 'en-IN',
      })
    );

    vi.spyOn(api, 'getTutorCompanionBrief').mockResolvedValueOnce({
      student_id: 'std_phase_s_ui',
      student_nickname: 'Lakshmi',
      preferred_language: 'en-IN',
      greeting: 'Welcome back, Lakshmi!',
      continuity_summary: {
        last_learned_topic: 'Quadratic Equations',
        attention_concept: 'Discriminant sign checks',
        helpful_strategy_label: 'Worked Example',
        continue_prompt: "Let's continue.",
      },
      proactive_action: {
        action_type: 'review_topic',
        topic_id: 'top_math_10_quad',
        topic_title: 'Quadratic Equations',
        recommended_difficulty: 'easy',
      },
    } as any);

    const turnSpy = vi.spyOn(api, 'executeTutorTurn').mockResolvedValueOnce({
      session_id: 'sess_s_ui',
      turn_id: 'turn_s_ui_1',
      workflow: 'DIRECT_TEACHING',
      active_agent: 'teaching_agent',
      response_text: 'Continuing Quadratic Equations with step-by-step worked examples.',
      active_topic_id: 'top_math_10_quad',
      active_topic_name: 'Quadratic Equations',
      companion_context: { ui_mode: 'explanation', suggested_actions: [] },
    });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    await waitFor(() => {
      expect(screen.getByTestId('companion-continuity-strip')).toBeInTheDocument();
      expect(screen.getByTestId('continuity-resume-btn')).toBeInTheDocument();
    });

    expect(screen.getByTestId('companion-text-input')).toBeInTheDocument();
    expect(screen.getByTestId('companion-text-send-btn')).toHaveAccessibleName();

    fireEvent.click(screen.getByTestId('continuity-resume-btn'));
    await waitFor(() => {
      expect(turnSpy).toHaveBeenCalledWith(
        expect.objectContaining({ user_message: "Let's continue." }),
        expect.anything()
      );
      expect(
        screen.getByText('Continuing Quadratic Equations with step-by-step worked examples.')
      ).toBeInTheDocument();
    });

    // Switch companion language toggle to Telugu
    fireEvent.click(screen.getByTestId('companion-lang-te'));
    expect(screen.getByTestId('companion-continuity-strip')).toHaveTextContent('కొనసాగిద్దాం');
  });
});
