import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ExtensionSidePanelApp } from '../extension/ExtensionSidePanelApp';
import * as storage from '../../../extension/services/storage.js';
import * as api from '../../../extension/services/api.js';

describe('ExtensionSidePanelApp Component Tests', () => {
  let mockSessionStorage: Record<string, any> = {};

  beforeEach(() => {
    mockSessionStorage = {};

    // Mock chrome.storage.session exclusively
    (global as any).chrome = {
      storage: {
        session: {
          get: vi.fn((keys: any) => {
            if (typeof keys === 'string') {
              return Promise.resolve({ [keys]: mockSessionStorage[keys] });
            }
            if (Array.isArray(keys)) {
              const res: Record<string, any> = {};
              keys.forEach((k) => (res[k] = mockSessionStorage[k]));
              return Promise.resolve(res);
            }
            return Promise.resolve({ ...mockSessionStorage });
          }),
          set: vi.fn((items: Record<string, any>) => {
            Object.assign(mockSessionStorage, items);
            return Promise.resolve();
          }),
          remove: vi.fn((keys: any) => {
            const arr = Array.isArray(keys) ? keys : [keys];
            arr.forEach((k) => delete mockSessionStorage[k]);
            return Promise.resolve();
          }),
          clear: vi.fn(() => {
            mockSessionStorage = {};
            return Promise.resolve();
          }),
        },
      },
    };

    // Ensure localStorage has no tokens
    localStorage.clear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    delete (global as any).chrome;
    localStorage.clear();
  });

  it('1. Renders onboarding form by default when no active session exists', async () => {
    render(<ExtensionSidePanelApp />);

    expect(await screen.findByTestId('extension-sidepanel-root')).toBeInTheDocument();
    expect(screen.getByTestId('auth-card')).toBeInTheDocument();
    expect(screen.getByTestId('tab-register')).toHaveClass('active');
    expect(screen.getByTestId('register-form')).toBeInTheDocument();
    expect(screen.getByTestId('input-nickname')).toHaveValue('Ananya');

    // Confirm tokens are not stored in localStorage
    expect(localStorage.getItem('tutor_access_token')).toBeNull();
  });

  it('2. Switches between Registration and Login tabs', async () => {
    const user = userEvent.setup();
    render(<ExtensionSidePanelApp />);

    await screen.findByTestId('auth-card');

    // Switch to Login tab
    await user.click(screen.getByTestId('tab-login'));
    expect(screen.getByTestId('login-form')).toBeInTheDocument();
    expect(screen.getByTestId('input-student-id')).toBeInTheDocument();
    expect(screen.getByTestId('input-recovery-code')).toBeInTheDocument();

    // Switch back to Register tab
    await user.click(screen.getByTestId('tab-register'));
    expect(screen.getByTestId('register-form')).toBeInTheDocument();
  });

  it('3. Successfully registers student, saves session in chrome.storage.session, and shows recovery code', async () => {
    const user = userEvent.setup();

    // Mock register API
    vi.spyOn(api, 'registerStudent').mockResolvedValue({
      studentId: 'std_ext_999',
      nickname: 'Divya',
      educationLevel: 'intermediate',
      gradeOrYear: 1,
      groupStream: 'BiPC',
      recoveryCode: 'brave-lion-9999',
    });

    render(<ExtensionSidePanelApp />);

    await screen.findByTestId('register-form');

    // Fill form
    const nicknameInput = screen.getByTestId('input-nickname');
    await user.clear(nicknameInput);
    await user.type(nicknameInput, 'Divya');

    const levelSelect = screen.getByTestId('select-level');
    await user.selectOptions(levelSelect, 'intermediate');

    const streamSelect = await screen.findByTestId('select-stream');
    await user.selectOptions(streamSelect, 'BiPC');

    // Submit
    await user.click(screen.getByTestId('btn-submit-register'));

    // Should transition to authenticated tutor workspace
    expect(await screen.findByTestId('tutor-workspace')).toBeInTheDocument();
    expect(screen.getByTestId('recovery-code-banner')).toBeInTheDocument();
    expect(screen.getByText('brave-lion-9999')).toBeInTheDocument();

    // Verify student header chip
    expect(screen.getByTestId('student-header-chip')).toHaveTextContent('Divya');
    expect(screen.getByTestId('student-header-chip')).toHaveTextContent('BiPC');

    // CRITICAL SECURITY ASSERTION: Tokens MUST NOT be in localStorage
    expect(localStorage.getItem('tutor_access_token')).toBeNull();
    expect(localStorage.getItem('tutor_csrf_token')).toBeNull();
  });

  it('4. Successfully logs in existing student with ID and recovery code', async () => {
    const user = userEvent.setup();

    vi.spyOn(api, 'loginStudent').mockResolvedValue({
      studentId: 'std_existing_123',
      nickname: 'Karthik',
      educationLevel: 'school',
      gradeOrYear: 10,
      groupStream: undefined,
      recoveryCode: 'code-123',
    });

    render(<ExtensionSidePanelApp />);
    await user.click(await screen.findByTestId('tab-login'));

    await user.type(screen.getByTestId('input-student-id'), 'std_existing_123');
    await user.type(screen.getByTestId('input-recovery-code'), 'code-123');
    await user.click(screen.getByTestId('btn-submit-login'));

    expect(await screen.findByTestId('tutor-workspace')).toBeInTheDocument();
    expect(screen.getByTestId('student-header-chip')).toHaveTextContent('Karthik');
    expect(screen.getByTestId('student-header-chip')).toHaveTextContent('Class 10');
  });

  it('5. Submits a text question and renders structured multi-agent response with KaTeX math', async () => {
    const user = userEvent.setup();

    // Seed session in storage
    await storage.setAuthSession({
      accessToken: 'token_valid',
      refreshToken: 'rt_valid',
      csrfToken: 'csrf_valid',
      studentProfile: {
        studentId: 'std_test',
        nickname: 'Sravan',
        educationLevel: 'school',
        gradeOrYear: 10,
      },
    });

    vi.spyOn(api, 'isTokenExpired').mockReturnValue(false);

    vi.spyOn(api, 'executeTutorTurn').mockResolvedValue({
      session_id: 'sess_123',
      turn_id: 'turn_456',
      workflow: 'TEACHING_WORKFLOW',
      active_agent: 'teaching_agent',
      response_text: 'Newton’s second law states that $F = m \\cdot a$.',
      structured_content: {
        title: "Newton's Second Law of Motion",
        learning_objective: 'Understand the relationship between Force, Mass and Acceleration.',
        blocks: [
          {
            type: 'paragraph',
            content: 'The acceleration of an object is directly proportional to net force applied.',
          },
          {
            type: 'equation',
            latex: 'F = m \\cdot a',
            label: 'Eq 1.1',
          },
        ],
      },
      audio_sections: [
        {
          section_index: 0,
          total_sections: 1,
          title: 'Introduction to Newton’s Law',
          audio_url: '/api/v1/audio/stream/sec_0',
          status: 'completed',
        },
      ],
    });

    render(<ExtensionSidePanelApp />);

    expect(await screen.findByTestId('tutor-workspace')).toBeInTheDocument();

    // Click quick prompt chip
    const chip = screen.getByTestId('prompt-chip-0');
    await user.click(chip);

    const queryInput = screen.getByTestId('text-query-input') as HTMLTextAreaElement;
    expect(queryInput.value).toContain('Newton');

    // Submit question
    await user.click(screen.getByTestId('btn-ask-tutor'));

    // Verify response view rendered
    expect(await screen.findByTestId('tutor-response-container')).toBeInTheDocument();
    expect(screen.getByTestId('tutor-response-view')).toBeInTheDocument();
    expect(screen.getByText(/Teaching Agent/i)).toBeInTheDocument();
    expect(screen.getByText("Newton's Second Law of Motion")).toBeInTheDocument();

    // Check KaTeX equation rendering
    expect(screen.getByLabelText('Mathematical formula')).toBeInTheDocument();

    // Check LessonAudioPlayer is rendered
    expect(screen.getByTestId('lesson-audio-player')).toBeInTheDocument();
    expect(screen.getAllByText('Introduction to Newton’s Law').length).toBeGreaterThan(0);
  });

  it('6. Handles student logout and completely wipes volatile session', async () => {
    const user = userEvent.setup();

    await storage.setAuthSession({
      accessToken: 'token_valid',
      refreshToken: 'rt_valid',
      csrfToken: 'csrf_valid',
      studentProfile: {
        studentId: 'std_logout_test',
        nickname: 'Bhavani',
        educationLevel: 'school',
        gradeOrYear: 9,
      },
    });

    vi.spyOn(api, 'isTokenExpired').mockReturnValue(false);
    const logoutSpy = vi.spyOn(api, 'logoutStudent').mockImplementation(async () => {
      mockSessionStorage = {};
    });

    render(<ExtensionSidePanelApp />);

    expect(await screen.findByTestId('student-header-chip')).toBeInTheDocument();

    // Click logout
    await user.click(screen.getByTestId('logout-button'));

    expect(logoutSpy).toHaveBeenCalledTimes(1);

    // Verify view returned to auth screen
    expect(await screen.findByTestId('auth-card')).toBeInTheDocument();
    expect(screen.queryByTestId('tutor-workspace')).toBeNull();

    // Tokens confirmed purged
    expect(mockSessionStorage[storage.SESSION_KEYS.ACCESS_TOKEN]).toBeUndefined();
    expect(localStorage.getItem('tutor_access_token')).toBeNull();
  });

  it('7. Handles session expiration gracefully during turn execution', async () => {
    const user = userEvent.setup();

    await storage.setAuthSession({
      accessToken: 'token_expired',
      refreshToken: 'rt_expired',
      csrfToken: 'csrf_expired',
      studentProfile: {
        studentId: 'std_expired',
        nickname: 'Rahul',
        educationLevel: 'school',
        gradeOrYear: 8,
      },
    });

    vi.spyOn(api, 'isTokenExpired').mockReturnValue(false);

    // Mock API 401 error simulating expired session
    vi.spyOn(api, 'executeTutorTurn').mockRejectedValue(
      new api.ApiError('Session expired', 401)
    );

    render(<ExtensionSidePanelApp />);

    expect(await screen.findByTestId('tutor-workspace')).toBeInTheDocument();

    const queryInput = screen.getByTestId('text-query-input');
    await user.type(queryInput, 'What is gravity?');
    await user.click(screen.getByTestId('btn-ask-tutor'));

    // Should detect 401 and redirect to auth screen with message
    expect(await screen.findByTestId('auth-card')).toBeInTheDocument();
    expect(screen.getByText(/Your session has expired. Please sign in again./i)).toBeInTheDocument();
  });
});
