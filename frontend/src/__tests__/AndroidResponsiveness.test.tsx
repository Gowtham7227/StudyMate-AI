import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { VoicePipelineApp } from '../components/VoicePipelineApp';
import * as api from '../services/api';

describe('Phase T — Mobile/Android Layout & Browser Input Verification (jsdom only)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    // Simulate compact Android 360x740 viewport in jsdom (distinct from physical hardware tests)
    Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: 360 });
    Object.defineProperty(window, 'innerHeight', { writable: true, configurable: true, value: 740 });
  });

  it('renders mobile composer with accessible controls, handles Telugu IME input, and preserves draft on network disconnect', async () => {
    const turnSpy = vi
      .spyOn(api, 'executeTutorTurn')
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
      .mockResolvedValueOnce({
        session_id: 'sess_android_chk',
        turn_id: 'turn_and_1',
        workflow: 'DIRECT_TEACHING',
        active_agent: 'teaching_agent',
        response_text: 'వర్గ సమీకరణాలు: $ax^2 + bx + c = 0$ స్పష్టంగా నేర్చుకుందాం.',
        companion_context: { ui_mode: 'explanation', suggested_actions: [] },
      });

    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-te'));

    const input = screen.getByTestId('companion-text-input') as HTMLInputElement;
    const sendBtn = screen.getByTestId('companion-text-send-btn');

    expect(screen.getByTestId('agent-companion-workspace')).toBeInTheDocument();
    expect(input).toBeInTheDocument();
    expect(sendBtn).toHaveAccessibleName();

    // Telugu Unicode + Tanglish mixed keyboard input
    fireEvent.change(input, { target: { value: 'వర్గ సమీకరణాలు explain cheyandi' } });
    fireEvent.click(sendBtn);

    // Offline / network disconnect preserves student input cleanly
    await waitFor(() => {
      const alerts = screen.getAllByRole('alert');
      expect(alerts.some((el) => /failed to fetch/i.test(el.textContent || ''))).toBe(true);
      expect((screen.getByTestId('companion-text-input') as HTMLInputElement).value).toBe(
        'వర్గ సమీకరణాలు explain cheyandi'
      );
    });

    // Recovery submit on reconnect succeeds without losing Telugu query
    fireEvent.click(screen.getByTestId('companion-text-send-btn'));
    await waitFor(() => {
      expect(turnSpy).toHaveBeenCalledTimes(2);
      expect(screen.getByText(/వర్గ సమీకరణాలు:/i)).toBeInTheDocument();
      expect(screen.getByText(/స్పష్టంగా నేర్చుకుందాం/i)).toBeInTheDocument();
    });
  });

  it('rejects oversized camera/gallery photo uploads (>4MB) cleanly on mobile composer', async () => {
    render(<VoicePipelineApp />);
    fireEvent.click(screen.getByTestId('companion-lang-en'));

    const fileInput = screen.getByTestId('image-upload-input') as HTMLInputElement;
    expect(fileInput.getAttribute('capture')).toBe('environment');
    const oversized = new File([new Uint8Array(4 * 1024 * 1024 + 128)], 'blurry_big_page.jpg', {
      type: 'image/jpeg',
    });
    fireEvent.change(fileInput, { target: { files: [oversized] } });

    await waitFor(() => {
      const alerts = screen.getAllByRole('alert');
      expect(alerts.some((el) => /4\s*MB|size|large/i.test(el.textContent || ''))).toBe(true);
    });
  });
});
