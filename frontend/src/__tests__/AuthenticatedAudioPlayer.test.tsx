import React from 'react';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { AuthenticatedAudioPlayer } from '../components/AuthenticatedAudioPlayer';
import * as api from '../services/api';

describe('AuthenticatedAudioPlayer Component', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('fetches authenticated audio blob and renders player controls', async () => {
    const mockBlob = new Blob(['mock-audio-bytes'], { type: 'audio/wav' });
    vi.spyOn(api, 'fetchAuthenticatedAudio').mockResolvedValueOnce(mockBlob);

    render(<AuthenticatedAudioPlayer audioUrl="/api/v1/audio/aud_12345" />);

    expect(screen.getByText(/Loading secure audio stream/i)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByTestId('auth-audio-element')).toBeInTheDocument();
      expect(screen.getByLabelText(/Play speech/i)).toBeInTheDocument();
    });

    expect(api.fetchAuthenticatedAudio).toHaveBeenCalledWith('/api/v1/audio/aud_12345', undefined);
  });

  it('displays error when audio fetch fails or access is denied', async () => {
    vi.spyOn(api, 'fetchAuthenticatedAudio').mockRejectedValueOnce(
      new Error('API Error 404: Audio artifact not found or access denied.')
    );

    render(<AuthenticatedAudioPlayer audioUrl="/api/v1/audio/aud_forbidden" />);

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
      expect(screen.getByText(/Audio artifact not found or access denied/i)).toBeInTheDocument();
    });
  });

  it('toggles play and pause on button click', async () => {
    const mockBlob = new Blob(['mock-audio-bytes'], { type: 'audio/wav' });
    vi.spyOn(api, 'fetchAuthenticatedAudio').mockResolvedValueOnce(mockBlob);

    render(<AuthenticatedAudioPlayer audioUrl="/api/v1/audio/aud_12345" />);

    await waitFor(() => screen.getByLabelText(/Play speech/i));
    const playBtn = screen.getByLabelText(/Play speech/i);
    fireEvent.click(playBtn);
  });
});
