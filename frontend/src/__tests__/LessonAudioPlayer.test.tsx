import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { LessonAudioPlayer } from '../components/LessonAudioPlayer';
import { TutorResponseView } from '../components/TutorResponseView';
import * as api from '../services/api';
import { AudioSectionMetadata, TutorTurnResponse } from '../services/api';

const mockBlob = new Blob(['mock-wav-bytes'], { type: 'audio/wav' });

describe('LessonAudioPlayer Component', () => {
  const mockSections: AudioSectionMetadata[] = [
    {
      section_index: 0,
      total_sections: 3,
      title: '🎯 లక్ష్యం (Learning Objective)',
      audio_url: '/api/v1/audio/aud_sec_0',
      audio_id: 'aud_sec_0',
      speech_text: 'ఈ పాఠంలో మనం న్యూటన్ రెండవ నియమాన్ని నేర్చుకుంటాం.',
      status: 'completed',
    },
    {
      section_index: 1,
      total_sections: 3,
      title: '📖 కీలక భావన (Core Concept)',
      audio_url: '/api/v1/audio/aud_sec_1',
      audio_id: 'aud_sec_1',
      speech_text: 'బలం ద్రవ్యవేగ మార్పు రేటుకు సమానం.',
      status: 'completed',
    },
    {
      section_index: 2,
      total_sections: 3,
      title: '📐 సూత్రం (Formula)',
      audio_url: '/api/v1/audio/aud_sec_2',
      audio_id: 'aud_sec_2',
      speech_text: 'ఎఫ్ సమానం ఎం ఇంటు ఏ.',
      status: 'completed',
    },
  ];

  beforeEach(() => {
    vi.clearAllMocks();
    vi.spyOn(api, 'fetchAuthenticatedAudio').mockResolvedValue(mockBlob);

    // Mock HTMLMediaElement methods
    window.HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
    window.HTMLMediaElement.prototype.pause = vi.fn();
    window.HTMLMediaElement.prototype.load = vi.fn();

    // Mock URL methods
    global.URL.createObjectURL = vi.fn(() => 'blob:http://localhost/mock-audio-uuid');
    global.URL.revokeObjectURL = vi.fn();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders player with first section and total section count', async () => {
    render(<LessonAudioPlayer sections={mockSections} />);

    expect(screen.getByTestId('lesson-audio-player')).toBeInTheDocument();
    expect(screen.getByText(/Section 1 of 3/i)).toBeInTheDocument();
    expect(screen.getByTestId('active-section-title')).toHaveTextContent('🎯 లక్ష్యం (Learning Objective)');
    expect(screen.getByText(/Overall Lesson Progress/i)).toBeInTheDocument();
    expect(screen.getByTestId('sections-pill-grid')).toBeInTheDocument();

    await waitFor(() => {
      expect(api.fetchAuthenticatedAudio).toHaveBeenCalledWith('/api/v1/audio/aud_sec_0', undefined);
    });
  });

  it('toggles play, pause, and resume', async () => {
    render(<LessonAudioPlayer sections={mockSections} />);

    await waitFor(() => {
      expect(api.fetchAuthenticatedAudio).toHaveBeenCalled();
    });

    const playBtn = screen.getByTestId('play-pause-btn');

    // Click Play
    fireEvent.click(playBtn);
    await waitFor(() => {
      expect(window.HTMLMediaElement.prototype.play).toHaveBeenCalled();
    });

    // Click Pause
    fireEvent.click(playBtn);
    await waitFor(() => {
      expect(window.HTMLMediaElement.prototype.pause).toHaveBeenCalled();
    });
  });

  it('navigates through sections using Next and Previous buttons', async () => {
    const onSectionChange = vi.fn();
    render(<LessonAudioPlayer sections={mockSections} onSectionChange={onSectionChange} />);

    await waitFor(() => screen.getByTestId('next-section-btn'));

    // Move to Section 2
    fireEvent.click(screen.getByTestId('next-section-btn'));
    await waitFor(() => {
      expect(screen.getByText(/Section 2 of 3/i)).toBeInTheDocument();
      expect(screen.getByTestId('active-section-title')).toHaveTextContent('📖 కీలక భావన (Core Concept)');
      expect(onSectionChange).toHaveBeenCalledWith(1);
    });

    // Move to Section 3
    fireEvent.click(screen.getByTestId('next-section-btn'));
    await waitFor(() => {
      expect(screen.getByText(/Section 3 of 3/i)).toBeInTheDocument();
      expect(screen.getByTestId('active-section-title')).toHaveTextContent('📐 సూత్రం (Formula)');
      expect(onSectionChange).toHaveBeenCalledWith(2);
    });

    // Next is now disabled on last section
    expect(screen.getByTestId('next-section-btn')).toBeDisabled();

    // Move back to Section 2
    fireEvent.click(screen.getByTestId('prev-section-btn'));
    await waitFor(() => {
      expect(screen.getByText(/Section 2 of 3/i)).toBeInTheDocument();
    });
  });

  it('replays current section from the beginning', async () => {
    render(<LessonAudioPlayer sections={mockSections} />);

    await waitFor(() => screen.getByTestId('replay-section-btn'));
    const replayBtn = screen.getByTestId('replay-section-btn');
    fireEvent.click(replayBtn);

    expect(window.HTMLMediaElement.prototype.play).toHaveBeenCalled();
  });

  it('auto-advances to next section when audio ends', async () => {
    const onLessonComplete = vi.fn();
    render(<LessonAudioPlayer sections={mockSections} onLessonComplete={onLessonComplete} />);

    const audioElement = screen.getByTestId('lesson-audio-element');

    // Section 1 ends -> auto-advance to Section 2
    fireEvent.ended(audioElement);
    await waitFor(() => {
      expect(screen.getByText(/Section 2 of 3/i)).toBeInTheDocument();
    });

    // Section 2 ends -> auto-advance to Section 3
    fireEvent.ended(audioElement);
    await waitFor(() => {
      expect(screen.getByText(/Section 3 of 3/i)).toBeInTheDocument();
    });

    // Section 3 (final) ends -> displays completion banner
    fireEvent.ended(audioElement);
    await waitFor(() => {
      expect(screen.getByTestId('lesson-completed-banner')).toBeInTheDocument();
      expect(screen.getByText(/Lesson Audio Completed/i)).toBeInTheDocument();
      expect(onLessonComplete).toHaveBeenCalled();
    });
  });

  it('handles failed section and supports retry without regenerating entire lesson', async () => {
    const sectionsWithFailure: AudioSectionMetadata[] = [
      {
        section_index: 0,
        total_sections: 2,
        title: 'Section 1 Normal',
        audio_url: '/api/v1/audio/sec_ok',
        status: 'completed',
        speech_text: 'First section text.',
      },
      {
        section_index: 1,
        total_sections: 2,
        title: 'Section 2 Failed',
        audio_url: null,
        status: 'failed',
        speech_text: 'Failed section text to regenerate.',
      },
    ];

    vi.spyOn(api, 'synthesizeSpeech').mockResolvedValueOnce({
      audio_id: 'aud_retried_999',
      audio_url: '/api/v1/audio/aud_retried_999',
      byte_size: 2048,
      mime_type: 'audio/wav',
    });

    render(<LessonAudioPlayer sections={sectionsWithFailure} />);

    // Wait for initial section 0 load to complete so next button is enabled
    await waitFor(() => {
      expect(screen.getByTestId('next-section-btn')).not.toBeDisabled();
    });

    // Navigate to failed section 2
    fireEvent.click(screen.getByTestId('next-section-btn'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
      expect(screen.getByTestId('retry-section-btn')).toBeInTheDocument();
    });

    // Click retry button
    fireEvent.click(screen.getByTestId('retry-section-btn'));

    await waitFor(() => {
      expect(api.synthesizeSpeech).toHaveBeenCalledWith(
        'Failed section text to regenerate.',
        'te-IN',
        undefined
      );
      // Status pill should update to ready or playing
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });
  });

  it('cleans up audio and revokes object URLs on unmount', async () => {
    const { unmount } = render(<LessonAudioPlayer sections={mockSections} />);

    await waitFor(() => {
      expect(global.URL.createObjectURL).toHaveBeenCalled();
    });

    unmount();

    expect(window.HTMLMediaElement.prototype.pause).toHaveBeenCalled();
    expect(global.URL.revokeObjectURL).toHaveBeenCalled();
  });
});

describe('TutorResponseView Player Integration', () => {
  beforeEach(() => {
    vi.spyOn(api, 'fetchAuthenticatedAudio').mockResolvedValue(mockBlob);
    window.HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
    window.HTMLMediaElement.prototype.pause = vi.fn();
    window.HTMLMediaElement.prototype.load = vi.fn();
    global.URL.createObjectURL = vi.fn(() => 'blob:http://localhost/mock-audio-uuid');
    global.URL.revokeObjectURL = vi.fn();
  });

  it('renders LessonAudioPlayer when audio_sections is provided', () => {
    const responseWithSections: TutorTurnResponse = {
      session_id: 'sess_1',
      turn_id: 'turn_1',
      workflow: 'DIRECT_TEACHING',
      active_agent: 'teaching_agent',
      response_text: 'Sample response',
      audio_url: '/api/v1/audio/aud_first',
      audio_sections: [
        {
          section_index: 0,
          total_sections: 1,
          title: 'Learning Objective',
          audio_url: '/api/v1/audio/aud_first',
          status: 'completed',
        },
      ],
    };

    render(<TutorResponseView response={responseWithSections} />);

    expect(screen.getByTestId('lesson-audio-player')).toBeInTheDocument();
    expect(screen.getByTestId('active-narration-pill')).toHaveTextContent('Learning Objective');
  });

  it('falls back to single AuthenticatedAudioPlayer when audio_sections is missing (backward compatibility)', async () => {
    const legacyResponse: TutorTurnResponse = {
      session_id: 'sess_1',
      turn_id: 'turn_1',
      workflow: 'DIRECT_TEACHING',
      active_agent: 'teaching_agent',
      response_text: 'Sample response',
      audio_url: '/api/v1/audio/aud_legacy',
    };

    render(<TutorResponseView response={legacyResponse} />);

    expect(screen.queryByTestId('lesson-audio-player')).not.toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId('auth-audio-element')).toBeInTheDocument();
    });
  });
});
