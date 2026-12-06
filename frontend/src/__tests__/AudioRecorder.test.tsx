import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { AudioRecorder } from '../components/AudioRecorder';

describe('AudioRecorder Component', () => {
  let mockGetUserMedia: any;
  let mockMediaRecorder: any;

  beforeEach(() => {
    // Mock getUserMedia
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

    // Mock MediaRecorder
    mockMediaRecorder = vi.fn().mockImplementation(function (this: any, stream: any) {
      this.stream = stream;
      this.state = 'inactive';
      this.ondataavailable = null;
      this.onstop = null;
      this.start = vi.fn(() => {
        this.state = 'recording';
      });
      this.stop = vi.fn(() => {
        this.state = 'inactive';
        if (this.ondataavailable) {
          this.ondataavailable({ data: new Blob(['mock-audio-data'], { type: 'audio/wav' }) });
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

  afterEach(() => {
    vi.clearAllMocks();
  });

  it('renders initial microphone enable button', () => {
    render(<AudioRecorder onRecordingComplete={vi.fn()} />);
    expect(screen.getByText(/Enable Microphone Access/i)).toBeInTheDocument();
    expect(screen.getByText(/Mic Inactive/i)).toBeInTheDocument();
  });

  it('requests microphone permission explicitly when clicked', async () => {
    render(<AudioRecorder onRecordingComplete={vi.fn()} />);
    const enableBtn = screen.getByTestId('enable-mic-btn');
    fireEvent.click(enableBtn);

    await waitFor(() => {
      expect(mockGetUserMedia).toHaveBeenCalledWith({
        audio: {
          channelCount: { ideal: 1 },
          sampleRate: { ideal: 16000 },
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
    });

    await waitFor(() => {
      expect(screen.getByText(/Microphone Ready/i)).toBeInTheDocument();
      expect(screen.getByTestId('start-recording-btn')).toBeInTheDocument();
    });
  });

  it('falls back to basic audio when 16kHz sampleRate constraint throws OverconstrainedError', async () => {
    const overconstrainedErr = new Error('Constraint not satisfied');
    overconstrainedErr.name = 'OverconstrainedError';
    mockGetUserMedia
      .mockRejectedValueOnce(overconstrainedErr)
      .mockResolvedValueOnce({ getTracks: () => [{ stop: vi.fn() }] });

    render(<AudioRecorder onRecordingComplete={vi.fn()} />);
    fireEvent.click(screen.getByTestId('enable-mic-btn'));

    await waitFor(() => {
      expect(mockGetUserMedia).toHaveBeenLastCalledWith({ audio: true });
      expect(screen.getByText(/Microphone Ready/i)).toBeInTheDocument();
    });
  });

  it('handles microphone permission denial gracefully', async () => {
    const permError = new Error('Permission denied');
    permError.name = 'NotAllowedError';
    mockGetUserMedia.mockRejectedValueOnce(permError);

    render(<AudioRecorder onRecordingComplete={vi.fn()} />);
    const enableBtn = screen.getByTestId('enable-mic-btn');
    fireEvent.click(enableBtn);

    await waitFor(() => {
      expect(screen.getByText(/Permission Denied/i)).toBeInTheDocument();
      expect(screen.getByText(/Microphone access was denied/i)).toBeInTheDocument();
      expect(screen.getByText(/Retry Permission Request/i)).toBeInTheDocument();
    });
  });

  it('handles unsupported browsers when mediaDevices is missing', () => {
    Object.defineProperty(global.navigator, 'mediaDevices', {
      value: undefined,
      writable: true,
      configurable: true,
    });

    render(<AudioRecorder onRecordingComplete={vi.fn()} />);
    expect(screen.getByText(/Unsupported Browser/i)).toBeInTheDocument();
    expect(screen.getByText(/does not support audio recording/i)).toBeInTheDocument();
  });

  it('starts recording and switches to recording live state', async () => {
    render(<AudioRecorder onRecordingComplete={vi.fn()} />);
    fireEvent.click(screen.getByTestId('enable-mic-btn'));

    await waitFor(() => screen.getByTestId('start-recording-btn'));
    fireEvent.click(screen.getByTestId('start-recording-btn'));

    await waitFor(() => {
      expect(screen.getByText(/Recording Live/i)).toBeInTheDocument();
      expect(screen.getByTestId('stop-recording-btn')).toBeInTheDocument();
      expect(screen.getByText(/Listening to your question/i)).toBeInTheDocument();
    });
  });

  it('stops recording and displays audio preview element and completion button', async () => {
    const handleComplete = vi.fn();
    render(<AudioRecorder onRecordingComplete={handleComplete} />);
    fireEvent.click(screen.getByTestId('enable-mic-btn'));

    await waitFor(() => screen.getByTestId('start-recording-btn'));
    fireEvent.click(screen.getByTestId('start-recording-btn'));

    await waitFor(() => screen.getByTestId('stop-recording-btn'));
    fireEvent.click(screen.getByTestId('stop-recording-btn'));

    await waitFor(() => {
      expect(screen.getByText(/Clip Recorded/i)).toBeInTheDocument();
      expect(screen.getByTestId('audio-preview')).toBeInTheDocument();
      expect(screen.getByTestId('confirm-recording-btn')).toBeInTheDocument();
    });

    // Click confirm
    fireEvent.click(screen.getByTestId('confirm-recording-btn'));
    expect(handleComplete).toHaveBeenCalledTimes(1);
    expect(handleComplete).toHaveBeenCalledWith(expect.any(Blob), expect.any(String));
  });

  it('cancels recording and resets state when cancel is clicked', async () => {
    const handleCancel = vi.fn();
    render(<AudioRecorder onRecordingComplete={vi.fn()} onCancel={handleCancel} />);
    fireEvent.click(screen.getByTestId('enable-mic-btn'));

    await waitFor(() => screen.getByTestId('start-recording-btn'));
    fireEvent.click(screen.getByTestId('start-recording-btn'));

    await waitFor(() => screen.getByTestId('cancel-recording-btn'));
    fireEvent.click(screen.getByTestId('cancel-recording-btn'));

    expect(handleCancel).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Microphone Ready/i)).toBeInTheDocument();
  });
});
