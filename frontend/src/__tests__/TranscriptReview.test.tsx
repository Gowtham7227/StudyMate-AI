import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { TranscriptReview } from '../components/TranscriptReview';

describe('TranscriptReview Component', () => {
  it('displays initial recognized STT transcript', () => {
    render(
      <TranscriptReview
        initialTranscript="కాంతి పరావర్తనం అంటే ఏమిటి?"
        isTranscribing={false}
        onSubmit={vi.fn()}
        onReRecord={vi.fn()}
      />
    );

    const input = screen.getByTestId('transcript-input') as HTMLTextAreaElement;
    expect(input.value).toBe('కాంతి పరావర్తనం అంటే ఏమిటి?');
    expect(screen.getByText(/Review & Correct Transcript/i)).toBeInTheDocument();
  });

  it('allows student to edit and correct transcript', () => {
    const handleSubmit = vi.fn();
    render(
      <TranscriptReview
        initialTranscript="కాంతి పరావర్తనం"
        isTranscribing={false}
        onSubmit={handleSubmit}
        onReRecord={vi.fn()}
      />
    );

    const input = screen.getByTestId('transcript-input');
    fireEvent.change(input, { target: { value: 'కాంతి పరావర్తన సూత్రాలు వివరించండి' } });

    expect(screen.getByText(/Modified by student/i)).toBeInTheDocument();

    const submitBtn = screen.getByText(/Send to Tutor Agents/i);
    fireEvent.click(submitBtn);

    expect(handleSubmit).toHaveBeenCalledWith('కాంతి పరావర్తన సూత్రాలు వివరించండి');
  });

  it('supports quick phrase appending to transcript', () => {
    const handleSubmit = vi.fn();
    render(
      <TranscriptReview
        initialTranscript="కిరణజన్య సంయోగక్రియ"
        isTranscribing={false}
        onSubmit={handleSubmit}
        onReRecord={vi.fn()}
      />
    );

    const quickBtn = screen.getByText(/\+ వివరించండి \(Explain\)/i);
    fireEvent.click(quickBtn);

    const input = screen.getByTestId('transcript-input') as HTMLTextAreaElement;
    expect(input.value).toContain('కిరణజన్య సంయోగక్రియ దయచేసి వివరంగా వివరించండి.');
  });

  it('calls onReRecord when Re-record button is clicked', () => {
    const handleReRecord = vi.fn();
    render(
      <TranscriptReview
        initialTranscript="టెస్ట్ ఆడియో"
        isTranscribing={false}
        onSubmit={vi.fn()}
        onReRecord={handleReRecord}
      />
    );

    const reRecordBtn = screen.getByText(/Re-record Voice/i);
    fireEvent.click(reRecordBtn);

    expect(handleReRecord).toHaveBeenCalledTimes(1);
  });

  it('shows transcribing spinner when isTranscribing is true', () => {
    render(
      <TranscriptReview
        initialTranscript=""
        isTranscribing={true}
        onSubmit={vi.fn()}
        onReRecord={vi.fn()}
      />
    );

    expect(screen.getByText(/Transcribing your speech with Gnani Prisma STT/i)).toBeInTheDocument();
    expect(screen.queryByTestId('transcript-input')).not.toBeInTheDocument();
  });
});
