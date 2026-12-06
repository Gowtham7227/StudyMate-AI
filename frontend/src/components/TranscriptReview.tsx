import React, { useState, useEffect } from 'react';

export interface TranscriptReviewProps {
  initialTranscript: string;
  isTranscribing: boolean;
  onSubmit: (correctedTranscript: string) => void;
  onReRecord: () => void;
  preferredLanguage?: string;
  disabled?: boolean;
}

export const TranscriptReview: React.FC<TranscriptReviewProps> = ({
  initialTranscript,
  isTranscribing,
  onSubmit,
  onReRecord,
  preferredLanguage = 'te-IN',
  disabled = false,
}) => {
  const [transcript, setTranscript] = useState(initialTranscript);
  const [hasEdited, setHasEdited] = useState(false);

  useEffect(() => {
    setTranscript(initialTranscript);
    setHasEdited(false);
  }, [initialTranscript]);

  const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setTranscript(e.target.value);
    setHasEdited(true);
  };

  const handleQuickAppend = (phrase: string) => {
    setTranscript((prev) => (prev ? `${prev} ${phrase}` : phrase));
    setHasEdited(true);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (transcript.trim()) {
      onSubmit(transcript.trim());
    }
  };

  const quickPhrases = [
    { label: 'వివరించండి (Explain)', text: 'దయచేసి వివరంగా వివరించండి.' },
    { label: 'ఉదాహరణ ఇవ్వండి (Give Example)', text: 'ఒక సాధారణ ఉదాహరణతో చెప్పండి.' },
    { label: 'క్విజ్ అడగండి (Ask Quiz)', text: 'దీనిపై ఒక క్విజ్ ప్రశ్న అడగండి.' },
    { label: 'English: Step-by-step', text: 'Please explain step-by-step.' },
  ];

  return (
    <div className="transcript-review-card">
      <div className="card-header">
        <h3 className="card-title">📝 Review & Correct Transcript</h3>
        <span className="lang-tag">
          Language: {preferredLanguage === 'te-IN' ? 'తెలుగు (Telugu)' : 'English (en-IN)'}
        </span>
      </div>

      {isTranscribing ? (
        <div className="transcribing-state" role="status">
          <div className="spinner"></div>
          <p>Transcribing your speech with Gnani Prisma STT (Telugu & English)...</p>
        </div>
      ) : (
        <form onSubmit={handleSubmit} className="transcript-form">
          <p className="instruction-text">
            Gnani STT converted your voice to text below. If any Telugu or scientific words need correction, you can edit them directly before sending to the 7-agent tutor.
          </p>

          <div className="textarea-wrapper">
            <textarea
              className="transcript-textarea"
              value={transcript}
              onChange={handleChange}
              rows={4}
              placeholder="Your spoken words will appear here. You can also type or edit..."
              disabled={disabled}
              data-testid="transcript-input"
            />
            {hasEdited && (
              <span className="edited-badge">✏️ Modified by student</span>
            )}
          </div>

          <div className="quick-phrases-bar">
            <span className="quick-label">Quick additions:</span>
            <div className="quick-chips">
              {quickPhrases.map((qp, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="chip-btn"
                  onClick={() => handleQuickAppend(qp.text)}
                  disabled={disabled}
                >
                  + {qp.label}
                </button>
              ))}
            </div>
          </div>

          <div className="action-buttons-group">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={disabled || !transcript.trim()}
            >
              🚀 Send to Tutor Agents
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onReRecord}
              disabled={disabled}
            >
              🔄 Re-record Voice
            </button>
          </div>
        </form>
      )}
    </div>
  );
};
