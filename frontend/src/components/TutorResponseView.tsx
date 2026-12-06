import React, { useState } from 'react';
import { TutorTurnResponse } from '../services/api';
import { AuthenticatedAudioPlayer } from './AuthenticatedAudioPlayer';
import { LessonAudioPlayer } from './LessonAudioPlayer';
import { MathRenderer } from './MathRenderer';
import { StructuredContentRenderer } from './StructuredContentRenderer';

export interface TutorResponseViewProps {
  response: TutorTurnResponse;
  authToken?: string;
  isSynthesizingTTS?: boolean;
  fetchAudioBlob?: (url: string) => Promise<Blob>;
  onSynthesizeSpeech?: (text: string, lang: string) => Promise<{ audio_id: string; audio_url: string }>;
}

export const TutorResponseView: React.FC<TutorResponseViewProps> = ({
  response,
  authToken,
  isSynthesizingTTS = false,
  fetchAudioBlob,
  onSynthesizeSpeech,
}) => {
  const [activeSectionIndex, setActiveSectionIndex] = useState<number>(0);
  const getAgentLabel = (agentName: string) => {
    switch (agentName) {
      case 'teaching_agent':
        return '🧑‍🏫 Teaching Agent (Step-by-step concepts)';
      case 'quiz_agent':
        return '❓ Quiz Agent (Curriculum-grounded question)';
      case 'evaluation_agent':
        return '🎯 Evaluation Agent (Answer assessment & remediation)';
      case 'study_planner':
        return '📅 Study Planner (Adaptive schedule & milestones)';
      case 'student_mentor':
        return '🌟 Student Mentor (Habits & Motivation)';
      case 'performance_analyst':
        return '📊 Performance Analyst (Mastery tracking)';
      case 'orchestrator':
      default:
        return '🧭 Master Orchestrator';
    }
  };

  const getWorkflowBadgeClass = (workflow: string) => {
    if (workflow.includes('QUIZ')) return 'badge-quiz';
    if (workflow.includes('EVALUATION')) return 'badge-eval';
    if (workflow.includes('PLANNING')) return 'badge-plan';
    if (workflow.includes('MENTOR')) return 'badge-mentor';
    return 'badge-teach';
  };

  const hasStructuredBlocks = Boolean(
    response.structured_content &&
    response.structured_content.blocks &&
    response.structured_content.blocks.length > 0
  );

  return (
    <div className="tutor-response-card" data-testid="tutor-response-view">
      <div className="response-header">
        <div className="agent-identity">
          <span className="agent-badge">{getAgentLabel(response.active_agent)}</span>
          <span className={`workflow-badge ${getWorkflowBadgeClass(response.workflow)}`}>
            {response.workflow}
          </span>
        </div>
      </div>

      {/* 1. Structured Educational Content or Mathematical Markdown */}
      <div className="text-response-section" data-testid="text-response-section">
        <div className="section-label-row">
          <h4 className="section-label">📖 Written Explanation</h4>
          {response.audio_sections && response.audio_sections[activeSectionIndex] && (
            <span className="active-narration-pill" data-testid="active-narration-pill">
              🎧 Narrating: {response.audio_sections[activeSectionIndex].title}
            </span>
          )}
        </div>
        <div className="response-text-content">
          {hasStructuredBlocks && response.structured_content ? (
            <StructuredContentRenderer content={response.structured_content} />
          ) : (
            <div className="primary-text">
              <MathRenderer content={response.response_text} />
            </div>
          )}
        </div>
      </div>

      {/* 2. Structured Quiz Card (if returned by QuizAgent) */}
      {response.quiz_question && (
        <div className="quiz-card-box">
          <h4 className="quiz-title">
            📝 Quiz Question ({response.quiz_question.subject || 'Curriculum'} - Class {response.quiz_question.class_level || '10'})
          </h4>
          <div className="quiz-question-text">
            <MathRenderer content={response.quiz_question.question_text || response.quiz_question.question || ''} />
          </div>
          {response.quiz_question.options && response.quiz_question.options.length > 0 && (
            <ul className="quiz-options-list">
              {response.quiz_question.options.map((opt: string, idx: number) => (
                <li key={idx} className="quiz-option-item">
                  <span className="opt-letter">{String.fromCharCode(65 + idx)}.</span>{' '}
                  <MathRenderer content={opt} />
                </li>
              ))}
            </ul>
          )}
          {response.quiz_question.hint && (
            <p className="quiz-hint-text">
              💡 <em>సూచన (Hint):</em> {response.quiz_question.hint}
            </p>
          )}
        </div>
      )}

      {/* 3. Structured Evaluation Card (if returned by EvaluationAgent) */}
      {response.evaluation_result && (
        <div className="eval-card-box">
          <h4 className="eval-title">🎯 Answer Assessment</h4>
          <div className="eval-scores">
            <span className={`eval-verdict ${response.evaluation_result.is_correct ? 'verdict-correct' : 'verdict-incorrect'}`}>
              {response.evaluation_result.is_correct ? '✅ Correct' : '❌ Needs Practice'}
            </span>
            <span className="eval-score">
              Score: {response.evaluation_result.score !== undefined ? `${(response.evaluation_result.score * 100).toFixed(0)}%` : 'N/A'}
            </span>
          </div>
          {(response.evaluation_result.misconception || response.evaluation_result.misconception_detected) && (
            <p className="eval-misconception">
              ⚠️ Misconception: {response.evaluation_result.misconception || response.evaluation_result.misconception_detected}
            </p>
          )}
          {response.evaluation_result.step_by_step_solution && (
            <div className="eval-solution-box">
              <strong>సరైన సాధన (Correct Solution):</strong>
              <MathRenderer content={response.evaluation_result.step_by_step_solution} />
            </div>
          )}
          {(response.evaluation_result.feedback || response.evaluation_result.remediation_guidance) && (
            <div className="eval-remediation">
              <strong>💡 వివరణ (Feedback):</strong>
              <MathRenderer content={response.evaluation_result.feedback || response.evaluation_result.remediation_guidance || ''} />
            </div>
          )}
        </div>
      )}

      {/* 4. Authenticated Audio Playback Section */}
      <div className="audio-response-section">
        {response.audio_sections && response.audio_sections.length > 0 ? (
          <LessonAudioPlayer
            sections={response.audio_sections}
            auth={{ token: authToken }}
            autoPlay={true}
            onSectionChange={(idx) => setActiveSectionIndex(idx)}
            fetchAudioBlob={fetchAudioBlob}
            onSynthesizeSpeech={onSynthesizeSpeech}
          />
        ) : response.audio_url ? (
          <AuthenticatedAudioPlayer
            audioUrl={response.audio_url}
            auth={{ token: authToken }}
            autoPlay={true}
            fetchAudioBlob={fetchAudioBlob}
          />
        ) : isSynthesizingTTS ? (
          <div className="tts-synthesizing-box">
            <div className="spinner-sm"></div>
            <span>Generating Telugu/English speech with Gnani Timbre TTS...</span>
          </div>
        ) : null}
      </div>
    </div>
  );
};
