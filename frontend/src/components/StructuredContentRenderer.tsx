import React, { useState } from 'react';
import { StructuredContent, ContentBlock } from '../services/api';
import { DisplayMath, InlineMath, MathRenderer } from './MathRenderer';

export interface StructuredContentRendererProps {
  content: StructuredContent;
  className?: string;
}

export const StructuredContentRenderer: React.FC<StructuredContentRendererProps> = ({
  content,
  className = '',
}) => {
  if (!content || !content.blocks || content.blocks.length === 0) {
    return null;
  }

  return (
    <div className={`structured-educational-content ${className}`} data-testid="structured-content-view">
      {content.title && <h3 className="content-main-title">{content.title}</h3>}
      {content.learning_objective && (
        <div className="learning-objective-card">
          <span className="objective-icon">🎯</span>
          <div className="objective-text">
            <strong>లక్ష్యం (Learning Objective):</strong> {content.learning_objective}
          </div>
        </div>
      )}

      <div className="content-blocks-flow">
        {content.blocks.map((block, idx) => (
          <BlockRenderer key={idx} block={block} />
        ))}
      </div>
    </div>
  );
};

const BlockRenderer: React.FC<{ block: ContentBlock }> = ({ block }) => {
  const [showAnswer, setShowAnswer] = useState(false);

  switch (block.type) {
    case 'heading': {
      const level = block.level || 3;
      if (level === 1) return <h2 className="edu-heading h1">{block.content}</h2>;
      if (level === 2) return <h3 className="edu-heading h2">{block.content}</h3>;
      return <h4 className="edu-heading h3">{block.content}</h4>;
    }

    case 'paragraph':
      return (
        <div className="edu-paragraph">
          <MathRenderer content={block.content || ''} />
        </div>
      );

    case 'bullet_list':
      return (
        <ul className="edu-bullet-list">
          {(block.items || []).map((item, i) => (
            <li key={i} className="bullet-item">
              <MathRenderer content={item} />
            </li>
          ))}
        </ul>
      );

    case 'numbered_steps':
      return (
        <ol className="edu-steps-list">
          {(block.items || []).map((step, i) => (
            <li key={i} className="step-item">
              <span className="step-number">{i + 1}</span>
              <div className="step-content">
                <MathRenderer content={step} />
              </div>
            </li>
          ))}
        </ol>
      );

    case 'equation':
      return (
        <div className="edu-equation-card">
          <DisplayMath latex={block.latex || ''} label={block.label} />
          {block.explanation && (
            <div className="equation-explanation">
              <MathRenderer content={block.explanation} />
            </div>
          )}
        </div>
      );

    case 'chemical_equation':
      return (
        <div className="edu-chemical-card">
          <span className="chem-badge">⚗️ రసాయన సమీకరణం (Chemical Reaction)</span>
          <DisplayMath latex={block.latex || ''} />
          {block.explanation && (
            <div className="chem-explanation">
              <MathRenderer content={block.explanation} />
            </div>
          )}
        </div>
      );

    case 'formula':
      return (
        <div className="edu-formula-card">
          <div className="formula-header">
            <span className="formula-badge">📐 గణిత/భౌతిక సూత్రం (Formula)</span>
          </div>
          <DisplayMath latex={block.latex || ''} label={block.label} />
          {block.variables && Object.keys(block.variables).length > 0 && (
            <div className="formula-variables-box">
              <span className="variables-title">గుర్తుల వివరణ (Notation & Units):</span>
              <div className="variables-grid">
                {Object.entries(block.variables).map(([variable, description], vIdx) => (
                  <div key={vIdx} className="variable-pill">
                    <span className="var-symbol"><InlineMath latex={variable} /></span>
                    <span className="var-sep">:</span>
                    <span className="var-desc">{description}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      );

    case 'example':
      return (
        <div className="edu-example-card">
          <div className="example-header">
            <span className="example-badge">📝 ఉదాహరణ లెక్క (Worked Example)</span>
            {block.title && <h5 className="example-title">{block.title}</h5>}
          </div>
          {block.problem && (
            <div className="example-problem">
              <strong>సమస్య (Problem):</strong>
              <MathRenderer content={block.problem} />
            </div>
          )}
          {block.steps && block.steps.length > 0 && (
            <div className="example-steps">
              <strong>సాధన దశలు (Step-by-Step Solution):</strong>
              <ol className="calc-steps-list">
                {block.steps.map((st, sIdx) => (
                  <li key={sIdx} className="calc-step-row">
                    <MathRenderer content={st} />
                  </li>
                ))}
              </ol>
            </div>
          )}
          {block.solution && (
            <div className="example-final-answer">
              <span className="answer-label">తుది సమాధానం (Final Answer):</span>
              <div className="answer-val">
                <MathRenderer content={block.solution} />
              </div>
            </div>
          )}
        </div>
      );

    case 'definition':
      return (
        <div className="edu-definition-card">
          <span className="def-badge">📖 నిర్వచనం (Definition)</span>
          {block.term && <h5 className="def-term">{block.term}</h5>}
          <div className="def-text">
            <MathRenderer content={block.definition || block.content || ''} />
          </div>
        </div>
      );

    case 'table':
      return (
        <div className="edu-table-wrapper">
          <table className="edu-table">
            {block.headers && (
              <thead>
                <tr>
                  {block.headers.map((h, hIdx) => (
                    <th key={hIdx}>
                      <MathRenderer content={h} />
                    </th>
                  ))}
                </tr>
              </thead>
            )}
            <tbody>
              {(block.rows || []).map((row, rIdx) => (
                <tr key={rIdx}>
                  {row.map((cell, cIdx) => (
                    <td key={cIdx}>
                      <MathRenderer content={cell} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );

    case 'knowledge_check':
      return (
        <div className="edu-knowledge-card">
          <div className="check-header">
            <span className="check-badge">❓ స్వీయ పరిశీలన ప్రశ్న (Knowledge Check)</span>
          </div>
          <div className="check-question">
            <MathRenderer content={block.question || block.content || ''} />
          </div>
          {block.hint && (
            <div className="check-hint">
              <span className="hint-label">💡 సూచన (Hint):</span> {block.hint}
            </div>
          )}
          {block.answer && (
            <div className="check-answer-toggle">
              <button
                type="button"
                className="btn-reveal-answer"
                onClick={() => setShowAnswer(!showAnswer)}
              >
                {showAnswer ? 'సమాధానం దాచు (Hide Answer)' : 'సమాధానం చూడండి (Reveal Answer)'}
              </button>
              {showAnswer && (
                <div className="revealed-answer-box">
                  <strong>సరైన సమాధానం (Answer):</strong>
                  <MathRenderer content={block.answer} />
                </div>
              )}
            </div>
          )}
        </div>
      );

    case 'code':
      return (
        <div className="edu-code-card">
          {block.language && <span className="code-lang-tag">{block.language}</span>}
          <pre className="code-block">
            <code>{block.code || block.content}</code>
          </pre>
        </div>
      );

    default:
      return (
        <div className="edu-generic-block">
          <MathRenderer content={block.content || ''} />
        </div>
      );
  }
};
