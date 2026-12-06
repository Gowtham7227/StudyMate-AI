import React from 'react';
import katex from 'katex';

export interface MathFormulaProps {
  latex: string;
  className?: string;
  label?: string;
}

/**
 * Render an inline mathematical expression via KaTeX.
 */
export const InlineMath: React.FC<MathFormulaProps> = ({ latex, className = '' }) => {
  try {
    const html = katex.renderToString(latex, {
      throwOnError: false,
      displayMode: false,
      strict: false,
    });
    return (
      <span
        className={`math-inline ${className}`}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  } catch {
    return <span className={`math-fallback math-inline ${className}`}>${latex}$</span>;
  }
};

/**
 * Render a display equation via KaTeX with horizontal scroll responsiveness.
 */
export const DisplayMath: React.FC<MathFormulaProps> = ({ latex, className = '', label }) => {
  try {
    const html = katex.renderToString(latex, {
      throwOnError: false,
      displayMode: true,
      strict: false,
    });
    return (
      <div className={`equation-container ${className}`}>
        <div className="math-scroll-wrapper" tabIndex={0} aria-label="Mathematical formula">
          <div className="math-display" dangerouslySetInnerHTML={{ __html: html }} />
        </div>
        {label && <span className="equation-label">({label})</span>}
      </div>
    );
  } catch {
    return (
      <div className={`equation-container math-fallback ${className}`}>
        <div className="math-scroll-wrapper">
          <code>$${latex}$$</code>
        </div>
        {label && <span className="equation-label">({label})</span>}
      </div>
    );
  }
};

export interface MathRendererProps {
  content: string;
  className?: string;
}

/**
 * Parses a mixed text/markdown string containing:
 * - Display equations: $$ ... $$
 * - Inline math: $ ... $
 * and renders formatted math with KaTeX alongside text.
 */
export const MathRenderer: React.FC<MathRendererProps> = ({ content, className = '' }) => {
  if (!content) return null;

  // Split on display math $$ ... $$
  const displayParts = content.split(/(\$\$[\s\S]*?\$\$)/g);

  return (
    <div className={`math-rendered-text ${className}`}>
      {displayParts.map((part, dIdx) => {
        if (part.startsWith('$$') && part.endsWith('$$') && part.length >= 4) {
          const formula = part.slice(2, -2).trim();
          return <DisplayMath key={dIdx} latex={formula} />;
        }

        // Split on inline math $ ... $
        const inlineParts = part.split(/(\$[^\$\n]+\$)/g);

        return (
          <span key={dIdx}>
            {inlineParts.map((segment, iIdx) => {
              if (segment.startsWith('$') && segment.endsWith('$') && segment.length >= 2) {
                const formula = segment.slice(1, -1).trim();
                return <InlineMath key={iIdx} latex={formula} />;
              }

              // Preserve line breaks within paragraphs
              const lines = segment.split('\n');
              return (
                <span key={iIdx}>
                  {lines.map((line, lIdx) => (
                    <React.Fragment key={lIdx}>
                      {line}
                      {lIdx < lines.length - 1 && <br />}
                    </React.Fragment>
                  ))}
                </span>
              );
            })}
          </span>
        );
      })}
    </div>
  );
};
