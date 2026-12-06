import React from 'react';
import { DisplayMath, InlineMath } from './MathRenderer';
import {
  IncrementalMarkdownBlock,
  parseIncrementalMarkdown,
} from '../utils/incrementalMarkdown';

export interface ProgressiveMarkdownViewProps {
  content: string;
  className?: string;
}

/**
 * Renders non-math text segments supporting balanced `**bold**` and `` `inline code` ``
 * while leaving partial/unclosed formatting verbatim so mid-stream chunks never break DOM.
 */
const renderFormattedTextSpan = (text: string, keyPrefix: string): React.ReactNode => {
  const parts = text.split(/(`[^`\n]+`)/g);
  return parts.map((segment, idx) => {
    if (segment.startsWith('`') && segment.endsWith('`') && segment.length >= 2) {
      return (
        <code key={`${keyPrefix}_c_${idx}`} className="streaming-inline-code">
          {segment.slice(1, -1)}
        </code>
      );
    }

    const boldParts = segment.split(/(\*\*[^*\n]+\*\*)/g);
    return boldParts.map((bp, bIdx) => {
      if (bp.startsWith('**') && bp.endsWith('**') && bp.length >= 4) {
        return <strong key={`${keyPrefix}_b_${idx}_${bIdx}`}>{bp.slice(2, -2)}</strong>;
      }
      const subLines = bp.split('\n');
      return (
        <React.Fragment key={`${keyPrefix}_t_${idx}_${bIdx}`}>
          {subLines.map((line, lIdx) => (
            <React.Fragment key={lIdx}>
              {line}
              {lIdx < subLines.length - 1 && <br />}
            </React.Fragment>
          ))}
        </React.Fragment>
      );
    });
  });
};

const InlineRichContent: React.FC<{ content: string }> = ({ content }) => {
  if (!content) return null;
  const displayParts = content.split(/(\$\$[\s\S]*?\$\$)/g);

  return (
    <span className="progressive-inline-rich">
      {displayParts.map((part, dIdx) => {
        if (part.startsWith('$$') && part.endsWith('$$') && part.length >= 4) {
          return <DisplayMath key={`dm_${dIdx}`} latex={part.slice(2, -2).trim()} />;
        }
        const inlineParts = part.split(/(\$[^\$\n]+\$)/g);
        return (
          <React.Fragment key={`dp_${dIdx}`}>
            {inlineParts.map((seg, iIdx) => {
              if (seg.startsWith('$') && seg.endsWith('$') && seg.length >= 2) {
                return <InlineMath key={`im_${dIdx}_${iIdx}`} latex={seg.slice(1, -1).trim()} />;
              }
              return (
                <React.Fragment key={`tx_${dIdx}_${iIdx}`}>
                  {renderFormattedTextSpan(seg, `${dIdx}_${iIdx}`)}
                </React.Fragment>
              );
            })}
          </React.Fragment>
        );
      })}
    </span>
  );
};

const renderBlock = (block: IncrementalMarkdownBlock, idx: number): React.ReactNode => {
  switch (block.kind) {
    case 'heading': {
      if (block.level <= 2) {
        return (
          <h3 key={idx} className="edu-heading h2">
            <InlineRichContent content={block.content} />
          </h3>
        );
      }
      return (
        <h4 key={idx} className="edu-heading h3">
          <InlineRichContent content={block.content} />
        </h4>
      );
    }

    case 'code_block':
      return (
        <div
          key={idx}
          className={`streaming-code-block ${block.isComplete ? 'complete' : 'incomplete'}`}
          data-testid="progressive-code-block"
          data-complete={block.isComplete ? 'true' : 'false'}
        >
          {block.language && <div className="streaming-code-lang">{block.language}</div>}
          <pre>
            <code>{block.code}</code>
          </pre>
        </div>
      );

    case 'table':
      return (
        <div
          key={idx}
          className="streaming-table-wrapper"
          data-testid="progressive-table"
          data-complete={block.isComplete ? 'true' : 'false'}
        >
          <table className="edu-table">
            <thead>
              <tr>
                {block.headers.map((h, hIdx) => (
                  <th key={hIdx}>
                    <InlineRichContent content={h} />
                  </th>
                ))}
              </tr>
            </thead>
            {block.rows.length > 0 && (
              <tbody>
                {block.rows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {row.map((cell, cIdx) => (
                      <td key={cIdx}>
                        <InlineRichContent content={cell} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>
      );

    case 'bullet_list':
      return (
        <ul key={idx} className="edu-bullet-list">
          {block.items.map((item, i) => (
            <li key={i} className="bullet-item">
              <InlineRichContent content={item} />
            </li>
          ))}
        </ul>
      );

    case 'ordered_list':
      return (
        <ol key={idx} className="edu-steps-list">
          {block.items.map((step, i) => (
            <li key={i} className="step-item">
              <span className="step-number">{i + 1}</span>
              <div className="step-content">
                <InlineRichContent content={step} />
              </div>
            </li>
          ))}
        </ol>
      );

    case 'pending_raw':
      return (
        <div
          key={idx}
          className={`streaming-pending-fragment ${block.reason}`}
          data-testid="progressive-pending-fragment"
        >
          {block.content}
        </div>
      );

    case 'paragraph':
    default:
      return (
        <div key={idx} className="edu-paragraph">
          <InlineRichContent content={block.content} />
        </div>
      );
  }
};

/**
 * Progressive Markdown + KaTeX view designed specifically for streaming `tutor_text_delta`.
 */
export const ProgressiveMarkdownView: React.FC<ProgressiveMarkdownViewProps> = ({
  content,
  className = '',
}) => {
  if (!content) return null;
  const blocks = parseIncrementalMarkdown(content);

  return (
    <div className={`progressive-markdown-view ${className}`} data-testid="progressive-markdown-view">
      {blocks.map((block, idx) => renderBlock(block, idx))}
    </div>
  );
};
