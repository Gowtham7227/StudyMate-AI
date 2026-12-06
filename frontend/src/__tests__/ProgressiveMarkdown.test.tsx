import React from 'react';
import { render, screen } from '@testing-library/react';
import { describe, it, expect } from 'vitest';
import { parseIncrementalMarkdown, splitTrailingIncompleteMath } from '../utils/incrementalMarkdown';
import { ProgressiveMarkdownView } from '../components/ProgressiveMarkdownView';

describe('Incremental Markdown Parser & ProgressiveMarkdownView', () => {
  it('holds unclosed inline and display math safely without invoking broken KaTeX until delimiter closes', () => {
    const partialDisplay = 'Newton second law is\n$$F = m \\cdot';
    const splitDisplay = splitTrailingIncompleteMath(partialDisplay);
    expect(splitDisplay.safePrefix).toBe('Newton second law is\n');
    expect(splitDisplay.incompleteTail).toBe('$$F = m \\cdot');

    const { rerender } = render(<ProgressiveMarkdownView content={partialDisplay} />);
    const pendingFrag = screen.getByTestId('progressive-pending-fragment');
    expect(pendingFrag.textContent).toContain('$$F = m \\cdot');

    // Closing $$ converts the pending tail cleanly into rendered KaTeX display math
    rerender(<ProgressiveMarkdownView content={'Newton second law is\n$$F = m \\cdot a$$'} />);
    expect(screen.queryByTestId('progressive-pending-fragment')).toBeNull();
    expect(document.querySelector('.math-display')).not.toBeNull();

    const partialInline = 'Here mass is $m';
    const splitInline = splitTrailingIncompleteMath(partialInline);
    expect(splitInline.safePrefix).toBe('Here mass is ');
    expect(splitInline.incompleteTail).toBe('$m');
  });

  it('safely renders incomplete fenced code blocks without treating inner syntax as Markdown or math', () => {
    const partialCode = 'Example:\n```python\ndef force(m, a):\n    # $$not_math\n    return m * a';
    const blocks = parseIncrementalMarkdown(partialCode);
    expect(blocks.some((b) => b.kind === 'code_block' && !b.isComplete)).toBe(true);

    const { rerender } = render(<ProgressiveMarkdownView content={partialCode} />);
    const codeBox = screen.getByTestId('progressive-code-block');
    expect(codeBox.getAttribute('data-complete')).toBe('false');
    expect(codeBox.textContent).toContain('def force(m, a):');

    rerender(<ProgressiveMarkdownView content={`${partialCode}\n\`\`\``} />);
    expect(screen.getByTestId('progressive-code-block').getAttribute('data-complete')).toBe('true');
  });

  it('handles partial and completed Markdown tables safely without malformed columns', () => {
    // Only first pipe line arrived — held cleanly as pending fragment rather than broken table
    const partialHeaderOnly = '| Quantity | SI Unit';
    const { rerender } = render(<ProgressiveMarkdownView content={partialHeaderOnly} />);
    expect(screen.queryByTestId('progressive-table')).toBeNull();
    expect(screen.getByTestId('progressive-pending-fragment').textContent).toContain('Quantity');

    // Header + separator + row 1 complete + partial row 2 held cleanly outside <table>
    const partialTableRow =
      '| Quantity | SI Unit |\n| --- | --- |\n| Force | Newton |\n| Work | Jo';
    rerender(<ProgressiveMarkdownView content={partialTableRow} />);
    const tableWrap = screen.getByTestId('progressive-table');
    expect(tableWrap.querySelectorAll('tbody tr').length).toBe(1);
    expect(screen.getByTestId('progressive-pending-fragment').textContent).toContain('| Work | Jo');

    // Complete table
    rerender(
      <ProgressiveMarkdownView
        content={'| Quantity | SI Unit |\n| --- | --- |\n| Force | Newton |\n| Work | Joule |\n'}
      />
    );
    expect(screen.getByTestId('progressive-table').querySelectorAll('tbody tr').length).toBe(2);
    expect(screen.queryByTestId('progressive-pending-fragment')).toBeNull();
  });

  it('preserves headings, lists, and mixed Telugu-English Unicode text accurately', () => {
    const mixedContent =
      '### గతి నియమాలు (Laws of Motion)\n\n' +
      'న్యూటన్ రెండవ నియమం **Force** మరియు acceleration మధ్య సంబంధాన్ని చూపుతుంది:\n' +
      '- $F$ అంటే బలం (Force)\n' +
      '- $m$ అంటే ద్రవ్యరాశి (Mass)\n';

    render(<ProgressiveMarkdownView content={mixedContent} />);
    const view = screen.getByTestId('progressive-markdown-view');
    expect(view.textContent).toContain('గతి నియమాలు (Laws of Motion)');
    expect(view.textContent).toContain('న్యూటన్ రెండవ నియమం Force మరియు acceleration మధ్య సంబంధాన్ని చూపుతుంది:');
    expect(view.textContent).toContain('బలం (Force)');
    expect(view.textContent).toContain('ద్రవ్యరాశి (Mass)');
  });
});
