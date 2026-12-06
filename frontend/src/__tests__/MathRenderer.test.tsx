import React from 'react';
import { render, screen } from '@testing-library/react';
import { describe, it, expect } from 'vitest';
import { InlineMath, DisplayMath, MathRenderer } from '../components/MathRenderer';

describe('MathRenderer KaTeX Integration Tests', () => {
  it('renders inline math expressions with KaTeX classes', () => {
    const { container } = render(<InlineMath latex="F = ma" />);
    expect(container.querySelector('.katex')).toBeInTheDocument();
    expect(container.querySelector('.math-inline')).toBeInTheDocument();
  });

  it('renders display equations inside a scrollable container', () => {
    const { container } = render(<DisplayMath latex="E = mc^2" label="Eq. 1" />);
    const scrollWrapper = container.querySelector('.math-scroll-wrapper');
    expect(scrollWrapper).toBeInTheDocument();
    expect(scrollWrapper).toHaveAttribute('tabIndex', '0');
    expect(container.querySelector('.katex-display')).toBeInTheDocument();
    expect(screen.getByText('(Eq. 1)')).toBeInTheDocument();
  });

  it('renders fractions and square roots properly', () => {
    const { container } = render(<DisplayMath latex="\frac{1}{2}mv^2 + \sqrt{x}" />);
    expect(container.querySelector('.katex')).toBeInTheDocument();
    // KaTeX creates frac-line or vlist for fractions
    expect(container.innerHTML).toContain('katex');
  });

  it('renders subscripts and superscripts', () => {
    const { container } = render(<InlineMath latex="x_1^2 + x_2^2" />);
    expect(container.querySelector('.katex')).toBeInTheDocument();
  });

  it('renders chemical equations with reaction arrows and elements', () => {
    const { container } = render(<DisplayMath latex="2\text{H}_2 + \text{O}_2 \rightarrow 2\text{H}_2\text{O}" />);
    expect(container.querySelector('.katex')).toBeInTheDocument();
    expect(container.innerHTML).toContain('katex');
  });

  it('handles malformed LaTeX gracefully without crashing', () => {
    const { container } = render(<DisplayMath latex="\frac{unclosed" />);
    expect(container).toBeInTheDocument();
    // KaTeX with throwOnError: false renders either KaTeX error span or fallback
    expect(container.innerHTML.length).toBeGreaterThan(0);
  });

  it('parses mixed text with inline and display math', () => {
    const mixedContent = (
      "న్యూటన్ రెండవ నియమం:\n" +
      "$$F = ma$$\n" +
      "ఇక్కడ $m$ ద్రవ్యరాశి మరియు $a$ త్వరణం."
    );
    const { container } = render(<MathRenderer content={mixedContent} />);
    expect(screen.getByText(/న్యూటన్ రెండవ నియమం/)).toBeInTheDocument();
    expect(container.querySelector('.math-scroll-wrapper')).toBeInTheDocument();
    expect(container.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(1);
  });
});
