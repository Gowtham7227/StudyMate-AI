import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect } from 'vitest';
import { StructuredContentRenderer } from '../components/StructuredContentRenderer';
import { StructuredContent } from '../services/api';

describe('StructuredContentRenderer Component Tests', () => {
  const sampleContent: StructuredContent = {
    title: "న్యూటన్ చలన నియమాలు (Newton's Laws of Motion)",
    learning_objective: "బలం, ద్రవ్యరాశి, త్వరణం మధ్య సంబంధాన్ని అర్థం చేసుకోవడం",
    blocks: [
      {
        type: 'heading',
        level: 2,
        content: 'కాన్సెప్ట్ వివరణ (Concept Overview)',
      },
      {
        type: 'paragraph',
        content: 'ఒక వస్తువుపై పనిచేసే ఫలిత బలం దాని ద్రవ్యరాశి మరియు త్వరణాల లబ్దానికి సమానం.',
      },
      {
        type: 'formula',
        latex: 'F = m \\cdot a',
        label: 'Eq. 2',
        variables: {
          'F': 'బలం (Force in Newtons)',
          'm': 'ద్రవ్యరాశి (Mass in kg)',
          'a': 'త్వరణం (Acceleration in m/s²)',
        },
      },
      {
        type: 'example',
        title: 'కారు త్వరణం లెక్కించడం',
        problem: 'ఒక $1000\\text{ kg}$ కారుపై $2000\\text{ N}$ బలం పనిచేస్తే త్వరణం ఎంత?',
        steps: [
          'ఇచ్చిన ద్రవ్యరాశి: $m = 1000\\text{ kg}$',
          'ఇచ్చిన బలం: $F = 2000\\text{ N}$',
          'సూత్రం: $a = \\frac{F}{m}$',
          'ప్రతిక్షేపణ: $a = \\frac{2000}{1000} = 2\\text{ m/s}^2$',
        ],
        solution: '2 m/s²',
      },
      {
        type: 'chemical_equation',
        latex: '2\\text{H}_2 + \\text{O}_2 \\rightarrow 2\\text{H}_2\\text{O}',
        explanation: 'హైడ్రోజన్ మరియు ఆక్సిజన్ కలిసి నీటిని ఏర్పరుస్తాయి.',
      },
      {
        type: 'definition',
        term: 'జడత్వం (Inertia)',
        definition: 'తనంతట తానుగా తన నిశ్చల స్థితిని లేదా సరళరేఖ గమన స్థితిని మార్చుకోలేని వస్తువు స్వభావాన్ని జడత్వం అంటారు.',
      },
      {
        type: 'knowledge_check',
        question: 'బలం శూన్యమైతే ($F = 0$) త్వరణం ($a$) ఎంత అవుతుంది?',
        hint: 'F = ma సూత్రాన్ని ఉపయోగించండి.',
        answer: 'త్వరణం కూడా శూన్యం అవుతుంది ($a = 0$).',
      },
    ],
  };

  it('renders title and learning objective', () => {
    render(<StructuredContentRenderer content={sampleContent} />);
    expect(screen.getByText(/న్యూటన్ చలన నియమాలు/)).toBeInTheDocument();
    expect(screen.getByText(/బలం, ద్రవ్యరాశి, త్వరణం మధ్య సంబంధాన్ని/)).toBeInTheDocument();
  });

  it('renders formula block with KaTeX display and variable pills', () => {
    const { container } = render(<StructuredContentRenderer content={sampleContent} />);
    expect(container.querySelector('.edu-formula-card')).toBeInTheDocument();
    expect(screen.getByText(/గుర్తుల వివరణ/)).toBeInTheDocument();
    expect(screen.getByText(/బలం \(Force in Newtons\)/)).toBeInTheDocument();
  });

  it('renders worked example with problem, steps and final answer', () => {
    render(<StructuredContentRenderer content={sampleContent} />);
    expect(screen.getByText(/కారు త్వరణం లెక్కించడం/)).toBeInTheDocument();
    expect(screen.getByText(/సాధన దశలు/)).toBeInTheDocument();
    expect(screen.getByText('2 m/s²')).toBeInTheDocument();
  });

  it('renders definition card', () => {
    render(<StructuredContentRenderer content={sampleContent} />);
    expect(screen.getByText('జడత్వం (Inertia)')).toBeInTheDocument();
    expect(screen.getByText(/వస్తువు స్వభావాన్ని జడత్వం అంటారు/)).toBeInTheDocument();
  });

  it('renders knowledge check and toggles reveal answer', () => {
    render(<StructuredContentRenderer content={sampleContent} />);
    expect(screen.getByText(/స్వీయ పరిశీలన ప్రశ్న/)).toBeInTheDocument();
    const revealBtn = screen.getByRole('button', { name: /సమాధానం చూడండి/ });
    expect(revealBtn).toBeInTheDocument();

    // Click to reveal answer
    fireEvent.click(revealBtn);
    expect(screen.getByText(/త్వరణం కూడా శూన్యం అవుతుంది/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /సమాధానం దాచు/ })).toBeInTheDocument();
  });
});
