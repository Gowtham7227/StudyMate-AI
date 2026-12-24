import React from 'react';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { ValidationOperationsPanel } from '../components/ValidationOperationsPanel';
import * as api from '../services/api';

describe('ValidationOperationsPanel (Phase W)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: 360 });
  });

  it('shows blocked notice safely when unauthenticated', () => {
    const backFn = vi.fn();
    render(
      <ValidationOperationsPanel
        auth={{}}
        isAuthenticated={false}
        onBackToTutor={backFn}
      />
    );
    expect(screen.getByTestId('validation-ops-panel')).toBeInTheDocument();
    expect(screen.getByText(/BLOCKED_PENDING_P0_EVIDENCE/i)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('validation-back-tutor-btn'));
    expect(backFn).toHaveBeenCalledTimes(1);
  });

  it('loads unified 10-category evidence dashboard cleanly when authenticated', async () => {
    const spy = vi.spyOn(api, 'getValidationDashboard').mockResolvedValueOnce({
      generated_at_utc: '2026-12-24T17:00:00Z',
      overall_release_status: 'BLOCKED_PENDING_P0_EVIDENCE',
      manual_override_permitted: false,
      ready_for_production_deployment: false,
      causal_claim_prohibited: true,
      summary_counts: {
        Verified: 3,
        'Partially verified': 5,
        Pending: 2,
        Failed: 0,
      },
      evidence_items: [
        {
          evidence_id: 'RC-EVD-01',
          category: 'engineering_ci_validation',
          requirement: 'Engineering & CI Validation',
          status: 'Verified',
          evidence_reference: 'GitHub Actions 6/6',
          verified_at_utc: '2026-12-24T17:00:00Z',
          reviewer_or_tester: 'CI Runner',
          blocker_priority: 'None',
          revalidation_required: false,
        },
        {
          evidence_id: 'RC-EVD-03',
          category: 'educator_approvals',
          requirement: 'Human Educator Approvals',
          status: 'Pending',
          evidence_reference: 'docs/EDUCATOR_VALIDATION_EXECUTION_GUIDE.md',
          verified_at_utc: null,
          reviewer_or_tester: '0/8 signed',
          blocker_priority: 'P0',
          revalidation_required: true,
        },
      ],
      release_blockers: [
        {
          priority: 'P0',
          id: 'BLK-EDUCATOR-REVIEW',
          area: 'Human Educator Pedagogical Sign-Off',
          description: 'Pending signed human educator scores across 8 scenarios.',
        },
      ],
    });

    render(
      <ValidationOperationsPanel
        auth={{ token: 'jwt_tok', csrfToken: 'csrf_tok' }}
        isAuthenticated={true}
        onBackToTutor={vi.fn()}
      />
    );

    await waitFor(() => {
      expect(spy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId('validation-overall-status')).toHaveTextContent(
        'BLOCKED_PENDING_P0_EVIDENCE'
      );
      expect(screen.getByTestId('evidence-item-RC-EVD-01')).toBeInTheDocument();
      expect(screen.getByTestId('evidence-item-RC-EVD-03')).toBeInTheDocument();
      expect(screen.getByText(/BLK-EDUCATOR-REVIEW|Human Educator Pedagogical Sign-Off/i)).toBeInTheDocument();
    });
  });
});
