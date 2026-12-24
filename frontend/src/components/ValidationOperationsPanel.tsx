import React, { useEffect, useState } from 'react';
import {
  getValidationDashboard,
  StudentAuthContext,
  ValidationCategoryState,
  ValidationDashboardResponse,
} from '../services/api';

interface ValidationOperationsPanelProps {
  auth: StudentAuthContext;
  isAuthenticated: boolean;
  isTeluguUi?: boolean;
  onBackToTutor: () => void;
}

function getStatusPillStyle(state: ValidationCategoryState): React.CSSProperties {
  if (state === 'Verified') {
    return { background: '#dcfce7', color: '#166534', border: '1px solid #86efac' };
  }
  if (state === 'Partially verified') {
    return { background: '#fef9c3', color: '#854d0e', border: '1px solid #fde047' };
  }
  if (state === 'Failed') {
    return { background: '#fee2e2', color: '#991b1b', border: '1px solid #fca5a5' };
  }
  return { background: '#f1f5f9', color: '#334155', border: '1px solid #cbd5e1' };
}

export const ValidationOperationsPanel: React.FC<ValidationOperationsPanelProps> = ({
  auth,
  isAuthenticated,
  isTeluguUi = false,
  onBackToTutor,
}) => {
  const [dashboard, setDashboard] = useState<ValidationDashboardResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = async () => {
    if (!isAuthenticated || !auth.token) {
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await getValidationDashboard(auth);
      setDashboard(data);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to load validation evidence.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (isAuthenticated && auth.token) {
      void loadDashboard();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isAuthenticated, auth.token]);

  return (
    <section
      data-testid="validation-ops-panel"
      aria-label="Validation Execution Operations"
      style={{
        background: '#ffffff',
        border: '1px solid #e2e8f0',
        borderRadius: '14px',
        padding: '1rem',
        display: 'flex',
        flexDirection: 'column',
        gap: '0.9rem',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: '1.1rem', color: '#0f172a' }}>
            {isTeluguUi ? '🧪 విడుదల & ధృవీకరణ కార్యకలాపాలు' : '🧪 Validation & Release Evidence Operations'}
          </h2>
          <p style={{ margin: '0.2rem 0 0', fontSize: '0.82rem', color: '#475569' }}>
            Automated checks remain separate from human educator review, live provider checks, and physical Android QA.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem' }}>
          {isAuthenticated && (
            <button
              type="button"
              data-testid="validation-refresh-btn"
              onClick={() => void loadDashboard()}
              disabled={loading}
              style={{
                minHeight: '40px',
                padding: '0.4rem 0.85rem',
                borderRadius: '8px',
                border: '1px solid #cbd5e1',
                background: '#f8fafc',
                color: '#0f172a',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              {loading ? 'Refreshing...' : 'Refresh Evidence'}
            </button>
          )}
          <button
            type="button"
            data-testid="validation-back-tutor-btn"
            onClick={onBackToTutor}
            style={{
              minHeight: '40px',
              padding: '0.4rem 0.85rem',
              borderRadius: '8px',
              border: 'none',
              background: 'var(--primary)',
              color: '#ffffff',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            {isTeluguUi ? 'గురువు వద్దకు వెళ్ళండి' : 'Back to AI Tutor'}
          </button>
        </div>
      </div>

      {!isAuthenticated ? (
        <div
          role="status"
          style={{
            padding: '0.85rem',
            borderRadius: '10px',
            background: '#fffbeb',
            border: '1px solid #fde68a',
            color: '#92400e',
            fontSize: '0.88rem',
          }}
        >
          Sign in or register an authenticated reviewer/operator session to inspect live validation ledger status. Release status remains <strong>BLOCKED_PENDING_P0_EVIDENCE</strong>.
        </div>
      ) : null}

      {error && (
        <div
          role="alert"
          style={{
            padding: '0.75rem',
            borderRadius: '8px',
            background: '#fef2f2',
            border: '1px solid #fecaca',
            color: '#991b1b',
            fontSize: '0.85rem',
          }}
        >
          {error}
        </div>
      )}

      {dashboard && (
        <>
          <div
            data-testid="validation-release-banner"
            style={{
              padding: '0.75rem 1rem',
              borderRadius: '10px',
              background: dashboard.overall_release_status === 'RELEASE_READY_WITH_VERIFIED_EVIDENCE' ? '#ecfdf5' : '#fef2f2',
              border:
                dashboard.overall_release_status === 'RELEASE_READY_WITH_VERIFIED_EVIDENCE'
                  ? '1px solid #6ee7b7'
                  : '1px solid #fecaca',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: '0.5rem',
            }}
          >
            <strong style={{ color: '#0f172a', fontSize: '0.92rem' }}>
              Release Gate: <span data-testid="validation-overall-status">{dashboard.overall_release_status}</span>
            </strong>
            <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap', fontSize: '0.78rem' }}>
              {Object.entries(dashboard.summary_counts).map(([k, v]) => (
                <span
                  key={k}
                  style={{
                    padding: '0.2rem 0.5rem',
                    borderRadius: '999px',
                    background: '#ffffff',
                    border: '1px solid #cbd5e1',
                    fontWeight: 600,
                  }}
                >
                  {k}: {v}
                </span>
              ))}
            </div>
          </div>

          <div style={{ display: 'grid', gap: '0.55rem' }}>
            {dashboard.evidence_items.map((item) => (
              <div
                key={item.evidence_id}
                data-testid={`evidence-item-${item.evidence_id}`}
                style={{
                  border: '1px solid #e2e8f0',
                  borderRadius: '10px',
                  padding: '0.65rem 0.8rem',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'flex-start',
                  gap: '0.6rem',
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ minWidth: '210px', flex: '1 1 260px' }}>
                  <div style={{ fontSize: '0.86rem', fontWeight: 700, color: '#0f172a' }}>
                    {item.evidence_id} — {item.requirement}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: '#475569', marginTop: '0.2rem' }}>
                    Ref: {item.evidence_reference}
                    {item.reviewer_or_tester ? ` • Verified by/scope: ${item.reviewer_or_tester}` : ''}
                    {item.revalidation_required ? ' • Revalidation required' : ''}
                  </div>
                </div>
                <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
                  {item.blocker_priority !== 'None' && (
                    <span
                      style={{
                        fontSize: '0.74rem',
                        fontWeight: 700,
                        padding: '0.18rem 0.45rem',
                        borderRadius: '6px',
                        background: '#fff1f2',
                        color: '#9f1239',
                      }}
                    >
                      {item.blocker_priority}
                    </span>
                  )}
                  <span
                    style={{
                      fontSize: '0.76rem',
                      fontWeight: 700,
                      padding: '0.22rem 0.55rem',
                      borderRadius: '999px',
                      ...getStatusPillStyle(item.status),
                    }}
                  >
                    {item.status}
                  </span>
                </div>
              </div>
            ))}
          </div>

          {dashboard.release_blockers.length > 0 && (
            <div style={{ borderTop: '1px solid #e2e8f0', paddingTop: '0.75rem' }}>
              <h3 style={{ margin: '0 0 0.45rem', fontSize: '0.92rem', color: '#0f172a' }}>
                Prioritized Release Blockers ({dashboard.release_blockers.length})
              </h3>
              <ul style={{ margin: 0, paddingLeft: '1.1rem', fontSize: '0.82rem', color: '#334155', display: 'grid', gap: '0.3rem' }}>
                {dashboard.release_blockers.map((blk) => (
                  <li key={blk.id}>
                    <strong>[{blk.priority}] {blk.area}:</strong> {blk.description}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </section>
  );
};
