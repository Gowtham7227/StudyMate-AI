import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  executeTutorTurn,
  transcribeAudio,
  refreshTokens,
  registerStudent,
  loginStudent,
  logoutStudent,
  fetchWithAuth,
  isTokenExpired,
  getStoredAuth,
  setStoredAuth,
  clearStoredAuth,
  ApiError,
} from '../services/api';

function createMockJwt(expired: boolean, studentId = 'std_test_123'): string {
  const header = btoa(JSON.stringify({ alg: 'HS256', typ: 'JWT' }))
    .replace(/=/g, '')
    .replace(/\+/g, '-')
    .replace(/\//g, '_');
  const now = Math.floor(Date.now() / 1000);
  const exp = expired ? now - 300 : now + 1800;
  const payload = btoa(JSON.stringify({ sub: studentId, exp, jti: 'jti_mock_token' }))
    .replace(/=/g, '')
    .replace(/\+/g, '-')
    .replace(/\//g, '_');
  return `${header}.${payload}.mock_sig`;
}

function createJsonResponse(status: number, data: any): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    json: async () => data,
    text: async () => JSON.stringify(data),
    clone: function () {
      return createJsonResponse(status, data);
    },
    headers: new Headers({ 'content-type': 'application/json' }),
  } as unknown as Response;
}

describe('Authentication Refresh & Concurrency-Safe Rotation', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('1 & 2: expired access token triggers refresh and original API request is retried successfully', async () => {
    const expiredToken = createMockJwt(true);
    const validNewToken = createMockJwt(false);
    setStoredAuth({ token: expiredToken, csrfToken: 'csrf_old' });

    let callCount = 0;
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      callCount++;
      if (url.includes('/tutor/turn')) {
        if (callCount === 1) {
          // First attempt: rejected due to expired access token
          return createJsonResponse(401, { detail: 'Access token has expired.' });
        } else {
          // Retried attempt: verify new token is attached
          expect(options.headers['Authorization']).toBe(`Bearer ${validNewToken}`);
          expect(options.headers['x-csrf-token']).toBe('csrf_new_signed');
          return createJsonResponse(200, {
            session_id: 'sess_1',
            turn_id: 'turn_1',
            workflow: 'DIRECT_TEACHING',
            active_agent: 'teaching_agent',
            response_text: 'Success after token refresh',
          });
        }
      }
      if (url.includes('/auth/refresh')) {
        expect(options.headers['x-csrf-token']).toBe('csrf_old');
        return createJsonResponse(200, {
          access_token: validNewToken,
          token_type: 'bearer',
          csrf_token: 'csrf_new_signed',
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    const result = await executeTutorTurn({ user_message: 'Explain light' });

    expect(result.response_text).toBe('Success after token refresh');
    expect(callCount).toBe(3); // 1. Initial turn (401) -> 2. Refresh (200) -> 3. Retried turn (200)
    expect(getStoredAuth().token).toBe(validNewToken);
    expect(getStoredAuth().csrfToken).toBe('csrf_new_signed');
  });

  it('3: concurrent 401 requests trigger only ONE refresh operation via single-flight promise', async () => {
    const expiredToken = createMockJwt(true);
    const validNewToken = createMockJwt(false);
    setStoredAuth({ token: expiredToken, csrfToken: 'csrf_initial' });

    let refreshCalls = 0;
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/auth/refresh')) {
        refreshCalls++;
        // Small delay to test in-flight concurrency
        await new Promise((r) => setTimeout(r, 20));
        return createJsonResponse(200, {
          access_token: validNewToken,
          token_type: 'bearer',
          csrf_token: 'csrf_rotated',
        });
      }
      if (url.includes('/tutor/turn')) {
        const authHeader = options.headers['Authorization'];
        if (authHeader === `Bearer ${expiredToken}`) {
          return createJsonResponse(401, { detail: 'Access token has expired.' });
        }
        return createJsonResponse(200, {
          session_id: 's1',
          turn_id: 't1',
          workflow: 'DIRECT_TEACHING',
          active_agent: 'teaching_agent',
          response_text: 'Turn resolved',
        });
      }
      if (url.includes('/audio/aud_101/transcribe')) {
        const authHeader = options.headers['Authorization'];
        if (authHeader === `Bearer ${expiredToken}`) {
          return createJsonResponse(401, { detail: 'Access token has expired.' });
        }
        return createJsonResponse(200, {
          audio_id: 'aud_101',
          transcript: 'Transcribed audio text',
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    // Fire two requests simultaneously with expired token
    const [resTurn, resTranscribe] = await Promise.all([
      executeTutorTurn({ user_message: 'Turn request' }),
      transcribeAudio('aud_101'),
    ]);

    expect(resTurn.response_text).toBe('Turn resolved');
    expect(resTranscribe.transcript).toBe('Transcribed audio text');
    // Crucial check: exactly one /auth/refresh call must have happened
    expect(refreshCalls).toBe(1);
    expect(getStoredAuth().token).toBe(validNewToken);
  });

  it('4: refresh failure clears stale credentials and propagates error', async () => {
    const expiredToken = createMockJwt(true);
    setStoredAuth({ token: expiredToken, csrfToken: 'csrf_old' });

    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      if (url.includes('/tutor/turn')) {
        return createJsonResponse(401, { detail: 'Access token has expired.' });
      }
      if (url.includes('/auth/refresh')) {
        return createJsonResponse(401, { detail: 'Invalid refresh token: expired or revoked' });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    await expect(executeTutorTurn({ user_message: 'test' })).rejects.toThrow(ApiError);

    // Stale credentials must be cleared from storage
    expect(getStoredAuth().token).toBeUndefined();
    expect(getStoredAuth().csrfToken).toBeUndefined();
    expect(localStorage.getItem('tutor_access_token')).toBeNull();
    expect(localStorage.getItem('tutor_csrf_token')).toBeNull();
  });

  it('5: refresh endpoint failure is not retried recursively', async () => {
    let refreshCalls = 0;
    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      if (url.includes('/auth/refresh')) {
        refreshCalls++;
        return createJsonResponse(401, { detail: 'Refresh token cookie missing.' });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    await expect(refreshTokens()).rejects.toThrow(ApiError);
    // Never retries recursively
    expect(refreshCalls).toBe(1);
  });

  it('6: CSRF token updates after refresh and attaches to retried requests', async () => {
    const expiredToken = createMockJwt(true);
    const validNewToken = createMockJwt(false);
    setStoredAuth({ token: expiredToken, csrfToken: 'csrf_v1' });

    let turnAttempt = 0;
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/tutor/turn')) {
        turnAttempt++;
        if (turnAttempt === 1) {
          expect(options.headers['x-csrf-token']).toBe('csrf_v1');
          return createJsonResponse(401, { detail: 'Access token has expired.' });
        }
        // Verify retried request has updated CSRF token
        expect(options.headers['x-csrf-token']).toBe('csrf_v2_rotated');
        return createJsonResponse(200, {
          session_id: 's',
          turn_id: 't',
          workflow: 'DIRECT_TEACHING',
          active_agent: 'teaching_agent',
          response_text: 'CSRF updated successfully',
        });
      }
      if (url.includes('/auth/refresh')) {
        return createJsonResponse(200, {
          access_token: validNewToken,
          token_type: 'bearer',
          csrf_token: 'csrf_v2_rotated',
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    await executeTutorTurn({ user_message: 'test csrf' });
    expect(getStoredAuth().csrfToken).toBe('csrf_v2_rotated');
  });

  it('7: non-expired token behavior remains unchanged without invoking refresh', async () => {
    const validToken = createMockJwt(false);
    setStoredAuth({ token: validToken, csrfToken: 'csrf_active' });

    let refreshCalled = false;
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/auth/refresh')) {
        refreshCalled = true;
        return createJsonResponse(200, {});
      }
      if (url.includes('/tutor/turn')) {
        expect(options.headers['Authorization']).toBe(`Bearer ${validToken}`);
        return createJsonResponse(200, {
          session_id: 's',
          turn_id: 't',
          workflow: 'DIRECT_TEACHING',
          active_agent: 'teaching_agent',
          response_text: 'Normal execution',
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    const res = await executeTutorTurn({ user_message: 'normal' });
    expect(res.response_text).toBe('Normal execution');
    expect(refreshCalled).toBe(false);
  });

  it('8: existing registration, login, and logout behavior remains compatible', async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/auth/register')) {
        return createJsonResponse(200, {
          student_id: 'std_reg_1',
          nickname: 'Ananya',
          education_level: 'school',
          grade_or_year: 9,
          group_stream: null,
          preferred_language: 'te-IN',
          access_token: 'tok_reg_abc',
          token_type: 'bearer',
          recovery_code: 'rec_123',
          csrf_token: 'csrf_reg_abc',
        });
      }
      if (url.includes('/auth/login')) {
        return createJsonResponse(200, {
          student_id: 'std_log_1',
          nickname: 'Chaitanya',
          education_level: 'intermediate',
          grade_or_year: 1,
          group_stream: 'MPC',
          access_token: 'tok_log_def',
          token_type: 'bearer',
          recovery_code: 'rec_456',
          recovery_phrase: 'rec_456',
          csrf_token: 'csrf_log_def',
        });
      }
      if (url.includes('/auth/logout')) {
        return createJsonResponse(200, { detail: 'Successfully logged out.' });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    // Test Registration
    const regRes = await registerStudent({
      nickname: 'Ananya',
      education_level: 'school',
      grade_or_year: 9,
      preferred_language: 'te-IN',
    });
    expect(regRes.student_id).toBe('std_reg_1');
    expect(getStoredAuth().token).toBe('tok_reg_abc');
    expect(getStoredAuth().csrfToken).toBe('csrf_reg_abc');

    // Test Login
    const loginRes = await loginStudent({
      student_id: 'std_log_1',
      recovery_code: 'rec_456',
    });
    expect(loginRes.student_id).toBe('std_log_1');
    expect(getStoredAuth().token).toBe('tok_log_def');

    // Test Logout
    const logoutRes = await logoutStudent();
    expect(logoutRes.detail).toBe('Successfully logged out.');
    expect(getStoredAuth().token).toBeUndefined();
    expect(getStoredAuth().csrfToken).toBeUndefined();
  });

  it('unrelated 401 errors (e.g. invalid signature or revoked) are not retried', async () => {
    let callCount = 0;
    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      callCount++;
      if (url.includes('/tutor/turn')) {
        return createJsonResponse(401, { detail: 'Token has been revoked.' });
      }
      if (url.includes('/auth/refresh')) {
        return createJsonResponse(200, {});
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    await expect(executeTutorTurn({ user_message: 'revoked test' })).rejects.toThrow(ApiError);
    // Should NOT have triggered refresh
    expect(callCount).toBe(1);
  });
});
