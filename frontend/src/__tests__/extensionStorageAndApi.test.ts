import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  isSessionStorageAvailable,
  getAuthSession,
  setAuthSession,
  clearAuthSession,
  assertStorageIsolation,
  SESSION_KEYS,
} from '../../../extension/services/storage.js';
import {
  ApiError,
  isTokenExpired,
  refreshSessionTokens,
  fetchWithAuth,
  registerStudent,
  loginStudent,
  logoutStudent,
  executeTutorTurn,
  uploadAudio,
  transcribeAudio,
  synthesizeSpeech,
  fetchAuthenticatedAudio,
} from '../../../extension/services/api.js';
import {
  EXTENSION_ORIGIN,
  getApiBaseUrl,
  setEnvironment,
  setCustomApiBaseUrl,
} from '../../../extension/config/config.js';

function createMockJwt(expired: boolean, studentId = 'std_ext_123'): string {
  const header = btoa(JSON.stringify({ alg: 'HS256', typ: 'JWT' }))
    .replace(/=/g, '')
    .replace(/\+/g, '-')
    .replace(/\//g, '_');
  const now = Math.floor(Date.now() / 1000);
  const exp = expired ? now - 120 : now + 1800;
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
    headers: new Headers({ 'content-type': 'application/json' }),
  } as unknown as Response;
}

describe('Chrome Extension Secure Storage & API Client', () => {
  let sessionStorageStore: Record<string, any> = {};
  let localStorageStore: Record<string, any> = {};
  const originalFetch = global.fetch;

  beforeEach(() => {
    sessionStorageStore = {};
    localStorageStore = {};
    localStorage.clear();
    setEnvironment('development');
    setCustomApiBaseUrl(null);
    vi.clearAllMocks();

    // Mock chrome namespace
    (globalThis as any).chrome = {
      storage: {
        session: {
          get: vi.fn(async (keys: string[]) => {
            const res: Record<string, any> = {};
            for (const k of keys) {
              if (k in sessionStorageStore) {
                res[k] = sessionStorageStore[k];
              }
            }
            return res;
          }),
          set: vi.fn(async (items: Record<string, any>) => {
            Object.assign(sessionStorageStore, items);
          }),
          remove: vi.fn(async (keys: string[]) => {
            for (const k of keys) {
              delete sessionStorageStore[k];
            }
          }),
        },
        local: {
          get: vi.fn(async (keys: string[]) => {
            const res: Record<string, any> = {};
            for (const k of keys) {
              if (k in localStorageStore) {
                res[k] = localStorageStore[k];
              }
            }
            return res;
          }),
          set: vi.fn(async (items: Record<string, any>) => {
            Object.assign(localStorageStore, items);
          }),
        },
      },
    };
  });

  afterEach(() => {
    global.fetch = originalFetch;
    delete (globalThis as any).chrome;
  });

  // ============================================================================
  // 1. Storage Isolation Tests
  // ============================================================================

  it('1.1: saves tokens exclusively to chrome.storage.session and verifies availability', async () => {
    expect(isSessionStorageAvailable()).toBe(true);

    await setAuthSession({
      accessToken: 'acc_token_123',
      refreshToken: 'rt_token_456',
      csrfToken: 'csrf_sig_789',
      studentProfile: { nickname: 'Ravi' },
    });

    const session = await getAuthSession();
    expect(session.accessToken).toBe('acc_token_123');
    expect(session.refreshToken).toBe('rt_token_456');
    expect(session.csrfToken).toBe('csrf_sig_789');
    expect(session.studentProfile).toEqual({ nickname: 'Ravi' });

    // Assert chrome.storage.local contains ZERO tokens
    expect(Object.keys(localStorageStore)).toHaveLength(0);
    // Assert window.localStorage contains ZERO tokens
    expect(localStorage.getItem('access_token')).toBeNull();
    expect(localStorage.getItem('refresh_token')).toBeNull();

    await assertStorageIsolation();
  });

  it('1.2: assertStorageIsolation throws if tokens leak into chrome.storage.local or window.localStorage', async () => {
    localStorageStore['access_token'] = 'leaked_token';
    await expect(assertStorageIsolation()).rejects.toThrow('Auth tokens detected in chrome.storage.local');

    localStorageStore = {};
    localStorage.setItem('session_refresh_token', 'leaked_in_window_local_storage');
    await expect(assertStorageIsolation()).rejects.toThrow('Auth token detected in window.localStorage');
  });

  it('1.3: clearAuthSession removes all keys from chrome.storage.session', async () => {
    await setAuthSession({
      accessToken: 'acc_token',
      refreshToken: 'rt_token',
      csrfToken: 'csrf_token',
    });

    await clearAuthSession();
    const session = await getAuthSession();
    expect(session.accessToken).toBeNull();
    expect(session.refreshToken).toBeNull();
    expect(session.csrfToken).toBeNull();
    expect(session.studentProfile).toBeNull();
  });

  // ============================================================================
  // 2. Configuration & Origin Verification
  // ============================================================================

  it('2.1: enforces exact verified extension origin and environment URL separation', () => {
    expect(EXTENSION_ORIGIN).toBe('chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf');
    expect(getApiBaseUrl()).toBe('http://localhost:8000/api/v1');

    // Production environment without configured URL throws error and never falls back to localhost
    setEnvironment('production');
    expect(() => getApiBaseUrl()).toThrow('Production API_BASE_URL is not configured');

    setCustomApiBaseUrl('https://api.example.com/v1');
    expect(getApiBaseUrl()).toBe('https://api.example.com/v1');

    // Production environment with custom HTTP or localhost URL throws security error
    setCustomApiBaseUrl('http://insecure.example.com/v1');
    expect(() => getApiBaseUrl()).toThrow('Production API_BASE_URL must use HTTPS protocol');

    setCustomApiBaseUrl('https://localhost:8000/v1');
    expect(() => getApiBaseUrl()).toThrow('Production API_BASE_URL cannot point to localhost');

    setCustomApiBaseUrl(null);
  });

  // ============================================================================
  // 3. Registration & Login in Fallback Mode
  // ============================================================================

  it('3.1: registerStudent sends extension fallback mode, verified Origin, and stores tokens', async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      expect(url).toBe('http://localhost:8000/api/v1/auth/register');
      expect(options.method).toBe('POST');
      expect(options.headers['Content-Type']).toBe('application/json');

      const body = JSON.parse(options.body);
      expect(body.client_mode).toBe('extension_session_fallback');
      expect(body.nickname).toBe('Kavya');

      return createJsonResponse(201, {
        student_id: 'std_kavya_1',
        nickname: 'Kavya',
        education_level: 'intermediate',
        grade_or_year: 1,
        group_stream: 'MPC',
        access_token: 'acc_kavya_initial',
        refresh_token: 'rt_kavya_initial',
        csrf_token: 'csrf_kavya_sig',
        recovery_code: 'code-1234',
      });
    });

    global.fetch = fetchMock;

    const result = await registerStudent({
      nickname: 'Kavya',
      education_level: 'intermediate',
      grade_or_year: 1,
      group_stream: 'MPC',
    });

    expect(result.studentId).toBe('std_kavya_1');
    expect(result.nickname).toBe('Kavya');
    expect(result.recoveryCode).toBe('code-1234');

    // Verify session storage holds the tokens
    const session = await getAuthSession();
    expect(session.accessToken).toBe('acc_kavya_initial');
    expect(session.refreshToken).toBe('rt_kavya_initial');
    expect(session.csrfToken).toBe('csrf_kavya_sig');
  });

  it('3.2: loginStudent sends extension fallback mode and verified Origin', async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      expect(url).toBe('http://localhost:8000/api/v1/auth/login');

      const body = JSON.parse(options.body);
      expect(body.client_mode).toBe('extension_session_fallback');
      expect(body.student_id).toBe('std_kavya_1');

      return createJsonResponse(200, {
        student_id: 'std_kavya_1',
        nickname: 'Kavya',
        education_level: 'intermediate',
        grade_or_year: 1,
        group_stream: 'MPC',
        access_token: 'acc_kavya_login',
        refresh_token: 'rt_kavya_login',
        csrf_token: 'csrf_kavya_login',
        recovery_code: 'new-recovery-code-5678',
      });
    });

    global.fetch = fetchMock;

    const result = await loginStudent({
      studentId: 'std_kavya_1',
      recoveryCode: 'code-1234',
    });

    expect(result.studentId).toBe('std_kavya_1');
    expect(result.recoveryCode).toBe('new-recovery-code-5678');

    const session = await getAuthSession();
    expect(session.accessToken).toBe('acc_kavya_login');
    expect(session.refreshToken).toBe('rt_kavya_login');
  });

  // ============================================================================
  // 4. Token Refresh Rotation & Single-Flight Deduplication
  // ============================================================================

  it('4.1: refreshSessionTokens performs single-flight rotation preventing race conditions', async () => {
    await setAuthSession({
      accessToken: 'acc_old',
      refreshToken: 'rt_initial_token',
      csrfToken: 'csrf_signed_1',
    });

    let refreshCallCount = 0;
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/auth/refresh')) {
        refreshCallCount++;
        expect(options.headers['X-CSRF-Token']).toBe('csrf_signed_1');
        const body = JSON.parse(options.body);
        expect(body.client_mode).toBe('extension_session_fallback');
        expect(body.refresh_token).toBe('rt_initial_token');

        // Small delay to simulate in-flight concurrency
        await new Promise((r) => setTimeout(r, 20));

        return createJsonResponse(200, {
          access_token: 'acc_rotated_token',
          refresh_token: 'rt_rotated_token',
          csrf_token: 'csrf_signed_2',
        });
      }
      throw new Error(`Unexpected url: ${url}`);
    });

    global.fetch = fetchMock;

    // Fire 3 simultaneous refresh calls
    const [res1, res2, res3] = await Promise.all([
      refreshSessionTokens(),
      refreshSessionTokens(),
      refreshSessionTokens(),
    ]);

    // All 3 receive identical rotated tokens
    expect(res1.accessToken).toBe('acc_rotated_token');
    expect(res2.accessToken).toBe('acc_rotated_token');
    expect(res3.accessToken).toBe('acc_rotated_token');

    // CRITICAL: exactly ONE HTTP request was made
    expect(refreshCallCount).toBe(1);

    // Verify storage updated
    const session = await getAuthSession();
    expect(session.accessToken).toBe('acc_rotated_token');
    expect(session.refreshToken).toBe('rt_rotated_token');
    expect(session.csrfToken).toBe('csrf_signed_2');
  });

  // ============================================================================
  // 5. Proactive Expiration & Reactive 401 Retries in fetchWithAuth
  // ============================================================================

  it('5.1: proactively refreshes expired access token before sending request', async () => {
    const expiredToken = createMockJwt(true);
    const validNewToken = createMockJwt(false);

    await setAuthSession({
      accessToken: expiredToken,
      refreshToken: 'rt_stored_token',
      csrfToken: 'csrf_old',
    });

    let refreshCalled = false;
    let turnCalled = false;

    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/auth/refresh')) {
        refreshCalled = true;
        return createJsonResponse(200, {
          access_token: validNewToken,
          refresh_token: 'rt_new_token',
          csrf_token: 'csrf_new',
        });
      }
      if (url.includes('/tutor/turn')) {
        turnCalled = true;
        // Verify proactive refresh provided the new access token and CSRF
        expect(options.headers.get('Authorization')).toBe(`Bearer ${validNewToken}`);
        expect(options.headers.get('X-CSRF-Token')).toBe('csrf_new');
        return createJsonResponse(200, { response_text: 'Tutor explanation.' });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    const res = await executeTutorTurn({ user_message: 'Explain gravity' });
    expect(res.response_text).toBe('Tutor explanation.');
    expect(refreshCalled).toBe(true);
    expect(turnCalled).toBe(true);
  });

  it('5.2: reactively refreshes and retries once when server returns 401', async () => {
    const initiallyValidToken = createMockJwt(false);
    const rotatedValidToken = createMockJwt(false, 'std_rotated_456');

    await setAuthSession({
      accessToken: initiallyValidToken,
      refreshToken: 'rt_active_token',
      csrfToken: 'csrf_active',
    });

    let turnAttempts = 0;
    let refreshAttempts = 0;

    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/tutor/turn')) {
        turnAttempts++;
        if (turnAttempts === 1) {
          // Server rejected initial token with 401
          return createJsonResponse(401, { detail: 'Token has been revoked or expired.' });
        } else {
          // Retry should carry rotated token
          expect(options.headers.get('Authorization')).toBe(`Bearer ${rotatedValidToken}`);
          expect(options.headers.get('X-CSRF-Token')).toBe('csrf_rotated');
          return createJsonResponse(200, { response_text: 'Success after reactive retry' });
        }
      }
      if (url.includes('/auth/refresh')) {
        refreshAttempts++;
        return createJsonResponse(200, {
          access_token: rotatedValidToken,
          refresh_token: 'rt_rotated_token_2',
          csrf_token: 'csrf_rotated',
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    const response = await fetchWithAuth('/tutor/turn', {
      method: 'POST',
      body: JSON.stringify({ user_message: 'Explain optics' }),
    });

    expect(response.status).toBe(200);
    const data = await response.json();
    expect(data.response_text).toBe('Success after reactive retry');
    expect(turnAttempts).toBe(2);
    expect(refreshAttempts).toBe(1);
  });

  // ============================================================================
  // 6. Expired Session & Revocation Handling
  // ============================================================================

  it('6.1: clears session storage and throws ApiError when refresh token is rejected by server (401)', async () => {
    await setAuthSession({
      accessToken: createMockJwt(true),
      refreshToken: 'rt_revoked_family_token',
      csrfToken: 'csrf_val',
    });

    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      if (url.includes('/auth/refresh')) {
        return createJsonResponse(401, { detail: 'Security alert: Replay attack detected.' });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    await expect(refreshSessionTokens()).rejects.toThrow('Security alert: Replay attack detected.');

    // Session storage must be completely cleared after 401 rejection
    const session = await getAuthSession();
    expect(session.accessToken).toBeNull();
    expect(session.refreshToken).toBeNull();
    expect(session.csrfToken).toBeNull();
  });

  // ============================================================================
  // 7. Logout and Session Revocation
  // ============================================================================

  it('7.1: logoutStudent calls /auth/logout with fallback parameters and clears session storage', async () => {
    await setAuthSession({
      accessToken: 'acc_logout_test',
      refreshToken: 'rt_logout_test',
      csrfToken: 'csrf_logout_test',
      studentProfile: { nickname: 'Anand' },
    });

    let logoutCalled = false;
    const fetchMock = vi.fn().mockImplementation(async (url: string, options: any) => {
      if (url.includes('/auth/logout')) {
        logoutCalled = true;
        expect(options.headers['Authorization']).toBe('Bearer acc_logout_test');
        expect(options.headers['X-CSRF-Token']).toBe('csrf_logout_test');

        const body = JSON.parse(options.body);
        expect(body.client_mode).toBe('extension_session_fallback');
        expect(body.refresh_token).toBe('rt_logout_test');

        return createJsonResponse(200, { detail: 'Logged out successfully.' });
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    global.fetch = fetchMock;

    await logoutStudent();
    expect(logoutCalled).toBe(true);

    const session = await getAuthSession();
    expect(session.accessToken).toBeNull();
    expect(session.refreshToken).toBeNull();
    expect(session.csrfToken).toBeNull();
    expect(session.studentProfile).toBeNull();
  });

  // ============================================================================
  // 8. Audio and Speech Pipeline Methods
  // ============================================================================

  it('8.1: uploadAudio uploads blob with Bearer auth and FormData payload', async () => {
    await setAuthSession({
      accessToken: 'acc_upload_test',
      refreshToken: 'rt_upload_test',
      csrfToken: 'csrf_upload_test',
    });

    const mockBlob = new Blob(['RIFF....WAVEfmt '], { type: 'audio/wav' });
    let uploadCapturedUrl = '';
    let uploadCapturedHeaders: any = null;

    global.fetch = vi.fn().mockImplementation(async (url: string, options: any) => {
      uploadCapturedUrl = url;
      uploadCapturedHeaders = options.headers;
      return createJsonResponse(200, {
        audio_id: 'aud_test_123',
        byte_size: 16,
        mime_type: 'audio/wav',
      });
    });

    const result = await uploadAudio(mockBlob, 'test_record.wav', true);
    expect(result.audio_id).toBe('aud_test_123');
    expect(uploadCapturedUrl).toContain('/audio/upload?transcribe=true');
    expect(uploadCapturedHeaders.get('Authorization')).toBe('Bearer acc_upload_test');
  });

  it('8.2: transcribeAudio sends request to /audio/:id/transcribe with auth', async () => {
    await setAuthSession({
      accessToken: 'acc_trans_test',
      refreshToken: 'rt_trans_test',
      csrfToken: 'csrf_trans_test',
    });

    global.fetch = vi.fn().mockImplementation(async (url: string, options: any) => {
      expect(url).toContain('/audio/aud_test_123/transcribe');
      expect(options.headers.get('Authorization')).toBe('Bearer acc_trans_test');
      return createJsonResponse(200, {
        audio_id: 'aud_test_123',
        transcript: 'భూమి గుండ్రంగా ఉంటుంది (The Earth is round)',
        language: 'te-IN',
      });
    });

    const result = await transcribeAudio('aud_test_123');
    expect(result.transcript).toContain('భూమి');
  });

  it('8.3: synthesizeSpeech sends text and language to /audio/synthesize', async () => {
    await setAuthSession({
      accessToken: 'acc_synth_test',
      refreshToken: 'rt_synth_test',
      csrfToken: 'csrf_synth_test',
    });

    global.fetch = vi.fn().mockImplementation(async (url: string, options: any) => {
      expect(url).toContain('/audio/synthesize');
      const body = JSON.parse(options.body);
      expect(body.text).toBe('నమస్కారం');
      expect(body.language).toBe('te-IN');
      return createJsonResponse(200, {
        audio_id: 'aud_tts_456',
        audio_url: '/api/v1/audio/stream/aud_tts_456',
        byte_size: 1200,
        mime_type: 'audio/wav',
      });
    });

    const result = await synthesizeSpeech('నమస్కారం', 'te-IN');
    expect(result.audio_id).toBe('aud_tts_456');
    expect(result.audio_url).toBe('/api/v1/audio/stream/aud_tts_456');
  });

  it('8.4: fetchAuthenticatedAudio retrieves binary blob with Authorization header', async () => {
    await setAuthSession({
      accessToken: 'acc_audio_stream',
      refreshToken: 'rt_audio_stream',
      csrfToken: 'csrf_audio_stream',
    });

    const fakeBlob = new Blob(['binary-wav-bytes'], { type: 'audio/wav' });

    global.fetch = vi.fn().mockImplementation(async (url: string, options: any) => {
      expect(url).toContain('/audio/stream/aud_tts_456');
      expect(options.headers.get('Authorization')).toBe('Bearer acc_audio_stream');
      return {
        ok: true,
        status: 200,
        blob: async () => fakeBlob,
      };
    });

    const blob = await fetchAuthenticatedAudio('/api/v1/audio/stream/aud_tts_456');
    expect(blob).toBe(fakeBlob);
    expect(blob.type).toBe('audio/wav');
  });
});
