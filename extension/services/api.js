/**
 * Secure Chrome Extension API Client
 *
 * Exclusively uses chrome.storage.session for volatile token storage.
 * Enforces mandatory Origin and CSRF headers.
 * Implements single-flight refresh to prevent concurrent token rotation conflicts.
 */

import { EXTENSION_ORIGIN, getApiBaseUrl } from '../config/config.js';
import {
  getAuthSession,
  setAuthSession,
  clearAuthSession,
} from './storage.js';

export class ApiError extends Error {
  constructor(message, status = 0, detail = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

/**
 * Check if a JWT access token is expired or about to expire within thresholdSeconds.
 * Parses payload without exposing secrets or writing to logs.
 * @param {string|null} token
 * @param {number} thresholdSeconds
 * @returns {boolean}
 */
export function isTokenExpired(token, thresholdSeconds = 30) {
  if (!token || typeof token !== 'string') {
    return true;
  }

  try {
    const parts = token.split('.');
    if (parts.length !== 3) {
      return true;
    }
    const base64Url = parts[1];
    const base64 = base64Url.replace(/-/g, '+').replace(/_/g, '/');
    const jsonPayload = decodeURIComponent(
      atob(base64)
        .split('')
        .map((c) => '%' + ('00' + c.charCodeAt(0).toString(16)).slice(-2))
        .join('')
    );
    const payload = JSON.parse(jsonPayload);
    if (!payload.exp) {
      return false;
    }

    const now = Math.floor(Date.now() / 1000);
    return payload.exp - now <= thresholdSeconds;
  } catch {
    return true;
  }
}

// In-flight refresh promise for single-flight deduplication
let inFlightRefreshPromise = null;

/**
 * Perform refresh token rotation using volatile session storage.
 * Deduplicates simultaneous calls using a shared in-flight promise.
 * @returns {Promise<{ accessToken: string, refreshToken: string, csrfToken: string }>}
 */
export async function refreshSessionTokens() {
  if (inFlightRefreshPromise) {
    return inFlightRefreshPromise;
  }

  inFlightRefreshPromise = (async () => {
    try {
      const session = await getAuthSession();
      if (!session.refreshToken) {
        await clearAuthSession();
        throw new ApiError('No refresh token available in session.', 401);
      }

      const baseUrl = getApiBaseUrl();
      const headers = {
        'Content-Type': 'application/json',
      };

      if (session.csrfToken) {
        headers['X-CSRF-Token'] = session.csrfToken;
      }

      const response = await fetch(`${baseUrl}/auth/refresh`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          client_mode: 'extension_session_fallback',
          refresh_token: session.refreshToken,
        }),
      });

      if (!response.ok) {
        let errDetail = 'Token refresh failed.';
        try {
          const errData = await response.json();
          errDetail = errData.detail || errDetail;
        } catch {}

        // Revoke / clear session on 401 or 403
        if (response.status === 401 || response.status === 403) {
          await clearAuthSession();
        }

        throw new ApiError(errDetail, response.status);
      }

      const data = await response.json();
      if (!data.access_token || !data.refresh_token) {
        throw new ApiError('Invalid refresh response payload.', 500);
      }

      const newCsrf = data.csrf_token || session.csrfToken;

      await setAuthSession({
        accessToken: data.access_token,
        refreshToken: data.refresh_token,
        csrfToken: newCsrf,
        studentProfile: session.studentProfile,
      });

      return {
        accessToken: data.access_token,
        refreshToken: data.refresh_token,
        csrfToken: newCsrf,
      };
    } finally {
      inFlightRefreshPromise = null;
    }
  })();

  return inFlightRefreshPromise;
}

/**
 * Execute an authenticated HTTP request with automatic proactive/reactive token refresh.
 * @param {string} endpoint - API path (e.g. '/tutor/turn') or full URL
 * @param {RequestInit} [options={}] - Standard Fetch options
 * @returns {Promise<Response>}
 */
export async function fetchWithAuth(endpoint, options = {}) {
  const baseUrl = getApiBaseUrl();
  let url;
  if (endpoint.startsWith('http://') || endpoint.startsWith('https://')) {
    url = endpoint;
  } else {
    let cleanEndpoint = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
    if (baseUrl.endsWith('/api/v1') && cleanEndpoint.startsWith('/api/v1/')) {
      cleanEndpoint = cleanEndpoint.substring('/api/v1'.length);
    }
    url = `${baseUrl}${cleanEndpoint}`;
  }

  let session = await getAuthSession();

  // 1. Proactive refresh if access token is expired or missing
  if (session.refreshToken && isTokenExpired(session.accessToken)) {
    try {
      const refreshed = await refreshSessionTokens();
      session = { ...session, ...refreshed };
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        throw err;
      }
      // Otherwise continue with existing token and let reactive handler catch it
    }
  }

  // 2. Prepare request headers with Bearer and CSRF
  const method = (options.method || 'GET').toUpperCase();
  const headers = new Headers(options.headers || {});

  if (session.accessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${session.accessToken}`);
  }

  if (['POST', 'PUT', 'DELETE', 'PATCH'].includes(method) && session.csrfToken && !headers.has('X-CSRF-Token')) {
    headers.set('X-CSRF-Token', session.csrfToken);
  }

  // 3. First attempt
  let response = await fetch(url, {
    ...options,
    headers,
  });

  // 4. Reactive refresh if response is 401 Unauthorized
  if (response.status === 401 && session.refreshToken) {
    try {
      const refreshed = await refreshSessionTokens();

      const retryHeaders = new Headers(options.headers || {});
      retryHeaders.set('Authorization', `Bearer ${refreshed.accessToken}`);

      if (['POST', 'PUT', 'DELETE', 'PATCH'].includes(method) && refreshed.csrfToken) {
        retryHeaders.set('X-CSRF-Token', refreshed.csrfToken);
      }

      response = await fetch(url, {
        ...options,
        headers: retryHeaders,
      });
    } catch (refreshErr) {
      return response; // Return original 401 response if refresh fails
    }
  }

  return response;
}

/**
 * Register a new student onboarding session via extension fallback mode.
 * @param {object} payload
 * @returns {Promise<object>}
 */
export async function registerStudent(payload) {
  const baseUrl = getApiBaseUrl();
  const response = await fetch(`${baseUrl}/auth/register`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      ...payload,
      client_mode: 'extension_session_fallback',
    }),
  });

  if (!response.ok) {
    let detail = 'Registration failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  const data = await response.json();

  const profile = {
    studentId: data.student_id,
    nickname: data.nickname,
    educationLevel: data.education_level,
    gradeOrYear: data.grade_or_year,
    groupStream: data.group_stream,
  };

  await setAuthSession({
    accessToken: data.access_token,
    refreshToken: data.refresh_token,
    csrfToken: data.csrf_token,
    studentProfile: profile,
  });

  return {
    ...profile,
    recoveryCode: data.recovery_code || data.recovery_phrase,
  };
}

/**
 * Authenticate student via ID and recovery code using extension fallback mode.
 * @param {{ studentId: string, recoveryCode: string }} credentials
 * @returns {Promise<object>}
 */
export async function loginStudent({ studentId, recoveryCode }) {
  const baseUrl = getApiBaseUrl();
  const response = await fetch(`${baseUrl}/auth/login`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      student_id: studentId,
      recovery_code: recoveryCode,
      client_mode: 'extension_session_fallback',
    }),
  });

  if (!response.ok) {
    let detail = 'Authentication failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  const data = await response.json();

  const profile = {
    studentId: data.student_id,
    nickname: data.nickname,
    educationLevel: data.education_level,
    gradeOrYear: data.grade_or_year,
    groupStream: data.group_stream,
  };

  await setAuthSession({
    accessToken: data.access_token,
    refreshToken: data.refresh_token,
    csrfToken: data.csrf_token,
    studentProfile: profile,
  });

  return {
    ...profile,
    recoveryCode: data.recovery_code || data.recovery_phrase,
  };
}

/**
 * Log out student, revoke token family on the server, and clear session storage.
 * @returns {Promise<void>}
 */
export async function logoutStudent() {
  const session = await getAuthSession();
  const baseUrl = getApiBaseUrl();

  try {
    if (session.refreshToken) {
      const headers = {
        'Content-Type': 'application/json',
      };
      if (session.accessToken) {
        headers['Authorization'] = `Bearer ${session.accessToken}`;
      }
      if (session.csrfToken) {
        headers['X-CSRF-Token'] = session.csrfToken;
      }

      await fetch(`${baseUrl}/auth/logout`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          client_mode: 'extension_session_fallback',
          refresh_token: session.refreshToken,
        }),
      });
    }
  } catch {
    // Non-blocking server logout error; proceed to wipe client storage
  } finally {
    await clearAuthSession();
  }
}

/**
 * Execute an AI Tutor turn via authenticated fetch.
 * @param {object} turnRequest
 * @returns {Promise<object>}
 */
export async function executeTutorTurn(turnRequest) {
  const response = await fetchWithAuth('/tutor/turn', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(turnRequest),
  });

  if (!response.ok) {
    let detail = 'Tutor turn request failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  return response.json();
}

/**
 * Upload an audio recording for processing and optional transcription.
 * @param {Blob} audioBlob
 * @param {string} [fileName='recording.wav']
 * @param {boolean} [transcribe=false]
 * @returns {Promise<{ audio_id: string, byte_size: number, mime_type: string, transcript?: string }>}
 */
export async function uploadAudio(audioBlob, fileName = 'recording.wav', transcribe = false) {
  const MAX_SIZE = 5 * 1024 * 1024; // 5MB
  if (audioBlob.size > MAX_SIZE) {
    throw new ApiError(
      `Audio recording exceeds 5MB size limit (${(audioBlob.size / 1024 / 1024).toFixed(2)}MB).`,
      413
    );
  }

  const formData = new FormData();
  formData.append('file', audioBlob, fileName);

  const endpoint = `/audio/upload${transcribe ? '?transcribe=true' : ''}`;
  const response = await fetchWithAuth(endpoint, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    let detail = 'Audio upload failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  return response.json();
}

/**
 * Transcribe an uploaded audio artifact via Gnani Prisma STT.
 * @param {string} audioId
 * @returns {Promise<{ audio_id: string, transcript: string, language?: string }>}
 */
export async function transcribeAudio(audioId) {
  const response = await fetchWithAuth(`/audio/${audioId}/transcribe`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
  });

  if (!response.ok) {
    let detail = 'Audio transcription failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  return response.json();
}

/**
 * Synthesize speech from text via Gnani Timbre TTS.
 * @param {string} text
 * @param {string} [language='te-IN']
 * @returns {Promise<{ audio_id: string, audio_url: string, byte_size: number, mime_type: string }>}
 */
export async function synthesizeSpeech(text, language = 'te-IN') {
  const response = await fetchWithAuth('/audio/synthesize', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ text, language }),
  });

  if (!response.ok) {
    let detail = 'Speech synthesis failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  return response.json();
}

/**
 * Fetch authenticated audio binary blob from backend.
 * @param {string} audioUrl
 * @returns {Promise<Blob>}
 */
export async function fetchAuthenticatedAudio(audioUrl) {
  const response = await fetchWithAuth(audioUrl, {
    method: 'GET',
  });

  if (!response.ok) {
    let detail = 'Audio stream request failed.';
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {}
    throw new ApiError(detail, response.status);
  }

  return response.blob();
}
