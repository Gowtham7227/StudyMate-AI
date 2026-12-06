/**
 * Secure Extension Storage Service
 *
 * Implements strict volatile storage using chrome.storage.session only.
 * Tokens and CSRF secrets are NEVER written to chrome.storage.local,
 * localStorage, IndexedDB, cookies, or logs.
 */

export const SESSION_KEYS = {
  ACCESS_TOKEN: 'session_access_token',
  REFRESH_TOKEN: 'session_refresh_token',
  CSRF_TOKEN: 'session_csrf_token',
  STUDENT_PROFILE: 'session_student_profile',
};

/**
 * Check if chrome.storage.session is available in the current context.
 * @returns {boolean}
 */
export function isSessionStorageAvailable() {
  return (
    typeof chrome !== 'undefined' &&
    Boolean(chrome.storage) &&
    Boolean(chrome.storage.session)
  );
}

/**
 * Retrieve current auth session from chrome.storage.session.
 * @returns {Promise<{ accessToken: string|null, refreshToken: string|null, csrfToken: string|null, studentProfile: object|null }>}
 */
export async function getAuthSession() {
  if (!isSessionStorageAvailable()) {
    throw new Error('chrome.storage.session is not available in this context.');
  }

  const result = await chrome.storage.session.get([
    SESSION_KEYS.ACCESS_TOKEN,
    SESSION_KEYS.REFRESH_TOKEN,
    SESSION_KEYS.CSRF_TOKEN,
    SESSION_KEYS.STUDENT_PROFILE,
  ]);

  return {
    accessToken: result[SESSION_KEYS.ACCESS_TOKEN] || null,
    refreshToken: result[SESSION_KEYS.REFRESH_TOKEN] || null,
    csrfToken: result[SESSION_KEYS.CSRF_TOKEN] || null,
    studentProfile: result[SESSION_KEYS.STUDENT_PROFILE] || null,
  };
}

/**
 * Save auth session to chrome.storage.session.
 * @param {{ accessToken?: string, refreshToken?: string, csrfToken?: string, studentProfile?: object }} sessionData
 */
export async function setAuthSession({ accessToken, refreshToken, csrfToken, studentProfile } = {}) {
  if (!isSessionStorageAvailable()) {
    throw new Error('chrome.storage.session is not available in this context.');
  }

  const items = {};
  if (accessToken !== undefined) items[SESSION_KEYS.ACCESS_TOKEN] = accessToken;
  if (refreshToken !== undefined) items[SESSION_KEYS.REFRESH_TOKEN] = refreshToken;
  if (csrfToken !== undefined) items[SESSION_KEYS.CSRF_TOKEN] = csrfToken;
  if (studentProfile !== undefined) items[SESSION_KEYS.STUDENT_PROFILE] = studentProfile;

  await chrome.storage.session.set(items);
}

/**
 * Clear all auth session tokens and profile data from chrome.storage.session.
 */
export async function clearAuthSession() {
  if (!isSessionStorageAvailable()) {
    return;
  }

  await chrome.storage.session.remove([
    SESSION_KEYS.ACCESS_TOKEN,
    SESSION_KEYS.REFRESH_TOKEN,
    SESSION_KEYS.CSRF_TOKEN,
    SESSION_KEYS.STUDENT_PROFILE,
  ]);
}

/**
 * Defensive assertion verifying that tokens have NOT leaked into chrome.storage.local
 * or browser localStorage.
 * @returns {Promise<boolean>}
 */
export async function assertStorageIsolation() {
  if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
    const localItems = await chrome.storage.local.get([
      SESSION_KEYS.ACCESS_TOKEN,
      SESSION_KEYS.REFRESH_TOKEN,
      SESSION_KEYS.CSRF_TOKEN,
      'access_token',
      'refresh_token',
      'token',
    ]);
    const hasLeakedKeys = Object.values(localItems).some((v) => Boolean(v));
    if (hasLeakedKeys) {
      throw new Error('Security Violation: Auth tokens detected in chrome.storage.local.');
    }
  }

  if (typeof window !== 'undefined' && window.localStorage) {
    const leakedKeys = [
      SESSION_KEYS.ACCESS_TOKEN,
      SESSION_KEYS.REFRESH_TOKEN,
      SESSION_KEYS.CSRF_TOKEN,
      'access_token',
      'refresh_token',
      'token',
    ];
    for (const key of leakedKeys) {
      if (window.localStorage.getItem(key)) {
        throw new Error(`Security Violation: Auth token detected in window.localStorage (${key}).`);
      }
    }
  }

  return true;
}
