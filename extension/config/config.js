/**
 * Extension Environment and Backend Configuration.
 * Separates development and production endpoints.
 * Never hardcodes localhost as production endpoint.
 */

// Pinned verified extension origin matching server allowlist
export const EXTENSION_ORIGIN = 'chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf';

const ENVIRONMENTS = {
  development: {
    API_BASE_URL: 'http://localhost:8000/api/v1',
  },
  production: {
    // Production API endpoint must be provided via build configuration or deployment manifest.
    // Unset by default to prevent accidental localhost fallback in production builds.
    API_BASE_URL: '',
  },
};

let currentEnvironment = 'development';
let customApiBaseUrl = null;

export function setEnvironment(env) {
  if (!ENVIRONMENTS[env]) {
    throw new Error(`Unknown environment: ${env}`);
  }
  currentEnvironment = env;
}

export function getEnvironment() {
  return currentEnvironment;
}

export function setCustomApiBaseUrl(url) {
  customApiBaseUrl = url;
}

export function getApiBaseUrl() {
  let candidateUrl = null;

  if (typeof window !== 'undefined' && window.__AI_TUTOR_API_BASE_URL__) {
    candidateUrl = window.__AI_TUTOR_API_BASE_URL__;
  } else if (customApiBaseUrl) {
    candidateUrl = customApiBaseUrl;
  } else {
    candidateUrl = ENVIRONMENTS[currentEnvironment]?.API_BASE_URL;
  }

  if (currentEnvironment === 'production') {
    if (!candidateUrl) {
      throw new Error(
        'Production API_BASE_URL is not configured. Configure production endpoint before deploying.'
      );
    }
    if (!candidateUrl.startsWith('https://')) {
      throw new Error(
        `Production API_BASE_URL must use HTTPS protocol. Got: ${candidateUrl}`
      );
    }
    if (candidateUrl.includes('localhost') || candidateUrl.includes('127.0.0.1')) {
      throw new Error(
        'Production API_BASE_URL cannot point to localhost or 127.0.0.1.'
      );
    }
    return candidateUrl.replace(/\/+$/, '');
  }

  return (candidateUrl || 'http://localhost:8000/api/v1').replace(/\/+$/, '');
}
