export const SESSION_KEYS: {
  ACCESS_TOKEN: string;
  REFRESH_TOKEN: string;
  CSRF_TOKEN: string;
  STUDENT_PROFILE: string;
};
export function isSessionStorageAvailable(): boolean;
export function getAuthSession(): Promise<{
  accessToken: string | null;
  refreshToken: string | null;
  csrfToken: string | null;
  studentProfile: any | null;
}>;
export function setAuthSession(session: {
  accessToken?: string | null;
  refreshToken?: string | null;
  csrfToken?: string | null;
  studentProfile?: any | null;
}): Promise<void>;
export function clearAuthSession(): Promise<void>;
export function assertStorageIsolation(): Promise<void>;
