export class ApiError extends Error {
  status: number;
  detail: any;
  constructor(message: string, status?: number, detail?: any);
}
export function isTokenExpired(token: string | null, thresholdSeconds?: number): boolean;
export function refreshSessionTokens(): Promise<{
  accessToken: string;
  refreshToken: string;
  csrfToken: string;
}>;
export function fetchWithAuth(endpoint: string, options?: RequestInit): Promise<Response>;
export function registerStudent(payload: any): Promise<any>;
export function loginStudent(credentials: { studentId: string; recoveryCode: string }): Promise<any>;
export function logoutStudent(): Promise<void>;
export function executeTutorTurn(turnRequest: any): Promise<any>;
export function uploadAudio(
  audioBlob: Blob,
  fileName?: string,
  transcribe?: boolean
): Promise<{ audio_id: string; byte_size: number; mime_type: string; transcript?: string }>;
export function transcribeAudio(audioId: string): Promise<{ audio_id: string; transcript: string; language?: string }>;
export function synthesizeSpeech(
  text: string,
  language?: string
): Promise<{ audio_id: string; audio_url: string; byte_size: number; mime_type: string }>;
export function fetchAuthenticatedAudio(audioUrl: string): Promise<Blob>;
