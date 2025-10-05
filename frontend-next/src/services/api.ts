/**
 * The single place the dashboard knows where the API lives.
 *
 * Every page used to hardcode `http://localhost:8000`, under two different env
 * var names, and the upload call posted to `/analyze` with a field named
 * `audio` — an endpoint that does not exist. Anything deployed anywhere other
 * than a developer's laptop talked to nothing.
 *
 * Configure with NEXT_PUBLIC_API_URL (see .env.example). It is read at build
 * time, so a container image is bound to whichever API it was built for.
 */

const DEFAULT_BASE_URL = 'http://localhost:8000';

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || DEFAULT_BASE_URL
).replace(/\/$/, '');

/** ws:// or wss:// origin matching API_BASE_URL. */
export const WS_BASE_URL = API_BASE_URL.replace(/^http/, 'ws');

export interface ReportSummary {
  call_sid: string;
  name: string | null;
  from_no: string | null;
  timestamp: string | null;
  category: string;
  urgency: string;
  summary: string;
  emotion: string;
  status: string;
  attended_by: string | null;
}

export interface BackgroundEvent {
  label: string;
  confidence: number;
  start_time?: number;
  duration?: number;
}

export interface Segment {
  speaker: string;
  start: number;
  end: number;
  transcript: string;
  emotion: string;
  confidence: number;
}

export interface FullReport extends ReportSummary {
  transcript: string;
  segments: Segment[];
  emotion_confidence: number;
  emotion_probs: Record<string, number>;
  events: BackgroundEvent[];
  details: Record<string, string>;
  warnings: string[];
  media: {
    audio?: string | null;
    waveform?: string | null;
    spectrogram?: string | null;
  };
}

/** Raise with the API's own message rather than a generic one. */
async function assertOk(response: Response, fallback: string): Promise<Response> {
  if (response.ok) return response;

  let detail = fallback;
  try {
    const body = await response.json();
    detail = body?.detail ?? fallback;
  } catch {
    // A non-JSON error body (a proxy 502, say) leaves the fallback in place.
  }
  throw new Error(`${detail} (HTTP ${response.status})`);
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    cache: 'no-store',
    ...init,
  });
  return (await assertOk(response, `Request to ${path} failed`)).json();
}

export const api = {
  health: () => getJson<{ status: string; version: string }>('/health'),

  ready: () =>
    getJson<{ status: string; checks: Record<string, string> }>('/health/ready'),

  listReports: () =>
    getJson<{ reports: ReportSummary[] }>('/api/call-reports').then((r) => r.reports),

  listTriaged: () =>
    getJson<{ reports: ReportSummary[] }>('/api/call-reports/sorted').then((r) => r.reports),

  listUrgent: () =>
    getJson<{ reports: ReportSummary[] }>('/api/call-reports/urgent').then((r) => r.reports),

  listPending: () =>
    getJson<{ reports: ReportSummary[] }>('/api/call-reports/pending').then((r) => r.reports),

  getReport: (callSid: string) =>
    getJson<FullReport>(`/api/call-reports/${encodeURIComponent(callSid)}/full`),

  attend: (callSid: string, attendedBy: string) =>
    getJson<ReportSummary>(
      `/api/call-reports/${encodeURIComponent(callSid)}/attend` +
        `?attended_by=${encodeURIComponent(attendedBy)}`,
      { method: 'POST' },
    ),

  /**
   * Upload a recording and wait for the finished report.
   *
   * The field name must be `file` and the path `/upload-audio`; the pipeline
   * runs before this resolves, so on CPU it can take a few minutes.
   */
  async analyzeAudio(audioFile: File): Promise<FullReport> {
    const formData = new FormData();
    formData.append('file', audioFile);

    const response = await fetch(`${API_BASE_URL}/upload-audio`, {
      method: 'POST',
      body: formData,
    });
    return (await assertOk(response, 'Failed to analyse audio')).json();
  },
};

/** Kept as a named export because pages already import `apiService`. */
export const apiService = api;
