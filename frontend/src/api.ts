import type { MlStatusResponse, SystemStatus, TelemetryPoint } from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const body = await resp.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${resp.status})`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getStatus: () => requestJson<SystemStatus>("/api/collector/status"),
  startSession: (payload: {
    user_id: string;
    task_type: string;
    enable_audio: boolean;
    attach_os_hooks: boolean;
  }) =>
    requestJson<{ session: unknown; status: SystemStatus }>("/api/collector/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  stopSession: () =>
    requestJson<{ session: unknown; status: SystemStatus }>("/api/collector/stop", {
      method: "POST",
    }),
  pauseCollector: () =>
    requestJson("/api/collector/pause", { method: "POST" }),
  resumeCollector: () =>
    requestJson("/api/collector/resume", { method: "POST" }),
  getRecentWindows: (limit = 30) =>
    requestJson<{ items: TelemetryPoint[]; count: number }>(`/api/windows/recent?limit=${limit}`),
  sendCalibrationEvents: (payload: {
    keystrokes: Array<{ timestamp: number; category: string; dwell_ms?: number }>;
    mouse_moves: Array<{ timestamp: number; x: number; y: number }>;
    mouse_clicks: Array<{ timestamp: number; x: number; y: number; button: string; pressed: boolean }>;
  }) =>
    requestJson("/api/calibration/events", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  submitLabel: (payload: {
    session_id?: string;
    user_id: string;
    task_type: string;
    stress_level: number;
    burnout_risk: number;
    mental_fatigue: number;
    productivity_score: number;
    notes: string;
  }) =>
    requestJson("/api/labels", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getMlStatus: () => requestJson<MlStatusResponse>("/api/ml/status"),
  exportDataset: () =>
    requestJson<{ rows_exported: number; dataset_path: string }>("/api/ml/export", {
      method: "POST",
    }),
  trainModels: (payload: {
    use_optuna: boolean;
    n_trials: number;
    bootstrap_if_empty: boolean;
  }) =>
    requestJson<{ report: unknown; ml_status: MlStatusResponse }>("/api/ml/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
