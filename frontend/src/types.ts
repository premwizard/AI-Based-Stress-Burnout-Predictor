export interface CollectorStatus {
  running: boolean;
  paused: boolean;
  auto_paused_reason: string | null;
  audio_enabled: boolean;
  session_id: string | null;
  buffered_keystrokes: number;
  buffered_mouse_moves: number;
  buffered_clicks: number;
  buffered_audio_frames: number;
}

export interface SessionRecord {
  session_id: string;
  user_id: string;
  started_at: number;
  ended_at: number | null;
  task_type: string;
  is_active: boolean;
}

export interface SystemStatus {
  collector: CollectorStatus;
  os_hooks_attached: boolean;
  active_session: SessionRecord | null;
  model_loaded: boolean;
  model_version: string | null;
}

export interface BehavioralFeatureWindow {
  session_id: string;
  user_id: string;
  window_start: number;
  window_end: number;
  window_duration_s: number;
  keystroke_count: number;
  alpha_count: number;
  estimated_wpm: number;
  wpm_std: number;
  wpm_cv: number;
  dwell_mean_ms: number;
  dwell_std_ms: number;
  dwell_p95_ms: number;
  flight_mean_ms: number;
  flight_std_ms: number;
  flight_cv: number;
  typing_pause_count: number;
  backspace_count: number;
  delete_count: number;
  error_rate: number;
  correction_burst_count: number;
  mouse_move_count: number;
  mouse_distance_px: number;
  mouse_displacement_px: number;
  mouse_tortuosity: number;
  mouse_velocity_mean: number;
  mouse_velocity_std: number;
  mouse_velocity_max: number;
  mouse_accel_mean: number;
  mouse_accel_std: number;
  mouse_jerk_mean: number;
  mouse_jerk_p95: number;
  mouse_normalized_jerk: number;
  click_count: number;
  click_rate_per_sec: number;
  rage_click_events: number;
  max_click_burst: number;
  active_seconds: number;
  idle_seconds: number;
  active_ratio: number;
  longest_idle_streak_s: number;
  modality_switch_count: number;
  audio_sample_count: number;
  typing_audio_rms_mean_db: number;
  typing_audio_rms_max_db: number;
  typing_audio_peak_over_ambient_db: number;
  high_impact_keystroke_ratio: number;
}

export interface FeatureAttribution {
  target: string;
  feature: string;
  raw_value: number;
  shap_impact: number;
}

export interface PredictionResult {
  timestamp: number;
  model_version: string;
  stress_level: number;
  burnout_risk: number;
  mental_fatigue: number;
  productivity_score: number;
  top_drivers: FeatureAttribution[];
}

export interface TelemetryPoint {
  window: BehavioralFeatureWindow;
  prediction: PredictionResult | null;
}

export interface TargetMetrics {
  target: string;
  mae: number;
  rmse: number;
  r2: number;
}

export interface ModelTrainingReport {
  trained_at: number;
  model_version: string;
  sample_count: number;
  session_count: number;
  feature_count: number;
  cv_strategy: string;
  optuna_trials: number;
  is_demo_bootstrap: boolean;
  metrics: TargetMetrics[];
  artifact_path: string;
}

export interface MlStatusResponse {
  model_loaded: boolean;
  model_version: string | null;
  report: ModelTrainingReport | null;
  dataset_stats: {
    total_sessions: number;
    total_windows: number;
    total_labels: number;
    labeled_sessions: number;
  };
  parquet_rows: number;
  dataset_path: string;
}
