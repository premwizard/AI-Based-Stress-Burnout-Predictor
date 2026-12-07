import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Brain,
  Flame,
  Mic,
  MicOff,
  Pause,
  Play,
  ShieldCheck,
  Square,
  TrendingUp,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "./api";
import { CalibrationLab } from "./components/CalibrationLab";
import { ScoreCard } from "./components/ScoreCard";
import { TrainingStudio } from "./components/TrainingStudio";
import type { MlStatusResponse, SystemStatus, TelemetryPoint } from "./types";

type ActiveTab = "monitor" | "calibration" | "training";

export const App: React.FC = () => {
  const [tab, setTab] = useState<ActiveTab>("monitor");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [mlStatus, setMlStatus] = useState<MlStatusResponse | null>(null);
  const [history, setHistory] = useState<TelemetryPoint[]>([]);
  const [taskType, setTaskType] = useState("coding");
  const [wsConnected, setWsConnected] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [s, m, recent] = await Promise.all([
        api.getStatus(),
        api.getMlStatus(),
        api.getRecentWindows(30),
      ]);
      setStatus(s);
      setMlStatus(m);
      setHistory(recent.items);
      setErrorMsg(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Backend unreachable");
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    const protocol = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${protocol}://${window.location.host}/ws/telemetry`);

    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.status) {
          setStatus(msg.status);
        }
        if (msg.window) {
          const point: TelemetryPoint = {
            window: msg.window,
            prediction: msg.prediction ?? null,
          };
          setHistory((prev) => [...prev.slice(-39), point]);
        }
      } catch {
        // Ignore malformed frame
      }
    };
    return () => ws.close();
  }, []);

  const latestPoint = history.length > 0 ? history[history.length - 1] : null;
  const latestPred = latestPoint?.prediction ?? null;
  const latestWin = latestPoint?.window ?? null;

  const chartData = useMemo(
    () =>
      history.map((pt, idx) => ({
        label: new Date(pt.window.window_end * 1000).toLocaleTimeString([], {
          minute: "2-digit",
          second: "2-digit",
        }),
        idx,
        wpm: Math.round(pt.window.estimated_wpm),
        errorPct: Number((pt.window.error_rate * 100).toFixed(1)),
        jerk: Math.round(pt.window.mouse_jerk_mean),
        rageClicks: pt.window.rage_click_events,
        activePct: Math.round(pt.window.active_ratio * 100),
        stress: pt.prediction ? Math.round(pt.prediction.stress_level) : null,
        fatigue: pt.prediction ? Math.round(pt.prediction.mental_fatigue) : null,
      })),
    [history]
  );

  const handleStart = async () => {
    setErrorMsg(null);
    try {
      await api.startSession({
        user_id: "default",
        task_type: taskType,
        enable_audio: true,
        attach_os_hooks: true,
      });
      await refreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start session");
    }
  };

  const handleStop = async () => {
    setErrorMsg(null);
    try {
      await api.stopSession();
      await refreshAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to stop session");
    }
  };

  const handleTogglePause = async () => {
    if (!status) return;
    if (status.collector.paused) {
      await api.resumeCollector();
    } else {
      await api.pauseCollector();
    }
    await refreshAll();
  };

  const isRunning = Boolean(status?.active_session);
  const isPaused = Boolean(status?.collector.paused);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/40">
              <Brain className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">
                NeuroPulse Behavioral AI
              </h1>
              <p className="text-xs text-slate-400">
                Privacy-first Pure ML Stress, Burnout & Fatigue Predictor
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${
                wsConnected
                  ? "bg-emerald-500/15 text-emerald-300"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  wsConnected ? "bg-emerald-400" : "bg-slate-500"
                }`}
              />
              {wsConnected ? "Live Stream" : "Offline"}
            </span>

            <span className="flex items-center gap-1.5 rounded-full bg-slate-900 px-2.5 py-1 text-slate-300 ring-1 ring-slate-800">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              Zero Keylogging
            </span>

            <span className="flex items-center gap-1.5 rounded-full bg-slate-900 px-2.5 py-1 text-slate-300 ring-1 ring-slate-800">
              {status?.collector.audio_enabled ? (
                <>
                  <Mic className="h-3.5 w-3.5 text-indigo-400" />
                  Audio Pressure On
                </>
              ) : (
                <>
                  <MicOff className="h-3.5 w-3.5 text-slate-500" />
                  Audio Standby
                </>
              )}
            </span>
          </div>
        </div>

        {/* Navigation & Collector Bar */}
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 border-t border-slate-900 px-6 py-2.5">
          <nav className="flex gap-1">
            {(
              [
                { id: "monitor", label: "Live Monitor" },
                { id: "calibration", label: "Calibration & Labeling Lab" },
                { id: "training", label: "Pure ML Training Studio" },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                  tab === item.id
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            {!isRunning ? (
              <>
                <select
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                >
                  <option value="coding">Coding</option>
                  <option value="writing">Writing / Study</option>
                  <option value="gaming">Gaming</option>
                  <option value="baseline">Baseline</option>
                </select>
                <button
                  type="button"
                  onClick={handleStart}
                  className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  <Play className="h-3.5 w-3.5" />
                  Start Monitoring
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleTogglePause}
                  className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-amber-300 hover:bg-slate-800"
                >
                  <Pause className="h-3.5 w-3.5" />
                  {isPaused ? "Resume" : "Privacy Pause"}
                </button>
                <button
                  type="button"
                  onClick={handleStop}
                  className="flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop Session
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {errorMsg && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}

        {tab === "monitor" && (
          <div className="space-y-6">
            {!status?.model_loaded && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-950/20 px-4 py-3 text-xs text-amber-200">
                <span>
                  No trained Pure ML model is loaded yet. Telemetry features are being captured, and
                  you can train a LightGBM model in <strong>Pure ML Training Studio</strong>.
                </span>
                <button
                  type="button"
                  onClick={() => setTab("training")}
                  className="rounded-lg bg-amber-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-amber-400"
                >
                  Open Training Studio
                </button>
              </div>
            )}

            {/* 4 Core AI Predictions */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <ScoreCard
                label="Stress Level"
                value={latestPred ? latestPred.stress_level : null}
                subtitle={latestPred ? `Model ${latestPred.model_version}` : "Awaiting trained ML model"}
                icon={<Zap className="h-4 w-4 text-rose-400" />}
              />
              <ScoreCard
                label="Burnout Risk"
                value={latestPred ? latestPred.burnout_risk : null}
                subtitle="Chronic load & recovery index"
                icon={<Flame className="h-4 w-4 text-orange-400" />}
              />
              <ScoreCard
                label="Mental Fatigue"
                value={latestPred ? latestPred.mental_fatigue : null}
                subtitle="Dwell/flight drift & pause frequency"
                icon={<Activity className="h-4 w-4 text-amber-400" />}
              />
              <ScoreCard
                label="Productivity Score"
                value={latestPred ? latestPred.productivity_score : null}
                invertGood
                subtitle="Focused flow vs fragmented switching"
                icon={<TrendingUp className="h-4 w-4 text-emerald-400" />}
              />
            </div>

            {/* Real-Time Charts */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h3 className="text-sm font-semibold text-white">
                  Typing Velocity (WPM) & Error Rate (%)
                </h3>
                <div className="mt-3 h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="label" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          fontSize: "12px",
                        }}
                      />
                      <Line type="monotone" dataKey="wpm" name="WPM" stroke="#6366f1" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="errorPct" name="Error %" stroke="#f43f5e" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h3 className="text-sm font-semibold text-white">
                  Mouse Jerkiness & Active Time (%)
                </h3>
                <div className="mt-3 h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="label" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          fontSize: "12px",
                        }}
                      />
                      <Area type="monotone" dataKey="jerk" name="Mouse Jerk" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.18} />
                      <Area type="monotone" dataKey="activePct" name="Active %" stroke="#10b981" fill="#10b981" fillOpacity={0.14} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Live Signals + SHAP Attribution */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
                <h3 className="text-sm font-semibold text-white">Latest Window Telemetry</h3>
                {!latestWin ? (
                  <p className="mt-4 text-xs text-slate-400">
                    Start monitoring or run a calibration task to see live sliding-window metrics.
                  </p>
                ) : (
                  <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-slate-400">Typing Speed</div>
                      <div className="mt-1 font-semibold text-white">
                        {latestWin.estimated_wpm.toFixed(1)} WPM
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-slate-400">WPM Variation</div>
                      <div className="mt-1 font-semibold text-white">
                        ±{latestWin.wpm_std.toFixed(1)}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-slate-400">Error Burst Count</div>
                      <div className="mt-1 font-semibold text-white">
                        {latestWin.correction_burst_count}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-slate-400">Mouse Tortuosity</div>
                      <div className="mt-1 font-semibold text-white">
                        {latestWin.mouse_tortuosity.toFixed(2)}x
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-slate-400">Rage Clicks</div>
                      <div className="mt-1 font-semibold text-rose-400">
                        {latestWin.rage_click_events}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-slate-400">Audio Pressure</div>
                      <div className="mt-1 font-semibold text-white">
                        +{latestWin.typing_audio_peak_over_ambient_db.toFixed(1)} dB
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
                <h3 className="text-sm font-semibold text-white">
                  SHAP Behavioral Drivers (Explainable ML)
                </h3>
                {!latestPred || latestPred.top_drivers.length === 0 ? (
                  <p className="mt-4 text-xs text-slate-400">
                    SHAP feature attributions appear here once a trained model evaluates live windows.
                  </p>
                ) : (
                  <div className="mt-3 space-y-2.5">
                    {latestPred.top_drivers.map((drv, idx) => {
                      const positive = drv.shap_impact >= 0;
                      return (
                        <div
                          key={`${drv.target}-${drv.feature}-${idx}`}
                          className="flex items-center justify-between rounded-lg bg-slate-950 px-3 py-2 text-xs"
                        >
                          <div>
                            <span className="font-mono text-slate-200">{drv.feature}</span>
                            <span className="ml-2 text-slate-500">
                              ({drv.target.replace("_", " ")})
                            </span>
                          </div>
                          <div className="flex items-center gap-3 tabular-nums">
                            <span className="text-slate-400">val: {drv.raw_value.toFixed(2)}</span>
                            <span
                              className={`font-semibold ${
                                positive ? "text-rose-400" : "text-emerald-400"
                              }`}
                            >
                              {positive ? "+" : ""}
                              {drv.shap_impact.toFixed(2)}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {tab === "calibration" && (
          <CalibrationLab
            activeSessionId={status?.active_session?.session_id ?? null}
            onSessionStarted={() => void refreshAll()}
            onLabelSaved={() => void refreshAll()}
          />
        )}

        {tab === "training" && (
          <TrainingStudio mlStatus={mlStatus} onRefresh={() => void refreshAll()} />
        )}
      </main>
    </div>
  );
};

export default App;
