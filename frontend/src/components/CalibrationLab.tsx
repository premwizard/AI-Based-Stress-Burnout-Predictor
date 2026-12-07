import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, MousePointerClick, Timer } from "lucide-react";
import { api } from "../api";

interface CalibrationLabProps {
  activeSessionId: string | null;
  onSessionStarted: () => void;
  onLabelSaved: () => void;
}

const PROMPTS = {
  calibration_relaxed:
    "Take a steady breath and type naturally at your comfortable pace. Accuracy matters more than speed as you transcribe this calm paragraph about building reliable engineering systems.",
  calibration_stress:
    "URGENT DEADLINE SIMULATION: Type rapidly while hitting the pulsing target button before the 45-second timer runs out! Avoid errors or backspace immediately to stay on pace.",
};

function mapBrowserKeyCategory(key: string): string {
  if (key === "Backspace") return "BACKSPACE";
  if (key === "Delete") return "DELETE";
  if (key === " ") return "SPACE";
  if (key === "Enter") return "ENTER";
  if (["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(key)) return "MODIFIER";
  if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Tab", "Escape", "Home", "End"].includes(key)) {
    return "NAVIGATION";
  }
  if (/^F\d+$/.test(key)) return "FUNCTION";
  if (key.length === 1) {
    if (/[a-zA-Z]/.test(key)) return "ALPHA";
    if (/[0-9]/.test(key)) return "DIGIT";
    return "PUNCTUATION";
  }
  return "OTHER";
}

export const CalibrationLab: React.FC<CalibrationLabProps> = ({
  activeSessionId,
  onSessionStarted,
  onLabelSaved,
}) => {
  const [mode, setMode] = useState<"calibration_relaxed" | "calibration_stress">("calibration_relaxed");
  const [typedText, setTypedText] = useState("");
  const [targetHits, setTargetHits] = useState(0);
  const [targetPos, setTargetPos] = useState({ x: 50, y: 50 });
  const [secondsLeft, setSecondsLeft] = useState(0);

  const [stress, setStress] = useState(35);
  const [burnout, setBurnout] = useState(25);
  const [fatigue, setFatigue] = useState(30);
  const [productivity, setProductivity] = useState(75);
  const [notes, setNotes] = useState("");
  const [message, setMessage] = useState<string | null>(null);

  const keyQueueRef = useRef<Array<{ timestamp: number; category: string; dwell_ms?: number }>>([]);
  const moveQueueRef = useRef<Array<{ timestamp: number; x: number; y: number }>>([]);
  const clickQueueRef = useRef<Array<{ timestamp: number; x: number; y: number; button: string; pressed: boolean }>>([]);
  const keyDownTsRef = useRef<Record<string, number>>({});

  useEffect(() => {
    if (secondsLeft <= 0) return;
    const id = window.setInterval(() => {
      setSecondsLeft((s) => Math.max(0, s - 1));
    }, 1000);
    return () => window.clearInterval(id);
  }, [secondsLeft]);

  useEffect(() => {
    if (!activeSessionId) return;
    const flushId = window.setInterval(async () => {
      if (
        keyQueueRef.current.length === 0 &&
        moveQueueRef.current.length === 0 &&
        clickQueueRef.current.length === 0
      ) {
        return;
      }
      const payload = {
        keystrokes: keyQueueRef.current.splice(0, 500),
        mouse_moves: moveQueueRef.current.splice(0, 1000),
        mouse_clicks: clickQueueRef.current.splice(0, 200),
      };
      try {
        await api.sendCalibrationEvents(payload);
      } catch {
        // Ignore transient disconnect while stopping
      }
    }, 1500);
    return () => window.clearInterval(flushId);
  }, [activeSessionId]);

  const handleStartCalibration = async () => {
    setMessage(null);
    setTypedText("");
    setTargetHits(0);
    setSecondsLeft(mode === "calibration_stress" ? 45 : 60);
    await api.startSession({
      user_id: "default",
      task_type: mode,
      enable_audio: true,
      attach_os_hooks: true,
    });
    onSessionStarted();
  };

  const handleSaveLabel = async (e: React.FormEvent) => {
    e.preventDefault();
    setMessage(null);
    if (!activeSessionId) {
      setMessage("Start a calibration or monitoring session first.");
      return;
    }
    try {
      if (
        keyQueueRef.current.length > 0 ||
        moveQueueRef.current.length > 0 ||
        clickQueueRef.current.length > 0
      ) {
        await api.sendCalibrationEvents({
          keystrokes: keyQueueRef.current.splice(0, 500),
          mouse_moves: moveQueueRef.current.splice(0, 1000),
          mouse_clicks: clickQueueRef.current.splice(0, 200),
        });
      }
      await api.submitLabel({
        session_id: activeSessionId,
        user_id: "default",
        task_type: mode,
        stress_level: stress,
        burnout_risk: burnout,
        mental_fatigue: fatigue,
        productivity_score: productivity,
        notes,
      });
      setMessage("Labeled behavioral sample saved to SQLite training dataset.");
      setNotes("");
      onLabelSaved();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "Failed to save label");
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      {/* Interactive Behavioral Task */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-white">Guided Calibration Task</h2>
            <p className="text-xs text-slate-400">
              Collects anonymized timing, jerk, and click dynamics to train your Pure ML model.
            </p>
          </div>
          {secondsLeft > 0 && (
            <div className="flex items-center gap-1.5 rounded-full bg-indigo-500/20 px-3 py-1 text-sm font-semibold text-indigo-300">
              <Timer className="h-4 w-4" />
              {secondsLeft}s
            </div>
          )}
        </div>

        <div className="mt-4 flex gap-2">
          <button
            type="button"
            onClick={() => setMode("calibration_relaxed")}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              mode === "calibration_relaxed"
                ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/50"
                : "bg-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            Relaxed Baseline
          </button>
          <button
            type="button"
            onClick={() => setMode("calibration_stress")}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              mode === "calibration_stress"
                ? "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/50"
                : "bg-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            Timed Stress Simulation
          </button>
          <button
            type="button"
            onClick={handleStartCalibration}
            className="ml-auto rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            Start Calibration Session
          </button>
        </div>

        <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950 p-3 text-sm leading-relaxed text-slate-300">
          {PROMPTS[mode]}
        </div>

        <textarea
          value={typedText}
          onChange={(e) => setTypedText(e.target.value)}
          onKeyDown={(e) => {
            keyDownTsRef.current[e.code] = performance.now();
          }}
          onKeyUp={(e) => {
            const nowSec = Date.now() / 1000;
            const downMs = keyDownTsRef.current[e.code];
            delete keyDownTsRef.current[e.code];
            keyQueueRef.current.push({
              timestamp: nowSec,
              category: mapBrowserKeyCategory(e.key),
              dwell_ms: downMs !== undefined ? Math.max(0, performance.now() - downMs) : undefined,
            });
          }}
          placeholder="Click here and type the prompt above (raw text is never sent to backend—only timing classes)..."
          rows={4}
          className="mt-3 w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        {/* Mouse Trajectory & Target Clicking Arena */}
        <div
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            moveQueueRef.current.push({
              timestamp: Date.now() / 1000,
              x: e.clientX - rect.left,
              y: e.clientY - rect.top,
            });
          }}
          onMouseDown={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            clickQueueRef.current.push({
              timestamp: Date.now() / 1000,
              x: e.clientX - rect.left,
              y: e.clientY - rect.top,
              button: "left",
              pressed: true,
            });
          }}
          className="relative mt-4 h-40 w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-950"
        >
          <div className="pointer-events-none p-2 text-xs text-slate-500">
            Mouse Calibration Arena — Hits: <span className="font-semibold text-slate-200">{targetHits}</span>
          </div>
          <button
            type="button"
            onClick={() => {
              setTargetHits((h) => h + 1);
              setTargetPos({
                x: 15 + Math.random() * 70,
                y: 25 + Math.random() * 55,
              });
            }}
            style={{ left: `${targetPos.x}%`, top: `${targetPos.y}%` }}
            className="absolute -translate-x-1/2 -translate-y-1/2 flex items-center gap-1 rounded-full bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-lg hover:bg-indigo-500"
          >
            <MousePointerClick className="h-3.5 w-3.5" />
            Click
          </button>
        </div>
      </div>

      {/* Ground-Truth Self Report Check-in */}
      <form
        onSubmit={handleSaveLabel}
        className="rounded-xl border border-slate-800 bg-slate-900/70 p-5"
      >
        <h2 className="text-lg font-semibold text-white">Self-Report Ground Truth Label</h2>
        <p className="mt-0.5 text-xs text-slate-400">
          Record how you actually feel right now to label recent behavioral windows for ML training.
        </p>

        <div className="mt-5 space-y-4">
          {[
            { label: "Stress Level", value: stress, setter: setStress, color: "accent-rose-500" },
            { label: "Burnout Risk", value: burnout, setter: setBurnout, color: "accent-orange-500" },
            { label: "Mental Fatigue", value: fatigue, setter: setFatigue, color: "accent-amber-400" },
            { label: "Productivity Score", value: productivity, setter: setProductivity, color: "accent-emerald-400" },
          ].map((item) => (
            <div key={item.label}>
              <div className="flex justify-between text-xs font-medium">
                <span className="text-slate-300">{item.label}</span>
                <span className="tabular-nums text-white">{item.value} / 100</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={item.value}
                onChange={(e) => item.setter(Number(e.target.value))}
                className={`mt-1.5 w-full cursor-pointer ${item.color}`}
              />
            </div>
          ))}
        </div>

        <input
          type="text"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Optional context (e.g., debugging race condition, exam prep)..."
          className="mt-4 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        <button
          type="submit"
          className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500"
        >
          <CheckCircle2 className="h-4 w-4" />
          Save Labeled Training Sample
        </button>

        {message && (
          <div className="mt-3 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200">
            {message}
          </div>
        )}
      </form>
    </div>
  );
};
