import React, { useState } from "react";
import { Cpu, Database, Sparkles } from "lucide-react";
import { api } from "../api";
import type { MlStatusResponse } from "../types";

interface TrainingStudioProps {
  mlStatus: MlStatusResponse | null;
  onRefresh: () => void;
}

export const TrainingStudio: React.FC<TrainingStudioProps> = ({ mlStatus, onRefresh }) => {
  const [useOptuna, setUseOptuna] = useState(false);
  const [nTrials, setNTrials] = useState(10);
  const [bootstrapIfEmpty, setBootstrapIfEmpty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);

  const handleExport = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      const res = await api.exportDataset();
      setFeedback(`Exported ${res.rows_exported} labeled windows to Parquet.`);
      onRefresh();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Export failed");
    } finally {
      setBusy(false);
    }
  };

  const handleTrain = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      const res = await api.trainModels({
        use_optuna: useOptuna,
        n_trials: nTrials,
        bootstrap_if_empty: bootstrapIfEmpty,
      });
      setFeedback(
        `Trained ${res.ml_status.model_version} successfully and hot-reloaded live predictor.`
      );
      onRefresh();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Training failed");
    } finally {
      setBusy(false);
    }
  };

  const report = mlStatus?.report;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex items-center gap-2 text-white">
          <Database className="h-5 w-5 text-indigo-400" />
          <h2 className="text-lg font-semibold">Dataset & Training Controls</h2>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
          <div className="rounded-lg bg-slate-950 p-3">
            <div className="text-slate-400">Stored Windows</div>
            <div className="mt-1 text-xl font-bold text-white">
              {mlStatus?.dataset_stats.total_windows ?? 0}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950 p-3">
            <div className="text-slate-400">Labels Recorded</div>
            <div className="mt-1 text-xl font-bold text-white">
              {mlStatus?.dataset_stats.total_labels ?? 0}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950 p-3">
            <div className="text-slate-400">Labeled Sessions</div>
            <div className="mt-1 text-xl font-bold text-white">
              {mlStatus?.dataset_stats.labeled_sessions ?? 0}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950 p-3">
            <div className="text-slate-400">Parquet Rows</div>
            <div className="mt-1 text-xl font-bold text-white">
              {mlStatus?.parquet_rows ?? 0}
            </div>
          </div>
        </div>

        <div className="mt-4 space-y-3 border-t border-slate-800 pt-4 text-xs">
          <label className="flex items-center justify-between text-slate-300">
            <span>Enable Optuna Hyperparameter Tuning</span>
            <input
              type="checkbox"
              checked={useOptuna}
              onChange={(e) => setUseOptuna(e.target.checked)}
              className="h-4 w-4 accent-indigo-500"
            />
          </label>
          {useOptuna && (
            <label className="flex items-center justify-between text-slate-300">
              <span>Optuna Trials per Target</span>
              <input
                type="number"
                min={2}
                max={50}
                value={nTrials}
                onChange={(e) => setNTrials(Number(e.target.value))}
                className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-right text-white"
              />
            </label>
          )}
          <label className="flex items-center justify-between text-slate-300">
            <span>Demo Bootstrap if &lt;12 real windows</span>
            <input
              type="checkbox"
              checked={bootstrapIfEmpty}
              onChange={(e) => setBootstrapIfEmpty(e.target.checked)}
              className="h-4 w-4 accent-amber-500"
            />
          </label>
        </div>

        <div className="mt-5 flex flex-col gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={handleExport}
            className="rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            Export Labeled Parquet
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={handleTrain}
            className="flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {busy ? "Training LightGBM Models..." : "Train Pure ML Models"}
          </button>
        </div>

        {feedback && (
          <div className="mt-3 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200">
            {feedback}
          </div>
        )}
      </div>

      {/* Model Report & Cross-Validation Metrics */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-white">
            <Cpu className="h-5 w-5 text-emerald-400" />
            <h2 className="text-lg font-semibold">Active Model Evaluation Report</h2>
          </div>
          {report && (
            <span className="rounded-full bg-slate-800 px-3 py-1 text-xs font-mono text-slate-300">
              {report.model_version}
            </span>
          )}
        </div>

        {!report ? (
          <div className="mt-8 rounded-xl border border-dashed border-slate-700 p-8 text-center text-sm text-slate-400">
            No trained Pure ML model loaded yet. Collect at least 12 labeled windows in the{" "}
            <span className="font-semibold text-slate-200">Calibration Lab</span> or enable{" "}
            <span className="font-semibold text-amber-300">Demo Bootstrap</span> to train LightGBM models.
          </div>
        ) : (
          <div className="mt-4 space-y-4">
            <div className="flex flex-wrap gap-3 text-xs text-slate-300">
              <span className="rounded-md bg-slate-950 px-3 py-1.5">
                CV Strategy: <strong>{report.cv_strategy}</strong>
              </span>
              <span className="rounded-md bg-slate-950 px-3 py-1.5">
                Samples: <strong>{report.sample_count}</strong> ({report.session_count} sessions)
              </span>
              <span className="rounded-md bg-slate-950 px-3 py-1.5">
                Features: <strong>{report.feature_count}</strong>
              </span>
              {report.is_demo_bootstrap && (
                <span className="rounded-md bg-amber-500/20 px-3 py-1.5 font-semibold text-amber-300">
                  Demo Bootstrap Dataset
                </span>
              )}
            </div>

            <div className="overflow-hidden rounded-lg border border-slate-800">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-950 text-xs uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5">Target</th>
                    <th className="px-4 py-2.5">MAE</th>
                    <th className="px-4 py-2.5">RMSE</th>
                    <th className="px-4 py-2.5">R² Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 bg-slate-900/40">
                  {report.metrics.map((m) => (
                    <tr key={m.target}>
                      <td className="px-4 py-2.5 font-medium text-white">
                        {m.target.replace("_", " ")}
                      </td>
                      <td className="px-4 py-2.5 tabular-nums text-slate-300">{m.mae.toFixed(2)}</td>
                      <td className="px-4 py-2.5 tabular-nums text-slate-300">{m.rmse.toFixed(2)}</td>
                      <td className="px-4 py-2.5 tabular-nums font-semibold text-emerald-400">
                        {m.r2.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
