import React from "react";

interface ScoreCardProps {
  label: string;
  value: number | null;
  invertGood?: boolean;
  subtitle: string;
  icon: React.ReactNode;
}

export const ScoreCard: React.FC<ScoreCardProps> = ({
  label,
  value,
  invertGood = false,
  subtitle,
  icon,
}) => {
  const display = value !== null ? Math.round(value) : "--";

  let barColor = "bg-slate-700";
  let textColor = "text-slate-300";
  if (value !== null) {
    const effective = invertGood ? 100 - value : value;
    if (effective >= 70) {
      barColor = "bg-rose-500";
      textColor = "text-rose-400";
    } else if (effective >= 40) {
      barColor = "bg-amber-400";
      textColor = "text-amber-300";
    } else {
      barColor = "bg-emerald-400";
      textColor = "text-emerald-300";
    }
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        <span className="text-slate-400">{icon}</span>
      </div>
      <div className="mt-2 flex items-baseline gap-2">
        <span className={`text-3xl font-bold tabular-nums ${textColor}`}>{display}</span>
        <span className="text-xs text-slate-500">/ 100</span>
      </div>
      <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full transition-all duration-300 ${barColor}`}
          style={{ width: `${value !== null ? Math.min(100, Math.max(0, value)) : 0}%` }}
        />
      </div>
      <p className="mt-2 text-xs text-slate-400">{subtitle}</p>
    </div>
  );
};
