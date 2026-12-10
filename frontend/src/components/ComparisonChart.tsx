import type { ReactNode } from "react";
import { ResponsiveContainer } from "recharts";

interface ChartPanelProps {
  title: string;
  subtitle?: string;
  height?: number;
  children: ReactNode;
}

export function ChartPanel({
  title,
  subtitle,
  height = 300,
  children,
}: ChartPanelProps) {
  return (
    <div className="ga-card-surface rounded-2xl p-5">
      <div className="mb-4">
        <h3 className="text-sm font-semibold text-white">{title}</h3>
        {subtitle && (
          <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>
        )}
      </div>
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer width="100%" height="100%">
          {children as React.ReactElement}
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export const DARK_TOOLTIP_STYLE = {
  backgroundColor: "#0f172a",
  borderColor: "#334155",
  borderRadius: "10px",
  color: "#f8fafc",
  fontSize: "12px",
};

export const AXIS_TICK_STYLE = {
  fill: "#94a3b8",
  fontSize: 11,
};
