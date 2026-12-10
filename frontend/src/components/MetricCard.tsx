import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

type AccentVariant = "fp32" | "fp16" | "int8" | "teal" | "slate";

const ACCENT_STYLES: Record<AccentVariant, string> = {
  fp32: "border-t-blue-500",
  fp16: "border-t-amber-500",
  int8: "border-t-emerald-500",
  teal: "border-t-teal-400",
  slate: "border-t-slate-500",
};

interface MetricCardProps {
  label: string;
  value: string;
  delta: string;
  accent?: AccentVariant;
  icon?: ReactNode;
  className?: string;
}

export function MetricCard({
  label,
  value,
  delta,
  accent = "int8",
  icon,
  className,
}: MetricCardProps) {
  return (
    <div
      className={cn(
        "ga-card-surface rounded-xl border-t-4 p-4 transition-transform duration-150 hover:-translate-y-0.5",
        ACCENT_STYLES[accent],
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {icon && <span className="text-slate-400">{icon}</span>}
      </div>
      <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-white">
        {value}
      </div>
      <div className="mt-1 text-xs text-slate-400">{delta}</div>
    </div>
  );
}
