import type { ModelMetadata, Precision } from "@/types";
import { cn } from "@/lib/utils";

const BADGE_CLASSES: Record<Precision, string> = {
  FP32: "bg-blue-500/15 text-blue-300 border-blue-500/30",
  FP16: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  INT8: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
};

interface ModelCardProps {
  model: ModelMetadata;
  sizeReductionPct: number;
  accuracyPct: number;
}

export function ModelCard({
  model,
  sizeReductionPct,
  accuracyPct,
}: ModelCardProps) {
  return (
    <div className="ga-card-surface rounded-xl p-4">
      <div className="flex items-center justify-between gap-2">
        <span
          className={cn(
            "inline-flex items-center rounded-md border px-2.5 py-0.5 font-mono text-xs font-bold",
            BADGE_CLASSES[model.precision]
          )}
        >
          {model.precision}
        </span>
        <span className="font-mono text-xs text-slate-400">
          {model.size_kb.toFixed(1)} KB ({sizeReductionPct.toFixed(1)}% cut)
        </span>
      </div>
      <p className="mt-2.5 text-sm text-slate-200">{model.description}</p>
      <div className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-800/80 pt-3 text-xs text-slate-400">
        <div>
          <span className="block text-[11px] text-slate-500">I/O Tensors</span>
          <span className="font-mono text-slate-200">
            {model.input_dtype} → {model.output_dtype}
          </span>
        </div>
        <div>
          <span className="block text-[11px] text-slate-500">Test Accuracy</span>
          <span className="font-mono text-emerald-300">
            {accuracyPct.toFixed(2)}%
          </span>
        </div>
      </div>
    </div>
  );
}
