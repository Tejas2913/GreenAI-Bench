import { Loader2, AlertCircle } from "lucide-react";

export function LoadingState({ message = "Loading experimental data..." }: { message?: string }) {
  return (
    <div className="ga-card-surface flex flex-col items-center justify-center rounded-2xl py-16 text-center">
      <Loader2 className="h-8 w-8 animate-spin text-emerald-400" />
      <p className="mt-3 text-sm font-medium text-slate-300">{message}</p>
    </div>
  );
}

export function ErrorBanner({
  title = "Error",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 p-4 text-sm text-rose-200">
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
        <div className="flex-1">
          <div className="font-semibold text-rose-100">{title}</div>
          <p className="mt-1 whitespace-pre-wrap text-xs leading-relaxed text-rose-200/90">
            {message}
          </p>
          {onRetry && (
            <button
              onClick={onRetry}
              className="mt-3 rounded-lg border border-rose-400/40 bg-rose-500/20 px-3 py-1.5 text-xs font-semibold text-rose-100 hover:bg-rose-500/30"
            >
              Retry
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
