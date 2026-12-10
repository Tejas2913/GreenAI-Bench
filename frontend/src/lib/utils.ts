import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const PRECISION_COLORS: Record<PrecisionFormat, string> = {
  FP32: "#3b82f6",
  FP16: "#f59e0b",
  INT8: "#10b981",
};

export type PrecisionFormat = "FP32" | "FP16" | "INT8";

export function formatApiError(err: unknown): string {
  if (typeof err === "object" && err !== null && "response" in err) {
    const resp = (err as { response?: { data?: { detail?: unknown } } }).response;
    const detail = resp?.data?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) =>
          typeof item === "object" && item !== null && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item)
        )
        .join("; ");
    }
  }
  if (err instanceof Error) return err.message;
  return "Unexpected error communicating with backend API.";
}
