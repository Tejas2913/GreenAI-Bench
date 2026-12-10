import { useState } from "react";
import type { ModelsResponse, Precision, SinglePredictResponse } from "@/types";
import { predictCsvSingle, predictSingleSample } from "@/services/api";
import { formatApiError } from "@/lib/utils";
import { Header } from "@/components/Header";
import { ErrorBanner } from "@/components/LoadingState";
import { PredictionResultView } from "@/components/PredictionResult";
import {
  SampleSelector,
  type SelectedInputPayload,
} from "@/components/SampleSelector";

interface LivePredictionProps {
  modelsData: ModelsResponse;
}

const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];

export function LivePrediction({ modelsData }: LivePredictionProps) {
  const [precision, setPrecision] = useState<Precision>("FP32");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SinglePredictResponse | null>(null);

  const selectedModelMeta = modelsData.models.find(
    (m) => m.precision === precision
  );

  const handleRun = async (payload: SelectedInputPayload) => {
    setLoading(true);
    setError(null);
    try {
      if (payload.mode === "uci" && payload.sampleId != null) {
        const resp = await predictSingleSample({
          precision,
          sample_id: payload.sampleId,
        });
        setResult(resp);
      } else if (payload.mode === "csv" && payload.csvFile) {
        const resp = await predictCsvSingle(
          payload.csvFile,
          precision,
          payload.scalingMode,
          payload.rowIndex
        );
        setResult(resp);
      }
    } catch (err) {
      setError(formatApiError(err));
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const trueLabel =
    result?.input_metadata?.true_label ??
    result?.csv_info?.row_metadata?.activity ??
    result?.csv_info?.row_metadata?.label ??
    null;

  return (
    <div className="space-y-6">
      <Header
        title="Live Model Prediction"
        subtitle="Execute real TensorFlow Lite inference in FastAPI on pre-extracted 561-feature UCI HAR windows (har_test_samples.npz) or custom CSVs—not live physical sensor streaming."
        badges={[
          "TFLite Runtime Inference",
          "Quantization-Aware INT8 Handling",
          "No Double-Normalization",
        ]}
      />

      <div className="ga-card-surface rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-white">
              Select Target Precision Model
            </h3>
            {selectedModelMeta && (
              <p className="mt-1 text-xs text-slate-400">
                <code>{selectedModelMeta.filename}</code> ({selectedModelMeta.size_kb.toFixed(1)} KB) ·{" "}
                I/O: <code>{selectedModelMeta.input_dtype}</code> →{" "}
                <code>{selectedModelMeta.output_dtype}</code>
                {selectedModelMeta.precision === "INT8" && (
                  <>
                    {" "}
                    · Input scale{" "}
                    <code>{selectedModelMeta.input_quantization.scale.toFixed(6)}</code>, zp{" "}
                    <code>{selectedModelMeta.input_quantization.zero_point}</code>
                  </>
                )}
              </p>
            )}
          </div>

          <div className="inline-flex rounded-xl border border-slate-700/80 bg-slate-900 p-1">
            {PRECISIONS.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setPrecision(p)}
                className={`rounded-lg px-4 py-2 font-mono text-xs font-bold transition ${
                  precision === p
                    ? "bg-emerald-500 text-slate-950 shadow"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                {p}
              </button>
            ))}
          </div>
        </div>
      </div>

      <SampleSelector
        onRun={handleRun}
        loading={loading}
        actionLabel={`Run ${precision} Inference`}
      />

      {error && <ErrorBanner title="Inference Failed" message={error} />}

      {result && (
        <div className="space-y-5">
          {result.csv_info && (
            <div className="rounded-xl border border-slate-700/70 bg-slate-900/70 px-4 py-2.5 text-xs text-slate-300">
              CSV <strong>{result.csv_info.filename}</strong> · {result.csv_info.num_rows} row(s) ·
              Inspecting row <code>{result.csv_info.selected_row}</code> ·{" "}
              {result.csv_info.applied_standardized_skip
                ? "Standardization skipped (already standardized)"
                : "Standardized via saved normalization_stats.npz"}
            </div>
          )}

          <PredictionResultView
            prediction={result.prediction}
            trueLabel={trueLabel}
            sourceLabel={
              result.input_metadata?.sample_id != null
                ? `UCI HAR Test #${result.input_metadata.sample_id}`
                : result.csv_info?.filename
            }
          />

          {result.batch_summary && result.batch_summary.length > 1 && (
            <div className="ga-card-surface rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-white">
                Batch CSV Predictions ({result.batch_summary.length} rows)
              </h3>
              <div className="mt-3 max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-4">Row</th>
                      <th className="py-2 px-4">Predicted Activity</th>
                      <th className="py-2 pl-4">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                    {result.batch_summary.map((row) => (
                      <tr key={row.row_index}>
                        <td className="py-1.5 pr-4">{row.row_index}</td>
                        <td className="py-1.5 px-4 text-emerald-300">
                          {row.predicted_label}
                        </td>
                        <td className="py-1.5 pl-4">
                          {(row.confidence * 100).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
