import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, CheckCircle2, Sparkles } from "lucide-react";
import type {
  ComparePredictResponse,
  DisagreementItem,
  ModelsResponse,
  Precision,
} from "@/types";
import {
  fetchDisagreements,
  predictCompareSample,
  predictCsvCompare,
} from "@/services/api";
import { formatApiError, PRECISION_COLORS } from "@/lib/utils";
import { Header } from "@/components/Header";
import { ErrorBanner } from "@/components/LoadingState";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";
import {
  SampleSelector,
  type SelectedInputPayload,
} from "@/components/SampleSelector";

interface SideBySideProps {
  modelsData: ModelsResponse;
}

const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];

export function SideBySidePrediction({ modelsData }: SideBySideProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [compareResult, setCompareResult] =
    useState<ComparePredictResponse | null>(null);
  const [disagreements, setDisagreements] = useState<DisagreementItem[]>([]);
  const [selectedDisagreementId, setSelectedDisagreementId] = useState<
    number | null
  >(null);

  useEffect(() => {
    fetchDisagreements()
      .then((res) => {
        if (res.available) {
          setDisagreements(res.disagreements);
        }
      })
      .catch(() => {
        /* non-fatal if dataset not present */
      });
  }, []);

  const handleRunCompare = async (payload: SelectedInputPayload) => {
    setLoading(true);
    setError(null);
    try {
      if (payload.mode === "uci" && payload.sampleId != null) {
        const resp = await predictCompareSample({ sample_id: payload.sampleId });
        setCompareResult(resp);
      } else if (payload.mode === "csv" && payload.csvFile) {
        const resp = await predictCsvCompare(
          payload.csvFile,
          payload.scalingMode,
          payload.rowIndex
        );
        setCompareResult(resp);
      }
    } catch (err) {
      setError(formatApiError(err));
      setCompareResult(null);
    } finally {
      setLoading(false);
    }
  };

  const inspectDisagreement = async (sampleId: number) => {
    setSelectedDisagreementId(sampleId);
    setLoading(true);
    setError(null);
    try {
      const resp = await predictCompareSample({ sample_id: sampleId });
      setCompareResult(resp);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const trueLabel =
    compareResult?.input_metadata?.true_label ??
    compareResult?.csv_info?.row_metadata?.activity ??
    compareResult?.csv_info?.row_metadata?.label ??
    null;

  const groupedProbData =
    compareResult != null
      ? modelsData.class_names.map((cls) => ({
          activity: cls,
          FP32: Number(
            (compareResult.results.FP32.probabilities_by_class[cls] * 100).toFixed(2)
          ),
          FP16: Number(
            (compareResult.results.FP16.probabilities_by_class[cls] * 100).toFixed(2)
          ),
          INT8: Number(
            (compareResult.results.INT8.probabilities_by_class[cls] * 100).toFixed(2)
          ),
        }))
      : [];

  return (
    <div className="space-y-6">
      <Header
        title="Side-by-Side Model Prediction"
        subtitle="Pass the exact same pre-extracted 561-feature window (from har_test_samples.npz or custom CSV) through FP32, FP16, and INT8 simultaneously to inspect agreement and quantization drift."
        badges={[
          "Simultaneous Inference",
          "Agreement Highlighting",
          "Probability Drift vs FP32",
        ]}
      />

      <SampleSelector
        onRun={handleRunCompare}
        loading={loading}
        actionLabel="Compare All 3 Models"
        externalSampleId={selectedDisagreementId}
      />

      {disagreements.length > 0 && (
        <div className="ga-card-surface rounded-2xl p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <Sparkles className="h-4 w-4 text-amber-400" />
              <span>
                <strong>Quantization Edge Cases:</strong> {disagreements.length} of 2,947 official test windows show an FP32 vs INT8 prediction flip.
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {disagreements.map((d) => (
                <button
                  key={d.sample_id}
                  type="button"
                  onClick={() => void inspectDisagreement(d.sample_id)}
                  className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-200 hover:bg-amber-500/20"
                  title={`True: ${d.true_label} | FP32: ${d.fp32_label} | INT8: ${d.int8_label}`}
                >
                  Row #{d.sample_id} ({d.fp32_label.slice(0, 4)}≠{d.int8_label.slice(0, 4)})
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {error && <ErrorBanner title="Comparison Inference Failed" message={error} />}

      {compareResult && (
        <div className="space-y-6">
          <div
            className={`rounded-2xl border p-4 ${
              compareResult.all_agree
                ? "border-emerald-500/40 bg-emerald-950/30"
                : "border-rose-500/45 bg-rose-950/30"
            }`}
          >
            <div className="flex items-start gap-3">
              {compareResult.all_agree ? (
                <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
              ) : (
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
              )}
              <div className="text-sm">
                {compareResult.all_agree ? (
                  <div className="font-semibold text-emerald-200">
                    Full Precision Agreement: FP32, FP16, and INT8 all predict{" "}
                    <span className="font-mono text-white">
                      {compareResult.agreed_label}
                    </span>
                    {trueLabel && (
                      <span className="ml-2 text-xs font-normal text-emerald-300">
                        (Ground truth: <strong>{trueLabel}</strong> —{" "}
                        {compareResult.agreed_label === trueLabel
                          ? "CORRECT"
                          : "INCORRECT"}
                        )
                      </span>
                    )}
                  </div>
                ) : (
                  <div className="font-semibold text-rose-200">
                    Quantization Disagreement Detected:{" "}
                    <span className="font-mono text-white">
                      {compareResult.unique_labels.join(" vs ")}
                    </span>
                    {trueLabel && (
                      <span className="ml-2 text-xs font-normal text-rose-300">
                        (Ground truth: <strong>{trueLabel}</strong>)
                      </span>
                    )}
                  </div>
                )}
                <p className="mt-1 text-xs text-slate-300">
                  Max absolute probability drift vs FP32: FP16 ={" "}
                  <code className="text-amber-300">
                    {compareResult.max_prob_diff_fp16.toFixed(6)}
                  </code>{" "}
                  · INT8 ={" "}
                  <code className="text-emerald-300">
                    {compareResult.max_prob_diff_int8.toFixed(6)}
                  </code>
                </p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {PRECISIONS.map((p) => {
              const r = compareResult.results[p];
              const meta = modelsData.models.find((m) => m.precision === p);
              const matchesTruth =
                trueLabel != null &&
                r.predicted_label.toUpperCase() === trueLabel.toUpperCase();

              return (
                <div
                  key={p}
                  className="ga-card-surface rounded-2xl border-t-4 p-5"
                  style={{ borderTopColor: PRECISION_COLORS[p] }}
                >
                  <div className="flex items-center justify-between">
                    <span
                      className="rounded-md px-2.5 py-0.5 font-mono text-xs font-bold text-slate-950"
                      style={{ backgroundColor: PRECISION_COLORS[p] }}
                    >
                      {p}
                    </span>
                    <span className="font-mono text-xs text-slate-400">
                      {meta?.size_kb.toFixed(1)} KB
                    </span>
                  </div>

                  <div className="mt-4 font-mono text-xl font-extrabold text-white">
                    {r.predicted_label}
                  </div>
                  <div className="mt-1 text-sm text-slate-300">
                    Confidence:{" "}
                    <strong className="font-mono text-white">
                      {(r.confidence * 100).toFixed(2)}%
                    </strong>
                  </div>

                  <div className="mt-4 space-y-1 border-t border-slate-800/80 pt-3 font-mono text-xs text-slate-400">
                    <div className="flex justify-between">
                      <span>End-to-End Latency</span>
                      <span className="text-slate-200">
                        {r.end_to_end_ms.toFixed(4)} ms
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Invoke-Only</span>
                      <span className="text-slate-200">
                        {r.invoke_only_ms.toFixed(4)} ms
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Tensor I/O</span>
                      <span className="text-slate-200">
                        {r.input_dtype} → {r.output_dtype}
                      </span>
                    </div>
                  </div>

                  {trueLabel && (
                    <div
                      className={`mt-3 rounded-lg px-2.5 py-1.5 text-xs font-semibold ${
                        matchesTruth
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-rose-500/15 text-rose-300"
                      }`}
                    >
                      {matchesTruth
                        ? `Matches ground truth (${trueLabel})`
                        : `Differs from ground truth (${trueLabel})`}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <ChartPanel
            title="Class Probabilities Across Precision Formats (%)"
            subtitle="Side-by-side comparison of output probability distributions on the identical input vector"
            height={330}
          >
            <BarChart data={groupedProbData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="activity" tick={AXIS_TICK_STYLE} />
              <YAxis domain={[0, 100]} tick={AXIS_TICK_STYLE} unit="%" />
              <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
              <Legend />
              {PRECISIONS.map((p) => (
                <Bar
                  key={p}
                  dataKey={p}
                  fill={PRECISION_COLORS[p]}
                  radius={[5, 5, 0, 0]}
                />
              ))}
            </BarChart>
          </ChartPanel>

          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-sm font-semibold text-white">
              Output Probability Differences Relative to FP32
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-4">Activity Class</th>
                    <th className="py-2 px-4">FP32 Prob</th>
                    <th className="py-2 px-4">FP16 Prob</th>
                    <th className="py-2 px-4">FP16 Δ vs FP32</th>
                    <th className="py-2 px-4">INT8 Prob</th>
                    <th className="py-2 pl-4">INT8 Δ vs FP32</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {modelsData.class_names.map((cls) => {
                    const p32 = compareResult.results.FP32.probabilities_by_class[cls];
                    const p16 = compareResult.results.FP16.probabilities_by_class[cls];
                    const p8 = compareResult.results.INT8.probabilities_by_class[cls];
                    const d16 = compareResult.probability_deltas_vs_fp32.FP16[cls];
                    const d8 = compareResult.probability_deltas_vs_fp32.INT8[cls];
                    return (
                      <tr key={cls}>
                        <td className="py-2 pr-4 font-sans font-medium text-white">
                          {cls}
                        </td>
                        <td className="py-2 px-4">{(p32 * 100).toFixed(2)}%</td>
                        <td className="py-2 px-4">{(p16 * 100).toFixed(2)}%</td>
                        <td className="py-2 px-4 text-amber-300">
                          {d16 >= 0 ? "+" : ""}
                          {(d16 * 100).toFixed(3)} pp
                        </td>
                        <td className="py-2 px-4">{(p8 * 100).toFixed(2)}%</td>
                        <td className="py-2 pl-4 text-emerald-300">
                          {d8 >= 0 ? "+" : ""}
                          {(d8 * 100).toFixed(3)} pp
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
