import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Radio } from "lucide-react";
import type { Precision, StreamingInferenceResponse } from "@/types";
import { PRECISION_COLORS } from "@/lib/utils";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";

interface StreamingInferenceProps {
  streaming: StreamingInferenceResponse;
}

const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];

export function StreamingInference({ streaming }: StreamingInferenceProps) {
  const [transitionsOnly, setTransitionsOnly] = useState(false);

  const barSummaryData = streaming.summary.map((row) => ({
    model: row.model,
    mean: Number(row.mean_ms.toFixed(4)),
    median: Number(row.median_ms.toFixed(4)),
    p95: Number(row.p95_ms.toFixed(4)),
    max: Number(row.max_ms.toFixed(4)),
  }));

  const displayedSequence = transitionsOnly
    ? streaming.sequence_preview.filter((row) => row.is_transition)
    : streaming.sequence_preview;
  const finalAccPoint =
    streaming.running_accuracy_trace[streaming.running_accuracy_trace.length - 1];

  return (
    <div className="space-y-6">
      <Header
        title="Streaming Inference Simulation"
        subtitle={`Sequential batch-1 replay of ${streaming.windows_per_pass.toLocaleString()} normalized UCI HAR test windows across ${streaming.passes} rotating passes—evaluating running accuracy, activity transitions, and timing stability.`}
        badges={[
          "Software Simulation Only",
          `${streaming.passes} Passes × ${streaming.windows_per_pass.toLocaleString()} Windows`,
          `Window Period: ${streaming.window_period_ms} ms`,
        ]}
      />

      <div className="rounded-2xl border border-amber-500/40 bg-amber-950/30 p-4 text-xs leading-relaxed text-amber-100">
        <div className="flex items-start gap-3">
          <Radio className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <strong>Software-Based Streaming Simulation:</strong> {streaming.simulation_type}{" "}
            Timings exclude accelerometer/gyroscope sampling and the 561-feature extraction pipeline, and host CPU OS jitter spikes do not transfer directly to microcontrollers.
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {streaming.summary.map((s) => {
          const accent = s.model.toLowerCase() as "fp32" | "fp16" | "int8";
          return (
            <MetricCard
              key={s.model}
              label={`${s.model} Streaming Throughput`}
              value={`${Math.round(s.windows_per_second).toLocaleString()} win/s`}
              delta={`Med: ${s.median_ms.toFixed(4)} ms · P95: ${s.p95_ms.toFixed(4)} ms (${s.p95_to_median_ratio.toFixed(2)}x) · Over ${streaming.window_period_ms} ms: ${s.windows_over_period}`}
              accent={accent}
            />
          );
        })}
        {streaming.transition_summary && (
          <MetricCard
            label="Activity Transitions"
            value={`${streaming.transition_summary.actual_activity_transitions}`}
            delta={`Actual transitions (FP32: ${streaming.transition_summary.predicted_transitions.FP32}, INT8: ${streaming.transition_summary.predicted_transitions.INT8})`}
            accent="teal"
          />
        )}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ChartPanel
          title="Streaming Latency Distribution Summary (ms)"
          subtitle="Mean, median, and 95th-percentile sequential window latencies"
        >
          <BarChart data={barSummaryData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
            <YAxis tick={AXIS_TICK_STYLE} unit=" ms" />
            <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
            <Legend />
            <Bar dataKey="median" name="Median (ms)" fill="#10b981" radius={[5, 5, 0, 0]} />
            <Bar dataKey="mean" name="Mean (ms)" fill="#3b82f6" radius={[5, 5, 0, 0]} />
            <Bar dataKey="p95" name="P95 (ms)" fill="#f59e0b" radius={[5, 5, 0, 0]} />
          </BarChart>
        </ChartPanel>

        <ChartPanel
          title="Pass-1 Sequential Window Latency Trace (ms)"
          subtitle={`Every 10th window across the ${streaming.windows_per_pass.toLocaleString()}-window official test stream`}
        >
          <LineChart data={streaming.pass1_sampled_trace}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="window" tick={AXIS_TICK_STYLE} />
            <YAxis tick={AXIS_TICK_STYLE} unit=" ms" />
            <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
            <Legend />
            {PRECISIONS.map((p) => (
              <Line
                key={p}
                type="monotone"
                dataKey={p}
                stroke={PRECISION_COLORS[p]}
                strokeWidth={1.6}
                dot={false}
              />
            ))}
          </LineChart>
        </ChartPanel>
      </div>

      {streaming.running_accuracy_trace.length > 0 && (
        <ChartPanel
          title="Cumulative Running Accuracy Across Sequential Stream (%)"
          subtitle={`Running classification accuracy across all ${streaming.windows_per_pass.toLocaleString()} sequential official test windows${finalAccPoint ? ` (converging to FP32 ${finalAccPoint.FP32.toFixed(2)}%, FP16 ${finalAccPoint.FP16.toFixed(2)}%, INT8 ${finalAccPoint.INT8.toFixed(2)}%)` : ""}`}
          height={290}
        >
          <LineChart data={streaming.running_accuracy_trace}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="window" tick={AXIS_TICK_STYLE} />
            <YAxis domain={[80, 100]} tick={AXIS_TICK_STYLE} unit="%" />
            <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
            <Legend />
            {PRECISIONS.map((p) => (
              <Line
                key={p}
                type="monotone"
                dataKey={p}
                stroke={PRECISION_COLORS[p]}
                strokeWidth={2}
                dot={false}
              />
            ))}
          </LineChart>
        </ChartPanel>
      )}

      {streaming.transitions.length > 0 && (
        <div className="ga-card-surface rounded-2xl p-5">
          <h3 className="text-base font-semibold text-white">
            Sequential Activity Transition Log (First {streaming.transitions.length} Ground-Truth Transitions)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Official test stream windows where the true human activity transitions from one class to another, paired with sequential model predictions and Pass-1 latency.
          </p>
          <div className="mt-3 max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-[#10161e]">
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Window</th>
                  <th className="py-2 px-3">Transition (Actual)</th>
                  <th className="py-2 px-3">FP32 Pred</th>
                  <th className="py-2 px-3">FP16 Pred</th>
                  <th className="py-2 px-3">INT8 Pred</th>
                  <th className="py-2 px-3">FP32 (ms)</th>
                  <th className="py-2 pl-3">INT8 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                {streaming.transitions.map((t) => (
                  <tr key={t.window} className="hover:bg-slate-800/35">
                    <td className="py-1.5 pr-3 text-slate-400">#{t.window}</td>
                    <td className="py-1.5 px-3 font-sans">
                      <span className="text-slate-400">{t.from_activity}</span> →{" "}
                      <strong className="text-white">{t.to_activity}</strong>
                    </td>
                    <td
                      className={`py-1.5 px-3 ${
                        t.fp32_pred === t.to_activity ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {t.fp32_pred}
                    </td>
                    <td
                      className={`py-1.5 px-3 ${
                        t.fp16_pred === t.to_activity ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {t.fp16_pred}
                    </td>
                    <td
                      className={`py-1.5 px-3 ${
                        t.int8_pred === t.to_activity ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {t.int8_pred}
                    </td>
                    <td className="py-1.5 px-3">{t.fp32_ms?.toFixed(4) ?? "—"}</td>
                    <td className="py-1.5 pl-3">{t.int8_ms?.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {streaming.sequence_preview.length > 0 && (
        <div className="ga-card-surface rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-white">
                Sequential Window Replay (Windows 0–{streaming.sequence_preview.length - 1})
              </h3>
              <p className="text-xs text-slate-400">
                Sequential predictions, actual labels, cumulative running accuracy, and Pass-1 latency
              </p>
            </div>
            <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300">
              <input
                type="checkbox"
                checked={transitionsOnly}
                onChange={(e) => setTransitionsOnly(e.target.checked)}
                className="accent-emerald-500"
              />
              Show activity transitions only
            </label>
          </div>
          <div className="mt-3 max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-[#10161e]">
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Window</th>
                  <th className="py-2 px-3">Actual</th>
                  <th className="py-2 px-3">FP32</th>
                  <th className="py-2 px-3">INT8</th>
                  <th className="py-2 px-3">FP32 Run Acc</th>
                  <th className="py-2 px-3">INT8 Run Acc</th>
                  <th className="py-2 pl-3">INT8 Latency (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                {displayedSequence.map((row) => (
                  <tr
                    key={row.window}
                    className={
                      row.is_transition ? "bg-teal-500/10" : "hover:bg-slate-800/35"
                    }
                  >
                    <td className="py-1.5 pr-3">
                      #{row.window}
                      {row.is_transition && (
                        <span className="ml-1.5 rounded bg-teal-500/20 px-1.5 py-0.5 font-sans text-[10px] font-semibold text-teal-300">
                          TRANSITION
                        </span>
                      )}
                    </td>
                    <td className="py-1.5 px-3 text-white">{row.actual}</td>
                    <td
                      className={`py-1.5 px-3 ${
                        row.FP32 === row.actual ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {row.FP32}
                    </td>
                    <td
                      className={`py-1.5 px-3 ${
                        row.INT8 === row.actual ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {row.INT8}
                    </td>
                    <td className="py-1.5 px-3">{row.FP32_running_acc.toFixed(2)}%</td>
                    <td className="py-1.5 px-3">{row.INT8_running_acc.toFixed(2)}%</td>
                    <td className="py-1.5 pl-3">{row.INT8_ms?.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="ga-card-surface rounded-2xl p-5">
        <h3 className="text-base font-semibold text-white">
          Streaming Summary Table (`streaming_summary.csv`)
        </h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 px-3">Mean (ms)</th>
                <th className="py-2 px-3">Median (ms)</th>
                <th className="py-2 px-3">P95 (ms)</th>
                <th className="py-2 px-3">Max (ms)</th>
                <th className="py-2 px-3">Throughput (win/s)</th>
                <th className="py-2 px-3">Over {streaming.window_period_ms} ms</th>
                <th className="py-2 pl-3">Diff vs Batch Eval</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {streaming.summary.map((row) => (
                <tr key={row.model} className="hover:bg-slate-800/35">
                  <td className="py-2 pr-3 font-bold text-white">{row.model}</td>
                  <td className="py-2 px-3">{row.mean_ms.toFixed(4)}</td>
                  <td className="py-2 px-3">{row.median_ms.toFixed(4)}</td>
                  <td className="py-2 px-3">{row.p95_ms.toFixed(4)}</td>
                  <td className="py-2 px-3 text-amber-300">{row.max_ms.toFixed(4)}</td>
                  <td className="py-2 px-3 text-emerald-300">
                    {Math.round(row.windows_per_second).toLocaleString()}
                  </td>
                  <td className="py-2 px-3">{row.windows_over_period}</td>
                  <td className="py-2 pl-3">
                    {row.predictions_differing_from_batch_eval}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
