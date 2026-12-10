import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Cpu, HardDrive, Layers, Sparkles, Zap } from "lucide-react";
import type {
  DeploymentCompatibilityResponse,
  EvaluationSuiteResponse,
  MemoryAnalysisResponse,
  MetricsPayload,
  ModelsResponse,
} from "@/types";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";
import { ModelCard } from "@/components/ModelCard";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";

interface OverviewProps {
  metrics: MetricsPayload;
  modelsData: ModelsResponse;
  memory: MemoryAnalysisResponse;
  deployment: DeploymentCompatibilityResponse;
  evaluation: EvaluationSuiteResponse;
}

export function Overview({
  metrics,
  modelsData,
  memory,
  deployment,
  evaluation,
}: OverviewProps) {
  const { fp32, fp16, int8 } = {
    fp32: metrics.models.FP32,
    fp16: metrics.models.FP16,
    int8: metrics.models.INT8,
  };

  const memInt8 = memory.models.find((m) => m.model === "INT8");
  const memFp16 = memory.models.find((m) => m.model === "FP16");

  const bestEpochRow =
    metrics.training_history.length > 0
      ? metrics.training_history.reduce((best, cur) =>
          cur.val_loss < best.val_loss ? cur : best
        )
      : null;
  const testSampleCount = evaluation.confusion_matrices.FP32.counts
    .flat()
    .reduce((sum, count) => sum + count, 0);

  const trainingChartData = metrics.training_history.map((row) => ({
    epoch: `Ep ${row.epoch}`,
    trainAcc: Number((row.accuracy * 100).toFixed(2)),
    valAcc: Number((row.val_accuracy * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6">
      <Header
        title="GreenAI Bench"
        subtitle="How Much Accuracy Does Saving Energy Cost? Evaluating FP32, FP16, and full-integer INT8 TensorFlow Lite precision formats and TinyML efficiency proxies on UCI HAR."
        badges={[
          "SDG 13 – Climate Action",
          "Dataset: UCI Human Activity Recognition (561 Features)",
          "Models: FP32 · FP16 · INT8",
        ]}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <MetricCard
          label="FP32 Accuracy"
          value={`${fp32.accuracy_pct.toFixed(2)}%`}
          delta={`Baseline (${fp32.size_kb.toFixed(1)} KB)`}
          accent="fp32"
          icon={<Sparkles className="h-4 w-4 text-blue-400" />}
        />
        <MetricCard
          label="FP16 Accuracy"
          value={`${fp16.accuracy_pct.toFixed(2)}%`}
          delta={`${fp16.accuracy_diff_pp >= 0 ? "+" : ""}${fp16.accuracy_diff_pp.toFixed(3)} pp vs FP32`}
          accent="fp16"
          icon={<Layers className="h-4 w-4 text-amber-400" />}
        />
        <MetricCard
          label="INT8 Accuracy"
          value={`${int8.accuracy_pct.toFixed(2)}%`}
          delta={`${int8.accuracy_diff_pp >= 0 ? "+" : ""}${int8.accuracy_diff_pp.toFixed(3)} pp vs FP32`}
          accent="int8"
          icon={<Cpu className="h-4 w-4 text-emerald-400" />}
        />
        <MetricCard
          label="Max Size Reduction"
          value={`${metrics.kpis.max_size_reduction_pct.toFixed(1)}%`}
          delta={`${metrics.kpis.max_size_reduction_model}: ${metrics.models[metrics.kpis.max_size_reduction_model].size_kb.toFixed(1)} KB vs ${fp32.size_kb.toFixed(1)} KB`}
          accent="int8"
          icon={<HardDrive className="h-4 w-4 text-emerald-400" />}
        />
        <MetricCard
          label="Best Inference Latency"
          value={`${metrics.kpis.best_latency_ms.toFixed(4)} ms`}
          delta={`${metrics.kpis.best_latency_model} median (${metrics.models[metrics.kpis.best_latency_model].speedup_vs_fp32_median.toFixed(2)}x vs FP32)`}
          accent="teal"
          icon={<Zap className="h-4 w-4 text-teal-400" />}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="ga-card-surface rounded-2xl border-l-4 border-l-emerald-500 p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400">
            TinyML Finding · Tensor Memory
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            INT8: {memInt8?.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)} KB peak est.
          </div>
          <p className="mt-1 text-xs text-slate-400">
            FP16 dequantizes weights into float32 at runtime ({memFp16?.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)} KB est.), so smaller file size does not guarantee lower RAM.
          </p>
        </div>

        <div className="ga-card-surface rounded-2xl border-l-4 border-l-teal-400 p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-400">
            TinyML Finding · Static Compatibility
          </div>
          <div className="mt-1 text-sm font-bold text-white">
            INT8: {deployment.models.INT8?.classification}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            FP16 flags <code>DEQUANTIZE (float16)</code> potential TFLM limitations; real MCU arena &amp; kernel builds still require hardware testing.
          </p>
        </div>

        <div className="ga-card-surface rounded-2xl border-l-4 border-l-amber-400 p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400">
            Scope &amp; Research Limitations
          </div>
          <div className="mt-1 text-sm font-bold text-white">
            Software-Level Benchmarks Only
          </div>
          <p className="mt-1 text-xs text-slate-400">
            No microcontroller, sensor, or power meter was attached. Feature extraction (561 features) and physical energy/carbon remain unmeasured.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-5 lg:col-span-7">
          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-base font-semibold text-white">
              Central Research Question &amp; Objectives
            </h3>
            <blockquote className="mt-3 rounded-xl border-l-4 border-emerald-500 bg-emerald-500/10 px-4 py-3 text-sm italic text-emerald-100">
              &ldquo;How much accuracy do we sacrifice when reducing model precision, storage requirements, and computational costs?&rdquo;
            </blockquote>
            <ul className="mt-4 space-y-2 text-sm text-slate-300">
              <li className="flex gap-2">
                <span className="font-mono text-emerald-400">01.</span>
                <span>
                  Evaluate three TFLite exports of the <strong>exact same trained MLP</strong>{" "}
                  (fixed experimental architecture:{" "}
                  <code>{modelsData.num_features} → 256 → 128 → 64 → {modelsData.class_names.length}</code>,{" "}
                  185,414 parameters; {fp32.macs_per_inference.toLocaleString()} MACs/inference).
                </span>
              </li>
              <li className="flex gap-2">
                <span className="font-mono text-emerald-400">02.</span>
                <span>
                  Compare predictive metrics alongside storage, estimated tensor memory, static TFLM compatibility, batch-size sweeps (1–64), and software streaming simulation.
                </span>
              </li>
              <li className="flex gap-2">
                <span className="font-mono text-emerald-400">03.</span>
                <span>
                  Treat energy honestly: report measured/computed software proxies and never equate storage reduction to measured power or carbon savings.
                </span>
              </li>
            </ul>
          </div>

          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-base font-semibold text-white">
              Consolidated Experiment Summary (`experiment_summary_table.csv` &amp; `consolidated_comparison.csv`)
            </h3>
            <div className="mt-3 max-h-80 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[#10161e]">
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Metric</th>
                    <th className="py-2 px-3 text-blue-300">FP32</th>
                    <th className="py-2 px-3 text-amber-300">FP16</th>
                    <th className="py-2 pl-3 text-emerald-300">INT8</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono text-slate-200">
                  {(evaluation.experiment_summary_table.length > 0
                    ? evaluation.experiment_summary_table
                    : metrics.consolidated_comparison.length > 0
                    ? metrics.consolidated_comparison
                    : metrics.final_comparison_table
                  ).map((row) => (
                    <tr key={row.metric} className="hover:bg-slate-800/40">
                      <td className="py-2 pr-3 font-sans font-medium text-slate-200">
                        {row.metric}
                      </td>
                      {(["FP32", "FP16", "INT8"] as const).map((p) => {
                        const val = row[p];
                        const formatted =
                          val == null
                            ? "N/A"
                            : typeof val === "number"
                            ? val > 1000
                              ? val.toLocaleString(undefined, { maximumFractionDigits: 1 })
                              : Number.isInteger(val)
                              ? String(val)
                              : val.toFixed(4)
                            : val;
                        return (
                          <td key={p} className="py-2 px-3">
                            {formatted}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div className="space-y-4 lg:col-span-5">
          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-base font-semibold text-white">
              Precision Variants Overview
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Loaded directly from exported TFLite flatbuffers in{" "}
              <code>backend/artifacts/models/</code>
            </p>
            <div className="mt-4 space-y-3">
              {modelsData.models.map((m) => (
                <ModelCard
                  key={m.precision}
                  model={m}
                  sizeReductionPct={metrics.models[m.precision].size_reduction_pct}
                  accuracyPct={metrics.models[m.precision].accuracy_pct}
                />
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <ChartPanel
            title="Baseline FP32 Training & Validation History"
            subtitle={`Early stopping monitored validation loss (patience=5)${
              bestEpochRow ? ` — lowest val_loss at Epoch ${bestEpochRow.epoch}` : ""
            }`}
            height={280}
          >
            <LineChart data={trainingChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="epoch" tick={AXIS_TICK_STYLE} />
              <YAxis domain={[85, 100]} tick={AXIS_TICK_STYLE} unit="%" />
              <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
              <Legend />
              <Line
                type="monotone"
                dataKey="trainAcc"
                name="Train Accuracy (%)"
                stroke="#10b981"
                strokeWidth={2.5}
                dot={{ r: 4 }}
              />
              <Line
                type="monotone"
                dataKey="valAcc"
                name="Validation Accuracy (%)"
                stroke="#3b82f6"
                strokeWidth={2.5}
                strokeDasharray="5 5"
                dot={{ r: 4 }}
              />
            </LineChart>
          </ChartPanel>
        </div>

        <div className="ga-card-surface rounded-2xl p-5 lg:col-span-5">
          <h3 className="text-base font-semibold text-white">
            UCI HAR Dataset Specifications
          </h3>
          <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="text-slate-400">Feature Vector</div>
              <div className="mt-1 font-mono text-lg font-bold text-white">
                {modelsData.num_features}
              </div>
              <div className="text-slate-500">Time &amp; freq domain</div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="text-slate-400">
                Subject-Disjoint Split (Fixed Experimental Metadata)
              </div>
              <div className="mt-1 font-mono text-lg font-bold text-white">
                30 Subjects (UCI HAR)
              </div>
              <div className="text-slate-500">
                Fit: 5,952 · Val: 1,400 · Test: {testSampleCount.toLocaleString()}
              </div>
            </div>
          </div>
          <div className="mt-4">
            <div className="mb-2 text-xs font-semibold text-slate-300">
              Activity Label Mapping (0–5)
            </div>
            <div className="grid grid-cols-2 gap-1.5 font-mono text-xs">
              {modelsData.class_names.map((cls, idx) => (
                <div
                  key={cls}
                  className="rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5 text-slate-200"
                >
                  <span className="mr-2 text-emerald-400">{idx}</span>
                  {cls}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
