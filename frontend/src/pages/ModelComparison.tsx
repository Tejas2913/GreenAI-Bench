import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { EvaluationSuiteResponse, MetricsPayload, Precision } from "@/types";
import { PRECISION_COLORS } from "@/lib/utils";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";

interface ModelComparisonProps {
  metrics: MetricsPayload;
  evaluation: EvaluationSuiteResponse;
}

type EvalTab = "baseline" | "per_class" | "confidence" | "noise";
const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];
const ACTIVITY_CLASSES = [
  "WALKING",
  "WALKING_UPSTAIRS",
  "WALKING_DOWNSTAIRS",
  "SITTING",
  "STANDING",
  "LAYING",
];

export function ModelComparison({ metrics, evaluation }: ModelComparisonProps) {
  const [activeTab, setActiveTab] = useState<EvalTab>("baseline");
  const [showPrf, setShowPrf] = useState(false);
  const [cmModel, setCmModel] = useState<Precision>("INT8");
  const [cmNormalized, setCmNormalized] = useState<boolean>(false);
  const [perClassModel, setPerClassModel] = useState<Precision>("FP32");
  const [confModel, setConfModel] = useState<Precision>("INT8");

  const testSampleCount = evaluation.confusion_matrices.FP32.counts
    .flat()
    .reduce((sum, count) => sum + count, 0);
  const confBinCount = evaluation.confidence_histogram.length;
  const noiseSigmasText = Array.from(
    new Set(evaluation.noise_robustness.map((r) => r.sigma.toFixed(2)))
  ).join(", ");

  const barBase = PRECISIONS.map((p) => ({
    model: p,
    accuracy: Number(metrics.models[p].accuracy_pct.toFixed(4)),
    precision: Number(metrics.models[p].precision_macro_pct.toFixed(4)),
    recall: Number(metrics.models[p].recall_macro_pct.toFixed(4)),
    f1: Number(metrics.models[p].f1_macro_pct.toFixed(4)),
    sizeKb: Number(metrics.models[p].size_kb.toFixed(2)),
    sizeReduction: Number(metrics.models[p].size_reduction_pct.toFixed(2)),
    meanLatency: Number(metrics.models[p].latency_mean_ms.toFixed(4)),
    medianLatency: Number(metrics.models[p].latency_median_ms.toFixed(4)),
    invokeMedian: Number(metrics.models[p].invoke_median_ms.toFixed(4)),
    throughput: Math.round(metrics.models[p].batch_throughput_sps),
  }));

  const prfGrouped = [
    { metric: "Accuracy", FP32: barBase[0].accuracy, FP16: barBase[1].accuracy, INT8: barBase[2].accuracy },
    { metric: "Precision", FP32: barBase[0].precision, FP16: barBase[1].precision, INT8: barBase[2].precision },
    { metric: "Recall", FP32: barBase[0].recall, FP16: barBase[1].recall, INT8: barBase[2].recall },
    { metric: "Macro F1", FP32: barBase[0].f1, FP16: barBase[1].f1, INT8: barBase[2].f1 },
  ];

  // Per-class F1 chart data
  const perClassChartData = ACTIVITY_CLASSES.map((cls) => {
    const row: Record<string, string | number> = { activity: cls };
    for (const p of PRECISIONS) {
      const found = evaluation.per_class_metrics.find(
        (m) => m.model === p && m.class === cls
      );
      if (found) row[p] = Number((found.f1_score * 100).toFixed(2));
    }
    return row;
  });

  const filteredPerClassRows = evaluation.per_class_metrics.filter(
    (m) => m.model === perClassModel
  );

  // Confusion matrix values
  const cm = evaluation.confusion_matrices[cmModel];
  const cmGrid = cmNormalized ? cm.normalized_pct : cm.counts;
  const cmMax = cmNormalized
    ? 100
    : Math.max(...cm.counts.flat(), 1);

  // Confidence histogram for selected model
  const confHistData = evaluation.confidence_histogram.map((bin) => ({
    bin: String(bin.bin_label),
    correct: Number(bin[`${confModel}_correct`] ?? 0),
    wrong: Number(bin[`${confModel}_wrong`] ?? 0),
  }));

  // Calibration reliability curve data (bins with n > 0)
  const calibrationCurveByModel = PRECISIONS.reduce(
    (acc, p) => {
      acc[p] = evaluation.calibration_bins
        .filter((b) => b.model === p && b.n > 0 && b.mean_conf != null && b.mean_acc != null)
        .map((b) => ({
          meanConf: Number(((b.mean_conf as number) * 100).toFixed(2)),
          meanAcc: Number(((b.mean_acc as number) * 100).toFixed(2)),
          n: b.n,
        }));
      return acc;
    },
    {} as Record<Precision, Array<{ meanConf: number; meanAcc: number; n: number }>>
  );

  // Noise robustness chart data
  const noiseLevels = ["clean", "low", "medium", "high"];
  const noiseAccChartData = noiseLevels.map((lvl) => {
    const sampleRow = evaluation.noise_robustness.find((r) => r.noise_level === lvl);
    const entry: Record<string, string | number> = {
      level: `${lvl} (σ=${sampleRow?.sigma ?? 0})`,
    };
    for (const p of PRECISIONS) {
      const found = evaluation.noise_robustness.find(
        (r) => r.noise_level === lvl && r.model === p
      );
      if (found) entry[p] = Number(found.accuracy_pct.toFixed(3));
    }
    return entry;
  });

  const noiseF1ChartData = noiseLevels.map((lvl) => {
    const sampleRow = evaluation.noise_robustness.find((r) => r.noise_level === lvl);
    const entry: Record<string, string | number> = {
      level: `${lvl} (σ=${sampleRow?.sigma ?? 0})`,
    };
    for (const p of PRECISIONS) {
      const found = evaluation.noise_robustness.find(
        (r) => r.noise_level === lvl && r.model === p
      );
      if (found) entry[p] = Number(found.macro_f1_pct.toFixed(3));
    }
    return entry;
  });

  return (
    <div className="space-y-6">
      <Header
        title="Model Comparison & Evaluation Suite"
        subtitle="Comparing FP32, FP16, and INT8 across baseline metrics, per-class scores, confusion matrices, prediction confidence, calibration, McNemar statistics, and noise robustness."
        badges={[
          `${testSampleCount.toLocaleString()} Official Test Windows`,
          "Per-Class & Confusion Matrices",
          "Confidence · ECE · Noise Robustness",
        ]}
      />

      <div className="flex flex-wrap gap-2 rounded-2xl border border-slate-800 bg-slate-900/70 p-1.5">
        {[
          { id: "baseline" as const, label: "Baseline Comparison" },
          { id: "per_class" as const, label: "Per-Class & Confusion Matrices" },
          { id: "confidence" as const, label: "Confidence & Calibration (ECE)" },
          { id: "noise" as const, label: "Noise Robustness" },
        ].map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveTab(tab.id)}
            className={`rounded-xl px-4 py-2 text-xs font-semibold transition ${
              activeTab === tab.id
                ? "bg-emerald-500 text-slate-950 shadow"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {activeTab === "baseline" && (
        <div className="space-y-6">
          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-base font-semibold text-white">
              Full Benchmark Metrics Table (`final_comparison.csv` &amp; `benchmark_results.csv`)
            </h3>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2.5 pr-4">Metric</th>
                    <th className="py-2.5 px-4 text-blue-300">FP32</th>
                    <th className="py-2.5 px-4 text-amber-300">FP16</th>
                    <th className="py-2.5 pl-4 text-emerald-300">INT8</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {metrics.final_comparison_table.map((row) => (
                    <tr key={row.metric} className="hover:bg-slate-800/35">
                      <td className="py-2 pr-4 font-medium text-slate-200">
                        {row.metric}
                      </td>
                      {PRECISIONS.map((p) => {
                        const val = row[p];
                        const formatted =
                          val == null
                            ? "n/a"
                            : typeof val === "number"
                            ? val > 1000
                              ? val.toLocaleString(undefined, { maximumFractionDigits: 2 })
                              : val.toFixed(4)
                            : val;
                        return (
                          <td key={p} className="py-2 px-4 font-mono text-slate-300">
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

          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-white">
              Interactive Trade-Off Charts
            </h3>
            <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300">
              <input
                type="checkbox"
                checked={showPrf}
                onChange={(e) => setShowPrf(e.target.checked)}
                className="accent-emerald-500"
              />
              Include Macro Precision / Recall / F1
            </label>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {showPrf ? (
              <ChartPanel
                title="Predictive Metrics Comparison"
                subtitle="Accuracy, macro precision, macro recall, and macro F1 (truncated y-axis: 90%–95%)"
              >
                <BarChart data={prfGrouped}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="metric" tick={AXIS_TICK_STYLE} />
                  <YAxis domain={[90, 95]} tick={AXIS_TICK_STYLE} unit="%" />
                  <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                  <Legend />
                  {PRECISIONS.map((p) => (
                    <Bar key={p} dataKey={p} fill={PRECISION_COLORS[p]} radius={[6, 6, 0, 0]} />
                  ))}
                </BarChart>
              </ChartPanel>
            ) : (
              <ChartPanel
                title="Test Accuracy Comparison"
                subtitle={`Official ${testSampleCount.toLocaleString()}-sample test accuracy (y-axis truncated to 91%–94%)`}
              >
                <BarChart data={barBase}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
                  <YAxis domain={[91, 94]} tick={AXIS_TICK_STYLE} unit="%" />
                  <Tooltip
                    contentStyle={DARK_TOOLTIP_STYLE}
                    formatter={(v: number) => [`${v.toFixed(4)}%`, "Accuracy"]}
                  />
                  <Bar dataKey="accuracy" radius={[8, 8, 0, 0]}>
                    {barBase.map((entry) => (
                      <Cell key={entry.model} fill={PRECISION_COLORS[entry.model as Precision]} />
                    ))}
                  </Bar>
                </BarChart>
              </ChartPanel>
            )}

            <ChartPanel
              title="Model Size Comparison (KB)"
              subtitle={`TFLite flatbuffer size on disk (FP16 -${metrics.models.FP16.size_reduction_pct.toFixed(1)}%, INT8 -${metrics.models.INT8.size_reduction_pct.toFixed(1)}%)`}
            >
              <BarChart data={barBase}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
                <YAxis tick={AXIS_TICK_STYLE} unit=" KB" />
                <Tooltip
                  contentStyle={DARK_TOOLTIP_STYLE}
                  formatter={(v: number) => [`${v.toFixed(2)} KB`, "File Size"]}
                />
                <Bar dataKey="sizeKb" radius={[8, 8, 0, 0]}>
                  {barBase.map((entry) => (
                    <Cell key={entry.model} fill={PRECISION_COLORS[entry.model as Precision]} />
                  ))}
                </Bar>
              </BarChart>
            </ChartPanel>

            <ChartPanel
              title="Inference Latency Comparison (ms)"
              subtitle="Median & Mean end-to-end latency vs pure interpreter invoke() kernel time"
            >
              <BarChart data={barBase}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
                <YAxis tick={AXIS_TICK_STYLE} unit=" ms" />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                <Legend />
                <Bar dataKey="medianLatency" name="Median End-to-End (ms)" fill="#10b981" radius={[6, 6, 0, 0]} />
                <Bar dataKey="meanLatency" name="Mean End-to-End (ms)" fill="#64748b" radius={[6, 6, 0, 0]} />
                <Bar dataKey="invokeMedian" name="Invoke-Only Median (ms)" fill="#06b6d4" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ChartPanel>

            <ChartPanel
              title="Batch Throughput Comparison (samples/s)"
              subtitle="Batch size = 128 across full test passes (Colab Intel Xeon CPU)"
            >
              <BarChart data={barBase}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
                <YAxis tick={AXIS_TICK_STYLE} />
                <Tooltip
                  contentStyle={DARK_TOOLTIP_STYLE}
                  formatter={(v: number) => [`${v.toLocaleString()} samples/s`, "Throughput"]}
                />
                <Bar dataKey="throughput" radius={[8, 8, 0, 0]}>
                  {barBase.map((entry) => (
                    <Cell key={entry.model} fill={PRECISION_COLORS[entry.model as Precision]} />
                  ))}
                </Bar>
              </BarChart>
            </ChartPanel>

            <ChartPanel
              title="Accuracy vs Model Size (Pareto View)"
              subtitle="Ideal corner: top-left (high accuracy, compact storage)"
            >
              <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" dataKey="sizeKb" name="Size" unit=" KB" domain={[0, 820]} tick={AXIS_TICK_STYLE} />
                <YAxis type="number" dataKey="accuracy" name="Accuracy" unit="%" domain={[91.5, 93.5]} tick={AXIS_TICK_STYLE} />
                <ZAxis range={[220, 220]} />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} cursor={{ strokeDasharray: "3 3" }} />
                <Legend />
                {barBase.map((pt) => (
                  <Scatter key={pt.model} name={pt.model} data={[pt]} fill={PRECISION_COLORS[pt.model as Precision]} />
                ))}
              </ScatterChart>
            </ChartPanel>

            <ChartPanel
              title="Accuracy vs Median Latency"
              subtitle="Ideal corner: top-left (high accuracy, lowest latency)"
            >
              <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" dataKey="medianLatency" name="Median Latency" unit=" ms" domain={[0, 0.06]} tick={AXIS_TICK_STYLE} />
                <YAxis type="number" dataKey="accuracy" name="Accuracy" unit="%" domain={[91.5, 93.5]} tick={AXIS_TICK_STYLE} />
                <ZAxis range={[220, 220]} />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} cursor={{ strokeDasharray: "3 3" }} />
                <Legend />
                {barBase.map((pt) => (
                  <Scatter key={pt.model} name={pt.model} data={[pt]} fill={PRECISION_COLORS[pt.model as Precision]} />
                ))}
              </ScatterChart>
            </ChartPanel>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="ga-card-surface rounded-2xl border-l-4 border-l-emerald-500 p-5">
              <h4 className="text-sm font-semibold text-emerald-300">Predictive Stability</h4>
              <p className="mt-2 text-xs leading-relaxed text-slate-300">
                {metrics.tradeoff_notes.predictive_stability}
              </p>
            </div>
            <div className="ga-card-surface rounded-2xl border-l-4 border-l-teal-400 p-5">
              <h4 className="text-sm font-semibold text-teal-300">Storage Efficiency</h4>
              <p className="mt-2 text-xs leading-relaxed text-slate-300">
                {metrics.tradeoff_notes.storage_efficiency}
              </p>
            </div>
            <div className="ga-card-surface rounded-2xl border-l-4 border-l-amber-400 p-5">
              <h4 className="text-sm font-semibold text-amber-300">Latency &amp; Hardware Behavior</h4>
              <p className="mt-2 text-xs leading-relaxed text-slate-300">
                {metrics.tradeoff_notes.latency_and_hardware}
              </p>
            </div>
          </div>
        </div>
      )}

      {activeTab === "per_class" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartPanel
              title="Per-Class F1-Score Comparison (%)"
              subtitle="Equal-class breakdown across all 6 UCI HAR activities (`per_class_metrics.csv`)"
              height={320}
            >
              <BarChart data={perClassChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="activity" tick={AXIS_TICK_STYLE} />
                <YAxis domain={[80, 100]} tick={AXIS_TICK_STYLE} unit="%" />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                <Legend />
                {PRECISIONS.map((p) => (
                  <Bar key={p} dataKey={p} fill={PRECISION_COLORS[p]} radius={[5, 5, 0, 0]} />
                ))}
              </BarChart>
            </ChartPanel>

            <div className="ga-card-surface rounded-2xl p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    Classification Report (`per_class_metrics.csv`)
                  </h3>
                  <p className="text-xs text-slate-400">
                    Precision, recall, F1, and support per activity
                  </p>
                </div>
                <div className="inline-flex rounded-xl border border-slate-700 bg-slate-900 p-1 text-xs font-semibold">
                  {PRECISIONS.map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setPerClassModel(p)}
                      className={`rounded-lg px-2.5 py-1 font-mono ${
                        perClassModel === p
                          ? "bg-emerald-500 text-slate-950"
                          : "text-slate-300"
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-3">Class</th>
                      <th className="py-2 px-3">Precision</th>
                      <th className="py-2 px-3">Recall</th>
                      <th className="py-2 px-3">F1-Score</th>
                      <th className="py-2 pl-3 text-right">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                    {filteredPerClassRows.map((row) => (
                      <tr key={row.class} className="hover:bg-slate-800/35">
                        <td className="py-1.5 pr-3 font-sans font-medium text-white">
                          {row.class}
                        </td>
                        <td className="py-1.5 px-3">{(row.precision * 100).toFixed(2)}%</td>
                        <td className="py-1.5 px-3">{(row.recall * 100).toFixed(2)}%</td>
                        <td className="py-1.5 px-3 text-emerald-300">
                          {(row.f1_score * 100).toFixed(2)}%
                        </td>
                        <td className="py-1.5 pl-3 text-right">{row.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="ga-card-surface rounded-2xl p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-white">
                  Interactive Confusion Matrix (`confusion_matrix_{cmModel.toLowerCase()}.csv`)
                </h3>
                <p className="text-xs text-slate-400">
                  Official test set (n={testSampleCount.toLocaleString()}). Rows = True Activity, Columns = Predicted Activity.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300">
                  <input
                    type="checkbox"
                    checked={cmNormalized}
                    onChange={(e) => setCmNormalized(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  Row-normalized (%)
                </label>
                <div className="inline-flex rounded-xl border border-slate-700 bg-slate-900 p-1 text-xs font-semibold">
                  {PRECISIONS.map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setCmModel(p)}
                      className={`rounded-lg px-3 py-1 font-mono ${
                        cmModel === p
                          ? "bg-emerald-500 text-slate-950"
                          : "text-slate-300"
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full border-collapse text-center font-mono text-xs">
                <thead>
                  <tr className="text-slate-400">
                    <th className="p-2 text-left">True \ Pred</th>
                    {cm.labels.map((lbl) => (
                      <th key={lbl} className="p-2 text-[10px]">
                        {lbl.replace("WALKING_", "W_")}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cm.labels.map((rowLbl, rIdx) => (
                    <tr key={rowLbl}>
                      <td className="p-2 text-left font-sans text-xs font-semibold text-slate-200">
                        {rowLbl}
                      </td>
                      {cmGrid[rIdx].map((val, cIdx) => {
                        const intensity = Math.min(1, val / cmMax);
                        const isDiag = rIdx === cIdx;
                        const bg = isDiag
                          ? `rgba(16, 185, 129, ${0.15 + intensity * 0.65})`
                          : val > 0
                          ? `rgba(245, 158, 11, ${0.12 + intensity * 0.55})`
                          : "rgba(15, 23, 42, 0.5)";
                        return (
                          <td
                            key={`${rowLbl}-${cIdx}`}
                            className="border border-slate-800/80 p-2.5 text-slate-100"
                            style={{ backgroundColor: bg }}
                          >
                            {cmNormalized ? `${val.toFixed(1)}%` : val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-sm font-semibold text-white">
              Statistical Comparison &amp; Prediction Agreement (`statistical_comparison.csv`)
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Comparison</th>
                    <th className="py-2 px-3">Agreement</th>
                    <th className="py-2 px-3">Changed</th>
                    <th className="py-2 px-3">Only FP32</th>
                    <th className="py-2 px-3">Only Quantized</th>
                    <th className="py-2 px-3">McNemar p-value</th>
                    <th className="py-2 pl-3">Interpretation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {evaluation.statistical_comparison.map((row) => (
                    <tr key={row.comparison}>
                      <td className="py-2 pr-3 font-sans font-semibold text-white">
                        {row.comparison}
                      </td>
                      <td className="py-2 px-3 text-emerald-300">
                        {row.agreement_pct.toFixed(2)}%
                      </td>
                      <td className="py-2 px-3">{row.predictions_changed}</td>
                      <td className="py-2 px-3">{row.only_fp32_correct}</td>
                      <td className="py-2 px-3">{row.only_quantized_correct}</td>
                      <td className="py-2 px-3">{row.mcnemar_p_value.toFixed(4)}</td>
                      <td className="py-2 pl-3 font-sans text-slate-300">
                        {row.interpretation}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {activeTab === "confidence" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {PRECISIONS.map((p) => {
              const ece = evaluation.calibration_ece[p];
              const cs = evaluation.confidence_summary.find((c) => c.model === p);
              const accent = p.toLowerCase() as "fp32" | "fp16" | "int8";
              return (
                <MetricCard
                  key={p}
                  label={`${p} Expected Calibration Error`}
                  value={ece.toFixed(4)}
                  delta={`Mean conf (correct): ${(cs?.mean_correct ?? 0).toFixed(3)} · wrong: ${(cs?.mean_wrong ?? 0).toFixed(3)}`}
                  accent={accent}
                />
              );
            })}
          </div>

          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-base font-semibold text-white">
              Correct vs Incorrect Prediction Confidence (`prediction_confidence.csv`)
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Raw softmax outputs are model confidence scores, not calibrated probabilities without post-hoc temperature scaling.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 px-3">Mean (All)</th>
                    <th className="py-2 px-3">Median (All)</th>
                    <th className="py-2 px-3">Mean (Correct)</th>
                    <th className="py-2 px-3">Mean (Wrong)</th>
                    <th className="py-2 px-3">% ≥0.90 (Correct)</th>
                    <th className="py-2 pl-3">% ≥0.90 (Wrong)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {evaluation.confidence_summary.map((c) => (
                    <tr key={c.model}>
                      <td className="py-2 pr-3 font-bold text-white">{c.model}</td>
                      <td className="py-2 px-3">{c.mean_all.toFixed(4)}</td>
                      <td className="py-2 px-3">{c.median_all.toFixed(4)}</td>
                      <td className="py-2 px-3 text-emerald-300">
                        {c.mean_correct?.toFixed(4) ?? "—"}
                      </td>
                      <td className="py-2 px-3 text-amber-300">
                        {c.mean_wrong?.toFixed(4) ?? "—"}
                      </td>
                      <td className="py-2 px-3">
                        {c.pct_ge_90_correct?.toFixed(1) ?? "—"}%
                      </td>
                      <td className="py-2 pl-3">
                        {c.pct_ge_90_wrong?.toFixed(1) ?? "—"}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="ga-card-surface rounded-2xl p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    Confidence Distribution (Correct vs Incorrect)
                  </h3>
                  <p className="text-xs text-slate-400">
                    {confBinCount} confidence bins across {testSampleCount.toLocaleString()} test predictions
                  </p>
                </div>
                <div className="inline-flex rounded-xl border border-slate-700 bg-slate-900 p-1 text-xs font-semibold">
                  {PRECISIONS.map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setConfModel(p)}
                      className={`rounded-lg px-2.5 py-1 font-mono ${
                        confModel === p
                          ? "bg-emerald-500 text-slate-950"
                          : "text-slate-300"
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={confHistData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="bin" tick={AXIS_TICK_STYLE} />
                    <YAxis tick={AXIS_TICK_STYLE} />
                    <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                    <Legend />
                    <Bar dataKey="correct" name="Correct" stackId="a" fill="#10b981" />
                    <Bar dataKey="wrong" name="Incorrect" stackId="a" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <ChartPanel
              title="Reliability Calibration Diagram (`calibration_analysis.csv`)"
              subtitle="Mean bin confidence vs observed bin accuracy (10 equal-width bins)"
              height={320}
            >
              <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" dataKey="meanConf" name="Mean Confidence" unit="%" domain={[30, 100]} tick={AXIS_TICK_STYLE} />
                <YAxis type="number" dataKey="meanAcc" name="Mean Accuracy" unit="%" domain={[30, 100]} tick={AXIS_TICK_STYLE} />
                <ReferenceLine
                  segment={[
                    { x: 30, y: 30 },
                    { x: 100, y: 100 },
                  ]}
                  stroke="#64748b"
                  strokeDasharray="4 4"
                />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                <Legend />
                {PRECISIONS.map((p) => (
                  <Scatter
                    key={p}
                    name={`${p} (ECE ${evaluation.calibration_ece[p].toFixed(4)})`}
                    data={calibrationCurveByModel[p]}
                    fill={PRECISION_COLORS[p]}
                    line={{ stroke: PRECISION_COLORS[p], strokeWidth: 2 }}
                  />
                ))}
              </ScatterChart>
            </ChartPanel>
          </div>
        </div>
      )}

      {activeTab === "noise" && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-teal-500/35 bg-teal-950/25 p-4 text-xs leading-relaxed text-teal-100">
            <strong>Software Noise Robustness Experiment:</strong> Controlled Gaussian noise (<code>σ ∈ &#123;{noiseSigmasText}&#125;</code>) was added in normalized feature space (`X_test` remains untouched). This measures software perturbation sensitivity, not real-world physical IMU sensor noise.
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartPanel
              title="Test Accuracy vs Gaussian Noise Level (%)"
              subtitle="Clean (0.0) through High (0.30) perturbation on normalized features"
            >
              <LineChart data={noiseAccChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="level" tick={AXIS_TICK_STYLE} />
                <YAxis domain={[91, 93]} tick={AXIS_TICK_STYLE} unit="%" />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                <Legend />
                {PRECISIONS.map((p) => (
                  <Line key={p} type="monotone" dataKey={p} stroke={PRECISION_COLORS[p]} strokeWidth={2.5} dot={{ r: 4 }} />
                ))}
              </LineChart>
            </ChartPanel>

            <ChartPanel
              title="Macro F1-Score vs Gaussian Noise Level (%)"
              subtitle="Macro F1 across clean, low, medium, and high noise conditions"
            >
              <LineChart data={noiseF1ChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="level" tick={AXIS_TICK_STYLE} />
                <YAxis domain={[91, 93]} tick={AXIS_TICK_STYLE} unit="%" />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                <Legend />
                {PRECISIONS.map((p) => (
                  <Line key={p} type="monotone" dataKey={p} stroke={PRECISION_COLORS[p]} strokeWidth={2.5} dot={{ r: 4 }} />
                ))}
              </LineChart>
            </ChartPanel>
          </div>

          <div className="ga-card-surface rounded-2xl p-5">
            <h3 className="text-base font-semibold text-white">
              Noise Robustness Table (`noise_robustness.csv`)
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Noise Level</th>
                    <th className="py-2 px-3">σ</th>
                    <th className="py-2 px-3">Model</th>
                    <th className="py-2 px-3">Accuracy (%)</th>
                    <th className="py-2 px-3">Macro Precision (%)</th>
                    <th className="py-2 px-3">Macro Recall (%)</th>
                    <th className="py-2 pl-3">Macro F1 (%)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {evaluation.noise_robustness.map((row) => (
                    <tr key={`${row.noise_level}-${row.model}`} className="hover:bg-slate-800/35">
                      <td className="py-1.5 pr-3 font-sans font-medium text-white">
                        {row.noise_level}
                      </td>
                      <td className="py-1.5 px-3">{row.sigma.toFixed(2)}</td>
                      <td className="py-1.5 px-3 font-bold">{row.model}</td>
                      <td className="py-1.5 px-3 text-emerald-300">
                        {row.accuracy_pct.toFixed(4)}%
                      </td>
                      <td className="py-1.5 px-3">{row.macro_precision_pct.toFixed(4)}%</td>
                      <td className="py-1.5 px-3">{row.macro_recall_pct.toFixed(4)}%</td>
                      <td className="py-1.5 pl-3">{row.macro_f1_pct.toFixed(4)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
