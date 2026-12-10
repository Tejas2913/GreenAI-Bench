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
import { Loader2, Play, Cpu, Info } from "lucide-react";
import type {
  BatchBenchmarkingResponse,
  EvaluationSuiteResponse,
  LocalBenchmarkResponse,
  MemoryAnalysisResponse,
  MetricsPayload,
  Precision,
  StreamingInferenceResponse,
} from "@/types";
import { runLocalBenchmark } from "@/services/api";
import { formatApiError, PRECISION_COLORS } from "@/lib/utils";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";
import { ErrorBanner } from "@/components/LoadingState";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";

interface EfficiencyAnalysisProps {
  metrics: MetricsPayload;
  memory: MemoryAnalysisResponse;
  batching: BatchBenchmarkingResponse;
  streaming: StreamingInferenceResponse;
  evaluation: EvaluationSuiteResponse;
}

const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];

export function EfficiencyAnalysis({
  metrics,
  memory,
  batching,
  streaming,
  evaluation,
}: EfficiencyAnalysisProps) {
  const [warmup, setWarmup] = useState(30);
  const [iterations, setIterations] = useState(150);
  const [rounds, setRounds] = useState(3);
  const [runningBench, setRunningBench] = useState(false);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [localBench, setLocalBench] = useState<LocalBenchmarkResponse | null>(
    null
  );
  const [tensorModelFilter, setTensorModelFilter] = useState<Precision>("INT8");

  const storageBreakdown = memory.models.map((m) => ({
    model: m.model,
    constantsKb: Number(m.constant_weight_bias_kb.toFixed(2)),
    overheadKb: Number((m.file_size_kb - m.constant_weight_bias_kb).toFixed(2)),
  }));

  const runtimeMemoryChart = memory.models.map((m) => ({
    model: m.model,
    peakLiveKb: Number(m.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)),
    fileSizeKb: Number(m.file_size_kb.toFixed(2)),
  }));

  const roundNumbers = Array.from(
    new Set(metrics.benchmark_rounds.map((r) => r.round))
  ).sort((a, b) => a - b);

  const roundsChartData = roundNumbers.map((round) => {
    const entry: Record<string, number | string> = { round: `R${round}` };
    for (const p of PRECISIONS) {
      const found = metrics.benchmark_rounds.find(
        (r) => r.round === round && r.model === p
      );
      if (found) entry[p] = Number(found.median_latency_ms.toFixed(4));
    }
    return entry;
  });

  const handleRunLocalBenchmark = async () => {
    setRunningBench(true);
    setBenchError(null);
    try {
      const res = await runLocalBenchmark({
        warmup_iterations: warmup,
        measured_iterations: iterations,
        rounds,
      });
      setLocalBench(res);
    } catch (err) {
      setBenchError(formatApiError(err));
    } finally {
      setRunningBench(false);
    }
  };

  const fp32 = metrics.models.FP32;
  const fp16 = metrics.models.FP16;
  const int8 = metrics.models.INT8;
  const memInt8 = memory.models.find((m) => m.model === "INT8");
  const memFp16 = memory.models.find((m) => m.model === "FP16");
  const filteredTensors = memory.tensor_details.filter(
    (t) => t.model === tensorModelFilter
  );

  return (
    <div className="space-y-6">
      <Header
        title="Efficiency & Memory Footprint Analysis"
        subtitle="Comparing Flash file footprint, estimated live runtime tensor memory, batch-1 vs batch-64 performance, and streaming behavior from exported artifacts."
        badges={[
          `${fp32.macs_per_inference.toLocaleString()} MACs / Inference`,
          "Experiment 1: Tensor Memory",
          "Colab vs Local CPU Separation",
        ]}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="INT8 Storage Cut"
          value={`${int8.size_reduction_pct.toFixed(1)}%`}
          delta={`${int8.size_kb.toFixed(1)} KB vs ${fp32.size_kb.toFixed(1)} KB FP32`}
          accent="int8"
        />
        <MetricCard
          label="Peak Live Tensor Mem (Est.)"
          value={`${memInt8?.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)} KB`}
          delta={`INT8 vs FP16 ${memFp16?.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)} KB`}
          accent="teal"
        />
        <MetricCard
          label="Batch-1 → Batch-64 Gain"
          value={`${batching.summary_by_model.INT8.throughput_gain_vs_batch1.toFixed(2)}x (INT8)`}
          delta={`FP32 ${batching.summary_by_model.FP32.throughput_gain_vs_batch1.toFixed(2)}x · FP16 ${batching.summary_by_model.FP16.throughput_gain_vs_batch1.toFixed(2)}x`}
          accent="fp16"
        />
        <MetricCard
          label="Streaming Median (Batch 1)"
          value={`${streaming.summary[0]?.median_ms.toFixed(4)} ms`}
          delta={`0 / 2,947 windows exceeded ${streaming.window_period_ms} ms`}
          accent="fp32"
        />
      </div>

      <div className="rounded-2xl border border-teal-500/35 bg-teal-950/25 p-4 text-xs leading-relaxed text-teal-100">
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" />
          <div>
            <strong>Storage vs RAM Note (`memory_summary.json`):</strong>{" "}
            {memory.summary.definition?.estimated_peak_live_runtime_tensor_memory_kb ??
              memory.summary.note}
          </div>
        </div>
      </div>

      <div className="ga-card-surface rounded-2xl p-5">
        <h3 className="text-base font-semibold text-white">
          Model Memory Breakdown (`memory_results.csv`)
        </h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 px-3">File Size (KB)</th>
                <th className="py-2 px-3">Constants (KB)</th>
                <th className="py-2 px-3">Input / Output (B)</th>
                <th className="py-2 px-3">Dequant Copies (KB)</th>
                <th className="py-2 px-3">Est. Peak Live Tensor (KB)</th>
                <th className="py-2 pl-3">Tensors</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {memory.models.map((m) => (
                <tr key={m.model} className="hover:bg-slate-800/35">
                  <td className="py-2 pr-3 font-bold text-white">{m.model}</td>
                  <td className="py-2 px-3">{m.file_size_kb.toFixed(2)}</td>
                  <td className="py-2 px-3">{m.constant_weight_bias_kb.toFixed(2)}</td>
                  <td className="py-2 px-3">
                    {m.input_tensor_bytes} / {m.output_tensor_bytes}
                  </td>
                  <td
                    className={`py-2 px-3 ${
                      m.dequantized_weight_copies_kb > 0
                        ? "text-amber-300"
                        : "text-slate-400"
                    }`}
                  >
                    {m.dequantized_weight_copies_kb.toFixed(2)}
                  </td>
                  <td className="py-2 px-3 text-emerald-300">
                    {m.estimated_peak_live_runtime_tensor_memory_kb.toFixed(4)}
                  </td>
                  <td className="py-2 pl-3">{m.tensor_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ChartPanel
          title="Flash Storage Footprint: Constants vs Metadata (KB)"
          subtitle="Constant weights & biases vs flatbuffer graph/quantization overhead"
        >
          <BarChart data={storageBreakdown}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
            <YAxis tick={AXIS_TICK_STYLE} unit=" KB" />
            <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
            <Legend />
            <Bar
              dataKey="constantsKb"
              name="Constant Weights & Biases (KB)"
              stackId="a"
              fill="#10b981"
            />
            <Bar
              dataKey="overheadKb"
              name="Graph & Quantization Overhead (KB)"
              stackId="a"
              fill="#64748b"
              radius={[6, 6, 0, 0]}
            />
          </BarChart>
        </ChartPanel>

        <ChartPanel
          title="File Size vs Estimated Peak Live Runtime Tensor Memory (KB)"
          subtitle="FP16 creates 724.3 KB of dequantized float32 weight copies at runtime"
        >
          <BarChart data={runtimeMemoryChart}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="model" tick={AXIS_TICK_STYLE} />
            <YAxis tick={AXIS_TICK_STYLE} unit=" KB" />
            <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
            <Legend />
            <Bar
              dataKey="fileSizeKb"
              name="File Size (KB)"
              fill="#3b82f6"
              radius={[6, 6, 0, 0]}
            />
            <Bar
              dataKey="peakLiveKb"
              name="Est. Peak Live Tensor Mem (KB)"
              fill="#f59e0b"
              radius={[6, 6, 0, 0]}
            />
          </BarChart>
        </ChartPanel>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ChartPanel
          title="Per-Round Median Latency Across 7 Rotating Rounds (ms)"
          subtitle="Baseline single-sample latency stability (Section 12)"
        >
          <LineChart data={roundsChartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="round" tick={AXIS_TICK_STYLE} />
            <YAxis tick={AXIS_TICK_STYLE} unit=" ms" />
            <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
            <Legend />
            {PRECISIONS.map((p) => (
              <Line
                key={p}
                type="monotone"
                dataKey={p}
                stroke={PRECISION_COLORS[p]}
                strokeWidth={2.5}
                dot={{ r: 4 }}
              />
            ))}
          </LineChart>
        </ChartPanel>

        <div className="ga-card-surface rounded-2xl p-5">
          <h3 className="text-sm font-semibold text-white">
            Pareto Efficiency Analysis (`pareto_analysis.csv`)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Non-dominated models across accuracy vs storage size and accuracy vs batch-1 latency (neither combines axes into a single arbitrary score).
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 px-3">Accuracy (%)</th>
                  <th className="py-2 px-3">Size (KB)</th>
                  <th className="py-2 px-3">Batch-1 (ms)</th>
                  <th className="py-2 px-3">Pareto (Size)</th>
                  <th className="py-2 pl-3">Pareto (Latency)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                {evaluation.pareto_analysis.map((row) => (
                  <tr key={row.model} className="hover:bg-slate-800/35">
                    <td className="py-2 pr-3 font-bold text-white">{row.model}</td>
                    <td className="py-2 px-3">{row.accuracy_pct.toFixed(4)}%</td>
                    <td className="py-2 px-3">{row.size_kb.toFixed(2)}</td>
                    <td className="py-2 px-3">{row.batch1_latency_ms.toFixed(4)}</td>
                    <td className="py-2 px-3">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${
                          row.pareto_size
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {row.pareto_size ? "Optimal" : "Dominated"}
                      </span>
                    </td>
                    <td className="py-2 pl-3">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${
                          row.pareto_latency
                            ? "bg-teal-500/20 text-teal-300"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {row.pareto_latency ? "Optimal" : "Dominated"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="ga-card-surface rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Tensor Inspector (`tensor_details.csv`)
              </h3>
              <p className="text-xs text-slate-400">
                Per-tensor shapes, dtypes, and byte sizes
              </p>
            </div>
            <div className="inline-flex rounded-xl border border-slate-700 bg-slate-900 p-1 text-xs font-semibold">
              {PRECISIONS.map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => setTensorModelFilter(p)}
                  className={`rounded-lg px-2.5 py-1 font-mono ${
                    tensorModelFilter === p
                      ? "bg-emerald-500 text-slate-950"
                      : "text-slate-300"
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-3 max-h-64 overflow-y-auto">
            <table className="w-full text-left text-[11px]">
              <thead className="sticky top-0 bg-[#10161e]">
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-2">Role</th>
                  <th className="py-1.5 px-2">Shape</th>
                  <th className="py-1.5 px-2">Dtype</th>
                  <th className="py-1.5 pl-2 text-right">Bytes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                {filteredTensors.map((t) => (
                  <tr key={`${t.model}-${t.index}`}>
                    <td className="py-1.5 pr-2 font-sans text-slate-300">
                      {t.role}
                    </td>
                    <td className="py-1.5 px-2">{t.shape}</td>
                    <td className="py-1.5 px-2 text-emerald-300">{t.dtype}</td>
                    <td className="py-1.5 pl-2 text-right">
                      {t.bytes.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="ga-card-surface rounded-2xl border-l-4 border-l-amber-400 p-6">
        <h3 className="text-base font-semibold text-white">
          Why Quantization May Reduce Storage Without Speeding Up Every Processor
        </h3>
        <p className="mt-2 text-xs leading-relaxed text-amber-200/90">
          In the Colab Intel Xeon benchmark, pure TFLite{" "}
          <code>invoke()</code> kernel execution for INT8 (
          <code>{int8.invoke_median_ms.toFixed(4)} ms</code>) was faster than FP32 (
          <code>{fp32.invoke_median_ms.toFixed(4)} ms</code>), yet end-to-end single-sample latency was slower (
          <code>{int8.latency_median_ms.toFixed(4)} ms</code> vs{" "}
          <code>{fp32.latency_median_ms.toFixed(4)} ms</code>,{" "}
          <code>{int8.speedup_vs_fp32_median.toFixed(2)}x</code>).
        </p>
        <div className="mt-4 grid grid-cols-1 gap-4 text-xs text-slate-300 md:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4">
            <div className="font-semibold text-white">
              1. Quantize / Dequantize Wrapper Overhead
            </div>
            <p className="mt-1 leading-relaxed text-slate-400">
              For a compact 185K-parameter MLP (~10–20 µs of compute), converting float32 inputs to int8 and dequantizing int8 outputs in Python/NumPy exceeds the matrix multiply duration itself.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4">
            <div className="font-semibold text-white">
              2. x86 Float SIMD vs Microcontroller Hardware
            </div>
            <p className="mt-1 leading-relaxed text-slate-400">
              Desktop/server x86 CPUs have wide float32 SIMD pipelines (XNNPACK), whereas ARM Cortex-M microcontrollers without an FPU rely on integer kernels—where INT8 avoids software float emulation.
            </p>
          </div>
        </div>
      </div>

      <div className="ga-card-surface rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-base font-semibold text-white">
              <Cpu className="h-4 w-4 text-emerald-400" />
              Live Local Runtime Benchmark (New Machine Measurement)
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Strictly separated from saved Colab CSVs. Runs warm-up iterations and rotating rounds on your local FastAPI CPU.
            </p>
          </div>
          <button
            type="button"
            disabled={runningBench}
            onClick={() => void handleRunLocalBenchmark()}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
          >
            {runningBench ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Run Local Benchmark
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <label className="block text-xs text-slate-300">
            Warm-up iterations: <strong className="font-mono">{warmup}</strong>
            <input
              type="range"
              min={10}
              max={100}
              step={10}
              value={warmup}
              onChange={(e) => setWarmup(Number(e.target.value))}
              className="mt-1 w-full accent-emerald-500"
            />
          </label>
          <label className="block text-xs text-slate-300">
            Measured iterations/round: <strong className="font-mono">{iterations}</strong>
            <input
              type="range"
              min={50}
              max={400}
              step={50}
              value={iterations}
              onChange={(e) => setIterations(Number(e.target.value))}
              className="mt-1 w-full accent-emerald-500"
            />
          </label>
          <label className="block text-xs text-slate-300">
            Rotating rounds: <strong className="font-mono">{rounds}</strong>
            <input
              type="range"
              min={1}
              max={5}
              step={1}
              value={rounds}
              onChange={(e) => setRounds(Number(e.target.value))}
              className="mt-1 w-full accent-emerald-500"
            />
          </label>
        </div>

        {benchError && <ErrorBanner title="Benchmark Error" message={benchError} />}

        {localBench && (
          <div className="space-y-3">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/25 px-4 py-2 text-xs text-emerald-200">
              <strong>Live Local Measurement:</strong> {localBench.environment.processor} ·{" "}
              {localBench.rounds} rounds × {localBench.measured_iterations} samples · Input:{" "}
              {localBench.input_source}
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 px-3">Mean (ms)</th>
                    <th className="py-2 px-3">Median (ms)</th>
                    <th className="py-2 px-3">P95 (ms)</th>
                    <th className="py-2 px-3">Invoke-Only (ms)</th>
                    <th className="py-2 px-3">Rate (samples/s)</th>
                    <th className="py-2 pl-3">Speedup vs FP32</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {localBench.results.map((r) => (
                    <tr key={r.precision}>
                      <td className="py-2 pr-4 font-bold text-white">{r.precision}</td>
                      <td className="py-2 px-3">{r.mean_latency_ms.toFixed(4)}</td>
                      <td className="py-2 px-3">{r.median_latency_ms.toFixed(4)}</td>
                      <td className="py-2 px-3">{r.p95_latency_ms.toFixed(4)}</td>
                      <td className="py-2 px-3">{r.invoke_median_ms.toFixed(4)}</td>
                      <td className="py-2 px-3">
                        {r.single_sample_rate_sps.toLocaleString()}
                      </td>
                      <td className="py-2 pl-3 text-emerald-300">
                        {r.speedup_vs_fp32.toFixed(2)}x
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
