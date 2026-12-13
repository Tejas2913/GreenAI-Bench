import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  HardDrive,
  Loader2,
  Play,
  Shuffle,
  XCircle,
} from "lucide-react";
import type {
  SampleListItem,
  SamplesSummaryResponse,
  TflmDeploymentResponse,
  TflmInferResponse,
  TflmLiveBenchmarkResponse,
} from "@/types";
import {
  fetchSamples,
  runTflmBenchmark,
  runTflmInference,
} from "@/services/api";
import { formatApiError } from "@/lib/utils";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";
import { ErrorBanner } from "@/components/LoadingState";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";

interface TflmSimulationProps {
  deployment: TflmDeploymentResponse;
}

const ACTIVITIES = [
  "ALL",
  "WALKING",
  "WALKING_UPSTAIRS",
  "WALKING_DOWNSTAIRS",
  "SITTING",
  "STANDING",
  "LAYING",
];

export function TflmSimulation({ deployment }: TflmSimulationProps) {
  const [samplesSummary, setSamplesSummary] =
    useState<SamplesSummaryResponse | null>(null);
  const [activityFilter, setActivityFilter] = useState<string>("ALL");
  const [selectedSampleId, setSelectedSampleId] = useState<number>(0);
  const [inferLoading, setInferLoading] = useState(false);
  const [inferError, setInferError] = useState<string | null>(null);
  const [inferResult, setInferResult] = useState<TflmInferResponse | null>(
    null
  );

  const [warmupRuns, setWarmupRuns] = useState<number>(100);
  const [iterations, setIterations] = useState<number>(1000);
  const [benchLoading, setBenchLoading] = useState(false);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [liveBench, setLiveBench] = useState<TflmLiveBenchmarkResponse | null>(
    null
  );

  useEffect(() => {
    let active = true;
    const act = activityFilter === "ALL" ? undefined : activityFilter;
    fetchSamples({ activity: act, limit: 200 })
      .then((res) => {
        if (!active) return;
        setSamplesSummary(res);
        if (res.samples.length > 0) {
          setSelectedSampleId(res.samples[0].sample_id);
        }
      })
      .catch((err) => {
        if (active) setInferError(formatApiError(err));
      });
    return () => {
      active = false;
    };
  }, [activityFilter]);

  const handleRandomSample = () => {
    if (!samplesSummary || samplesSummary.samples.length === 0) return;
    const pool = samplesSummary.samples;
    const pick: SampleListItem =
      pool[Math.floor(Math.random() * pool.length)];
    setSelectedSampleId(pick.sample_id);
  };

  const handleRunInference = async () => {
    setInferLoading(true);
    setInferError(null);
    try {
      const res = await runTflmInference({ sample_id: selectedSampleId });
      setInferResult(res);
    } catch (err) {
      setInferError(formatApiError(err));
      setInferResult(null);
    } finally {
      setInferLoading(false);
    }
  };

  const handleRunLiveBenchmark = async () => {
    setBenchLoading(true);
    setBenchError(null);
    try {
      const res = await runTflmBenchmark({
        warmup_runs: warmupRuns,
        iterations,
      });
      setLiveBench(res);
    } catch (err) {
      setBenchError(formatApiError(err));
    } finally {
      setBenchLoading(false);
    }
  };

  const mem = deployment.memory_measurements;
  const spec = deployment.model_specifications;
  const ops = deployment.operator_compatibility;
  const val = deployment.validation;
  const savedBench = deployment.benchmark_statistics;

  const arenaChartData = [
    {
      metric: "Configured Arena",
      bytes: mem.configured_arena_bytes,
      color: "#3b82f6",
    },
    {
      metric: "Actual Arena Used",
      bytes: mem.actual_arena_used_bytes,
      color: "#10b981",
    },
    ...(mem.head_non_persistent_bytes != null
      ? [
          {
            metric: "Head (Non-Persist.)",
            bytes: mem.head_non_persistent_bytes,
            color: "#14b8a6",
          },
        ]
      : []),
    ...(mem.tail_persistent_bytes != null
      ? [
          {
            metric: "Tail (Persistent)",
            bytes: mem.tail_persistent_bytes,
            color: "#f59e0b",
          },
        ]
      : []),
  ];

  const activeBenchStats = liveBench ?? savedBench;
  const benchChartData = [
    {
      stat: "Min",
      e2e: Number(activeBenchStats.end_to_end_latency_ms.min.toFixed(4)),
      invoke: Number(activeBenchStats.invoke_only_latency_ms.min.toFixed(4)),
    },
    {
      stat: "Median",
      e2e: Number(activeBenchStats.end_to_end_latency_ms.median.toFixed(4)),
      invoke: Number(activeBenchStats.invoke_only_latency_ms.median.toFixed(4)),
    },
    {
      stat: "Mean",
      e2e: Number(activeBenchStats.end_to_end_latency_ms.mean.toFixed(4)),
      invoke: Number(activeBenchStats.invoke_only_latency_ms.mean.toFixed(4)),
    },
    {
      stat: "Max",
      e2e: Number(activeBenchStats.end_to_end_latency_ms.max.toFixed(4)),
      invoke: Number(activeBenchStats.invoke_only_latency_ms.max.toFixed(4)),
    },
  ];

  const cmCounts = val.confusion_matrix.counts;
  const cmMax = Math.max(...cmCounts.flat(), 1);

  const inferScoresData = inferResult
    ? Object.entries(inferResult.tflm_prediction.scores_by_class)
        .map(([activity, score]) => ({
          activity,
          pct: Number((score * 100).toFixed(2)),
        }))
        .sort((a, b) => a.pct - b.pct)
    : [];

  return (
    <div className="space-y-6">
      <Header
        title="TFLite Micro Deployment Simulation"
        subtitle="Genuine C++ TensorFlow Lite Micro (MicroInterpreter + RecordingMicroAllocator) compiled and executed on the local host using the quantized INT8 UCI HAR model."
        badges={[
          `Commit ${deployment.runtime.pinned_commit.slice(0, 7)}`,
          deployment.live_inference_ready
            ? "Host C++ Runner Ready"
            : "Runner Unavailable",
          `Model: ${spec.model_filename}`,
        ]}
      />

      {/* Limitations Notice */}
      <div className="rounded-2xl border border-amber-500/40 bg-amber-950/30 p-4 text-xs leading-relaxed text-amber-100">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <strong>Host Simulation Notice:</strong> This is a host-based
            TensorFlow Lite Micro deployment simulation. No physical ESP32
            deployment, live sensor acquisition, MCU RAM measurement or hardware
            power measurement was performed.
          </div>
        </div>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="TFLM vs Python INT8 Agreement"
          value={`${val.prediction_agreement_pct.toFixed(2)}%`}
          delta={`${val.prediction_agreement_count.toLocaleString()} / ${val.samples_evaluated.toLocaleString()} samples (${val.mismatch_count} mismatches)`}
          accent="int8"
        />
        <MetricCard
          label="TFLM Test Accuracy"
          value={`${val.tflm_int8_accuracy_pct.toFixed(2)}%`}
          delta={`Macro F1: ${val.tflm_macro_f1_pct.toFixed(2)}% · Py INT8: ${val.python_int8_accuracy_pct.toFixed(2)}%`}
          accent="teal"
        />
        <MetricCard
          label="Actual Arena Used (Host TFLM)"
          value={`${mem.actual_arena_used_bytes.toLocaleString()} B`}
          delta={`Configured: ${mem.configured_arena_bytes.toLocaleString()} B (${mem.arena_utilization_pct.toFixed(1)}% used)`}
          accent="fp32"
        />
        <MetricCard
          label="Host TFLM Median Latency"
          value={`${savedBench.end_to_end_latency_ms.median.toFixed(4)} ms`}
          delta={`Invoke-only: ${savedBench.invoke_only_latency_ms.median.toFixed(4)} ms (${savedBench.iterations.toLocaleString()} iters)`}
          accent="fp16"
        />
      </div>

      {/* Deployment Overview + Quantisation Details */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="ga-card-surface rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-base font-semibold text-white">
              <Cpu className="h-4 w-4 text-emerald-400" />
              Deployment Overview
            </h3>
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                deployment.executable_ready
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-rose-500/20 text-rose-300"
              }`}
            >
              {deployment.executable_ready
                ? "Host C++ Simulation Active"
                : "Executable Not Built"}
            </span>
          </div>

          <dl className="grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
              <dt className="text-slate-400">Runtime &amp; Compiler</dt>
              <dd className="mt-1 font-semibold text-white">
                {deployment.runtime.name}
              </dd>
              <dd className="font-mono text-[11px] text-slate-400">
                {deployment.runtime.compiler}
              </dd>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
              <dt className="text-slate-400">Pinned TFLM Commit</dt>
              <dd className="mt-1 font-mono text-xs font-semibold text-emerald-300">
                {deployment.runtime.pinned_commit.slice(0, 12)}
              </dd>
              <dd className="text-[11px] text-slate-400">
                Schema v{deployment.runtime.schema_version} ·{" "}
                {deployment.build_environment.os}
              </dd>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
              <dt className="text-slate-400">Model &amp; FlatBuffer Size</dt>
              <dd className="mt-1 font-mono font-semibold text-white">
                {spec.model_filename}
              </dd>
              <dd className="font-mono text-[11px] text-slate-400">
                {spec.model_binary_bytes.toLocaleString()} B (
                {spec.model_binary_kb.toFixed(2)} KB)
              </dd>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
              <dt className="text-slate-400">Tensor Allocation &amp; Resolver</dt>
              <dd className="mt-1 font-mono font-semibold text-emerald-300">
                {ops.allocate_tensors_status}
              </dd>
              <dd className="font-mono text-[11px] text-slate-400">
                {ops.op_resolver}
              </dd>
            </div>
          </dl>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-200">
                Subgraph Operators ({ops.operator_count} layers)
              </span>
              <span className="text-emerald-300">
                {ops.all_ops_supported
                  ? "All Operators Supported in TFLM Build"
                  : "Unsupported Operator Detected"}
              </span>
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[11px]">
              {ops.subgraph_operators.map((op, idx) => (
                <span
                  key={`${op}-${idx}`}
                  className="rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-emerald-200"
                >
                  #{idx} {op}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Quantisation Details */}
        <div className="ga-card-surface rounded-2xl p-5 space-y-4">
          <h3 className="flex items-center gap-2 text-base font-semibold text-white">
            <HardDrive className="h-4 w-4 text-teal-400" />
            Quantisation Details (Read from TFLM Tensors)
          </h3>
          <p className="text-xs text-slate-400">
            Quantisation parameters are read directly from{" "}
            <code>MicroInterpreter::input(0)</code> and{" "}
            <code>output(0)</code> at runtime (never hardcoded). Test features
            from <code>har_test_samples.npz</code> are already standardised.
          </p>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4 space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400">
                Input Tensor (0)
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Dtype</span>
                <span className="font-mono font-bold text-white">
                  {spec.input_tensor.dtype}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Shape</span>
                <span className="font-mono text-slate-200">
                  [{spec.input_tensor.shape.join(", ")}]
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Buffer Bytes</span>
                <span className="font-mono text-slate-200">
                  {spec.input_tensor.bytes} B
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Scale</span>
                <span className="font-mono text-emerald-300">
                  {spec.input_tensor.scale}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Zero Point</span>
                <span className="font-mono text-emerald-300">
                  {spec.input_tensor.zero_point}
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4 space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-400">
                Output Tensor (0)
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Dtype</span>
                <span className="font-mono font-bold text-white">
                  {spec.output_tensor.dtype}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Shape</span>
                <span className="font-mono text-slate-200">
                  [{spec.output_tensor.shape.join(", ")}]
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Buffer Bytes</span>
                <span className="font-mono text-slate-200">
                  {spec.output_tensor.bytes} B
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Scale</span>
                <span className="font-mono text-teal-300">
                  {spec.output_tensor.scale}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Zero Point</span>
                <span className="font-mono text-teal-300">
                  {spec.output_tensor.zero_point}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 font-mono text-[11px] text-slate-300">
            Input quant: q = clamp(round(x_std / scale) + zp, -128, 127) ·
            Output dequant: score = (int8_out - out_zp) × out_scale
          </div>
        </div>
      </div>

      {/* Tensor Arena Analysis */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-6">
          <ChartPanel
            title="Tensor Arena Capacity vs Actual Usage (Bytes)"
            subtitle="Configured capacity separated from MicroInterpreter used_bytes() & RecordingMicroAllocator head/tail"
            height={280}
          >
            <BarChart data={arenaChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="metric" tick={AXIS_TICK_STYLE} />
              <YAxis tick={AXIS_TICK_STYLE} unit=" B" />
              <Tooltip
                contentStyle={DARK_TOOLTIP_STYLE}
                formatter={(v: number) => [`${v.toLocaleString()} bytes`, "Memory"]}
              />
              <Bar dataKey="bytes" radius={[6, 6, 0, 0]}>
                {arenaChartData.map((item) => (
                  <Cell key={item.metric} fill={item.color} />
                ))}
              </Bar>
            </BarChart>
          </ChartPanel>
        </div>

        <div className="ga-card-surface rounded-2xl p-5 lg:col-span-6 space-y-4">
          <div>
            <h3 className="text-base font-semibold text-white">
              Tensor Arena &amp; RecordingMicroAllocator Breakdown
            </h3>
            <p className="mt-1 text-xs text-slate-400">{mem.scope_note}</p>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-3 font-mono">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
              <div className="font-sans text-[11px] text-slate-400">
                Configured Capacity
              </div>
              <div className="mt-0.5 text-sm font-bold text-blue-300">
                {mem.configured_arena_bytes.toLocaleString()} B
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
              <div className="font-sans text-[11px] text-slate-400">
                Actual Used (TFLM)
              </div>
              <div className="mt-0.5 text-sm font-bold text-emerald-300">
                {mem.actual_arena_used_bytes.toLocaleString()} B
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
              <div className="font-sans text-[11px] text-slate-400">
                Head / Tail (Rec.)
              </div>
              <div className="mt-0.5 text-sm font-bold text-teal-300">
                {mem.head_non_persistent_bytes ?? "—"} /{" "}
                {mem.tail_persistent_bytes ?? "—"} B
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
              <div className="font-sans text-[11px] text-slate-400">
                Rec. Alloc Overhead
              </div>
              <div className="mt-0.5 text-sm font-bold text-amber-300">
                {mem.recording_allocator_overhead_bytes ?? "—"} B
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
              <div className="font-sans text-[11px] text-slate-400">
                Alignment Overhead
              </div>
              <div className="mt-0.5 text-sm font-bold text-slate-200">
                {mem.alignment_padding_overhead_bytes ?? "—"} B
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
              <div className="font-sans text-[11px] text-slate-400">
                I/O Tensor Buffers
              </div>
              <div className="mt-0.5 text-sm font-bold text-slate-200">
                {mem.input_tensor_bytes} / {mem.output_tensor_bytes} B
              </div>
            </div>
          </div>

          {mem.allocation_buckets && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-1.5 pr-3">Recorded Allocation Bucket</th>
                    <th className="py-1.5 px-3 text-right">Requested (B)</th>
                    <th className="py-1.5 px-3 text-right">Used (B)</th>
                    <th className="py-1.5 pl-3 text-right">Count</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                  {Object.entries(mem.allocation_buckets).map(([bucket, rec]) => (
                    <tr key={bucket} className="hover:bg-slate-800/35">
                      <td className="py-1.5 pr-3 font-sans text-slate-300">
                        {bucket}
                      </td>
                      <td className="py-1.5 px-3 text-right">
                        {rec.requested_bytes}
                      </td>
                      <td className="py-1.5 px-3 text-right text-emerald-300">
                        {rec.used_bytes}
                      </td>
                      <td className="py-1.5 pl-3 text-right">{rec.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Interactive Inference */}
      <div className="ga-card-surface rounded-2xl p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-base font-semibold text-white">
              <Database className="h-4 w-4 text-emerald-400" />
              Interactive Host TFLite Micro Inference
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Executes the cached C++ <code>MicroInterpreter</code> worker on
              an official pre-standardised UCI HAR test sample and cross-checks
              against Python INT8 TFLite.
            </p>
          </div>
          <button
            type="button"
            disabled={inferLoading || !deployment.live_inference_ready}
            onClick={() => void handleRunInference()}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
          >
            {inferLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Run TFLite Micro Inference
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Filter by Activity
            </label>
            <select
              value={activityFilter}
              onChange={(e) => setActivityFilter(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              {ACTIVITIES.map((act) => (
                <option key={act} value={act}>
                  {act}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Official UCI HAR Test Sample ({samplesSummary?.total_samples ?? 0}{" "}
              available)
            </label>
            <div className="flex gap-2">
              <select
                value={selectedSampleId}
                onChange={(e) => setSelectedSampleId(Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              >
                {(samplesSummary?.samples ?? []).map((item) => (
                  <option key={item.sample_id} value={item.sample_id}>
                    #{item.sample_id} · {item.activity}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={handleRandomSample}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/50"
              >
                <Shuffle className="h-3.5 w-3.5 text-emerald-400" />
                Random
              </button>
            </div>
          </div>
        </div>

        {inferError && (
          <ErrorBanner title="TFLite Micro Inference Error" message={inferError} />
        )}

        {inferResult && (
          <div className="space-y-4 border-t border-slate-800 pt-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="TFLite Micro Prediction"
                value={inferResult.tflm_prediction.predicted_label}
                delta={`Score: ${(inferResult.tflm_prediction.confidence * 100).toFixed(2)}% (sum ${inferResult.tflm_prediction.raw_score_sum.toFixed(4)})`}
                accent="int8"
              />
              <MetricCard
                label="Actual Ground Truth"
                value={inferResult.input_metadata.true_label ?? "N/A"}
                delta={`Sample #${inferResult.input_metadata.sample_id ?? selectedSampleId} · ${
                  inferResult.tflm_prediction.predicted_label ===
                  inferResult.input_metadata.true_label
                    ? "Correct"
                    : "Misclassified"
                }`}
                accent="teal"
              />
              <MetricCard
                label="Host TFLM Latency"
                value={`${inferResult.tflm_prediction.end_to_end_ms.toFixed(4)} ms`}
                delta={`Invoke: ${inferResult.tflm_prediction.invoke_ms.toFixed(4)} ms · Q+DQ: ${(inferResult.tflm_prediction.quantize_ms + inferResult.tflm_prediction.dequantize_ms).toFixed(4)} ms`}
                accent="fp32"
              />
              <MetricCard
                label="Python INT8 Cross-Check"
                value={inferResult.agreement_with_python_int8 ? "MATCH" : "DIFF"}
                delta={`Py INT8: ${inferResult.python_int8_reference.predicted_label} (${(inferResult.python_int8_reference.confidence * 100).toFixed(2)}%)`}
                accent={inferResult.agreement_with_python_int8 ? "int8" : "fp16"}
                icon={
                  inferResult.agreement_with_python_int8 ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  ) : (
                    <XCircle className="h-4 w-4 text-rose-400" />
                  )
                }
              />
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-8">
                <ChartPanel
                  title="TFLite Micro Dequantized Output Scores (%)"
                  subtitle="Computed from INT8 output tensor bytes using actual scale and zero_point"
                  height={250}
                >
                  <BarChart
                    data={inferScoresData}
                    layout="vertical"
                    margin={{ top: 5, right: 25, left: 130, bottom: 5 }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="#1e293b"
                      horizontal={false}
                    />
                    <XAxis
                      type="number"
                      domain={[0, 100]}
                      tick={AXIS_TICK_STYLE}
                      unit="%"
                    />
                    <YAxis
                      type="category"
                      dataKey="activity"
                      tick={AXIS_TICK_STYLE}
                      width={125}
                    />
                    <Tooltip
                      contentStyle={DARK_TOOLTIP_STYLE}
                      formatter={(v: number) => [`${v.toFixed(2)}%`, "Score"]}
                    />
                    <Bar dataKey="pct" radius={[0, 6, 6, 0]}>
                      {inferScoresData.map((entry) => (
                        <Cell
                          key={entry.activity}
                          fill={
                            entry.activity ===
                            inferResult.tflm_prediction.predicted_label
                              ? "#10b981"
                              : "#334155"
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ChartPanel>
              </div>

              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 lg:col-span-4 space-y-2 text-xs">
                <div className="font-semibold text-white">
                  Raw INT8 Output Tensor Values
                </div>
                <p className="text-[11px] text-slate-400">
                  Signed <code>int8_t</code> outputs before dequantization:
                </p>
                <div className="space-y-1.5 font-mono">
                  {spec.class_names.map((cls, i) => (
                    <div
                      key={cls}
                      className="flex justify-between border-b border-slate-800/70 pb-1"
                    >
                      <span className="text-slate-300">{cls}</span>
                      <span className="text-emerald-300">
                        {inferResult.tflm_prediction.raw_int8_output[i]} →{" "}
                        {(inferResult.tflm_prediction.scores[i] * 100).toFixed(
                          2
                        )}
                        %
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Benchmark Dashboard */}
      <div className="ga-card-surface rounded-2xl p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white">
              Host C++ TFLite Micro Benchmark Dashboard
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              {activeBenchStats.scope_note}
            </p>
          </div>
          <button
            type="button"
            disabled={benchLoading || !deployment.executable_ready}
            onClick={() => void handleRunLiveBenchmark()}
            className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-teal-400 disabled:opacity-50"
          >
            {benchLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Run Live Host TFLM Benchmark
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <label className="block text-xs text-slate-300">
            Warm-up inferences:{" "}
            <strong className="font-mono">{warmupRuns}</strong>
            <input
              type="range"
              min={20}
              max={300}
              step={20}
              value={warmupRuns}
              onChange={(e) => setWarmupRuns(Number(e.target.value))}
              className="mt-1 w-full accent-emerald-500"
            />
          </label>
          <label className="block text-xs text-slate-300">
            Measured inferences:{" "}
            <strong className="font-mono">{iterations}</strong>
            <input
              type="range"
              min={100}
              max={2947}
              step={100}
              value={iterations}
              onChange={(e) => setIterations(Number(e.target.value))}
              className="mt-1 w-full accent-emerald-500"
            />
          </label>
        </div>

        {benchError && (
          <ErrorBanner title="Host TFLM Benchmark Error" message={benchError} />
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-6">
            <ChartPanel
              title={
                liveBench
                  ? "Live Host TFLM Latency Summary (ms)"
                  : "Saved Host TFLM Latency Summary (ms)"
              }
              subtitle={`Clock: std::chrono::steady_clock · Init: ${activeBenchStats.init_ms.toFixed(4)} ms · Alloc: ${activeBenchStats.alloc_ms.toFixed(4)} ms`}
              height={260}
            >
              <BarChart data={benchChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="stat" tick={AXIS_TICK_STYLE} />
                <YAxis tick={AXIS_TICK_STYLE} unit=" ms" />
                <Tooltip contentStyle={DARK_TOOLTIP_STYLE} />
                <Legend />
                <Bar
                  dataKey="e2e"
                  name="End-to-End (Quant + Invoke + Dequant)"
                  fill="#10b981"
                  radius={[5, 5, 0, 0]}
                />
                <Bar
                  dataKey="invoke"
                  name="Invoke-Only (ms)"
                  fill="#3b82f6"
                  radius={[5, 5, 0, 0]}
                />
              </BarChart>
            </ChartPanel>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 lg:col-span-6 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-white">
                {liveBench
                  ? `Live Run (${liveBench.iterations.toLocaleString()} iterations)`
                  : `Saved Baseline Run (${savedBench.iterations.toLocaleString()} iterations)`}
              </span>
              <span className="font-mono text-emerald-300">
                OK: {activeBenchStats.successful_inferences} · Failed:{" "}
                {activeBenchStats.failed_inferences}
              </span>
            </div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-3">Metric</th>
                  <th className="py-1.5 px-3">End-to-End (ms)</th>
                  <th className="py-1.5 pl-3">Invoke-Only (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
                {(
                  [
                    ["Mean", "mean"],
                    ["Median", "median"],
                    ["Minimum", "min"],
                    ["Maximum", "max"],
                    ["Std Dev", "std"],
                  ] as const
                ).map(([label, key]) => (
                  <tr key={key}>
                    <td className="py-1.5 pr-3 font-sans text-slate-300">
                      {label}
                    </td>
                    <td className="py-1.5 px-3 text-emerald-300">
                      {activeBenchStats.end_to_end_latency_ms[key].toFixed(4)}
                    </td>
                    <td className="py-1.5 pl-3 text-blue-300">
                      {activeBenchStats.invoke_only_latency_ms[key].toFixed(4)}
                    </td>
                  </tr>
                ))}
                <tr>
                  <td className="py-1.5 pr-3 font-sans text-slate-300">
                    Init / Alloc (ms)
                  </td>
                  <td colSpan={2} className="py-1.5 pl-3 text-teal-300">
                    Init: {activeBenchStats.init_ms.toFixed(4)} ms · Alloc:{" "}
                    {activeBenchStats.alloc_ms.toFixed(4)} ms · Warm-up:{" "}
                    {activeBenchStats.warmup_runs}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Runtime Validation */}
      <div className="ga-card-surface rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white">
              Runtime Validation: C++ TFLite Micro vs Python INT8 TFLite (n=
              {val.samples_evaluated.toLocaleString()})
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              All {val.samples_evaluated.toLocaleString()} pre-standardised UCI
              HAR test samples executed through both Python INT8 TFLite and C++
              TFLite Micro.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 font-mono text-xs">
            <span className="rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-3 py-1 text-emerald-300">
              Agreement: {val.prediction_agreement_count}/
              {val.samples_evaluated} ({val.prediction_agreement_pct.toFixed(2)}
              %)
            </span>
            <span className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1 text-slate-300">
              Mismatches: {val.mismatch_count}
            </span>
            <span className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1 text-slate-300">
              Max score diff: {val.max_output_score_diff.toFixed(6)} (mean{" "}
              {val.mean_output_score_diff.toExponential(2)})
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-center font-mono text-xs">
            <thead>
              <tr className="text-slate-400">
                <th className="p-2 text-left">True \ TFLM Pred</th>
                {val.confusion_matrix.labels.map((lbl) => (
                  <th key={lbl} className="p-2 text-[10px]">
                    {lbl.replace("WALKING_", "W_")}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {val.confusion_matrix.labels.map((rowLbl, rIdx) => (
                <tr key={rowLbl}>
                  <td className="p-2 text-left font-sans text-xs font-semibold text-slate-200">
                    {rowLbl}
                  </td>
                  {cmCounts[rIdx].map((count, cIdx) => {
                    const intensity = Math.min(1, count / cmMax);
                    const isDiag = rIdx === cIdx;
                    const bg = isDiag
                      ? `rgba(16, 185, 129, ${0.15 + intensity * 0.65})`
                      : count > 0
                      ? `rgba(245, 158, 11, ${0.12 + intensity * 0.55})`
                      : "rgba(15, 23, 42, 0.5)";
                    return (
                      <td
                        key={`${rowLbl}-${cIdx}`}
                        className="border border-slate-800/80 p-2.5 text-slate-100"
                        style={{ backgroundColor: bg }}
                      >
                        {count}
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
  );
}
