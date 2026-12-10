import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Info } from "lucide-react";
import type { BatchBenchmarkingResponse, Precision } from "@/types";
import { PRECISION_COLORS } from "@/lib/utils";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "@/components/ComparisonChart";

interface BatchBenchmarkingProps {
  batching: BatchBenchmarkingResponse;
}

const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];

export function BatchBenchmarking({ batching }: BatchBenchmarkingProps) {
  const latencyChartData = batching.batch_sizes.map((bs) => {
    const row: Record<string, number | string> = { batchSize: `B=${bs}` };
    for (const p of PRECISIONS) {
      const found = batching.results.find(
        (r) => r.model === p && r.batch_size === bs
      );
      if (found) row[p] = Number(found.median_latency_per_sample_ms.toFixed(5));
    }
    return row;
  });

  const throughputChartData = batching.batch_sizes.map((bs) => {
    const row: Record<string, number | string> = { batchSize: `B=${bs}` };
    for (const p of PRECISIONS) {
      const found = batching.results.find(
        (r) => r.model === p && r.batch_size === bs
      );
      if (found) row[p] = Math.round(found.throughput_sps);
    }
    return row;
  });

  const memoryChartData = batching.batch_sizes.map((bs) => {
    const row: Record<string, number | string> = { batchSize: `B=${bs}` };
    for (const p of PRECISIONS) {
      const found = batching.results.find(
        (r) => r.model === p && r.batch_size === bs
      );
      if (found) {
        row[p] = Number(
          found.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)
        );
      }
    }
    return row;
  });

  return (
    <div className="space-y-6">
      <Header
        title="Batch Size Benchmarking (1 → 64)"
        subtitle="Amortised per-sample latency, batch throughput, and estimated runtime tensor memory across batch sizes 1, 8, 16, 32, and 64 on 1,024 official test windows."
        badges={[
          "Batch Sizes: 1, 8, 16, 32, 64",
          "5 Rotating Rounds",
          "Host CPU (1 Thread)",
        ]}
      />

      <div className="rounded-2xl border border-teal-500/35 bg-teal-950/25 p-4 text-xs leading-relaxed text-teal-100">
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" />
          <div>
            <strong>Batch Throughput vs Single-Sample Latency:</strong> {batching.note}{" "}
            For real-time TinyML devices, <strong>Batch-1</strong> matters most because windows arrive sequentially—waiting to buffer 64 windows delays prediction and increases tensor memory.
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {PRECISIONS.map((p) => {
          const s = batching.summary_by_model[p];
          const accent = p.toLowerCase() as "fp32" | "fp16" | "int8";
          return (
            <MetricCard
              key={p}
              label={`${p} Batch 1 → ${s.batch_max_size}`}
              value={`${s.best_throughput_sps.toLocaleString(undefined, { maximumFractionDigits: 0 })} /s`}
              delta={`B=1: ${s.batch1_median_ms.toFixed(4)} ms → B=64: ${s.batch_max_median_ms.toFixed(4)} ms (${s.throughput_gain_vs_batch1.toFixed(2)}x gain)`}
              accent={accent}
            />
          );
        })}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ChartPanel
          title="Amortised Median Latency per Sample (ms)"
          subtitle="Batch latency ÷ batch size (lower is faster throughput, not single-window latency)"
        >
          <LineChart data={latencyChartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="batchSize" tick={AXIS_TICK_STYLE} />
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

        <ChartPanel
          title="Batch Throughput vs Batch Size (samples/s)"
          subtitle="Windows processed per second across 1,024 test samples"
        >
          <LineChart data={throughputChartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="batchSize" tick={AXIS_TICK_STYLE} />
            <YAxis tick={AXIS_TICK_STYLE} />
            <Tooltip
              contentStyle={DARK_TOOLTIP_STYLE}
              formatter={(v: number) => [`${v.toLocaleString()} samples/s`]}
            />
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
      </div>

      <ChartPanel
        title="Estimated Peak Live Runtime Tensor Memory vs Batch Size (KB)"
        subtitle="FP16 includes 724.3 KB of dequantized float32 weight copies even at batch size 1"
        height={280}
      >
        <LineChart data={memoryChartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="batchSize" tick={AXIS_TICK_STYLE} />
          <YAxis tick={AXIS_TICK_STYLE} unit=" KB" />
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
        <h3 className="text-base font-semibold text-white">
          Complete Batch-Size Sweep Table (`batch_size_results.csv`)
        </h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 px-3">Batch</th>
                <th className="py-2 px-3">Amortised Med (ms)</th>
                <th className="py-2 px-3">Whole-Batch Med (ms)</th>
                <th className="py-2 px-3">P95 Batch (ms)</th>
                <th className="py-2 px-3">Throughput (sps)</th>
                <th className="py-2 pl-3">Est. Tensor Mem (KB)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {batching.results.map((r) => (
                <tr key={`${r.model}-${r.batch_size}`} className="hover:bg-slate-800/35">
                  <td className="py-2 pr-3 font-bold text-white">{r.model}</td>
                  <td className="py-2 px-3">{r.batch_size}</td>
                  <td className="py-2 px-3">{r.median_latency_per_sample_ms.toFixed(4)}</td>
                  <td className="py-2 px-3">{r.median_batch_latency_ms.toFixed(4)}</td>
                  <td className="py-2 px-3">{r.p95_batch_latency_ms.toFixed(4)}</td>
                  <td className="py-2 px-3 text-emerald-300">
                    {Math.round(r.throughput_sps).toLocaleString()}
                  </td>
                  <td className="py-2 pl-3">
                    {r.estimated_peak_live_runtime_tensor_memory_kb.toFixed(2)}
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
