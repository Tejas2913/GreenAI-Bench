import { AlertTriangle, Cpu, Leaf, Radio, ShieldCheck } from "lucide-react";
import type { EvaluationSuiteResponse, MetricsPayload } from "@/types";
import { Header } from "@/components/Header";
import { MetricCard } from "@/components/MetricCard";

interface SDG13Props {
  metrics: MetricsPayload;
  evaluation: EvaluationSuiteResponse;
}

export function SDG13({ metrics, evaluation }: SDG13Props) {
  const fp32 = metrics.models.FP32;
  const fp16 = metrics.models.FP16;
  const int8 = metrics.models.INT8;

  const weightCutPct =
    fp32.weight_storage_kb > 0
      ? ((fp32.weight_storage_kb - int8.weight_storage_kb) / fp32.weight_storage_kb) * 100
      : 0;
  const weightRatio =
    int8.weight_storage_kb > 0 ? fp32.weight_storage_kb / int8.weight_storage_kb : 0;
  const testSampleCount = evaluation.confusion_matrices.FP32.counts
    .flat()
    .reduce((sum, count) => sum + count, 0);

  return (
    <div className="space-y-6">
      <Header
        title="Green AI & SDG 13: Climate Action"
        subtitle="Evaluating how quantization supports sustainable edge AI—while separating directly measured efficiency proxies from unverified electricity or carbon claims."
        badges={[
          "UN SDG 13 – Climate Action",
          "Scientific Honesty",
          "Edge & TinyML Sustainability",
        ]}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="INT8 File Size"
          value={`${int8.size_kb.toFixed(1)} KB`}
          delta={`-${int8.size_reduction_pct.toFixed(1)}% vs FP32 (${fp32.size_kb.toFixed(1)} KB)`}
          accent="int8"
        />
        <MetricCard
          label="Weight Memory Cut"
          value={`${weightCutPct.toFixed(1)}%`}
          delta={`${fp32.weight_storage_kb} KB → ${int8.weight_storage_kb} KB`}
          accent="teal"
        />
        <MetricCard
          label="Accuracy Impact"
          value={`${int8.accuracy_diff_pp >= 0 ? "+" : ""}${int8.accuracy_diff_pp.toFixed(3)} pp`}
          delta="Zero net accuracy degradation"
          accent="fp32"
        />
        <MetricCard
          label="Measured Energy (mJ)"
          value={int8.energy_consumption}
          delta="No wattage meter in Colab VM"
          accent="fp16"
        />
      </div>

      <div className="rounded-2xl border border-amber-500/40 bg-amber-950/30 p-5">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div>
            <h3 className="text-sm font-bold text-amber-200">
              Strict Scientific Honesty: Model Size Reduction ≠ Verified Energy Reduction
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-amber-100/90">
              Actual electricity consumption (millijoules/inference) and carbon emissions (gCO₂e) were{" "}
              <strong>not measured</strong> in our Google Colab experiments because shared virtual machines lack physical power sensors.{" "}
              <strong>A {int8.size_reduction_pct.toFixed(1)}% reduction in model file size does NOT automatically equal a {int8.size_reduction_pct.toFixed(1)}% reduction in energy use.</strong>{" "}
              Multiplying runtime by an assumed TDP wattage would fabricate an estimate rather than report a measurement.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="ga-card-surface rounded-2xl p-6 space-y-4">
          <h3 className="flex items-center gap-2 text-base font-semibold text-white">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            Directly Measured Experimental Proxies
          </h3>
          <ul className="space-y-2.5 text-xs leading-relaxed text-slate-300">
            <li>
              <strong className="text-white">Storage Compression:</strong> File size shrinks from{" "}
              <code>{fp32.size_kb.toFixed(1)} KB</code> (FP32) to{" "}
              <code>{fp16.size_kb.toFixed(1)} KB</code> (FP16, -{fp16.size_reduction_pct.toFixed(1)}%) and{" "}
              <code>{int8.size_kb.toFixed(1)} KB</code> (INT8, -{int8.size_reduction_pct.toFixed(1)}%).
            </li>
            <li>
              <strong className="text-white">Weight Matrix Memory:</strong> Reduced{" "}
              <code>{weightRatio.toFixed(1)}x</code> ({weightCutPct.toFixed(1)}% cut) from{" "}
              <code>{fp32.weight_storage_kb} KB</code> to <code>{int8.weight_storage_kb} KB</code>.
            </li>
            <li>
              <strong className="text-white">Predictive Parity:</strong> All three formats retained{" "}
              <code>{fp32.accuracy_pct.toFixed(2)}%</code> accuracy on{" "}
              {testSampleCount.toLocaleString()} test windows.
            </li>
            <li>
              <strong className="text-white">MAC Invariance:</strong> All variants execute{" "}
              <code>{fp32.macs_per_inference.toLocaleString()}</code> multiply-accumulate operations per inference; only numeric bit-width changes.
            </li>
          </ul>
        </div>

        <div className="ga-card-surface rounded-2xl p-6 space-y-4">
          <h3 className="flex items-center gap-2 text-base font-semibold text-white">
            <Leaf className="h-4 w-4 text-teal-400" />
            Potential Sustainability Benefits (Hardware-Dependent)
          </h3>
          <div className="space-y-3 text-xs leading-relaxed text-slate-300">
            <div className="flex gap-3">
              <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              <div>
                <strong className="text-white">Resource-Constrained Edge Hardware:</strong>{" "}
                Full-integer INT8 models eliminate floating-point unit (FPU) requirements and fit within tight microcontroller SRAM/flash budgets.
              </div>
            </div>
            <div className="flex gap-3">
              <Radio className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" />
              <div>
                <strong className="text-white">Lower Data Transfer &amp; Cloud Offloading:</strong>{" "}
                Running {int8.size_kb.toFixed(1)} KB models locally on wearables avoids continuous wireless streaming to energy-intensive data centers and cuts OTA update bandwidth.
              </div>
            </div>
            <div className="flex gap-3">
              <Leaf className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              <div>
                <strong className="text-white">Extending Device Lifespans:</strong>{" "}
                Lightweight models let older consumer devices execute modern ML workloads without hardware upgrades, helping curb electronic waste.
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="ga-card-surface rounded-2xl p-6">
        <h3 className="text-base font-semibold text-white">
          Protocol for Physical Energy Measurement in Future Edge Work
        </h3>
        <ol className="mt-3 list-decimal space-y-1.5 pl-5 text-xs leading-relaxed text-slate-300">
          <li>
            Deploy <code>har_fp32.tflite</code>, <code>har_fp16.tflite</code>, and <code>har_int8.tflite</code> onto dedicated edge hardware (e.g., Raspberry Pi, Android smartphone, or ARM Cortex-M MCU).
          </li>
          <li>
            Connect a calibrated inline power analyzer (e.g., INA219/INA226, Nordic Power Profiler Kit II, or Monsoon Power Monitor).
          </li>
          <li>
            Lock CPU frequency, pause unrelated background services, and measure idle baseline power <code>P_idle</code>.
          </li>
          <li>
            Run <code>N</code> inferences over at least 30 seconds, recording active power <code>P_active</code> and duration <code>T</code>, then compute{" "}
            <code>E_inference = (P_active - P_idle) × T / N</code>.
          </li>
        </ol>
      </div>

      {evaluation.experiment_summary?.note && (
        <div className="rounded-2xl border border-slate-700/80 bg-slate-900/70 p-4 text-xs leading-relaxed text-slate-300">
          <strong className="text-white">Authoritative Experiment Scope Note (`experiment_summary.json`):</strong>{" "}
          {evaluation.experiment_summary.note}
        </div>
      )}

      {metrics.updated_research_summary && (
        <div className="ga-card-surface rounded-2xl p-6">
          <h3 className="text-base font-semibold text-white">
            Exported Final Research Summary (`updated_research_summary.txt`)
          </h3>
          <pre className="mt-3 max-h-96 overflow-y-auto whitespace-pre-wrap rounded-xl border border-slate-800 bg-slate-950/70 p-4 font-mono text-[11px] leading-relaxed text-slate-300">
            {metrics.updated_research_summary}
          </pre>
        </div>
      )}
    </div>
  );
}
