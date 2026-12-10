import { useState } from "react";
import { AlertTriangle, CheckCircle2, Info, ShieldAlert } from "lucide-react";
import type { DeploymentCompatibilityResponse, Precision } from "@/types";
import { PRECISION_COLORS } from "@/lib/utils";
import { Header } from "@/components/Header";

interface DeploymentCompatibilityProps {
  deployment: DeploymentCompatibilityResponse;
}

const PRECISIONS: Precision[] = ["FP32", "FP16", "INT8"];

function classificationBadge(cls: string) {
  if (cls.toLowerCase().includes("potential compatibility limitations")) {
    return {
      style: "border-rose-500/40 bg-rose-500/15 text-rose-300",
      icon: <ShieldAlert className="h-3.5 w-3.5 shrink-0" />,
    };
  }
  if (cls.toLowerCase().includes("additional implementation")) {
    return {
      style: "border-amber-500/40 bg-amber-500/15 text-amber-300",
      icon: <AlertTriangle className="h-3.5 w-3.5 shrink-0" />,
    };
  }
  return {
    style: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
    icon: <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />,
  };
}

export function DeploymentCompatibility({
  deployment,
}: DeploymentCompatibilityProps) {
  const [selectedOpModel, setSelectedOpModel] = useState<Precision | "ALL">("ALL");

  const filteredOps =
    selectedOpModel === "ALL"
      ? deployment.operators
      : deployment.operators.filter((op) => op.model === selectedOpModel);

  return (
    <div className="space-y-6">
      <Header
        title="TinyML Deployment Compatibility"
        subtitle="Static software inspection of exported TFLite flatbuffers, tensor quantization, dynamic dimensions, and TensorFlow Lite Micro (TFLM) operator considerations."
        badges={[
          `Analysis: ${deployment.analysis_type}`,
          `TensorFlow ${deployment.tensorflow_version}`,
          "No Microcontroller Hardware Executed",
        ]}
      />

      <div className="rounded-2xl border border-amber-500/40 bg-amber-950/30 p-4 text-xs leading-relaxed text-amber-100">
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <strong>Software-Only Static Inspection:</strong> These findings come from inspecting the{" "}
            <code>.tflite</code> graphs in Python/TensorFlow ({deployment.tensorflow_version}). No model was flashed to or executed on an ESP32, Arduino, or ARM Cortex-M microcontroller. Target C++ TFLM builds must verify registered kernels, static batch-1 shapes, and real arena RAM.
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {PRECISIONS.map((p) => {
          const rep = deployment.models[p];
          const badge = classificationBadge(rep.classification);
          return (
            <div
              key={p}
              className="ga-card-surface flex flex-col rounded-2xl border-t-4 p-5"
              style={{ borderTopColor: PRECISION_COLORS[p] }}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className="rounded-md px-2.5 py-0.5 font-mono text-xs font-bold text-slate-950"
                  style={{ backgroundColor: PRECISION_COLORS[p] }}
                >
                  {p}
                </span>
                <span className="font-mono text-xs text-slate-400">
                  {rep.operator_count} ops · {rep.tensor_dtypes.join(", ")}
                </span>
              </div>

              <div
                className={`mt-3 inline-flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-semibold ${badge.style}`}
              >
                {badge.icon}
                <span>{rep.classification}</span>
              </div>

              <div className="mt-4 space-y-2.5 rounded-xl border border-slate-800 bg-slate-900/65 p-3 font-mono text-xs">
                <div>
                  <span className="text-[11px] text-slate-500">Input Tensor</span>
                  <div className="text-slate-200">
                    {rep.input.dtype} · shape [{rep.input.shape.join(", ")}] · sig [{rep.input.shape_signature.join(", ")}]
                  </div>
                  {rep.input.scales.length > 0 && (
                    <div className="text-emerald-300">
                      scale={rep.input.scales[0].toFixed(8)}, zp={rep.input.zero_points[0]}
                    </div>
                  )}
                </div>
                <div>
                  <span className="text-[11px] text-slate-500">Output Tensor</span>
                  <div className="text-slate-200">
                    {rep.output.dtype} · shape [{rep.output.shape.join(", ")}] · sig [{rep.output.shape_signature.join(", ")}]
                  </div>
                  {rep.output.scales.length > 0 && (
                    <div className="text-emerald-300">
                      scale={rep.output.scales[0].toFixed(8)}, zp={rep.output.zero_points[0]}
                    </div>
                  )}
                </div>
                <div>
                  <span className="text-[11px] text-slate-500">Operators</span>
                  <div className="text-slate-200">{rep.operators.join(" → ")}</div>
                </div>
              </div>

              <div className="mt-4 flex-1">
                <div className="text-xs font-semibold text-slate-300">
                  Static Limitations &amp; Considerations ({rep.tensors_with_dynamic_dimension.length} dynamic tensors)
                </div>
                <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-400">
                  {rep.limitations.map((lim) => (
                    <li key={lim}>{lim}</li>
                  ))}
                </ul>
              </div>
            </div>
          );
        })}
      </div>

      <div className="ga-card-surface rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white">
              Operator-by-Operator Graph Analysis (`operator_analysis.csv`)
            </h3>
            <p className="text-xs text-slate-400">
              Every operator in the exported TFLite flatbuffers (without XNNPACK delegate rewriting)
            </p>
          </div>
          <div className="inline-flex rounded-xl border border-slate-700 bg-slate-900 p-1 text-xs font-semibold">
            {(["ALL", "FP32", "FP16", "INT8"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setSelectedOpModel(m)}
                className={`rounded-lg px-3 py-1.5 font-mono transition ${
                  selectedOpModel === m
                    ? "bg-emerald-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 max-h-96 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-[#10161e]">
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 px-3">Pos</th>
                <th className="py-2 px-3">Operator</th>
                <th className="py-2 px-3">Input Types</th>
                <th className="py-2 px-3">Output Types</th>
                <th className="py-2 pl-3">TFLM Compatibility Note</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {filteredOps.map((op) => {
                const isUnsupported = op.note.toLowerCase().includes("unsupported");
                return (
                  <tr key={`${op.model}-${op.position}`} className="hover:bg-slate-800/35">
                    <td className="py-2 pr-3 font-bold">{op.model}</td>
                    <td className="py-2 px-3 text-slate-400">{op.position}</td>
                    <td className="py-2 px-3 text-emerald-300">{op.operator}</td>
                    <td className="py-2 px-3">{op.input_types}</td>
                    <td className="py-2 px-3">{op.output_types}</td>
                    <td
                      className={`py-2 pl-3 font-sans ${
                        isUnsupported ? "font-semibold text-rose-300" : "text-slate-300"
                      }`}
                    >
                      {op.note}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
