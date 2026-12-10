import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CheckCircle2, XCircle } from "lucide-react";
import type { PredictionOutput } from "@/types";
import { PRECISION_COLORS } from "@/lib/utils";
import {
  AXIS_TICK_STYLE,
  ChartPanel,
  DARK_TOOLTIP_STYLE,
} from "./ComparisonChart";
import { MetricCard } from "./MetricCard";

interface PredictionResultProps {
  prediction: PredictionOutput;
  trueLabel?: string | null;
  sourceLabel?: string;
}

export function PredictionResultView({
  prediction,
  trueLabel,
  sourceLabel,
}: PredictionResultProps) {
  const probData = Object.entries(prediction.probabilities_by_class)
    .map(([activity, prob]) => ({
      activity,
      probability: Number((prob * 100).toFixed(2)),
    }))
    .sort((a, b) => a.probability - b.probability);

  const isMatch =
    trueLabel != null &&
    trueLabel.toUpperCase() === prediction.predicted_label.toUpperCase();

  const accent = prediction.precision.toLowerCase() as "fp32" | "fp16" | "int8";

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label={`Predicted Activity (${prediction.precision})`}
          value={prediction.predicted_label}
          delta={`Class index ${prediction.predicted_index}`}
          accent={accent}
        />
        <MetricCard
          label="Prediction Confidence"
          value={`${(prediction.confidence * 100).toFixed(2)}%`}
          delta={`Raw probability sum: ${prediction.raw_probability_sum.toFixed(4)}`}
          accent="teal"
        />
        <MetricCard
          label="End-to-End Latency"
          value={`${prediction.end_to_end_ms.toFixed(4)} ms`}
          delta={`Invoke-only: ${prediction.invoke_only_ms.toFixed(4)} ms`}
          accent={accent}
        />
        {trueLabel ? (
          <MetricCard
            label="Ground Truth Check"
            value={isMatch ? "MATCH" : "MISMATCH"}
            delta={`True label: ${trueLabel}`}
            accent={isMatch ? "int8" : "fp16"}
            icon={
              isMatch ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              ) : (
                <XCircle className="h-4 w-4 text-rose-400" />
              )
            }
          />
        ) : (
          <MetricCard
            label="Tensor Types"
            value={`${prediction.input_dtype} → ${prediction.output_dtype}`}
            delta={sourceLabel ?? "Custom 561-feature input"}
            accent="slate"
          />
        )}
      </div>

      <ChartPanel
        title={`${prediction.precision} Class Probability Distribution`}
        subtitle="Softmax probabilities across all 6 UCI HAR human activity classes"
        height={290}
      >
        <BarChart
          data={probData}
          layout="vertical"
          margin={{ top: 5, right: 30, left: 130, bottom: 5 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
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
            formatter={(value: number) => [`${value.toFixed(2)}%`, "Probability"]}
          />
          <Bar dataKey="probability" radius={[0, 6, 6, 0]}>
            {probData.map((entry) => (
              <Cell
                key={entry.activity}
                fill={
                  entry.activity === prediction.predicted_label
                    ? PRECISION_COLORS[prediction.precision]
                    : "#334155"
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ChartPanel>
    </div>
  );
}
