import { useEffect, useState } from "react";
import {
  Database,
  Download,
  FileSpreadsheet,
  Loader2,
  Shuffle,
  Upload,
} from "lucide-react";
import {
  fetchSamples,
  getCsvTemplateUrl,
  prepareOfficialSamples,
} from "@/services/api";
import type { SampleListItem, SamplesSummaryResponse } from "@/types";
import { formatApiError } from "@/lib/utils";
import { ErrorBanner } from "./LoadingState";

export type InputMode = "uci" | "csv";
export type ScalingMode = "auto" | "raw" | "standardized";

export interface SelectedInputPayload {
  mode: InputMode;
  sampleId?: number;
  csvFile?: File;
  scalingMode: ScalingMode;
  rowIndex: number;
}

interface SampleSelectorProps {
  onRun: (payload: SelectedInputPayload) => void;
  loading: boolean;
  actionLabel: string;
  externalSampleId?: number | null;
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

export function SampleSelector({
  onRun,
  loading,
  actionLabel,
  externalSampleId,
}: SampleSelectorProps) {
  const [mode, setMode] = useState<InputMode>("uci");
  const [summary, setSummary] = useState<SamplesSummaryResponse | null>(null);
  const [activityFilter, setActivityFilter] = useState<string>("ALL");
  const [samples, setSamples] = useState<SampleListItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<number>(0);
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [scalingMode, setScalingMode] = useState<ScalingMode>("auto");
  const [rowIndex, setRowIndex] = useState<number>(0);
  const [loadingSamples, setLoadingSamples] = useState<boolean>(true);
  const [preparingDataset, setPreparingDataset] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadSampleList = async (activity: string) => {
    setLoadingSamples(true);
    setError(null);
    try {
      const resp = await fetchSamples({
        activity: activity === "ALL" ? undefined : activity,
        limit: 2947,
      });
      setSummary(resp);
      setSamples(resp.samples);
      if (resp.available && resp.samples.length > 0) {
        setSelectedSampleId((prev) =>
          resp.samples.some((s) => s.sample_id === prev)
            ? prev
            : resp.samples[0].sample_id
        );
      }
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoadingSamples(false);
    }
  };

  useEffect(() => {
    void loadSampleList(activityFilter);
  }, [activityFilter]);

  useEffect(() => {
    if (externalSampleId != null) {
      setMode("uci");
      setActivityFilter("ALL");
      setSelectedSampleId(externalSampleId);
    }
  }, [externalSampleId]);

  const handlePrepareDataset = async () => {
    setPreparingDataset(true);
    setError(null);
    try {
      await prepareOfficialSamples();
      await loadSampleList(activityFilter);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setPreparingDataset(false);
    }
  };

  const handleRandomSample = () => {
    if (samples.length === 0) return;
    const pick = samples[Math.floor(Math.random() * samples.length)];
    setSelectedSampleId(pick.sample_id);
  };

  const selectedMeta = samples.find((s) => s.sample_id === selectedSampleId);

  const canSubmit =
    !loading &&
    ((mode === "uci" && Boolean(summary?.available)) ||
      (mode === "csv" && csvFile !== null));

  return (
    <div className="ga-card-surface rounded-2xl p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-white">
            1. Select Input Data (561 UCI HAR Features)
          </h3>
          <p className="text-xs text-slate-400">
            Choose an official preprocessed test window from{" "}
            <code className="text-emerald-300">har_test_samples.npz</code> or upload a custom 561-feature CSV.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-700/80 bg-slate-900/90 p-1">
          <button
            type="button"
            onClick={() => setMode("uci")}
            className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              mode === "uci"
                ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Official Test Sample
          </button>
          <button
            type="button"
            onClick={() => setMode("csv")}
            className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              mode === "csv"
                ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <FileSpreadsheet className="h-3.5 w-3.5" />
            Upload Custom CSV
          </button>
        </div>
      </div>

      {error && (
        <ErrorBanner title="Dataset / Input Error" message={error} />
      )}

      {mode === "uci" ? (
        loadingSamples ? (
          <div className="flex items-center gap-2 py-4 text-xs text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
            Checking local official test samples...
          </div>
        ) : summary?.available ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
            <div className="md:col-span-4">
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Filter by Ground-Truth Activity
              </label>
              <select
                value={activityFilter}
                onChange={(e) => setActivityFilter(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
              >
                {ACTIVITIES.map((act) => (
                  <option key={act} value={act}>
                    {act === "ALL"
                      ? `All Activities (${summary.total_samples})`
                      : `${act} (${summary.class_counts[act] ?? 0})`}
                  </option>
                ))}
              </select>
            </div>

            <div className="md:col-span-5">
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Test Window ID ({samples.length} matching)
              </label>
              <div className="flex gap-2">
                <select
                  value={selectedSampleId}
                  onChange={(e) => setSelectedSampleId(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
                >
                  {samples.map((s) => (
                    <option key={s.sample_id} value={s.sample_id}>
                      #{s.sample_id}
                      {s.subject != null ? ` · Subject ${s.subject}` : ""} · {s.activity}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={handleRandomSample}
                  title="Pick random test sample"
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700"
                >
                  <Shuffle className="h-3.5 w-3.5" />
                  Random
                </button>
              </div>
            </div>

            <div className="flex items-end md:col-span-3">
              <button
                type="button"
                disabled={!canSubmit}
                onClick={() =>
                  onRun({
                    mode: "uci",
                    sampleId: selectedSampleId,
                    scalingMode: "standardized",
                    rowIndex: 0,
                  })
                }
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-emerald-950/50 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                {actionLabel}
              </button>
            </div>

            {selectedMeta && (
              <div className="md:col-span-12 rounded-xl border border-slate-800 bg-slate-900/60 px-3.5 py-2 text-xs text-slate-400">
                Selected <strong className="text-slate-200">Official Test Window #{selectedMeta.sample_id}</strong>
                {selectedMeta.subject != null && (
                  <> · Subject <code className="text-slate-200">{selectedMeta.subject}</code></>
                )} · Actual activity:{" "}
                <strong className="text-emerald-300">{selectedMeta.activity}</strong> (class{" "}
                {selectedMeta.label_index}) · Already normalized in <code>har_test_samples.npz</code> (no double-normalization).
              </div>
            )}
          </div>
        ) : (
          <div className="rounded-xl border border-amber-500/35 bg-amber-950/25 p-4 text-xs text-amber-200">
            <p className="font-semibold text-amber-100">
              Official UCI HAR test samples are not currently prepared locally.
            </p>
            <p className="mt-1 text-amber-200/85">
              You can upload a custom 561-feature CSV instead, or attempt to download and prepare{" "}
              <code>har_test_samples.npz</code> from verified official mirrors.
            </p>
            <button
              type="button"
              onClick={handlePrepareDataset}
              disabled={preparingDataset}
              className="mt-3 inline-flex items-center gap-2 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-50"
            >
              {preparingDataset && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Prepare Official Test Samples
            </button>
          </div>
        )
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          <div className="md:col-span-5">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Upload CSV File (561 numeric feature columns)
            </label>
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-dashed border-slate-700 bg-slate-900/80 px-3.5 py-2.5 text-xs text-slate-300 hover:border-emerald-500/60">
              <span className="flex items-center gap-2 truncate">
                <Upload className="h-4 w-4 shrink-0 text-emerald-400" />
                {csvFile ? csvFile.name : "Choose .csv file..."}
              </span>
              <input
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0] ?? null;
                  setCsvFile(file);
                  setRowIndex(0);
                }}
              />
            </label>
            <a
              href={getCsvTemplateUrl(0)}
              download="uci_har_561_template.csv"
              className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-emerald-400 hover:text-emerald-300"
            >
              <Download className="h-3.5 w-3.5" />
              Download 561-feature CSV template
            </a>
          </div>

          <div className="md:col-span-3">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Feature Scaling State
            </label>
            <select
              value={scalingMode}
              onChange={(e) => setScalingMode(e.target.value as ScalingMode)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              <option value="auto">Auto-detect (prevent double-norm)</option>
              <option value="raw">Raw UCI HAR [-1, 1] (apply std)</option>
              <option value="standardized">Already standardized (skip std)</option>
            </select>
          </div>

          <div className="md:col-span-1">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Row #
            </label>
            <input
              type="number"
              min={0}
              value={rowIndex}
              onChange={(e) => setRowIndex(Math.max(0, Number(e.target.value)))}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-2.5 py-2 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div className="flex items-end md:col-span-3">
            <button
              type="button"
              disabled={!canSubmit}
              onClick={() =>
                onRun({
                  mode: "csv",
                  csvFile: csvFile ?? undefined,
                  scalingMode,
                  rowIndex,
                })
              }
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-emerald-950/50 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading && <Loader2 className="h-4 w-4 animate-spin" />}
              {actionLabel}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
