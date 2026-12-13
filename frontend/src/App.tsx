import { useEffect, useState } from "react";
import { Menu } from "lucide-react";
import type {
  BatchBenchmarkingResponse,
  DeploymentCompatibilityResponse,
  EvaluationSuiteResponse,
  HealthResponse,
  MemoryAnalysisResponse,
  MetricsPayload,
  ModelsResponse,
  PageId,
  StreamingInferenceResponse,
  TflmDeploymentResponse,
} from "@/types";
import {
  fetchBatchBenchmarking,
  fetchDeploymentCompatibility,
  fetchEvaluationSuite,
  fetchHealth,
  fetchMemoryAnalysis,
  fetchMetrics,
  fetchModels,
  fetchStreamingInference,
  fetchTflmDeployment,
} from "@/services/api";
import { formatApiError } from "@/lib/utils";
import { Sidebar } from "@/components/Sidebar";
import { ErrorBanner, LoadingState } from "@/components/LoadingState";
import { Overview } from "@/pages/Overview";
import { ModelComparison } from "@/pages/ModelComparison";
import { LivePrediction } from "@/pages/LivePrediction";
import { SideBySidePrediction } from "@/pages/SideBySidePrediction";
import { EfficiencyAnalysis } from "@/pages/EfficiencyAnalysis";
import { DeploymentCompatibility } from "@/pages/DeploymentCompatibility";
import { BatchBenchmarking } from "@/pages/BatchBenchmarking";
import { StreamingInference } from "@/pages/StreamingInference";
import { TflmSimulation } from "@/pages/TflmSimulation";
import { SDG13 } from "@/pages/SDG13";

export default function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [memoryData, setMemoryData] = useState<MemoryAnalysisResponse | null>(
    null
  );
  const [deploymentData, setDeploymentData] =
    useState<DeploymentCompatibilityResponse | null>(null);
  const [batchingData, setBatchingData] =
    useState<BatchBenchmarkingResponse | null>(null);
  const [streamingData, setStreamingData] =
    useState<StreamingInferenceResponse | null>(null);
  const [evaluationData, setEvaluationData] =
    useState<EvaluationSuiteResponse | null>(null);
  const [tflmData, setTflmData] = useState<TflmDeploymentResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAppData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, m, md, mem, dep, bat, str, ev, tflm] = await Promise.all([
        fetchHealth(),
        fetchMetrics(),
        fetchModels(),
        fetchMemoryAnalysis(),
        fetchDeploymentCompatibility(),
        fetchBatchBenchmarking(),
        fetchStreamingInference(),
        fetchEvaluationSuite(),
        fetchTflmDeployment().catch(() => null),
      ]);
      setHealth(h);
      setMetrics(m);
      setModelsData(md);
      setMemoryData(mem);
      setDeploymentData(dep);
      setBatchingData(bat);
      setStreamingData(str);
      setEvaluationData(ev);
      setTflmData(tflm);
    } catch (err) {
      setError(
        `Unable to reach the FastAPI backend at /api. Make sure uvicorn is running on port 8000.\n\nDetails: ${formatApiError(err)}`
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadAppData();
  }, []);

  return (
    <div className="ga-grid-bg flex min-h-screen bg-[#090d12] text-slate-100">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        health={health}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex items-center justify-between border-b border-slate-800/80 bg-[#090d12]/85 px-4 py-3 backdrop-blur lg:hidden">
          <button
            type="button"
            onClick={() => setMobileNavOpen(true)}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200"
          >
            <Menu className="h-4 w-4 text-emerald-400" />
            Menu
          </button>
          <span className="text-sm font-bold text-white">GreenAI Bench</span>
          <span className="font-mono text-[11px] text-emerald-400">SDG 13</span>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          {loading ? (
            <LoadingState message="Connecting to FastAPI backend and loading completed research artifacts..." />
          ) : error ||
            !metrics ||
            !modelsData ||
            !memoryData ||
            !deploymentData ||
            !batchingData ||
            !streamingData ||
            !evaluationData ? (
            <ErrorBanner
              title="Backend Connection Error"
              message={error ?? "Experimental metrics failed to load."}
              onRetry={() => void loadAppData()}
            />
          ) : (
            <>
              {activePage === "overview" && (
                <Overview
                  metrics={metrics}
                  modelsData={modelsData}
                  memory={memoryData}
                  deployment={deploymentData}
                  evaluation={evaluationData}
                />
              )}
              {activePage === "comparison" && (
                <ModelComparison
                  metrics={metrics}
                  evaluation={evaluationData}
                />
              )}
              {activePage === "live" && (
                <LivePrediction modelsData={modelsData} />
              )}
              {activePage === "side-by-side" && (
                <SideBySidePrediction modelsData={modelsData} />
              )}
              {activePage === "efficiency" && (
                <EfficiencyAnalysis
                  metrics={metrics}
                  memory={memoryData}
                  batching={batchingData}
                  streaming={streamingData}
                  evaluation={evaluationData}
                />
              )}
              {activePage === "deployment" && (
                <DeploymentCompatibility deployment={deploymentData} />
              )}
              {activePage === "batching" && (
                <BatchBenchmarking batching={batchingData} />
              )}
              {activePage === "streaming" && (
                <StreamingInference streaming={streamingData} />
              )}
              {activePage === "tflm" &&
                (tflmData ? (
                  <TflmSimulation deployment={tflmData} />
                ) : (
                  <ErrorBanner
                    title="TFLite Micro Simulation Unavailable"
                    message="TFLite Micro deployment report is not available from /api/tflm/deployment."
                  />
                ))}
              {activePage === "sdg13" && (
                <SDG13 metrics={metrics} evaluation={evaluationData} />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
