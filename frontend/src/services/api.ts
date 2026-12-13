import axios from "axios";
import type {
  BatchBenchmarkingResponse,
  ComparePredictResponse,
  DeploymentCompatibilityResponse,
  DisagreementsResponse,
  EvaluationSuiteResponse,
  HealthResponse,
  LocalBenchmarkResponse,
  MemoryAnalysisResponse,
  MetricsPayload,
  ModelsResponse,
  Precision,
  SampleDetailResponse,
  SamplesSummaryResponse,
  SinglePredictResponse,
  StreamingInferenceResponse,
  TflmDeploymentResponse,
  TflmInferResponse,
  TflmLiveBenchmarkResponse,
} from "@/types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export const apiClient = axios.create({
  baseURL: API_BASE,
  timeout: 60000,
});

export async function fetchHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>("/api/health");
  return data;
}

export async function fetchMetrics(): Promise<MetricsPayload> {
  const { data } = await apiClient.get<MetricsPayload>("/api/metrics");
  return data;
}

export async function fetchMemoryAnalysis(): Promise<MemoryAnalysisResponse> {
  const { data } = await apiClient.get<MemoryAnalysisResponse>("/api/memory");
  return data;
}

export async function fetchDeploymentCompatibility(): Promise<DeploymentCompatibilityResponse> {
  const { data } =
    await apiClient.get<DeploymentCompatibilityResponse>("/api/deployment");
  return data;
}

export async function fetchBatchBenchmarking(): Promise<BatchBenchmarkingResponse> {
  const { data } =
    await apiClient.get<BatchBenchmarkingResponse>("/api/benchmarking");
  return data;
}

export async function fetchStreamingInference(): Promise<StreamingInferenceResponse> {
  const { data } =
    await apiClient.get<StreamingInferenceResponse>("/api/streaming");
  return data;
}

export async function fetchEvaluationSuite(): Promise<EvaluationSuiteResponse> {
  const { data } =
    await apiClient.get<EvaluationSuiteResponse>("/api/evaluation");
  return data;
}

export async function fetchModels(): Promise<ModelsResponse> {
  const { data } = await apiClient.get<ModelsResponse>("/api/models");
  return data;
}

export async function fetchSamples(params?: {
  activity?: string;
  limit?: number;
}): Promise<SamplesSummaryResponse> {
  const { data } = await apiClient.get<SamplesSummaryResponse>("/api/samples", {
    params,
  });
  return data;
}

export async function fetchSampleById(
  sampleId: number
): Promise<SampleDetailResponse> {
  const { data } = await apiClient.get<SampleDetailResponse>(
    `/api/samples/${sampleId}`
  );
  return data;
}

export async function fetchDisagreements(): Promise<DisagreementsResponse> {
  const { data } = await apiClient.get<DisagreementsResponse>(
    "/api/samples/disagreements"
  );
  return data;
}

export async function prepareOfficialSamples(): Promise<SamplesSummaryResponse> {
  const { data } = await apiClient.post<SamplesSummaryResponse>(
    "/api/samples/prepare",
    null,
    { timeout: 180000 }
  );
  return data;
}

export async function predictSingleSample(payload: {
  precision: Precision;
  sample_id?: number;
  features?: number[];
  already_standardized?: boolean;
}): Promise<SinglePredictResponse> {
  const { data } = await apiClient.post<SinglePredictResponse>(
    "/api/predict",
    payload
  );
  return data;
}

export async function predictCompareSample(payload: {
  sample_id?: number;
  features?: number[];
  already_standardized?: boolean;
}): Promise<ComparePredictResponse> {
  const { data } = await apiClient.post<ComparePredictResponse>(
    "/api/predict/compare",
    payload
  );
  return data;
}

export async function predictCsvSingle(
  file: File,
  precision: Precision,
  scalingMode: "auto" | "raw" | "standardized",
  rowIndex: number
): Promise<SinglePredictResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("precision", precision);
  form.append("scaling_mode", scalingMode);
  form.append("row_index", String(rowIndex));
  const { data } = await apiClient.post<SinglePredictResponse>(
    "/api/predict/csv",
    form,
    { headers: { "Content-Type": "multipart/form-data" } }
  );
  return data;
}

export async function predictCsvCompare(
  file: File,
  scalingMode: "auto" | "raw" | "standardized",
  rowIndex: number
): Promise<ComparePredictResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("precision", "ALL");
  form.append("scaling_mode", scalingMode);
  form.append("row_index", String(rowIndex));
  const { data } = await apiClient.post<ComparePredictResponse>(
    "/api/predict/csv",
    form,
    { headers: { "Content-Type": "multipart/form-data" } }
  );
  return data;
}

export async function runLocalBenchmark(params: {
  warmup_iterations: number;
  measured_iterations: number;
  rounds: number;
}): Promise<LocalBenchmarkResponse> {
  const { data } = await apiClient.post<LocalBenchmarkResponse>(
    "/api/benchmark/local",
    params,
    { timeout: 120000 }
  );
  return data;
}

export function getCsvTemplateUrl(sampleId = 0): string {
  return `${API_BASE}/api/samples/template?sample_id=${sampleId}`;
}

export async function fetchTflmDeployment(): Promise<TflmDeploymentResponse> {
  const { data } = await apiClient.get<TflmDeploymentResponse>(
    "/api/tflm/deployment"
  );
  return data;
}

export async function runTflmInference(payload: {
  sample_id: number;
}): Promise<TflmInferResponse> {
  const { data } = await apiClient.post<TflmInferResponse>(
    "/api/tflm/infer",
    payload
  );
  return data;
}

export async function runTflmBenchmark(params: {
  warmup_runs: number;
  iterations: number;
}): Promise<TflmLiveBenchmarkResponse> {
  const { data } = await apiClient.post<TflmLiveBenchmarkResponse>(
    "/api/tflm/benchmark",
    params,
    { timeout: 60000 }
  );
  return data;
}
