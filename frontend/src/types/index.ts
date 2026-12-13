export type Precision = "FP32" | "FP16" | "INT8";

export type PageId =
  | "overview"
  | "comparison"
  | "live"
  | "side-by-side"
  | "efficiency"
  | "deployment"
  | "batching"
  | "streaming"
  | "tflm"
  | "sdg13";

export interface HealthResponse {
  status: string;
  models_loaded: Precision[];
  all_models_ready: boolean;
  metrics_loaded: boolean;
  test_dataset_available: boolean;
  test_samples_count: number;
  experiments_available?: {
    memory: boolean;
    deployment: boolean;
    benchmarking: boolean;
    streaming: boolean;
    evaluation?: boolean;
    tflm_simulation?: boolean;
  };
}

export interface ModelMetadata {
  precision: Precision;
  filename: string;
  description: string;
  size_bytes: number;
  size_kb: number;
  size_mb: number;
  input_shape: number[];
  output_shape: number[];
  input_dtype: string;
  output_dtype: string;
  input_quantization: { scale: number; zero_point: number };
  output_quantization: { scale: number; zero_point: number };
}

export interface ModelsResponse {
  models: ModelMetadata[];
  class_names: string[];
  num_features: number;
}

export interface ModelMetricSummary {
  precision: Precision;
  accuracy_pct: number;
  precision_macro_pct: number;
  recall_macro_pct: number;
  f1_macro_pct: number;
  accuracy_diff_pp: number;
  size_kb: number;
  size_mb: number;
  size_reduction_pct: number;
  latency_mean_ms: number;
  latency_median_ms: number;
  latency_std_ms: number;
  latency_p95_ms: number;
  round_median_min_ms: number;
  round_median_max_ms: number;
  invoke_median_ms: number;
  single_sample_rate_sps: number;
  batch_throughput_sps: number;
  batch_throughput_std_sps: number;
  cpu_ms_per_inference: number;
  speedup_vs_fp32_median: number;
  batch_speedup_vs_fp32: number;
  acc_loss_per_10pct_size_pp: number | null;
  macs_per_inference: number;
  weight_storage_kb: number;
  energy_consumption: string;
}

export interface FinalComparisonRow {
  metric: string;
  FP32: string | number | null;
  FP16: string | number | null;
  INT8: string | number | null;
}

export interface McNemarRow {
  model: string;
  only_fp32_correct: number;
  only_quantized_correct: number;
  predictions_differing: number;
  p_value: number;
}

export interface BenchmarkRoundRow {
  round: number;
  model: Precision;
  mean_latency_ms: number;
  median_latency_ms: number;
  invoke_median_ms: number;
  cpu_ms_per_inference: number;
  batch_throughput_sps: number;
}

export interface TrainingHistoryRow {
  epoch: number;
  accuracy: number;
  loss: number;
  val_accuracy: number;
  val_loss: number;
}

export interface MetricsPayload {
  kpis: {
    max_size_reduction_model: Precision;
    max_size_reduction_pct: number;
    best_latency_model: Precision;
    best_latency_ms: number;
    best_throughput_model: Precision;
    best_throughput_sps: number;
  };
  models: Record<Precision, ModelMetricSummary>;
  final_comparison_table: FinalComparisonRow[];
  consolidated_comparison: FinalComparisonRow[];
  mcnemar_test: McNemarRow[];
  benchmark_rounds: BenchmarkRoundRow[];
  training_history: TrainingHistoryRow[];
  tradeoff_notes: {
    predictive_stability: string;
    storage_efficiency: string;
    latency_and_hardware: string;
  };
  research_summary: string;
  updated_research_summary: string;
  tinyml_analysis_report: string;
}

export interface MemoryModelRow {
  model: Precision;
  file_size_bytes: number;
  file_size_kb: number;
  constant_weight_bias_kb: number;
  input_tensor_bytes: number;
  output_tensor_bytes: number;
  runtime_tensors_sum_kb: number;
  dequantized_weight_copies_kb: number;
  estimated_peak_live_runtime_tensor_memory_kb: number;
  tensor_count: number;
}

export interface TensorDetailRow {
  model: Precision;
  index: number;
  name: string;
  role: string;
  shape: string;
  dtype: string;
  bytes: number;
}

export interface MemoryAnalysisResponse {
  summary: {
    measured: string[];
    estimated: string[];
    note: string;
    definition: Record<string, string>;
  };
  models: MemoryModelRow[];
  tensor_details: TensorDetailRow[];
}

export interface DeploymentTensorSpec {
  name: string;
  shape: number[];
  shape_signature: number[];
  dtype: string;
  scales: number[];
  zero_points: number[];
  has_dynamic_dimension: boolean;
}

export interface DeploymentModelSpec {
  classification: string;
  input: DeploymentTensorSpec;
  output: DeploymentTensorSpec;
  operators: string[];
  operator_count: number;
  tensor_dtypes: string[];
  tensors_with_dynamic_dimension: string[];
  limitations: string[];
}

export interface OperatorRow {
  model: Precision;
  position: number;
  operator: string;
  input_types: string;
  output_types: string;
  note: string;
}

export interface DeploymentCompatibilityResponse {
  analysis_type: string;
  tensorflow_version: string;
  models: Record<Precision, DeploymentModelSpec>;
  operators: OperatorRow[];
}

export interface BatchSizeResultRow {
  model: Precision;
  batch_size: number;
  total_time_per_pass_ms: number;
  mean_latency_per_sample_ms: number;
  median_latency_per_sample_ms: number;
  std_latency_per_sample_ms: number;
  median_batch_latency_ms: number;
  p95_batch_latency_ms: number;
  median_invoke_per_sample_ms: number;
  round_median_min_ms: number;
  round_median_max_ms: number;
  throughput_sps: number;
  estimated_peak_live_runtime_tensor_memory_kb: number;
}

export interface BatchBenchmarkingResponse {
  note: string;
  batch_sizes: number[];
  results: BatchSizeResultRow[];
  summary_by_model: Record<
    Precision,
    {
      batch1_median_ms: number;
      batch_max_size: number;
      batch_max_median_ms: number;
      batch1_throughput_sps: number;
      best_throughput_sps: number;
      throughput_gain_vs_batch1: number;
    }
  >;
}

export interface StreamingSummaryRow {
  model: Precision;
  mean_ms: number;
  median_ms: number;
  p95_ms: number;
  max_ms: number;
  min_ms: number;
  std_ms: number;
  windows_per_second: number;
  windows_over_period: number;
  predictions_differing_from_batch_eval: number;
  p95_to_median_ratio: number;
}

export interface StreamingTracePoint {
  window: number;
  FP32?: number;
  FP16?: number;
  INT8?: number;
}

export interface StreamingTransitionEvent {
  window: number;
  from_activity: string;
  to_activity: string;
  fp32_pred: string;
  fp16_pred: string;
  int8_pred: string;
  fp32_ms: number | null;
  int8_ms: number | null;
}

export interface StreamingSequenceRow {
  window: number;
  actual: string;
  is_transition: boolean;
  FP32: string;
  FP16: string;
  INT8: string;
  FP32_running_acc: number;
  INT8_running_acc: number;
  FP32_ms: number | null;
  FP16_ms: number | null;
  INT8_ms: number | null;
}

export interface StreamingInferenceResponse {
  simulation_type: string;
  window_period_ms: number;
  passes: number;
  windows_per_pass: number;
  summary: StreamingSummaryRow[];
  pass1_sampled_trace: StreamingTracePoint[];
  running_accuracy_trace: Array<{
    window: number;
    FP32: number;
    FP16: number;
    INT8: number;
  }>;
  transition_summary?: {
    actual_activity_transitions: number;
    predicted_transitions: Record<Precision, number>;
  };
  transitions: StreamingTransitionEvent[];
  sequence_preview: StreamingSequenceRow[];
}

export interface PerClassMetricRow {
  model: Precision;
  class: string;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  counts: number[][];
  normalized_pct: number[][];
}

export interface ConfidenceSummaryRow {
  model: Precision;
  n_total: number;
  n_correct: number;
  n_wrong: number;
  mean_all: number;
  median_all: number;
  mean_correct: number | null;
  mean_wrong: number | null;
  pct_ge_90_correct: number | null;
  pct_ge_90_wrong: number | null;
}

export interface CalibrationBinRow {
  model: Precision;
  bin_lo: number;
  bin_hi: number;
  bin_mid: number;
  n: number;
  mean_conf: number | null;
  mean_acc: number | null;
}

export interface StatisticalComparisonRow {
  comparison: string;
  n_test_samples: number;
  agreement_pct: number;
  predictions_changed: number;
  only_fp32_correct: number;
  only_quantized_correct: number;
  discordant_pairs: number;
  mcnemar_p_value: number;
  significant_at_5pct: boolean;
  interpretation: string;
}

export interface NoiseRobustnessRow {
  noise_level: string;
  sigma: number;
  model: Precision;
  accuracy_pct: number;
  macro_precision_pct: number;
  macro_recall_pct: number;
  macro_f1_pct: number;
}

export interface ParetoAnalysisRow {
  model: Precision;
  accuracy_pct: number;
  size_kb: number;
  batch1_latency_ms: number;
  pareto_size: boolean;
  pareto_latency: boolean;
}

export interface EvaluationSuiteResponse {
  per_class_metrics: PerClassMetricRow[];
  confusion_matrices: Record<Precision, ConfusionMatrixData>;
  confidence_summary: ConfidenceSummaryRow[];
  confidence_histogram: Array<Record<string, string | number>>;
  calibration_ece: Record<Precision, number>;
  calibration_bins: CalibrationBinRow[];
  statistical_comparison: StatisticalComparisonRow[];
  noise_robustness: NoiseRobustnessRow[];
  pareto_analysis: ParetoAnalysisRow[];
  experiment_summary_table: Array<{
    metric: string;
    FP32: string;
    FP16: string;
    INT8: string;
  }>;
  experiment_summary: {
    note?: string;
    ece?: Record<string, number>;
    [key: string]: unknown;
  };
}

export interface SampleListItem {
  sample_id: number;
  subject: number | null;
  label_index: number;
  activity: string;
}

export interface SamplesSummaryResponse {
  available: boolean;
  total_samples: number;
  matching_samples?: number;
  num_features: number;
  class_names: string[];
  standardized: boolean;
  artifact_path: string;
  message?: string;
  class_counts: Record<string, number>;
  samples: SampleListItem[];
}

export interface SampleDetailResponse {
  sample_id: number;
  subject: number | null;
  label_index: number;
  activity: string;
  already_standardized: boolean;
  features: number[];
  feature_names: string[];
}

export interface DisagreementItem {
  sample_id: number;
  subject: number | null;
  true_label: string;
  fp32_label: string;
  int8_label: string;
}

export interface DisagreementsResponse {
  available: boolean;
  count?: number;
  disagreements: DisagreementItem[];
}

export interface PredictionOutput {
  precision: Precision;
  predicted_index: number;
  predicted_label: string;
  confidence: number;
  probabilities: number[];
  probabilities_by_class: Record<string, number>;
  raw_probability_sum: number;
  end_to_end_ms: number;
  invoke_only_ms: number;
  input_dtype: string;
  output_dtype: string;
}

export interface InputMetadata {
  source: string;
  sample_id?: number;
  subject?: number | null;
  true_label_index?: number;
  true_label?: string;
  already_standardized: boolean;
}

export interface SinglePredictResponse {
  prediction: PredictionOutput;
  input_metadata?: InputMetadata;
  csv_info?: CsvInfo;
  batch_summary?: Array<{
    row_index: number;
    predicted_label: string;
    confidence: number;
    metadata: Record<string, string> | null;
  }>;
}

export interface ComparePredictResponse {
  results: Record<Precision, PredictionOutput>;
  all_agree: boolean;
  agreed_label: string | null;
  unique_labels: string[];
  max_prob_diff_fp16: number;
  max_prob_diff_int8: number;
  probability_deltas_vs_fp32: {
    FP16: Record<string, number>;
    INT8: Record<string, number>;
  };
  input_metadata?: InputMetadata;
  csv_info?: CsvInfo;
}

export interface CsvInfo {
  filename: string;
  num_rows: number;
  selected_row: number;
  detected_standardized: boolean;
  applied_standardized_skip: boolean;
  range_summary: Record<string, number>;
  row_metadata: Record<string, string> | null;
}

export interface LocalBenchmarkResultRow {
  precision: Precision;
  mean_latency_ms: number;
  median_latency_ms: number;
  std_latency_ms: number;
  p95_latency_ms: number;
  invoke_median_ms: number;
  single_sample_rate_sps: number;
  speedup_vs_fp32: number;
}

export interface LocalBenchmarkResponse {
  measurement_type: string;
  input_source: string;
  warmup_iterations: number;
  measured_iterations: number;
  rounds: number;
  environment: {
    platform: string;
    processor: string;
    python: string;
    tflite_threads: number;
  };
  results: LocalBenchmarkResultRow[];
}

export interface TflmLatencySummary {
  mean: number;
  median: number;
  min: number;
  max: number;
  std: number;
}

export interface TflmAllocationBucket {
  requested_bytes: number;
  used_bytes: number;
  count: number;
}

export interface TflmDeploymentResponse {
  simulation_type: string;
  generated_at_utc: string;
  executable_ready: boolean;
  live_inference_ready: boolean;
  runtime: {
    name: string;
    repository: string;
    pinned_commit: string;
    schema_version: number;
    compiler: string;
  };
  build_environment: {
    os: string;
    machine: string;
    compiler: string;
    build_system: string;
    cpu_count: number | null;
  };
  model_specifications: {
    model_filename: string;
    model_sha256: string;
    model_binary_bytes: number;
    model_binary_kb: number;
    class_names: string[];
    num_features: number;
    input_tensor: {
      dtype: string;
      shape: number[];
      bytes: number;
      scale: number;
      zero_point: number;
    };
    output_tensor: {
      dtype: string;
      shape: number[];
      bytes: number;
      scale: number;
      zero_point: number;
    };
  };
  operator_compatibility: {
    op_resolver: string;
    subgraph_operators: string[];
    operator_count: number;
    all_ops_supported: boolean;
    allocate_tensors_status: string;
  };
  memory_measurements: {
    scope_note: string;
    configured_arena_bytes: number;
    actual_arena_used_bytes: number;
    arena_utilization_pct: number;
    input_tensor_bytes: number;
    output_tensor_bytes: number;
    recording_available: boolean;
    recording_arena_capacity_bytes?: number;
    recording_total_used_bytes?: number;
    recording_requested_bytes?: number;
    head_non_persistent_bytes?: number;
    tail_persistent_bytes?: number;
    recording_allocator_overhead_bytes?: number;
    alignment_padding_overhead_bytes?: number;
    allocation_buckets?: Record<string, TflmAllocationBucket>;
  };
  benchmark_statistics: {
    scope_note: string;
    init_ms: number;
    alloc_ms: number;
    warmup_runs: number;
    iterations: number;
    successful_inferences: number;
    failed_inferences: number;
    end_to_end_latency_ms: TflmLatencySummary;
    invoke_only_latency_ms: TflmLatencySummary;
  };
  validation: {
    samples_evaluated: number;
    python_int8_accuracy_pct: number;
    tflm_int8_accuracy_pct: number;
    tflm_macro_precision_pct: number;
    tflm_macro_recall_pct: number;
    tflm_macro_f1_pct: number;
    prediction_agreement_count: number;
    prediction_agreement_pct: number;
    mismatch_count: number;
    mismatches: Array<{
      sample_id: number;
      true_label: string;
      python_int8_label: string;
      tflm_label: string;
      python_confidence: number;
      tflm_confidence: number;
      max_score_diff: number;
    }>;
    max_output_score_diff: number;
    mean_output_score_diff: number;
    confusion_matrix: {
      labels: string[];
      counts: number[][];
    };
  };
  limitations: string[];
}

export interface TflmInferResponse {
  tflm_prediction: {
    runtime: string;
    predicted_index: number;
    predicted_label: string;
    confidence: number;
    scores: number[];
    scores_by_class: Record<string, number>;
    raw_score_sum: number;
    raw_int8_output: number[];
    quantize_ms: number;
    invoke_ms: number;
    dequantize_ms: number;
    end_to_end_ms: number;
    input_dtype: string;
    output_dtype: string;
    cached_worker_reused: boolean;
  };
  python_int8_reference: {
    predicted_index: number;
    predicted_label: string;
    confidence: number;
    probabilities_by_class: Record<string, number>;
    end_to_end_ms: number;
    invoke_only_ms: number;
  };
  agreement_with_python_int8: boolean;
  input_metadata: InputMetadata;
}

export interface TflmLiveBenchmarkResponse {
  ok: boolean;
  environment: string;
  clock: string;
  init_ms: number;
  alloc_ms: number;
  arena_used_bytes: number;
  warmup_runs: number;
  iterations: number;
  successful_inferences: number;
  failed_inferences: number;
  end_to_end_latency_ms: TflmLatencySummary;
  invoke_only_latency_ms: TflmLatencySummary;
  measurement_type: string;
  input_source: string;
  scope_note: string;
}
