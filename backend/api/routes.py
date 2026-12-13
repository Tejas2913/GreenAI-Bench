"""FastAPI REST endpoints for GreenAI Bench (baseline + TinyML extension)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field, field_validator

from services.benchmarking import run_local_runtime_benchmark
from services.config import CLASS_NAMES, NUM_FEATURES, PRECISION_ORDER
from services.dataset_service import (
    DatasetError,
    build_csv_template_bytes,
    get_dataset_summary,
    get_sample_by_id,
    load_test_dataset,
    prepare_har_test_samples_npz,
)
from services.inference import InferenceError, predict_batch, predict_compare, predict_single
from services.metrics_service import (
    BenchmarkDataError,
    load_all_metrics_payload,
    load_batch_benchmarking,
    load_deployment_compatibility,
    load_evaluation_suite,
    load_memory_analysis,
    load_streaming_inference,
)
from services.model_loader import ModelLoadError, model_registry
from services.preprocessing import (
    PreprocessingError,
    load_normalization_stats,
    parse_uploaded_csv_bytes,
    preprocess_features,
)
from services.tflm_service import (
    TflmSimulationError,
    get_tflm_deployment_payload,
    load_tflm_report,
    tflm_worker,
)

router = APIRouter(prefix="/api", tags=["GreenAI Bench"])


class PredictRequest(BaseModel):
    precision: Literal["FP32", "FP16", "INT8"] = "FP32"
    features: list[float] | None = Field(default=None)
    sample_id: int | None = Field(default=None, ge=0)
    already_standardized: bool = False

    @field_validator("features")
    @classmethod
    def check_features(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and len(value) != NUM_FEATURES:
            raise ValueError(f"Expected exactly {NUM_FEATURES} features, got {len(value)}.")
        return value


class CompareRequest(BaseModel):
    features: list[float] | None = Field(default=None)
    sample_id: int | None = Field(default=None, ge=0)
    already_standardized: bool = False

    @field_validator("features")
    @classmethod
    def check_features(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and len(value) != NUM_FEATURES:
            raise ValueError(f"Expected exactly {NUM_FEATURES} features, got {len(value)}.")
        return value


class BatchPredictRequest(BaseModel):
    precision: Literal["FP32", "FP16", "INT8"] = "FP32"
    rows: list[list[float]] = Field(..., min_length=1, max_length=5000)
    already_standardized: bool = False

    @field_validator("rows")
    @classmethod
    def check_rows(cls, rows: list[list[float]]) -> list[list[float]]:
        for idx, row in enumerate(rows):
            if len(row) != NUM_FEATURES:
                raise ValueError(
                    f"Row {idx} has {len(row)} features; expected exactly {NUM_FEATURES}."
                )
        return rows


class LocalBenchmarkRequest(BaseModel):
    warmup_iterations: int = Field(default=30, ge=5, le=200)
    measured_iterations: int = Field(default=150, ge=20, le=1000)
    rounds: int = Field(default=3, ge=1, le=7)


class TflmInferRequest(BaseModel):
    features: list[float] | None = Field(default=None)
    sample_id: int | None = Field(default=None, ge=0)
    already_standardized: bool = False

    @field_validator("features")
    @classmethod
    def check_tflm_features(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and len(value) != NUM_FEATURES:
            raise ValueError(f"Expected exactly {NUM_FEATURES} features, got {len(value)}.")
        return value


class TflmBenchmarkRequest(BaseModel):
    warmup_runs: int = Field(default=100, ge=10, le=500)
    iterations: int = Field(default=1000, ge=50, le=5000)


def _resolve_single_input(
    features: list[float] | None,
    sample_id: int | None,
    already_standardized: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    if sample_id is not None:
        sample = get_sample_by_id(sample_id)
        arr = np.asarray(sample["features"], dtype=np.float32).reshape(1, -1)
        return arr, {
            "source": "uci_har_test_sample",
            "sample_id": sample["sample_id"],
            "subject": sample["subject"],
            "true_label_index": sample["label_index"],
            "true_label": sample["activity"],
            "already_standardized": True,
        }

    if features is None:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'sample_id' or a 561-element 'features' array.",
        )

    stats = load_normalization_stats()
    standardized = preprocess_features(
        features, stats, already_standardized=already_standardized
    )
    return standardized, {
        "source": "custom_features",
        "already_standardized": already_standardized,
    }


@router.get("/health")
def health_check() -> dict[str, Any]:
    bundles = model_registry.get_bundles()
    ds = load_test_dataset()

    def _ok(loader) -> bool:
        try:
            loader()
            return True
        except BenchmarkDataError:
            return False

    return {
        "status": "ok",
        "models_loaded": list(bundles.keys()),
        "all_models_ready": len(bundles) == len(PRECISION_ORDER),
        "metrics_loaded": _ok(load_all_metrics_payload),
        "test_dataset_available": ds is not None,
        "test_samples_count": int(len(ds.X_test)) if ds is not None else 0,
        "experiments_available": {
            "memory": _ok(load_memory_analysis),
            "deployment": _ok(load_deployment_compatibility),
            "benchmarking": _ok(load_batch_benchmarking),
            "streaming": _ok(load_streaming_inference),
            "evaluation": _ok(load_evaluation_suite),
            "tflm_simulation": tflm_worker.is_executable_available(),
        },
    }


@router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    try:
        return load_all_metrics_payload()
    except BenchmarkDataError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/memory")
def get_memory_analysis() -> dict[str, Any]:
    try:
        return load_memory_analysis()
    except BenchmarkDataError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/deployment")
def get_deployment_compatibility() -> dict[str, Any]:
    try:
        return load_deployment_compatibility()
    except BenchmarkDataError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/benchmarking")
def get_batch_benchmarking() -> dict[str, Any]:
    try:
        return load_batch_benchmarking()
    except BenchmarkDataError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/streaming")
def get_streaming_inference() -> dict[str, Any]:
    try:
        return load_streaming_inference()
    except BenchmarkDataError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/evaluation")
def get_evaluation_suite() -> dict[str, Any]:
    try:
        return load_evaluation_suite()
    except BenchmarkDataError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/models")
def get_models() -> dict[str, Any]:
    try:
        bundles = model_registry.get_bundles()
        return {
            "models": [bundles[p].to_metadata_dict() for p in PRECISION_ORDER],
            "class_names": CLASS_NAMES,
            "num_features": NUM_FEATURES,
        }
    except ModelLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/samples")
def list_samples(
    activity: str | None = Query(default=None),
    limit: int = Query(default=150, ge=1, le=2947),
) -> dict[str, Any]:
    try:
        return get_dataset_summary(limit=limit, activity=activity)
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/samples/template")
def download_csv_template(sample_id: int = Query(default=0, ge=0)) -> Response:
    csv_bytes = build_csv_template_bytes(sample_id=sample_id)
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="uci_har_561_template.csv"'},
    )


@router.get("/samples/disagreements")
def list_quantization_disagreements() -> dict[str, Any]:
    """Return official test sample IDs where INT8 and FP32 disagree."""
    ds = load_test_dataset()
    if ds is None:
        return {"available": False, "disagreements": []}

    bundles = model_registry.get_bundles()
    p_fp32 = predict_batch(bundles["FP32"], ds.X_test).argmax(axis=1)
    p_int8 = predict_batch(bundles["INT8"], ds.X_test).argmax(axis=1)
    diff_indices = np.flatnonzero(p_fp32 != p_int8)
    items = [
        {
            "sample_id": int(idx),
            "subject": int(ds.subjects[idx]) if ds.subjects is not None else None,
            "true_label": ds.class_names[int(ds.y_test[idx])],
            "fp32_label": ds.class_names[int(p_fp32[idx])],
            "int8_label": ds.class_names[int(p_int8[idx])],
        }
        for idx in diff_indices
    ]
    return {"available": True, "count": len(items), "disagreements": items}


@router.post("/samples/prepare")
def prepare_samples(force_rebuild: bool = Query(default=False)) -> dict[str, Any]:
    try:
        npz_path, source_used = prepare_har_test_samples_npz(force_rebuild=force_rebuild)
        summary = get_dataset_summary(limit=50)
        return {
            "status": "ready",
            "artifact_path": npz_path.name,
            "source_used": source_used,
            **summary,
        }
    except DatasetError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/samples/{sample_id}")
def read_sample(sample_id: int) -> dict[str, Any]:
    try:
        return get_sample_by_id(sample_id)
    except DatasetError as exc:
        status = 404 if "not available" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@router.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        x_std, meta = _resolve_single_input(
            request.features, request.sample_id, request.already_standardized
        )
        bundle = model_registry.get(request.precision)
        result = predict_single(bundle, x_std).to_dict()
        return {"prediction": result, "input_metadata": meta}
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (PreprocessingError, InferenceError, ModelLoadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/compare")
@router.post("/predict/compare")
def predict_side_by_side(request: CompareRequest) -> dict[str, Any]:
    try:
        x_std, meta = _resolve_single_input(
            request.features, request.sample_id, request.already_standardized
        )
        bundles = model_registry.get_bundles()
        comparison = predict_compare(bundles, x_std)
        return {**comparison, "input_metadata": meta}
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (PreprocessingError, InferenceError, ModelLoadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/batch")
@router.post("/predict/batch")
def predict_batch_endpoint(request: BatchPredictRequest) -> dict[str, Any]:
    try:
        stats = load_normalization_stats()
        X_std = preprocess_features(
            request.rows, stats, already_standardized=request.already_standardized
        )
        bundle = model_registry.get(request.precision)
        probs = predict_batch(bundle, X_std)
        preds = []
        for idx, row_probs in enumerate(probs):
            pred_idx = int(np.argmax(row_probs))
            preds.append(
                {
                    "row_index": idx,
                    "predicted_index": pred_idx,
                    "predicted_label": CLASS_NAMES[pred_idx],
                    "confidence": round(float(row_probs[pred_idx]), 6),
                    "probabilities": [round(float(v), 6) for v in row_probs.tolist()],
                }
            )
        return {
            "precision": request.precision,
            "num_samples": len(preds),
            "predictions": preds,
        }
    except (PreprocessingError, InferenceError, ModelLoadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict/csv")
async def predict_from_csv(
    file: UploadFile = File(...),
    precision: Literal["FP32", "FP16", "INT8", "ALL"] = Form(default="FP32"),
    scaling_mode: Literal["auto", "raw", "standardized"] = Form(default="auto"),
    row_index: int = Form(default=0),
) -> dict[str, Any]:
    try:
        raw_bytes = await file.read()
        parsed = parse_uploaded_csv_bytes(raw_bytes)
        if row_index < 0 or row_index >= len(parsed.features):
            raise HTTPException(
                status_code=400,
                detail=f"row_index {row_index} out of range (0 to {len(parsed.features) - 1}).",
            )

        already_std = (
            parsed.likely_standardized
            if scaling_mode == "auto"
            else (scaling_mode == "standardized")
        )
        stats = load_normalization_stats()
        X_std = preprocess_features(parsed.features, stats, already_standardized=already_std)
        selected_row = X_std[row_index : row_index + 1]

        row_meta = parsed.metadata[row_index] if parsed.metadata is not None else None
        csv_info = {
            "filename": file.filename or "uploaded.csv",
            "num_rows": int(len(X_std)),
            "selected_row": int(row_index),
            "detected_standardized": parsed.likely_standardized,
            "applied_standardized_skip": already_std,
            "range_summary": parsed.range_summary,
            "row_metadata": row_meta,
        }

        if precision == "ALL":
            bundles = model_registry.get_bundles()
            comp = predict_compare(bundles, selected_row)
            return {**comp, "csv_info": csv_info}

        bundle = model_registry.get(precision)
        single = predict_single(bundle, selected_row).to_dict()
        batch_probs = predict_batch(bundle, X_std)
        batch_rows = [
            {
                "row_index": i,
                "predicted_label": CLASS_NAMES[int(np.argmax(p))],
                "confidence": round(float(np.max(p)), 6),
                "metadata": parsed.metadata[i] if parsed.metadata is not None else None,
            }
            for i, p in enumerate(batch_probs)
        ]
        return {
            "prediction": single,
            "batch_summary": batch_rows,
            "csv_info": csv_info,
        }
    except HTTPException:
        raise
    except (PreprocessingError, InferenceError, ModelLoadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/benchmark/local")
def run_local_benchmark_endpoint(request: LocalBenchmarkRequest) -> dict[str, Any]:
    try:
        bundles = model_registry.get_bundles()
        ds = load_test_dataset()
        if ds is not None:
            sample_pool = ds.X_test[: min(256, len(ds.X_test))]
            source_desc = "Official UCI HAR test windows (har_test_samples.npz)"
        else:
            rng = np.random.default_rng(42)
            sample_pool = rng.standard_normal((64, NUM_FEATURES)).astype(np.float32)
            source_desc = "Synthetic unit-Gaussian timing vectors (64x561)"

        return run_local_runtime_benchmark(
            bundles=bundles,
            sample_inputs=sample_pool,
            warmup_iterations=request.warmup_iterations,
            measured_iterations=request.measured_iterations,
            rounds=request.rounds,
            input_source=source_desc,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc


@router.get("/tflm/deployment")
def get_tflm_deployment() -> dict[str, Any]:
    try:
        return get_tflm_deployment_payload()
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/tflm/operators")
def get_tflm_operators() -> dict[str, Any]:
    try:
        report = load_tflm_report()
        return {
            "runtime": report["runtime"],
            "model_specifications": report["model_specifications"],
            "operator_compatibility": report["operator_compatibility"],
        }
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/tflm/memory")
def get_tflm_memory() -> dict[str, Any]:
    try:
        report = load_tflm_report()
        return {
            "model_binary_bytes": report["model_specifications"]["model_binary_bytes"],
            "model_binary_kb": report["model_specifications"]["model_binary_kb"],
            "memory_measurements": report["memory_measurements"],
        }
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/tflm/validation")
def get_tflm_validation() -> dict[str, Any]:
    try:
        report = load_tflm_report()
        return {
            "runtime": report["runtime"],
            "validation": report["validation"],
        }
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/tflm/benchmark")
def get_tflm_saved_benchmark() -> dict[str, Any]:
    try:
        report = load_tflm_report()
        return {
            "runtime": report["runtime"],
            "benchmark_statistics": report["benchmark_statistics"],
        }
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tflm/infer")
def run_tflm_inference(request: TflmInferRequest) -> dict[str, Any]:
    try:
        x_std, meta = _resolve_single_input(
            request.features, request.sample_id, request.already_standardized
        )
        tflm_res = tflm_worker.infer_single(x_std[0])
        py_bundle = model_registry.get("INT8")
        py_res = predict_single(py_bundle, x_std).to_dict()
        return {
            "tflm_prediction": tflm_res,
            "python_int8_reference": {
                "predicted_index": py_res["predicted_index"],
                "predicted_label": py_res["predicted_label"],
                "confidence": py_res["confidence"],
                "probabilities_by_class": py_res["probabilities_by_class"],
                "end_to_end_ms": py_res["end_to_end_ms"],
                "invoke_only_ms": py_res["invoke_only_ms"],
            },
            "agreement_with_python_int8": (
                tflm_res["predicted_index"] == py_res["predicted_index"]
            ),
            "input_metadata": meta,
        }
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (PreprocessingError, InferenceError, ModelLoadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tflm/benchmark")
def run_tflm_live_benchmark(request: TflmBenchmarkRequest) -> dict[str, Any]:
    try:
        return tflm_worker.run_host_benchmark(
            warmup_runs=request.warmup_runs,
            iterations=request.iterations,
        )
    except TflmSimulationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
