"""FastAPI entry point for GreenAI Bench."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure both `cd backend && uvicorn main:app` and `uvicorn backend.main:app` resolve cleanly
BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from api.routes import router  # noqa: E402
from services.dataset_service import load_test_dataset  # noqa: E402
from services.metrics_service import (  # noqa: E402
    load_all_metrics_payload,
    load_batch_benchmarking,
    load_deployment_compatibility,
    load_evaluation_suite,
    load_memory_analysis,
    load_streaming_inference,
)
from services.model_loader import model_registry  # noqa: E402
from services.preprocessing import load_normalization_stats  # noqa: E402
from services.tflm_service import load_tflm_report, tflm_worker  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize cached TFLite interpreters, normalization stats, metrics, and dataset on startup."""
    model_registry.initialize()
    load_normalization_stats()
    load_all_metrics_payload()
    load_memory_analysis()
    load_deployment_compatibility()
    load_batch_benchmarking()
    load_streaming_inference()
    load_evaluation_suite()
    load_test_dataset()
    try:
        load_tflm_report()
    except Exception:
        pass
    tflm_worker.warm_up()
    yield
    tflm_worker.shutdown()


app = FastAPI(
    title="GreenAI Bench API",
    description=(
        "FastAPI + TensorFlow Lite inference and benchmarking service for "
        "FP32, FP16, and INT8 UCI HAR models (SDG 13 – Climate Action)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
