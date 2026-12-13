"""Configuration and domain constants for the GreenAI Bench FastAPI backend."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BACKEND_DIR.parent
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
DATA_DIR = ARTIFACTS_DIR / "data"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# Finalized TinyML & Evaluation experiment artifact directories
MEMORY_DIR = ARTIFACTS_DIR / "memory_analysis"
DEPLOYMENT_DIR = ARTIFACTS_DIR / "deployment_analysis"
BENCHMARKING_DIR = ARTIFACTS_DIR / "benchmarking"
STREAMING_DIR = ARTIFACTS_DIR / "streaming"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
EVALUATION_DIR = ARTIFACTS_DIR / "evaluation"
TFLM_DEPLOYMENT_DIR = ARTIFACTS_DIR / "tflm_deployment"
TFLM_REPORT_PATH = TFLM_DEPLOYMENT_DIR / "tflm_deployment_report.json"

TFLM_HOST_DIR = WORKSPACE_DIR / "tflm_host"
TFLM_EXE_NAME = "tflm_har_runner.exe"
TFLM_EXE_PATH = TFLM_HOST_DIR / "build" / TFLM_EXE_NAME

RAW_UCI_DIR = DATA_DIR / "raw_uci_har"
TEST_SAMPLES_NPZ = ARTIFACTS_DIR / "har_test_samples.npz"
ZIP_ARCHIVE_PATH = WORKSPACE_DIR / "greenai_bench_artifacts.zip"

# Ordered official UCI HAR sources (primary UCI + official CloudFront mirror)
UCI_HAR_MIRRORS = [
    (
        "UCI ML Repository (Primary)",
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    ),
    (
        "UCI ML Repository (Legacy Archive)",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    ),
    (
        "Official CloudFront UCI HAR Mirror",
        "https://d396qusza40orc.cloudfront.net/getdata%2Fprojectfiles%2FUCI%20HAR%20Dataset.zip",
    ),
]

NUM_FEATURES = 561
NUM_CLASSES = 6

# Exact label mapping from GreenAI_Bench_TinyML_Final.ipynb (UCI labels 1..6 -> 0..5)
CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

PRECISION_ORDER = ["FP32", "FP16", "INT8"]

MODEL_FILENAMES = {
    "FP32": "har_fp32.tflite",
    "FP16": "har_fp16.tflite",
    "INT8": "har_int8.tflite",
}

PRECISION_DESCRIPTIONS = {
    "FP32": "32-bit floating-point weights, activations, and I/O tensors",
    "FP16": "16-bit floating-point weights with float32 I/O tensors",
    "INT8": "Full-integer 8-bit weights, activations, and quantized int8 I/O tensors",
}
