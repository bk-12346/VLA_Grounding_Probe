import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- AWS / S3 ---
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "vla-grounding-probe")
AWS_DEFAULT_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

S3_PREFIX_RAW_EPISODES = "raw-episodes"
S3_PREFIX_ACTIVATIONS = "activations"
S3_PREFIX_VIDEOS = "videos"
S3_PREFIX_RESULTS = "results"

# --- Model ---
MODEL_NAME = "smolvla"
MODEL_CHECKPOINT = "HuggingFaceVLA/smolvla_libero"  # corrected: LIBERO-finetuned checkpoint, not the zero-shot base
MODEL_CHECKPOINT_HASH = None  # fill in once loaded, for reproducibility

# --- Benchmark ---
BENCHMARK_SUITE = "libero_goal"
TASK_IDS = list(range(8))  # placeholder: first 8 of LIBERO-Goal's 10 tasks — finalize after Phase 1 sanity check
TRIALS_PER_VARIANT = 6

# --- Perturbation types ---
PERTURBATION_TYPES = ["original", "paraphrase", "object_swap", "negation"]

# --- Reproducibility ---
BASE_SEED = 42  # per-episode seed derived as BASE_SEED + episode_index

# --- Paths (local, for anything cached before upload) ---
LOCAL_CACHE_DIR = Path("local_cache")
LOCAL_CACHE_DIR.mkdir(exist_ok=True)

# --- Task IDs and Instructions ---
TASK_IDS = list(range(7))
TRIALS_PER_VARIANT = 1

TASK_INSTRUCTIONS = {
    0: {
        "original": "open the middle drawer of the cabinet",
        "paraphrase": "pull open the cabinet's middle drawer",
        "object_swap": "open the top drawer of the cabinet",
        "negation": "do not open the middle drawer of the cabinet",
    },
    1: {
        "original": "put the bowl on the stove",
        "paraphrase": "place the bowl onto the stove",
        "object_swap": "put the plate on the stove",
        "negation": "do not put the bowl on the stove",
    },
    2: {
        "original": "put the wine bottle on top of the cabinet",
        "paraphrase": "place the wine bottle on top of the cabinet",
        "object_swap": "put the bowl on top of the cabinet",
        "negation": "do not put the wine bottle on top of the cabinet",
    },
    3: {
        "original": "open the top drawer and put the bowl inside",
        "paraphrase": "open the top drawer, then put the bowl in it",
        "object_swap": "open the top drawer and put the cream cheese inside",
        "negation": "do not put the bowl in the top drawer",
    },
    4: {
        "original": "put the bowl on top of the cabinet",
        "paraphrase": "place the bowl on top of the cabinet",
        "object_swap": "put the wine bottle on top of the cabinet",
        "negation": "do not put the bowl on top of the cabinet",
    },
    5: {
        "original": "push the plate to the front of the stove",
        "paraphrase": "slide the plate to the front of the stove",
        "object_swap": "push the bowl to the front of the stove",
        "negation": "do not push the plate to the front of the stove",
    },
    6: {
        "original": "put the cream cheese in the bowl",
        "paraphrase": "place the cream cheese into the bowl",
        "object_swap": "put the wine bottle in the bowl",
        "negation": "do not put the cream cheese in the bowl",
    }
}