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
MODEL_CHECKPOINT = "lerobot/smolvla_base"  # placeholder — confirm exact checkpoint id when we load it in Colab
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