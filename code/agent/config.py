import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"
MEDIA_INDEX_PATH = CACHE_DIR / "media_index.json"


def _load_dotenv() -> None:
    for env_path in (CODE_DIR / ".env", REPO_ROOT / ".env"):
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
AGENT_MODEL = os.getenv("AGENT_MODEL", "qwen2.5:3b")
VLM_MODEL = os.getenv("VLM_MODEL", "moondream")
EVAL_MODEL = os.getenv("EVAL_MODEL", "qwen2.5:3b")

# Local Ollama models incur $0.00 API spend.
MODEL_COST_PER_1M = {
    "qwen2.5:3b": {"input": 0.0, "output": 0.0},
    "moondream": {"input": 0.0, "output": 0.0},
    "qwen2.5vl:3b": {"input": 0.0, "output": 0.0},
}
