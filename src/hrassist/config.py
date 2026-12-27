"""Settings, dated price table, and token counting."""
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

_CANDIDATE_ROOTS = (Path(__file__).resolve().parents[2], Path.cwd())
ROOT = next(
    (p for p in _CANDIDATE_ROOTS if (p / "config" / "price_table.yaml").exists()),
    Path(__file__).resolve().parents[2],
)
load_dotenv(ROOT / ".env", override=False)

# Bridge common env var names to what LiteLLM expects
if os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
if os.environ.get("NVIDIA_API_KEY") and not os.environ.get("NVIDIA_NIM_API_KEY"):
    os.environ["NVIDIA_NIM_API_KEY"] = os.environ["NVIDIA_API_KEY"]

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://hr:hr@localhost:5432/hr")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

LARGE_MODEL = os.environ.get("LARGE_MODEL", "gemini/gemini-3-flash-preview")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "groq/openai/gpt-oss-20b")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini/gemini-3.1-flash-lite")
GUARDRAIL_MODEL = os.environ.get("GUARDRAIL_MODEL", "gemini/gemma-4-26b-a4b-it")
GUARDRAIL_TIMEOUT_SECONDS = float(os.environ.get("GUARDRAIL_TIMEOUT_SECONDS", "15.0"))
EMBEDDER = os.environ.get("EMBEDDER", "bge")


@lru_cache
def price_table() -> dict:
    return yaml.safe_load((ROOT / "config" / "price_table.yaml").read_text(encoding="utf-8"))


def resolve_model(role: str) -> str:
    if role == "large":
        return (os.environ.get("LARGE_MODEL") or "").strip() or "gemini/gemini-3-flash-preview"
    if role == "small":
        return (os.environ.get("SMALL_MODEL") or "").strip() or "groq/openai/gpt-oss-20b"
    if role == "judge":
        return (os.environ.get("JUDGE_MODEL") or "").strip() or "gemini/gemini-3.1-flash-lite"
    if role == "guardrail":
        return (os.environ.get("GUARDRAIL_MODEL") or "").strip() or "gemini/gemma-4-26b-a4b-it"
    raise ValueError(f"Unknown model role: {role}")


def guardrail_timeout_seconds() -> float:
    raw = (os.environ.get("GUARDRAIL_TIMEOUT_SECONDS") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return GUARDRAIL_TIMEOUT_SECONDS


def has_provider_api_key(model: str) -> bool:
    """Return True if the required provider API key for `model` is set in the environment."""
    m = (model or "").strip().lower()
    if m.startswith("groq/"):
        return bool((os.environ.get("GROQ_API_KEY") or "").strip())
    if m.startswith("gemini/"):
        return bool((os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip())
    if m.startswith("openai/"):
        return bool((os.environ.get("OPENAI_API_KEY") or "").strip())
    if m.startswith("anthropic/"):
        return bool((os.environ.get("ANTHROPIC_API_KEY") or "").strip())
    if m.startswith(("nvidia_nim/", "nvidia/")):
        return bool((os.environ.get("NVIDIA_NIM_API_KEY") or os.environ.get("NVIDIA_API_KEY") or "").strip())
    return any(
        bool((os.environ.get(k) or "").strip())
        for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY")
    )


_enc = None
_tiktoken_checked = False


def count_tokens(text: str) -> int:
    global _enc, _tiktoken_checked
    s = text or ""
    if not s:
        return 0
    if not _tiktoken_checked:
        _tiktoken_checked = True
        try:
            import tiktoken
            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _enc = None
    if _enc is not None:
        return len(_enc.encode(s))
    return max(1, (len(s) + 3) // 4)
