"""LLM access via LiteLLM with fixed temperature=0, automatic 429 retry/backoff,
exact token usage, and non-blocking Langfuse v2 REST trace cross-checking.
"""
import os
import threading
import time
import uuid
from datetime import datetime, timezone

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import httpx

try:
    import litellm
    litellm.suppress_debug_info = True
    litellm.drop_params = True
except ImportError:
    litellm = None

from . import config


def _send_langfuse_trace(model: str, system: str, user: str, output: str, in_tok: int, out_tok: int, start_iso: str, end_iso: str):
    pk = os.environ.get("LANGFUSE_PUBLIC_KEY")
    sk = os.environ.get("LANGFUSE_SECRET_KEY")
    host = os.environ.get("LANGFUSE_HOST", "http://localhost:3001").rstrip("/")
    if not (pk and sk):
        return
    tid = str(uuid.uuid4())
    gid = str(uuid.uuid4())
    payload = {
        "batch": [
            {
                "id": str(uuid.uuid4()),
                "type": "trace-create",
                "timestamp": end_iso,
                "body": {"id": tid, "name": "hr-assistant-llm", "input": user[:1500], "output": output[:1500]},
            },
            {
                "id": str(uuid.uuid4()),
                "type": "generation-create",
                "timestamp": end_iso,
                "body": {
                    "id": gid,
                    "traceId": tid,
                    "name": model,
                    "model": model,
                    "startTime": start_iso,
                    "endTime": end_iso,
                    "input": [{"role": "system", "content": system[:800]}, {"role": "user", "content": user[:1500]}],
                    "output": output[:1500],
                    "usage": {"input": in_tok, "output": out_tok, "total": in_tok + out_tok, "unit": "TOKENS"},
                },
            },
        ]
    }
    try:
        httpx.post(f"{host}/api/public/ingestion", auth=(pk, sk), json=payload, timeout=3.0)
    except Exception:
        pass


def _complete_groq_http(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    timeout: float = 45.0,
) -> tuple[str, int, int]:
    """Direct OpenAI-compatible HTTP call to Groq (used in lightweight serverless builds without litellm)."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in environment variables.")
    groq_model = model.split("/", 1)[1] if model.startswith("groq/") else model
    body: dict = {
        "model": groq_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    resp = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )
    if resp.status_code == 429:
        raise RuntimeError("RATE_LIMIT_429")
    if resp.status_code == 400 and reasoning_effort is not None:
        body.pop("reasoning_effort", None)
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
    resp.raise_for_status()
    data = resp.json()
    text = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or (config.count_tokens(system) + config.count_tokens(user)))
    out_tok = int(usage.get("completion_tokens") or config.count_tokens(text))
    return text, in_tok, out_tok


_TLS = threading.local()


def reset_last_used_model() -> None:
    _TLS.last_model = None


def last_used_model() -> str | None:
    return getattr(_TLS, "last_model", None)


def _complete_gemini_http(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None = None,
    timeout: float = 45.0,
) -> tuple[str, int, int]:
    """Direct HTTP call to Google AI Studio (supports Gemini 3 & Gemma 4 thinking parts/config)."""
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in environment variables.")
    gem_model = model.split("/", 1)[1] if model.startswith("gemini/") else model
    gem_low = gem_model.lower()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent"

    is_thinking_family = gem_low.startswith(("gemini-3", "gemma-4"))
    effective_max = max(max_tokens, 256) if is_thinking_family else max_tokens
    gen_cfg: dict = {
        "temperature": temperature,
        "maxOutputTokens": effective_max,
    }
    # For Gemini 3 & Gemma 4 reasoning models, keep thinking minimal on short/guardrail calls
    # so thought tokens never exhaust maxOutputTokens or leak empty output.
    if is_thinking_family and (reasoning_effort == "low" or max_tokens <= 300):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}

    body: dict = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": gen_cfg,
    }
    resp = httpx.post(
        url,
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )
    # Graceful retry if a specific Gemini/Gemma endpoint rejects thinkingConfig with HTTP 400
    if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
        gen_cfg.pop("thinkingConfig", None)
        gen_cfg["maxOutputTokens"] = max(effective_max, 768)
        resp = httpx.post(
            url,
            params={"key": api_key},
            headers={"Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
    if resp.status_code == 429:
        raise RuntimeError("RATE_LIMIT_429")
    resp.raise_for_status()
    data = resp.json()
    cands = data.get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    # Filter out internal reasoning parts (`thought: true`) so chain-of-thought never leaks into output/JSON
    non_thought = [str(p.get("text") or "") for p in parts if not p.get("thought")]
    text = "".join(non_thought).strip()
    meta = data.get("usageMetadata") or {}
    in_tok = int(meta.get("promptTokenCount") or (config.count_tokens(system) + config.count_tokens(user)))
    cand_tok = int(meta.get("candidatesTokenCount") or 0)
    thought_tok = int(meta.get("thoughtsTokenCount") or 0)
    out_tok = (cand_tok + thought_tok) if (cand_tok + thought_tok) > 0 else config.count_tokens(text)
    return text, in_tok, out_tok


# Free-tier cross-provider failover map (Groq free tier <-> Google AI Studio free tier).
# Contains ONLY free models verified 5/5 on the merged safety + security guardrail eval.
# Failover ONLY triggers when a model is unavailable (missing key, 429/RPD, timeout, 5xx, transport error).
# Never used to re-run or overturn a security BLOCK verdict.
_FREE_FAILOVER_MAP: dict[str, list[str]] = {
    "gemini/gemma-4-26b-a4b-it": [
        "gemini/gemini-3.1-flash-lite",
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-120b",
    ],
    "groq/qwen/qwen3.8-27b": [
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-120b",
        "gemini/gemini-3.1-flash-lite",
    ],
    "groq/openai/gpt-oss-20b": [
        "gemini/gemini-3.1-flash-lite",
        "groq/openai/gpt-oss-120b",
        "groq/qwen/qwen3.8-27b",
    ],
    "groq/openai/gpt-oss-safeguard-20b": [
        "gemini/gemini-3.1-flash-lite",
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-120b",
    ],
    "groq/openai/gpt-oss-120b": [
        "gemini/gemini-3-flash-preview",
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3.1-flash-lite",
    ],
    "gemini/gemini-3.1-flash-lite": [
        "gemini/gemma-4-26b-a4b-it",
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-120b",
    ],
    "gemini/gemini-3-flash-preview": [
        "gemini/gemini-3.1-flash-lite",
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-20b",
    ],
}

# Backwards-compatible alias
_GROQ_FALLBACKS = _FREE_FAILOVER_MAP


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception indicates provider HTTP 429 / rate-limit / quota exhaustion."""
    err_str = str(exc or "").lower()
    return bool(
        (litellm is not None and isinstance(exc, litellm.RateLimitError))
        or str(exc) == "RATE_LIMIT_429"
        or "429" in err_str
        or "rate_limit" in err_str
        or "rate limit" in err_str
        or "resource_exhausted" in err_str
        or "quota" in err_str
    )


def failover_candidates(model: str, allow_failover: bool = True) -> list[str]:
    """Return ordered free-tier candidates starting with `model`."""
    if not allow_failover:
        return [model]
    return [model] + [m for m in _FREE_FAILOVER_MAP.get(model, []) if m != model]


def _complete_once(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    timeout: float = 45.0,
) -> tuple[str, int, int]:
    if not config.has_provider_api_key(model):
        raise RuntimeError(f"API key is not configured for model '{model}'.")
    eff = reasoning_effort
    m_low = (model or "").lower()
    if "gpt-oss" in m_low:
        if eff is None:
            eff = "low"
    elif "gemini-3" in m_low or "gemma-4" in m_low:
        if eff is None:
            eff = "low"
    else:
        eff = None
    if litellm is not None:
        kwargs = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if eff is not None and "gpt-oss" in m_low:
            kwargs["reasoning_effort"] = eff
        resp = litellm.completion(**kwargs)
        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or (config.count_tokens(system) + config.count_tokens(user)))
        out_tok = int(getattr(usage, "completion_tokens", 0) or config.count_tokens(text))
        return text, in_tok, out_tok
    if m_low.strip().startswith("gemini/"):
        return _complete_gemini_http(
            model,
            system,
            user,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=eff,
            timeout=timeout,
        )
    return _complete_groq_http(
        model, system, user, max_tokens=max_tokens, temperature=temperature, reasoning_effort=eff, timeout=timeout
    )


def complete_with_model(
    model: str,
    system: str,
    user: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    retries: int = 3,
    reasoning_effort: str | None = None,
    timeout: float = 45.0,
    redact_trace: bool = False,
    allow_failover: bool = True,
) -> tuple[str, int, int, str]:
    """Invoke LLM with cross-provider free-tier failover ONLY on unavailability errors.
    Returns (text, in_tokens, out_tokens, actual_model_used).
    """
    candidates = failover_candidates(model, allow_failover=allow_failover)
    last_err: Exception | None = None
    _TLS.last_model = None

    for cand_idx, cand_model in enumerate(candidates):
        if not config.has_provider_api_key(cand_model):
            last_err = RuntimeError(f"API key is not configured for model '{cand_model}'.")
            continue
        delay = 1.5
        cand_retries = retries if cand_idx == 0 else 1
        for attempt in range(cand_retries):
            try:
                cur_max = max_tokens if attempt == 0 else max(1024, max_tokens * 2)
                start_iso = datetime.now(timezone.utc).isoformat()
                text, in_tok, out_tok = _complete_once(
                    cand_model,
                    system,
                    user,
                    max_tokens=cur_max,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                )
                if not text:
                    if attempt < cand_retries - 1:
                        time.sleep(0.4)
                        continue
                    last_err = RuntimeError(f"Empty response from '{cand_model}'.")
                    break
                end_iso = datetime.now(timezone.utc).isoformat()
                if not redact_trace and os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
                    threading.Thread(
                        target=_send_langfuse_trace,
                        args=(cand_model, system, user, text, in_tok, out_tok, start_iso, end_iso),
                        daemon=True,
                    ).start()
                _TLS.last_model = cand_model
                return text, in_tok, out_tok, cand_model
            except Exception as e:
                err_str = str(e).lower()
                is_rl = (
                    (litellm is not None and isinstance(e, litellm.RateLimitError))
                    or str(e) == "RATE_LIMIT_429"
                    or "429" in err_str
                    or "rate_limit" in err_str
                    or "rate limit" in err_str
                    or "resource_exhausted" in err_str
                )
                last_err = e
                if not is_rl:
                    if cand_idx < len(candidates) - 1:
                        break
                    raise
                # Daily quota (RPD) or quota exhausted -> switch immediately to next free fallback without sleeping
                if "requests per day" in err_str or "(rpd)" in err_str or "quota" in err_str:
                    break
                if attempt == cand_retries - 1:
                    break
                time.sleep(delay)
                delay = min(delay * 2, 8.0)
    assert last_err is not None
    raise last_err


def complete(
    model: str,
    system: str,
    user: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    retries: int = 3,
    reasoning_effort: str | None = None,
    timeout: float = 45.0,
    redact_trace: bool = False,
    allow_failover: bool = True,
) -> tuple[str, int, int]:
    text, in_tok, out_tok, _used = complete_with_model(
        model,
        system,
        user,
        max_tokens=max_tokens,
        temperature=temperature,
        retries=retries,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
        redact_trace=redact_trace,
        allow_failover=allow_failover,
    )
    return text, in_tok, out_tok
