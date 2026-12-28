"""LLM calls for the doctor module only: temperature 0, JSON output, same provider settings as the app.
Kept separate from api/clients/llm.py so the doctor module never changes how the patient app behaves."""

import json
import time

import httpx

from api.clients.llm import llm_configured
from api.knowledge import cache
from api.core.config import get_settings
from api.core.logging import log


_cooldown_until = 0.0


def ask_json(system: str, user: str, max_tokens: int = 1800) -> dict | None:
    """One deterministic JSON completion. Returns the parsed object, or None if the provider fails or the reply isn't JSON."""
    s = get_settings()
    if not llm_configured():
        return None
    ck = cache.key_for(s.llm_model, system, user)
    cached = cache.get(ck)
    if cached is not None:
        return cached
    global _cooldown_until
    if time.monotonic() < _cooldown_until:
        return None
    base, key = s.llm_endpoint
    body: dict = {"model": s.llm_model, "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if "gpt-oss" in s.llm_model and s.llm_reasoning_effort:
        body["reasoning_effort"] = s.llm_reasoning_effort
    try:
        r = httpx.post(f"{base.rstrip('/')}/chat/completions", json=body, timeout=min(12, s.llm_timeout_s),
                       headers={"Authorization": f"Bearer {key}"} if key else {})
        r.raise_for_status()
        data = r.json()
        reply = json.loads(data["choices"][0]["message"].get("content") or "")
        usage = data.get("usage") or {}
        log.info("doctor_llm_ok", prompt_tokens=usage.get("prompt_tokens"),
                 cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        if isinstance(reply, dict):
            cache.put(ck, reply)
            return reply
    except (json.JSONDecodeError, KeyError):
        log.warning("doctor_llm_not_json")
    except Exception as e:
        response = getattr(e, "response", None)
        status = getattr(response, "status_code", None)
        log.warning("doctor_llm_error", error=type(e).__name__, status=status)
        if status == 429:
            after = response.headers.get("retry-after", "")
            seconds = float(after) if after.replace(".", "", 1).isdigit() else 30
            _cooldown_until = time.monotonic() + max(1, seconds)
    return None
