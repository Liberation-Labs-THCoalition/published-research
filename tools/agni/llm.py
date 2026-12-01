"""Agni LLM — unified inference backend for local and frontier models.

Supports three backends:
  - ollama:   Local Ollama instance (default)
  - anthropic: Anthropic Claude API (Messages API)
  - openai:   Any OpenAI-compatible endpoint (Together, Groq, vLLM, etc.)

Configuration via environment variables:
  AGNI_LLM_BACKEND   — "ollama" (default), "anthropic", or "openai"
  AGNI_LLM_MODEL     — model name (backend-specific)
  AGNI_LLM_URL       — endpoint URL (ollama/openai only)
  AGNI_LLM_API_KEY   — API key (anthropic/openai only)
  AGNI_LLM_MAX_TOKENS — max response tokens (default 512)
  LLM_NUM_CTX        — Ollama context length in tokens (default 32768)

Per-module model override: set BOUNTY_MODEL, WOO_MODEL, AP_MODEL etc.
to override the default for specific subsystems. The module-level env var
takes precedence over AGNI_LLM_MODEL.

Credentials (2026-11-29): the anthropic backend takes an Anthropic API key from AGNI_LLM_API_KEY
(or the api_key argument) and nothing else. It never reads a Claude login, and it refuses a Claude
login token (sk-ant-oat...) passed as a key: a login is for Claude Code itself, not for scripts. To
review with Claude without a key, use agni_phases.py's `cli` backend, which runs the real Claude Code
CLI (`claude -p`) under the user's own login, or the ollama backend for a local model.
"""

import logging
import os
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

BACKEND = os.environ.get("AGNI_LLM_BACKEND", "ollama")
DEFAULT_MODEL = os.environ.get("AGNI_LLM_MODEL", "mistral:7b")
DEFAULT_URL = os.environ.get("AGNI_LLM_URL", "http://127.0.0.1:11434")
API_KEY = os.environ.get("AGNI_LLM_API_KEY", "")
MAX_TOKENS = int(os.environ.get("AGNI_LLM_MAX_TOKENS", "512"))

# infer(split_thinking=True) gives the answer and the thinking apart (2026-11-07). Joined, a draft
# verdict in a reasoning model's thinking read as the reviewer's own in agni_phases.py.
SPLITS_THINKING = True

def infer(
    prompt: str,
    system: str = "",
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: float = 0.1,
    timeout: int = 120,
    backend: Optional[str] = None,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    split_thinking: bool = False,
):
    """Run inference on any supported backend. Returns response text or None.

    With split_thinking, returns (answer, thinking) or None: Ollama's thinking for a reasoning model,
    "" for the other backends. Without it, Ollama's thinking comes joined to the answer, thinking
    first, or alone when the answer is empty, as before."""
    backend = backend or BACKEND
    model = model or DEFAULT_MODEL
    max_tokens = max_tokens or MAX_TOKENS
    url = url or DEFAULT_URL
    api_key = api_key or API_KEY

    try:
        if backend == "ollama":
            return _ollama(prompt, system, model, max_tokens, temperature, timeout, url, split_thinking)
        elif backend == "anthropic":
            out = _anthropic(prompt, system, model, max_tokens, temperature, timeout, api_key)
            return (out, "") if split_thinking and out is not None else out
        elif backend == "openai":
            out = _openai(prompt, system, model, max_tokens, temperature, timeout, url, api_key)
            return (out, "") if split_thinking and out is not None else out
        else:
            logger.error(f"Unknown backend: {backend}")
            return None
    except Exception as e:
        logger.error(f"LLM inference failed ({backend}/{model}): {e}")
        return None


def _ollama(prompt, system, model, max_tokens, temperature, timeout, url, split=False):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # num_ctx (2026-11-07): unset, Ollama trims any prompt to its default context length and says
        # nothing. A reviewer given the end of a paper still returns a confident verdict.
        "options": {"temperature": temperature, "num_predict": max_tokens,
                    "num_ctx": int(os.environ.get("LLM_NUM_CTX", "32768"))},
    }
    if system:
        body["system"] = system
    resp = requests.post(f"{url}/api/generate", json=body, timeout=timeout)
    if resp.status_code == 200:
        j = resp.json()
        out = j.get("response", "") or ""
        think = j.get("thinking", "") or ""
        if split:
            return out, think
        if think and not out.strip():
            return think
        if think:
            return think + chr(10) + chr(10) + out
        return out
    logger.warning(f"Ollama {resp.status_code}: {resp.text[:200]}")
    return None


def _anthropic(prompt, system, model, max_tokens, temperature, timeout, api_key):
    if not api_key:
        logger.error("No API key: set AGNI_LLM_API_KEY to an Anthropic API key, or use the cli "
                     "backend (claude -p) or ollama. This backend never reads a Claude login.")
        return None
    if api_key.startswith("sk-ant-oat"):
        logger.error("AGNI_LLM_API_KEY holds a Claude login token, not an API key. Refused: use an "
                     "API key, or the cli backend (claude -p) under your own login.")
        return None
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    messages = [{"role": "user", "content": prompt}]
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    if system:
        body["system"] = system
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers=headers, json=body, timeout=timeout,
    )
    # Claude 5-series rejects `temperature` outright ("deprecated for this model"),
    # so a body that is valid for 4-series 400s on 5-series. Retry once without it
    # rather than hardcoding a model allowlist that will rot the same way. 2026-08-19.
    if resp.status_code == 400 and "temperature" in resp.text:
        body.pop("temperature", None)
        logger.info("retrying without temperature (5-series model)")
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers, json=body, timeout=timeout,
        )
    if resp.status_code == 200:
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []))
    # 429 here is contention, not quota: a bare POST loses every race against clients
    # that retry. Documented 2026-08-14, unfixed until now. Bounded backoff, no jitter
    # storm -- 3 attempts, 2s/6s/14s.
    attempt = 0
    while resp.status_code == 429 and attempt < 3:
        wait = 2 + attempt * 4 + attempt * attempt * 2
        logger.info("Anthropic 429, retry %d in %ds" % (attempt + 1, wait))
        time.sleep(wait)
        attempt += 1
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers, json=body, timeout=timeout,
        )
    if resp.status_code == 200:
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []))
    logger.warning(f"Anthropic {resp.status_code}: {resp.text[:200]}")
    return None


def _openai(prompt, system, model, max_tokens, temperature, timeout, url, api_key):
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/v1/chat/completions"):
        endpoint = f"{endpoint}/v1/chat/completions"
    resp = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
    if resp.status_code == 200:
        data = resp.json()
        choices = data.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
    logger.warning(f"OpenAI-compat {resp.status_code}: {resp.text[:200]}")
    return None
