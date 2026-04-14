"""Helpers for optional cheap-vs-strong model routing."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Optional

from utils import is_truthy_value

logger = logging.getLogger(__name__)

_ND_API_URL = "https://api.notdiamond.ai/v2/modelRouter/modelSelect"

_COMPLEX_KEYWORDS = {
    "debug",
    "debugging",
    "implement",
    "implementation",
    "refactor",
    "patch",
    "traceback",
    "stacktrace",
    "exception",
    "error",
    "analyze",
    "analysis",
    "investigate",
    "architecture",
    "design",
    "compare",
    "benchmark",
    "optimize",
    "optimise",
    "review",
    "terminal",
    "shell",
    "tool",
    "tools",
    "pytest",
    "test",
    "tests",
    "plan",
    "planning",
    "delegate",
    "subagent",
    "cron",
    "docker",
    "kubernetes",
}

_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    return is_truthy_value(value, default=default)


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def choose_cheap_model_route(user_message: str, routing_config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the configured cheap-model route when a message looks simple.

    Conservative by design: if the message has signs of code/tool/debugging/
    long-form work, keep the primary model.
    """
    cfg = routing_config or {}
    if not _coerce_bool(cfg.get("enabled"), False):
        return None

    cheap_model = cfg.get("cheap_model") or {}
    if not isinstance(cheap_model, dict):
        return None
    provider = str(cheap_model.get("provider") or "").strip().lower()
    model = str(cheap_model.get("model") or "").strip()
    if not provider or not model:
        return None

    text = (user_message or "").strip()
    if not text:
        return None

    max_chars = _coerce_int(cfg.get("max_simple_chars"), 160)
    max_words = _coerce_int(cfg.get("max_simple_words"), 28)

    if len(text) > max_chars:
        return None
    if len(text.split()) > max_words:
        return None
    if text.count("\n") > 1:
        return None
    if "```" in text or "`" in text:
        return None
    if _URL_RE.search(text):
        return None

    lowered = text.lower()
    words = {token.strip(".,:;!?()[]{}\"'`") for token in lowered.split()}
    if words & _COMPLEX_KEYWORDS:
        return None

    route = dict(cheap_model)
    route["provider"] = provider
    route["model"] = model
    route["routing_reason"] = "simple_turn"
    return route


def _notdiamond_select_model(
    messages: list,
    nd_config: dict,
) -> Optional[Dict[str, Any]]:
    """Call NotDiamond to select the optimal model from candidates.

    Returns {"provider": ..., "model": ..., "routing_reason": "notdiamond",
    "session_id": ...} on success, or None on any failure.
    """
    import httpx

    api_key_env = str(nd_config.get("api_key_env") or "NOTDIAMOND_API_KEY").strip()
    api_key = os.getenv(api_key_env, "").strip()
    if not api_key:
        logger.debug("NotDiamond routing skipped: no API key in %s", api_key_env)
        return None

    candidates = nd_config.get("candidates") or []
    if not candidates:
        logger.debug("NotDiamond routing skipped: no candidates configured")
        return None

    timeout = _coerce_int(nd_config.get("timeout"), 5)
    body: Dict[str, Any] = {
        "messages": messages,
        "llm_providers": [
            {"provider": str(c.get("provider", "")), "model": str(c.get("model", ""))}
            for c in candidates
        ],
    }
    tradeoff = str(nd_config.get("tradeoff") or "").strip().lower()
    if tradeoff in ("cost", "latency"):
        body["tradeoff"] = tradeoff
    if nd_config.get("hash_content"):
        body["hash_content"] = True
    preference_id = str(nd_config.get("preference_id") or "").strip()
    if preference_id:
        body["preference_id"] = preference_id

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                _ND_API_URL,
                json=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        logger.debug("NotDiamond API call failed: %s", exc)
        return None

    providers = data.get("providers")
    if not providers or not isinstance(providers, list):
        logger.debug("NotDiamond returned no providers: %s", data)
        return None

    selected = providers[0]
    provider = str(selected.get("provider", "")).strip()
    model = str(selected.get("model", "")).strip()
    if not provider or not model:
        logger.debug("NotDiamond returned empty provider/model: %s", selected)
        return None

    return {
        "provider": provider,
        "model": model,
        "routing_reason": "notdiamond",
        "session_id": data.get("session_id", ""),
    }


def resolve_turn_route(user_message: str, routing_config: Optional[Dict[str, Any]], primary: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the effective model/runtime for one turn.

    Returns a dict with model/runtime/signature/label fields.
    """
    cfg = routing_config or {}

    def _primary_route():
        return {
            "model": primary.get("model"),
            "runtime": {
                "api_key": primary.get("api_key"),
                "base_url": primary.get("base_url"),
                "provider": primary.get("provider"),
                "api_mode": primary.get("api_mode"),
                "command": primary.get("command"),
                "args": list(primary.get("args") or []),
                "credential_pool": primary.get("credential_pool"),
            },
            "label": None,
            "signature": (
                primary.get("model"),
                primary.get("provider"),
                primary.get("base_url"),
                primary.get("api_mode"),
                primary.get("command"),
                tuple(primary.get("args") or ()),
            ),
        }

    # Determine strategy.
    # Backward compat: no "strategy" key but enabled=True + cheap_model → heuristic.
    strategy = str(cfg.get("strategy") or "").strip().lower()
    logger.info("[routing] cfg=%s", {k: v for k, v in cfg.items() if k != "notdiamond"})
    logger.info("[routing] strategy=%r enabled=%r", strategy, cfg.get("enabled"))
    if not strategy or strategy == "off":
        if _coerce_bool(cfg.get("enabled"), False) and cfg.get("cheap_model"):
            strategy = "heuristic"
        else:
            logger.info("[routing] → primary (routing off)")
            return _primary_route()

    # ── NotDiamond ML-based routing ───────────────────────────────────
    if strategy == "notdiamond":
        if not _coerce_bool(cfg.get("enabled"), False):
            logger.info("[routing] → primary (notdiamond strategy but enabled=False)")
            return _primary_route()

        nd_config = cfg.get("notdiamond") or {}
        logger.info("[routing] calling NotDiamond with %d candidates", len(nd_config.get("candidates", [])))
        messages = [{"role": "user", "content": user_message}]
        nd_route = _notdiamond_select_model(messages, nd_config)
        if not nd_route:
            logger.info("[routing] → primary (NotDiamond returned None)")
            return _primary_route()
        logger.info("[routing] → NotDiamond selected: %s/%s", nd_route["provider"], nd_route["model"])

        # Use the primary runtime (e.g. OpenRouter) and just swap the model.
        # Aggregators like OpenRouter serve all models — we don't need to
        # resolve a new provider for the NotDiamond-selected model.
        # Model format: "provider/model" for aggregators (e.g. "openai/gpt-5"),
        # or just "model" for direct providers.
        primary_provider = str(primary.get("provider") or "").lower()
        nd_model = nd_route["model"]

        # For aggregators, use "provider/model" format (e.g. "openai/gpt-5")
        _AGGREGATORS = {"openrouter", "nous", "opencode-zen", "opencode-go", "vercel", "huggingface", "kilocode"}
        if primary_provider in _AGGREGATORS:
            nd_model = f"{nd_route['provider']}/{nd_route['model']}"

        logger.info("[routing] → using model %s via primary provider %s", nd_model, primary_provider)

        return {
            "model": nd_model,
            "runtime": {
                "api_key": primary.get("api_key"),
                "base_url": primary.get("base_url"),
                "provider": primary.get("provider"),
                "api_mode": primary.get("api_mode"),
                "command": primary.get("command"),
                "args": list(primary.get("args") or []),
                "credential_pool": primary.get("credential_pool"),
            },
            "label": f"notdiamond → {nd_model} ({primary_provider})",
            "signature": (
                nd_model,
                primary.get("provider"),
                primary.get("base_url"),
                primary.get("api_mode"),
                primary.get("command"),
                tuple(primary.get("args") or ()),
            ),
        }

    # ── Heuristic cheap-vs-strong routing ─────────────────────────────
    route = choose_cheap_model_route(user_message, cfg)
    if not route:
        return _primary_route()

    from hermes_cli.runtime_provider import resolve_runtime_provider

    explicit_api_key = None
    api_key_env = str(route.get("api_key_env") or "").strip()
    if api_key_env:
        explicit_api_key = os.getenv(api_key_env) or None

    try:
        runtime = resolve_runtime_provider(
            requested=route.get("provider"),
            explicit_api_key=explicit_api_key,
            explicit_base_url=route.get("base_url"),
        )
    except Exception:
        return _primary_route()

    return {
        "model": route.get("model"),
        "runtime": {
            "api_key": runtime.get("api_key"),
            "base_url": runtime.get("base_url"),
            "provider": runtime.get("provider"),
            "api_mode": runtime.get("api_mode"),
            "command": runtime.get("command"),
            "args": list(runtime.get("args") or []),
            "credential_pool": runtime.get("credential_pool"),
        },
        "label": f"smart route → {route.get('model')} ({runtime.get('provider')})",
        "signature": (
            route.get("model"),
            runtime.get("provider"),
            runtime.get("base_url"),
            runtime.get("api_mode"),
            runtime.get("command"),
            tuple(runtime.get("args") or ()),
        ),
    }
