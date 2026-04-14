import pytest
from agent.smart_model_routing import choose_cheap_model_route


_BASE_CONFIG = {
    "enabled": True,
    "cheap_model": {
        "provider": "openrouter",
        "model": "google/gemini-2.5-flash",
    },
}


def test_returns_none_when_disabled():
    cfg = {**_BASE_CONFIG, "enabled": False}
    assert choose_cheap_model_route("what time is it in tokyo?", cfg) is None


def test_routes_short_simple_prompt():
    result = choose_cheap_model_route("what time is it in tokyo?", _BASE_CONFIG)
    assert result is not None
    assert result["provider"] == "openrouter"
    assert result["model"] == "google/gemini-2.5-flash"
    assert result["routing_reason"] == "simple_turn"


def test_skips_long_prompt():
    prompt = "please summarize this carefully " * 20
    assert choose_cheap_model_route(prompt, _BASE_CONFIG) is None


def test_skips_code_like_prompt():
    prompt = "debug this traceback: ```python\nraise ValueError('bad')\n```"
    assert choose_cheap_model_route(prompt, _BASE_CONFIG) is None


def test_skips_tool_heavy_prompt_keywords():
    prompt = "implement a patch for this docker error"
    assert choose_cheap_model_route(prompt, _BASE_CONFIG) is None


def test_resolve_turn_route_falls_back_to_primary_when_route_runtime_cannot_be_resolved(monkeypatch):
    from agent.smart_model_routing import resolve_turn_route

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("bad route")),
    )
    result = resolve_turn_route(
        "what time is it in tokyo?",
        _BASE_CONFIG,
        {
            "model": "anthropic/claude-sonnet-4",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_mode": "chat_completions",
            "api_key": "sk-primary",
        },
    )
    assert result["model"] == "anthropic/claude-sonnet-4"
    assert result["runtime"]["provider"] == "openrouter"
    assert result["label"] is None


# ── NotDiamond routing tests ──────────────────────────────────────────

_ND_CONFIG = {
    "api_key_env": "NOTDIAMOND_API_KEY",
    "tradeoff": "cost",
    "hash_content": False,
    "preference_id": "",
    "timeout": 5,
    "candidates": [
        {"provider": "anthropic", "model": "claude-opus-4-6"},
        {"provider": "openai", "model": "gpt-5"},
    ],
}


class _FakeResponse:
    """Minimal httpx.Response stand-in."""
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")


def test_notdiamond_select_model_success(monkeypatch):
    from agent.smart_model_routing import _notdiamond_select_model

    monkeypatch.setenv("NOTDIAMOND_API_KEY", "nd-test-key")

    def mock_post(self, url, **kwargs):
        return _FakeResponse(200, {
            "session_id": "sess-abc",
            "providers": [{"provider": "openai", "model": "gpt-5"}],
        })

    monkeypatch.setattr("httpx.Client.post", mock_post)
    result = _notdiamond_select_model(
        [{"role": "user", "content": "hello"}],
        _ND_CONFIG,
    )
    assert result is not None
    assert result["provider"] == "openai"
    assert result["model"] == "gpt-5"
    assert result["routing_reason"] == "notdiamond"
    assert result["session_id"] == "sess-abc"


def test_notdiamond_select_model_timeout(monkeypatch):
    from agent.smart_model_routing import _notdiamond_select_model
    import httpx

    monkeypatch.setenv("NOTDIAMOND_API_KEY", "nd-test-key")

    def mock_post(self, url, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr("httpx.Client.post", mock_post)
    result = _notdiamond_select_model(
        [{"role": "user", "content": "hello"}],
        _ND_CONFIG,
    )
    assert result is None


def test_notdiamond_select_model_bad_response(monkeypatch):
    from agent.smart_model_routing import _notdiamond_select_model

    monkeypatch.setenv("NOTDIAMOND_API_KEY", "nd-test-key")

    def mock_post(self, url, **kwargs):
        return _FakeResponse(200, {"unexpected": "format"})

    monkeypatch.setattr("httpx.Client.post", mock_post)
    result = _notdiamond_select_model(
        [{"role": "user", "content": "hello"}],
        _ND_CONFIG,
    )
    assert result is None


def test_notdiamond_select_model_no_api_key(monkeypatch):
    from agent.smart_model_routing import _notdiamond_select_model

    monkeypatch.delenv("NOTDIAMOND_API_KEY", raising=False)
    result = _notdiamond_select_model(
        [{"role": "user", "content": "hello"}],
        _ND_CONFIG,
    )
    assert result is None


def test_notdiamond_select_model_http_error(monkeypatch):
    from agent.smart_model_routing import _notdiamond_select_model

    monkeypatch.setenv("NOTDIAMOND_API_KEY", "nd-test-key")

    def mock_post(self, url, **kwargs):
        return _FakeResponse(401, {"error": "unauthorized"})

    monkeypatch.setattr("httpx.Client.post", mock_post)
    result = _notdiamond_select_model(
        [{"role": "user", "content": "hello"}],
        _ND_CONFIG,
    )
    assert result is None


# ── resolve_turn_route with NotDiamond strategy ──────────────────────

_ND_ROUTING_CONFIG = {
    "enabled": True,
    "strategy": "notdiamond",
    "notdiamond": _ND_CONFIG,
}

_PRIMARY = {
    "model": "anthropic/claude-sonnet-4",
    "provider": "openrouter",
    "base_url": "https://openrouter.ai/api/v1",
    "api_mode": "chat_completions",
    "api_key": "sk-primary",
}


def test_resolve_turn_route_notdiamond_strategy(monkeypatch):
    from agent.smart_model_routing import resolve_turn_route

    monkeypatch.setenv("NOTDIAMOND_API_KEY", "nd-test-key")

    def mock_post(self, url, **kwargs):
        return _FakeResponse(200, {
            "session_id": "sess-xyz",
            "providers": [{"provider": "anthropic", "model": "claude-opus-4-6"}],
        })

    monkeypatch.setattr("httpx.Client.post", mock_post)
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kwargs: {
            "api_key": "sk-anthropic",
            "base_url": "https://api.anthropic.com",
            "provider": "anthropic",
            "api_mode": "anthropic_messages",
            "command": None,
            "args": [],
            "credential_pool": None,
        },
    )

    result = resolve_turn_route(
        "Explain quantum computing in detail",
        _ND_ROUTING_CONFIG,
        _PRIMARY,
    )
    assert result["model"] == "claude-opus-4-6"
    assert result["runtime"]["provider"] == "anthropic"
    assert "notdiamond" in (result["label"] or "")


def test_resolve_turn_route_notdiamond_fallback_on_failure(monkeypatch):
    from agent.smart_model_routing import resolve_turn_route
    import httpx

    monkeypatch.setenv("NOTDIAMOND_API_KEY", "nd-test-key")

    def mock_post(self, url, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr("httpx.Client.post", mock_post)

    result = resolve_turn_route(
        "hello",
        _ND_ROUTING_CONFIG,
        _PRIMARY,
    )
    assert result["model"] == "anthropic/claude-sonnet-4"
    assert result["runtime"]["provider"] == "openrouter"
    assert result["label"] is None


def test_resolve_turn_route_backward_compat_no_strategy(monkeypatch):
    """Old config with enabled=true and cheap_model but no strategy field
    should behave as heuristic routing."""
    from agent.smart_model_routing import resolve_turn_route

    old_config = {
        "enabled": True,
        "cheap_model": {
            "provider": "openrouter",
            "model": "google/gemini-2.5-flash",
        },
    }

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kwargs: {
            "api_key": "sk-or",
            "base_url": "https://openrouter.ai/api/v1",
            "provider": "openrouter",
            "api_mode": "chat_completions",
            "command": None,
            "args": [],
            "credential_pool": None,
        },
    )

    result = resolve_turn_route(
        "hi",
        old_config,
        _PRIMARY,
    )
    assert result["model"] == "google/gemini-2.5-flash"
    assert "smart route" in (result["label"] or "")
