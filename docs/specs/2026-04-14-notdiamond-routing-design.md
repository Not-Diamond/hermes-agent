# NotDiamond Router Integration Design

**Date:** 2026-04-14
**Status:** Approved
**Scope:** Add NotDiamond as a routing strategy in the existing smart model routing system

## Summary

Integrate NotDiamond's ML-based model router as a third routing strategy in `smart_model_routing.py`, alongside the existing "off" (default) and "heuristic" (keyword-based cheap-vs-strong) strategies. NotDiamond analyzes each user message and selects the optimal model from a configured candidate pool, optimizing for quality, cost, or latency. Hermes then resolves credentials for the selected model via its existing provider system and calls the LLM directly.

## Motivation

The current heuristic router uses keyword matching and message length to decide between a cheap and a strong model. It's zero-latency but crude — it can't evaluate query semantics. NotDiamond's ML-based router understands query complexity and model strengths, enabling smarter routing across N candidate models (not just binary cheap/strong). This is especially valuable for gateway deployments serving many users, where cost savings compound across thousands of turns.

## Architecture

### Flow

```
User message arrives
  -> resolve_turn_route()
    -> strategy == "off"         -> primary model (no routing)
    -> strategy == "heuristic"   -> existing keyword-based cheap/strong logic
    -> strategy == "notdiamond"  -> call NotDiamond select_model API
                                    -> returns provider + model slug
                                    -> resolve credentials via resolve_runtime_provider()
                                    -> return route dict
  -> AIAgent calls the selected LLM as normal
```

### Key constraint: route once per user turn

NotDiamond is called **only** in `resolve_turn_route()`, which runs once per user-facing turn. It is NOT called during:
- Tool-calling inner loops
- Context compression calls
- Auxiliary tasks (vision, web extraction)
- Retry/failover attempts

This addresses the latency concern — ~100-200ms added to a 2-5s LLM response is imperceptible.

### Fallback behavior

If the NotDiamond API call fails (timeout, network error, auth error, unexpected response), fall through silently to the user's primary model. Zero breakage. The error is logged at debug level.

## NotDiamond REST API

**Endpoint:** `POST https://api.notdiamond.ai/v2/modelRouter/modelSelect`

**Auth:** `Authorization: Bearer <NOTDIAMOND_API_KEY>`

**Request body:**
```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "llm_providers": [
    {"provider": "anthropic", "model": "claude-opus-4-6"},
    {"provider": "openai", "model": "gpt-5"},
    {"provider": "google", "model": "gemini-2.5-pro"}
  ],
  "tradeoff": "cost",
  "hash_content": true
}
```

**Response body:**
```json
{
  "session_id": "abc-123",
  "providers": [
    {"provider": "anthropic", "model": "claude-opus-4-6"}
  ]
}
```

**Key parameters:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `messages` | array | yes | Conversation messages in OpenAI format |
| `llm_providers` | array | yes | Candidate models to route between |
| `tradeoff` | string | no | `"cost"`, `"latency"`, or omit for quality |
| `hash_content` | bool | no | Hash message content for privacy |
| `preference_id` | string | no | Custom-trained router ID |
| `tools` | array | no | Function-calling tools (OpenAI format) |
| `max_model_depth` | int | no | Limit models considered |

## Configuration

### config.yaml changes

The existing `smart_model_routing` section gains new fields:

```yaml
smart_model_routing:
  enabled: true
  strategy: notdiamond          # "off" | "heuristic" | "notdiamond"

  # --- NotDiamond-specific ---
  notdiamond:
    api_key_env: NOTDIAMOND_API_KEY    # env var holding the API key
    tradeoff: cost                      # "quality" | "cost" | "latency"
    hash_content: true                  # hash messages before sending to ND
    preference_id: ""                   # optional: custom-trained router ID
    timeout: 5                          # seconds — fail fast, fall back to primary
    candidates:                         # models to route between
      - provider: anthropic
        model: claude-opus-4-6
      - provider: openai
        model: gpt-5
      - provider: google
        model: gemini-2.5-pro

  # --- Heuristic-specific (unchanged) ---
  max_simple_chars: 160
  max_simple_words: 28
  cheap_model:
    provider: openrouter
    model: google/gemini-3-flash-preview
```

### Environment variable

```
NOTDIAMOND_API_KEY=nd-...
```

Loaded from `~/.hermes/.env` or shell environment, consistent with all other provider keys.

### Backward compatibility

- `strategy` defaults to `"off"` if not present
- If `strategy` is absent but `enabled: true` and `cheap_model` is configured, the code treats this as `strategy: "heuristic"` — behavior is identical to today
- If `strategy` is `"notdiamond"`, `enabled` must also be `true` (the `enabled` flag remains the master switch)
- No existing config breaks

## Files changed

### `agent/smart_model_routing.py`

**New function: `choose_notdiamond_route()`**

```python
async def choose_notdiamond_route(
    messages: list[dict],
    nd_config: dict,
) -> Optional[dict]:
    """Call NotDiamond to select the optimal model from candidates.

    Returns a route dict with provider + model, or None on failure.
    """
```

- Uses `httpx.AsyncClient` (already a project dependency) to POST to the NotDiamond API
- Timeout: configurable, default 5 seconds (fail fast)
- On any error: log at debug level, return None (triggers fallback to primary)
- Extracts `providers[0].provider` and `providers[0].model` from response
- Returns a dict matching the existing route format: `{"provider": ..., "model": ..., "routing_reason": "notdiamond", "session_id": ...}`

**Modified function: `resolve_turn_route()`**

Add a branch at the top:

```python
strategy = (routing_config or {}).get("strategy", "off")

if strategy == "notdiamond":
    nd_config = (routing_config or {}).get("notdiamond", {})
    route = await choose_notdiamond_route(messages, nd_config)
    if route:
        # resolve credentials for the selected provider
        runtime = resolve_runtime_provider(requested=route["provider"], ...)
        return {"model": route["model"], "runtime": runtime, "label": f"notdiamond → ...", ...}
    # fallback to primary on failure
    return primary_route(...)

elif strategy == "heuristic":
    # existing cheap-vs-strong logic (unchanged)
    ...
```

**Note on async:** `resolve_turn_route()` is currently sync. The NotDiamond HTTP call needs async. Two options:
1. Make `resolve_turn_route()` async (preferred — the caller in `cli.py` and `gateway/run.py` is already in an async context)
2. Use `httpx.Client` (sync) with a short timeout — simpler but blocks the event loop

Decision: **Option 1 — make it async.** The call sites are already async. The heuristic path remains synchronous logic inside the async function (no performance impact).

### `hermes_cli/config.py`

Add default values for the new config fields in `DEFAULT_CONFIG["smart_model_routing"]`:

```python
"smart_model_routing": {
    "enabled": False,
    "strategy": "off",
    "notdiamond": {
        "api_key_env": "NOTDIAMOND_API_KEY",
        "tradeoff": "cost",
        "hash_content": True,
        "preference_id": "",
        "timeout": 5,
        "candidates": [],
    },
    "max_simple_chars": 160,
    "max_simple_words": 28,
    "cheap_model": {},
}
```

### `hermes_cli/config.py` (template comments)

Add documented example in the config template comments (the `# smart_model_routing:` block) showing the NotDiamond configuration.

### `cli.py`

Update `_resolve_turn_agent_config()` to await the now-async `resolve_turn_route()`. This method is called from an async context, so the change is straightforward.

### `gateway/run.py`

Same — `_resolve_turn_agent_config()` in the gateway runner is already async. Update to await the routing call.

### `hermes_cli/auth.py`

Add a `PROVIDER_REGISTRY` entry for NotDiamond (for `hermes doctor` credential checking):

```python
ProviderRegistryEntry(
    id="notdiamond",
    name="Not Diamond",
    auth_type="api_key",
    env_vars=("NOTDIAMOND_API_KEY",),
    check_url="https://api.notdiamond.ai/v2/health",
)
```

### `hermes_cli/doctor.py`

Add NotDiamond to the provider health checks so `hermes doctor` can verify the API key works.

## Messages sent to NotDiamond

To keep the request lightweight and privacy-conscious:

- Send only the **last user message** and the **system prompt** (not full conversation history) — this is what the router needs to assess query complexity
- Enable `hash_content: true` by default — NotDiamond hashes message content so they don't store raw text
- Do NOT send tool call results, assistant responses, or intermediate messages

## What we are NOT doing

- **NotDiamond as a provider** — we are not registering NotDiamond as an LLM provider. It's a routing layer only.
- **NotDiamond SDK dependency** — we use raw httpx, not `pip install notdiamond`. Zero new dependencies.
- **Routing on every LLM call** — only user-facing turns.
- **Custom router training** — out of scope for v1. The `preference_id` field is there for future use.
- **CLI `/routing` command** — desirable but separate follow-up work.
- **Feedback loop** — NotDiamond supports sending outcome feedback to improve routing. Out of scope for v1.

## Testing

### Unit tests

- `test_choose_notdiamond_route_success` — mock httpx response, verify correct model/provider extraction
- `test_choose_notdiamond_route_timeout` — mock timeout, verify returns None
- `test_choose_notdiamond_route_bad_response` — mock malformed JSON, verify returns None
- `test_choose_notdiamond_route_no_api_key` — verify returns None when env var missing
- `test_resolve_turn_route_notdiamond_strategy` — verify strategy branching
- `test_resolve_turn_route_notdiamond_fallback` — verify fallback to primary on ND failure
- `test_backward_compat_no_strategy_field` — verify existing heuristic configs still work

### Integration test (manual)

- Configure NotDiamond with 3 candidate models
- Send varied queries (simple greeting, complex debugging request, code review)
- Verify different models are selected based on query complexity
- Verify the selected model's response streams correctly
- Verify fallback works when NOTDIAMOND_API_KEY is invalid

## Estimated scope

~100-150 lines of new code in `smart_model_routing.py`, ~20 lines of config defaults, ~10 lines each in `cli.py` and `gateway/run.py` for the async change, ~10 lines in `auth.py`/`doctor.py`. Total: ~200 lines of production code + tests.
