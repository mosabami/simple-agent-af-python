import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import main
from main import TravelAgentConfig, _parse_bool


@pytest.mark.parametrize("value", ["1", "true", "YES", "On"])
def test_parse_bool_truthy_values(value: str) -> None:
    assert _parse_bool(value, default=False) is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "random"])
def test_parse_bool_falsey_values(value: str) -> None:
    assert _parse_bool(value, default=True) is False


def test_parse_bool_none_returns_default() -> None:
    assert _parse_bool(None, default=False) is False


def test_config_from_env_missing_required_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.delenv("AZURE_AI_PROJECT_ENDPOINT", raising=False)
    monkeypatch.delenv("REDIS_HOST", raising=False)
    with pytest.raises(ValueError) as exc:
        TravelAgentConfig.from_env()
    assert "AZURE_AI_PROJECT_ENDPOINT" in str(exc.value)


def test_config_from_env_applies_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.setenv("AZURE_AI_PROJECT_ENDPOINT", "https://example.azure.com")
    monkeypatch.setenv("REDIS_HOST", "redis.internal")
    monkeypatch.delenv("AZURE_AI_MODEL_DEPLOYMENT_NAME", raising=False)
    monkeypatch.delenv("REDIS_SSL", raising=False)
    config = TravelAgentConfig.from_env()
    assert config.model == "chat"
    assert config.redis_ssl is True


def test_config_from_env_parses_redis_ssl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.setenv("AZURE_AI_PROJECT_ENDPOINT", "https://example.azure.com")
    monkeypatch.setenv("AZURE_AI_MODEL_DEPLOYMENT_NAME", "planner")
    monkeypatch.setenv("REDIS_HOST", "redis.example")
    monkeypatch.setenv("REDIS_SSL", "false")
    config = TravelAgentConfig.from_env()
    assert config.redis_ssl is False
    assert config.model == "planner"


@pytest.mark.asyncio
async def test_load_profile_uses_cache_when_available(app) -> None:
    cached_profile = {"user_id": "user42", "preferences": {}}
    app.profile_cache["user42"] = cached_profile
    redis_get = AsyncMock()
    app.redis = SimpleNamespace(get=redis_get)
    result = await app.load_profile("user42")
    assert result is cached_profile
    redis_get.assert_not_called()


@pytest.mark.asyncio
async def test_create_profile_persists_and_sets_cache(app, fake_redis) -> None:
    app.redis = fake_redis
    profile = await app.create_profile("alex", "luxury", ["food"], ["July"])
    key = app._profile_key("alex")
    assert key in fake_redis.storage
    stored = json.loads(fake_redis.storage[key])
    assert stored["preferences"]["budget"] == "luxury"
    assert app.profile_cache["alex"]["preferences"]["interests"] == ["food"]
    assert profile == stored


@pytest.mark.asyncio
async def test_update_profile_preferences_overrides_existing(app, fake_redis, sample_profile) -> None:
    app.redis = fake_redis
    key = app._profile_key(sample_profile["user_id"])
    fake_redis.storage[key] = json.dumps(sample_profile)
    updated = await app.update_profile_preferences(
        sample_profile["user_id"],
        budget="shoestring",
        interests=["surfing"],
        preferred_months=["March"],
    )
    assert updated["preferences"]["budget"] == "shoestring"
    assert updated["preferences"]["interests"] == ["surfing"]
    assert json.loads(fake_redis.storage[key])["preferences"]["preferred_months"] == ["March"]


@pytest.mark.asyncio
async def test_generate_itinerary_builds_prompt_and_returns_text(app, fake_redis, sample_profile) -> None:
    app.redis = fake_redis
    key = app._profile_key(sample_profile["user_id"])
    fake_redis.storage[key] = json.dumps(sample_profile)
    agent = SimpleNamespace(run=AsyncMock(return_value="Trip plan"))
    app.agent = agent
    result = await app.generate_itinerary_for_user(sample_profile["user_id"], 4, "June")
    assert result == "Trip plan"
    call_args = agent.run.await_args[0][0]
    assert sample_profile["user_id"] in call_args
    assert "Plan for 4 days" in call_args
    assert "June" in call_args


@pytest.mark.asyncio
async def test_chat_with_agent_tracks_conversation(app, fake_redis, sample_profile) -> None:
    app.redis = fake_redis
    key = app._profile_key(sample_profile["user_id"])
    fake_redis.storage[key] = json.dumps(sample_profile)
    agent = SimpleNamespace(run=AsyncMock(side_effect=["First reply", "Second reply"]))
    app.agent = agent

    first = await app.chat_with_agent(sample_profile["user_id"], "Hello")
    assert first == "First reply"
    second = await app.chat_with_agent(sample_profile["user_id"], "More ideas")
    assert second == "Second reply"
    history = app.conversation_history[app._conversation_key(sample_profile["user_id"])]
    assert len(history) == 4  # user + agent per message
    second_context = agent.run.await_args_list[1][0][0]
    assert "Conversation so far" in second_context
    assert "preferred_months" in second_context


class _DummyResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


@pytest.mark.asyncio
async def test_fetch_weather_snapshot_success(monkeypatch: pytest.MonkeyPatch, app) -> None:
    calls = []

    class DummyClient:
        def __init__(self, *args, **kwargs):
            self.payloads = [
                {"results": [{"latitude": 10.0, "longitude": 20.0}]},
                {"daily": {"temperature_2m_max": [30.0], "temperature_2m_min": [18.5]}},
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            calls.append({"url": url, "params": params})
            return _DummyResponse(self.payloads.pop(0))

    monkeypatch.setattr(main, "httpx", SimpleNamespace(AsyncClient=DummyClient))

    summary = await app._fetch_weather_snapshot("Paris", "July")
    assert summary == "Avg highs 30.0°C / lows 18.5°C"
    assert len(calls) == 2
    assert "geocoding-api" in calls[0]["url"]
    assert "climate-api" in calls[1]["url"]


@pytest.mark.asyncio
async def test_fetch_weather_snapshot_missing_geo(monkeypatch: pytest.MonkeyPatch, app) -> None:
    class DummyClient:
        def __init__(self, *args, **kwargs):
            self.payloads = [{"results": []}]

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            return _DummyResponse(self.payloads.pop(0))

    monkeypatch.setattr(main, "httpx", SimpleNamespace(AsyncClient=DummyClient))
    summary = await app._fetch_weather_snapshot("Nowhere", "July")
    assert summary is None


@pytest.mark.asyncio
async def test_build_tools_records_usage(monkeypatch: pytest.MonkeyPatch, app, fake_redis, sample_profile) -> None:
    def fake_ai_function(**_kwargs):
        def decorator(fn):
            return fn

        return decorator

    monkeypatch.setattr(main, "ai_function", fake_ai_function)
    monkeypatch.setattr(main, "HostedWebSearchTool", lambda: "search")
    app.redis = fake_redis
    key = app._profile_key(sample_profile["user_id"])
    fake_redis.storage[key] = json.dumps(sample_profile)
    recorded = []
    app._record_tool_usage = lambda name, details: recorded.append((name, details))
    app._fetch_weather_snapshot = AsyncMock(return_value="Warm")

    tools = app._build_tools()
    tool_map = {tool.__name__: tool for tool in tools if callable(tool)}

    await tool_map["load_user_profile_tool"](sample_profile["user_id"])
    await tool_map["save_user_profile_tool"](sample_profile["user_id"], budget="premium")
    await tool_map["weather_snapshot_tool"]("Paris", "July")

    assert [name for name, _ in recorded] == [
        "load_user_profile",
        "save_user_profile",
        "weather_snapshot",
    ]


@pytest.mark.asyncio
async def test_rebuild_agent_requires_provider(app) -> None:
    with pytest.raises(RuntimeError):
        await app._rebuild_agent()


@pytest.mark.asyncio
async def test_rebuild_agent_populates_agent(monkeypatch: pytest.MonkeyPatch, app) -> None:
    agent_instance = object()

    class DummyProvider:
        def __init__(self):
            self.calls = []

        async def create_agent(self, **kwargs):
            self.calls.append(kwargs)
            return agent_instance

    app.provider = DummyProvider()
    app._build_tools = lambda: ["tool"]

    await app._rebuild_agent()
    assert app.agent is agent_instance
    assert app.provider.calls and app.provider.calls[0]["name"] == "ContosoTravelAgent"
