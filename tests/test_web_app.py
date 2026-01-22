import asyncio
import importlib
from typing import Any, Dict, List

import pytest

import web_app as web_module


class StubAgentApp:
    def __init__(self) -> None:
        self.prompt = "Base prompt"
        self.tool_activity = [
            {"name": "weather_snapshot", "details": {"location": "Paris", "month": "July"}}
        ]
        self.profiles: Dict[str, Dict[str, Any]] = {
            "traveler": self._profile_template("traveler", "moderate")
        }

    def _profile_template(self, user_id: str, budget: str) -> Dict[str, Any]:
        return {
            "user_id": user_id,
            "preferences": {
                "budget": budget,
                "interests": ["food", "museums"],
                "preferred_months": ["May", "September"],
            },
        }

    def get_system_prompt(self) -> str:
        return self.prompt

    async def update_system_prompt(self, prompt: str) -> None:
        self.prompt = prompt or self.prompt

    async def load_profile(self, user_id: str, use_cache: bool = True) -> Dict[str, Any] | None:
        return self.profiles.get(user_id)

    async def create_profile(
        self,
        user_id: str,
        budget: str | None,
        interests: List[str],
        preferred_months: List[str],
    ) -> Dict[str, Any]:
        profile = self._profile_template(user_id, budget or "")
        profile["preferences"]["interests"] = interests
        profile["preferences"]["preferred_months"] = preferred_months
        self.profiles[user_id] = profile
        return profile

    async def update_profile_preferences(
        self,
        user_id: str,
        budget: str | None = None,
        interests: List[str] | None = None,
        preferred_months: List[str] | None = None,
    ) -> Dict[str, Any]:
        profile = self.profiles.setdefault(user_id, self._profile_template(user_id, ""))
        prefs = profile["preferences"]
        if budget is not None:
            prefs["budget"] = budget
        if interests is not None:
            prefs["interests"] = interests
        if preferred_months is not None:
            prefs["preferred_months"] = preferred_months
        return profile

    async def generate_itinerary_for_user(
        self, user_id: str, days: int, travel_month: str | None = None
    ) -> str:
        return f"Itinerary for {user_id} ({days} days in {travel_month or 'flex'})"

    async def chat_with_agent(self, user_id: str | None, message: str) -> str:
        target = user_id or "anonymous"
        return f"Chat reply for {target}: {message}"

    def recent_tool_activity(self, limit: int = 5) -> List[Dict[str, Any]]:
        return self.tool_activity[:limit]


class StubRunner:
    def __init__(self, agent_app: StubAgentApp, ready: bool = True, call_error: Exception | None = None) -> None:
        self.agent_app = agent_app
        self._ready = ready
        self._call_error = call_error

    @property
    def ready(self) -> bool:
        return self._ready

    def call(self, coro):
        if self._call_error:
            coro.close()
            raise self._call_error
        return asyncio.run(coro)


@pytest.fixture(autouse=True)
def reload_module(monkeypatch: pytest.MonkeyPatch):
    global web_module
    web_module = importlib.reload(web_module)
    monkeypatch.setattr(web_module, "render_template", lambda *_, **__: "OK")


def _build_client(module, monkeypatch, runner=None, startup_error=None):
    monkeypatch.setattr(module, "AGENT_RUNNER", runner)
    monkeypatch.setattr(module, "STARTUP_ERROR", startup_error)
    app = module.create_app()
    return app.test_client()


def test_index_route_renders(monkeypatch):
    module = web_module
    client = _build_client(module, monkeypatch, runner=StubRunner(StubAgentApp()))
    response = client.get("/")
    assert response.status_code == 200


def test_status_ready(monkeypatch):
    module = web_module
    client = _build_client(module, monkeypatch, runner=StubRunner(StubAgentApp()))
    response = client.get("/api/status")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ready"


def test_status_startup_error(monkeypatch):
    module = web_module
    client = _build_client(module, monkeypatch, runner=None, startup_error="boom")
    response = client.get("/api/status")
    assert response.status_code == 500
    assert "Startup error" in response.get_json()["error"]


def test_status_runner_unavailable(monkeypatch):
    module = web_module
    runner = StubRunner(StubAgentApp(), ready=False)
    client = _build_client(module, monkeypatch, runner=runner)
    response = client.get("/api/status")
    assert response.status_code == 503


def test_system_prompt_get(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    agent_app.prompt = "Prompt"
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    response = client.get("/api/system-prompt")
    assert response.status_code == 200
    assert response.get_json()["prompt"] == "Prompt"


def test_system_prompt_update(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    response = client.put("/api/system-prompt", json={"prompt": "New instructions"})
    assert response.status_code == 200
    assert response.get_json()["prompt"] == "New instructions"


def test_system_prompt_runner_error(monkeypatch):
    module = web_module
    runner = StubRunner(StubAgentApp(), call_error=RuntimeError("down"))
    client = _build_client(module, monkeypatch, runner=runner)
    response = client.put("/api/system-prompt", json={"prompt": "X"})
    assert response.status_code == 400


def test_get_profile_success(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    response = client.get("/api/profile/traveler")
    assert response.status_code == 200
    assert response.get_json()["profile"]["user_id"] == "traveler"


def test_get_profile_not_found(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    agent_app.profiles.clear()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    response = client.get("/api/profile/missing")
    assert response.status_code == 404


def test_get_profile_server_error(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()

    async def broken(*_args, **_kwargs):
        raise ValueError("boom")

    agent_app.load_profile = broken
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    response = client.get("/api/profile/traveler")
    assert response.status_code == 500


def test_create_profile_success(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    payload = {
        "user_id": "newuser",
        "budget": "luxury",
        "interests": "food, hiking",
        "preferred_months": ["June"],
    }
    response = client.post("/api/profile", json=payload)
    assert response.status_code == 201
    assert response.get_json()["profile"]["user_id"] == "newuser"


def test_create_profile_requires_user_id(monkeypatch):
    module = web_module
    client = _build_client(module, monkeypatch, runner=StubRunner(StubAgentApp()))
    response = client.post("/api/profile", json={"budget": "lux"})
    assert response.status_code == 400


def test_update_profile_success(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    payload = {"budget": "shoestring", "interests": ["skiing"], "preferred_months": "March"}
    response = client.put("/api/profile/traveler", json=payload)
    assert response.status_code == 200
    body = response.get_json()
    assert body["profile"]["preferences"]["budget"] == "shoestring"


def test_itinerary_success(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    payload = {"user_id": "traveler", "days": 4, "travel_month": "July"}
    response = client.post("/api/itinerary", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert "Itinerary for traveler" in data["itinerary"]
    assert data["tools"]


def test_itinerary_validates_days(monkeypatch):
    module = web_module
    agent_app = StubAgentApp()
    client = _build_client(module, monkeypatch, runner=StubRunner(agent_app))
    payload = {"user_id": "traveler", "days": "three"}
    response = client.post("/api/itinerary", json=payload)
    assert response.status_code == 400


def test_itinerary_runner_error(monkeypatch):
    module = web_module
    runner = StubRunner(StubAgentApp(), call_error=RuntimeError("down"))
    client = _build_client(module, monkeypatch, runner=runner)
    payload = {"user_id": "traveler", "days": 3}
    response = client.post("/api/itinerary", json=payload)
    assert response.status_code == 503


def test_chat_success(monkeypatch):
    module = web_module
    client = _build_client(module, monkeypatch, runner=StubRunner(StubAgentApp()))
    response = client.post("/api/chat", json={"user_id": "traveler", "message": "Hello"})
    assert response.status_code == 200
    assert "Chat reply" in response.get_json()["reply"]


def test_chat_requires_message(monkeypatch):
    module = web_module
    client = _build_client(module, monkeypatch, runner=StubRunner(StubAgentApp()))
    response = client.post("/api/chat", json={})
    assert response.status_code == 400


def test_chat_runner_error(monkeypatch):
    module = web_module
    runner = StubRunner(StubAgentApp(), call_error=RuntimeError("service down"))
    client = _build_client(module, monkeypatch, runner=runner)
    response = client.post("/api/chat", json={"message": "Hi"})
    assert response.status_code == 503
