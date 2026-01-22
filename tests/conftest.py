from typing import Dict, List

import pytest

from main import TravelAgentApp, TravelAgentConfig


class FakeRedis:
    """Minimal async Redis replacement for unit tests."""

    def __init__(self) -> None:
        self.storage: Dict[str, str] = {}
        self.get_calls = 0
        self.set_calls = 0

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        return self.storage.get(key)

    async def set(self, key: str, value: str) -> None:
        self.set_calls += 1
        self.storage[key] = value

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:  # pragma: no cover - not needed in unit tests
        return None


@pytest.fixture
def config() -> TravelAgentConfig:
    return TravelAgentConfig(
        endpoint="https://example.azure.com",
        model="test-model",
        redis_host="localhost",
        redis_password=None,
        redis_ssl=False,
    )


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def app(config: TravelAgentConfig, fake_redis: FakeRedis) -> TravelAgentApp:
    travel_app = TravelAgentApp(config)
    travel_app.redis = fake_redis
    return travel_app


@pytest.fixture
def sample_profile() -> Dict[str, Dict[str, List[str]]]:
    return {
        "user_id": "traveler",
        "preferences": {
            "budget": "moderate",
            "interests": ["food", "museums"],
            "preferred_months": ["May", "September"],
        },
    }
