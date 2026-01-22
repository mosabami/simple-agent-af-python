import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

from agent_framework import ai_function
from agent_framework.azure import AzureAIProjectAgentProvider
from azure.identity.aio import DefaultAzureCredential
from dotenv import load_dotenv
from redis import asyncio as redis_async


BASE_DIR = Path(__file__).resolve().parent
DESTINATIONS_FILE = BASE_DIR / "data" / "destinations.json"


def _parse_bool(value: Optional[str], default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def load_destination_library(path: Path = DESTINATIONS_FILE) -> List[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw_data: List[Dict[str, Any]] = json.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Destination catalog not found at {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Destination catalog JSON is invalid: {exc}") from exc

    catalog: List[Dict[str, Any]] = []
    for entry in raw_data:
        catalog.append(
            {
                **entry,
                "_tags_set": {tag.strip().lower() for tag in entry.get("tags", [])},
                "_budgets_set": {budget.strip().lower() for budget in entry.get("budgets", [])},
            }
        )
    return catalog


@dataclass
class TravelAgentConfig:
    endpoint: str
    model: str
    redis_host: str
    redis_password: Optional[str]
    redis_ssl: bool

    @classmethod
    def from_env(cls) -> "TravelAgentConfig":
        load_dotenv()
        endpoint = os.getenv("AZURE_AI_PROJECT_ENDPOINT")
        model = os.getenv("AZURE_AI_MODEL_DEPLOYMENT_NAME", "chat")
        redis_host = os.getenv("REDIS_HOST")
        redis_password = os.getenv("REDIS_PASSWORD")
        redis_ssl = _parse_bool(os.getenv("REDIS_SSL"), default=True)

        missing = [
            name
            for name, value in [
                ("AZURE_AI_PROJECT_ENDPOINT", endpoint),
                ("REDIS_HOST", redis_host),
            ]
            if not value
        ]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"Missing required environment variables: {joined}")

        return cls(
            endpoint=endpoint,
            model=model,
            redis_host=redis_host,
            redis_password=redis_password,
            redis_ssl=redis_ssl,
        )


class TravelAgentApp:
    def __init__(self, config: TravelAgentConfig, destinations: List[Dict[str, Any]]) -> None:
        self.config = config
        self.destination_library = destinations
        self.redis: Optional[redis_async.Redis] = None
        self.agent: Any = None
        self.current_user_id: Optional[str] = None
        self.current_profile: Optional[Dict[str, Any]] = None
        self.profile_cache: Dict[str, Dict[str, Any]] = {}
        self.tool_log: List[Dict[str, Any]] = []

    async def run(self) -> None:
        try:
            async with (
                DefaultAzureCredential() as credential,
                AzureAIProjectAgentProvider(
                    credential=credential,
                    project_endpoint=self.config.endpoint,
                    model=self.config.model,
                ) as provider,
            ):
                self.redis = self._create_redis_client()
                await self._ensure_redis_connection()
                self.agent = await provider.create_agent(
                    name="ContosoTravelAgent",
                    instructions=self._agent_instructions(),
                    tools=self._build_tools(),
                )
                print("=== Contoso Travel Agent ===")
                print("Manage traveler preferences, then plan journeys with option 5.")
                await self._menu_loop()
        except Exception as exc:
            print(f"Travel agent stopped: {exc}")
        finally:
            if self.redis:
                await self.redis.close()
                self.redis = None

    async def _menu_loop(self) -> None:
        actions = {
            "1": self._load_profile_flow,
            "2": self._create_profile_flow,
            "3": self._view_preferences_flow,
            "4": self._update_preferences_flow,
            "5": self._generate_itinerary_flow,
            "6": self._chat_mode_flow,
        }

        while True:
            print(
                "\n1) Load User Profile\n"
                "2) Create New Profile\n"
                "3) View Preferences\n"
                "4) Update Preferences\n"
                "5) Generate Itinerary\n"
                "6) Chat Mode\n"
                "7) Exit"
            )
            choice = input("Select an option: ").strip()

            if choice == "7":
                print("Goodbye! Safe travels.")
                break

            action = actions.get(choice)
            if not action:
                print("Invalid selection. Please choose 1-7.")
                continue

            try:
                await action()
            except Exception as exc:
                print(f"Action failed: {exc}")

    async def _load_profile_flow(self) -> None:
        user_id = self._prompt("Enter the user id to load")
        if not user_id:
            return
        profile = await self._fetch_profile(user_id, use_cache=False)
        if not profile:
            print("Profile not found.")
            return
        self.current_user_id = user_id
        self.current_profile = profile
        print("Loaded profile:")
        print(json.dumps(profile, indent=2))

    async def _create_profile_flow(self) -> None:
        user_id = self._prompt("Choose a new user id")
        if not user_id:
            return
        budget = self._prompt("Budget (shoestring/moderate/luxury)")
        interests = self._prompt_list("Interests (comma separated, e.g., food, hiking)")
        preferred_months = self._prompt_list("Preferred travel months (comma separated)")

        profile = {
            "user_id": user_id,
            "preferences": {
                "budget": budget,
                "interests": interests,
                "preferred_months": preferred_months,
            },
        }
        await self._save_profile(profile)
        self.current_user_id = user_id
        self.current_profile = profile
        print("Profile created and saved.")

    async def _view_preferences_flow(self) -> None:
        if not self.current_profile:
            print("No profile loaded. Use option 1 or 2 first.")
            return
        print(json.dumps(self.current_profile, indent=2))

    async def _update_preferences_flow(self) -> None:
        if not self.current_profile:
            print("Load a profile before updating.")
            return

        prefs = self.current_profile["preferences"]
        budget = self._prompt(
            f"Budget [{prefs.get('budget', 'unset')}], press Enter to keep",
            allow_empty=True,
        )
        interests_input = self._prompt(
            f"Interests (current: {', '.join(prefs.get('interests', []))}), press Enter to keep",
            allow_empty=True,
        )
        months_input = self._prompt(
            f"Preferred months (current: {', '.join(prefs.get('preferred_months', []))}), press Enter to keep",
            allow_empty=True,
        )

        if budget:
            prefs["budget"] = budget
        if interests_input:
            prefs["interests"] = self._split_list(interests_input)
        if months_input:
            prefs["preferred_months"] = self._split_list(months_input)

        await self._save_profile(self.current_profile)
        print("Preferences updated.")

    async def _generate_itinerary_flow(self) -> None:
        if not self.current_profile or not self.current_user_id:
            print("Load or create a profile before generating an itinerary.")
            return
        if not self.agent:
            print("Agent is not ready yet.")
            return

        trip_length = self._prompt("Trip length in days (default 3)", allow_empty=True)
        days = trip_length or "3"
        preferred_list = self.current_profile["preferences"].get("preferred_months") or ["flexible"]
        preferred_month = self._prompt(
            "Which month are we planning for? (optional, defaults to first preference)",
            allow_empty=True,
        ) or preferred_list[0]

        message = (
            "You are planning a trip. Use the Redis tools to pull the latest profile, "
            "and destination_research_helper for weather and ideas. "
            f"Traveler id: {self.current_user_id}. "
            f"Known preferences: {json.dumps(self.current_profile['preferences'])}. "
            f"Plan for {days} days targeting {preferred_month}."
        )

        try:
            response = await self.agent.run(message)
            print("\nItinerary Suggestion:\n")
            print(response)
            self._print_tool_summary()
        except Exception as exc:
            print(f"Agent run failed: {exc}")

    async def _chat_mode_flow(self) -> None:
        if not self.agent:
            print("Agent is not ready yet.")
            return
        print("Enter chat messages (type 'exit' to leave chat mode).")
        while True:
            user_text = input("You: ").strip()
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                self._print_tool_summary()
                break

            context = user_text
            if self.current_profile and self.current_user_id:
                context = (
                    f"Traveler id {self.current_user_id} context: "
                    f"{json.dumps(self.current_profile['preferences'])}.\n{user_text}"
                )

            try:
                reply = await self.agent.run(context)
                print(f"Agent: {reply}\n")
            except Exception as exc:
                print(f"Agent error: {exc}")

    def _build_tools(self) -> List[Any]:
        @ai_function(name="load_user_profile", description="Read a traveler profile from Redis cache")
        async def load_user_profile_tool(
            user_id: Annotated[str, "The traveler's unique identifier"],
        ) -> Dict[str, Any]:
            profile = await self._fetch_profile(user_id)
            self._record_tool_usage(
                "load_user_profile",
                {"user_id": user_id, "cache_hit": user_id in self.profile_cache},
            )
            return profile or self._empty_profile(user_id)

        @ai_function(
            name="save_user_profile",
            description="Persist traveler preferences back into Redis",
        )
        async def save_user_profile_tool(
            user_id: Annotated[str, "The traveler to update"],
            budget: Annotated[Optional[str], "Budget level such as shoestring/moderate/luxury"] = None,
            interests: Annotated[Optional[List[str]], "List of interests to highlight"] = None,
            preferred_months: Annotated[Optional[List[str]], "Months the traveler prefers"] = None,
        ) -> Dict[str, Any]:
            profile = await self._fetch_profile(user_id, use_cache=False) or self._empty_profile(user_id)
            prefs = profile["preferences"]
            if budget:
                prefs["budget"] = budget
            if interests is not None:
                prefs["interests"] = interests
            if preferred_months is not None:
                prefs["preferred_months"] = preferred_months
            await self._save_profile(profile)
            self._record_tool_usage("save_user_profile", {"user_id": user_id})
            return profile

        @ai_function(
            name="destination_research_helper",
            description="Suggest destinations with weather insights based on interests, month, and budget",
        )
        async def destination_research_helper(
            travel_month: Annotated[str, "Target travel month (e.g., April)"],
            interests: Annotated[List[str], "Traveler interest list"],
            budget: Annotated[str, "Budget label"],
        ) -> Dict[str, Any]:
            data = self._lookup_destinations(interests, travel_month, budget)
            self._record_tool_usage(
                "destination_research_helper",
                {"month": travel_month, "budget": budget, "interest_count": len(interests)},
            )
            return data

        return [load_user_profile_tool, save_user_profile_tool, destination_research_helper]

    def _agent_instructions(self) -> str:
        return (
            "You are Contoso Travel Planner, an Azure OpenAI-powered travel concierge. "
            "Always call load_user_profile with the provided traveler id before planning so that redis-stored preferences guide you. "
            "Use destination_research_helper whenever you need destination or weather intel and cite the insights in your response. "
            "When the traveler clarifies new preferences, call save_user_profile to persist them. "
            "Responses must include: 1) Overview, 2) Daily plan with activities, 3) Weather highlights with temperatures, 4) Budget or booking notes."
        )

    def _create_redis_client(self) -> redis_async.Redis:
        host_value = self.config.redis_host.strip()
        if host_value.startswith("redis://") or host_value.startswith("rediss://"):
            url = host_value
        else:
            scheme = "rediss" if self.config.redis_ssl else "redis"
            url = f"{scheme}://{host_value}"
        return redis_async.from_url(
            url,
            password=self.config.redis_password or None,
            encoding="utf-8",
            decode_responses=True,
        )

    async def _ensure_redis_connection(self) -> None:
        if not self.redis:
            raise RuntimeError("Redis client is not initialized")
        try:
            await self.redis.ping()
        except Exception as exc:
            raise RuntimeError(f"Unable to reach Redis: {exc}") from exc

    def _profile_key(self, user_id: str) -> str:
        return f"user:{user_id}:preferences"

    def _empty_profile(self, user_id: str) -> Dict[str, Any]:
        return {
            "user_id": user_id,
            "preferences": {
                "budget": "",
                "interests": [],
                "preferred_months": [],
            },
        }

    async def _fetch_profile(self, user_id: str, use_cache: bool = True) -> Optional[Dict[str, Any]]:
        if use_cache and user_id in self.profile_cache:
            return self.profile_cache[user_id]
        if not self.redis:
            raise RuntimeError("Redis client unavailable")
        try:
            raw = await self.redis.get(self._profile_key(user_id))
        except Exception as exc:
            raise RuntimeError(f"Redis read failed: {exc}") from exc
        if not raw:
            return None
        profile = json.loads(raw)
        self.profile_cache[user_id] = profile
        return profile

    async def _save_profile(self, profile: Dict[str, Any]) -> None:
        if not self.redis:
            raise RuntimeError("Redis client unavailable")
        try:
            await self.redis.set(self._profile_key(profile["user_id"]), json.dumps(profile))
        except Exception as exc:
            raise RuntimeError(f"Redis write failed: {exc}") from exc
        self.profile_cache[profile["user_id"]] = profile

    def _lookup_destinations(
        self,
        interests: List[str],
        travel_month: str,
        budget: str,
    ) -> Dict[str, Any]:
        month_key = self._normalize_month_key(travel_month)
        normalized_month = self._normalize_month_label(travel_month)
        interests_lower = {item.strip().lower() for item in interests if item}
        budget_lower = budget.strip().lower()

        suggestions: List[Dict[str, Any]] = []
        for entry in self.destination_library:
            tags_set = entry.get("_tags_set") or {tag.strip().lower() for tag in entry.get("tags", [])}
            budgets_set = entry.get("_budgets_set") or {budget.strip().lower() for budget in entry.get("budgets", [])}
            matched = sorted(interests_lower & tags_set)
            score = len(matched)
            if budget_lower in budgets_set:
                score += 2
            weather = entry["weather"].get(month_key) or entry["weather"]["default"]
            suggestions.append(
                {
                    "city": entry["city"],
                    "country": entry["country"],
                    "matched_interests": matched,
                    "estimated_budget": entry["budget_label"],
                    "weather_summary": f"High {weather['high_c']}C / Low {weather['low_c']}C - {weather['conditions']}",
                    "activities": entry["focus"],
                    "score": score,
                    "fallback_rank": entry["fallback_rank"],
                }
            )

        suggestions.sort(key=lambda item: (-item["score"], item["fallback_rank"]))
        trimmed: List[Dict[str, Any]] = []
        for suggestion in suggestions[:3]:
            suggestion.pop("score", None)
            suggestion.pop("fallback_rank", None)
            trimmed.append(suggestion)

        return {"month": normalized_month, "recommendations": trimmed}

    def _normalize_month_key(self, value: str) -> str:
        if not value:
            return "default"
        cleaned = value.strip().lower()
        return cleaned[:3] if len(cleaned) >= 3 else cleaned

    def _normalize_month_label(self, value: str) -> str:
        if not value:
            return "flexible months"
        return value.strip().title()

    def _prompt(self, message: str, allow_empty: bool = False) -> str:
        text = input(f"{message}: ").strip()
        if not text and not allow_empty:
            print("Input required; action skipped.")
        return text

    def _prompt_list(self, message: str) -> List[str]:
        raw = self._prompt(message, allow_empty=True)
        if not raw:
            return []
        return self._split_list(raw)

    def _split_list(self, value: str) -> List[str]:
        return [item.strip() for item in value.split(",") if item.strip()]

    def _record_tool_usage(self, name: str, details: Dict[str, Any]) -> None:
        self.tool_log.append({"name": name, "details": details})
        if len(self.tool_log) > 20:
            self.tool_log = self.tool_log[-20:]

    def _print_tool_summary(self) -> None:
        if not self.tool_log:
            return
        print("\nRecent tool activity:")
        for entry in self.tool_log[-5:]:
            print(f" - {entry['name']}: {entry['details']}")


async def main() -> None:
    try:
        config = TravelAgentConfig.from_env()
    except ValueError as err:
        print(f"Configuration error: {err}")
        return

    try:
        destinations = load_destination_library()
    except (FileNotFoundError, ValueError) as err:
        print(f"Destination data error: {err}")
        return

    app = TravelAgentApp(config, destinations)
    await app.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Closing travel agent.")
