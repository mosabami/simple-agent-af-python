import asyncio
import calendar
import json
import logging
import os
from dataclasses import dataclass
from datetime import date, datetime
from typing import Annotated, Any, Dict, List, Optional, Tuple

from agent_framework import HostedWebSearchTool, ai_function
from agent_framework.azure import AzureAIProjectAgentProvider
from azure.identity.aio import DefaultAzureCredential
from dotenv import load_dotenv
import httpx
from redis import asyncio as redis_async


logger = logging.getLogger(__name__)


def _parse_bool(value: Optional[str], default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}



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
    def __init__(self, config: TravelAgentConfig) -> None:
        self.config = config
        self.redis: Optional[redis_async.Redis] = None
        self.agent: Any = None
        self.evaluator_agent: Any = None
        self.provider: Optional[AzureAIProjectAgentProvider] = None
        self.agent_instructions = self._agent_instructions()
        self.evaluation_prompt = self._default_evaluation_prompt()
        self._credential_cm: Optional[DefaultAzureCredential] = None
        self._provider_cm: Optional[AzureAIProjectAgentProvider] = None
        self._started = False
        self.current_user_id: Optional[str] = None
        self.current_profile: Optional[Dict[str, Any]] = None
        self.profile_cache: Dict[str, Dict[str, Any]] = {}
        self.tool_log: List[Dict[str, Any]] = []
        self.conversation_history: Dict[str, List[Dict[str, str]]] = {}

    async def start(self) -> None:
        if self._started:
            return
        try:
            self._credential_cm = DefaultAzureCredential()
            await self._credential_cm.__aenter__()
            self._provider_cm = AzureAIProjectAgentProvider(
                credential=self._credential_cm,
                project_endpoint=self.config.endpoint,
                model=self.config.model,
            )
            self.provider = await self._provider_cm.__aenter__()
            self.redis = self._create_redis_client()
            await self._ensure_redis_connection()
            await self._rebuild_agent()
            await self._rebuild_evaluator()
            self._started = True
        except Exception:
            await self.stop()
            raise

    async def stop(self) -> None:
        if self.redis:
            await self.redis.close()
            self.redis = None
        self.agent = None
        self.evaluator_agent = None
        self.provider = None
        self._started = False
        if self._provider_cm:
            await self._provider_cm.__aexit__(None, None, None)
            self._provider_cm = None
        if self._credential_cm:
            await self._credential_cm.__aexit__(None, None, None)
            self._credential_cm = None

    async def _rebuild_agent(self) -> None:
        if not self.provider:
            raise RuntimeError("Agent provider unavailable")
        self.agent = await self.provider.create_agent(
            name="ContosoTravelAgent",
            instructions=self.agent_instructions,
            tools=self._build_tools(),
        )

    async def _rebuild_evaluator(self) -> None:
        if not self.provider:
            raise RuntimeError("Agent provider unavailable")
        instructions = self._evaluation_agent_instructions()
        self.evaluator_agent = await self.provider.create_agent(
            name="ContosoTravelEvaluator",
            instructions=instructions,
            tools=[],
        )

    def _require_agent(self) -> None:
        if not self.agent:
            raise RuntimeError("Agent is not ready yet")

    def _require_evaluator(self) -> None:
        if not self.evaluator_agent:
            raise RuntimeError("Evaluation agent is not ready yet")

    async def run(self) -> None:
        try:
            await self.start()
            print("=== Contoso Travel Agent ===")
            print("Manage traveler preferences, then plan journeys with option 5.")
            await self._menu_loop()
        except Exception as exc:
            print(f"Travel agent stopped: {exc}")
        finally:
            await self.stop()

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
        profile = await self.load_profile(user_id, use_cache=False)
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

        profile = await self.create_profile(user_id, budget, interests, preferred_months)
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

        interests = self._split_list(interests_input) if interests_input else None
        months = self._split_list(months_input) if months_input else None
        self.current_profile = await self.update_profile_preferences(
            self.current_user_id,
            budget=budget or None,
            interests=interests,
            preferred_months=months,
        )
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

        try:
            response = await self.generate_itinerary_for_user(
                self.current_user_id,
                int(days) if days.isdigit() else 3,
                preferred_month,
            )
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
                reply = await self.chat_with_agent(self.current_user_id, user_text)
                print(f"Agent: {reply}\n")
            except Exception as exc:
                print(f"Agent error: {exc}")

    async def load_profile(self, user_id: str, use_cache: bool = True) -> Optional[Dict[str, Any]]:
        return await self._fetch_profile(user_id, use_cache=use_cache)

    async def create_profile(
        self,
        user_id: str,
        budget: Optional[str],
        interests: List[str],
        preferred_months: List[str],
    ) -> Dict[str, Any]:
        profile = self._empty_profile(user_id)
        prefs = profile["preferences"]
        prefs["budget"] = budget or ""
        prefs["interests"] = interests
        prefs["preferred_months"] = preferred_months
        await self._save_profile(profile)
        self.current_user_id = user_id
        self.current_profile = profile
        return profile

    async def update_profile_preferences(
        self,
        user_id: str,
        budget: Optional[str] = None,
        interests: Optional[List[str]] = None,
        preferred_months: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        profile = await self._fetch_profile(user_id, use_cache=False) or self._empty_profile(user_id)
        prefs = profile["preferences"]
        if budget is not None:
            prefs["budget"] = budget
        if interests is not None:
            prefs["interests"] = interests
        if preferred_months is not None:
            prefs["preferred_months"] = preferred_months
        await self._save_profile(profile)
        self.current_user_id = user_id
        self.current_profile = profile
        return profile

    async def generate_itinerary_for_user(
        self,
        user_id: str,
        days: int,
        travel_month: Optional[str] = None,
    ) -> str:
        profile = await self._fetch_profile(user_id)
        if not profile:
            raise ValueError("Profile not found.")
        preferred_list = profile["preferences"].get("preferred_months") or ["flexible"]
        month = travel_month or preferred_list[0]
        message = (
            "You are planning a trip. Use the Redis tools to pull the latest profile, "
            "call the hosted web search tool for fresh ideas, and weather_snapshot for temperatures. "
            f"Traveler id: {user_id}. "
            f"Known preferences: {json.dumps(profile['preferences'])}. "
            f"Plan for {days} days targeting {month}."
        )
        self._require_agent()
        result = await self.agent.run(message)
        return self._coerce_agent_output(result)

    async def evaluate_response(self, response_text: str) -> Dict[str, Any]:
        if not response_text or not response_text.strip():
            raise ValueError("A response body is required for evaluation.")
        self._require_evaluator()
        prompt = (
            "Assess how well the following Contoso Travel agent reply satisfies the evaluation criteria. "
            "Score it from 1 (unusable) to 10 (excellent) and explain why.\n\n"
            "Response to score:\n"
            f"{response_text.strip()}"
        )
        result = await self.evaluator_agent.run(prompt)
        text = self._coerce_agent_output(result)
        return self._parse_evaluation_output(text)

    async def chat_with_agent(self, user_id: Optional[str], message: str) -> str:
        self._require_agent()
        key = self._conversation_key(user_id)
        context_parts: List[str] = []
        if user_id:
            profile = await self._fetch_profile(user_id)
            if profile:
                context_parts.append(
                    f"Traveler id {user_id} context: {json.dumps(profile['preferences'])}."
                )
        transcript = self._conversation_transcript(key)
        if transcript:
            context_parts.append("Conversation so far:\n" + transcript)
        context_parts.append(f"Traveler says: {message}")
        context = "\n\n".join(context_parts)
        self._record_conversation(key, "user", message)
        result = await self.agent.run(context)
        response_text = self._coerce_agent_output(result)
        self._record_conversation(key, "agent", response_text)
        return response_text

    def get_system_prompt(self) -> str:
        return self.agent_instructions

    async def update_system_prompt(self, instructions: str) -> None:
        text = instructions.strip() if instructions else self._agent_instructions()
        if text == self.agent_instructions:
            return
        self.agent_instructions = text
        if self.provider:
            await self._rebuild_agent()

    def get_evaluation_prompt(self) -> str:
        return self.evaluation_prompt

    async def update_evaluation_prompt(self, instructions: str) -> None:
        text = instructions.strip() if instructions else self._default_evaluation_prompt()
        if not text:
            text = self._default_evaluation_prompt()
        if text == self.evaluation_prompt:
            return
        self.evaluation_prompt = text
        if self.provider:
            await self._rebuild_evaluator()

    def recent_tool_activity(self, limit: int = 5) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        return self.tool_log[-limit:]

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
            name="weather_snapshot",
            description="Retrieve average highs/lows for a destination during a future travel month",
        )
        async def weather_snapshot_tool(
            location: Annotated[str, "City or region to research"],
            travel_month: Annotated[str, "Target travel month (e.g., July)"],
        ) -> Dict[str, Any]:
            month_label = self._normalize_month_label(travel_month)
            summary = await self._fetch_weather_snapshot(location, month_label)
            self._record_tool_usage(
                "weather_snapshot",
                {"location": location, "month": month_label, "available": bool(summary)},
            )
            return {
                "location": location,
                "month": month_label,
                "summary": summary or "Weather data unavailable",
            }

        return [
            load_user_profile_tool,
            save_user_profile_tool,
            weather_snapshot_tool,
            HostedWebSearchTool(),
        ]

    def _agent_instructions(self) -> str:
        return (
            "You are Contoso Travel Planner, an Azure OpenAI-powered travel concierge. "
            "Always call load_user_profile with the provided traveler id before planning so that redis-stored preferences guide you. "
            "Use the Azure AI web search tool (connected via Bing) for live travel research and cite trustworthy links in every long-form answer. "
            "When you need verified temperature ranges, call weather_snapshot to pull climatology data before finalizing an itinerary. "
            "When the traveler clarifies new preferences, call save_user_profile to persist them. "
            "Responses must include: 1) Overview, 2) Daily plan with activities, 3) Weather highlights with temperatures, 4) Budget or booking notes."
        )

    def _default_evaluation_prompt(self) -> str:
        return (
            "You are Contoso Travel Quality Rater. Evaluate travel itineraries for personalization, "
            "fresh research citations, accurate weather integration, and actionable budgeting guidance. "
            "Reward concise yet thorough plans that clearly address the traveler profile."
        )

    def _evaluation_agent_instructions(self) -> str:
        base = (self.evaluation_prompt or "").strip()
        if not base:
            base = self._default_evaluation_prompt()
        return (
            f"{base}\n\n"
            "Always respond with a strict JSON object containing exactly two keys: "
            "\"score\" (an integer between 1 and 10) and \"justification\" (a single concise sentence). "
            "Return only JSON with no commentary."
        )

    def _conversation_key(self, user_id: Optional[str]) -> str:
        return user_id or "_anonymous"

    def _record_conversation(self, key: str, role: str, content: str) -> None:
        history = self.conversation_history.setdefault(key, [])
        history.append({"role": role, "content": content})
        if len(history) > 20:
            self.conversation_history[key] = history[-20:]

    def _conversation_transcript(self, key: str, limit: int = 10) -> str:
        history = self.conversation_history.get(key, [])
        if not history:
            return ""
        lines: List[str] = []
        for entry in history[-limit:]:
            speaker = "Traveler" if entry.get("role") == "user" else "Agent"
            lines.append(f"{speaker}: {entry.get('content', '')}")
        return "\n".join(lines)

    def _coerce_agent_output(self, raw: Any) -> str:
        if raw is None:
            return ""
        if isinstance(raw, str):
            return raw
        text = getattr(raw, "output_text", None)
        if callable(text):
            try:
                text = text()
            except Exception:
                text = None
        if isinstance(text, str) and text.strip():
            return text
        text_attr = getattr(raw, "text", None)
        if isinstance(text_attr, str) and text_attr.strip():
            return text_attr
        return str(raw)

    def _parse_evaluation_output(self, text: str) -> Dict[str, Any]:
        raw_text = (text or "").strip()
        if not raw_text:
            return {
                "score": None,
                "justification": "Evaluator returned an empty response.",
                "raw_response": raw_text,
            }
        candidates = [raw_text]
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidates.append(raw_text[start : end + 1])
        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            try:
                return self._normalize_eval_payload(data, raw_text)
            except (ValueError, TypeError):
                continue
        return {
            "score": None,
            "justification": "Unable to parse evaluator output.",
            "raw_response": raw_text,
        }

    def _normalize_eval_payload(self, data: Any, raw_text: str) -> Dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("Evaluator output must be a JSON object")
        score_value = data.get("score")
        if isinstance(score_value, str) and score_value.strip().isdigit():
            score_value = int(score_value.strip())
        elif isinstance(score_value, (int, float)):
            score_value = int(round(score_value))
        else:
            score_value = None
        if score_value is not None:
            score_value = max(1, min(10, score_value))
        justification = data.get("justification") or data.get("reason") or data.get("explanation")
        if justification is None:
            justification = ""
        if not isinstance(justification, str):
            justification = str(justification)
        justification = justification.strip() or "No justification provided."
        return {
            "score": score_value,
            "justification": justification,
            "raw_response": raw_text,
        }


    def _parse_month_index(self, value: str) -> Optional[int]:
        if not value:
            return None
        cleaned = value.strip()
        candidates = [cleaned, cleaned.title(), cleaned[:3].title()]
        for candidate in candidates:
            if not candidate:
                continue
            for fmt in ("%B", "%b"):
                try:
                    return datetime.strptime(candidate, fmt).month
                except ValueError:
                    continue
        return None

    async def _fetch_weather_snapshot(
        self,
        location: str,
        month_label: str,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> Optional[str]:
        month_index = self._parse_month_index(month_label)
        if not month_index:
            return None
        year = date.today().year
        start_date, end_date = self._month_date_window(year, month_index)
        async with httpx.AsyncClient(timeout=10.0) as client:
            lat_value = lat
            lon_value = lon
            if lat_value is None or lon_value is None:
                params = {
                    "name": location,
                    "count": 1,
                    "language": "en",
                    "format": "json",
                }
                geo_resp = await client.get("https://geocoding-api.open-meteo.com/v1/search", params=params)
                geo_resp.raise_for_status()
                geo_data = geo_resp.json()
                results = geo_data.get("results") or []
                if not results:
                    return None
                place = results[0]
                lat_value = place.get("latitude")
                lon_value = place.get("longitude")
                if lat_value is None or lon_value is None:
                    return None
            climate_params = {
                "latitude": lat_value,
                "longitude": lon_value,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "daily": "temperature_2m_max,temperature_2m_min",
                "models": "best_match",
            }
            climate_resp = await client.get("https://climate-api.open-meteo.com/v1/climate", params=climate_params)
            climate_resp.raise_for_status()
            climate_data = climate_resp.json().get("daily") or {}
            highs = climate_data.get("temperature_2m_max") or []
            lows = climate_data.get("temperature_2m_min") or []
            if not highs or not lows:
                return None
            return f"Avg highs {highs[0]:.1f}°C / lows {lows[0]:.1f}°C"

    def _month_date_window(self, year: int, month_index: int) -> Tuple[date, date]:
        last_day = calendar.monthrange(year, month_index)[1]
        return date(year, month_index, 1), date(year, month_index, last_day)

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

    app = TravelAgentApp(config)
    await app.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Closing travel agent.")
