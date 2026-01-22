import atexit
import asyncio
import threading
from typing import Any, Awaitable, Dict, List, Optional

from flask import Flask, jsonify, render_template, request

from main import TravelAgentApp, TravelAgentConfig


class AgentRunner:
    """Runs TravelAgentApp inside a dedicated event loop thread for reuse."""

    def __init__(self, agent_app: TravelAgentApp) -> None:
        self.agent_app = agent_app
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ready = False

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def start(self) -> None:
        if self._ready:
            return
        self.thread.start()
        self._execute(self.agent_app.start())
        self._ready = True

    def _execute(self, coro: Awaitable[Any]) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()

    def call(self, coro: Awaitable[Any]) -> Any:
        if not self._ready:
            raise RuntimeError("Agent runtime is not ready")
        return self._execute(coro)

    def shutdown(self) -> None:
        if self._ready:
            try:
                self._execute(self.agent_app.stop())
            except Exception:
                pass
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready


def _normalize_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.split(",")
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []
    cleaned: List[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            continue
        trimmed = item.strip()
        if trimmed:
            cleaned.append(trimmed)
    return cleaned


def _json_error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def _get_runner() -> AgentRunner:
    if STARTUP_ERROR:
        raise RuntimeError(f"Startup failed: {STARTUP_ERROR}")
    if not AGENT_RUNNER or not AGENT_RUNNER.ready:
        raise RuntimeError("Agent runtime unavailable")
    return AGENT_RUNNER


def create_app() -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index() -> Any:
        return render_template("index.html", startup_error=STARTUP_ERROR)

    @app.route("/api/status", methods=["GET"])
    def status() -> Any:
        if STARTUP_ERROR:
            return _json_error(f"Startup error: {STARTUP_ERROR}", status=500)
        if not AGENT_RUNNER or not AGENT_RUNNER.ready:
            return _json_error("Agent runtime unavailable", status=503)
        return jsonify({"status": "ready"})

    @app.route("/api/system-prompt", methods=["GET", "PUT"])
    def system_prompt() -> Any:
        try:
            runner = _get_runner()
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        agent_app = runner.agent_app
        if request.method == "GET":
            return jsonify({"prompt": agent_app.get_system_prompt()})
        data = request.get_json(silent=True) or {}
        prompt = data.get("prompt", "")
        try:
            runner.call(agent_app.update_system_prompt(prompt))
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"prompt": agent_app.get_system_prompt()})

    @app.route("/api/evaluation-prompt", methods=["GET", "PUT"])
    def evaluation_prompt() -> Any:
        try:
            runner = _get_runner()
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        agent_app = runner.agent_app
        if request.method == "GET":
            return jsonify({"prompt": agent_app.get_evaluation_prompt()})
        data = request.get_json(silent=True) or {}
        prompt = data.get("prompt", "")
        try:
            runner.call(agent_app.update_evaluation_prompt(prompt))
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"prompt": agent_app.get_evaluation_prompt()})

    @app.route("/api/profile/<user_id>", methods=["GET"])
    def get_profile(user_id: str) -> Any:
        try:
            runner = _get_runner()
            profile = runner.call(runner.agent_app.load_profile(user_id, use_cache=False))
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        except Exception as exc:
            return _json_error(str(exc), status=500)
        if not profile:
            return _json_error("Profile not found", status=404)
        return jsonify({"profile": profile})

    @app.route("/api/profile", methods=["POST"])
    def create_profile() -> Any:
        data = request.get_json(silent=True) or {}
        user_id = (data.get("user_id") or "").strip()
        if not user_id:
            return _json_error("user_id is required")
        budget = (data.get("budget") or "").strip()
        interests = _normalize_list(data.get("interests"))
        preferred_months = _normalize_list(data.get("preferred_months"))
        try:
            runner = _get_runner()
            profile = runner.call(
                runner.agent_app.create_profile(user_id, budget, interests, preferred_months)
            )
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"profile": profile}), 201

    @app.route("/api/profile/<user_id>", methods=["PUT"])
    def update_profile(user_id: str) -> Any:
        data = request.get_json(silent=True) or {}
        budget = data.get("budget")
        if isinstance(budget, str):
            budget = budget.strip()
        interests = data.get("interests")
        if interests is not None:
            interests = _normalize_list(interests)
        preferred_months = data.get("preferred_months")
        if preferred_months is not None:
            preferred_months = _normalize_list(preferred_months)
        try:
            runner = _get_runner()
            profile = runner.call(
                runner.agent_app.update_profile_preferences(
                    user_id,
                    budget=budget,
                    interests=interests,
                    preferred_months=preferred_months,
                )
            )
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"profile": profile})

    @app.route("/api/itinerary", methods=["POST"])
    def itinerary() -> Any:
        data = request.get_json(silent=True) or {}
        user_id = (data.get("user_id") or "").strip()
        if not user_id:
            return _json_error("user_id is required")
        days_value = data.get("days", 3)
        try:
            days = int(days_value)
        except (TypeError, ValueError):
            return _json_error("days must be an integer")
        travel_month = (data.get("travel_month") or "").strip() or None
        try:
            runner = _get_runner()
            response = runner.call(runner.agent_app.generate_itinerary_for_user(user_id, days, travel_month))
            tools = runner.agent_app.recent_tool_activity()
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"itinerary": response, "tools": tools})

    @app.route("/api/chat", methods=["POST"])
    def chat() -> Any:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        if not message:
            return _json_error("message is required")
        user_id = (data.get("user_id") or "").strip() or None
        try:
            runner = _get_runner()
            reply = runner.call(runner.agent_app.chat_with_agent(user_id, message))
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"reply": reply})

    @app.route("/api/evaluate", methods=["POST"])
    def evaluate() -> Any:
        data = request.get_json(silent=True) or {}
        response_text = (data.get("response") or "").strip()
        if not response_text:
            return _json_error("response is required")
        try:
            runner = _get_runner()
            evaluation = runner.call(runner.agent_app.evaluate_response(response_text))
        except RuntimeError as exc:
            return _json_error(str(exc), status=503)
        except Exception as exc:
            return _json_error(str(exc))
        return jsonify({"evaluation": evaluation})

    return app


AGENT_RUNNER: Optional[AgentRunner] = None
STARTUP_ERROR: Optional[str] = None
try:
    config = TravelAgentConfig.from_env()
    AGENT_RUNNER = AgentRunner(TravelAgentApp(config))
    AGENT_RUNNER.start()
except Exception as exc:  # pragma: no cover - startup diagnostics
    STARTUP_ERROR = str(exc)

if AGENT_RUNNER:
    atexit.register(AGENT_RUNNER.shutdown)

app = create_app()


if __name__ == "__main__":  # pragma: no cover
    app.run(host="0.0.0.0", port=5000, debug=True)
