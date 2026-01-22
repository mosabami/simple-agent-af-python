**Goal**  
Transform main.py into an AI-driven Travel Agent console app that orchestrates Azure OpenAI-powered planning with Redis-backed user profiles.

**Functional Requirements**  
- Load .env values (AZURE_AI_PROJECT_ENDPOINT, AZURE_AI_MODEL_DEPLOYMENT_NAME, REDIS_HOST, REDIS_PASSWORD, REDIS_SSL (default to true)).  
- Use DefaultAzureCredential only if still needed; otherwise wire Azure OpenAI creds directly.  
- Connect to Redis (async preferred) and ensure connection reuse.  
- User preference schema:
  ```
  {
    "user_id": "<id>",
    "preferences": {
      "budget": "...",
      "interests": [...],
      "preferred_months": [...]
    }
  }
  ```
- Implement three distinct tools/skills callable by the agent:
  1. Redis read profile (load_user_profile).
  2. Redis write/update (save_user_profile).
  3. External research helpers (mockable destinations/weather or real API stubs) that the agent can call to craft itineraries.
- Agent behavior: read preferences, research destinations, fetch weather insights, build personalized itinerary text, update preferences as needed.

**Console Menu Flow**  
1. Load User Profile – Pull from Redis using user_id prompt; display summary.  
2. Create New Profile – Collect base preferences, persist to Redis.  
3. View Preferences – Pretty-print current preference object.  
4. Update Preferences – Allow editing budget/interests/months and save back.  
5. Generate Itinerary – Invoke agent run() that chains research + weather tools, returning itinerary.  
6. Chat Mode – Free-form dialogue using the same agent context and tools.  
7. Exit – Clean shutdown (close Redis + agent provider).  

**Implementation Notes**  
- Build a small `TravelAgentApp` class that encapsulates Redis client, agent provider, and menu loop.  
- Use async Redis library (e.g., redis.asyncio) to keep parity with async agent flow.  
- Guard all network/tool calls with try/except; surface friendly errors.  
- Maintain simple caching or diagnostic logging so users can inspect tool usage (helpful when showing Redis Insight).  
- Instructions for the agent should clearly describe available tools, expected outputs (concise itinerary with weather highlights), and emphasize using Redis preferences first.   
- Add brief comments only where flow is non-obvious (e.g., why certain tool parameters exist).  
- Update or create a .env.example with example environment variables
