# Simple Agent Framework Quickstart (Python)

A simple AI agent application using Azure AI with Microsoft Agent Framework 2.0.

## Description

This application demonstrates how to create a simple AI agent using Azure AI and the Microsoft Agent Framework. The agent is configured with robot directives and provides an interactive conversational loop.

<img width="450" height="450" alt="image" src="https://github.com/user-attachments/assets/b379cb39-ba54-4b76-9b5d-1847f5da1e77" />

## Prerequisites

- Python 3.10+
- Azure AI project with a deployed model
- Azure CLI for authentication

## Environment Variables

Set the following environment variables:

- `AZURE_AI_PROJECT_ENDPOINT`: Your Azure AI project endpoint
- `AZURE_AI_MODEL_DEPLOYMENT_NAME`: Your model deployment name (optional, defaults to "chat")
- `REDIS_HOST`: Redis hostname (host:port)
- `REDIS_PASSWORD`: Redis access key
- `REDIS_SSL`: `true` for hosted TLS Redis (default), `false` for local

> Live Bing-powered web search now runs entirely inside your Azure AI Foundry project. Instead of storing keys in `.env`, add a Bing Search connected resource to the project and share it with the agent (details below).

## Dependencies

- openai (>=1.0.0) - OpenAI SDK with Azure OpenAI support
- azure-identity (>=1.17.0)  
- agent-framework (>=1.0.0b260114) - Microsoft Agent Framework (pre-release)
- redis (>=5.0.0) - Async traveler profile storage
- flask (>=3.0.0) - Browser-based test surface
- httpx (>=0.26.0) - Open-Meteo weather lookups via HTTPS

**Note**: This project uses the Azure AI Agent Framework to connect to Azure AI projects. Recommend using agent-framework version 1.0.0b260114 or newer.

## Setup

1. Clone the repository
2. Create a virtual environment and install dependencies:

### Recommended: Using uv (fast Python package manager)

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On macOS/Linux
# .venv\Scripts\activate   # On Windows

uv pip install -r requirements.txt
```

### Alternative: Using pip

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

3. Set the required environment variables:

```bash
# On Windows PowerShell
$env:AZURE_AI_PROJECT_ENDPOINT = "https://agent-ai-<unique-id>.services.ai.azure.com/api/projects/<project-name>"
$env:AZURE_AI_MODEL_DEPLOYMENT_NAME = "chat"

# On macOS/Linux
export AZURE_AI_PROJECT_ENDPOINT="https://agent-ai-<unique-id>.services.ai.azure.com/api/projects/<project-name>"
export AZURE_AI_MODEL_DEPLOYMENT_NAME="chat"
```

Or create a `.env` file in the project root with these values.

## Usage

Run the application:

### Recommended: Using uv

```bash
uv run main.py
```

### Alternative: Using python

```bash
python main.py
```

Enter a message like `what are the laws?`

The application will start an interactive conversation loop where you can ask questions. Type 'exit' or 'quit' to end the session.

### Flask Web Frontend

Launch the new single-page web experience powered by Flask and shadcn-inspired Tailwind styling:

```bash
python web_app.py
```

Then open `http://localhost:8000` in a browser to:

- View and edit traveler profiles stored in Redis
- Update the Contoso system prompt directly in the UI
- Generate itineraries and inspect recent tool usage
- Chat with the agent while reusing saved preferences

> Tip: the web app shares the same Azure AI + Redis runtime as the console flow, so changes made in one surface immediately appear in the other.

### Foundry-Hosted Web Search + Weather

The agent now relies on Azure AI Foundry’s native web-search tool (powered by Bing) plus a custom `weather_snapshot` function for Open-Meteo climatology. To enable live research:

1. In Microsoft Foundry, open your Azure AI project and add a **Connected resource** that points to your Bing Search (or Azure AI Services with Bing enabled) endpoint.
2. Share that connection with the project and with the agent named `ContosoTravelAgent` (either via the portal UI or the project YAML).
3. When building the agent version, include the Web Search tool that references the connected resource. If you edit the agent in the Foundry UI, toggle on **Web search** and select your connection.
4. Deploy or publish the agent version and reference it from this app (no Bing keys are stored locally).

At runtime:

- The hosted Web Search tool provides live articles/snippets inside the model response so the agent can cite URLs.
- The `weather_snapshot` tool (implemented in this repo) calls Open-Meteo for average highs/lows for any city+month combination the agent needs.

Because all Bing credentials stay inside Foundry, restarting `python web_app.py` is all that’s required after you update connections or agent instructions.

## Authentication

The application uses `DefaultAzureCredential` for authentication. Make sure you're logged in to Azure CLI:

```bash
az login
```

## Learn More

For more information about building Azure AI Agents using Agent Framework 2.0, see the [official documentation](https://learn.microsoft.com/en-us/agent-framework/).
