# Intelligent Sustainability Recommendation System

This project is a modular sustainability recommendation system built with Streamlit, an orchestrator layer, MCP-backed tools, retrieval-augmented generation (RAG), and an Ollama-powered LLM.

The app collects a user profile, retrieves context-aware sustainability knowledge, generates a recommendation, validates it with simple policy checks, and presents a concise explanation in a cleaner product-style UI.

## What the system does

- Accepts real user input instead of predefined profiles
- Supports three recommendation contexts:
  - `mobility`
  - `energy`
  - `digital`
- Uses RAG to ground recommendations in local sustainability knowledge
- Uses context filtering so the model stays focused on the selected domain
- Falls back to deterministic recommendations if the LLM response is invalid
- Separates:
  - AI recommendation and reasoning
  - supporting context and knowledge
  - advanced technical details

## Architecture

The project keeps the existing layered architecture:

1. **Streamlit UI**  
   Collects the user profile, sends it through the orchestrator, and renders a polished, context-specific results page.

2. **Orchestrator**  
   Coordinates the pipeline by invoking the agents in sequence and logging the final result.

3. **Agents**
   - `user_profile_agent.py`: normalizes user-provided profile data
   - `footprint_agent.py`: computes the footprint by category
   - `knowledge_agent.py`: retrieves contextual sustainability knowledge
   - `recommendation_agent.py`: generates the recommendation through MCP
   - `ethical_agent.py`: applies basic policy checks
   - `explainability_motivation_agent.py`: builds concise, context-aware explanation and motivation text

4. **MCP Layer**  
   Exposes tool functions through a stable interface used by the agents.

5. **Tools + RAG**
   - `mcp_server/tools.py`: profile normalization, retrieval logic, context filtering, recommendation generation, validation, fallback logic, logging
   - `rag/retriever.py`: ChromaDB + sentence-transformer retrieval
   - `rag/knowledge_base.txt`: sustainability knowledge source

## Current UX

The Streamlit app now includes:

- Dynamic profile form with:
  - transport mode
  - location
  - commute distance
  - streaming quality
  - energy usage
  - optional mobility constraints
- Context-specific display:
  - `digital`: hides irrelevant weather and transport details
  - `mobility`: shows weather, transport, location, and commute details
  - `energy`: focuses on household energy inputs
- Cleaner result layout:
  - AI recommendation card
  - metrics row
  - compact footprint snapshot
  - supporting knowledge section
  - relevant context section
  - advanced raw details inside an expander

## Recommendation flow

1. User submits a profile and selects a context
2. Profile is normalized by the user profile agent
3. Footprint is computed
4. Knowledge is retrieved with RAG
5. External context is collected and filtered by the selected domain
6. Ollama generates a recommendation with strict context-aware prompting
7. Output is validated and normalized
8. If necessary, fallback logic generates a safe structured response
9. Explanation and motivation text are built
10. The final result is rendered in Streamlit and logged

## Context control

The recommendation layer is designed to stay within the chosen domain:

- `digital`
  - focuses on streaming, data usage, devices, and digital energy demand
  - hides weather and transport from the displayed context

- `mobility`
  - uses weather, transport availability, and commute distance
  - avoids irrelevant digital or household energy details

- `energy`
  - focuses on electricity use, appliances, heating/cooling, and renewable options
  - ignores mobility-specific signals unless explicitly needed

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

### 3. Run the evaluation script

```bash
python experiments/metrics.py
```

## Project structure

```text
PFA SRI/
|-- app/
|   `-- streamlit_app.py
|-- agents/
|   |-- ethical_agent.py
|   |-- explainability_motivation_agent.py
|   |-- footprint_agent.py
|   |-- knowledge_agent.py
|   |-- learning_agent.py
|   |-- recommendation_agent.py
|   `-- user_profile_agent.py
|-- experiments/
|   |-- metrics.py
|   `-- scenarios.json
|-- logs/
|   `-- decisions.json
|-- mcp_server/
|   |-- server.py
|   `-- tools.py
|-- orchestrator/
|   `-- orchestrator.py
|-- rag/
|   |-- chroma_store/
|   |-- knowledge_base.txt
|   `-- retriever.py
|-- utils/
|   `-- prompts.py
|-- README.md
`-- requirements.txt
```

## Notes

- The app expects Ollama to be available locally at `http://localhost:11434`
- The default model is `mistral`
- If the LLM returns malformed output, the system uses structured fallback generation instead of failing
- OpenWeather is optional; if no API key is configured, mock weather data is used

## Future improvements

- Better activity normalization between free-text recommendation and structured activity label
- Richer knowledge ranking and deduplication
- Stronger policy and safety checks
- User feedback loop through the learning agent
