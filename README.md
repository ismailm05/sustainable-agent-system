# Sustainable Recommendation System (v2)

This repository implements a modular, multi‑agent sustainable recommendation system that follows the architecture and development plan described in the accompanying `Architecture et plan de développement` document. The system is organised into layers and agents that cooperate via a common orchestrator to collect user data, compute ecological footprint, retrieve contextual knowledge, generate recommendations, enforce ethical policies, provide explanations and motivation, and (optionally) learn from user feedback.

## Architecture

The codebase is organised into five layers:

1. **Streamlit Interface** – Presents a simple UI for users to provide input (select a profile and context) and displays the resulting recommendation, footprint, knowledge, ethical status and explanation.
2. **Orchestrator** – Coordinates the agents, invoking them in sequence according to the defined pipeline.
3. **LLM Agents** – Encapsulate specific responsibilities; the priority agents are:
   - **User Profile Agent**: retrieves user information from the MCP server.
   - **Footprint Agent**: computes a carbon footprint estimate by category.
   - **Knowledge Agent**: retrieves relevant sustainability knowledge for the context.
   - **Recommendation Agent**: generates sustainable recommendations using the profile, footprint and knowledge.
   - **Ethical Agent**: checks recommendations against policy constraints.
   - **Explainability & Motivation Agent**: constructs human‑friendly explanations and motivational messages based on the recommendation, footprint and ethics.
   Optional agents (not yet implemented) include a learning agent for feedback.
4. **MCP Server** – Provides secure access to tools such as user profiles, footprint computation, knowledge retrieval, sustainability scoring, policy checks and logging.
5. **Tools** – Helper functions that can be invoked by agents and the orchestrator.

## Development steps

The project follows the suggested development plan:

1. Define the architecture and separate layers.
2. Specify input/output schemas (see `utils/prompts.py` for templates).
3. Implement MCP tools: user profiles, footprint calculation, knowledge retrieval, sustainability scoring, policy constraints and logging.
4. Implement priority agents using these tools.
5. Build the orchestrator to coordinate agents.
6. Develop the Streamlit UI.
7. (Future) Integrate complementary agents for explainability & motivation and learning & feedback.
8. Evaluate using scenarios (see `experiments/scenarios.json`) and metrics (see `experiments/metrics.py`).

## Getting started

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Run the Streamlit app:

```
streamlit run app/streamlit_app.py
```

3. Evaluate metrics:

```
python experiments/metrics.py
```

## Directory structure

```
sustainable-agent-system-v2/
├── app/
│   └── streamlit_app.py           # Streamlit user interface
├── agents/
│   ├── user_profile_agent.py      # Retrieves user profiles
│   ├── footprint_agent.py         # Computes carbon footprint
│   ├── knowledge_agent.py         # Retrieves contextual knowledge
│   ├── recommendation_agent.py    # Generates recommendations
│   ├── ethical_agent.py           # Enforces ethical policy
│   ├── explainability_motivation_agent.py  # Explains and motivates
│   ├── learning_agent.py          # Placeholder for feedback-driven learning
│   └── orchestrator_agent.py      # Reserved for orchestrator-specific logic (unused)
├── orchestrator/
│   └── orchestrator.py            # Coordinates agents and logs decisions
├── mcp_server/
│   ├── tools.py                   # Tools for profiles, footprint, knowledge, scoring, ethics, logging
│   └── server.py                  # Placeholder for a real MCP server
├── experiments/
│   ├── scenarios.json             # Test scenarios
│   └── metrics.py                 # Script to compute evaluation metrics
├── utils/
│   └── prompts.py                 # Prompt templates / schema descriptions
├── logs/
│   └── decisions.json             # Log of all decisions
├── requirements.txt
└── README.md
```

This version provides a more complete modular structure aligned with the architecture document. Each module contains inline documentation and can be extended with real implementations or external services.