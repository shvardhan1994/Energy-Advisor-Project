# Energy Advisor

A LangGraph agent that helps smart-home customers lower electricity costs. It combines weather forecasts, time-of-use prices, historical usage and solar data, and a knowledge base of energy-saving tips to recommend when to run devices and how much they can save.

## What was done

**1. Database (`01_db_setup.ipynb`)**
Created the SQLite database `data/energy_data.db` with the `EnergyUsage` and `SolarGeneration` tables, filled with 30 days of sample data.

**2. Knowledge base (`02_rag_setup.ipynb`, `data/documents/`)**
Added 5 documents to the 2 provided ones:

| Document | Topic |
|---|---|
| `tip_hvac_optimization.txt` | HVAC optimization |
| `tip_smart_home_automation.txt` | Smart home automation |
| `tip_renewable_integration.txt` | Renewable energy integration |
| `tip_seasonal_energy_management.txt` | Seasonal energy management |
| `tip_energy_storage_optimization.txt` | Energy storage optimization |

All documents are split into chunks and stored in a Chroma vector store (`data/vectorstore/`).

**3. Tools (`tools.py`)**
- `get_weather_forecast`: mock hourly forecast (temperature, condition, solar irradiance) for 1–7 days.
- `get_electricity_prices`: mock time-of-use rates: off-peak 22:00–06:00, mid-peak 06:00–17:00, peak 17:00–22:00.
- `search_energy_tips`: builds the vector store from all documents if it does not exist, otherwise loads it, and returns the most relevant tips.

**4. Agent (`agent.py`)**
- LLM: `gpt-4o-mini` with the tools bound.
- Graph: `MessagesState` schema, an `agent` node and a `tools` node; the agent calls tools until it can answer.
- The current date is added to the context, so "tomorrow" or "Wednesday" are resolved correctly.
- Errors (tool failures, API errors, empty questions) return a message instead of crashing.

**5. Run and evaluation (`03_run_and_evaluate.ipynb`)**
- `ECOHOME_SYSTEM_PROMPT`: role, steps, tools, recommendation rules and example questions.
- 12 test cases: EV charging, thermostat, appliances, pool pump, solar use, usage history, savings, battery storage, solar performance and seasonal tips.
- `evaluate_response()`: an LLM judge scores accuracy, relevance, completeness and usefulness (1–10) with feedback.
- `evaluate_tool_usage()`: scores tool appropriateness and tool completeness against the expected tools.
- `generate_evaluation_report()`: evaluates the test results, then prints overall and per-test scores, strengths, weaknesses and recommendations.

## How to run

1. Install dependencies: `pip install -r requirements.txt`
2. Create a `.env` file with `VOCAREUM_API_KEY=<your key>`
3. Run the notebooks in order: `01_db_setup.ipynb`, `02_rag_setup.ipynb`, `03_run_and_evaluate.ipynb`

## Environment

- Python 3.13
- Packages: pinned versions in `requirements.txt`; no additional packages installed.