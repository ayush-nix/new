# Prakshepan — NL2SQL Intelligence Engine

> **Production-grade Natural Language to SQL pipeline for the Sikkim Landslide Prediction Database.**
> Converts plain-English questions into validated SQL, executes them against a remote PostgreSQL API, and returns well-formatted natural language answers.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Question                            │
│              "What is the landslide probability                 │
│               in Gangtok on Christmas 2025?"                    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Agent 1: Query        │ ← LLM Call (CoT Reasoning)
              │  Understanding         │   Fuzzy geo-name matching
              │  + Geo Hierarchy       │   Jaro-Winkler correction
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Agent 2: SQL          │ ← LLM Call (Text-to-SQL)
              │  Generator             │   Schema-aware prompting
              │  (DIN-SQL Adaptive)    │   Column dictionary injection
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Remote SQL Executor   │ ← HTTP POST to DB API
              │  152.16.164.10/api/    │   Returns JSON rows
              │  nlp/sql               │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Agent 3: Answer       │ ← LLM Call (NL Synthesis)
              │  Synthesizer           │   Converts rows → English
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Natural Language     │
              │   Response (JSON)      │
              │   {"answer": "..."}    │
              └────────────────────────┘
```

---

## API Specification

### `POST /api/query`

The **single production endpoint**. Accepts a question, returns a natural language answer.

**Request:**
```json
{
  "query": "Show all landslide prone places in Gangtok district"
}
```

**Response:**
```json
{
  "answer": "Found 47 matching records in Gangtok district with landslide probability > 0.5. The highest risk tehsil is Chungthang with a probability of 0.94."
}
```

---

## Project Structure

```
.
├── app.py                          # FastAPI entrypoint (single /api/query route)
├── config.py                       # All environment-based configuration
├── core/
│   ├── query_understanding.py      # Agent 1 — NL parsing, geo hierarchy, fuzzy matching
│   ├── sql_generator.py            # Agent 2 — LLM-powered SQL generation (DIN-SQL)
│   ├── remote_sql_executor.py      # HTTP client for remote DB API execution
│   ├── answer_synthesizer.py       # Agent 3 — LLM-powered NL answer synthesis
│   └── column_sanitizer.py         # Deterministic column name correction
├── models/
│   └── llm_manager.py              # Dual-model LLM manager (vLLM primary + Ollama fallback)
├── utils/
│   ├── domain_dictionary.py        # Landslide domain abbreviations & business terms
│   ├── fuzzy_matcher.py            # Jaro-Winkler column/place-name matching
│   └── text_utils.py               # Tokenization & number extraction
├── data/
│   └── column_metadata.json        # Schema metadata (loaded at startup)
├── Dockerfile                      # Production container image
├── docker-compose.yml              # Orchestration with env config
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Key Features

### Geo-Hierarchy Aware Querying
The system understands the Sikkim geographic hierarchy: **State → District → Tehsil → Location Point**. When a user mentions "places in Gangtok", it automatically resolves Gangtok as a **district** and joins through `geo_districts` to fetch associated tehsils.

### Fuzzy Place-Name Correction
Misspelled place names (e.g., "gangtak" → "gangtok", "pakyang" → "pakyong") are automatically corrected using **Jaro-Winkler similarity** (threshold > 0.85) before SQL generation.

### Dual-Model LLM Architecture
| Role | Primary Model | Fallback Model |
|---|---|---|
| **Reasoning** (Query Understanding) | `gpt_oss_120b:latest` | `llama3.1:8b` |
| **SQL Generation** | `sqlcoder:15b` | `llama3.1:8b` |

The system attempts a **vLLM endpoint** first (`OPENAI_API_BASE`), then falls back to **local Ollama** automatically. Zero configuration needed.

### Stateless Remote Execution
All SQL queries are executed against the production database via a REST API (`POST http://152.16.164.10/api/nlp/sql`). No local database is required in production.

---

## Database Schema

The prediction database contains 5 tables with geographic foreign-key relationships:

```sql
-- Primary data table (~700K rows)
prediction (id, prediction_date, lat, lon, elevation, slope, aspect,
            rainfall_1d, rainfall_3d, rainfall_7d, soil_moisture,
            landslide_probability, prediction, risk_category,
            state_id → geo_states.id,
            district_id → geo_districts.id,
            tehsil_id → geo_tehsils.id,
            location_id → location_points.id)

-- Geographic lookup tables
geo_states    (id, key, name)           -- e.g. "sikkim"
geo_districts (id, key, name, state_id) -- e.g. "gangtok"
geo_tehsils   (id, key, name, district_id) -- e.g. "chungthang"
location_points (id, key, name, lat, lon, tehsil_id)
```

---

## Configuration

All configuration is via **environment variables** (see `config.py`):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_BASE` | `http://localhost:8000/v1` | vLLM endpoint URL |
| `OPENAI_API_KEY` | `EMPTY` | API key for vLLM (not required for local) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Fallback Ollama endpoint |
| `REMOTE_DB_API_URL` | `http://152.16.164.10/api/nlp/sql` | Production database API |
| `REASONING_MODEL` | `gpt_oss_120b:latest` | Primary reasoning model |
| `SQL_MODEL` | `sqlcoder:15b` | Primary SQL generation model |
| `FALLBACK_REASONING_MODEL` | `llama3.1:8b` | Fallback reasoning model |
| `FALLBACK_SQL_MODEL` | `llama3.1:8b` | Fallback SQL model |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |

---

## Deployment

### Docker (Recommended)

```bash
# Build
docker build -t prakshepan-nl2sql .

# Run
docker compose up -d
```

The container exposes port `8000` and connects to:
- **vLLM / Ollama** on the host machine for LLM inference
- **Remote DB API** at `152.16.164.10` for SQL execution

### Local Development

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Example Queries

| Natural Language Input | Generated SQL |
|---|---|
| _"What is the landslide probability in Gangtok on Christmas 2025?"_ | `SELECT p.landslide_probability FROM prediction p JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'gangtok' AND p.prediction_date = '2025-12-25'` |
| _"Show top 3 most dangerous tehsils in each district"_ | `SELECT gd.name AS district, gt.name AS tehsil, MAX(p.landslide_probability) ... GROUP BY ... ORDER BY ... LIMIT 3` |
| _"Give me all tehsils under Pakyong having probability > 0.75"_ | `SELECT gt.name FROM prediction p JOIN geo_tehsils gt ON p.tehsil_id = gt.id JOIN geo_districts gd ON gt.district_id = gd.id WHERE gd.key = 'pakyong' AND p.landslide_probability > 0.75` |

---

## Tech Stack

- **Backend:** FastAPI + Uvicorn
- **LLM Inference:** vLLM (GPU) / Ollama (CPU fallback)
- **SQL Execution:** Remote REST API (PostgreSQL)
- **NLP:** Jaro-Winkler fuzzy matching, Chain-of-Thought prompting
- **Containerization:** Docker + Docker Compose

---

## License

Internal use only — Indian Army / DRDO project.
