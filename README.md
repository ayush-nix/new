# Prakshepan — NL2SQL Intelligence Engine

> **Production-grade Natural Language to SQL pipeline with conversational chatbot interface for the Sikkim Landslide Prediction Database.**
> Converts plain-English questions into validated SQL, executes against a remote PostgreSQL API, and returns natural language answers with two-way conversation support.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Question                            │
│            "What is the landslide probability in Gangtok?"      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Security Gate         │ ← SQL/Prompt injection check
              │  (Input Guardrails)    │   Zero LLM cost
              └────────────┬───────────┘
                           │
              ┌────────────────────────┐
              │  Chatbot Layer         │ ← Session context, follow-ups,
              │  (Intent Router)       │   clarification, out-of-scope
              └────────────┬───────────┘
                           │
        ┌──────── Is it a data query? ────────┐
        │ NO                                   │ YES
        ▼                                      ▼
  Conversational                ┌────────────────────────┐
  Response                      │  Agent 1: Query        │ ← LLM CoT Reasoning
  (greeting, help,              │  Understanding         │   3-layer fuzzy geo
  goodbye, etc.)                │  + Geo Correction      │   matcher
                                └────────────┬───────────┘
                                             │
                                             ▼
                                ┌────────────────────────┐
                                │  Agent 2: SQL          │ ← LLM Text-to-SQL
                                │  Generator             │   Schema-aware prompts
                                │  (DIN-SQL Adaptive)    │   Column dictionary
                                └────────────┬───────────┘
                                             │
                                             ▼
                                ┌────────────────────────┐
                                │  Remote SQL Executor   │ ← HTTP POST to DB API
                                │  (Production DB)       │   Returns JSON rows
                                └────────────┬───────────┘
                                             │
                                             ▼
                                ┌────────────────────────┐
                                │  Agent 3: Answer       │ ← LLM NL Synthesis
                                │  Synthesizer           │   Risk labels, place
                                │  + Risk Labels         │   names, percentages
                                └────────────┬───────────┘
                                             │
                                             ▼
                                ┌────────────────────────┐
                                │  Chatbot Post-Process  │ ← Follow-up suggestions
                                │  + Session Update      │   Entity tracking
                                └────────────┬───────────┘
                                             │
                                             ▼
                                ┌────────────────────────┐
                                │   JSON Response        │
                                │   { answer, session_id,│
                                │     follow_up_suggest } │
                                └────────────────────────┘
```

---

## API Specification

### `POST /api/query`

**Single production endpoint.** Accepts a question, returns a natural language answer with conversation support.

**Request:**
```json
{
  "query": "Show all landslide prone places in Gangtok district",
  "session_id": "abc123"
}
```

> `session_id` is **optional**. Omit it for stateless queries. Include it to enable multi-turn conversation (follow-ups, context awareness).

**Response:**
```json
{
  "answer": "Found 47 matching records in Gangtok district with landslide probability > 50%. The highest risk tehsil is Chungthang with 94.0% (HIGH Risk).",
  "session_id": "abc123",
  "follow_up_suggestions": [
    "How about Namchi?",
    "Which tehsil in Gangtok has the highest risk?"
  ]
}
```

### `GET /health`

Health check endpoint.

```json
{
  "status": "ok",
  "schema_loaded": true,
  "active_sessions": 3
}
```

---

## Conversational Chatbot Layer

The system handles two-way conversation naturally. The chatbot layer is a **pure overlay** — it never modifies the SQL pipeline.

### Supported Intents

| Intent | Example Input | Behavior |
|---|---|---|
| **Greeting** | "Hi", "Hello", "Namaste" | Welcome message + examples |
| **Help** | "What can you do?" | Capabilities list |
| **Identity** | "Who are you?" | System introduction |
| **Thanks** | "Thank you", "Awesome!" | Acknowledgment |
| **Goodbye** | "Bye", "See you" | Farewell message |
| **Follow-up** | "What about Namchi?" | Inherits prior query context |
| **Clarification** | "risk" (alone) | Asks for specifics |
| **Corridor/Route** | "convoy from X to Y" | Graceful out-of-scope |
| **Out-of-scope** | "Tell me a joke" | Redirects to landslide topics |
| **Data Query** | Any landslide question | → SQL Pipeline |

### Session & Follow-up Examples

```
User: "What is the landslide risk in Gangtok?"
Bot:  "Gangtok district has 320 prediction records. Average probability is 67.2% (MODERATE Risk)..."
      Suggestions: ["How about Namchi?", "Which tehsil has the highest risk?"]

User: "What about Namchi?"              ← Follow-up detected
Bot:  "Namchi has 245 records. Average probability is 58.3% (MODERATE Risk)..."

User: "Thanks!"
Bot:  "You're welcome! Feel free to ask more questions..."
```

---

## Risk Classification

Risk labels match the **production dashboard** exactly:

| Risk Level | Probability Range | SQL Filter |
|---|---|---|
| **LOW** | ≤ 55% | `landslide_probability <= 0.55` |
| **MODERATE** | 55% – 80% | `landslide_probability > 0.55 AND < 0.80` |
| **HIGH** | ≥ 80% | `landslide_probability >= 0.80` |

**Recognized synonyms:** "medium risk" = moderate, "dangerous"/"unsafe"/"critical" = high, "safe"/"no danger" = low.

---

## Fuzzy Place-Name Correction

3-layer system for maximum reliability:

1. **Hardcoded Aliases** — Instant lookup for common misspellings (e.g., `gnakgtok → gangtok`)
2. **Jaro-Winkler** — Fuzzy matching with 0.78 threshold
3. **Levenshtein Fallback** — Accepts matches with edit distance ≤ 2

Supported regions: All Sikkim districts (Gangtok, Namchi, Mangan, Gyalshing, Pakyong, Soreng) and tehsils.

---

## Project Structure

```
.
├── app.py                          # FastAPI entrypoint + chatbot conversation layer
├── config.py                       # Configuration (env-based, risk thresholds)
├── core/
│   ├── query_understanding.py      # Agent 1 — NL parsing, geo correction, fuzzy matching
│   ├── sql_generator.py            # Agent 2 — LLM SQL generation (DIN-SQL adaptive)
│   ├── remote_sql_executor.py      # HTTP client for remote DB API
│   ├── answer_synthesizer.py       # Agent 3 — LLM NL synthesis + risk labels
│   ├── session_manager.py          # Conversation context store + follow-up detection
│   ├── input_guardrails.py         # SQL/prompt injection security gate
│   └── column_sanitizer.py         # Column name correction (AST + fuzzy)
├── models/
│   └── llm_manager.py              # Dual-model LLM manager (vLLM + Ollama fallback)
├── utils/
│   ├── domain_dictionary.py        # Business terms, risk synonyms, abbreviations
│   ├── fuzzy_matcher.py            # Jaro-Winkler + Levenshtein algorithms
│   └── text_utils.py               # Tokenization & number extraction
├── data/
│   └── column_metadata.json        # Schema metadata (loaded at startup)
├── static/
│   └── index.html                  # Web UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Configuration

All configuration via **environment variables** (see `config.py`):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama LLM endpoint |
| `OPENAI_API_BASE` | `http://localhost:8000/v1` | vLLM endpoint (GPU) |
| `REMOTE_DB_API_URL` | `http://152.16.164.10/api/nlp/sql` | Production database API |
| `REASONING_MODEL` | `gpt_oss_120b:latest` | Primary reasoning model |
| `SQL_MODEL` | `llama3.1:8b` | SQL generation model |
| `FALLBACK_REASONING_MODEL` | `llama3.1:8b` | Fallback reasoning model |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |

### Risk Thresholds (in `config.py`)

```python
RISK_LOW_MAX = 0.55         # ≤ 55% → LOW
RISK_MODERATE_MIN = 0.55    # > 55% → MODERATE
RISK_MODERATE_MAX = 0.80    # < 80% → MODERATE
RISK_HIGH_MIN = 0.80        # ≥ 80% → HIGH
```

---

## Deployment

### Docker (Recommended)

```bash
docker build -t prakshepan-nl2sql .
docker compose up -d
```

### Local Development

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Security

- **SQL Injection Detection** — Regex-based patterns block DROP, DELETE, UPDATE, UNION injection
- **Prompt Injection Detection** — Blocks "ignore previous instructions", "you are now", etc.
- **Input Sanitization** — Semicolons stripped, length limits enforced (500 chars)
- **Read-Only Execution** — Only SELECT queries reach the database

---

## Example Queries

| Natural Language Input | Intent |
|---|---|
| _"What is the landslide probability in Gangtok?"_ | Data query → SQL pipeline |
| _"Show me high risk areas in Sikkim"_ | Data query (risk = HIGH) |
| _"How many moderate risk points in Namchi?"_ | Data query (risk = MODERATE) |
| _"Compare risk between Gangtok and Mangan"_ | Data query (comparison) |
| _"What about Pakyong?"_ | Follow-up (inherits prior context) |
| _"Hi, what can you do?"_ | Greeting + Help |
| _"Show me the route from Gangtok to Nathula"_ | Corridor (graceful out-of-scope) |

---

## Tech Stack

- **Backend:** FastAPI + Uvicorn
- **LLM Inference:** vLLM (GPU primary) / Ollama (CPU fallback)
- **SQL Execution:** Remote REST API (PostgreSQL)
- **NLP:** Jaro-Winkler + Levenshtein fuzzy matching, Chain-of-Thought prompting
- **Security:** Deterministic input guardrails (zero LLM cost)
- **Containerization:** Docker + Docker Compose

---

## License

Internal use only — Indian Army / DRDO project.
