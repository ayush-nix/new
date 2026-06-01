"""
NL2SQL Prakshepan — Landslide Prediction Configuration
Air-gapped, read-only, zero network dependencies for production environment.
"""
import os


class Config:
    # ── External APIs ──────────────────────────────────────
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "http://localhost:8000/v1")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
    REMOTE_DB_API_URL = os.getenv("REMOTE_DB_API_URL", "http://152.16.164.10/api/nlp/sql")

    # Dual-Model Architecture (DIN-SQL inspired):
    #   REASONING_MODEL: Strong at understanding, CoT, classification
    #   SQL_MODEL: Fine-tuned specifically for Text-to-SQL generation
    #
    # PRIMARY (Army GPU / ADN PC):
    #   gpt_oss_120b:latest   — 120B param reasoning model
    #   sqlcoder:15b          — largest Text-to-SQL specialized model
    #
    # FALLBACK (Local PC / no GPU):
    #   llama3.1:8b           — compact but capable reasoning + SQL
    #
    # The LLM Manager auto-detects: if primary isn't available in Ollama,
    # it silently falls back to the local model. Zero config needed.
    REASONING_MODEL = os.getenv("REASONING_MODEL", "gpt_oss_120b:latest")
    SQL_MODEL = os.getenv("SQL_MODEL", "llama3.1:8b")

    # Fallback models (used when primary is not available in Ollama)
    FALLBACK_REASONING_MODEL = os.getenv("FALLBACK_REASONING_MODEL", "llama3.1:8b")
    FALLBACK_SQL_MODEL = os.getenv("FALLBACK_SQL_MODEL", "llama3.1:8b")

    # Legacy single-model fallback
    PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "llama3.1:8b")

    # ── Generation Parameters ────────────────────────────────────
    COT_TEMPERATURE = 0.1       # Slight creativity for Chain-of-Thought
    SQL_TEMPERATURE = 0.0       # Fully deterministic SQL generation
    REFINER_TEMPERATURE = 0.0   # Deterministic corrections

    COT_NUM_CTX = 8192          # Context for Agent 1 (CoT decomposition)
    SQL_NUM_CTX = 4096          # Context for Agent 3 (SQL generation)
    REFINER_NUM_CTX = 4096      # Context for Agent 4 (self-correction)
    CRITIC_NUM_CTX = 2048       # Context for offline critic

    # ── Schema Pruning ───────────────────────────────────────────
    # 58 prediction cols + 4 geo lookup tables — need room for JOIN columns
    PRUNE_BASE_BUDGET = 30      # Generous base for multi-table schema
    PRUNE_MAX_BUDGET = 50       # Budget includes geo table columns for JOINs
    PRUNE_MANDATORY_COLS = [
        "id", "prediction_date", "prediction", "landslide_probability",
        "state_id", "district_id", "tehsil_id", "location_id",
    ]

    # ── Risk Classification Thresholds (DASHBOARD GROUND TRUTH) ─
    # These MUST match the dashboard cutoffs exactly.
    # All other files reference these — never hardcode thresholds elsewhere.
    RISK_LOW_MAX = 0.55         # probability <= 0.55 → LOW Risk
    RISK_MODERATE_MIN = 0.55    # probability > 0.55  → MODERATE Risk
    RISK_MODERATE_MAX = 0.80    # probability < 0.80  → MODERATE Risk
    RISK_HIGH_MIN = 0.80        # probability >= 0.80 → HIGH Risk

    # ── Multi-Table Schema ───────────────────────────────────────
    PRIMARY_TABLE = "prediction"
    GEO_TABLES = ["geo_states", "geo_districts", "geo_tehsils", "location_points"]

    # ── SQL Execution Safety ─────────────────────────────────────
    QUERY_TIMEOUT_SECONDS = 30
    MAX_RESULT_ROWS = 10_000
    MAX_REFINER_RETRIES = 2

    # ── Input Guardrails ─────────────────────────────────────────
    MAX_QUERY_LENGTH = 500

    # ── Cache Settings ───────────────────────────────────────────
    CACHE_MAX_SIZE = 500
    CACHE_TTL_SECONDS = 3600

    # ── Server Settings ──────────────────────────────────────────
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
