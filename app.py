"""
NL2SQL Prakshepan — Production API with Conversational Chatbot Layer.

ARCHITECTURE:
  The chatbot layer is a PURE OVERLAY that sits BEFORE and AFTER the SQL pipeline.
  It handles: greetings, follow-ups, clarification, out-of-scope detection.
  The SQL generation pipeline (Understanding → Generator → Executor → Synthesizer)
  is NEVER modified by the chatbot layer.

  User Message → [Chatbot Layer: Intent/Follow-up/Clarify] → [SQL Pipeline] → [Chatbot Layer: Enrich Response] → Answer
"""
import json
import re
import logging
from pathlib import Path

from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional

from config import Config

from core.query_understanding import QueryUnderstandingEngine
from core.sql_generator import SQLGenerator
from core.answer_synthesizer import AnswerSynthesizer
from core.input_guardrails import input_guardrails
from core.session_manager import (
    session_manager, detect_follow_up, extract_entities,
    needs_clarification, generate_follow_up_suggestions,
)
from fastapi_offline import FastAPIOffline

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("nl2sql")

# ── FastAPI App ──────────────────────────────────────────────
app = FastAPIOffline(
    title="NL2SQL Prakshepan",
    description="Landslide prediction NL2SQL with conversational chatbot layer",
    version="4.0.0",
)

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled error: {type(exc).__name__}: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "answer": f"I encountered an unexpected error. Please try rephrasing your question.",
            "session_id": "",
            "follow_up_suggestions": [],
        },
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Core SQL Pipeline Components ─────────────────────────────
from core.remote_sql_executor import RemoteSQLExecutor
from core.schema_pruner import SchemaPruner
from core.experience_memory import experience_memory

understanding_engine = QueryUnderstandingEngine()
generator = SQLGenerator()
remote_executor = RemoteSQLExecutor()
synthesizer = AnswerSynthesizer()
pruner = SchemaPruner()

# ── Pre-warm model ───────────────────────────────────────────
from models.llm_manager import llm_manager
try:
    logger.info("Pre-warming LLM model (keep_alive=-1)...")
    llm_manager.warmup()
except Exception as e:
    logger.warning(f"Model warmup failed (non-critical): {e}")

# ── State ────────────────────────────────────────────────────
app_state = {
    "schema_ddl": "",
    "schema_loaded": False,
    "col_names": [],
    "column_metadata": []
}

@app.on_event("startup")
async def load_metadata():
    """Load schema metadata on startup so agents skip local introspector logic."""
    metadata_path = Path(__file__).parent / "data" / "column_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        col_metadata = data.get("columns", [])
        
        col_defs = []
        app_state["col_names"] = []
        for c in col_metadata:
            app_state["col_names"].append(c["name"])
            col_defs.append(f"{c['name']} {c.get('type', 'TEXT')}")
            
        app_state["schema_ddl"] = "CREATE TABLE prediction (\n  " + ",\n  ".join(col_defs) + "\n);\n"
        app_state["column_metadata"] = col_metadata
        app_state["schema_loaded"] = True
        
        understanding_engine.set_column_metadata(col_metadata, {})
        logger.info("Stateless schema loaded successfully for API use.")
    else:
        logger.error("data/column_metadata.json not found! SQL Generation will fail.")

# ── Request/Response Models ──────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None  # Optional: enables conversation mode

class QueryResponse(BaseModel):
    answer: str
    session_id: str = ""
    follow_up_suggestions: list[str] = Field(default_factory=list)

# ═══════════════════════════════════════════════════════════════
#  CHATBOT LAYER — Pure overlay, ZERO SQL pipeline modifications
# ═══════════════════════════════════════════════════════════════

SYSTEM_NAME = "Prakshepan Intelligence Engine"

# ── Conversational Intent Patterns ────────────────────────────
_GREETING_PATTERNS = [
    r"^(hi|hello|hey|good\s*(morning|afternoon|evening)|namaste|greetings)\s*[!.?]*$",
    r"^(howdy|hola|sup|yo)\s*[!.?]*$",
]
_THANKS_PATTERNS = [
    r"(thank|thanks|thankyou|thank\s*you|thnx|thx|dhanyavaad|shukriya)",
    r"^(great|awesome|perfect|wonderful|excellent|nice|good\s*job|well\s*done)\s*[!.?]*$",
]
_HELP_PATTERNS = [
    r"^(help|what\s*can\s*you\s*do|what\s*do\s*you\s*do|how\s*to\s*use|guide|tutorial)",
    r"(what\s*(kind|type)\s*of\s*questions?\s*can\s*(i|you))",
]
_CHITCHAT_PATTERNS = [
    r"^(who\s*are\s*you|what\s*are\s*you|your\s*name|what\s*is\s*your\s*name)",
    r"^(how\s*are\s*you|what'?s\s*up|how\s*do\s*you\s*work)",
]
_GOODBYE_PATTERNS = [
    r"^(bye|goodbye|good\s*bye|see\s*you|take\s*care|ciao|adios)\s*[!.?]*$",
]
_CORRIDOR_PATTERNS = [
    r"(convoy|corridor|route|path|road|highway)\s.*(from|between|along)",
    r"(from\s+\w+\s+to\s+\w+).*(risk|prediction|landslide|danger)",
    r"(along\s+the\s+\w+).*(risk|prediction|landslide)",
]
_OUT_OF_SCOPE_PATTERNS = [
    r"(weather\s*forecast|stock\s*market|cricket|football|movie|song|recipe|joke)",
    r"(write\s*(me\s+)?a\s*(poem|essay|story|code|program))",
    r"(what\s*is\s*the\s*capital|who\s*is\s*the\s*president|population\s*of)",
    r"(translate|convert\s*\d+\s*(kg|km|miles|celsius|fahrenheit))",
]

GREETING_RESPONSE = (
    f"Hello! I'm the {SYSTEM_NAME} — your landslide risk analysis assistant. "
    "You can ask me questions about landslide predictions, risk probabilities, "
    "and geographic risk analysis across different districts and tehsils.\n\n"
    "Here are some things you can ask:\n"
    "• \"What is the landslide probability in Gangtok?\"\n"
    "• \"Which tehsil has the highest risk?\"\n"
    "• \"Show me all high-risk areas in Namchi district\"\n"
    "• \"Compare risk between Gangtok and Mangan\"\n\n"
    "How can I help you today?"
)
THANKS_RESPONSE = (
    "You're welcome! Feel free to ask more questions about landslide predictions "
    "and risk analysis anytime. I'm here to help!"
)
HELP_RESPONSE = (
    f"I'm the {SYSTEM_NAME}. I analyze landslide prediction data and answer "
    "your questions in plain English. Here's what I can do:\n\n"
    "📊 **Risk Analysis**: \"What is the landslide risk in Mangan?\"\n"
    "🗺️ **Geographic Queries**: \"Which district has the most predictions?\"\n"
    "📈 **Comparisons**: \"Compare risk between Gangtok and Namchi\"\n"
    "🔍 **Filtering**: \"Show all tehsils with probability above 80%\"\n"
    "📅 **Temporal**: \"Landslide predictions for today\"\n"
    "⚠️ **Risk Levels**: \"Show me moderate risk areas\" or \"High risk points in Sikkim\"\n\n"
    "Just type your question in plain English!"
)
IDENTITY_RESPONSE = (
    f"I'm the {SYSTEM_NAME}, a natural language query system for landslide "
    "risk prediction data. I convert your questions into database queries "
    "and return easy-to-understand answers about landslide risks across "
    "different regions in Sikkim. Ask me anything about landslide predictions!"
)
GOODBYE_RESPONSE = (
    "Goodbye! Stay safe and feel free to come back anytime you need "
    "landslide risk analysis. Take care! 🙏"
)


def _detect_conversational_intent(text: str, session=None) -> Optional[str]:
    """
    Detect non-data conversational intents.
    Returns a response string if matched, None if it's a data query.
    
    ORDER MATTERS: Check greeting/thanks/help FIRST, then follow-up,
    then clarification, then corridor/out-of-scope.
    """
    t = text.lower().strip()
    t_clean = re.sub(r'[^\w\s]', '', t).strip()

    # ── 1. Greetings ──
    for pat in _GREETING_PATTERNS:
        if re.match(pat, t_clean, re.IGNORECASE):
            return GREETING_RESPONSE
    
    # ── 2. Thanks / Positive feedback ──
    for pat in _THANKS_PATTERNS:
        if re.match(pat, t_clean, re.IGNORECASE):
            return THANKS_RESPONSE
    
    # ── 3. Help / Capabilities ──
    for pat in _HELP_PATTERNS:
        if re.search(pat, t_clean, re.IGNORECASE):
            return HELP_RESPONSE
    
    # ── 4. Identity / Who are you ──
    for pat in _CHITCHAT_PATTERNS:
        if re.search(pat, t_clean, re.IGNORECASE):
            return IDENTITY_RESPONSE
    
    # ── 5. Goodbye ──
    for pat in _GOODBYE_PATTERNS:
        if re.match(pat, t_clean, re.IGNORECASE):
            return GOODBYE_RESPONSE

    # ── 6. Corridor / Route queries (out of scope — graceful) ──
    for pat in _CORRIDOR_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            # Try to extract mentioned places
            known_places = ["gangtok", "namchi", "mangan", "gyalshing", "pakyong", 
                           "soreng", "nathula", "rangpo", "ravangla", "chungthang"]
            found = [p.title() for p in known_places if p in t]
            place_str = " and ".join(found) if found else "the mentioned areas"
            return (
                f"Route/corridor-based analysis requires spatial geometry data which "
                f"isn't available in the current prediction system.\n\n"
                f"However, I can show you landslide predictions for {place_str} individually! "
                f"Try asking:\n"
                f"• \"Show high risk areas in {found[0] if found else 'Gangtok'}\"\n"
                f"• \"Compare risk between {found[0] if found else 'Gangtok'} and {found[1] if len(found) > 1 else 'Namchi'}\""
            )

    # ── 7. Out-of-scope (non-landslide) ──
    for pat in _OUT_OF_SCOPE_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            return (
                "I'm specifically designed for landslide risk prediction analysis. "
                "I can't help with that topic, but I'd be happy to answer questions about:\n"
                "• Landslide predictions and probabilities\n"
                "• Risk levels across districts and tehsils\n"
                "• Geographic risk comparisons\n\n"
                "What would you like to know about landslide risks?"
            )

    # ── 8. Clarification needed (too vague, no session context) ──
    clarification = needs_clarification(t, session)
    if clarification:
        return clarification

    # ── 9. Very short non-data input ──
    DATA_WORDS = {
        "districts", "tehsils", "states", "predictions", "landslide", "landslides",
        "probability", "risk", "dangerous", "safe", "gangtok", "namchi", "mangan",
        "pakyong", "gyalshing", "soreng", "sikkim", "high", "moderate", "medium",
        "low", "today", "total", "count", "average", "compare", "points",
    }
    if len(t_clean.split()) <= 1 and t_clean not in DATA_WORDS:
        if session and session.turns:
            return None  # Let follow-up handler deal with it
        return (
            "I didn't quite understand that. Could you ask a complete question about "
            "landslide predictions? For example:\n"
            "• \"What is the landslide risk in Gangtok?\"\n"
            "• \"Show me high risk areas in Sikkim\"\n"
            "• \"How many moderate risk points in Namchi?\""
        )

    return None


# ── API Route ────────────────────────────────────────────────
@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """
    Conversational NL2SQL endpoint:
    
    Layer 1 (Chatbot): Intent detection, follow-up resolution, clarification
    Layer 2 (SQL Pipeline): Understanding → Generation → Execution → Synthesis  [UNTOUCHED]
    Layer 3 (Chatbot): Response enrichment, follow-up suggestions, session update
    """
    question = req.query.strip()
    if not question:
        raise HTTPException(400, "Query cannot be empty")

    # ── Security Gate: SQL/Prompt Injection Check ────────────
    guard = input_guardrails.validate(question)
    if not guard["safe"]:
        return QueryResponse(
            answer=guard["blocked_reason"],
            session_id="",
            follow_up_suggestions=[],
        )
    question = guard["sanitized_query"]

    # ── Session Management ───────────────────────────────────
    session = session_manager.get_or_create(req.session_id)
    sid = session.session_id

    # ═══ LAYER 1: CHATBOT PRE-PROCESSING ═════════════════════
    
    # Step 1A: Conversational intent check (instant, no LLM)
    conv_response = _detect_conversational_intent(question, session)
    if conv_response:
        logger.info(f"[{sid}] Conversational intent: {question[:50]}")
        session_manager.add_turn(sid, question, conv_response)
        return QueryResponse(
            answer=conv_response,
            session_id=sid,
            follow_up_suggestions=["Show me landslide predictions", "Which district has the highest risk?", "Help"],
        )

    # Step 1B: Follow-up detection (enriches question with context)
    follow_up = detect_follow_up(question, session)
    enriched_question = question
    if follow_up["is_follow_up"]:
        logger.info(f"[{sid}] Follow-up ({follow_up['type']}): {question}")
        enriched_question = f"{question} {follow_up['enriched_context']}"

    # ═══ LAYER 2: SQL PIPELINE ═════════════════════════════════
    
    if not app_state["schema_loaded"]:
        raise HTTPException(500, "Schema metadata not loaded on startup")

    logger.info(f"[{sid}] Processing data query: {question}")

    # 2A. Query Understanding
    plan = await understanding_engine.understand(enriched_question)

    # 2A.5 Schema Pruning — select relevant columns for this query
    pruned = pruner.prune(enriched_question, plan)
    pruned_ddl = pruned["schema_ddl"]
    pruned_names = pruned["selected_names"]

    # 2A.6 Experience Memory — dormant (wire in after regression testing)
    rlaif_rules = ""

    # 2A.7 Complexity classification — adaptive prompt selection
    complexity = understanding_engine.classify_complexity(
        enriched_question, plan.get("intent_types", [])
    )

    # 2B. SQL Generation
    gen_result = await generator.generate(
        original_query=enriched_question,
        resolved_question=plan.get("resolved_question", enriched_question),
        schema_ddl=pruned_ddl,
        table_name="prediction",
        enum_values="",
        reasoning=plan.get("reasoning", ""),
        target_columns=plan.get("target_columns"),
        filter_conditions=plan.get("filter_conditions"),
        aggregation=plan.get("aggregation"),
        group_by=plan.get("group_by"),
        order_by=plan.get("order_by"),
        limit=plan.get("limit"),
        business_hints=plan.get("business_hints", []),
        rlaif_rules=rlaif_rules,
        valid_column_names=pruned_names,
        sample_rows=[],
        intent_types=plan.get("intent_types", []),
        complexity=complexity,
        semantic_hints=plan.get("semantic_conditions", []),
        column_metadata=app_state["column_metadata"],
        column_profiles={}
    )
    sql = gen_result["sql"]
    logger.info(f"[{sid}] Generated SQL [{complexity}]: {sql}")

    # 2C. Execute SQL via Remote Database API
    exec_result = remote_executor.execute(sql)

    # 2D. LLM NL Synthesis
    answer = await synthesizer.synthesize(
        question=question, 
        sql=sql, 
        results=exec_result, 
        use_llm=True
    )

    # ═══ LAYER 3: CHATBOT POST-PROCESSING ════════════════════
    
    # Step 3A: Extract entities for session tracking
    entities = extract_entities(question)
    
    # Step 3B: Generate follow-up suggestions
    suggestions = generate_follow_up_suggestions(question, answer, entities)
    
    # Step 3C: Update session with this turn
    session_manager.add_turn(sid, question, answer, sql, entities)
    
    logger.info(f"[{sid}] Answer delivered ({len(answer)} chars), suggestions: {suggestions}")

    return QueryResponse(
        answer=answer,
        session_id=sid,
        follow_up_suggestions=suggestions,
    )

# ── Health Check ─────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "schema_loaded": app_state["schema_loaded"],
        "active_sessions": session_manager.active_count,
    }

# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
