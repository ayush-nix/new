import json
import logging
from pathlib import Path

from fastapi import UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import Config

from core.query_understanding import QueryUnderstandingEngine
from core.sql_generator import SQLGenerator
from core.answer_synthesizer import AnswerSynthesizer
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
    description="6-agent pipeline: Guardrails → Understanding → Pruner → Generator → Validator → Synthesizer",
    version="3.0.0",
)

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled error: {type(exc).__name__}: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "question": "", "sql": "", "valid": False,
            "results": {"success": False, "columns": [], "rows": [], "row_count": 0, "error": str(exc)},
            "answer": f"Error: {type(exc).__name__}: {str(exc)}",
            "confidence": 0, "cached": False,
            "generation_time_ms": 0, "total_time_ms": 0,
        },
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Core Components ──────────────────────────────────────────
from core.query_understanding import QueryUnderstandingEngine
from core.sql_generator import SQLGenerator
from core.remote_sql_executor import RemoteSQLExecutor
from core.answer_synthesizer import AnswerSynthesizer

understanding_engine = QueryUnderstandingEngine()
generator = SQLGenerator()
remote_executor = RemoteSQLExecutor()
synthesizer = AnswerSynthesizer()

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
        
        # Build minimal schema DDL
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

class QueryResponse(BaseModel):
    answer: str

# ── API Route ────────────────────────────────────────────────
@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """
    Stateless endpoint:
    1. Input Question
    2. Generate SQL
    3. Execute Query on Remote Database
    4. Generate NL Answer
    """
    question = req.query.strip()
    if not question:
        raise HTTPException(400, "Query cannot be empty")

    if not app_state["schema_loaded"]:
        raise HTTPException(500, "Schema metadata not loaded on startup")

    logger.info(f"Processing query: {question}")

    # 1. Query Understanding
    plan = await understanding_engine.understand(question)
    
    # 2. SQL Generation
    gen_result = await generator.generate(
        original_query=question,
        resolved_question=plan.get("resolved_question", question),
        schema_ddl=app_state["schema_ddl"],
        table_name="prediction",
        enum_values="",
        reasoning=plan.get("reasoning", ""),
        target_columns=plan.get("target_columns"),
        filter_conditions=plan.get("filter_conditions"),
        aggregation=plan.get("aggregation"),
        group_by=plan.get("group_by"),
        order_by=plan.get("order_by"),
        limit=plan.get("limit"),
        business_hints=[],
        rlaif_rules=[],
        valid_column_names=app_state["col_names"],
        sample_rows=[],
        intent_types=plan.get("intent_types", []),
        complexity="simple",
        semantic_hints=[],
        column_metadata=app_state["column_metadata"],
        column_profiles={}
    )
    sql = gen_result["sql"]
    logger.info(f"Generated SQL: {sql}")

    # 3. Remote Execution 
    exec_result = remote_executor.execute(sql)

    # 4. LLM NL Synthesis via Model
    answer = await synthesizer.synthesize(
        question=question, 
        sql=sql, 
        results=exec_result, 
        use_llm=True
    )

    return QueryResponse(answer=answer)

# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)

