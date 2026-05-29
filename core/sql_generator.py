"""
Agent 3: SQL Generator — DIN-SQL Inspired Adaptive Prompting v3.1.

Key v3.1 fixes over v3.0:
  - Switched from sqlcoder:7b back to llama3.1:8b
    (sqlcoder hallucinated tables/columns from its Spider training data)
  - Added CORRELATED subquery skeleton for "similar conditions" / "lower X"
  - Added CONTRADICTION grounding for "safe but hidden danger" patterns
  - Strengthened schema grounding: table name injected into DDL, repeated 5x
  - Added output type detection: "show cases" → ROWS, not AVG
  - Anti-hallucination: schema DDL now starts with "-- ONLY TABLE: {table_name}"
"""
import re
import time
import logging
from config import Config
from models.llm_manager import llm_manager
from core.column_sanitizer import build_column_dictionary

logger = logging.getLogger("nl2sql.agent3_generator")


# ── EASY Prompt (~400 tokens) ────────────────────────────────
EASY_PROMPT = """### Task
Generate a single SQLite SELECT query to answer the question.
Output ONLY the SQL. No explanation. No markdown.

### Database Schema
{schema_ddl}

{column_dictionary}

{geo_join_block}

### Question
{resolved_question}

### Rules
- Primary table is: prediction (alias p). Use alias p when JOINing.
- For place names: JOIN geo_districts/geo_states/geo_tehsils. Name is in the "key" column (snake_case).
- Convert place names: lowercase + replace spaces with underscores (e.g., 'Himachal Pradesh' → 'himachal_pradesh').
- If NO place name is mentioned, query prediction table directly (no JOIN needed).
- ONLY use column names listed in the COLUMN DICTIONARY above — never invent columns.
- SQLite syntax only.
- LIMIT to {limit} unless the question asks for all rows.

### REMINDER — EXACT column names: {column_name_list}

### SQL
SELECT"""

# ── MEDIUM Prompt (~1200 tokens) ─────────────────────────────
MEDIUM_PROMPT = """### Task
Generate a single SQLite SELECT query to answer the question.
Output ONLY the SQL. No explanation. No markdown.

### Database Schema
-- Any column NOT listed below does NOT exist. Do NOT invent columns.
{schema_ddl}

{column_dictionary}

{geo_join_block}

### Question
{resolved_question}

### Pre-Analysis
Target columns: {target_columns}
Intent: {intent_types}
Output type: {output_type}
{business_context}

### SQL Pattern to Follow
{sql_skeleton}

### Rules
1. Primary table is: prediction (alias p). Use alias p when JOINing.
2. For place/district/state names: JOIN the geo table, match on "key" column (snake_case).
3. If NO place name is mentioned, query prediction directly without JOINs.
4. ONLY use column names from the COLUMN DICTIONARY above. Copy-paste column names exactly as shown.
5. SQLite syntax: DATE('now'), LIKE (not ILIKE), LIMIT N (not TOP N).
6. Check COLUMN DICTIONARY for value ranges. Probabilities are 0.0-1.0 (NOT 0-100).
7. LIMIT to {limit} unless the question asks for all rows.
8. If output type is ROWS, use SELECT * or SELECT column_list. Do NOT return AVG/COUNT alone.

### REMINDER — EXACT column names: {column_name_list}

### SQL
SELECT"""

# ── HARD Prompt (~2500 tokens) ───────────────────────────────
HARD_PROMPT = """### Task
Generate a single SQLite SELECT query to answer the question.
Output ONLY the SQL. No explanation. No markdown.

### Database Schema
-- *** ONLY columns listed in the COLUMN DICTIONARY below exist ***
{schema_ddl}

{column_dictionary}

{geo_join_block}

### Real Data Sample (study the data types and value ranges)
{sample_rows}

### Question
{resolved_question}
Original query: "{original_query}"
Output type required: {output_type}

### Step-by-Step Reasoning (from pre-analysis)
{reasoning}

### Pre-Identified Structure
Target columns: {target_columns}
Filter conditions: {filter_conditions}
Aggregation: {aggregation}
Group by: {group_by}
Order by: {order_by}
Limit: {limit}

### Business Context
{business_context}

### SQL Pattern to Follow
{sql_skeleton}

### Experience Hints (consider these patterns from past queries — use your judgment)
{rlaif_rules}

### Critical Rules
1. PRIMARY TABLE: prediction (alias p). Use FROM prediction p.
2. ONLY use column names from the COLUMN DICTIONARY. Copy-paste EXACTLY as spelled.
3. FOR PLACE NAMES (district/state/tehsil): JOIN the geo table, match "key" column (snake_case).
   Convert user input: lowercase + replace spaces with underscores.
   If NO place name is mentioned, do NOT add JOINs.
4. SQLite syntax ONLY: DATE('now'), LIKE (not ILIKE), LIMIT N (not TOP N).
5. Probabilities are 0.0-1.0, not 0-100.
6. COLUMN CONSISTENCY: outer WHERE and subquery must use the EXACT SAME column.
7. NO HALLUCINATED TIME FILTERS unless question explicitly mentions time words.
8. FOR ABOVE/BELOW AVERAGE: WHERE col > (SELECT AVG(col) FROM prediction)
9. FOR CORRELATED SUBQUERIES: Use alias a for outer, b for inner.
10. OUTPUT TYPE: If ROWS, return SELECT p.* or column_list. NOT just AVG/COUNT.
11. FOR TEMPORAL COMPARISONS: Self-JOIN on location_id:
    SELECT a.* FROM prediction a JOIN prediction b ON a.location_id = b.location_id
    WHERE a.prediction_date = 'DATE1' AND b.prediction_date = 'DATE2'
12. FOR CONSECUTIVE CONDITIONS: GROUP BY location_id, count qualifying days.
13. FOR UNIT CONVERSIONS: 30 degrees = 0.5236 radians.

### REMINDER — EXACT column names: {column_name_list}

### SQL
SELECT"""


# ── SQL Pattern Skeletons ────────────────────────────────────
SQL_SKELETONS = {
    "COMPARISON_VS_AVG": """-- For "higher/lower than average" questions:
-- IMPORTANT: Return ROWS (SELECT *), not just the average value
SELECT * FROM {table}
WHERE target_col > (SELECT AVG(target_col) FROM {table})
LIMIT 100""",

    "CORRELATED": """-- For "compared to similar conditions" / "records with lower X" / "relative to":
-- Use correlated subquery with aliases a (outer) and b (inner)
SELECT a.* FROM {table} a
WHERE a.target_col > (
    SELECT AVG(b.target_col) FROM {table} b
    WHERE b.condition_col < a.condition_col
)
LIMIT 100""",

    "CONTRADICTION": """-- For "X looks safe but Y suggests danger" / "appears X but actually Y":
-- Also for "X was high but Y was zero" / anomaly detection
-- Model contradiction as: one indicator shows X + another shows opposite
-- Use ACTUAL column names from the COLUMN DICTIONARY
SELECT * FROM {table}
WHERE apparent_safe_col < (SELECT AVG(apparent_safe_col) FROM {table})
  AND hidden_danger_col > (SELECT AVG(hidden_danger_col) FROM {table})
LIMIT 100""",

    "RANKING": """-- For "top N" / "highest" / "lowest" questions:
SELECT * FROM {table}
ORDER BY target_col DESC
LIMIT N""",

    "AGGREGATION": """-- For count/average/sum questions:
SELECT AGG_FUNCTION(target_col) FROM {table}
WHERE filter_conditions""",

    "TEMPORAL": """-- For "recent" / "last N days" / "on date X" questions:
SELECT * FROM {table}
WHERE prediction_date >= DATE('now', '-N days')
LIMIT 100""",

    # ── NEW: Temporal State Comparison ────────────────────────
    "TEMPORAL_COMPARISON": """-- For "changed from X to Y" / "flipped" / "was X on day1 but Y on day2":
-- Self-JOIN same location across different dates via location_id
SELECT a.* FROM {table} a
JOIN {table} b ON a.location_id = b.location_id
WHERE a.prediction_date = 'DATE1' AND b.prediction_date = 'DATE2'
  AND a.target_col > threshold AND b.target_col < threshold
LIMIT 100""",

    # ── NEW: Consecutive Days Pattern ─────────────────────────
    "CONSECUTIVE_DAYS": """-- For "stayed above X for N consecutive days" / "persistent conditions":
-- Group by location_id, count qualifying days in date range
SELECT location_id, COUNT(*) as qualifying_days
FROM {table}
WHERE target_col > threshold
  AND prediction_date BETWEEN 'start_date' AND 'end_date'
GROUP BY location_id
HAVING COUNT(*) >= N
ORDER BY qualifying_days DESC""",

    # ── NEW: Percentile / Top N% ──────────────────────────────
    "PERCENTILE": """-- For "top 10%" / "bottom 5%" / "outliers" / "extreme values":
-- SQLite percentile via OFFSET trick
SELECT * FROM {table}
WHERE target_col > (
    SELECT target_col FROM {table}
    ORDER BY target_col DESC
    LIMIT 1 OFFSET (SELECT COUNT(*) * 10 / 100 FROM {table})
)
LIMIT 100""",

    # ── NEW: Date Aggregation / Day-by-Day Summary ────────────
    "DATE_AGGREGATION": """-- For "day-by-day summary" / "which date had most" / "weekday vs weekend":
-- SQLite date functions: strftime('%w', date) = weekday (0=Sun, 6=Sat)
-- strftime('%Y-%m-%d', date) = date string
SELECT prediction_date,
    COUNT(*) as total_records,
    AVG(target_col) as avg_value,
    SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as high_risk_count
FROM {table}
WHERE prediction_date BETWEEN 'start_date' AND 'end_date'
GROUP BY prediction_date
ORDER BY prediction_date""",

    # ── NEW: Duplicate / Cross-Location Match ─────────────────
    "DUPLICATE_DETECTION": """-- For "matching values" / "duplicates" / "all districts simultaneously":
-- Self-JOIN to find locations with matching or simultaneous conditions
SELECT a.prediction_date, COUNT(DISTINCT a.encrypted_lat || ',' || a.encrypted_lon) as location_count
FROM {table} a
WHERE a.target_col > threshold
GROUP BY a.prediction_date
HAVING location_count >= N
ORDER BY a.prediction_date""",
}


class SQLGenerator:
    """Agent 3: Complexity-adaptive SQL generation with anti-hallucination."""

    def __init__(self):
        pass

    async def generate(self, original_query: str, resolved_question: str,
                       schema_ddl: str, table_name: str,
                       enum_values: str = "",
                       reasoning: str = "",
                       target_columns: list = None,
                       filter_conditions: list = None,
                       aggregation: str = None,
                       group_by: list = None,
                       order_by: dict = None,
                       limit: int = None,
                       business_hints: list = None,
                       rlaif_rules: str = "",
                       valid_column_names: list = None,
                       sample_rows: list = None,
                       intent_types: list = None,
                       complexity: str = "MEDIUM",
                       semantic_hints: list = None,
                       column_metadata: list = None,
                       column_profiles: dict = None) -> dict:
        """Generate SQL using complexity-adaptive prompting."""
        start = time.time()

        # Detect output type: does the user want ROWS or a single VALUE?
        output_type = self._detect_output_type(original_query, intent_types)

        prompt = self._build_prompt(
            complexity=complexity,
            original_query=original_query,
            resolved_question=resolved_question,
            schema_ddl=schema_ddl,
            table_name=table_name,
            reasoning=reasoning,
            target_columns=target_columns,
            filter_conditions=filter_conditions,
            aggregation=aggregation,
            group_by=group_by,
            order_by=order_by,
            limit=limit,
            business_hints=business_hints,
            rlaif_rules=rlaif_rules,
            valid_column_names=valid_column_names,
            sample_rows=sample_rows,
            intent_types=intent_types,
            semantic_hints=semantic_hints,
            output_type=output_type,
            column_metadata=column_metadata,
            column_profiles=column_profiles,
        )

        try:
            raw = await llm_manager.generate_sql(prompt=prompt)
            sql = self._extract_sql(raw)
            sql = self._post_process_sql(sql, original_query)

            elapsed = int((time.time() - start) * 1000)
            logger.info(f"Agent 3 [{complexity}|{output_type}]: SQL in {elapsed}ms — {sql[:120]}...")

            return {
                "sql": sql,
                "raw_output": raw,
                "generation_time_ms": elapsed,
                "model_used": llm_manager.sql_model,
                "prompt_used": prompt,
                "complexity": complexity,
                "output_type": output_type,
            }

        except Exception as e:
            elapsed = int((time.time() - start) * 1000)
            logger.error(f"Agent 3: Generation failed in {elapsed}ms — {e}")
            return {
                "sql": "",
                "raw_output": str(e),
                "generation_time_ms": elapsed,
                "model_used": llm_manager.sql_model,
                "prompt_used": prompt,
                "complexity": complexity,
                "output_type": output_type,
            }

    def _detect_output_type(self, query: str, intent_types: list = None) -> str:
        """
        Detect whether the user wants ROWS or a single VALUE.
        
        WHY: "show cases where risk is high" → ROWS (SELECT *)
             "what is the average risk?" → VALUE (SELECT AVG)
        
        The old system returned AVG for "find records where risk > avg"
        because it saw "average" in the query. But "average" was the
        COMPARISON TARGET, not the desired output.
        """
        q = query.lower()
        
        # ROWS signals: user wants records/cases/data
        row_signals = [
            "show", "find", "list", "display", "cases where", "records where",
            "records with", "rows where", "data where", "entries where",
            "cases when", "which records", "which cases", "give me",
            "show me", "identify", "fetch", "get", "return",
        ]
        for sig in row_signals:
            if sig in q:
                return "ROWS"
        
        # VALUE signals: user wants a number/aggregate
        value_signals = [
            "how many", "what is the average", "what is the total",
            "what is the count", "what is the sum", "what is the min",
            "what is the max", "calculate", "compute",
        ]
        for sig in value_signals:
            if sig in q:
                return "VALUE"
        
        # Default: if query contains comparison keywords, likely wants rows
        if any(kw in q for kw in ["compared to", "higher than", "lower than", "but", "similar"]):
            return "ROWS"
        
        return "ROWS"  # Default to rows — safer than returning a single number

    def _build_prompt(self, complexity: str, **kwargs) -> str:
        """Build complexity-adaptive prompt."""
        table_name = kwargs["table_name"]
        resolved_question = kwargs["resolved_question"]
        schema_ddl = kwargs["schema_ddl"]
        valid_column_names = kwargs.get("valid_column_names") or []
        limit = kwargs.get("limit") or 100
        target_columns = kwargs.get("target_columns")
        intent_types = kwargs.get("intent_types") or []
        original_query = kwargs.get("original_query", "")
        reasoning = kwargs.get("reasoning", "")
        filter_conditions = kwargs.get("filter_conditions")
        aggregation = kwargs.get("aggregation")
        group_by = kwargs.get("group_by")
        order_by = kwargs.get("order_by")
        business_hints = kwargs.get("business_hints") or []
        semantic_hints = kwargs.get("semantic_hints") or []
        rlaif_rules = kwargs.get("rlaif_rules", "")
        sample_rows = kwargs.get("sample_rows")
        output_type = kwargs.get("output_type", "ROWS")
        column_metadata = kwargs.get("column_metadata") or []
        column_profiles = kwargs.get("column_profiles") or {}

        col_list_str = ", ".join(valid_column_names) if valid_column_names else ""

        # Build the structured column dictionary table
        if column_metadata:
            pruned_set = set(c.lower() for c in valid_column_names) if valid_column_names else None
            if pruned_set:
                filtered_meta = [c for c in column_metadata if c["name"].lower() in pruned_set]
            else:
                filtered_meta = column_metadata
            col_dict_str = build_column_dictionary(filtered_meta, column_profiles)
        elif valid_column_names:
            simple_meta = [{"name": c, "type": "text", "description": ""} for c in valid_column_names]
            col_dict_str = build_column_dictionary(simple_meta)
        else:
            col_dict_str = ""

        # Build geo JOIN instruction block (injected into all prompts)
        geo_join_block = self._build_geo_join_block(original_query, business_hints)

        if complexity == "EASY":
            return EASY_PROMPT.format(
                schema_ddl=schema_ddl,
                resolved_question=resolved_question,
                limit=limit,
                column_dictionary=col_dict_str,
                column_name_list=col_list_str,
                geo_join_block=geo_join_block,
            )

        # Build common strings for MEDIUM/HARD
        target_cols_str = ", ".join(target_columns) if isinstance(target_columns, list) and target_columns else "auto-detect"
        skeleton_str = self._select_skeleton(intent_types, table_name, original_query)

        # Business context: combine business hints + semantic soft hints
        context_lines = []
        for h in business_hints[:3]:
            context_lines.append(f"- {h}")
        for sh in semantic_hints[:3]:
            context_lines.append(f"- {sh}")
        business_context = "\n".join(context_lines) if context_lines else "None"

        if complexity == "MEDIUM":
            return MEDIUM_PROMPT.format(
                schema_ddl=schema_ddl,
                resolved_question=resolved_question,
                target_columns=target_cols_str,
                intent_types=", ".join(intent_types),
                business_context=business_context,
                sql_skeleton=skeleton_str,
                limit=limit,
                column_name_list=col_list_str,
                output_type=output_type,
                column_dictionary=col_dict_str,
                geo_join_block=geo_join_block,
            )

        # HARD prompt — full decomposition
        filter_lines = []
        for f in (filter_conditions or []):
            if isinstance(f, dict):
                filter_lines.append(f"  - {f.get('column', '?')} {f.get('operator', '=')} {f.get('value', '?')}")
            else:
                filter_lines.append(f"  - {f}")
        filters_str = "\n".join(filter_lines) or "None specified"

        if isinstance(order_by, dict):
            order_str = f"{order_by.get('column', '')} {order_by.get('direction', 'DESC')}"
        elif isinstance(order_by, list) and order_by:
            first = order_by[0]
            order_str = f"{first.get('column', '')} {first.get('direction', 'DESC')}" if isinstance(first, dict) else str(first)
        elif order_by:
            order_str = str(order_by)
        else:
            order_str = "None"

        if isinstance(group_by, list):
            group_str = ", ".join(str(g) for g in group_by) if group_by else "None"
        elif group_by:
            group_str = str(group_by)
        else:
            group_str = "None"

        sample_str = self._format_sample_rows(sample_rows, valid_column_names)

        return HARD_PROMPT.format(
            schema_ddl=schema_ddl,
            sample_rows=sample_str,
            resolved_question=resolved_question,
            original_query=original_query,
            reasoning=reasoning or "(no pre-analysis available)",
            target_columns=target_cols_str,
            filter_conditions=filters_str,
            aggregation=aggregation or "None",
            group_by=group_str,
            order_by=order_str,
            limit=limit or "100 (default)",
            business_context=business_context,
            sql_skeleton=skeleton_str,
            rlaif_rules=rlaif_rules or "(no experience hints apply)",
            table_name=table_name,
            column_name_list=col_list_str,
            output_type=output_type,
            column_dictionary=col_dict_str,
            geo_join_block=geo_join_block,
        )

    def _build_geo_join_block(self, query: str, business_hints: list = None) -> str:
        """
        Build geography JOIN instruction block for the LLM prompt.
        
        STRATEGY: Always include JOIN reference AND human-readability rules.
        When place names detected, EMPHASIZE JOINs.
        When no place name found, still require name resolution if _id columns appear in SELECT.
        """
        q_lower = (query or "").lower()
        hints = " ".join(business_hints or []).lower()
        combined = q_lower + " " + hints

        # Detect if any place name or geography term is present
        GEO_SIGNALS = [
            "district", "state", "tehsil", "region", "area", "zone",
            "sikkim", "gangtok", "namchi", "mangan", "gyalshing", "pakyong", "soreng",
            "west bengal", "himachal", "uttarakhand", "arunachal", "jammu", "kashmir",
            "ladakh", "assam", "meghalaya", "mizoram", "nagaland", "manipur", "tripura",
            "which place", "which location", "where", "per district", "by state",
            "rangpo", "ravangla", "yuksom", "chungthang", "lachen", "dzongu",
            "place", "location", "dangerous", "safe", "risky", "prone",
            "top", "highest", "lowest", "most", "compare", "between",
        ]
        needs_geo = any(sig in combined for sig in GEO_SIGNALS)

        block = """### Geographic Tables (JOIN Reference)
-- geo_states: id, key (snake_case state name like 'sikkim', 'himachal_pradesh')
-- geo_districts: id, state_id, key (snake_case district name like 'gangtok', 'namchi', 'pakyong')
-- geo_tehsils: id, district_id, key (snake_case tehsil name like 'rangpo', 'ravangla')
-- location_points: id, encrypted_lat, encrypted_lon, state_id, district_id, tehsil_id

### ⚠️ CRITICAL HUMAN-READABILITY RULES ⚠️
-- NEVER SELECT raw district_id, state_id, or tehsil_id as output columns.
-- Instead, ALWAYS JOIN the corresponding geo table and SELECT the .key column AS a readable alias.
-- WRONG: SELECT district_id, COUNT(*) FROM prediction GROUP BY district_id
-- RIGHT: SELECT gd.key AS district, COUNT(*) AS total FROM prediction p JOIN geo_districts gd ON p.district_id = gd.id GROUP BY gd.key
-- WRONG: SELECT tehsil_id, landslide_probability FROM prediction
-- RIGHT: SELECT gt.key AS tehsil, p.landslide_probability FROM prediction p JOIN geo_tehsils gt ON p.tehsil_id = gt.id
-- The "key" column contains the human-readable name (e.g., 'gangtok', 'ravangla').
-- The "prediction" column: 1 = landslide predicted, 0 = no landslide.

### Geo Hierarchy Rules
-- States contain Districts. Districts contain Tehsils.
-- If user asks for "tehsils under X", X is the District. You must JOIN both tables and filter by the District!

### JOIN Examples
-- "probability in Gangtok":
--   SELECT gt.key AS tehsil, p.landslide_probability, p.prediction_date
--   FROM prediction p JOIN geo_districts gd ON p.district_id = gd.id
--   JOIN geo_tehsils gt ON p.tehsil_id = gt.id
--   WHERE gd.key = 'gangtok'
-- "total landslide records per district":
--   SELECT gd.key AS district, COUNT(*) AS total_records
--   FROM prediction p JOIN geo_districts gd ON p.district_id = gd.id
--   WHERE p.prediction = 1 GROUP BY gd.key ORDER BY total_records DESC
-- "top 5 dangerous areas":
--   SELECT gt.key AS tehsil, gd.key AS district, MAX(p.landslide_probability) AS max_probability
--   FROM prediction p JOIN geo_districts gd ON p.district_id = gd.id
--   JOIN geo_tehsils gt ON p.tehsil_id = gt.id
--   GROUP BY gt.key, gd.key ORDER BY max_probability DESC LIMIT 5
-- "average probability per district":
--   SELECT gd.key AS district, ROUND(AVG(p.landslide_probability), 4) AS avg_probability
--   FROM prediction p JOIN geo_districts gd ON p.district_id = gd.id
--   GROUP BY gd.key ORDER BY avg_probability DESC"""

        if needs_geo:
            block += "\n-- *** THIS QUERY MENTIONS A PLACE/RANKING/COMPARISON — use JOINs as shown above ***"
            block += "\n-- IMPORTANT: Convert place names to snake_case: lowercase + replace spaces with underscores"
            block += "\n-- CRITICAL: ALWAYS SELECT gt.key AS tehsil and/or gd.key AS district in your output so the user sees place NAMES, not IDs!"
        else:
            block += "\n-- Even if no place is mentioned, if your SELECT would include district_id/state_id/tehsil_id, replace them with JOINed name columns."

        return block

    def _format_sample_rows(self, sample_rows: list, valid_columns: list) -> str:
        """Format sample rows, showing only pruned columns."""
        if not sample_rows:
            return "(no sample data available)"
        
        valid_set = set(valid_columns) if valid_columns else None
        lines = []
        for i, row in enumerate(sample_rows[:3], 1):
            parts = []
            for k, v in row.items():
                if valid_set and k not in valid_set:
                    continue
                if v is not None:
                    val_str = str(v)
                    if len(val_str) > 30:
                        val_str = val_str[:27] + "..."
                    parts.append(f"{k}={val_str}")
            lines.append(f"Row {i}: {', '.join(parts[:15])}")
        return "\n".join(lines)

    def _select_skeleton(self, intent_types: list, table_name: str, query: str) -> str:
        """
        Select the right SQL pattern skeleton based on detected intent.
        
        Priority order (most specific first):
        1. TEMPORAL_COMPARISON — state flips, changes between dates
        2. CONSECUTIVE_DAYS — sustained conditions over time
        3. DUPLICATE_DETECTION — matching/simultaneous across locations
        4. CORRELATED — subquery comparisons
        5. CONTRADICTION — anomaly / "X but Y"  
        6. PERCENTILE — top/bottom N%
        7. DATE_AGGREGATION — day-by-day summaries
        8. COMPARISON_VS_AVG — above/below average
        9. RANKING, AGGREGATION, TEMPORAL — simple patterns
        """
        q_lower = query.lower()

        # ── 1. TEMPORAL_COMPARISON: state flips across dates ──
        temporal_comp_signals = [
            "flipped", "changed from", "switched from", "went from",
            "was .* on .* but", "flagged .* but safe",
            "risky on .* but safe", "safe .* but .* risky",
            "low to high", "high to low", "prediction .* before",
            "day before", "the day after", "compared to previous",
        ]
        for sig in temporal_comp_signals:
            if re.search(sig, q_lower):
                return SQL_SKELETONS["TEMPORAL_COMPARISON"].format(table=table_name)

        # ── 2. CONSECUTIVE_DAYS: sustained conditions ─────────
        consecutive_signals = [
            "consecutive", "sustained", "stayed above", "stayed below",
            "remained", "persistent", "continuously", "for more than",
            r"\d+\s*days\s+(?:straight|in a row)",
            "lingering",
        ]
        for sig in consecutive_signals:
            if re.search(sig, q_lower):
                return SQL_SKELETONS["CONSECUTIVE_DAYS"].format(table=table_name)

        # ── 3. DUPLICATE_DETECTION: matching/simultaneous ─────
        duplicate_signals = [
            "duplicate", "exactly matching", "simultaneously",
            "all .* districts", "all .* zones", "all .* locations",
            "same value", "matching another",
        ]
        for sig in duplicate_signals:
            if re.search(sig, q_lower):
                return SQL_SKELETONS["DUPLICATE_DETECTION"].format(table=table_name)

        # ── 4. CORRELATED subquery patterns ───────────────────
        correlated_signals = [
            "similar conditions", "similar", "compared to", "relative to",
            "records with lower", "records with higher", "records where",
            "of records with", "of those with",
        ]
        for sig in correlated_signals:
            if sig in q_lower:
                return SQL_SKELETONS["CORRELATED"].format(table=table_name)

        # ── 5. CONTRADICTION: anomaly / "X but Y" ────────────
        if re.search(r'\b(but|however|yet|while|although)\b', q_lower):
            if re.search(r'\b(safe|stable|calm|low|hidden|danger|risk|high|zero|no |anomal)', q_lower):
                return SQL_SKELETONS["CONTRADICTION"].format(table=table_name)

        # ── 6. PERCENTILE: top/bottom N% ─────────────────────
        percentile_signals = [
            r'top\s+\d+\s*%', r'bottom\s+\d+\s*%',
            "percentile", "outlier", "extreme value",
            r'top\s+\d+\s*percent', r'bottom\s+\d+\s*percent',
        ]
        for sig in percentile_signals:
            if re.search(sig, q_lower):
                return SQL_SKELETONS["PERCENTILE"].format(table=table_name)

        # ── 7. DATE_AGGREGATION: summaries by date ────────────
        date_agg_signals = [
            "day-by-day", "day by day", "daily summary",
            "weekday", "weekend", "which date had",
            "which day had", "maximum number of",
            "per day", "each day", "date .* most",
        ]
        for sig in date_agg_signals:
            if re.search(sig, q_lower):
                return SQL_SKELETONS["DATE_AGGREGATION"].format(table=table_name)

        # ── 8. COMPARISON_VS_AVG ──────────────────────────────
        avg_patterns = [
            r'\b(?:higher|greater|more|above|exceed|worse)\b.*\b(?:than|compared)?\b.*\b(?:average|usual|normal)',
            r'\b(?:lower|less|below|under)\b.*\b(?:than|compared)?\b.*\b(?:average|usual|normal)',
            r'\babove average\b', r'\bbelow average\b',
            r'\bunusually\b',
        ]
        for pat in avg_patterns:
            if re.search(pat, q_lower):
                return SQL_SKELETONS["COMPARISON_VS_AVG"].format(table=table_name)
        
        if "COMPARISON" in intent_types:
            return SQL_SKELETONS["COMPARISON_VS_AVG"].format(table=table_name)

        if "RANKING" in intent_types:
            return SQL_SKELETONS["RANKING"].format(table=table_name)

        if "AGGREGATION" in intent_types:
            return SQL_SKELETONS["AGGREGATION"].format(table=table_name)

        if "TEMPORAL" in intent_types:
            return SQL_SKELETONS["TEMPORAL"].format(table=table_name)

        return f"(use simple SELECT ... FROM {table_name} WHERE ... pattern)"

    def _extract_sql(self, raw: str) -> str:
        """Extract clean SQL from LLM output."""
        raw = raw.strip()

        # Remove markdown code fences
        if "```" in raw:
            match = re.search(r"```(?:sql)?\s*\n?(.*?)```", raw, re.DOTALL | re.IGNORECASE)
            if match:
                raw = match.group(1).strip()

        # Remove leading explanation text before SELECT or WITH
        select_match = re.search(r'((?:--[^\n]*\n)*\s*(?:WITH|SELECT)\s+.+)', raw, re.DOTALL | re.IGNORECASE)
        if select_match:
            raw = select_match.group(1).strip()

        # If the prompt ended with "SELECT", prepend it
        if not re.match(r'^\s*(WITH|SELECT)\b', raw, re.IGNORECASE):
            raw = "SELECT " + raw

        # Remove trailing semicolons
        raw = raw.rstrip(";").strip()

        # Fix common dialect issues
        raw = self._fix_dialect(raw)

        return raw

    def _fix_dialect(self, sql: str) -> str:
        """Auto-fix PostgreSQL/MySQL syntax to SQLite."""
        # now() → DATE('now')
        sql = re.sub(r"\bnow\(\)", "DATE('now')", sql, flags=re.IGNORECASE)

        # CURRENT_DATE → DATE('now')
        sql = re.sub(r"\bCURRENT_DATE\b", "DATE('now')", sql, flags=re.IGNORECASE)

        # CURRENT_TIMESTAMP - interval '7 days' → DATE('now', '-7 days')
        sql = re.sub(
            r"(?:CURRENT_TIMESTAMP|DATE\('now'\))\s*-\s*interval\s*'(\d+)\s*days?'",
            r"DATE('now', '-\1 days')", sql, flags=re.IGNORECASE
        )

        # Remaining interval fragments
        sql = re.sub(
            r"DATE\('now'\)\s*-\s*interval\s*'(\d+)\s*days?'",
            r"DATE('now', '-\1 days')", sql, flags=re.IGNORECASE
        )

        # MySQL DATE_ADD(col, INTERVAL N DAY) → DATE(col, '+N days')  [Q5 fix]
        sql = re.sub(
            r"DATE_ADD\s*\(\s*([\w\.]+)\s*,\s*INTERVAL\s+(\d+)\s+DAYS?\s*\)",
            r"DATE(\1, '+\2 days')", sql, flags=re.IGNORECASE
        )

        # MySQL DATE_SUB(col, INTERVAL N DAY) → DATE(col, '-N days')
        sql = re.sub(
            r"DATE_SUB\s*\(\s*([\w\.]+)\s*,\s*INTERVAL\s+(\d+)\s+DAYS?\s*\)",
            r"DATE(\1, '-\2 days')", sql, flags=re.IGNORECASE
        )

        # PostgreSQL col + INTERVAL 'N days' → DATE(col, '+N days')
        sql = re.sub(
            r"([\w\.]+)\s*\+\s*INTERVAL\s*'(\d+)\s*days?'",
            r"DATE(\1, '+\2 days')", sql, flags=re.IGNORECASE
        )

        # PostgreSQL EXTRACT(DOW FROM col) → strftime('%w', col)
        sql = re.sub(
            r"EXTRACT\s*\(\s*DOW\s+FROM\s+([\w\.]+)\s*\)",
            r"CAST(strftime('%w', \1) AS INTEGER)", sql, flags=re.IGNORECASE
        )
        # EXTRACT(MONTH FROM col) → strftime('%m', col)
        sql = re.sub(
            r"EXTRACT\s*\(\s*MONTH\s+FROM\s+([\w\.]+)\s*\)",
            r"CAST(strftime('%m', \1) AS INTEGER)", sql, flags=re.IGNORECASE
        )
        # EXTRACT(YEAR FROM col) → strftime('%Y', col)
        sql = re.sub(
            r"EXTRACT\s*\(\s*YEAR\s+FROM\s+([\w\.]+)\s*\)",
            r"CAST(strftime('%Y', \1) AS INTEGER)", sql, flags=re.IGNORECASE
        )

        # ILIKE → LIKE
        sql = re.sub(r"\bILIKE\b", "LIKE", sql, flags=re.IGNORECASE)

        # ::type → CAST
        sql = re.sub(r"(\w+)::([\w]+)", r"CAST(\1 AS \2)", sql)

        # LIMIT ALL → remove
        sql = re.sub(r"\bLIMIT\s+ALL\b", "", sql, flags=re.IGNORECASE)

        # WITH ROLLUP → remove (MySQL-only, Q24 fix)
        sql = re.sub(r"\s+WITH\s+ROLLUP\b", "", sql, flags=re.IGNORECASE)

        # col + INTERVAL N DAY (without quotes around N) → DATE(col, '+N days')  [Q25 fix]
        sql = re.sub(
            r"(DATE\([^)]+\)|[\w\.]+)\s*\+\s*INTERVAL\s+(\d+)\s+DAYS?\b",
            r"DATE(\1, '+\2 days')", sql, flags=re.IGNORECASE
        )
        # col - INTERVAL N DAY (without quotes)
        sql = re.sub(
            r"(DATE\([^)]+\)|[\w\.]+)\s*-\s*INTERVAL\s+(\d+)\s+DAYS?\b",
            r"DATE(\1, '-\2 days')", sql, flags=re.IGNORECASE
        )

        return sql.strip()

    # ── DETERMINISTIC POST-PROCESSING SCRUBBER ─────────────────
    def _post_process_sql(self, sql: str, original_query: str) -> str:
        """
        Python-enforced guardrails applied AFTER the LLM generates SQL.
        These fix known failure patterns that small LLMs (8B) cannot reliably avoid.
        
        Reference: Same approach as the medical NL2SQL production scrubber.
        The LLM provides the structure; Python enforces correctness.
        """
        q_lower = original_query.lower()

        # ── FIX 1: Hallucinated table names ──────────────────────
        # The LLM sometimes invents table names like "Geography", "Geo", "states"
        # The ONLY valid tables: prediction, location_points, geo_states, geo_districts, geo_tehsils
        sql = re.sub(r'\bGeography\b', 'geo_states', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bGeoStates\b', 'geo_states', sql)  # Q27: "GeoStates" hallucination
        sql = re.sub(r'\bGeo_States\b', 'geo_states', sql)  # Q33: "Geo_States" case
        sql = re.sub(r'\bGeo\b(?!_)', 'geo_states', sql)  # "Geo" alone, not "geo_districts"
        sql = re.sub(r'(?<![\w\.])\bPrecipitation\b(?!\s*[=<>!])', 'prediction', sql)  # Q27: table "Precipitation" hallucination
        sql = re.sub(r'\bgeo_lineaments\b', 'prediction', sql, flags=re.IGNORECASE)  # Q34: hallucinated table
        sql = re.sub(r'\bstates\b(?!\.)(?!_)', 'geo_states', sql)  # bare "states" not "states."
        sql = re.sub(r'\bdistricts\b(?!\.)(?!_)', 'geo_districts', sql)
        sql = re.sub(r'\btehsils\b(?!\.)(?!_)', 'geo_tehsils', sql)
        sql = re.sub(r'\bPrediction\b', 'prediction', sql)  # case-sensitive fix
        sql = re.sub(r'\bMeteorological\b', 'prediction', sql, flags=re.IGNORECASE)  # Q112: Hallucinated table
        sql = re.sub(r'\bmain_table\b', 'prediction', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bDerived\b', 'prediction', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bterrain\b', 'prediction', sql, flags=re.IGNORECASE)
        logger.debug(f"Post-process [table names]: {sql[:80]}")

        # ── FIX 2: Wrong probability thresholds ──────────────────
        # Dashboard ground truth: LOW ≤0.55, MODERATE 0.55-0.80, HIGH ≥0.80
        # The LLM commonly uses 0.5, 0.7, 0.75 — all wrong.
        
        if any(kw in q_lower for kw in ['high risk', 'high-risk', 'dangerous', 'unsafe', 'critical']):
            # "high risk" means >= 0.80, NOT > 0.5 or > 0.7 or > 0.75
            sql = re.sub(
                r'landslide_probability\s*>\s*0\.[0-7]\d*(?!\d)',
                'landslide_probability >= 0.80', sql
            )
            sql = re.sub(
                r'landslide_probability\s*>=\s*0\.[0-7]\d*(?!\d)',
                'landslide_probability >= 0.80', sql
            )
        elif any(kw in q_lower for kw in ['moderate', 'medium risk', 'mid-level']):
            # Moderate = > 0.55 AND < 0.80
            sql = re.sub(
                r'landslide_probability\s*>\s*0\.5(?:\d*)(?!\d)',
                'landslide_probability > 0.55', sql
            )
        elif any(kw in q_lower for kw in ['elevated', 'risky', 'at risk']):
            # Elevated = above low = > 0.55
            sql = re.sub(
                r'landslide_probability\s*>\s*0\.5(?!\d)',
                'landslide_probability > 0.55', sql
            )

        # ── FIX 2b: "low" probability threshold ──────────────────
        # Q35: LLM writes "landslide_probability < 1" for "low" — meaningless.
        # LOW risk = <= 0.55. Fix any threshold >= 0.9 that clearly means "low".
        if any(kw in q_lower for kw in ['low risk', 'low probability', 'probability was low',
                                         'probability low', 'was low']):
            sql = re.sub(
                r'landslide_probability\s*<\s*[1-9](?:\.0*)?(?!\d)',
                'landslide_probability <= 0.55', sql
            )
            sql = re.sub(
                r'landslide_probability\s*<=\s*[1-9](?:\.0*)?(?!\d)',
                'landslide_probability <= 0.55', sql
            )

        # ── FIX 3: Wrong year hallucination ──────────────────────
        # If the question mentions "December" without year, or mentions "2025",
        # but the LLM generates 2022, 2023, 2024 → correct to 2025.
        # The prediction dataset is December 2025.
        if 'december' in q_lower or 'christmas' in q_lower or '2025' in q_lower:
            sql = re.sub(r"'(202[0-4])-(12-\d{2})'", r"'2025-\2'", sql)
            sql = re.sub(r"'(2022)-(12-\d{2})'", r"'2025-\2'", sql)  # explicit 2022 fix

        # ── FIX 4: "North Sikkim" → Mangan district ──────────────
        # North Sikkim is colloquially the Mangan district.
        if 'north sikkim' in q_lower:
            # If LLM filtered by state 'sikkim', replace with district 'mangan'
            if "gs.key = 'sikkim'" in sql.lower() and 'geo_districts' not in sql.lower():
                sql = sql.replace("geo_states gs ON p.state_id = gs.id", 
                                  "geo_districts gd ON p.district_id = gd.id")
                sql = re.sub(r"gs\.key\s*=\s*'sikkim'", "gd.key = 'mangan'", sql, flags=re.IGNORECASE)

        # ── FIX 5: Missing high-risk filter for "high prediction" ──
        # "high landslide prediction" should filter prediction=1 AND landslide_probability >= 0.80
        if ('high' in q_lower and 'prediction' in q_lower) and 'landslide_probability' not in sql.lower():
            if 'WHERE' in sql.upper():
                sql = re.sub(
                    r'(WHERE\s+)',
                    r'\1p.landslide_probability >= 0.80 AND p.prediction = 1 AND ',
                    sql, count=1, flags=re.IGNORECASE
                )

        # ── FIX 6: Bare "location_id" in JOINs when it doesn't exist ──
        # prediction table HAS location_id (FK to location_points).
        # But LLM sometimes invents p.location_id = lp.location_id (wrong direction).
        # Correct: prediction.location_id = location_points.id
        sql = re.sub(
            r'lp\.location_id\s*=\s*p\.location_id',
            'p.location_id = lp.id', sql, flags=re.IGNORECASE
        )

        # ── FIX 7: Double WHERE clause → merge with AND ──────────
        # Q34: LLM sometimes writes "WHERE ... JOIN ... WHERE ..." which is invalid.
        # Merge the second WHERE into AND.
        where_count = len(re.findall(r'\bWHERE\b', sql, re.IGNORECASE))
        if where_count > 1:
            # Replace second and subsequent WHERE with AND
            parts = re.split(r'\bWHERE\b', sql, flags=re.IGNORECASE)
            if len(parts) > 2:
                sql = parts[0] + 'WHERE' + ' AND '.join(parts[1:])

        # ── FIX 8: "very high precipitation" / "very low" thresholds ──
        # Q32: LLM uses arbitrary low values. Domain-specific thresholds:
        if 'very high' in q_lower and 'precipitation' in q_lower:
            # Very high daily precipitation = > 50mm (India Meteorological Dept standard)
            sql = re.sub(
                r'Daily_Precipitation\s*>\s*[0-9](?:\.\d+)?(?!\d)',
                'Daily_Precipitation > 50', sql
            )
        if 'very low' in q_lower and 'soil moisture' in q_lower:
            # Very low surface soil moisture = below average
            sql = re.sub(
                r'Surface_Soil_Moisture\s*<\s*[0-9](?:\.\d+)?(?!\d)',
                'Surface_Soil_Moisture < (SELECT AVG(Surface_Soil_Moisture) FROM prediction)', sql
            )

        # ── FIX 9: Hallucinated column in JOIN (e.g., g.location_id) ──
        # geo_states doesn't have location_id. Fix broken JOIN patterns.
        sql = re.sub(
            r'geo_states\s+\w+\s+ON\s+\w+\.location_id\s*=\s*\w+\.id',
            'geo_states gs ON p.state_id = gs.id', sql, flags=re.IGNORECASE
        )
        sql = re.sub(
            r'geo_states\s+\w+\s+ON\s+\w+\.location_id\s*=\s*\w+\.location_id',
            'geo_states gs ON p.state_id = gs.id', sql, flags=re.IGNORECASE
        )

        # ── FIX 10: State name filtered on wrong table ──────────
        # Q42, Q44, Q55, Q57, Q64: LLM writes gd.key = 'sikkim', gt.key = 'sikkim', or p.key = 'sikkim'
        STATE_NAMES = {'sikkim', 'himachal_pradesh', 'uttarakhand', 'west_bengal',
                       'arunachal_pradesh', 'jammu_and_kashmir', 'meghalaya', 'assam'}
        for state_name in STATE_NAMES:
            pattern = rf"\b(?:gd|gt|p|lp|g|s)\.(?:key|state_id|id|location_id)\s*=\s*'{state_name}'"
            if re.search(pattern, sql, re.IGNORECASE):
                # Rewrite: add geo_states JOIN if missing, change filter to gs.key
                if 'geo_states' not in sql.lower():
                    # Add the geo_states JOIN before WHERE
                    sql = re.sub(
                        r'\b(WHERE)\b',
                        f'JOIN geo_states gs ON p.state_id = gs.id \\1',
                        sql, count=1, flags=re.IGNORECASE
                    )
                sql = re.sub(pattern, f"gs.key = '{state_name}'", sql, flags=re.IGNORECASE)
                logger.debug(f"Post-process [FIX 10]: Rewrote wrong alias.key='{state_name}' to gs.key")

        # ── FIX 11: Prediction columns referenced on location_points ──
        # Q37: LLM writes lp.streampowerindex instead of p.streampowerindex.
        # These columns exist ONLY on the prediction table, NOT location_points.
        PREDICTION_ONLY_COLS = [
            'streampowerindex', 'lineament', 'elevation', 'slope', 'aspect',
            'flowaccumulation', 'plancurvature', 'profilecurvature',
            'topographicwetnessindex', 'drainage_density', 'lithology',
            'geomorphology', 'soiltexture', 'LULC', 'NDVI',
            'Surface_Temperature_T2M', 'Daily_Precipitation', 'Relative_Humidity',
            'Cumulative_Precipitation_3day', 'Cumulative_Precipitation_7day',
            'Surface_Soil_Moisture', 'Root_Zone_Soil_Moisture',
            'Daily_Evapotranspiration', 'seismic_pga', 'seismic_count',
            'Daily_Wind_Speed', 'Mean_Sea_Level_Pressure', 'Total_Cloud_Cover',
            'Max_Gust', 'Mean_Visibility', 'Daily_Snow', 'Lightning_Count',
            'Mean_Boundary_Layer_Height', 'Mean_Fog_Cover', 'Mean_Surface_Pressure',
            'Mean_Wind_Direction', 'Rainfall_Slope_Interaction',
            'landslide_probability', 'prediction', 'prediction_date',
            'Average_Relative_Humidity_3day', 'Average_Relative_Humidity_7day',
            'Average_Evapotranspiration_7day', 'Average_Evapotranspiration_3day',
            'Cumulative_Surface_Soil_Moisture_7day', 'Cumulative_Root_Zone_Soil_Moisture_7day',
            'Cumulative_Surface_Soil_Moisture_3day', 'Cumulative_Root_Zone_Soil_Moisture_3day',
            'Max_Cloud_Cover', 'Random_Cloud_Cover', 'Mean_Radar_Reflectivity',
            'Mean_Surface_Wind_Speed', 'Mean_Cloud_Base_Height',
        ]
        for col in PREDICTION_ONLY_COLS:
            # Fix lp.col → p.col, gt.col → p.col, gs.col → p.col, gd.col → p.col
            for wrong_alias in ['lp', 'gt', 'gs', 'gd', 'g', 's', 'l']:
                pattern = rf'\b{wrong_alias}\.{re.escape(col)}\b'
                if re.search(pattern, sql):
                    sql = re.sub(pattern, f'p.{col}', sql)
                    logger.debug(f"Post-process [FIX 11]: Rewrote {wrong_alias}.{col} to p.{col}")

        # ── FIX 12: "both" keyword with OR → AND ─────────────────
        # Q43: "both temperature AND humidity were high" but LLM writes OR.
        # When the question says "both", any top-level OR connecting the relevant
        # conditions should be AND.
        if 'both' in q_lower:
            # Only fix OR that connects column conditions (not subqueries)
            # Pattern: col1 > val1 OR col2 > val2 → col1 > val1 AND col2 > val2
            sql = re.sub(
                r'(\b(?:p\.)?\w+\s*[><=!]+\s*\d+(?:\.\d+)?)\s+OR\s+(\b(?:p\.)?\w+\s*[><=!]+\s*\d+(?:\.\d+)?)',
                r'\1 AND \2', sql, flags=re.IGNORECASE
            )

        # ── FIX 13: Pressure unit conversion (hPa → Pa) ──────────
        # Q46: Mean_Surface_Pressure and Mean_Sea_Level_Pressure are stored in Pascals.
        # User says "910 hPa" → actual DB value is 91000 Pa.
        # Detect small hPa-scale values (800-1100 range) and convert to Pa.
        def _convert_pressure_hpa_to_pa(match):
            col = match.group(1)
            op = match.group(2)
            val = float(match.group(3))
            if 700 <= val <= 1100:  # hPa range — convert to Pa
                val_pa = int(val * 100)
                logger.debug(f"Post-process [FIX 13]: {col} {op} {val} hPa → {val_pa} Pa")
                return f"{col} {op} {val_pa}"
            return match.group(0)  # Not in hPa range, leave alone

        sql = re.sub(
            r'(Mean_Surface_Pressure|Mean_Sea_Level_Pressure)\s*([<>=!]+)\s*(\d+(?:\.\d+)?)',
            _convert_pressure_hpa_to_pa, sql
        )

        # ── FIX 14: Hallucinated p.key in SELECT ──────────
        # Q53, Q57, Q67: prediction has no key column.
        sql = re.sub(r'\bp\.key\s+AS\s+tehsil\b', 'gt.key AS tehsil', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bp\.key\s+AS\s+district\b', 'gd.key AS district', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bp\.key\s+AS\s+state\b', 'gs.key AS state', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bp\.key\s+AS\s+location\b', 'lp.id AS location', sql, flags=re.IGNORECASE)

        # ── FIX 15: Broken subquery (FROM table AND ...) ──────────
        # Q65, Q71, Q72, Q73, Q74: LLM writes "FROM geo_states AND key = 'sikkim'"
        # Needs to be "FROM geo_states WHERE key = 'sikkim'"
        sql = re.sub(
            r'\b(FROM\s+[a-zA-Z_]+(?:\s+(?:AS\s+)?[a-zA-Z_]+)?)\s+AND\b',
            r'\1 WHERE',
            sql, flags=re.IGNORECASE
        )
        
        # ── FIX 16: String values for categorical columns ──────────
        # Q72: soiltexture = 'category 1' instead of soiltexture = 1
        sql = re.sub(
            r'\b(soiltexture|geomorphology|lithology|LULC)\s*=\s*\'category\s+(\d+)\'',
            r'\1 = \2',
            sql, flags=re.IGNORECASE
        )
        
        # ── FIX 17: Hardcoded state_id = 1 ──────────
        # Q56: LLM assumes state_id = 1 for Sikkim
        sql = re.sub(
            r'\bstate_id\s*=\s*1\b',
            r"state_id = (SELECT id FROM geo_states WHERE key = 'sikkim')",
            sql, flags=re.IGNORECASE
        )

        # ── FIX 18: Hallucinated lat_hash / lon_hash ──────────
        # Q85: LLM invents "lat_hash" and "lon_hash" instead of encrypted_lat / encrypted_lon
        sql = re.sub(r'\blat_hash\b', 'encrypted_lat', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\blon_hash\b', 'encrypted_lon', sql, flags=re.IGNORECASE)

        # ── FIX 19: Unresolved `p.` in self-joins ──────────
        # Q76: LLM uses `prediction p1 JOIN prediction p2` but leaves `p.` in the SELECT clause
        if re.search(r'\bprediction\s+p1\b', sql, re.IGNORECASE) and not re.search(r'\bprediction\s+p\b', sql, re.IGNORECASE):
            sql = re.sub(r'\bp\.', 'p1.', sql)

        # ── FIX 20: Python syntax (**) in SQL ──────────
        # Q85: LLM writes `10**6` instead of `1000000`
        def _replace_power(match):
            base = int(match.group(1))
            exp = int(match.group(2))
            return str(base ** exp)
        sql = re.sub(r'(\d+)\s*\*\*\s*(\d+)', _replace_power, sql)

        # ── FIX 21: Hallucinated LIMIT N ──────────
        # Q94: LLM writes "LIMIT N" instead of a number
        sql = re.sub(r'\bLIMIT\s+N\b', 'LIMIT 1', sql, flags=re.IGNORECASE)

        # ── FIX 22: Unsupported VAR() function in SQLite ──────────
        # Q99: LLM writes VAR(p.Daily_Precipitation)
        # Variance formula: E(X^2) - (E(X))^2
        def _replace_var(match):
            col = match.group(1)
            return f"(AVG({col} * {col}) - AVG({col}) * AVG({col}))"
        sql = re.sub(r'\bVAR\s*\(\s*([\w\.]+)\s*\)', _replace_var, sql, flags=re.IGNORECASE)

        # ── FIX 23: Wrong JOIN column for geo_states ──────────
        # Q109: LLM writes ON p.state_id = g.state_id
        sql = re.sub(r'ON\s+([a-zA-Z_]+\.)?state_id\s*=\s*([a-zA-Z_]+)\.state_id', r'ON \1state_id = \2.id', sql, flags=re.IGNORECASE)

        # ── FIX 24: Hallucinated columns on geo_states ──────────
        # Q11: LLM thinks geo_states has district_id, location_id, lat_hash
        sql = re.sub(r'geo_states\s+([a-zA-Z_]+)\s+ON\s+([a-zA-Z_]+\.)?district_id\s*=\s*\1\.district_id', r'geo_districts \1 ON \2district_id = \1.id', sql, flags=re.IGNORECASE)

        # ── FIX 25: Wrong JOIN column for geo_states (id = id) ──────────
        # Q17: LLM writes ON p.id = g.id for geo_states
        sql = re.sub(r'geo_states\s+([a-zA-Z_]+)\s+ON\s+p\.id\s*=\s*\1\.id', r'geo_states \1 ON p.state_id = \1.id', sql, flags=re.IGNORECASE)

        # ── FIX 26: Unresolved table aliases (sm, t) ──────────
        # Q30: LLM writes sm.Cumulative_Root_Zone_Soil_Moisture_7day and t.slope
        sql = re.sub(r'\bsm\.', 'p.', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bt\.', 'p.', sql, flags=re.IGNORECASE)

        # ── FIX 27: Column names used as tables in JOINs ──────────
        # Q33: LLM writes JOIN root_zone_soil_moisture rzs
        sql = re.sub(r'\bJOIN\s+root_zone_soil_moisture\s+([a-zA-Z_]+)\s+ON\b', r'JOIN prediction \1 ON', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bJOIN\s+surface_soil_moisture\s+([a-zA-Z_]+)\s+ON\b', r'JOIN prediction \1 ON', sql, flags=re.IGNORECASE)

        # ── FIX 28: Hallucinated latitude/longitude columns ──────────
        # Q39: LLM writes lp.latitude, lp.longitude
        sql = re.sub(r'\blatitude\b', 'encrypted_lat', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\blongitude\b', 'encrypted_lon', sql, flags=re.IGNORECASE)

        logger.debug(f"Post-process [final]: {sql[:120]}")
        return sql.strip()

