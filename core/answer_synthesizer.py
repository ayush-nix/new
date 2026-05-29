"""
Agent 5: Answer Synthesizer — Production-grade NL response engine.

DESIGN PHILOSOPHY:
  Every answer must be understandable by a non-technical decision-maker.
  - Replace IDs with names (district_id=30 → "Namchi")
  - Format probabilities as percentages (0.61 → "61%")
  - Capitalize place names (gangtok → "Gangtok")
  - Summarize large result sets, don't dump raw rows
  - Use LLM to generate well-formed natural language
"""
import re
import logging
from config import Config
from models.llm_manager import llm_manager

logger = logging.getLogger("nl2sql.agent5_synthesizer")


class AnswerSynthesizer:
    """Convert SQL results into clear, human-readable natural language answers."""

    SYNTHESIS_PROMPT = """You are a senior disaster management analyst presenting findings to
a non-technical army officer. Your job: convert raw database results into a clear,
actionable natural language report.

QUESTION: {question}
SQL USED: {sql}
DATA ({row_count} rows):
{formatted_results}

FORMATTING RULES — follow these STRICTLY:
1. Write in clear, simple English. No jargon. A school student should understand it.
2. NEVER show raw column names like "district_id", "tehsil_id", "prediction", "landslide_probability".
   Instead say: "district", "tehsil/sub-district", "landslide predicted (Yes/No)", "risk probability".
3. Convert probability values to percentages: 0.61 → "61%", 0.89 → "89%".
4. The "prediction" column: 1 = "Landslide Predicted (Yes)", 0 = "No Landslide (Safe)".
5. Capitalize all place names: "gangtok" → "Gangtok", "ravangla" → "Ravangla".
6. If the data contains "key" columns (like district key, tehsil key), treat them as place NAMES.
   Underscore-separated keys: "himachal_pradesh" → "Himachal Pradesh".
7. For large results (>5 rows): Summarize the key findings. Highlight the top/bottom entries.
   Do NOT list every single row.
8. For single values (COUNT, AVG, etc.): State the result clearly in one sentence.
9. For grouped data: Present as a clean numbered list or paragraph.
10. Include ACTIONABLE INSIGHT when possible: "Areas X and Y need immediate attention."
11. Keep it concise: 2-5 sentences max.
12. If data shows IDs (numbers) for districts/states/tehsils without names, say 
    "District #30" etc. but note the data uses internal IDs.

RESPONSE (natural language only, no SQL, no column names, no markdown formatting):"""

    async def synthesize(self, question: str, sql: str,
                         results: dict, use_llm: bool = True) -> str:
        """Generate a natural language answer from SQL results."""
        if not results.get("success"):
            error = results.get("error", "Unknown error")
            if "no such column" in str(error).lower():
                return ("I couldn't process that query due to a column mismatch. "
                        "Could you rephrase your question?")
            return (f"The query encountered an error. Please try rephrasing your question "
                    f"in a different way.")

        rows = results.get("rows", [])
        columns = results.get("columns", [])
        row_count = results.get("row_count", 0)

        if row_count == 0:
            return self._empty_result_answer(question)

        # ── Always use LLM for production-grade responses ──────
        if use_llm:
            formatted = self._format_results_smart(columns, rows, max_rows=20)
            try:
                answer = await llm_manager.generate(
                    prompt=self.SYNTHESIS_PROMPT.format(
                        question=question, sql=sql,
                        row_count=row_count, formatted_results=formatted,
                    ),
                    temperature=0.15,
                    num_ctx=4096,
                )
                cleaned = self._clean_llm_response(answer)
                if cleaned and len(cleaned) > 10:
                    return cleaned
            except Exception as e:
                logger.error(f"LLM synthesis failed, using template fallback: {e}")

        # ── Fallback: Smart template (if LLM fails) ───────────
        return self._smart_answer(question, columns, rows, row_count)

    def _empty_result_answer(self, question: str) -> str:
        """Produce a user-friendly response when no records match."""
        q_lower = question.lower()
        if any(w in q_lower for w in ["gangtok", "namchi", "mangan", "pakyong", "gyalshing", "soreng"]):
            place = next((w for w in ["Gangtok", "Namchi", "Mangan", "Pakyong", "Gyalshing", "Soreng"]
                         if w.lower() in q_lower), "the specified area")
            return (f"No landslide prediction records were found for {place} "
                    f"matching your criteria. This could mean the area has no predictions "
                    f"for the specified date/conditions, or the filters are too restrictive.")
        return ("No records were found matching your query. "
                "Try broadening your search criteria or checking the date range.")

    def _clean_llm_response(self, text: str) -> str:
        """Clean up LLM output — remove any leaked SQL/code/formatting."""
        if not text:
            return ""
        text = text.strip()
        # Remove markdown code blocks
        text = re.sub(r'```[\s\S]*?```', '', text)
        # Remove SQL fragments
        text = re.sub(r'SELECT\s+.*?FROM', '', text, flags=re.IGNORECASE)
        # Remove "Answer:" prefix if present
        text = re.sub(r'^(Answer|Response|Result|Output)\s*:\s*', '', text, flags=re.IGNORECASE)
        # Clean up extra whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _smart_answer(self, question: str, columns: list, rows: list,
                      row_count: int) -> str:
        """
        Template-based fallback — used when LLM is unavailable.
        Produces human-readable answers with proper formatting.
        """
        q_lower = question.lower()

        # ── Single aggregate value (COUNT, AVG, SUM, MAX, MIN) ──
        if row_count == 1 and len(columns) == 1:
            val = rows[0].get(columns[0], "N/A")
            col_label = self._humanize_column(columns[0])
            val_display = self._format_value(columns[0], val)
            return f"The {col_label} is {val_display}."

        # ── Single row, multiple columns ────────────────────────
        if row_count == 1:
            parts = []
            for col in columns[:8]:
                val = rows[0].get(col, "N/A")
                label = self._humanize_column(col)
                val_display = self._format_value(col, val)
                parts.append(f"{label}: {val_display}")
            return "Here's what I found:\n" + "\n".join(f"  • {p}" for p in parts)

        # ── Small grouped results (≤10 rows) ───────────────────
        if row_count <= 10:
            lines = []
            for row in rows:
                parts = []
                for col in columns:
                    val = row.get(col, "N/A")
                    label = self._humanize_column(col)
                    val_display = self._format_value(col, val)
                    parts.append(f"{label}: {val_display}")
                lines.append(" | ".join(parts))
            return (f"Found {row_count} results:\n"
                    + "\n".join(f"  {i}. {l}" for i, l in enumerate(lines, 1)))

        # ── Large result sets (>10 rows) ────────────────────────
        # Show summary + top entries
        summary = f"Found {row_count} matching records."
        # Try to find the most relevant column to highlight
        prob_col = next((c for c in columns if "probability" in c.lower()), None)
        if prob_col and rows:
            sorted_rows = sorted(rows, key=lambda r: float(r.get(prob_col, 0) or 0), reverse=True)
            top3 = sorted_rows[:3]
            name_col = next((c for c in columns if c in ("key", "tehsil", "district", "state",
                                                          "tehsil_name", "district_name")), None)
            if name_col:
                highlights = []
                for r in top3:
                    name = self._format_place_name(str(r.get(name_col, "Unknown")))
                    prob = self._format_value(prob_col, r.get(prob_col))
                    highlights.append(f"{name} ({prob})")
                summary += f"\n\nHighest risk areas: {', '.join(highlights)}."
            else:
                top_val = self._format_value(prob_col, top3[0].get(prob_col))
                summary += f"\n\nHighest probability recorded: {top_val}."
        return summary

    def _humanize_column(self, col: str) -> str:
        """Convert column names to human-readable labels."""
        COLUMN_LABELS = {
            "landslide_probability": "landslide risk probability",
            "prediction": "landslide prediction",
            "prediction_date": "prediction date",
            "district_id": "district",
            "state_id": "state",
            "tehsil_id": "tehsil/sub-district",
            "location_id": "location",
            "elevation": "elevation (meters)",
            "slope": "slope",
            "aspect": "aspect",
            "flowaccumulation": "flow accumulation",
            "plancurvature": "plan curvature",
            "profilecurvature": "profile curvature",
            "streampowerindex": "stream power index",
            "key": "name",
            "cnt": "count",
            "count": "count",
            "avg_prob": "average probability",
            "max_prob": "maximum probability",
            "min_prob": "minimum probability",
            "total": "total",
            "district_name": "district",
            "tehsil_name": "tehsil",
            "state_name": "state",
        }
        if col.lower() in COLUMN_LABELS:
            return COLUMN_LABELS[col.lower()]
        return col.replace("_", " ").title()

    def _format_value(self, col: str, val) -> str:
        """Format a value based on its column type for human readability."""
        if val is None or val == "N/A":
            return "N/A"

        col_lower = col.lower()

        # Probabilities → percentages with risk label
        if "probability" in col_lower or "prob" in col_lower:
            try:
                pct = float(val) * 100
                # Risk labels matching dashboard thresholds
                if float(val) >= 0.80:
                    label = "HIGH Risk"
                elif float(val) > 0.55:
                    label = "MODERATE Risk"
                else:
                    label = "LOW Risk"
                return f"{pct:.1f}% ({label})"
            except (TypeError, ValueError):
                return str(val)

        # Prediction binary → Yes/No
        if col_lower == "prediction":
            try:
                return "Yes (Landslide Likely)" if int(val) == 1 else "No (Safe)"
            except (TypeError, ValueError):
                return str(val)

        # Place name keys → capitalized
        if col_lower in ("key", "district_name", "tehsil_name", "state_name",
                          "district", "tehsil", "state"):
            return self._format_place_name(str(val))

        # ID columns → just show the number
        if col_lower.endswith("_id"):
            return f"#{val}"

        # Float rounding
        try:
            fval = float(val)
            if fval != int(fval):
                return f"{fval:.3f}"
        except (TypeError, ValueError):
            pass

        return str(val)

    def _format_place_name(self, name: str) -> str:
        """Convert snake_case keys to properly capitalized names."""
        if not name:
            return "Unknown"
        return name.replace("_", " ").title()

    def _format_results_smart(self, columns: list, rows: list, max_rows: int = 20) -> str:
        """Format results as a readable table for the LLM prompt, with human-friendly values."""
        if not rows:
            return "(empty result set)"

        display = rows[:max_rows]

        # Build header with human-readable column names
        header_labels = [self._humanize_column(c) for c in columns]
        lines = [" | ".join(header_labels)]
        lines.append("-" * len(lines[0]))

        for row in display:
            values = []
            for col in columns:
                raw = row.get(col, "")
                formatted = self._format_value(col, raw)
                # Truncate very long values
                if len(formatted) > 25:
                    formatted = formatted[:22] + "..."
                values.append(formatted)
            lines.append(" | ".join(values))

        if len(rows) > max_rows:
            lines.append(f"... and {len(rows) - max_rows} more rows (showing top {max_rows})")

        return "\n".join(lines)
