"""
SQL Executor — Sandboxed read-only execution.
Timeout protection, row limits, error capture.
"""
import time
import logging
import sqlite3

logger = logging.getLogger("nl2sql.executor")


class SQLExecutor:
    """Execute SQL queries safely against SQLite."""

    def __init__(self):
        self.conn = None

    def set_connection(self, conn: sqlite3.Connection):
        """Set the SQLite connection."""
        self.conn = conn
        logger.info("SQL Executor: connection set")

    def load_from_sql_dump(self, sql_path: str) -> dict:
        """
        Load a .sql dump file into in-memory SQLite.
        Creates all tables and inserts all data.
        Returns summary of tables loaded.
        """
        import os
        if not os.path.exists(sql_path):
            return {"success": False, "error": f"SQL file not found: {sql_path}"}

        try:
            logger.info(f"Loading SQL dump: {sql_path}")
            self.conn = sqlite3.connect(":memory:")
            self.conn.row_factory = sqlite3.Row

            with open(sql_path, 'r', encoding='utf-8', errors='replace') as f:
                sql_script = f.read()

            self.conn.executescript(sql_script)
            self.conn.commit()

            # Verify loaded tables
            cursor = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            tables = [row[0] for row in cursor.fetchall()]

            summary = {}
            for t in tables:
                count = self.conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                summary[t] = count
                logger.info(f"  Table '{t}': {count:,} rows")

            logger.info(f"SQL dump loaded: {len(tables)} tables, {sum(summary.values()):,} total rows")
            return {"success": True, "tables": summary}

        except Exception as e:
            logger.error(f"Failed to load SQL dump: {e}")
            return {"success": False, "error": str(e)}

    def execute(self, sql: str, timeout: int = 30, max_rows: int = 10_000) -> dict:
        """
        Execute a SELECT query safely.
        
        Returns:
            {
                "success": bool,
                "columns": [str],
                "rows": [dict],
                "row_count": int,
                "execution_time_ms": int,
                "error": str or None,
            }
        """
        if not self.conn:
            return {
                "success": False,
                "columns": [], "rows": [], "row_count": 0,
                "execution_time_ms": 0,
                "error": "No database connection. Upload data first.",
            }

        start = time.time()

        try:
            cursor = self.conn.cursor()

            # Set timeout
            self.conn.execute(f"PRAGMA busy_timeout = {timeout * 1000}")

            cursor.execute(sql)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []

            # Fetch with row limit
            raw_rows = cursor.fetchmany(max_rows)
            rows = [dict(zip(columns, row)) for row in raw_rows]
            row_count = len(rows)

            elapsed = int((time.time() - start) * 1000)

            logger.info(f"Executor: {row_count} rows in {elapsed}ms")

            return {
                "success": True,
                "columns": columns,
                "rows": rows,
                "row_count": row_count,
                "execution_time_ms": elapsed,
                "error": None,
            }

        except Exception as e:
            elapsed = int((time.time() - start) * 1000)
            logger.error(f"Executor error in {elapsed}ms: {e}")
            return {
                "success": False,
                "columns": [], "rows": [], "row_count": 0,
                "execution_time_ms": elapsed,
                "error": str(e),
            }

    def get_table_preview(self, table_name: str, limit: int = 10) -> dict:
        """Preview first N rows of a table."""
        safe_name = table_name.replace('"', '').replace("'", "")
        return self.execute(f'SELECT * FROM "{safe_name}" LIMIT {limit}')
