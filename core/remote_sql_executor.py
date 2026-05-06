"""
Remote SQL Executor — forwards validated SQL to an external database API.
"""
import time
import httpx
import logging
from config import Config

logger = logging.getLogger("nl2sql.remote_executor")


class RemoteSQLExecutor:
    """Execute SQL queries against the remote API."""

    def __init__(self):
        self.api_url = Config.REMOTE_DB_API_URL

    def execute(self, sql: str, timeout: int = 30) -> dict:
        """
        Execute a SELECT query via POST to the Remote API.
        Expected payload: {"sql": "..."}
        """
        start = time.time()
        
        try:
            logger.info(f"Executing remotely on API: {self.api_url}")
            # Make the HTTP POST
            response = httpx.post(
                self.api_url,
                json={"sql": sql},
                timeout=float(timeout)
            )
            response.raise_for_status()
            
            # API JSON response parsing
            data = response.json()
            
            # Map standard response or raw list to local format
            rows = data.get("rows", [])
            if not rows and isinstance(data, list):
                rows = data
            elif not rows and "data" in data:
                rows = data["data"]
                
            columns = data.get("columns", [])
            if not columns and rows:
                columns = list(rows[0].keys())
                
            row_count = len(rows)
            elapsed = int((time.time() - start) * 1000)
            
            logger.info(f"Remote Executor: {row_count} rows in {elapsed}ms")
            
            return {
                "success": True,
                "columns": columns,
                "rows": rows,
                "row_count": row_count,
                "execution_time_ms": elapsed,
                "error": None
            }
            
        except httpx.HTTPStatusError as e:
            elapsed = int((time.time() - start) * 1000)
            error_msg = f"API Error HTTP {e.response.status_code}: {e.response.text}"
            logger.error(error_msg)
            return {
                "success": False, "columns": [], "rows": [], "row_count": 0,
                "execution_time_ms": elapsed, "error": error_msg
            }
        except Exception as e:
            elapsed = int((time.time() - start) * 1000)
            logger.error(f"Remote API connection failed: {e}")
            return {
                "success": False, "columns": [], "rows": [], "row_count": 0,
                "execution_time_ms": elapsed, "error": f"Failed to connect to Remote DB API: {e}"
            }

    def get_table_preview(self, table_name: str, limit: int = 10) -> dict:
        """Passthrough for compatibility with schema tools if needed."""
        # Not strictly necessary for remote, as schema is predefined.
        return self.execute(f"SELECT * FROM {table_name} LIMIT {limit}")
