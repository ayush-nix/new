"""
Schema Introspector — Loads CSV data into SQLite.
Builds column metadata from data + JSON catalog.
"""
import csv
import io
import json
import os
import sqlite3
import logging
from dataclasses import dataclass, field

logger = logging.getLogger("nl2sql.introspector")


@dataclass
class ColumnInfo:
    name: str
    dtype: str = "TEXT"
    is_pk: bool = False
    fk_ref: str = ""
    sample_values: list = field(default_factory=list)


@dataclass
class SchemaMetadata:
    tables: list = field(default_factory=list)
    columns: dict = field(default_factory=dict)  # table -> [ColumnInfo]
    row_counts: dict = field(default_factory=dict)
    relationships: list = field(default_factory=list)
    column_profiles: dict = field(default_factory=dict)  # col_name -> {min, max, mean, samples}
    db_connection: sqlite3.Connection = None


class SchemaIntrospector:
    """Load CSVs into in-memory SQLite and introspect schema."""

    def __init__(self):
        self.metadata = SchemaMetadata()

    def load_from_csvs(self, csv_files: dict[str, bytes]) -> SchemaMetadata:
        """
        Load CSV files into SQLite.
        
        Args:
            csv_files: dict of {filename: bytes_content}
        Returns:
            SchemaMetadata
        """
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        tables = []
        columns = {}
        row_counts = {}

        for filename, content in csv_files.items():
            table_name = os.path.splitext(filename.split("/")[-1])[0]
            table_name = table_name.replace("-", "_").replace(" ", "_").lower()

            try:
                text = content.decode("utf-8", errors="replace")
                reader = csv.DictReader(io.StringIO(text))
                field_names = reader.fieldnames or []

                if not field_names:
                    logger.warning(f"No columns in {filename}")
                    continue

                # Read all rows
                rows = list(reader)
                if not rows:
                    logger.warning(f"No data rows in {filename}")
                    continue

                # Infer types from data
                col_types = {}
                for col in field_names:
                    col_types[col] = self._infer_type(col, rows)

                # Create table
                col_defs = []
                for col in field_names:
                    safe_col = col.replace(" ", "_").replace("-", "_")
                    col_defs.append(f'"{safe_col}" {col_types[col]}')

                create_sql = f'CREATE TABLE "{table_name}" ({", ".join(col_defs)})'
                conn.execute(create_sql)

                # Insert rows
                placeholders = ", ".join(["?"] * len(field_names))
                safe_cols = [c.replace(" ", "_").replace("-", "_") for c in field_names]
                insert_sql = f'INSERT INTO "{table_name}" ({", ".join(f"{c}" for c in safe_cols)}) VALUES ({placeholders})'

                for row in rows:
                    values = [row.get(col) for col in field_names]
                    conn.execute(insert_sql, values)

                conn.commit()

                # Build metadata
                tables.append(table_name)
                row_counts[table_name] = len(rows)

                col_infos = []
                for col in field_names:
                    safe_col = col.replace(" ", "_").replace("-", "_")
                    samples = list(set(
                        str(row.get(col, ""))[:50]
                        for row in rows[:20]
                        if row.get(col)
                    ))[:5]
                    col_infos.append(ColumnInfo(
                        name=safe_col,
                        dtype=col_types[col],
                        is_pk=(safe_col.lower() == "id"),
                        sample_values=samples,
                    ))

                columns[table_name] = col_infos
                logger.info(f"Loaded table '{table_name}': {len(rows)} rows, {len(field_names)} columns")

            except Exception as e:
                logger.error(f"Error loading {filename}: {e}")
                continue

        # Compute column profiles from live data
        col_profiles = {}
        for table in tables:
            col_profiles.update(self._compute_column_profiles(conn, table, columns.get(table, [])))

        self.metadata = SchemaMetadata(
            tables=tables,
            columns=columns,
            row_counts=row_counts,
            column_profiles=col_profiles,
            db_connection=conn,
        )

        return self.metadata

    def load_from_connection(self, conn: sqlite3.Connection) -> SchemaMetadata:
        """
        Introspect schema from an existing SQLite connection.
        Used when loading from a pre-built .db or .sql dump.
        """
        tables = []
        columns = {}
        row_counts = {}
        relationships = []

        # Get all tables
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        table_names = [row[0] for row in cursor.fetchall()]

        for table in table_names:
            tables.append(table)
            
            # Row count
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            row_counts[table] = row_count

            # Foreign Keys
            fk_cursor = conn.execute(f'PRAGMA foreign_key_list("{table}")')
            fk_mapping = {}
            for row in fk_cursor.fetchall():
                # PRAGMA returns: id, seq, table, from, to, on_update, on_delete, match
                from_col = row[3]
                to_table = row[2]
                to_col = row[4]
                fk_mapping[from_col] = f"{to_table}.{to_col}"
                relationships.append({
                    "from_table": table,
                    "from_column": from_col,
                    "to_table": to_table,
                    "to_column": to_col
                })

            # Columns
            col_infos = []
            info_cursor = conn.execute(f'PRAGMA table_info("{table}")')
            for row in info_cursor.fetchall():
                # PRAGMA returns: cid, name, type, notnull, dflt_value, pk
                col_name = row[1]
                col_type = row[2] or "TEXT"
                is_pk = bool(row[5])
                
                # Sample values
                samples_cursor = conn.execute(f'SELECT "{col_name}" FROM "{table}" WHERE "{col_name}" IS NOT NULL LIMIT 5')
                samples = [str(s[0])[:50] for s in samples_cursor.fetchall()]
                
                col_infos.append(ColumnInfo(
                    name=col_name,
                    dtype=col_type,
                    is_pk=is_pk,
                    fk_ref=fk_mapping.get(col_name, ""),
                    sample_values=samples
                ))
            
            columns[table] = col_infos
            logger.info(f"Introspected table '{table}': {row_count} rows, {len(col_infos)} columns")

        # Compute column profiles from live data
        col_profiles = {}
        for table in tables:
            col_profiles.update(self._compute_column_profiles(conn, table, columns.get(table, [])))

        self.metadata = SchemaMetadata(
            tables=tables,
            columns=columns,
            row_counts=row_counts,
            relationships=relationships,
            column_profiles=col_profiles,
            db_connection=conn,
        )

        return self.metadata

    def _infer_type(self, col_name: str, rows: list[dict]) -> str:
        """Infer SQLite type from column data."""
        samples = [row.get(col_name) for row in rows[:100] if row.get(col_name)]
        if not samples:
            return "TEXT"

        int_count = 0
        float_count = 0

        for val in samples:
            val_str = str(val).strip()
            try:
                int(val_str)
                int_count += 1
                continue
            except ValueError:
                pass
            try:
                float(val_str)
                float_count += 1
            except ValueError:
                pass

        total_valid = len(samples)
        if int_count > total_valid * 0.8:
            return "INTEGER"
        if (int_count + float_count) > total_valid * 0.8:
            return "REAL"
        return "TEXT"

    def _compute_column_profiles(self, conn: sqlite3.Connection, table: str,
                                   col_infos: list) -> dict:
        """Compute min/max/mean/top_values for each column from live SQLite data."""
        profiles = {}
        for ci in col_infos:
            name = ci.name
            try:
                if ci.dtype in ('REAL', 'INTEGER'):
                    row = conn.execute(
                        f'SELECT MIN("{name}") as mn, MAX("{name}") as mx, '
                        f'ROUND(AVG(CAST("{name}" AS REAL)),4) as av FROM "{table}" '
                        f'WHERE "{name}" IS NOT NULL'
                    ).fetchone()
                    samples_raw = conn.execute(
                        f'SELECT DISTINCT "{name}" FROM "{table}" WHERE "{name}" IS NOT NULL '
                        f'ORDER BY RANDOM() LIMIT 5'
                    ).fetchall()
                    profiles[name] = {
                        'min': row[0], 'max': row[1], 'mean': row[2],
                        'type': ci.dtype,
                        'samples': [str(s[0]) for s in samples_raw],
                    }
                else:
                    top_vals = conn.execute(
                        f'SELECT "{name}", COUNT(*) as cnt FROM "{table}" '
                        f'WHERE "{name}" IS NOT NULL GROUP BY "{name}" '
                        f'ORDER BY cnt DESC LIMIT 8'
                    ).fetchall()
                    profiles[name] = {
                        'type': ci.dtype,
                        'top_values': [str(v[0]) for v in top_vals],
                        'distinct_count': len(top_vals),
                    }
            except Exception as e:
                logger.debug(f"Profile error for {name}: {e}")
        logger.info(f"Computed profiles for {len(profiles)} columns in '{table}'")
        return profiles

    def get_sample_rows(self, table_name: str, n: int = 3) -> list[dict]:
        """Fetch N random sample rows from the table."""
        if not self.metadata.db_connection:
            return []
        try:
            cursor = self.metadata.db_connection.execute(
                f'SELECT * FROM "{table_name}" ORDER BY RANDOM() LIMIT {n}'
            )
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            return [dict(zip(columns, row)) for row in rows]
        except Exception:
            return []

    def get_schema_text(self, table_names: list = None) -> str:
        """Get CREATE TABLE DDL text for specified tables."""
        tables = table_names or self.metadata.tables
        parts = []
        for table in tables:
            cols = self.metadata.columns.get(table, [])
            col_defs = [f"  {c.name} {c.dtype}" for c in cols]
            parts.append(f'CREATE TABLE "{table}" (\n' + ",\n".join(col_defs) + "\n);")
        return "\n\n".join(parts)
