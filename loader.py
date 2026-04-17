"""
loader.py — Unified file loader.

Single source of truth for reading CSV / Excel / JSON / SQL / SQLite into
a pandas DataFrame.  Used by both the analyst engine and the Gradio UI so
there is no duplicated file-reading logic anywhere in the project.
"""

import sqlite3
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = frozenset(
    {".csv", ".xlsx", ".xls", ".json", ".sql", ".db", ".sqlite", ".sqlite3"}
)


def load_dataframe(file_path: str | Path) -> pd.DataFrame:
    """Load a supported dataset file into a DataFrame.

    Raises
    ------
    ValueError  — unsupported extension or no tables found in SQLite/SQL.
    FileNotFoundError — path does not exist.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if ext == ".csv":
        return pd.read_csv(path)

    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    if ext == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)

    if ext in {".db", ".sqlite", ".sqlite3"}:
        return _read_sqlite(str(path))

    if ext == ".sql":
        return _read_sql_script(path.read_text(encoding="utf-8", errors="ignore"))

    # Should never reach here due to the extension guard above.
    raise ValueError(f"Unhandled extension: {ext}")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _read_sqlite(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name",
            conn,
        )
        if tables.empty:
            raise ValueError("No user tables found in the SQLite database.")
        table_name = tables.iloc[0]["name"]
        return pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    finally:
        conn.close()


def _read_sql_script(script: str) -> pd.DataFrame:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(script)
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name",
            conn,
        )
        if tables.empty:
            raise ValueError("No CREATE TABLE statements found in the SQL script.")
        table_name = tables.iloc[0]["name"]
        return pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    finally:
        conn.close()
