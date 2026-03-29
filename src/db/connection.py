"""
db/connection.py
----------------
Thin wrapper around psycopg2 that reads connection config from environment
variables and exposes a single get_connection() factory.

Environment variables (with sensible defaults for local dev):
    ECHOMIND_DB_HOST     default: localhost
    ECHOMIND_DB_PORT     default: 5432
    ECHOMIND_DB_NAME     default: echomind
    ECHOMIND_DB_USER     default: postgres
    ECHOMIND_DB_PASSWORD default: (empty)
"""

import os
from contextlib import contextmanager

try:
    import psycopg2
    import psycopg2.extras
    _PG_AVAILABLE = True
except ImportError:
    _PG_AVAILABLE = False


_DSN = {
    "host":     os.getenv("ECHOMIND_DB_HOST",     "localhost"),
    "port":     int(os.getenv("ECHOMIND_DB_PORT", "5432")),
    "dbname":   os.getenv("ECHOMIND_DB_NAME",     "echomind"),
    "user":     os.getenv("ECHOMIND_DB_USER",     "postgres"),
    "password": os.getenv("ECHOMIND_DB_PASSWORD", ""),
}


def get_connection():
    """Return a new psycopg2 connection with RealDictCursor as default."""
    if not _PG_AVAILABLE:
        raise RuntimeError(
            "psycopg2 is not installed. Run: pip install psycopg2-binary"
        )
    conn = psycopg2.connect(
        **_DSN,
        cursor_factory=psycopg2.extras.RealDictCursor,
    )
    conn.autocommit = False
    return conn


@contextmanager
def transaction():
    """
    Context manager that yields a cursor inside an explicit transaction.
    Commits on clean exit; rolls back on exception.

    Usage:
        with transaction() as cur:
            cur.execute("INSERT INTO ...")
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(schema_path: str) -> None:
    """Execute the schema SQL file against the configured database."""
    with open(schema_path, "r") as fh:
        sql = fh.read()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        print("[db] Schema initialised successfully.")
    finally:
        conn.close()


def run_seed(seed_path: str) -> None:
    """Execute the seed SQL file against the configured database."""
    with open(seed_path, "r") as fh:
        sql = fh.read()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        print("[db] Seed data inserted successfully.")
    finally:
        conn.close()
