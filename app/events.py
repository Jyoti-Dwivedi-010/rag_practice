"""One row per query in SQLite. The dashboard reads from here."""

import json
import sqlite3
import statistics

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    query_id TEXT PRIMARY KEY, ts TEXT, session_id TEXT, question TEXT,
    retrieval_mode TEXT, llm_mode TEXT, model TEXT, prompt_version TEXT,
    status TEXT, reason TEXT, top_score REAL, hits_json TEXT, citations_json TEXT, answer TEXT,
    retrieval_ms REAL, llm_ms REAL, total_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
    helpful INTEGER, feedback_comment TEXT
)"""


def _connect() -> sqlite3.Connection:
    settings.events_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.events_db)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def log_event(row: dict) -> None:
    row = {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with _connect() as conn:
        conn.execute(f"INSERT INTO events ({cols}) VALUES ({marks})", list(row.values()))


def add_feedback(query_id: str, helpful: bool, comment: str) -> bool:
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE events SET helpful = ?, feedback_comment = ? WHERE query_id = ?",
            (int(helpful), comment, query_id),
        )
        return cur.rowcount == 1


def recent(limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def _pct(values: list[float], q: int) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def metrics() -> dict:
    with _connect() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM events").fetchall()]
    total = len(rows)
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    latencies = [r["total_ms"] for r in rows if r["total_ms"] is not None]
    rated = [r["helpful"] for r in rows if r["helpful"] is not None]
    return {
        "total_queries": total,
        "by_status": by_status,
        "answered_rate": round(by_status.get("ANSWERED", 0) / total, 3) if total else 0.0,
        "latency_p50_ms": round(_pct(latencies, 50), 1),
        "latency_p95_ms": round(_pct(latencies, 95), 1),
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
        "feedback_count": len(rated),
        "helpful_rate": round(sum(rated) / len(rated), 3) if rated else None,
    }
