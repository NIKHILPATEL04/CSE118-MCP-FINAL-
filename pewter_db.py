"""
=============================================================================
pewter_db.py  —  SQLite Storage Layer for PEWTER
=============================================================================

WHAT THIS FILE DOES:
    This is the single source of truth for all PEWTER data.
    It owns three things:
      1. Map sessions   — named projects the user is working on
      2. Tile snapshots — full copies of the map grid saved over time
      3. Generation log — every AI generation request + result

WHY SQLITE (not JSON files):
    The original PEWTER project had no persistence at all — the map lived only
    in the browser. I am adding SQLite so:
      - Maps survive browser refreshes and restarts
      - The MCP server can answer history questions ("what did the AI build here?")
      - We can undo AI generations by reverting to the prior snapshot
      - We can detect if the AI keeps making the same mistakes

LINEAGE CHAIN (identical pattern to ServerWiz):
    map_sessions → tile_snapshots → generation_log

    One session can have many snapshots.
    Each snapshot is a complete frozen copy of the grid at one point in time.
    Each generation is linked to the snapshot it was applied ON TOP OF.

HOW TO USE:
    import pewter_db
    pewter_db.init_db()                      # call once on startup
    sid = pewter_db.create_session("My Map", 20, 15)
    snap_id = pewter_db.save_snapshot(sid, grid_dict)
    gen_id  = pewter_db.log_generation(sid, snap_id, {...})

=============================================================================
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
DEFAULT_DB_PATH = os.path.join(DATA_DIR, "pewter.db")

# Allow overriding via env var for testing (same pattern as ServerWiz):
#   PEWTER_DB_PATH="data/test.db" python pewter_mcp.py
DB_PATH = os.environ.get("PEWTER_DB_PATH", DEFAULT_DB_PATH)


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def _ensure_data_dir() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def _connect() -> sqlite3.Connection:
    _ensure_data_dir()
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    # sqlite3.Row lets you access columns by name: row["tile_id"] instead of row[0]
    conn.row_factory = sqlite3.Row
    # WAL = Write-Ahead Logging: allows one writer + many readers simultaneously.
    # Without this, the MCP server and Flask (if you add it later) would block each other.
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")   # enforce FK constraints
    conn.execute("PRAGMA synchronous = NORMAL;") # safe + fast
    return conn


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """
    Context manager: opens a connection, commits on exit, always closes.

    Usage:
        with get_conn() as conn:
            conn.execute("INSERT INTO ...")
    """
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

# This SQL is idempotent — safe to run every time the app starts.
# IF NOT EXISTS means it never errors on an existing database.
SCHEMA_SQL = """
-- ===== TABLE 1: map_sessions =====
-- One row per named project.
-- The user may have multiple maps open over time.
CREATE TABLE IF NOT EXISTS map_sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL DEFAULT 'Untitled Map',
    width       INTEGER NOT NULL DEFAULT 40,   -- grid columns
    height      INTEGER NOT NULL DEFAULT 25,   -- grid rows
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL,
    ts_unix     INTEGER NOT NULL,
    meta_json   TEXT                           -- optional extra data
);

CREATE INDEX IF NOT EXISTS idx_sessions_ts ON map_sessions(ts_unix);


-- ===== TABLE 2: tile_snapshots =====
-- A full frozen copy of the map grid at one moment in time.
-- Think of this like "git commits" for the map.
-- Linked to a session via session_id.
CREATE TABLE IF NOT EXISTS tile_snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    label       TEXT,                          -- optional human-readable label e.g. "before AI fill"
    grid_json   TEXT    NOT NULL,              -- full tile grid as JSON
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    created_at  TEXT    NOT NULL,
    ts_unix     INTEGER NOT NULL,
    FOREIGN KEY(session_id) REFERENCES map_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_snapshots_session ON tile_snapshots(session_id);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON tile_snapshots(ts_unix);


-- ===== TABLE 3: generation_log =====
-- Every time the AI fills a region, we record it here.
-- This is the most important table for the MCP server because it lets the
-- AI agent answer questions like:
--   "What did you generate in the top-left corner last time?"
--   "How many times has the AI tried to build a castle here?"
--   "Show me all generations that used grass tiles."
CREATE TABLE IF NOT EXISTS generation_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    snapshot_id     INTEGER,                   -- which snapshot was the "before" state
    user_prompt     TEXT    NOT NULL,          -- what the user asked for in plain English
    sel_x1          INTEGER NOT NULL,          -- selection bounds (tile coordinates)
    sel_y1          INTEGER NOT NULL,
    sel_x2          INTEGER NOT NULL,
    sel_y2          INTEGER NOT NULL,
    sel_width       INTEGER NOT NULL,          -- computed: x2 - x1 + 1
    sel_height      INTEGER NOT NULL,          -- computed: y2 - y1 + 1
    result_grid     TEXT,                      -- JSON: the AI's output tile grid for this region
    model_used      TEXT,                      -- e.g. "gemini-2.0-flash"
    prompt_sent     TEXT,                      -- the full system+user prompt we sent to the LLM
    raw_ai_response TEXT,                      -- the raw text the LLM returned
    validation_json TEXT,                      -- result of rule validation after generation
    success         INTEGER NOT NULL DEFAULT 1, -- 0 = AI call failed
    error_msg       TEXT,                      -- error if success=0
    duration_ms     INTEGER,                   -- how long the AI call took
    created_at      TEXT    NOT NULL,
    ts_unix         INTEGER NOT NULL,
    FOREIGN KEY(session_id)  REFERENCES map_sessions(id)    ON DELETE CASCADE,
    FOREIGN KEY(snapshot_id) REFERENCES tile_snapshots(id)  ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_genlog_session ON generation_log(session_id);
CREATE INDEX IF NOT EXISTS idx_genlog_ts      ON generation_log(ts_unix);
CREATE INDEX IF NOT EXISTS idx_genlog_coords  ON generation_log(session_id, sel_x1, sel_y1, sel_x2, sel_y2);
"""


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------

def init_db() -> None:
    """
    Idempotent setup. Safe to call every time the MCP server starts.
    Creates tables if they don't exist. Never destroys existing data.
    """
    _ensure_data_dir()
    with get_conn() as conn:
        conn.executescript(SCHEMA_SQL)


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _now_unix() -> int:
    return int(time.time())


def _j(obj: Any) -> str:
    """Compact JSON serialization for storage."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Session CRUD
# ---------------------------------------------------------------------------

def create_session(name: str = "Untitled Map", width: int = 40, height: int = 25) -> int:
    """
    Create a new map session. Returns the new session_id.

    Called when:
      - User opens PEWTER and starts a new map
      - MCP agent creates a new project
    """
    init_db()
    now = _now_str()
    ts = _now_unix()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO map_sessions (name, width, height, created_at, updated_at, ts_unix)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, int(width), int(height), now, now, ts),
        )
        return int(cur.lastrowid)


def get_session(session_id: int) -> dict[str, Any] | None:
    """Return a session by ID, or None if not found."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM map_sessions WHERE id = ?", (int(session_id),)
        ).fetchone()
    if not row:
        return None
    return dict(row)


def list_sessions(limit: int = 50) -> list[dict[str, Any]]:
    """Return the most recent sessions (newest first)."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM map_sessions ORDER BY ts_unix DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(r) for r in rows]


def update_session_timestamp(session_id: int) -> None:
    """Bump updated_at/ts_unix whenever the map changes."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE map_sessions SET updated_at = ?, ts_unix = ? WHERE id = ?",
            (_now_str(), _now_unix(), int(session_id)),
        )


# ---------------------------------------------------------------------------
# Snapshot CRUD
# ---------------------------------------------------------------------------

def save_snapshot(
    session_id: int,
    grid: dict[str, Any] | list,
    *,
    label: str | None = None,
) -> int:
    """
    Save a full copy of the current map grid.
    Returns the new snapshot_id.

    WHEN TO CALL THIS:
      - Before every AI generation (so we can undo)
      - When the user manually saves
      - On a timer (autosave)

    The grid format matches what Phaser/main.ts uses:
      {
        "layers": {
          "ground": [[tileId, ...], ...],   // 2D array, row-major
          "objects": [[tileId, ...], ...]
        },
        "width": 40,
        "height": 25
      }
    Or simply a flat 2D array if single-layer.
    """
    init_db()
    now = _now_str()
    ts = _now_unix()

    # Infer dimensions from the grid if possible
    width = height = 0
    if isinstance(grid, dict):
        width = grid.get("width", 0)
        height = grid.get("height", 0)
    if not width or not height:
        # Try to infer from a 2D array
        if isinstance(grid, list) and grid:
            height = len(grid)
            width = len(grid[0]) if isinstance(grid[0], list) else 0

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO tile_snapshots
              (session_id, label, grid_json, width, height, created_at, ts_unix)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (int(session_id), label, _j(grid), int(width), int(height), now, ts),
        )
        snap_id = int(cur.lastrowid)

    update_session_timestamp(session_id)
    return snap_id


def get_snapshot(snapshot_id: int) -> dict[str, Any] | None:
    """Return a snapshot by ID (includes parsed grid_json)."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM tile_snapshots WHERE id = ?", (int(snapshot_id),)
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    try:
        result["grid"] = json.loads(result["grid_json"])
    except Exception:
        result["grid"] = None
    return result


def get_latest_snapshot(session_id: int) -> dict[str, Any] | None:
    """Return the most recent snapshot for a session."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT * FROM tile_snapshots
            WHERE session_id = ?
            ORDER BY ts_unix DESC, id DESC
            LIMIT 1
            """,
            (int(session_id),),
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    try:
        result["grid"] = json.loads(result["grid_json"])
    except Exception:
        result["grid"] = None
    return result


def list_snapshots(session_id: int, limit: int = 20) -> list[dict[str, Any]]:
    """Return snapshot metadata for a session (no grid data — too large)."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, session_id, label, width, height, created_at, ts_unix
            FROM tile_snapshots
            WHERE session_id = ?
            ORDER BY ts_unix DESC
            LIMIT ?
            """,
            (int(session_id), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Generation Log CRUD
# ---------------------------------------------------------------------------

def log_generation(
    session_id: int,
    snapshot_id: int | None,
    *,
    user_prompt: str,
    sel_x1: int,
    sel_y1: int,
    sel_x2: int,
    sel_y2: int,
    result_grid: dict | list | None = None,
    model_used: str | None = None,
    prompt_sent: str | None = None,
    raw_ai_response: str | None = None,
    validation: dict | None = None,
    success: bool = True,
    error_msg: str | None = None,
    duration_ms: int | None = None,
) -> int:
    """
    Record an AI generation event. Returns generation_id.

    Always called after a Layered Selection Prompting run, whether it
    succeeded or failed. This is how the MCP server builds "memory" of
    what the AI has done.
    """
    init_db()
    now = _now_str()
    ts = _now_unix()
    w = sel_x2 - sel_x1 + 1
    h = sel_y2 - sel_y1 + 1

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO generation_log (
                session_id, snapshot_id, user_prompt,
                sel_x1, sel_y1, sel_x2, sel_y2, sel_width, sel_height,
                result_grid, model_used, prompt_sent, raw_ai_response,
                validation_json, success, error_msg, duration_ms,
                created_at, ts_unix
            ) VALUES (
                ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            """,
            (
                int(session_id), snapshot_id, str(user_prompt),
                int(sel_x1), int(sel_y1), int(sel_x2), int(sel_y2), int(w), int(h),
                _j(result_grid) if result_grid is not None else None,
                model_used, prompt_sent, raw_ai_response,
                _j(validation) if validation is not None else None,
                1 if success else 0, error_msg, duration_ms,
                now, ts,
            ),
        )
        return int(cur.lastrowid)


def get_generation(gen_id: int) -> dict[str, Any] | None:
    """Return a single generation record by ID."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM generation_log WHERE id = ?", (int(gen_id),)
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    for field in ("result_grid", "validation_json"):
        try:
            if result.get(field):
                result[field] = json.loads(result[field])
        except Exception:
            pass
    return result


def get_recent_generations(
    session_id: int | None = None,
    hours: float = 24,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """
    Return recent generation records, newest first.
    Optionally filter by session_id.
    """
    init_db()
    seconds = int(max(0, hours) * 3600)
    min_ts = _now_unix() - seconds

    with get_conn() as conn:
        if session_id is not None:
            rows = conn.execute(
                """
                SELECT id, session_id, snapshot_id, user_prompt,
                       sel_x1, sel_y1, sel_x2, sel_y2, sel_width, sel_height,
                       model_used, success, error_msg, duration_ms, created_at
                FROM generation_log
                WHERE session_id = ? AND ts_unix >= ?
                ORDER BY ts_unix DESC, id DESC
                LIMIT ?
                """,
                (int(session_id), min_ts, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, session_id, snapshot_id, user_prompt,
                       sel_x1, sel_y1, sel_x2, sel_y2, sel_width, sel_height,
                       model_used, success, error_msg, duration_ms, created_at
                FROM generation_log
                WHERE ts_unix >= ?
                ORDER BY ts_unix DESC, id DESC
                LIMIT ?
                """,
                (min_ts, int(limit)),
            ).fetchall()

    return [dict(r) for r in rows]


def get_generations_in_region(
    session_id: int,
    x1: int, y1: int, x2: int, y2: int,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    Find all generations that overlapped a given tile region.
    Uses bounding-box intersection: two rectangles overlap if
    they don't NOT-overlap in either axis.
    """
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, user_prompt, sel_x1, sel_y1, sel_x2, sel_y2,
                   model_used, success, created_at
            FROM generation_log
            WHERE session_id = ?
              AND sel_x1 <= ? AND sel_x2 >= ?
              AND sel_y1 <= ? AND sel_y2 >= ?
            ORDER BY ts_unix DESC
            LIMIT ?
            """,
            (int(session_id), int(x2), int(x1), int(y2), int(y1), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def get_tile_usage_counts(session_id: int) -> dict[int, int]:
    """
    Count how many times each tile ID appears across all snapshots for a session.

    This is done in Python (not SQL) because the tile grid is stored as JSON.
    It's used by the MCP server to answer "what tiles is this map mostly made of?"
    """
    init_db()
    counts: dict[int, int] = {}

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT grid_json FROM tile_snapshots WHERE session_id = ?",
            (int(session_id),),
        ).fetchall()

    for row in rows:
        try:
            grid = json.loads(row["grid_json"])
        except Exception:
            continue
        _count_tiles_in_grid(grid, counts)

    return counts


def _count_tiles_in_grid(grid: Any, counts: dict[int, int]) -> None:
    """Recursively walk a grid structure and count tile IDs."""
    if isinstance(grid, list):
        for item in grid:
            if isinstance(item, int):
                counts[item] = counts.get(item, 0) + 1
            elif isinstance(item, list):
                _count_tiles_in_grid(item, counts)
    elif isinstance(grid, dict):
        for v in grid.values():
            _count_tiles_in_grid(v, counts)


# ---------------------------------------------------------------------------
# Tile Database helpers
# ---------------------------------------------------------------------------

_TILE_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "public", "phaserAssets", "Assets", "TileDatabase.json"
)

_tile_db_cache: dict[int, dict[str, Any]] | None = None


def load_tile_database() -> dict[int, dict[str, Any]]:
    """
    Load TileDatabase.json into a dict keyed by TileID.
    Cached after first load.
    """
    global _tile_db_cache
    if _tile_db_cache is not None:
        return _tile_db_cache

    try:
        with open(_TILE_DB_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        tiles = raw.get("Tilemap_Packed_Tileset", [])
        _tile_db_cache = {t["TileID"]: t for t in tiles}
    except Exception as e:
        _tile_db_cache = {}
        print(f"[pewter_db] WARNING: Could not load TileDatabase: {e}")

    return _tile_db_cache


def get_tile_info(tile_id: int) -> dict[str, Any] | None:
    """Return the TileDatabase entry for a tile_id."""
    db = load_tile_database()
    return db.get(int(tile_id))


def export_all_json() -> dict[str, Any]:
    """
    Dump all DB tables to JSON. Used for debugging and backup.
    """
    init_db()
    with get_conn() as conn:
        sessions = [dict(r) for r in conn.execute("SELECT * FROM map_sessions ORDER BY ts_unix").fetchall()]
        snapshots = [dict(r) for r in conn.execute(
            "SELECT id, session_id, label, width, height, created_at, ts_unix FROM tile_snapshots ORDER BY ts_unix"
        ).fetchall()]
        gens = [dict(r) for r in conn.execute(
            "SELECT id, session_id, user_prompt, sel_x1, sel_y1, sel_x2, sel_y2, model_used, success, created_at FROM generation_log ORDER BY ts_unix"
        ).fetchall()]
    return {"sessions": sessions, "snapshots": snapshots, "generations": gens}


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== pewter_db.py standalone test ===")
    import os

    # Use a project-local path so this test works in sandboxed environments.
    os.makedirs(DATA_DIR, exist_ok=True)
    test_db_path = os.path.join(DATA_DIR, "test_pewter.db")
    os.environ["PEWTER_DB_PATH"] = test_db_path
    # Reset module-level cache
    DB_PATH = os.environ["PEWTER_DB_PATH"]

    init_db()
    print("OK: DB initialized")

    sid = create_session("Test Map", 10, 8)
    print(f"OK: Session created: id={sid}")

    grid = {"layers": {"ground": [[0]*10 for _ in range(8)]}, "width": 10, "height": 8}
    snap_id = save_snapshot(sid, grid, label="Initial state")
    print(f"OK: Snapshot saved: id={snap_id}")

    gen_id = log_generation(
        sid, snap_id,
        user_prompt="Fill with grass",
        sel_x1=0, sel_y1=0, sel_x2=4, sel_y2=3,
        result_grid=[[0,0,0,0,0]]*4,
        model_used="gemini-2.0-flash",
        success=True,
    )
    print(f"OK: Generation logged: id={gen_id}")

    gens = get_recent_generations(sid)
    print(f"OK: Recent generations: {len(gens)} found")

    tile_db = load_tile_database()
    print(f"OK: Tile database: {len(tile_db)} tiles loaded")

    t = get_tile_info(6)
    print(f"OK: Tile 6: {t}")

    print("\n=== All tests passed ===")
