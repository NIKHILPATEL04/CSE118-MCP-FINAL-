"""
PEWTER MCP server.

This starts an MCP server so an MCP client (Claude Desktop, Cursor, etc.) can call
tools like listing sessions/snapshots, looking up tiles, generating regions, and
running validation.

Run (stdio):
  python pewter_mcp.py --transport stdio

Run (HTTP for local testing):
  python pewter_mcp.py --transport streamable-http
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _jd(obj: Any) -> str:
    """JSON serialize with ASCII escapes (safe on all terminals/OS)."""
    return json.dumps(obj, ensure_ascii=True, indent=2)


def build_mcp():
    """Build and return the FastMCP app (also used by pewter_serverwiz_mcp.py)."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise ImportError(
            "MCP SDK not installed. Run: pip install mcp"
        )

    import pewter_db
    import pewter_analytics
    import pewter_rules
    import pewter_generator

    mcp = FastMCP("PEWTER", json_response=True)

    # Tools

    @mcp.tool()
    def list_map_sessions(limit: int = 20) -> list[dict[str, Any]]:
        """List saved map sessions (projects)."""
        return pewter_db.list_sessions(limit=limit)

    @mcp.tool()
    def create_map_session(name: str = "Untitled Map", width: int = 20, height: int = 15) -> dict[str, Any]:
        """Create a new map session (project). Returns the new session_id."""
        sid = pewter_db.create_session(name=name, width=width, height=height)
        return {"session_id": sid, "name": name, "width": width, "height": height}

    @mcp.tool()
    def get_session_summary(session_id: int) -> dict[str, Any]:
        """Return summary stats for a session (snapshots, generations, tiles, prompts)."""
        return pewter_analytics.get_session_summary(session_id)

    @mcp.tool()
    def get_latest_map_state(session_id: int) -> dict[str, Any]:
        """
        Return the latest saved snapshot for a session (includes the full grid).

        Note: this reads from SQLite, so it will not include unsaved browser edits.
        """
        snap = pewter_db.get_latest_snapshot(session_id)
        if not snap:
            return {"error": f"No snapshots found for session {session_id}"}
        return snap

    @mcp.tool()
    def get_snapshot(snapshot_id: int) -> dict[str, Any]:
        """Return a snapshot by ID (includes the full grid)."""
        snap = pewter_db.get_snapshot(snapshot_id)
        if not snap:
            return {"error": f"Snapshot {snapshot_id} not found"}
        return snap

    @mcp.tool()
    def list_snapshots(session_id: int, limit: int = 20) -> list[dict[str, Any]]:
        """List snapshot history for a session (metadata only, no full grid)."""
        return pewter_db.list_snapshots(session_id, limit=limit)

    @mcp.tool()
    def get_tile_info(tile_id: int) -> dict[str, Any]:
        """Return a tile description and the companion-tile rules for it."""
        if tile_id == -1:
            return {"tile_id": -1, "description": "Empty/air tile", "requires": [], "required_by": [], "is_standalone": True, "multi_tile_group": [-1]}
        result = pewter_rules.get_compatible_tiles(tile_id)
        return result

    @mcp.tool()
    def get_tile_categories() -> dict[str, list[int]]:
        """Return tile IDs grouped by category (ground, trees, fences, houses, castle, decor)."""
        return pewter_analytics.get_tile_categories()

    @mcp.tool()
    def get_multi_tile_objects() -> list[dict[str, Any]]:
        """List multi-tile objects (tiles that should be placed together)."""
        return pewter_rules.describe_tile_groups()

    @mcp.tool()
    def search_tiles_by_keyword(keyword: str) -> list[dict[str, Any]]:
        """Find tiles whose description contains a keyword (from TileDatabase.json)."""
        tile_db = pewter_db.load_tile_database()
        keyword_lower = keyword.lower()
        matches = []
        for tile_id, info in sorted(tile_db.items()):
            if tile_id == -1:
                continue
            if keyword_lower in info.get("Description", "").lower():
                matches.append({
                    "tile_id": tile_id,
                    "description": info.get("Description", ""),
                })
        return matches

    @mcp.tool()
    def generate_map_region(
        session_id: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        prompt: str,
    ) -> dict[str, Any]:
        """
        Generate tiles for a region and log the result.

        This calls pewter_generator.generate_region() and returns the grid plus a validation report.
        Coordinates are inclusive: (x1, y1) is top-left and (x2, y2) is bottom-right.
        """
        return pewter_generator.generate_region(
            session_id=session_id,
            x1=x1, y1=y1, x2=x2, y2=y2,
            user_prompt=prompt,
        )

    @mcp.tool()
    def get_generation_context(
        session_id: int,
        x1: int, y1: int, x2: int, y2: int,
        prompt: str,
    ) -> dict[str, Any]:
        """Return the context bundle used for generation (no model call)."""
        return pewter_analytics.build_generation_context(
            session_id, x1, y1, x2, y2, prompt
        )

    @mcp.tool()
    def get_generation_history(
        session_id: int,
        hours: float = 24,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent AI generation records for a session."""
        return pewter_db.get_recent_generations(session_id, hours=hours, limit=limit)

    @mcp.tool()
    def get_region_generation_history(
        session_id: int,
        x1: int, y1: int, x2: int, y2: int,
    ) -> dict[str, Any]:
        """Return generation history for a specific region."""
        return pewter_analytics.get_region_history(session_id, x1, y1, x2, y2)

    @mcp.tool()
    def get_generation_detail(generation_id: int) -> dict[str, Any]:
        """Return full details for one generation (prompt, raw response, grid, validation)."""
        gen = pewter_db.get_generation(generation_id)
        if not gen:
            return {"error": f"Generation {generation_id} not found"}
        return gen

    @mcp.tool()
    def validate_map_region(
        session_id: int,
        x1: int, y1: int, x2: int, y2: int,
    ) -> dict[str, Any]:
        """
        Validate the latest saved snapshot for a session in a region.

        This reads the grid from SQLite (not from the live browser state).
        """
        snap = pewter_db.get_latest_snapshot(session_id)
        if not snap:
            return {"error": f"No snapshot found for session {session_id}"}

        grid = snap.get("grid")
        if not grid:
            return {"error": "Snapshot has no grid data"}

        return pewter_rules.validate_grid(grid, x1=x1, y1=y1, x2=x2, y2=y2)

    @mcp.tool()
    def validate_grid_directly(
        grid: list[list[int]],
    ) -> dict[str, Any]:
        """Validate a grid you pass in directly (no database needed)."""
        return pewter_rules.validate_grid(grid)

    @mcp.tool()
    def get_snapshot_for_undo(session_id: int, steps_back: int = 1) -> dict[str, Any]:
        """Return an older snapshot (full grid) that you can use for undo."""
        snaps = pewter_db.list_snapshots(session_id, limit=steps_back + 1)
        if len(snaps) < steps_back:
            return {
                "error": f"Only {len(snaps)} snapshot(s) available; cannot go back {steps_back} step(s)"
            }
        target_snap = snaps[min(steps_back - 1, len(snaps) - 1)]
        return pewter_db.get_snapshot(target_snap["id"]) or {"error": "Snapshot not found"}

    # Resources

    @mcp.resource("pewter://tiledatabase")
    def tile_database_resource() -> str:
        """Full TileDatabase: all 133 tile descriptions."""
        db = pewter_db.load_tile_database()
        return _jd({str(k): v for k, v in db.items()})

    @mcp.resource("pewter://tiledatabase/categories")
    def tile_categories_resource() -> str:
        """Tile IDs grouped by category (ground, trees, fences, houses, castle, decor)."""
        return _jd(pewter_analytics.get_tile_categories())

    @mcp.resource("pewter://tiledatabase/multitile_groups")
    def multi_tile_groups_resource() -> str:
        """All multi-tile object groups with their component tile IDs."""
        return _jd(pewter_rules.describe_tile_groups())

    @mcp.resource("pewter://tile/{tile_id}/info")
    def tile_info_resource(tile_id: str) -> str:
        """Description and co-occurrence rules for a specific tile."""
        try:
            tid = int(tile_id)
        except ValueError:
            return _jd({"error": f"Invalid tile_id: {tile_id}"})
        return _jd(pewter_rules.get_compatible_tiles(tid))

    @mcp.resource("pewter://sessions")
    def sessions_resource() -> str:
        """All map sessions (projects)."""
        return _jd(pewter_db.list_sessions(limit=100))

    @mcp.resource("pewter://session/{session_id}/latest")
    def session_latest_resource(session_id: str) -> str:
        """Latest snapshot for a session."""
        try:
            sid = int(session_id)
        except ValueError:
            return _jd({"error": f"Invalid session_id: {session_id}"})
        snap = pewter_db.get_latest_snapshot(sid)
        return _jd(snap or {"error": "No snapshots found"})

    @mcp.resource("pewter://session/{session_id}/history")
    def session_history_resource(session_id: str) -> str:
        """Generation history for a session (last 24 hours, up to 50 records)."""
        try:
            sid = int(session_id)
        except ValueError:
            return _jd({"error": f"Invalid session_id: {session_id}"})
        return _jd(pewter_db.get_recent_generations(sid, hours=24, limit=50))

    @mcp.resource("pewter://session/{session_id}/summary")
    def session_summary_resource(session_id: str) -> str:
        """Full session summary including tile usage and generation stats."""
        try:
            sid = int(session_id)
        except ValueError:
            return _jd({"error": f"Invalid session_id: {session_id}"})
        return _jd(pewter_analytics.get_session_summary(sid))

    # Prompt templates

    @mcp.prompt()
    def map_designer_style() -> str:
        """Prompt for an agent that is building or modifying a map."""
        return (
            "You are helping build a PEWTER tile map.\n"
            "Use tools instead of guessing.\n\n"
            "Suggested workflow:\n"
            "- get_session_summary\n"
            "- get_region_generation_history (avoid repeating the same layout)\n"
            "- get_generation_context\n"
            "- generate_map_region\n"
            "- validate_map_region\n\n"
            "When placing tiles, check get_tile_info and get_multi_tile_objects so multi-tile objects stay complete.\n"
        )

    @mcp.prompt()
    def map_diagnostician_style() -> str:
        """Prompt for an agent that is checking a map and fixing problems."""
        return (
            "You check a PEWTER map for problems and help fix them.\n\n"
            "Workflow:\n"
            "- get_latest_map_state\n"
            "- validate_map_region\n"
            "- get_tile_info for any flagged tiles\n"
            "- generate_map_region for fixes\n\n"
            "When reporting issues, include tile IDs and coordinates.\n"
        )

    return mcp


# CLI entrypoint

def main() -> None:
    # Try to force UTF-8 output on Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="PEWTER MCP Server (SQLite-backed tile map tools)")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "streamable-http"],
        help="MCP transport. Use stdio for Claude Desktop; streamable-http for local testing.",
    )
    args = parser.parse_args()

    import pewter_db
    pewter_db.init_db()

    mcp = build_mcp()
    print(f"[pewter_mcp] Starting MCP server (transport={args.transport})", file=sys.stderr)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
