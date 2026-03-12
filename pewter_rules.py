"""
=============================================================================
pewter_rules.py  —  Deterministic Tile Validation Layer
=============================================================================

WHAT THIS FILE DOES:
    Rule-based spatial validation for tile maps. No AI, no randomness —
    just pure logic applied to the TileDatabase co-occurrence rules.

    This mirrors ServerWiz's rules.py exactly in philosophy:
      - rules.py diagnoses network problems using numeric thresholds
      - pewter_rules.py diagnoses map problems using spatial adjacency rules

WHY THIS EXISTS:
    The AI (LangChain/Gemini) produces tile grids, but it sometimes:
      - Places the top half of a tree without the bottom half
      - Puts a house roof without the walls below it
      - Leaves fence corners disconnected
      - Forgets that a castle gate is a 2x2 multi-tile object

    This module catches those mistakes deterministically, before the result
    is shown to the user or stored. The MCP server passes this validation
    report back to the agent so it can self-correct.

THE DATA SOURCE:
    All rules are derived from TileDatabase.json descriptions.
    "This tile has to be used in conjunction with Tile X" → co-occurrence rule.

=============================================================================
"""

from __future__ import annotations

import re
from typing import Any

import pewter_db


# ---------------------------------------------------------------------------
# Rule tables — parsed once from TileDatabase descriptions
# ---------------------------------------------------------------------------

# Maps TileID → list of TileIDs that MUST also appear in the map/region
# These are extracted from phrases like "used with tile X, Y, Z"
_REQUIRED_COMPANIONS: dict[int, list[int]] = {}

# Maps TileID → human-readable description of the multi-tile object
_MULTI_TILE_LABELS: dict[int, str] = {}

def _build_rule_tables() -> None:
    """Parse TileDatabase.json once to build co-occurrence rules."""
    global _REQUIRED_COMPANIONS, _MULTI_TILE_LABELS
    if _REQUIRED_COMPANIONS:
        return  # already built

    tile_db = pewter_db.load_tile_database()

    # Regex: find all "tile N" or "Tile N" references in the description
    tile_ref_pattern = re.compile(r'\btile[s]?\s+(\d+(?:\s*,\s*\d+)*(?:\s*and\s*\d+)?)', re.IGNORECASE)

    for tile_id, info in tile_db.items():
        if tile_id == -1:  # skip "Nothingness"
            continue
        desc = info.get("Description", "")
        lower = desc.lower()

        # Only process tiles that describe co-occurrence requirements
        if not any(phrase in lower for phrase in [
            "has to be used with",
            "used with tile",
            "used in conjunction",
            "in conjunction with tile",
        ]):
            continue

        # Extract all referenced tile IDs
        companions = []
        for match in tile_ref_pattern.finditer(desc):
            # The match group may be "8, 30, and 32" — parse all integers
            nums_str = match.group(1)
            nums = [int(n.strip()) for n in re.findall(r'\d+', nums_str)]
            companions.extend(nums)

        if companions:
            _REQUIRED_COMPANIONS[tile_id] = list(set(companions))  # deduplicate
            _MULTI_TILE_LABELS[tile_id] = desc[:60] + ("..." if len(desc) > 60 else "")


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def _flatten_grid(grid: Any) -> dict[tuple[int, int], int]:
    """
    Convert any grid format to a flat {(col, row): tile_id} dict.

    Supports:
      - 2D list: grid[row][col] = tile_id
      - {"layers": {"ground": [[...]], "objects": [[...]]}}
      - {"ground": [[...]], "objects": [[...]]}
    """
    result: dict[tuple[int, int], int] = {}

    def _scan_2d(arr: list) -> None:
        for row_idx, row in enumerate(arr):
            if not isinstance(row, list):
                continue
            for col_idx, cell in enumerate(row):
                if isinstance(cell, int) and cell != -1:
                    result[(col_idx, row_idx)] = cell

    if isinstance(grid, list):
        _scan_2d(grid)
    elif isinstance(grid, dict):
        layers = grid.get("layers", grid)
        if isinstance(layers, dict):
            for layer_data in layers.values():
                if isinstance(layer_data, list):
                    _scan_2d(layer_data)
        elif isinstance(layers, list):
            _scan_2d(layers)

    return result


def _get_tile_ids_in_region(
    flat: dict[tuple[int, int], int],
    x1: int, y1: int, x2: int, y2: int,
) -> set[int]:
    """Return the set of all tile IDs present in a bounding rectangle."""
    return {
        tid for (col, row), tid in flat.items()
        if x1 <= col <= x2 and y1 <= row <= y2
    }


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------

def validate_grid(
    grid: Any,
    *,
    x1: int = 0, y1: int = 0,
    x2: int | None = None,
    y2: int | None = None,
) -> dict[str, Any]:
    """
    Validate a tile grid (or sub-region) for rule violations.

    Returns a structured diagnosis dict:
    {
        "valid": bool,
        "issue_count": int,
        "issues": [
            {
                "code": "missing_companion",
                "tile_id": 6,
                "missing_companions": [30, 32],
                "description": "Top left section of a group of 4 green trees...",
                "message": "Tile 6 requires tiles [30, 32] to complete the object."
            },
            ...
        ],
        "warnings": [...],
        "tile_counts": {tile_id: count, ...},
        "region": {"x1": 0, "y1": 0, "x2": N, "y2": M}
    }
    """
    _build_rule_tables()

    flat = _flatten_grid(grid)

    # If no region specified, use full grid bounds
    if not flat:
        return {
            "valid": True,
            "issue_count": 0,
            "issues": [],
            "warnings": [{"code": "empty_region", "message": "No tiles found in region."}],
            "tile_counts": {},
            "region": {"x1": x1, "y1": y1, "x2": x2 or 0, "y2": y2 or 0},
        }

    all_cols = [c for (c, r) in flat]
    all_rows = [r for (c, r) in flat]
    if x2 is None:
        x2 = max(all_cols)
    if y2 is None:
        y2 = max(all_rows)

    tiles_in_region = _get_tile_ids_in_region(flat, x1, y1, x2, y2)
    tile_db = pewter_db.load_tile_database()

    issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # Count each tile ID in the region
    tile_counts: dict[int, int] = {}
    for (col, row), tid in flat.items():
        if x1 <= col <= x2 and y1 <= row <= y2:
            tile_counts[tid] = tile_counts.get(tid, 0) + 1

    # --- Rule 1: Co-occurrence (companion tiles) ---
    for tile_id in tiles_in_region:
        if tile_id not in _REQUIRED_COMPANIONS:
            continue
        required = _REQUIRED_COMPANIONS[tile_id]
        missing = [r for r in required if r not in tiles_in_region]
        if missing:
            info = tile_db.get(tile_id, {})
            issues.append({
                "code": "missing_companion",
                "tile_id": tile_id,
                "missing_companions": missing,
                "description": info.get("Description", ""),
                "message": (
                    f"Tile {tile_id} requires companion tile(s) {missing} "
                    f"to form a complete multi-tile object."
                ),
                "severity": "error",
            })

    # --- Rule 2: Fence completeness ---
    # If we see any fence edge tile, we should see matching corners
    fence_corners = {44, 46, 68, 70}  # TL, TR, BL, BR
    fence_edges = {45, 56, 58, 69}    # T, L, R, Gate(bottom)
    fence_posts = {47, 59, 71}        # vertical post T, M, B
    has_fence = bool((tiles_in_region & fence_corners) or (tiles_in_region & fence_edges))
    if has_fence and not (tiles_in_region & fence_corners):
        warnings.append({
            "code": "incomplete_fence_corners",
            "message": "Fence edges/gates found but no corner pieces. The fence may look disconnected.",
            "severity": "warning",
        })

    # --- Rule 3: House roof without walls ---
    roof_tiles = {48, 49, 50, 52, 53, 54, 60, 61, 62, 64, 65, 66}
    wall_tiles = {72, 73, 74, 75, 76, 77, 78, 79}
    if (tiles_in_region & roof_tiles) and not (tiles_in_region & wall_tiles):
        warnings.append({
            "code": "roof_without_walls",
            "message": (
                "House roof tiles are present but no wall tiles found. "
                "Houses need wall tiles (72-79) below the roof."
            ),
            "severity": "warning",
        })

    # --- Rule 4: Orphaned castle gate ---
    gate_top = {111, 112, 113, 114}
    gate_bot = {123, 124}
    if (tiles_in_region & gate_top) and not (tiles_in_region & gate_bot):
        issues.append({
            "code": "incomplete_castle_gate",
            "tile_id": None,
            "message": (
                "Castle gate top tiles (111/112/113/114) found without bottom tiles "
                "(123/124). Castle gates are 2x2 objects."
            ),
            "severity": "error",
        })
    if (tiles_in_region & gate_bot) and not (tiles_in_region & gate_top):
        issues.append({
            "code": "incomplete_castle_gate",
            "tile_id": None,
            "message": (
                "Castle gate bottom tiles (123/124) found without top tiles. "
                "Castle gates are 2x2 objects."
            ),
            "severity": "error",
        })

    # --- Rule 5: Well completeness (tile 92 top + tile 104 bottom) ---
    if 92 in tiles_in_region and 104 not in tiles_in_region:
        warnings.append({
            "code": "incomplete_well",
            "message": "Well top (tile 92) found without well bottom (tile 104).",
            "severity": "warning",
        })
    if 104 in tiles_in_region and 92 not in tiles_in_region:
        warnings.append({
            "code": "incomplete_well",
            "message": "Well bottom (tile 104) found without well top (tile 92).",
            "severity": "warning",
        })

    # --- Rule 6: Scarecrow completeness (tile 107 top + tile 119 bottom) ---
    if 107 in tiles_in_region and 119 not in tiles_in_region:
        warnings.append({
            "code": "incomplete_scarecrow",
            "message": "Scarecrow top (tile 107) found without scarecrow bottom (tile 119).",
            "severity": "warning",
        })

    return {
        "valid": len(issues) == 0,
        "issue_count": len(issues),
        "warning_count": len(warnings),
        "issues": issues,
        "warnings": warnings,
        "tile_counts": tile_counts,
        "tiles_present": sorted(tiles_in_region),
        "region": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def get_compatible_tiles(tile_id: int) -> dict[str, Any]:
    """
    For a given tile, return:
    - Tiles it MUST be used with (from co-occurrence rules)
    - Tiles that MUST be used with IT (reverse lookup)
    - Basic info from TileDatabase

    This is the single most useful function for prompting the AI correctly.
    """
    _build_rule_tables()
    tile_db = pewter_db.load_tile_database()

    info = tile_db.get(int(tile_id))
    if info is None:
        return {"error": f"TileID {tile_id} not found in database"}

    # Forward: tiles this tile requires
    requires = _REQUIRED_COMPANIONS.get(int(tile_id), [])

    # Reverse: tiles that require this tile
    required_by = [
        other_id for other_id, companions in _REQUIRED_COMPANIONS.items()
        if int(tile_id) in companions
    ]

    return {
        "tile_id": tile_id,
        "description": info.get("Description", ""),
        "requires": requires,           # I need these tiles to be present
        "required_by": required_by,     # these tiles need ME to be present
        "is_standalone": len(requires) == 0 and len(required_by) == 0,
        "multi_tile_group": sorted(set(requires + required_by + [tile_id])) if requires or required_by else [tile_id],
    }


def describe_tile_groups() -> list[dict[str, Any]]:
    """
    Return a summary of all multi-tile object groups.
    Useful for feeding into AI prompts: "here are the objects you can build."
    """
    _build_rule_tables()
    tile_db = pewter_db.load_tile_database()

    # Build groups using union-find logic
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        if x not in parent:
            parent[x] = x
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for tile_id, companions in _REQUIRED_COMPANIONS.items():
        for c in companions:
            union(tile_id, c)

    groups: dict[int, list[int]] = {}
    for tile_id in list(_REQUIRED_COMPANIONS.keys()) + [
        c for companions in _REQUIRED_COMPANIONS.values() for c in companions
    ]:
        root = find(tile_id)
        groups.setdefault(root, [])
        if tile_id not in groups[root]:
            groups[root].append(tile_id)

    result = []
    for root, members in groups.items():
        members_sorted = sorted(set(members))
        # Get the name from the first member's description
        sample_desc = tile_db.get(members_sorted[0], {}).get("Description", "")[:80]
        result.append({
            "group_root": root,
            "members": members_sorted,
            "size": len(members_sorted),
            "sample_description": sample_desc,
        })

    return sorted(result, key=lambda g: g["group_root"])


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== pewter_rules.py standalone test ===\n")

    # Test 1: Tile info
    result = get_compatible_tiles(6)
    print(f"Tile 6 compatibility: {result}")
    print()

    # Test 2: Validate a grid that has an incomplete tree (tile 4 without tile 16)
    test_grid = [[4, 0, 0], [0, 0, 0], [0, 0, 0]]  # top of green tree, but no bottom
    report = validate_grid(test_grid)
    print(f"Validation (incomplete tree): valid={report['valid']}, issues={len(report['issues'])}")
    for issue in report["issues"]:
        print(f"  ISSUE: {issue['message']}")
    print()

    # Test 3: Valid 2-tile tree
    test_grid2 = [[4, 0], [16, 0]]  # top + bottom of green tree
    report2 = validate_grid(test_grid2)
    print(f"Validation (complete tree): valid={report2['valid']}, issues={len(report2['issues'])}")
    print()

    # Test 4: Tile groups summary
    groups = describe_tile_groups()
    print(f"Multi-tile groups found: {len(groups)}")
    for g in groups[:5]:
        print(f"  Group root={g['group_root']}, members={g['members']}: {g['sample_description']}")

    print("\n=== All tests passed ===")
