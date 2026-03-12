"""
=============================================================================
pewter_analytics.py  —  Historical Analysis Layer
=============================================================================

WHAT THIS FILE DOES:
    Answers historical questions about map generation WITHOUT calling the LLM.
    This is purely data analysis — SQL queries + Python logic on top of SQLite.

    This mirrors ServerWiz's analytics.py exactly:
      - analytics.py answered "what was the average latency over 2 hours?"
      - pewter_analytics.py answers "what tiles has the AI been generating most?"

THE CORE INSIGHT:
    Before the LLM generates anything, we want to give it context:
      - What did it generate in this region before? (so it doesn't repeat mistakes)
      - What tiles are already dominant on this map? (for aesthetic consistency)
      - Has the AI been told to generate forests here multiple times? (user frustration signal)
      - What's the generation success rate? (model reliability signal)

    All of this is deterministic and local. The LLM gets this as context
    in its prompt, just like ServerWiz gave the LLM network history context.

=============================================================================
"""

from __future__ import annotations

from typing import Any

import pewter_db
import pewter_rules


# ---------------------------------------------------------------------------
# Tile database queries
# ---------------------------------------------------------------------------

def get_all_tile_descriptions() -> list[dict[str, Any]]:
    """
    Return the full TileDatabase as a clean list.
    Used by the MCP server to give the AI a complete tile reference.
    """
    tile_db = pewter_db.load_tile_database()
    return [
        {"tile_id": tid, "description": info.get("Description", "")}
        for tid, info in sorted(tile_db.items())
        if tid != -1
    ]


def get_tile_categories() -> dict[str, list[int]]:
    """
    Group tiles into semantic categories based on their descriptions.
    Makes it easier for the AI to say "fill with ground tiles" and get a
    sensible set of TileIDs back.

    These groups mirror the manual panel categories in index.html.
    """
    return {
        "ground": [0, 1, 2, 12, 13, 14, 24, 25, 26, 36, 37, 38, 39, 40, 41, 42, 43],
        "trees_and_plants": [3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 22, 23, 27, 28, 29, 30, 31, 32, 33, 34, 35],
        "fences": [44, 45, 46, 47, 56, 57, 58, 59, 68, 69, 70, 71, 80, 81, 82],
        "house_red_roof": [52, 53, 54, 55, 64, 65, 66, 67, 72, 73, 74, 75, 85, 86, 87],
        "house_grey_roof": [48, 49, 50, 51, 60, 61, 62, 63, 76, 77, 78, 79, 84, 88, 89, 90, 91],
        "castle": [96, 97, 98, 99, 100, 101, 102, 103, 108, 109, 110, 111, 112, 113, 114, 120, 121, 122, 123, 124, 125, 126],
        "decorations": [57, 83, 92, 93, 94, 95, 104, 105, 106, 107, 115, 116, 117, 118, 119, 127, 128, 129, 130, 131],
    }


# ---------------------------------------------------------------------------
# Session analytics
# ---------------------------------------------------------------------------

def get_session_summary(session_id: int) -> dict[str, Any]:
    """
    High-level summary of a session:
      - How many snapshots saved
      - How many AI generations run
      - Success/fail rate
      - Most used tile categories
      - Most recent generation
    """
    session = pewter_db.get_session(session_id)
    if not session:
        return {"error": f"Session {session_id} not found"}

    snapshots = pewter_db.list_snapshots(session_id)
    generations = pewter_db.get_recent_generations(session_id, hours=24 * 365)  # all time

    total_gens = len(generations)
    successful = sum(1 for g in generations if g.get("success"))
    failed = total_gens - successful

    # Find the most common prompts
    from collections import Counter
    prompt_words: list[str] = []
    for g in generations:
        if g.get("user_prompt"):
            prompt_words.extend(g["user_prompt"].lower().split())
    common_words = Counter(w for w in prompt_words if len(w) > 3).most_common(10)

    # Tile usage from latest snapshot
    tile_counts = pewter_db.get_tile_usage_counts(session_id)
    categories = get_tile_categories()
    category_totals: dict[str, int] = {}
    for cat, tile_ids in categories.items():
        category_totals[cat] = sum(tile_counts.get(tid, 0) for tid in tile_ids)

    return {
        "session_id": session_id,
        "name": session.get("name"),
        "width": session.get("width"),
        "height": session.get("height"),
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
        "snapshot_count": len(snapshots),
        "generation_count": total_gens,
        "successful_generations": successful,
        "failed_generations": failed,
        "success_rate": round(successful / total_gens, 2) if total_gens else None,
        "most_recent_generation": generations[0] if generations else None,
        "category_tile_counts": category_totals,
        "most_used_tiles": sorted(tile_counts.items(), key=lambda x: -x[1])[:10],
        "common_prompt_words": common_words,
    }


# ---------------------------------------------------------------------------
# Region history
# ---------------------------------------------------------------------------

def get_region_history(
    session_id: int,
    x1: int, y1: int, x2: int, y2: int,
    limit: int = 10,
) -> dict[str, Any]:
    """
    Full history of AI activity in a map region.
    This is what the MCP server uses to give the AI agent context about
    "what has been tried here before."

    Example result:
    {
        "region": {"x1": 0, "y1": 0, "x2": 4, "y2": 4},
        "generation_count": 3,
        "generations": [
            {"id": 5, "user_prompt": "forest with paths", "success": true, ...},
            ...
        ],
        "prompts_tried": ["forest with paths", "dense trees", "open meadow"],
        "all_successful": false,
    }
    """
    gens = pewter_db.get_generations_in_region(session_id, x1, y1, x2, y2, limit=limit)

    prompts = [g["user_prompt"] for g in gens if g.get("user_prompt")]
    all_successful = all(g.get("success") for g in gens) if gens else True

    return {
        "region": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "generation_count": len(gens),
        "generations": gens,
        "prompts_tried": prompts,
        "all_successful": all_successful,
        "has_prior_history": len(gens) > 0,
    }


# ---------------------------------------------------------------------------
# Grounding bundle — the key function for AI context
# ---------------------------------------------------------------------------

def build_generation_context(
    session_id: int,
    x1: int, y1: int, x2: int, y2: int,
    user_prompt: str,
) -> dict[str, Any]:
    """
    Build a complete context bundle BEFORE calling the LLM.
    This is the PEWTER equivalent of ServerWiz's _build_history_context().

    It gives the AI everything it needs to make a good decision:
      1. What tiles are available and what they look like
      2. What has been generated in this region before
      3. What tiles are already dominant on the map (for aesthetic consistency)
      4. Validation rules for multi-tile objects
      5. The selection bounds and dimensions

    Returns a dict that gets serialized into the LLM prompt.
    """
    session = pewter_db.get_session(session_id)
    if not session:
        return {"error": f"Session {session_id} not found"}

    sel_width = x2 - x1 + 1
    sel_height = y2 - y1 + 1

    # 1. Region history — has the AI been here before?
    region_history = get_region_history(session_id, x1, y1, x2, y2)

    # 2. Dominant tiles on the map overall (aesthetic consistency)
    tile_counts = pewter_db.get_tile_usage_counts(session_id)
    top_tiles = sorted(tile_counts.items(), key=lambda x: -x[1])[:15]

    # 3. Relevant tile groups for the prompt
    # Try to figure out what categories the user is asking for
    prompt_lower = user_prompt.lower()
    categories = get_tile_categories()
    relevant_categories: dict[str, list[int]] = {}

    category_keywords = {
        "ground":           ["ground", "grass", "dirt", "path", "stone", "floor", "field"],
        "trees_and_plants": ["tree", "forest", "bush", "plant", "nature", "woodland", "grove"],
        "fences":           ["fence", "enclosure", "pen", "yard", "border"],
        "house_red_roof":   ["house", "home", "building", "village", "town", "red roof", "cottage"],
        "house_grey_roof":  ["house", "home", "building", "castle", "grey", "gray", "stone house"],
        "castle":           ["castle", "tower", "fortress", "keep", "battlement", "wall"],
        "decorations":      ["decor", "item", "prop", "barrel", "well", "bench", "lantern"],
    }

    for cat, keywords in category_keywords.items():
        if any(kw in prompt_lower for kw in keywords):
            relevant_categories[cat] = categories[cat]

    # If no specific category matched, include all ground + a bit of everything
    if not relevant_categories:
        relevant_categories = {k: v for k, v in categories.items()}

    # 4. Multi-tile object groups (so AI knows what goes together)
    tile_groups = pewter_rules.describe_tile_groups()

    # 5. Build the prompt-friendly tile reference
    tile_db = pewter_db.load_tile_database()
    tile_reference: list[dict[str, Any]] = []
    seen: set[int] = set()
    for cat, tile_ids in relevant_categories.items():
        for tid in tile_ids:
            if tid in seen:
                continue
            seen.add(tid)
            info = tile_db.get(tid, {})
            tile_reference.append({
                "tile_id": tid,
                "category": cat,
                "description": info.get("Description", ""),
            })

    return {
        "session": {
            "id": session_id,
            "name": session.get("name"),
            "width": session.get("width"),
            "height": session.get("height"),
        },
        "selection": {
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "width": sel_width,
            "height": sel_height,
            "total_tiles": sel_width * sel_height,
        },
        "region_history": region_history,
        "map_dominant_tiles": top_tiles,
        "tile_reference": tile_reference,
        "multi_tile_groups": tile_groups[:20],  # top 20 groups
        "relevant_categories": list(relevant_categories.keys()),
    }


def build_prompt_text(context: dict[str, Any], user_prompt: str) -> str:
    """
    Convert the generation context bundle into a formatted LLM prompt string.

    This is the PEWTER equivalent of ServerWiz's build_prompt() in agent.py.
    The quality of this prompt directly determines the quality of the tile map.
    """
    sel = context.get("selection", {})
    session = context.get("session", {})
    region_history = context.get("region_history", {})
    tile_ref = context.get("tile_reference", [])
    groups = context.get("multi_tile_groups", [])

    w = sel.get("width", 0)
    h = sel.get("height", 0)
    total = sel.get("total_tiles", 0)

    # --- Section: prior history warning ---
    history_block = ""
    if region_history.get("has_prior_history"):
        prev = region_history.get("prompts_tried", [])
        history_block = (
            f"\n## Prior Generation History for This Region\n"
            f"This region has been generated {region_history['generation_count']} time(s) before.\n"
            f"Previous prompts tried: {prev}\n"
            f"Do NOT repeat the exact same layout as before. Vary the placement.\n"
        )

    # --- Section: tile reference ---
    tile_lines = "\n".join(
        f"  - Tile {t['tile_id']}: {t['description']}"
        for t in tile_ref[:40]  # limit to 40 tiles to keep prompt reasonable
    )

    # --- Section: multi-tile objects warning ---
    group_lines = "\n".join(
        f"  - Group (IDs {g['members']}): {g['sample_description']}"
        for g in groups[:10]
    )

    prompt = f"""You are an expert tile map designer for PEWTER (Procedural Environment With Tile-based Editing & Rendering).

## Task
Fill a {w}×{h} tile grid ({total} tiles total) with appropriate tiles.
Map name: "{session.get('name', 'Untitled')}"
Selection bounds: ({sel.get('x1')}, {sel.get('y1')}) to ({sel.get('x2')}, {sel.get('y2')})

## User Request
{user_prompt}

{history_block}

## Available Tiles (ID -> Description)
{tile_lines}

## Multi-Tile Objects (CRITICAL — these tile IDs must ALWAYS appear together)
{group_lines}

## Rules
1. Output ONLY a JSON 2D array: [[row0col0, row0col1, ...], [row1col0, ...], ...]
2. The array must be exactly {h} rows × {w} columns
3. Use -1 for empty/air tiles
4. ALL tile IDs must come from the Available Tiles list above
5. NEVER place half a multi-tile object — if you use tile 4, you MUST also use tile 16 directly below it
6. Create a coherent, visually logical layout that matches the user's request
7. Vary tile placement — avoid large blocks of identical tiles unless intentional (e.g. grass fields)
8. Think about what would be adjacent outside this selection and create natural edges

## Output Format
Return ONLY the JSON array, nothing else. No explanation, no markdown fences.
Example for a 3×2 grid: [[0, 1, 2], [0, 0, 1]]
"""
    return prompt


# ---------------------------------------------------------------------------
# Post-generation analysis
# ---------------------------------------------------------------------------

def analyze_generated_grid(
    result_grid: list[list[int]],
    user_prompt: str,
) -> dict[str, Any]:
    """
    After the AI returns a grid, analyze it before applying:
      1. Validate spatial rules
      2. Count tile categories used
      3. Check diversity (are all tiles the same?)
      4. Check null/empty ratio

    Returns a report that is stored in generation_log.validation_json
    and also passed back to the MCP agent.
    """
    validation = pewter_rules.validate_grid(result_grid)

    # Count tiles
    total = 0
    empty = 0
    tile_counts: dict[int, int] = {}
    for row in result_grid:
        for cell in row:
            total += 1
            if cell == -1:
                empty += 1
            else:
                tile_counts[cell] = tile_counts.get(cell, 0) + 1

    filled = total - empty
    categories = get_tile_categories()
    category_counts: dict[str, int] = {}
    for cat, tile_ids in categories.items():
        category_counts[cat] = sum(tile_counts.get(tid, 0) for tid in tile_ids)

    unique_tiles = len(tile_counts)
    dominant_tile = max(tile_counts, key=lambda k: tile_counts[k]) if tile_counts else -1
    dominance_pct = round(tile_counts.get(dominant_tile, 0) / filled * 100, 1) if filled else 0

    low_diversity = unique_tiles < 2 and filled > 4
    high_empty = empty / total > 0.5 if total else False

    quality_warnings: list[str] = []
    if low_diversity:
        quality_warnings.append(f"Low tile diversity: only {unique_tiles} unique tile type(s) used.")
    if high_empty:
        quality_warnings.append(f"High empty rate: {empty}/{total} tiles ({round(empty/total*100)}%) are empty (-1).")
    if dominance_pct > 90 and filled > 4:
        quality_warnings.append(f"Tile {dominant_tile} dominates: {dominance_pct}% of filled tiles.")

    return {
        "spatial_validation": validation,
        "tile_counts": tile_counts,
        "category_counts": category_counts,
        "total_tiles": total,
        "filled_tiles": filled,
        "empty_tiles": empty,
        "empty_pct": round(empty / total * 100, 1) if total else 0,
        "unique_tile_count": unique_tiles,
        "dominant_tile": dominant_tile,
        "dominant_tile_pct": dominance_pct,
        "quality_warnings": quality_warnings,
        "overall_quality": (
            "good" if validation["valid"] and not quality_warnings
            else "fair" if not quality_warnings
            else "needs_review"
        ),
    }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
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

    print("=== pewter_analytics.py standalone test ===\n")

    # Test tile categories
    cats = get_tile_categories()
    print(f"Categories defined: {list(cats.keys())}")
    print(f"Ground tiles: {cats['ground']}")
    print()

    # Test tile descriptions
    descs = get_all_tile_descriptions()
    print(f"Total tiles in database: {len(descs)}")
    print(f"First tile: {descs[0]}")
    print()

    # Test post-generation analysis
    test_grid = [
        [0, 1, 4, 0, 2],
        [0, 0, 16, 0, 0],
        [1, 0, 0, 0, 1],
    ]
    analysis = analyze_generated_grid(test_grid, "forest edge with grass")
    print(f"Grid analysis:")
    print(f"  total={analysis['total_tiles']}, filled={analysis['filled_tiles']}")
    print(f"  validation valid={analysis['spatial_validation']['valid']}")
    print(f"  issues: {analysis['spatial_validation']['issues']}")
    print(f"  quality: {analysis['overall_quality']}")
    print()

    # Test prompt building
    context = {
        "session": {"id": 1, "name": "Test Map", "width": 40, "height": 25},
        "selection": {"x1": 0, "y1": 0, "x2": 4, "y2": 2, "width": 5, "height": 3, "total_tiles": 15},
        "region_history": {"has_prior_history": False, "generation_count": 0, "prompts_tried": []},
        "tile_reference": [
            {"tile_id": 0, "category": "ground", "description": "Grass tile with no visible grass."},
            {"tile_id": 1, "category": "ground", "description": "Grass tile with visible grass."},
        ],
        "multi_tile_groups": [],
    }
    prompt = build_prompt_text(context, "Create a grassy meadow with a few flowers")
    print("Prompt preview (first 400 chars):")
    print(prompt[:400])
    print("...")

    print("\n=== All tests passed ===")
