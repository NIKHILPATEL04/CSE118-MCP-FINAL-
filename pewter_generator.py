"""
=============================================================================
pewter_generator.py  —  Python-Native AI Generation Engine
=============================================================================

WHAT THIS FILE DOES:
    This is the Python implementation of Layered Selection Prompting.
    It replaces the TypeScript/LangChain logic that would have lived in main.ts.

    This is Option B from the architecture decision:
      "Python owns all AI logic. The Vite frontend is purely display + editing UI."

WHY WE CHOSE PYTHON OVER TYPESCRIPT HERE:
    1. The MCP server is Python. Having generation in Python means the MCP
       tool `generate_map_region` can call generation directly — no HTTP bridge needed.
    2. Python has better SQLite support for logging/history.
    3. The LangChain Python library is more mature than the TS version.
    4. The entire ServerWiz AI pipeline is Python — staying consistent.

WHAT IS "LAYERED SELECTION PROMPTING"?
    Instead of asking the AI to fill the entire selection at once, we:

    Layer 1 — Context Gathering:
        Build a context bundle (history, dominant tiles, tile reference).
        This is what pewter_analytics.build_generation_context() does.

    Layer 2 — Prompt Construction:
        Turn the context into a structured prompt that tells the AI:
        - The exact grid dimensions
        - Available tiles and their descriptions
        - Multi-tile object rules (CRITICAL — this prevents broken trees/houses)
        - Prior generation history for this region

    Layer 3 — Generation:
        Call the LLM (OpenRouter or Gemini, configured via env vars).
        Parse the JSON 2D array response.
        Validate it against spatial rules.

    Layer 4 — Storage:
        Save a snapshot before applying.
        Log the generation to SQLite.
        Return the result to the caller (MCP server or Flask API).

HOW TO CALL:
    from pewter_generator import generate_region

    result = generate_region(
        session_id=1,
        x1=0, y1=0, x2=9, y2=4,
        user_prompt="A small forest clearing with a path through the middle",
        current_grid={"layers": {"ground": [[0]*20 for _ in range(15)]}},
    )

    if result["success"]:
        tiles = result["result_grid"]   # 2D list of tile IDs
        gen_id = result["generation_id"]

=============================================================================
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

import pewter_db
import pewter_analytics
import pewter_rules


# ---------------------------------------------------------------------------
# Configuration — backend-owned LLM settings
# ---------------------------------------------------------------------------

# IMPORTANT: Do NOT put secrets in Vite `VITE_*` env vars.
# Vite exposes `VITE_*` values to the browser at build time.
#
# Preferred backend env vars:
#   - PEWTER_LLM_PROVIDER=("openrouter"|"gemini"|"auto")
#   - PEWTER_LLM_API_KEY=...
#   - PEWTER_LLM_MODEL_NAME=...
#
# OpenRouter-specific:
#   - OPENROUTER_API_KEY=...
#   - OPENROUTER_MODEL=...
#
# Gemini-specific (direct Gemini API via google-genai):
#   - GEMINI_API_KEY=...
#   - GEMINI_TEXT_MODEL=...

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OPENROUTER_MODEL = "google/gemini-2.0-flash-001"


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return ""


def _detect_provider() -> str:
    forced = (os.environ.get("PEWTER_LLM_PROVIDER") or "").strip().lower()
    if forced in {"openrouter", "gemini"}:
        return forced

    key_hint = _first_env(
        "OPENROUTER_API_KEY",
        "PEWTER_LLM_API_KEY",
        "GEMINI_API_KEY",
        "VITE_LLM_API_KEY",
    ).strip()

    if key_hint.startswith("sk-or-") or _first_env("OPENROUTER_API_KEY"):
        return "openrouter"

    return "gemini"


def _get_model_name(provider: str) -> str:
    if provider == "openrouter":
        return _first_env("PEWTER_LLM_MODEL_NAME", "OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL

    return (
        _first_env("PEWTER_LLM_MODEL_NAME", "GEMINI_TEXT_MODEL", "VITE_LLM_MODEL_NAME")
        or DEFAULT_GEMINI_MODEL
    )


def _get_api_key(provider: str) -> str:
    if provider == "openrouter":
        return _first_env("OPENROUTER_API_KEY", "PEWTER_LLM_API_KEY", "VITE_LLM_API_KEY")

    return _first_env("GEMINI_API_KEY", "PEWTER_LLM_API_KEY", "VITE_LLM_API_KEY")


def _model_used_string(provider: str, model_name: str) -> str:
    return f"{provider}:{model_name}"

# How many times to retry if the AI produces malformed JSON
MAX_PARSE_RETRIES = 2


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

def _get_gemini_client(api_key: str):
    """
    Returns a configured google-genai client.
    Raises ImportError if google-genai is not installed.
    Raises ValueError if no API key is configured.
    """
    try:
        from google import genai
    except ImportError:
        raise ImportError(
            "google-genai is not installed. "
            "Run: pip install google-genai"
        )

    key = api_key.strip()
    if not key or key in {"YOUR_KEY_HERE", "key"}:
        raise ValueError(
            "No Gemini API key configured. "
            "Set GEMINI_API_KEY (or PEWTER_LLM_API_KEY) environment variable."
        )

    return genai.Client(api_key=key)


def _call_gemini(prompt: str, api_key: str, model_name: str) -> tuple[str, str]:
    """Call Gemini (google-genai) and return (raw_text, model_used)."""
    client = _get_gemini_client(api_key)

    # Try primary model, then safe fallbacks
    models_to_try = list(dict.fromkeys([
        model_name,
        DEFAULT_GEMINI_MODEL,
        "gemini-1.5-flash",
        "gemini-1.5-pro",
    ]))

    last_error = None
    for model in models_to_try:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
            )
            return response.text, model
        except Exception as e:
            last_error = e
            msg = str(e)
            # Model-not-found errors: try next. Other errors: fail immediately.
            if "NOT_FOUND" in msg or "not found" in msg.lower() or "not supported" in msg.lower():
                continue
            raise RuntimeError(f"Gemini API error: {msg}") from e

    raise RuntimeError(f"All models failed. Last error: {last_error}")


def _call_openrouter(prompt: str, api_key: str, model_name: str) -> tuple[str, str]:
    """
    Call OpenRouter (OpenAI-compatible Chat Completions) and return (raw_text, model_used).
    """
    key = api_key.strip()
    if not key or key in {"YOUR_KEY_HERE", "key"}:
        raise ValueError(
            "No OpenRouter API key configured. "
            "Set OPENROUTER_API_KEY (or PEWTER_LLM_API_KEY) environment variable."
        )

    try:
        timeout_s = float(os.environ.get("PEWTER_LLM_TIMEOUT_S") or "60")
    except Exception:
        timeout_s = 60.0

    try:
        temperature = float(os.environ.get("PEWTER_LLM_TEMPERATURE") or "0.2")
    except Exception:
        temperature = 0.2

    base_url = (os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
    url = f"{base_url}/chat/completions"

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }

    try:
        max_tokens = int(os.environ.get("PEWTER_LLM_MAX_TOKENS") or "4096")
    except Exception:
        max_tokens = 4096
    payload["max_tokens"] = max_tokens

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    # Optional attribution headers (recommended by OpenRouter but not required).
    referer = (os.environ.get("OPENROUTER_HTTP_REFERER") or "").strip()
    title = (os.environ.get("OPENROUTER_X_TITLE") or "PEWTER").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read()
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", errors="replace")
        except Exception:
            detail = str(e)
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {detail[:800]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"OpenRouter network error: {e}") from e

    data = json.loads(body.decode("utf-8", errors="replace") or "{}")
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"OpenRouter error: {data.get('error')}")

    choices = (data.get("choices") if isinstance(data, dict) else None) or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {data}")

    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")

    if isinstance(content, list):
        # Some OpenAI-compatible APIs return a list of content parts.
        text = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )
    else:
        text = str(content or "")

    if not text.strip():
        # Fallback for non-chat style responses
        text = str((choices[0] or {}).get("text") or "")

    return text, model_name


def _call_llm(prompt: str) -> tuple[str, str]:
    """
    Call the configured LLM provider and return (raw_text, model_used_string).
    """
    provider = _detect_provider()
    model_name = _get_model_name(provider)
    api_key = _get_api_key(provider)

    if provider == "openrouter":
        text, used_model = _call_openrouter(prompt, api_key, model_name)
        return text, _model_used_string("openrouter", used_model)

    text, used_model = _call_gemini(prompt, api_key, model_name)
    return text, _model_used_string("gemini", used_model)


# ---------------------------------------------------------------------------
# JSON parsing — the hard part
# ---------------------------------------------------------------------------

def _parse_tile_grid(raw_text: str, expected_width: int, expected_height: int) -> list[list[int]] | None:
    """
    Extract a valid 2D tile grid from raw LLM output.

    The LLM might return:
      - Clean JSON: [[0,1,2],[0,0,1]]
      - Markdown-wrapped: ```json\n[[...]]```
      - JSON with trailing text
      - Partially valid JSON

    We try multiple extraction strategies in order.
    """
    text = raw_text.strip()

    # Strategy 1: Strip markdown code fences
    text_clean = re.sub(r'^```(?:json)?\s*', '', text, flags=re.MULTILINE)
    text_clean = re.sub(r'```\s*$', '', text_clean, flags=re.MULTILINE).strip()

    # Strategy 2: Find the outermost [ ... ] brackets
    bracket_start = text_clean.find('[')
    bracket_end = text_clean.rfind(']')
    if bracket_start == -1 or bracket_end == -1:
        return None
    json_candidate = text_clean[bracket_start:bracket_end + 1]

    # Try to parse
    try:
        data = json.loads(json_candidate)
    except json.JSONDecodeError:
        # Strategy 3: Try to fix common LLM JSON mistakes
        # - trailing commas: [1, 2, 3,] → [1, 2, 3]
        fixed = re.sub(r',\s*]', ']', json_candidate)
        fixed = re.sub(r',\s*}', '}', fixed)
        try:
            data = json.loads(fixed)
        except json.JSONDecodeError:
            return None

    # Validate it's a 2D list of integers
    if not isinstance(data, list):
        return None

    grid: list[list[int]] = []
    for row in data:
        if not isinstance(row, list):
            return None
        int_row: list[int] = []
        for cell in row:
            if isinstance(cell, (int, float)):
                int_row.append(int(cell))
            else:
                return None
        grid.append(int_row)

    # Validate dimensions
    if len(grid) != expected_height:
        # Try to fix: if the LLM returned fewer rows, pad with -1
        while len(grid) < expected_height:
            grid.append([-1] * expected_width)
        # If it returned too many, truncate
        grid = grid[:expected_height]

    for i, row in enumerate(grid):
        if len(row) != expected_width:
            # Pad or truncate each row
            if len(row) < expected_width:
                grid[i] = row + [-1] * (expected_width - len(row))
            else:
                grid[i] = row[:expected_width]

    return grid


def _validate_tile_ids(grid: list[list[int]]) -> list[list[int]]:
    """
    Replace any invalid tile IDs with -1 (empty tile).
    Valid tile IDs are -1 and 0 through 131 (based on TileDatabase).
    """
    tile_db = pewter_db.load_tile_database()
    valid_ids = set(tile_db.keys()) | {-1}

    result = []
    for row in grid:
        clean_row = [cell if cell in valid_ids else -1 for cell in row]
        result.append(clean_row)
    return result


# ---------------------------------------------------------------------------
# Core generation function
# ---------------------------------------------------------------------------

def generate_region(
    session_id: int,
    x1: int, y1: int, x2: int, y2: int,
    user_prompt: str,
    current_grid: dict[str, Any] | list | None = None,
    *,
    save_snapshot_before: bool = True,
) -> dict[str, Any]:
    """
    The main entry point. Runs the full Layered Selection Prompting pipeline.

    Steps:
      1. Save a snapshot of current state (for undo)
      2. Build generation context (history, tiles, groups)
      3. Build the LLM prompt
      4. Call the LLM
      5. Parse the response
      6. Validate spatial rules
      7. Log everything to SQLite
      8. Return result

    Returns:
    {
        "success": bool,
        "session_id": int,
        "generation_id": int,
        "snapshot_id": int | None,
        "result_grid": [[int, ...], ...] | None,
        "validation": {...} | None,
        "model_used": str,
        "duration_ms": int,
        "error": str | None,
        "prompt_used": str,
        "raw_ai_response": str,
    }
    """
    start_time = time.time()
    sel_width = x2 - x1 + 1
    sel_height = y2 - y1 + 1

    snapshot_id: int | None = None
    result_grid: list[list[int]] | None = None
    provider = _detect_provider()
    model_used: str = _model_used_string(provider, _get_model_name(provider))
    prompt_text: str = ""
    raw_response: str = ""
    validation: dict | None = None
    error_msg: str | None = None

    # --- Step 1: Save snapshot before generation ---
    if save_snapshot_before and current_grid is not None:
        try:
            snapshot_id = pewter_db.save_snapshot(
                session_id, current_grid,
                label=f"Before: {user_prompt[:40]}"
            )
        except Exception as e:
            print(f"[generator] Warning: could not save pre-generation snapshot: {e}")

    # --- Step 2: Build context bundle ---
    try:
        context = pewter_analytics.build_generation_context(
            session_id, x1, y1, x2, y2, user_prompt
        )
    except Exception as e:
        context = {
            "session": {"id": session_id, "name": "Unknown", "width": 40, "height": 25},
            "selection": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": sel_width, "height": sel_height, "total_tiles": sel_width * sel_height},
            "region_history": {"has_prior_history": False, "generation_count": 0, "prompts_tried": []},
            "tile_reference": pewter_analytics.get_all_tile_descriptions()[:30],
            "multi_tile_groups": [],
        }
        print(f"[generator] Warning: could not build full context: {e}")

    # --- Step 3: Build prompt ---
    try:
        prompt_text = pewter_analytics.build_prompt_text(context, user_prompt)
    except Exception as e:
        error_msg = f"Prompt building failed: {e}"
        _log_failed(session_id, snapshot_id, user_prompt, x1, y1, x2, y2,
                    error_msg, start_time, prompt_text, raw_response, model_used)
        return _error_result(session_id, error_msg, snapshot_id, model_used, start_time, prompt_text, raw_response)

    # --- Step 4: Call LLM (with retries for JSON parse failures) ---
    parsed_grid = None
    for attempt in range(MAX_PARSE_RETRIES + 1):
        try:
            raw_response, model_used = _call_llm(prompt_text)
        except Exception as e:
            error_msg = f"LLM call failed: {e}"
            _log_failed(session_id, snapshot_id, user_prompt, x1, y1, x2, y2,
                        error_msg, start_time, prompt_text, raw_response, model_used)
            return _error_result(session_id, error_msg, snapshot_id, model_used, start_time, prompt_text, raw_response)

        # --- Step 5: Parse JSON ---
        parsed_grid = _parse_tile_grid(raw_response, sel_width, sel_height)

        if parsed_grid is not None:
            break

        if attempt < MAX_PARSE_RETRIES:
            # Add a correction to the prompt and retry
            prompt_text += (
                f"\n\nIMPORTANT: Your previous response could not be parsed as a JSON array. "
                f"Return ONLY a {sel_height}-row × {sel_width}-column JSON 2D array. "
                f"No text, no markdown, just the array."
            )
            print(f"[generator] Attempt {attempt + 1}: JSON parse failed, retrying...")

    if parsed_grid is None:
        error_msg = (
            f"LLM returned unparseable response after {MAX_PARSE_RETRIES + 1} attempts. "
            f"Raw response (first 200 chars): {raw_response[:200]}"
        )
        _log_failed(session_id, snapshot_id, user_prompt, x1, y1, x2, y2,
                    error_msg, start_time, prompt_text, raw_response, model_used)
        return _error_result(session_id, error_msg, snapshot_id, model_used, start_time, prompt_text, raw_response)

    # --- Step 5b: Sanitize tile IDs ---
    result_grid = _validate_tile_ids(parsed_grid)

    # --- Step 6: Validate spatial rules ---
    try:
        validation = pewter_analytics.analyze_generated_grid(result_grid, user_prompt)
    except Exception as e:
        validation = {"error": str(e)}

    duration_ms = int((time.time() - start_time) * 1000)

    # --- Step 7: Log to SQLite ---
    gen_id = pewter_db.log_generation(
        session_id, snapshot_id,
        user_prompt=user_prompt,
        sel_x1=x1, sel_y1=y1, sel_x2=x2, sel_y2=y2,
        result_grid=result_grid,
        model_used=model_used,
        prompt_sent=prompt_text,
        raw_ai_response=raw_response,
        validation=validation,
        success=True,
        duration_ms=duration_ms,
    )

    return {
        "success": True,
        "session_id": session_id,
        "generation_id": gen_id,
        "snapshot_id": snapshot_id,
        "result_grid": result_grid,
        "validation": validation,
        "model_used": model_used,
        "duration_ms": duration_ms,
        "error": None,
        "prompt_used": prompt_text,
        "raw_ai_response": raw_response,
        "selection": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": sel_width, "height": sel_height},
    }


def _error_result(
    session_id: int, error: str, snapshot_id: int | None,
    model: str, start_time: float, prompt: str, raw: str,
) -> dict[str, Any]:
    return {
        "success": False,
        "session_id": session_id,
        "generation_id": None,
        "snapshot_id": snapshot_id,
        "result_grid": None,
        "validation": None,
        "model_used": model,
        "duration_ms": int((time.time() - start_time) * 1000),
        "error": error,
        "prompt_used": prompt,
        "raw_ai_response": raw,
    }


def _log_failed(
    session_id: int, snapshot_id: int | None, user_prompt: str,
    x1: int, y1: int, x2: int, y2: int,
    error_msg: str, start_time: float,
    prompt_text: str, raw_response: str,
    model_used: str,
) -> None:
    """Log a failed generation to SQLite so we have a full audit trail."""
    try:
        pewter_db.log_generation(
            session_id, snapshot_id,
            user_prompt=user_prompt,
            sel_x1=x1, sel_y1=y1, sel_x2=x2, sel_y2=y2,
            model_used=model_used,
            prompt_sent=prompt_text,
            raw_ai_response=raw_response,
            success=False,
            error_msg=error_msg,
            duration_ms=int((time.time() - start_time) * 1000),
        )
    except Exception:
        pass  # Don't let logging failures mask the real error


# ---------------------------------------------------------------------------
# Flask API bridge — thin HTTP wrapper so the TS frontend can call Python
# ---------------------------------------------------------------------------

def create_flask_app():
    """
    Create a minimal Flask app that wraps pewter_generator.
    The TypeScript frontend POSTs to this and gets tile grids back.

    Start with: python pewter_generator.py
    Then from main.ts: POST http://localhost:5001/api/generate
    """
    try:
        from flask import Flask, request, jsonify
        from flask_cors import CORS
    except ImportError:
        raise ImportError("Flask not installed. Run: pip install flask flask-cors")

    app = Flask("pewter_generator")
    CORS(app)  # Allow Vite dev server (localhost:5173) to call us

    @app.route("/api/status", methods=["GET"])
    def status():
        provider = _detect_provider()
        model = _get_model_name(provider)
        key = _get_api_key(provider).strip()
        key_configured = bool(key and key not in {"YOUR_KEY_HERE", "key"})
        return jsonify({
            "status": "running",
            "provider": provider,
            "model": model,
            "key_configured": key_configured,
        })

    @app.route("/api/layer-name", methods=["POST"])
    def layer_name():
        data = request.get_json() or {}
        prompt_text = str(data.get("prompt", "")).strip()
        width = int(data.get("width", 0) or 0)
        height = int(data.get("height", 0) or 0)

        if not prompt_text:
            return jsonify({"error": "Missing prompt"}), 400

        name_prompt = (
            f'Given this user instruction: "{prompt_text}", suggest a short, creative name '
            f"for a tile-based layer that spans {width} tiles wide and {height} tiles tall. "
            f"Provide only one name."
        )

        try:
            raw, model_used = _call_llm(name_prompt)
            name = raw.strip()
            if "\n" in name:
                name = name.splitlines()[0].strip()
            name = re.sub(r"^['\"]|['\"]$", "", name).strip()
            if not name:
                raise ValueError("Empty name returned")
            return jsonify({"success": True, "name": name, "model_used": model_used})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/sessions", methods=["GET"])
    def list_sessions():
        sessions = pewter_db.list_sessions()
        return jsonify({"sessions": sessions})

    @app.route("/api/sessions", methods=["POST"])
    def create_session():
        data = request.get_json() or {}
        sid = pewter_db.create_session(
            name=data.get("name", "Untitled Map"),
            width=int(data.get("width", 40)),
            height=int(data.get("height", 25)),
        )
        return jsonify({"session_id": sid, "success": True})

    @app.route("/api/generate", methods=["POST"])
    def generate():
        """
        POST body:
        {
            "session_id": 1,
            "x1": 0, "y1": 0, "x2": 9, "y2": 4,
            "prompt": "A small forest",
            "current_grid": {...}  // optional, for pre-generation snapshot
        }
        """
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body"}), 400

        required = ["session_id", "x1", "y1", "x2", "y2", "prompt"]
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        result = generate_region(
            session_id=int(data["session_id"]),
            x1=int(data["x1"]),
            y1=int(data["y1"]),
            x2=int(data["x2"]),
            y2=int(data["y2"]),
            user_prompt=str(data["prompt"]),
            current_grid=data.get("current_grid"),
        )
        return jsonify(result)

    @app.route("/api/snapshot", methods=["POST"])
    def save_snapshot():
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body"}), 400
        snap_id = pewter_db.save_snapshot(
            int(data["session_id"]),
            data["grid"],
            label=data.get("label"),
        )
        return jsonify({"snapshot_id": snap_id, "success": True})

    @app.route("/api/snapshots/<int:session_id>", methods=["GET"])
    def list_snapshots(session_id: int):
        snaps = pewter_db.list_snapshots(session_id)
        return jsonify({"snapshots": snaps})

    @app.route("/api/snapshot/<int:snapshot_id>", methods=["GET"])
    def get_snapshot(snapshot_id: int):
        snap = pewter_db.get_snapshot(snapshot_id)
        if not snap:
            return jsonify({"error": "Not found"}), 404
        return jsonify(snap)

    @app.route("/api/history/<int:session_id>", methods=["GET"])
    def generation_history(session_id: int):
        gens = pewter_db.get_recent_generations(session_id)
        return jsonify({"generations": gens})

    @app.route("/api/tiles", methods=["GET"])
    def tile_database():
        db = pewter_db.load_tile_database()
        return jsonify({"tiles": {str(k): v for k, v in db.items()}})

    return app


# ---------------------------------------------------------------------------
# Standalone run — starts the Flask bridge server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PEWTER Generator + Flask Bridge")
    parser.add_argument("--port", type=int, default=5001, help="Port to listen on (default: 5001)")
    parser.add_argument("--test", action="store_true", help="Run offline test without LLM")
    args = parser.parse_args()

    if args.test:
        print("=== pewter_generator.py offline test (no LLM) ===\n")
        pewter_db.init_db()

        sid = pewter_db.create_session("Generator Test", 10, 8)
        print(f"Session created: {sid}")

        context = pewter_analytics.build_generation_context(sid, 0, 0, 4, 3, "grassy field")
        print(f"Context built: selection={context['selection']}")

        prompt = pewter_analytics.build_prompt_text(context, "grassy field")
        print(f"Prompt length: {len(prompt)} chars")
        print(f"Prompt preview:\n{prompt[:300]}...")

        # Test grid parsing
        fake_response = "[[0, 1, 2, 0, 1], [0, 0, 1, 2, 0], [1, 2, 0, 0, 1], [0, 1, 1, 2, 0]]"
        grid = _parse_tile_grid(fake_response, 5, 4)
        print(f"\nParsed grid ({len(grid)}×{len(grid[0])}): {grid}")

        analysis = pewter_analytics.analyze_generated_grid(grid, "grassy field")
        print(f"Analysis: quality={analysis['overall_quality']}, unique={analysis['unique_tile_count']}")

        print("\n=== Test passed ===")
    else:
        print(f"Starting PEWTER Generator Flask server on port {args.port}...")
        provider = _detect_provider()
        model = _get_model_name(provider)
        print(f"Provider: {provider}")
        print(f"Model: {model}")
        print(f"DB path: {pewter_db.DB_PATH}")
        pewter_db.init_db()
        app = create_flask_app()
        app.run(host="0.0.0.0", port=args.port, debug=True)
