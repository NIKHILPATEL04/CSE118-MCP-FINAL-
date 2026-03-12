# PEWTER
Select an area on the map, type a prompt, and the AI fills that area with tiles.
Runs as:
- Frontend (Vite + Phaser): the map editor in your browser
- Backend (Python): generation + tile checks + history
# What you need
- Node.js and npm
- Python and pip
# Run it (Windows PowerShell)
Open 2 terminals in this folder.
Terminal 1 (frontend):
```powershell
npm install
npm run dev
```
Open `http://localhost:5173`.
Terminal 2 (backend):
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements_python.txt
```
Set your API key (pick one option):
OpenRouter:
```powershell
$env:PEWTER_LLM_PROVIDER="openrouter"
$env:OPENROUTER_API_KEY="YOUR_KEY_HERE"
$env:OPENROUTER_MODEL="google/gemini-2.0-flash-001"
```
Gemini direct:
```powershell
$env:PEWTER_LLM_PROVIDER="gemini"
$env:GEMINI_API_KEY="YOUR_KEY_HERE"
$env:GEMINI_TEXT_MODEL="gemini-2.0-flash"
```
Start the backend:
```powershell
.\.venv\Scripts\python .\pewter_generator.py --port 5001
```
# Use the app
1. Drag on the map to select a rectangle
2. Type a prompt in the AI Assistant chat
3. Click Send
Manual Edit tab: pick a tile and paint it on the map (right click deletes).
# Settings
Backend URL used by the frontend:
- Default is `http://localhost:5001`
- To change it:
```powershell
Copy-Item .env.example .env -Force
```
Edit `.env` and set `VITE_PEWTER_BACKEND_URL`.
Do not put API keys in `.env`. Anything that starts with `VITE_` can be exposed to the browser.
Database:
- Default SQLite file is `data\pewter.db`
- You can override it with `PEWTER_DB_PATH`
# Common problems
- Backend not reachable: make sure `pewter_generator.py` is running, and `VITE_PEWTER_BACKEND_URL` is correct
- Generation fails: make sure your API key env vars are set in the same terminal that started `pewter_generator.py`
# MCP (optional)
MCP is for MCP clients (Claude Desktop, Cursor, and similar). The browser app does not use MCP.
Run the MCP server:
```powershell
.\.venv\Scripts\python .\pewter_mcp.py --transport stdio
```
Alias (same thing):
```powershell
.\.venv\Scripts\python .\pewter_serverwiz_mcp.py --transport stdio
```
# What MCP generation means here
The AI returns a grid of tile numbers for the selected region (a JSON 2D array). It does not create image files.
# What gets saved (the "files")
Most data is saved in one SQLite database file:
`data\pewter.db`
Inside the database:
- Map sessions (projects)
- Snapshots (full copies of the full map grid at a point in time)
- Generation history (each prompt, bounds, model used, and the result grid)
Tile meanings come from:
`public\phaserAssets\Assets\TileDatabase.json`
# MCP tools to demo (easy ones)
- `list_map_sessions`
- `get_tile_categories`
- `search_tiles_by_keyword`
- `generate_map_region`
- `validate_map_region`
- `get_generation_history`
Full tool list is in `pewter_mcp.py`.
# How generation works (browser and MCP use the same core code)
1. Build context and a prompt (`pewter_analytics.py`)
2. Call the model (OpenRouter or Gemini) using your API key env vars
3. Parse the region grid and validate it (`pewter_rules.py`)
4. Log the request and result (`pewter_db.py`)
Note: a "before" snapshot is only saved when the caller sends the full current map grid (the browser does this in `/api/generate`).
# Browser app vs MCP
- Browser app: sends `POST /api/generate` to the Flask server in `pewter_generator.py`
- MCP client: calls tools in `pewter_mcp.py`
Both use the same generator code and the same SQLite database.
