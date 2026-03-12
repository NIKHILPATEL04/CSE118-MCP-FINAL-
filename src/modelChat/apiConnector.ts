import { AIMessage, BaseMessage } from "@langchain/core/messages";

type CombinedSelection = {
  grid: number[][];
  width: number;
  height: number;
  startX: number;
  startY: number;
};

type TinyTownSceneLike = {
  CANVAS_WIDTH: number;
  CANVAS_HEIGHT: number;
  getCombinedSelection(): CombinedSelection;
  GetFlattenedTileMap(): number[][];
  putFeatureAtSelection(
    generatedData: {
      name: string;
      description: string;
      grid: number[][];
      points_of_interest: Map<string, { x: number; y: number }>;
    },
    worldOverride?: boolean,
    acceptneg?: boolean,
    undoing?: boolean,
  ): Promise<{ placed: number; skipped: number; total: number }>;
  collectSelectedTiles(): void;
};

let sceneGetter: (() => TinyTownSceneLike) | null = null;

export function setSceneGetter(getter: () => TinyTownSceneLike): void {
  sceneGetter = getter;
}

const DEFAULT_BACKEND_URL = "http://localhost:5001";

function getBackendUrl(): string {
  const envUrl = import.meta.env.VITE_PEWTER_BACKEND_URL;
  if (typeof envUrl === "string" && envUrl.trim()) {
    return envUrl.trim().replace(/\/+$/, "");
  }
  return DEFAULT_BACKEND_URL;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const text = await res.text();

  let data: unknown;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    throw new Error(
      `Backend returned non-JSON response (HTTP ${res.status}): ${text.slice(0, 200)}`,
    );
  }

  if (!res.ok) {
    const msg =
      (data as any)?.error ??
      (data as any)?.message ??
      `HTTP ${res.status} ${res.statusText}`;
    throw new Error(msg);
  }

  return data as T;
}

type BackendStatus = { status?: string; model?: string };
type BackendSessions = { sessions?: { id: number }[] };
type BackendCreateSession = { session_id?: number; success?: boolean };
type BackendGenerate = {
  success: boolean;
  error?: string | null;
  session_id?: number;
  generation_id?: number | null;
  snapshot_id?: number | null;
  result_grid?: number[][] | null;
  validation?: any;
  model_used?: string;
  duration_ms?: number;
};

let cachedSessionId: number | null = null;

async function ensureBackendSessionId(scene: TinyTownSceneLike): Promise<number> {
  if (cachedSessionId !== null) return cachedSessionId;

  const backendUrl = getBackendUrl();
  const stored = window.localStorage.getItem("pewter_session_id");

  const createNewSession = async (): Promise<number> => {
    const resp = await fetchJson<BackendCreateSession>(
      `${backendUrl}/api/sessions`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "PEWTER Map",
          width: scene.CANVAS_WIDTH,
          height: scene.CANVAS_HEIGHT,
        }),
      },
    );
    const sid = Number(resp.session_id);
    if (!Number.isFinite(sid) || sid <= 0) {
      throw new Error("Backend returned invalid session_id.");
    }
    window.localStorage.setItem("pewter_session_id", String(sid));
    cachedSessionId = sid;
    return sid;
  };

  if (stored) {
    const sid = Number.parseInt(stored, 10);
    if (Number.isFinite(sid) && sid > 0) {
      try {
        const sessions = await fetchJson<BackendSessions>(
          `${backendUrl}/api/sessions`,
        );
        if (sessions.sessions?.some((s) => s.id === sid)) {
          cachedSessionId = sid;
          return sid;
        }
      } catch {
        // ignore; will create a new session below
      }
    }
  }

  return await createNewSession();
}

function makeGrid(width: number, height: number, fill: number): number[][] {
  return Array.from({ length: height }, () => new Array(width).fill(fill));
}

function formatValidation(validation: any): string {
  if (!validation) return "No validation returned.";

  const spatial = validation.spatial_validation ?? validation;
  if (typeof spatial?.valid === "boolean") {
    const issues: any[] = Array.isArray(spatial.issues) ? spatial.issues : [];
    const warnings: any[] = Array.isArray(spatial.warnings)
      ? spatial.warnings
      : [];

    const issueCount =
      typeof spatial.issue_count === "number"
        ? spatial.issue_count
        : issues.length;
    const warningCount =
      typeof spatial.warning_count === "number"
        ? spatial.warning_count
        : warnings.length;

    if (spatial.valid) {
      return `Valid (issues: ${issueCount}, warnings: ${warningCount}).`;
    }

    const first = issues
      .slice(0, 3)
      .map((i) => i?.message)
      .filter(Boolean);
    const lines = [
      `INVALID (issues: ${issueCount}, warnings: ${warningCount}).`,
      ...first.map((m) => `- ${m}`),
    ];
    return lines.join("\n");
  }

  return "Validation returned in an unexpected format.";
}

export async function getChatResponse(
  chatMessageHistory: BaseMessage[],
): Promise<{ messages: BaseMessage[] }> {
  const lastMsg = chatMessageHistory[chatMessageHistory.length - 1];
  const userPrompt =
    typeof lastMsg?.content === "string"
      ? lastMsg.content.trim()
      : JSON.stringify(lastMsg?.content ?? "").trim();

  if (!sceneGetter) {
    return {
      messages: [
        ...chatMessageHistory,
        new AIMessage(
          "Error: Scene getter not initialized. This is a frontend wiring issue.",
        ),
      ],
    };
  }

  const scene = sceneGetter();
  const backendUrl = getBackendUrl();

  // Validate selection
  const selection = scene.getCombinedSelection();
  if (!selection.width || !selection.height) {
    return {
      messages: [
        ...chatMessageHistory,
        new AIMessage(
          "No active selection.\n- Drag-select an area on the map first, then try again.",
        ),
      ],
    };
  }

  // Make sure the backend is reachable
  let status: BackendStatus | null = null;
  try {
    status = await fetchJson<BackendStatus>(`${backendUrl}/api/status`);
  } catch (e) {
    const hint =
      `Python backend not reachable at ${backendUrl}.\n` +
      `- Start it with: \`python pewter_generator.py\`\n` +
      `- See: \`README_PYTHON_BACKEND.md\`\n` +
      `- Error: ${e instanceof Error ? e.message : String(e)}`;
    return { messages: [...chatMessageHistory, new AIMessage(hint)] };
  }

  // Create/reuse a backend session
  let sessionId: number;
  try {
    sessionId = await ensureBackendSessionId(scene);
  } catch (e) {
    return {
      messages: [
        ...chatMessageHistory,
        new AIMessage(
          `Error creating/reusing backend session: ${e instanceof Error ? e.message : String(e)}`,
        ),
      ],
    };
  }

  const x1 = selection.startX;
  const y1 = selection.startY;
  const x2 = x1 + selection.width - 1;
  const y2 = y1 + selection.height - 1;

  // Send the full current grid so the backend can snapshot + analyze history
  const currentGrid = scene.GetFlattenedTileMap();

  let gen: BackendGenerate;
  try {
    gen = await fetchJson<BackendGenerate>(`${backendUrl}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        x1,
        y1,
        x2,
        y2,
        prompt: userPrompt,
        current_grid: currentGrid,
      }),
    });
  } catch (e) {
    return {
      messages: [
        ...chatMessageHistory,
        new AIMessage(
          `Generation request failed: ${e instanceof Error ? e.message : String(e)}`,
        ),
      ],
    };
  }

  if (!gen.success || !gen.result_grid) {
    const errText = gen.error ? String(gen.error) : "Unknown backend error";
    return {
      messages: [
        ...chatMessageHistory,
        new AIMessage(`Generation failed.\n- Error: ${errText}`),
      ],
    };
  }

  // Apply the backend's result grid to the selection:
  // 1) clear the selection region (undoing mode) so -1 in the result stays empty
  // 2) place the generated tiles
  let placement: { placed: number; skipped: number; total: number };
  try {
    const clearGrid = makeGrid(selection.width, selection.height, -1);
    await scene.putFeatureAtSelection(
      {
        name: "AI Clear",
        description: "Clears the selection before applying AI output",
        grid: clearGrid,
        points_of_interest: new Map(),
      },
      false,
      false,
      true,
    );

    placement = await scene.putFeatureAtSelection(
      {
        name: "AI Generation",
        description: userPrompt,
        grid: gen.result_grid,
        points_of_interest: new Map(),
      },
      false,
      false,
      false,
    );

    scene.collectSelectedTiles();
  } catch (e) {
    return {
      messages: [
        ...chatMessageHistory,
        new AIMessage(
          `Error applying generated tiles to map: ${e instanceof Error ? e.message : String(e)}`,
        ),
      ],
    };
  }

  const validationText = formatValidation(gen.validation);
  const modelUsed = gen.model_used ?? status?.model ?? "unknown";
  const durationMs =
    typeof gen.duration_ms === "number" ? `${gen.duration_ms}ms` : "unknown";

  const responseText =
    `Generated region [${x1},${y1}]→[${x2},${y2}] (${selection.width}x${selection.height}).\n` +
    `- Backend session: ${sessionId}\n` +
    `- Model: ${modelUsed}\n` +
    `- Tiles placed: ${placement.placed}/${placement.total} (blocked: ${placement.skipped})\n` +
    `- Validation: ${validationText}\n` +
    `- Time: ${durationMs}`;

  return {
    messages: [...chatMessageHistory, new AIMessage(responseText)],
  };
}

