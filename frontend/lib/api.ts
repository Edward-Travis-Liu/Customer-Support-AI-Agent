// Thin client for the FastAPI backend. Chat turns stream over SSE (fetch + ReadableStream, because
// EventSource cannot POST a body or be aborted per request, and abort is how voice barge-in cancels a run).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type StepStatus = "running" | "done" | "failed" | "refused" | "skipped";

export interface StepEvent {
  run_id: string;
  key: string;
  label: string;
  status: StepStatus;
  detail: string;
  tool?: string;
  latency_ms?: number;
  attempts?: { provider: string; status: string; error?: string; latency_ms?: number }[];
}

export interface Span {
  id: string;
  name: string;
  kind: "llm" | "tool" | "guard";
  status: "ok" | "error";
  start_ms: number;
  latency_ms: number;
  provider?: string;
  model?: string;
  tokens_in?: number;
  tokens_out?: number;
  cost_usd?: number;
  attempts?: StepEvent["attempts"];
  prompt?: unknown;
  input?: unknown;
  output?: unknown;
  error?: string;
  tool_status?: string;
  tries?: number;
}

export interface Totals {
  wall_ms: number;
  llm_calls: number;
  llm_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  tool_calls: number;
}

export interface Citation {
  id: string;
  source: string;
}

export interface SessionState {
  verified_customer_id: string | null;
  customer_name: string | null;
  tier: string | null;
  contract_status: string | null;
  pending_action: { summary: string } | null;
  tickets: string[];
}

export interface AnswerEvent {
  run_id: string;
  text: string;
  outcome: string;
  end_voice?: boolean; // the customer asked to end voice mode (or said goodbye) by voice
  citations: Citation[];
  confidence: { retrieval_similarity?: number | null; grounded?: boolean | null };
  session: SessionState;
}

export type ChatEvent =
  | { event: "run"; data: { run_id: string; mode: string } }
  | { event: "step"; data: StepEvent }
  | { event: "trace"; data: Span }
  | { event: "answer"; data: AnswerEvent }
  | { event: "done"; data: { run_id: string; outcome: string; totals: Totals } }
  | { event: "error"; data: { message: string; detail?: string } };

export async function streamChat(
  body: { session_id: string; message: string; mode: "chat" | "voice"; chaos: string[] },
  onEvent: (e: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`Server responded ${res.status}`);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of raw.split("\n")) {
        if (line.startsWith(":")) continue; // keep-alive comment
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) onEvent({ event, data: JSON.parse(data.join("\n")) } as ChatEvent);
    }
  }
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, init);
  if (!res.ok) throw new Error(`${path}: ${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  health: () => json<{ ok: boolean; chunks: number; providers: { name: string; configured: boolean; circuit_open: boolean }[] }>("/api/health"),
  meta: () => json<{ chaos_modes: string[]; demo_customers: { email: string; pin: string; tier: string; billing: string | null; status: string }[];
    demo_tickets?: { id: string; email: string; status: string; summary: string; resumable: boolean }[] }>("/api/meta"),
  session: (id: string) =>
    json<{ state: SessionState; messages: { role: string; content: string; mode: string; meta: Record<string, unknown> }[] }>(`/api/sessions/${id}`),
  runs: (id: string) =>
    json<{ runs: { id: string; user_message: string; mode: string; outcome: string; spans: Span[]; totals: Totals; created_at: string }[] }>(`/api/sessions/${id}/runs`),
  resetSession: (id: string) => json(`/api/sessions/${id}`, { method: "DELETE" }),
  interrupt: (id: string, run_id: string, spoken_text: string) =>
    json(`/api/sessions/${id}/interrupt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id, spoken_text }),
    }),
  stt: async (wav: Blob): Promise<string> => {
    const form = new FormData();
    form.append("audio", wav, "speech.wav");
    const r = await json<{ text: string }>("/api/stt", { method: "POST", body: form });
    return r.text;
  },
};
