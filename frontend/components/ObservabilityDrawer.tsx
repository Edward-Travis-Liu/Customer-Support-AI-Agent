"use client";

import { useState } from "react";
import type { Span, Totals } from "@/lib/api";

export interface RunTrace {
  id: string;
  user_message: string;
  mode: string;
  outcome: string;
  spans: Span[];
  totals: Totals | null;
  created_at: string;
  live: boolean;
}

const usd = (n: number) => (n < 0.01 ? `$${n.toFixed(5)}` : `$${n.toFixed(3)}`);

export function ObservabilityDrawer({ open, onClose, runs, chaosModes, chaos, setChaos }: {
  open: boolean; onClose: () => void; runs: Record<string, RunTrace>;
  chaosModes: string[]; chaos: string[]; setChaos: (c: string[]) => void;
}) {
  const list = Object.values(runs).sort((a, b) => b.created_at.localeCompare(a.created_at));
  const sum = list.reduce(
    (acc, r) => {
      const t = r.totals;
      if (t) {
        acc.tokens += t.tokens_in + t.tokens_out;
        acc.cost += t.cost_usd;
        acc.llm += t.llm_calls;
      }
      return acc;
    },
    { tokens: 0, cost: 0, llm: 0 },
  );

  return (
    <aside className={`drawer ${open ? "open" : ""}`} aria-hidden={!open}>
      <div className="drawer-head">
        <h2>Observability</h2>
        <button className="ghost" onClick={onClose}>✕</button>
      </div>
      <div className="session-totals">
        <div><b>{list.length}</b><span>turns</span></div>
        <div><b>{sum.llm}</b><span>LLM calls</span></div>
        <div><b>{sum.tokens.toLocaleString()}</b><span>tokens</span></div>
        <div><b>{usd(sum.cost)}</b><span>est. cost*</span></div>
      </div>
      <p className="fine">*List-price estimate; the free tiers used here cost $0.</p>

      <details className="chaos">
        <summary>Failure injection {chaos.length > 0 && <span className="tag warn">{chaos.length} active</span>}</summary>
        {chaosModes.map((m) => (
          <label key={m}>
            <input type="checkbox" checked={chaos.includes(m)} onChange={(e) => setChaos(e.target.checked ? [...chaos, m] : chaos.filter((x) => x !== m))} />
            <code>{m}</code>
          </label>
        ))}
        <p className="fine">Applies to your next messages only.</p>
      </details>

      <div className="runs">
        {list.map((r) => <RunCard key={r.id} run={r} />)}
        {!list.length && <p className="muted">No turns yet.</p>}
      </div>
    </aside>
  );
}

function RunCard({ run }: { run: RunTrace }) {
  const [open, setOpen] = useState(run.live);
  const t = run.totals;
  const maxEnd = Math.max(1, ...run.spans.map((s) => s.start_ms + s.latency_ms));
  return (
    <div className={`run ${run.live ? "live" : ""}`}>
      <button className="run-head" onClick={() => setOpen((o) => !o)}>
        <span className="q">{run.mode === "voice" ? "🎙 " : ""}{run.user_message}</span>
        <span className={`tag outcome-${run.outcome}`}>{run.live ? "running" : run.outcome}</span>
      </button>
      {t && (
        <div className="metrics">
          <span>{(t.wall_ms / 1000).toFixed(2)} s total</span>
          <span>LLM {t.llm_calls}× · {(t.llm_ms / 1000).toFixed(2)} s</span>
          <span>{t.tokens_in}→{t.tokens_out} tok</span>
          <span>{usd(t.cost_usd)}</span>
        </div>
      )}
      {open && (
        <ul className="spans">
          {run.spans.map((s) => <SpanRow key={s.id} span={s} scale={maxEnd} />)}
        </ul>
      )}
    </div>
  );
}

function SpanRow({ span, scale }: { span: Span; scale: number }) {
  const [open, setOpen] = useState(false);
  const fell = Array.isArray(span.attempts) && span.attempts.some((a) => a.status !== "ok");
  return (
    <li className={`span ${span.kind} ${span.status}`}>
      <button className="span-head" onClick={() => setOpen((o) => !o)}>
        <span className="name">{span.name}</span>
        <span className="bar"><i style={{ left: `${(span.start_ms / scale) * 100}%`, width: `${Math.max(1, (span.latency_ms / scale) * 100)}%` }} /></span>
        <span className="ms">{span.latency_ms} ms</span>
      </button>
      <div className="span-meta">
        {span.model && <span>{span.provider}/{span.model}</span>}
        {span.tokens_in !== undefined && <span>{span.tokens_in}→{span.tokens_out} tok</span>}
        {span.cost_usd !== undefined && <span>{usd(span.cost_usd)}</span>}
        {fell && <span className="tag warn">fallback: {span.attempts!.map((a) => `${a.provider}:${a.status}`).join(" → ")}</span>}
        {span.error && <span className="error-text">{span.error}</span>}
      </div>
      {open && (
        <pre className="payload">{JSON.stringify({ prompt: span.prompt, input: span.input, output: span.output, attempts: span.attempts }, null, 2)}</pre>
      )}
    </li>
  );
}
