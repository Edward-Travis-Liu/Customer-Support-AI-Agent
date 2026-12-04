"use client";

import { useState } from "react";
import type { StepEvent } from "@/lib/api";

const ICON: Record<string, string> = { running: "", done: "✓", failed: "✕", refused: "⊘", skipped: "–" };

export function StepTimeline({ steps, collapsed }: { steps: StepEvent[]; collapsed: boolean }) {
  const [open, setOpen] = useState(false);
  const show = !collapsed || open;
  const failures = steps.filter((s) => s.status === "failed" || s.status === "refused").length;
  return (
    <div className="steps">
      {collapsed && (
        <button className="link small" onClick={() => setOpen((o) => !o)}>
          {open ? "▾" : "▸"} {steps.length} steps{failures ? ` · ${failures} recovered/refused` : ""}
        </button>
      )}
      {show && (
        <ul>
          {steps.map((s) => (
            <li key={s.key} className={`step ${s.status}`}>
              <span className="icon">{s.status === "running" ? <span className="spinner" /> : ICON[s.status]}</span>
              <span className="label">{s.label}</span>
              {s.detail && <span className="detail">{s.detail}</span>}
              {s.latency_ms !== undefined && <span className="ms">{s.latency_ms} ms</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
