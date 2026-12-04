"use client";

import { Fragment, useEffect, useRef } from "react";
import type { UIMessage } from "./SupportApp";
import { StepTimeline } from "./StepTimeline";

const CITE_RE = /\[([a-z0-9-]+[#@][a-z0-9-]+)\]/g;

function renderWithCitations(text: string, ids: string[]) {
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(CITE_RE)) {
    parts.push(text.slice(last, m.index));
    const n = ids.indexOf(m[1]) + 1;
    parts.push(<sup key={m.index} className="cite" title={m[1]}>{n || "?"}</sup>);
    last = (m.index ?? 0) + m[0].length;
  }
  parts.push(text.slice(last));
  return parts;
}

const OUTCOME_LABEL: Record<string, string> = {
  escalated: "Escalated to human",
  clarify: "Asked to clarify",
  out_of_scope: "Out of scope",
  blocked: "Blocked by guardrail",
  degraded: "Degraded mode",
  interrupted: "Interrupted",
};

export function MessageList({ messages, onRetry }: { messages: UIMessage[]; onRetry: (text: string) => void }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  if (!messages.length) {
    return (
      <div className="messages empty">
        <div className="welcome">
          <h2>Hi! I'm the customer support assistant.</h2>
          <p>Ask a policy question, or verify with your email and PIN to manage your plan. Try:</p>
          <ul>
            <li>"What's your refund policy for annual Pro plans?"</li>
            <li>"I'm alice@example.com, PIN 1234. Can I get a refund for my last charge?"</li>
            <li>"Do you offer a student discount?" (not covered: it asks you to clarify once, then escalates)</li>
          </ul>
        </div>
      </div>
    );
  }

  return (
    <div className="messages">
      {messages.map((m) => {
        const citeIds = (m.citations ?? []).map((c) => c.id);
        return (
          <div key={m.id} className={`msg ${m.role}`}>
            <div className="bubble">
              {m.mode === "voice" && <span className="mode-badge" title="voice turn">🎙</span>}
              {m.role === "assistant" && m.steps.length > 0 && <StepTimeline steps={m.steps} collapsed={!m.pending} />}
              {m.pending && !m.text && <span className="typing"><i /><i /><i /></span>}
              {m.text && (
                <p className={m.error ? "error-text" : ""}>
                  {m.interrupted && m.heardText !== undefined ? (
                    <>
                      <span>{m.heardText}</span>
                      <span className="unheard">{m.text.replace(CITE_RE, "").slice(m.heardText.length)}</span>
                    </>
                  ) : m.mode === "voice" && m.spokenChars !== undefined && m.role === "assistant" ? (
                    <SpokenText text={m.text} chars={m.spokenChars} />
                  ) : (
                    renderWithCitations(m.text, citeIds)
                  )}
                </p>
              )}
              {m.interrupted && <span className="tag warn">interrupted{m.heardText !== undefined ? " (only the highlighted part was heard)" : ""}</span>}
              {m.outcome && OUTCOME_LABEL[m.outcome] && <span className={`tag outcome-${m.outcome}`}>{OUTCOME_LABEL[m.outcome]}</span>}
              {m.confidence?.grounded && <span className="tag ok">grounded</span>}
              {m.error && m.retryText && <button className="link" onClick={() => onRetry(m.retryText!)}>Retry</button>}
              {!!m.citations?.length && (
                <ol className="sources">
                  {m.citations.map((c) => (
                    <li key={c.id}><span title={c.id}>{c.source}</span></li>
                  ))}
                </ol>
              )}
            </div>
          </div>
        );
      })}
      <div ref={end} />
    </div>
  );
}

function SpokenText({ text, chars }: { text: string; chars: number }) {
  const clean = text.replace(CITE_RE, "").replace(/\s+([.,!?])/g, "$1").replace(/\s{2,}/g, " ").trim();
  return (
    <Fragment>
      <span className="spoken">{clean.slice(0, chars)}</span>
      <span className="unspoken">{clean.slice(chars)}</span>
    </Fragment>
  );
}
