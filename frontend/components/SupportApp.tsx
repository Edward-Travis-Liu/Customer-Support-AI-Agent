"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, streamChat, type AnswerEvent, type Citation, type SessionState, type Span, type StepEvent, type Totals } from "@/lib/api";
import { LiveCaption, Speaker, VoiceEngine, type VoiceState } from "@/lib/voice";
import { MessageList } from "./MessageList";
import { VoiceBar } from "./VoiceBar";
import { ObservabilityDrawer, type RunTrace } from "./ObservabilityDrawer";

export interface UIMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  mode: "chat" | "voice";
  runId?: string;
  pending?: boolean;
  steps: StepEvent[];
  citations?: Citation[];
  outcome?: string;
  confidence?: AnswerEvent["confidence"];
  interrupted?: boolean;
  heardText?: string;
  spokenChars?: number;
  error?: boolean;
  retryText?: string;
}

const uid = () => Math.random().toString(36).slice(2, 10);

function getSessionId(): string {
  let id = localStorage.getItem("support_session");
  if (!id) {
    id = `sess_${crypto.randomUUID().replace(/-/g, "").slice(0, 20)}`;
    localStorage.setItem("support_session", id);
  }
  return id;
}

export default function SupportApp() {
  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [session, setSession] = useState<SessionState | null>(null);
  const [runs, setRuns] = useState<Record<string, RunTrace>>({});
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [chaos, setChaos] = useState<string[]>([]);
  const [meta, setMeta] = useState<Awaited<ReturnType<typeof api.meta>> | null>(null);
  const [backend, setBackend] = useState<"checking" | "up" | "down">("checking");
  const [voiceState, setVoiceState] = useState<VoiceState>("off");
  const [caption, setCaption] = useState("");
  const [voiceError, setVoiceError] = useState("");

  const runRef = useRef<{ runId?: string; controller: AbortController; msgId: string } | null>(null);
  const engineRef = useRef<VoiceEngine | null>(null);
  const speakerRef = useRef<Speaker | null>(null);
  const captionRef = useRef<LiveCaption | null>(null);
  const voiceOnRef = useRef(false);
  const chaosRef = useRef<string[]>([]);
  chaosRef.current = chaos;

  const patchMessage = (id: string, patch: Partial<UIMessage> | ((m: UIMessage) => Partial<UIMessage>)) =>
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...(typeof patch === "function" ? patch(m) : patch) } : m)));

  // ------------------------------------------------------------------ load session (memory survives reloads)
  useEffect(() => {
    const id = getSessionId();
    setSessionId(id);
    speakerRef.current = new Speaker();
    const wake = async (attempt = 0): Promise<void> => {
      try {
        await api.health();
        setBackend("up");
      } catch {
        // Free hosting sleeps when idle; the first request can take ~30-60 s while it wakes up.
        setBackend("down");
        if (attempt < 12) setTimeout(() => void wake(attempt + 1), 5000);
        return;
      }
      api.meta().then(setMeta).catch(() => {});
      const s = await api.session(id);
      setSession(s.state);
      setMessages(
        s.messages.map((m) => ({
          id: uid(),
          role: m.role as UIMessage["role"],
          text: m.content,
          mode: (m.mode as UIMessage["mode"]) ?? "chat",
          runId: m.meta.run_id as string | undefined,
          citations: (m.meta.citations as Citation[]) ?? [],
          outcome: m.meta.outcome as string | undefined,
          interrupted: !!m.meta.interrupted,
          steps: [],
        })),
      );
      const r = await api.runs(id);
      setRuns(Object.fromEntries(r.runs.map((run) => [run.id, { ...run, live: false }])));
    };
    void wake();
  }, []);

  // ------------------------------------------------------------------ one agent turn
  const send = useCallback(
    async (text: string, mode: "chat" | "voice") => {
      const message = text.trim();
      if (!message || !sessionId) return;
      // A new turn supersedes anything in flight or being spoken.
      if (speakerRef.current?.isSpeaking) handleInterruptSpeech();
      runRef.current?.controller.abort();

      const userMsg: UIMessage = { id: uid(), role: "user", text: message, mode, steps: [] };
      const botId = uid();
      setMessages((ms) => [...ms, userMsg, { id: botId, role: "assistant", text: "", mode, pending: true, steps: [] }]);
      const controller = new AbortController();
      runRef.current = { controller, msgId: botId };
      setBusy(true);
      if (mode === "voice") {
        setVoiceState("thinking");
        if (engineRef.current) engineRef.current.assistantBusy = true;
      }
      let answer: AnswerEvent | null = null;
      try {
        await streamChat({ session_id: sessionId, message, mode, chaos: chaosRef.current }, (e) => {
          switch (e.event) {
            case "run":
              runRef.current = { ...runRef.current!, runId: e.data.run_id };
              patchMessage(botId, { runId: e.data.run_id });
              setRuns((r) => ({ ...r, [e.data.run_id]: { id: e.data.run_id, user_message: message, mode, outcome: "running", spans: [], totals: null, created_at: new Date().toISOString(), live: true } }));
              break;
            case "step":
              patchMessage(botId, (m) => {
                const steps = [...m.steps];
                const i = steps.findIndex((s) => s.key === e.data.key);
                if (i >= 0) steps[i] = e.data;
                else steps.push(e.data);
                return { steps };
              });
              break;
            case "trace":
              setRuns((r) => {
                const run = Object.values(r).find((x) => e.data.id.startsWith(x.id + ":"));
                return run ? { ...r, [run.id]: { ...run, spans: [...run.spans, e.data as Span] } } : r;
              });
              break;
            case "answer":
              answer = e.data;
              setSession(e.data.session);
              patchMessage(botId, { text: e.data.text, citations: e.data.citations, outcome: e.data.outcome, confidence: e.data.confidence, pending: false });
              break;
            case "done":
              setRuns((r) => (r[e.data.run_id] ? { ...r, [e.data.run_id]: { ...r[e.data.run_id], outcome: e.data.outcome, totals: e.data.totals as Totals, live: false } } : r));
              break;
            case "error":
              patchMessage(botId, { text: e.data.message, pending: false, error: true, retryText: message });
              break;
          }
        }, controller.signal);
      } catch (err) {
        if ((err as Error).name === "AbortError") {
          patchMessage(botId, (m) => ({ pending: false, interrupted: true, text: m.text || "", steps: m.steps.map((s) => (s.status === "running" ? { ...s, status: "skipped" as const, detail: "cancelled" } : s)) }));
        } else {
          patchMessage(botId, { pending: false, error: true, retryText: message, text: "I couldn't reach the support server. It may be waking up (free hosting sleeps when idle). Please retry in a moment." });
        }
      } finally {
        setBusy(false);
      }

      const final = answer as AnswerEvent | null;
      if (mode === "voice" && voiceOnRef.current && final && !controller.signal.aborted) {
        setVoiceState("speaking");
        speakerRef.current!.speak(
          final.text,
          (chars) => patchMessage(botId, { spokenChars: chars }),
          () => {
            if (engineRef.current) engineRef.current.assistantBusy = false;
            if (voiceOnRef.current) setVoiceState("listening");
          },
        );
      } else if (mode === "voice" && voiceOnRef.current) {
        if (engineRef.current) engineRef.current.assistantBusy = false;
        setVoiceState(engineRef.current?.isUserSpeaking ? "user-speaking" : "listening");
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [sessionId],
  );

  // ------------------------------------------------------------------ interruption handling
  function handleInterruptSpeech() {
    const speaker = speakerRef.current!;
    const heard = speaker.stop();
    const run = runRef.current;
    if (run?.runId) {
      void api.interrupt(sessionId, run.runId, heard).catch(() => {});
      patchMessage(run.msgId, { interrupted: true, heardText: heard });
    }
  }

  const onBargeIn = useCallback(() => {
    if (speakerRef.current?.isSpeaking) {
      handleInterruptSpeech(); // customer talked over the answer: keep only what they heard
    } else if (runRef.current && !runRef.current.controller.signal.aborted) {
      runRef.current.controller.abort(); // customer talked before the answer was ready: cancel the run
    }
    if (engineRef.current) engineRef.current.assistantBusy = false;
    setVoiceState("user-speaking");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  const toggleVoice = async () => {
    if (voiceOnRef.current) {
      voiceOnRef.current = false;
      speakerRef.current?.stop();
      engineRef.current?.stop();
      captionRef.current?.stop();
      engineRef.current = null;
      setVoiceState("off");
      return;
    }
    setVoiceError("");
    const engine = new VoiceEngine({
      onSpeechStart: () => {
        setCaption("");
        setVoiceState("user-speaking");
      },
      onBargeIn: () => onBargeIn(),
      onUtterance: async (wav) => {
        setVoiceState("transcribing");
        try {
          const text = await api.stt(wav);
          setCaption(text);
          if (text && voiceOnRef.current) await send(text, "voice");
          else setVoiceState("listening");
        } catch (e) {
          setVoiceError(`Speech-to-text failed: ${(e as Error).message.slice(0, 120)}. You can keep typing.`);
          setVoiceState("listening");
        }
      },
    });
    try {
      await engine.start();
    } catch (e) {
      setVoiceError(`Microphone unavailable: ${(e as Error).message}`);
      return;
    }
    engineRef.current = engine;
    voiceOnRef.current = true;
    captionRef.current = new LiveCaption((t) => setCaption(t));
    captionRef.current.start();
    setVoiceState("listening");
  };

  const resetSession = async () => {
    speakerRef.current?.stop();
    runRef.current?.controller.abort();
    await api.resetSession(sessionId).catch(() => {});
    localStorage.removeItem("support_session");
    const id = getSessionId();
    setSessionId(id);
    setMessages([]);
    setRuns({});
    setSession(null);
  };

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const t = input;
    setInput("");
    void send(t, "chat");
  };

  return (
    <div className={`layout ${drawerOpen ? "drawer-open" : ""}`}>
      <main className="chat">
        <header className="chat-header">
          <div>
            <h1>Customer Support</h1>
            <p className="sub">
              {session?.verified_customer_id ? (
                <>
                  Verified: <b>{session.customer_name}</b>
                  {session.tier && <span className={`tier tier-${session.tier}`}>{session.tier}</span>}
                  {session.contract_status && <span className="muted"> · {session.contract_status}</span>}
                </>
              ) : (
                <span className="muted">Not verified</span>
              )}
              {backend !== "up" && <span className="warn"> · {backend === "checking" ? "connecting…" : "server waking up…"}</span>}
            </p>
          </div>
          <div className="header-actions">
            {meta && (
              <details className="demo-accounts">
                <summary>Demo accounts</summary>
                <table>
                  <tbody>
                    {meta.demo_customers.map((c) => (
                      <tr key={c.email}>
                        <td>{c.email}</td>
                        <td>PIN {c.pin}</td>
                        <td>{c.tier}{c.billing ? ` (${c.billing})` : ""}</td>
                        <td>{c.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </details>
            )}
            <button className="ghost" onClick={resetSession}>New session</button>
            <button className="ghost" onClick={() => setDrawerOpen((o) => !o)}>{drawerOpen ? "Hide" : "Show"} traces</button>
          </div>
        </header>

        <MessageList messages={messages} onRetry={(t) => void send(t, "chat")} />

        <VoiceBar
          state={voiceState}
          analyser={engineRef.current?.analyser ?? null}
          caption={caption}
          speaking={voiceState === "speaking"}
          error={voiceError}
        />

        <form className="composer" onSubmit={onSubmit}>
          <button type="button" className={`mic ${voiceState !== "off" ? "on" : ""}`} onClick={toggleVoice} title="Toggle voice mode">
            {voiceState === "off" ? "🎙 Voice" : "■ Stop voice"}
          </button>
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={voiceState === "off" ? "Ask about billing, refunds, plans…" : "Speak, or type here"}
            aria-label="Message"
          />
          <button type="submit" disabled={!input.trim() || backend !== "up"}>{busy ? "Send (new turn)" : "Send"}</button>
        </form>
      </main>

      <ObservabilityDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        runs={runs}
        chaosModes={meta?.chaos_modes ?? []}
        chaos={chaos}
        setChaos={setChaos}
      />
    </div>
  );
}
