"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, streamChat, type AnswerEvent, type Citation, type SessionState, type Span, type StepEvent, type Totals } from "@/lib/api";
import { isEcho, LiveCaption, Speaker, VoiceEngine, type VoiceState } from "@/lib/voice";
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

// Every page load is a fresh session: reviewers sharing the public URL never see each other's chats, and the
// backend gives each session its own copy of the demo accounts. (Memory still spans chat and voice within it.)
// A transcript that stops mid-sentence ("I have provided the", "I was") is held briefly and merged with the
// next utterance, so a thinking pause doesn't split one request into fragments the agent can't understand.
const TRAILING_WORDS = new Set(["the", "a", "an", "to", "of", "and", "or", "but", "so", "because", "i", "i'm", "was", "is",
  "am", "are", "were", "my", "your", "in", "on", "for", "with", "that", "have", "has", "had", "be", "it's", "if", "um", "uh"]);
function looksUnfinished(text: string): boolean {
  const t = text.trim();
  if (/(,|\.\.\.|…|-)$/.test(t)) return true;
  const last = t.toLowerCase().replace(/[.?!]+$/, "").split(/\s+/).pop() ?? "";
  return TRAILING_WORDS.has(last) || !/[.?!]$/.test(t);
}
const MERGE_WAIT_MS = 2500;

const newSessionId = () => `sess_${crypto.randomUUID().replace(/-/g, "").slice(0, 20)}`;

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
  const [demoPanel, setDemoPanel] = useState<"accounts" | "tickets" | null>(null); // one popover at a time

  const lastUtteranceRef = useRef({ text: "", at: 0 });
  const heldTextRef = useRef("");                       // unfinished transcript waiting for its continuation
  const heldTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const startingVoiceRef = useRef(false);
  const runRef = useRef<{ runId?: string; controller: AbortController; msgId: string } | null>(null);
  const engineRef = useRef<VoiceEngine | null>(null);
  const speakerRef = useRef<Speaker | null>(null);
  const captionRef = useRef<LiveCaption | null>(null);
  const voiceOnRef = useRef(false);
  const chaosRef = useRef<string[]>([]);
  chaosRef.current = chaos;

  const patchMessage = (id: string, patch: Partial<UIMessage> | ((m: UIMessage) => Partial<UIMessage>)) =>
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...(typeof patch === "function" ? patch(m) : patch) } : m)));

  // ------------------------------------------------------------------ new session on every visit
  useEffect(() => {
    setSessionId(newSessionId());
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
            if (final.end_voice) stopVoice(); // "stop the voice" / "that's all": switch the mic off after the reply
            else if (voiceOnRef.current) setVoiceState("listening");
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
    }
    // If the answer is still being prepared, the run is not cancelled here: a cough or "um" would otherwise leave an
    // empty "interrupted" bubble. send() cancels it only when a real new utterance is transcribed.
    if (engineRef.current) engineRef.current.assistantBusy = false;
    setVoiceState("user-speaking");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  function clearHeld() {
    if (heldTimerRef.current) clearTimeout(heldTimerRef.current);
    heldTimerRef.current = null;
  }

  function flushHeld() {
    clearHeld();
    const text = heldTextRef.current;
    heldTextRef.current = "";
    if (text && voiceOnRef.current) void send(text, "voice");
  }

  function stopVoice(notice = "") {
    clearHeld();
    heldTextRef.current = "";
    voiceOnRef.current = false;
    speakerRef.current?.stop();
    engineRef.current?.stop();
    captionRef.current?.stop();
    engineRef.current = null;
    setVoiceState("off");
    setVoiceError(notice);
  }

  // Voice switches itself off after 60 s of quiet listening (any speech or reply restarts the clock).
  useEffect(() => {
    if (voiceState !== "listening") return;
    const timer = setTimeout(() => stopVoice("Call ended after 60 seconds of silence. Press 📞 Call to talk again."), 60_000);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voiceState]);

  const toggleVoice = async () => {
    if (startingVoiceRef.current) return; // a second click while the mic is opening would start a second engine
    if (voiceOnRef.current) {
      stopVoice();
      return;
    }
    setVoiceError("");
    const engine = new VoiceEngine({
      onSpeechStart: () => {
        clearHeld(); // they're still talking: keep the held fragment and wait for the rest
        setCaption(heldTextRef.current ? `${heldTextRef.current} …` : "");
        setVoiceState("user-speaking");
      },
      onBargeIn: () => onBargeIn(),
      onBargeInTentative: () => speakerRef.current?.hold(), // go quiet at once while we check it's real speech
      onBargeInCancel: () => speakerRef.current?.resume(),
      onNoise: () => {
        setVoiceState((v) => (v === "user-speaking" ? "listening" : v));
        if (heldTextRef.current && !heldTimerRef.current) heldTimerRef.current = setTimeout(flushHeld, MERGE_WAIT_MS);
      },
      onUtterance: async (wav) => {
        setVoiceState("transcribing");
        try {
          const text = (await api.stt(wav)).trim();
          setCaption(text);
          // The same transcript twice within a few seconds is one utterance delivered twice, not a new turn.
          const last = lastUtteranceRef.current;
          const duplicate = !!text && last.text.toLowerCase() === text.toLowerCase() && Date.now() - last.at < 4000;
          if (text) lastUtteranceRef.current = { text, at: Date.now() };
          // The mic picked up the assistant's own voice (speakers, no headphones): not a customer turn.
          const echo = isEcho(text, speakerRef.current?.fullText ?? "");
          if (text && !duplicate && !echo && voiceOnRef.current) {
            const combined = `${heldTextRef.current} ${text}`.trim();
            clearHeld();
            if (looksUnfinished(combined)) {
              heldTextRef.current = combined; // wait briefly for the rest of the sentence
              setCaption(`${combined} …`);
              setVoiceState("listening");
              heldTimerRef.current = setTimeout(flushHeld, MERGE_WAIT_MS);
            } else {
              heldTextRef.current = "";
              await send(combined, "voice");
            }
          } else {
            if (heldTextRef.current && !heldTimerRef.current) heldTimerRef.current = setTimeout(flushHeld, MERGE_WAIT_MS);
            setVoiceState("listening");
          }
        } catch (e) {
          setVoiceError(`Speech-to-text failed: ${(e as Error).message.slice(0, 120)}. You can keep typing.`);
          setVoiceState("listening");
        }
      },
    });
    startingVoiceRef.current = true;
    try {
      await engine.start();
    } catch (e) {
      setVoiceError(`Microphone unavailable: ${(e as Error).message}`);
      return;
    } finally {
      startingVoiceRef.current = false;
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
    if (voiceOnRef.current) stopVoice();
    setSessionId(newSessionId());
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
              <>
                <details className="demo-accounts" open={demoPanel === "accounts"}>
                  <summary onClick={(e) => { e.preventDefault(); setDemoPanel((p) => (p === "accounts" ? null : "accounts")); }}>
                    Demo accounts
                  </summary>
                  <div className="demo-pop">
                    <p className="fine">
                      Test customers. Changes you make (refunds, plan changes, cancellations) last for this session only;
                      every new visit starts from this same data.
                    </p>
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
                  </div>
                </details>
                {!!meta.demo_tickets?.length && (
                  <details className="demo-accounts" open={demoPanel === "tickets"}>
                    <summary onClick={(e) => { e.preventDefault(); setDemoPanel((p) => (p === "tickets" ? null : "tickets")); }}>
                      Demo tickets
                    </summary>
                    <div className="demo-pop">
                      <p className="fine">Sample support tickets for the demo accounts. Tickets are kept across sessions.</p>
                      <table>
                        <tbody>
                          {meta.demo_tickets.map((t) => (
                            <tr key={t.id}>
                              <td>{t.id}</td>
                              <td>{t.email}</td>
                              <td>{t.status}{t.resumable ? " · resumable action" : ""}</td>
                              <td>{t.summary}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                )}
              </>
            )}
            <button className="ghost" onClick={resetSession}>New session</button>
            <button className="ghost" onClick={() => setDrawerOpen((o) => !o)}>{drawerOpen ? "Hide" : "Show"} traces</button>
          </div>
        </header>

        <VoiceBar
          state={voiceState}
          analyser={engineRef.current?.analyser ?? null}
          caption={caption}
          speaking={voiceState === "speaking"}
          error={voiceError}
          onEnd={() => stopVoice()}
        />

        <MessageList messages={messages} onRetry={(t) => void send(t, "chat")} />

        <form className="composer" onSubmit={onSubmit}>
          {voiceState === "off" && (
            <button type="button" className="mic" onClick={toggleVoice} title="Start a voice call">📞 Call</button>
          )}
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={voiceState === "off" ? "Ask about billing, refunds, plans…" : "On a call: talk, or type here"}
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
