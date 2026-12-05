"use client";

import { useEffect, useRef, useState } from "react";
import type { VoiceState } from "@/lib/voice";

// Voice mode is presented as a live call: a call bar with who is talking, a timer and a hang-up button.
// The text transcript stays visible below it, so the conversation reads like call captions, not voice notes.
const LABEL: Record<VoiceState, string> = {
  off: "",
  listening: "Listening… just talk",
  "user-speaking": "You're speaking",
  transcribing: "Got it…",
  thinking: "Support is thinking… (talk to interrupt)",
  speaking: "Support is speaking (talk to interrupt)",
};

const mmss = (s: number) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;

export function VoiceBar({ state, analyser, caption, speaking, error, onEnd }: {
  state: VoiceState; analyser: AnalyserNode | null; caption: string; speaking: boolean; error: string; onEnd: () => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [seconds, setSeconds] = useState(0);
  const onCall = state !== "off";

  useEffect(() => {
    if (!onCall) return;
    setSeconds(0);
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [onCall]);

  useEffect(() => {
    if (state === "off") return;
    let raf = 0;
    const data = new Uint8Array(analyser?.fftSize ?? 2048);
    const draw = (t: number) => {
      const c = canvas.current;
      const ctx = c?.getContext("2d");
      if (c && ctx) {
        const { width: w, height: h } = c;
        ctx.clearRect(0, 0, w, h);
        ctx.lineWidth = 2;
        ctx.beginPath();
        if (speaking) {
          // speechSynthesis audio is not routed through Web Audio, so draw a synthetic assistant waveform.
          ctx.strokeStyle = "#a78bfa";
          for (let x = 0; x < w; x++) {
            const env = Math.sin((x / w) * Math.PI);
            const y = h / 2 + env * Math.sin(x / 9 + t / 90) * Math.sin(t / 300 + x / 40) * h * 0.35;
            x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
          }
        } else if (analyser) {
          ctx.strokeStyle = state === "user-speaking" ? "#4ade80" : "#64748b";
          analyser.getByteTimeDomainData(data);
          const step = data.length / w;
          for (let x = 0; x < w; x++) {
            const v = data[Math.floor(x * step)] / 128 - 1;
            const y = h / 2 + v * h * 1.6;
            x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [state, analyser, speaking]);

  if (!onCall) return error ? <div className="call-note">{error}</div> : null;
  return (
    <div className={`callbar ${state}`} role="status">
      <span className="call-dot" aria-hidden />
      <div className="call-info">
        <span className="call-title">On call with Support · {mmss(seconds)}</span>
        <span className="call-state">
          {LABEL[state]}
          {caption && (state === "user-speaking" || state === "transcribing" || state === "listening") && <i className="caption"> “{caption}”</i>}
        </span>
        {error && <span className="error-text">{error}</span>}
      </div>
      <canvas ref={canvas} width={180} height={36} />
      <span className="hint">Headphones recommended</span>
      <button type="button" className="hangup" onClick={onEnd} title="End call">End call</button>
    </div>
  );
}
