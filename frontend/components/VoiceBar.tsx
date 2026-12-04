"use client";

import { useEffect, useRef } from "react";
import type { VoiceState } from "@/lib/voice";

const LABEL: Record<VoiceState, string> = {
  off: "",
  listening: "Listening… just start talking",
  "user-speaking": "Hearing you…",
  transcribing: "Transcribing…",
  thinking: "Working on it… (talk to interrupt)",
  speaking: "Speaking… (talk to interrupt)",
};

export function VoiceBar({ state, analyser, caption, speaking, error }: {
  state: VoiceState; analyser: AnalyserNode | null; caption: string; speaking: boolean; error: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);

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
          ctx.strokeStyle = "#7c5cff";
          for (let x = 0; x < w; x++) {
            const env = Math.sin((x / w) * Math.PI);
            const y = h / 2 + env * Math.sin(x / 9 + t / 90) * Math.sin(t / 300 + x / 40) * h * 0.35;
            x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
          }
        } else if (analyser) {
          ctx.strokeStyle = state === "user-speaking" ? "#16a34a" : "#94a3b8";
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

  if (state === "off" && !error) return null;
  return (
    <div className={`voicebar ${state}`}>
      {state !== "off" && <canvas ref={canvas} width={220} height={44} />}
      <div className="voice-text">
        <span className="voice-state">{LABEL[state]}</span>
        {caption && (state === "user-speaking" || state === "transcribing") && <span className="caption">“{caption}”</span>}
        {error && <span className="error-text">{error}</span>}
      </div>
      {state !== "off" && <span className="hint">Headphones recommended for interruptions</span>}
    </div>
  );
}
