// Voice pipeline, built from explicit parts instead of a black-box realtime API:
//
//   mic -> AudioWorklet (PCM frames) -> energy VAD with adaptive noise floor -> utterance (WAV, 16 kHz)
//       -> backend /api/stt (Whisper) -> same agent as chat (mode=voice) -> browser speechSynthesis
//
// Barge-in: the VAD keeps running while the assistant is thinking or speaking, with a *higher* threshold
// (to reject the assistant's own voice leaking from speakers). It is two-stage so a cough doesn't cut the
// answer off: ~120 ms of speech silences TTS at once (onBargeInTentative); ~450 ms of voiced speech confirms it
// (onBargeIn: drop the rest of the answer and report how much was heard); a short burst followed by silence
// resumes playback from the interrupted word (onBargeInCancel).

export type VoiceState = "off" | "listening" | "user-speaking" | "transcribing" | "thinking" | "speaking";

interface VoiceCallbacks {
  onUtterance: (wav: Blob) => void;
  onBargeIn: () => void;
  onBargeInTentative?: () => void;
  onBargeInCancel?: () => void;
  onSpeechStart?: () => void;
  onNoise?: () => void; // speech started but was too short to be a turn (cough, click)
}

const TARGET_RATE = 16000;
const FRAME_MS = 1024 / 48; // ~21 ms at 48 kHz (recomputed from the real sample rate)

export class VoiceEngine {
  analyser: AnalyserNode | null = null;
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private frames: Float32Array[] = [];
  private preRoll: Float32Array[] = [];
  private noiseFloor = 0.005;
  private speaking = false;
  private speechFrames = 0;
  private silenceFrames = 0;
  private voicedFrames = 0;
  private pendingBargeIn = false;
  private frameMs = FRAME_MS;
  /** While the assistant is busy, speech must be louder and longer to count (echo rejection). */
  assistantBusy = false;
  paused = false;

  constructor(private cb: VoiceCallbacks) {}

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    this.ctx = new AudioContext();
    await this.ctx.audioWorklet.addModule("/pcm-capture-worklet.js");
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 2048;
    source.connect(this.analyser);
    this.node = new AudioWorkletNode(this.ctx, "pcm-capture");
    this.node.port.onmessage = (e: MessageEvent<Float32Array>) => this.onFrame(e.data);
    source.connect(this.node);
    this.frameMs = (1024 / this.ctx.sampleRate) * 1000;
  }

  stop() {
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.ctx = this.stream = this.node = this.analyser = null;
    this.frames = [];
    this.speaking = this.pendingBargeIn = false;
  }

  private onFrame(frame: Float32Array) {
    if (this.paused) return;
    let sum = 0;
    for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
    const rms = Math.sqrt(sum / frame.length);

    // Thresholds: normal turn-taking vs barge-in while the assistant talks.
    // The noise floor is frozen while the assistant is busy (see below), so its own voice leaking into the mic
    // can't raise the bar a real interruption has to clear.
    const threshold = this.assistantBusy ? Math.max(this.noiseFloor * 4, 0.02) : Math.max(this.noiseFloor * 3, 0.012);
    const startFrames = Math.ceil((this.assistantBusy ? 120 : 90) / this.frameMs);
    // 1.4 s of silence ends a turn, so "um..." or a short pause mid-sentence doesn't hand the turn over
    // (and an utterance that still ends mid-sentence is merged with the next one in SupportApp).
    const endFrames = Math.ceil(1400 / this.frameMs);
    const isSpeech = rms > threshold;

    if (!this.speaking) {
      // Adapt to room noise only while the assistant is quiet: adapting to its TTS echo made barge-in take seconds.
      if (!isSpeech && !this.assistantBusy) this.noiseFloor = this.noiseFloor * 0.97 + rms * 0.03;
      this.preRoll.push(frame);
      if (this.preRoll.length > Math.ceil(300 / this.frameMs)) this.preRoll.shift();
      this.speechFrames = isSpeech ? this.speechFrames + 1 : 0;
      if (this.speechFrames >= startFrames) {
        this.speaking = true;
        this.silenceFrames = 0;
        this.voicedFrames = this.speechFrames;
        this.frames = [...this.preRoll];
        this.preRoll = [];
        if (this.assistantBusy) {
          this.pendingBargeIn = true; // pause first, decide once we know it's sustained speech
          this.cb.onBargeInTentative?.();
        } else this.cb.onSpeechStart?.();
      }
      return;
    }

    this.frames.push(frame);
    this.silenceFrames = isSpeech ? 0 : this.silenceFrames + 1;
    if (isSpeech) this.voicedFrames++;
    if (this.pendingBargeIn) {
      if (this.voicedFrames * this.frameMs >= 450) {
        this.pendingBargeIn = false; // real speech: interrupt for good
        this.cb.onBargeIn();
        this.cb.onSpeechStart?.();
      } else if (this.silenceFrames * this.frameMs >= 300) {
        this.pendingBargeIn = false; // cough / click / short noise: resume and forget it
        this.speaking = false;
        this.speechFrames = 0;
        this.frames = [];
        this.cb.onBargeInCancel?.();
      }
      return;
    }
    const tooLong = this.frames.length * this.frameMs > 15000;
    if (this.silenceFrames >= endFrames || tooLong) {
      this.speaking = false;
      this.speechFrames = 0;
      const voicedMs = this.voicedFrames * this.frameMs; // only frames above the threshold count
      const audio = this.frames;
      this.frames = [];
      if (voicedMs >= 450 && this.ctx) this.cb.onUtterance(encodeWav(audio, this.ctx.sampleRate));
      else this.cb.onNoise?.();
    }
  }

  get isUserSpeaking() {
    return this.speaking;
  }
}

function encodeWav(frames: Float32Array[], inputRate: number): Blob {
  const length = frames.reduce((n, f) => n + f.length, 0);
  const merged = new Float32Array(length);
  let o = 0;
  for (const f of frames) {
    merged.set(f, o);
    o += f.length;
  }
  // Downsample by averaging (adequate for speech; keeps uploads ~4x smaller than 48 kHz).
  const ratio = inputRate / TARGET_RATE;
  const outLen = Math.floor(merged.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(merged.length, Math.floor((i + 1) * ratio));
    let acc = 0;
    for (let j = start; j < end; j++) acc += merged[j];
    const s = Math.max(-1, Math.min(1, acc / Math.max(1, end - start)));
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const buffer = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buffer);
  const write = (off: number, s: string) => [...s].forEach((c, i) => view.setUint8(off + i, c.charCodeAt(0)));
  write(0, "RIFF");
  view.setUint32(4, 36 + pcm.length * 2, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, TARGET_RATE, true);
  view.setUint32(28, TARGET_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, pcm.length * 2, true);
  new Int16Array(buffer, 44).set(pcm);
  return new Blob([buffer], { type: "audio/wav" });
}

/** Text for speech: drop citation markers and markdown. */
export function speakable(text: string): string {
  return text
    .replace(/\[[a-z0-9-]+[#@][a-z0-9-]+\]/g, "")
    .replace(/[*_`#>]/g, "")
    .replace(/\s+([.,!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
}

/**
 * Speaks text sentence by sentence and tracks how many characters were actually spoken, so an
 * interruption can be recorded precisely ("the customer heard up to here").
 */
export class Speaker {
  private spokenUpTo = 0;
  private text = "";
  private active = false;
  private held = false;
  private gen = 0; // utterances from a cancelled generation must not update progress or fire onEnd
  private onProgress: (spoken: number) => void = () => {};
  private onEnd: () => void = () => {};

  speak(text: string, onProgress: (spoken: number) => void, onEnd: () => void) {
    this.stop();
    this.text = speakable(text);
    this.spokenUpTo = 0;
    this.onProgress = onProgress;
    this.onEnd = onEnd;
    this.active = true;
    this.speakFrom(0);
  }

  private speakFrom(start: number) {
    const gen = ++this.gen;
    const rest = this.text.slice(start);
    const sentences = rest.match(/[^.!?]+[.!?]*\s*/g) ?? [rest];
    let offset = start;
    sentences.forEach((sentence, i) => {
      const u = new SpeechSynthesisUtterance(sentence);
      const base = offset;
      u.rate = 1.05;
      u.onboundary = (e) => {
        if (gen !== this.gen) return;
        this.spokenUpTo = Math.max(this.spokenUpTo, base + e.charIndex);
        this.onProgress(this.spokenUpTo);
      };
      u.onerror = () => u.onend?.(new Event("end") as SpeechSynthesisEvent); // no voice / blocked: don't hang
      u.onend = () => {
        if (gen !== this.gen) return; // cancelled by hold()/stop(): this sentence was NOT fully heard
        this.spokenUpTo = base + sentence.length;
        this.onProgress(this.spokenUpTo);
        if (i === sentences.length - 1 && this.active) {
          this.active = false;
          this.onEnd();
        }
      };
      offset += sentence.length;
      speechSynthesis.speak(u);
    });
  }

  /** Silence playback right away but keep the answer, in case the "interruption" was just a cough.
   *  (cancel + re-speak instead of speechSynthesis.pause(), which is unreliable across browsers/voices.) */
  hold() {
    if (!this.active || this.held) return;
    this.held = true;
    this.gen++;
    speechSynthesis.cancel();
  }

  /** It was only noise: continue from the start of the word we stopped in. */
  resume() {
    if (!this.active || !this.held) return;
    this.held = false;
    const from = this.text.lastIndexOf(" ", this.spokenUpTo) + 1;
    this.speakFrom(Math.max(0, from));
  }

  /** Stop speaking; returns the text the customer actually heard. */
  stop(): string {
    const wasActive = this.active;
    this.active = this.held = false;
    this.gen++;
    speechSynthesis.cancel();
    return wasActive ? this.text.slice(0, this.spokenUpTo).trim() : this.text;
  }

  get isSpeaking() {
    return this.active;
  }

  get spokenText() {
    return this.text.slice(0, this.spokenUpTo);
  }

  get fullText() {
    return this.text;
  }
}

/** True when a transcript is just the assistant's own voice picked up by the mic (speaker echo):
 *  nearly all of its words appear, in order, inside what the assistant was saying. */
export function isEcho(transcript: string, assistantText: string): boolean {
  const norm = (t: string) => t.toLowerCase().replace(/[^a-z0-9' ]+/g, " ").trim();
  const words = norm(transcript).split(/\s+/).filter(Boolean);
  if (words.length < 4 || !assistantText) return false; // "yes to confirm" may be a real reply
  const said = ` ${norm(assistantText).replace(/\s+/g, " ")} `;
  // STT often garbles the first/last word of a clipped fragment ("They'll" -> "I'll"), so also try without them.
  const cuts = [words, words.slice(1), words.slice(0, -1), words.slice(1, -1)].filter((w) => w.length >= 4);
  return cuts.some((w) => said.includes(` ${w.join(" ")} `));
}

/** Optional live caption while the user speaks (Chrome/Edge Web Speech API). Display only: the
 *  authoritative transcript comes from Whisper, which is more accurate and works in every browser. */
export class LiveCaption {
  private rec: any = null;
  constructor(private onText: (t: string) => void) {
    const Ctor = (globalThis as any).SpeechRecognition ?? (globalThis as any).webkitSpeechRecognition;
    if (!Ctor) return;
    this.rec = new Ctor();
    this.rec.continuous = true;
    this.rec.interimResults = true;
    this.rec.lang = "en-US";
    this.rec.onresult = (e: any) => {
      let t = "";
      for (let i = e.resultIndex; i < e.results.length; i++) t += e.results[i][0].transcript;
      this.onText(t);
    };
    this.rec.onend = () => {
      if (this.running) try { this.rec.start(); } catch { /* already started */ }
    };
  }
  private running = false;
  get supported() {
    return !!this.rec;
  }
  start() {
    if (!this.rec || this.running) return;
    this.running = true;
    try { this.rec.start(); } catch { /* ignore */ }
  }
  stop() {
    this.running = false;
    try { this.rec?.stop(); } catch { /* ignore */ }
  }
}
