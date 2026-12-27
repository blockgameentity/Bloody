// Short, dry, quiet micro-foley for Concurrency, Incremental, Refinements, Safety and Shrinking, built from the
// same filtered-air and dropping-sine voice as Click.ts. Every cue renders cleanly
// into a BaseAudioContext so OfflineAudioContext can measure peaks and lengths.
import {sfxAudible, sfxContext, subscribeSfx} from "./bloodSfx"
import {air as playAir, nextHeat, noiseBuffer, panTo, swell, tone} from "./SfxVoice"

export type StreamCue = "launch" | "fail" | "cancel" | "win" | "tick" | "print" | "feed" | "strip" | "error" | "ratchet" | "stop"
export type TickKind = "cached" | "may" | "recheck" | "rerun"

export interface CueOptions {
  /** Subtle stereo position, -1..1 (clamped to ±0.38). */
  pan?: number
  /** Pitch multiplier (default 1). */
  pitch?: number
  /** Relative gain scale 0..1 (default 1). */
  gain?: number
  /** Node state when kind === "tick". */
  tick?: TickKind
  /** Start offset in seconds from ac.currentTime (default 0). */
  at?: number
  /** Optional deterministic seed for noise offset (0..1). */
  seed?: number
}

const air = (ac: BaseAudioContext, out: AudioNode, t: number, from: number, to: number, q: number, length: number, offset: number) =>
  playAir(ac, out, t, from, to, q, length, offset, noiseBuffer(ac, 0.5, 0x517cc1b7))

/** Pure synthesis helper used both at runtime and in OfflineAudioContext verification. */
export function renderCue(ac: BaseAudioContext, kind: StreamCue, opts: CueOptions = {}, out: AudioNode = ac.destination) {
  const loud = Math.max(0, Math.min(1, opts.gain ?? 1))
  if (loud < 0.01) return
  const p = Math.max(0.5, Math.min(2, opts.pitch ?? 1))
  const t = ac.currentTime + Math.max(0, opts.at ?? 0)
  const off = (opts.seed ?? Math.random()) * 0.32
  const dest = panTo(ac, opts.pan ?? 0, out, 0.38, 0.01)

  if (kind === "launch") {
    air(ac, swell(ac, dest, t, 0.072 * loud, 0.008, 0.052), t, 980 * p, 2600 * p, 1.5, 0.052, off)
    tone(ac, swell(ac, dest, t, 0.032 * loud, 0.006, 0.044), t, 170 * p, 300 * p, 0.044)
    return
  }
  if (kind === "fail") {
    // Dry, muted downward tap + tight dampened thud: unmistakably a stop, never a buzzer.
    tone(ac, swell(ac, dest, t, 0.066 * loud, 0.0015, 0.062), t, 185 * p, 82 * p, 0.062)
    tone(ac, swell(ac, dest, t, 0.025 * loud, 0.001, 0.036), t, 310 * p, 148 * p, 0.036)
    air(ac, swell(ac, dest, t, 0.064 * loud, 0.001, 0.026), t, 1450 * p, 620 * p, 2.2, 0.026, off)
    return
  }
  if (kind === "cancel") {
    // Tiny dry snuff as the shockwave cuts a stream off.
    air(ac, swell(ac, dest, t, 0.078 * loud, 0.0009, 0.028), t, 2200 * p, 780 * p, 1.9, 0.028, off)
    tone(ac, swell(ac, dest, t, 0.038 * loud, 0.001, 0.03), t, 460 * p, 200 * p, 0.03)
    return
  }
  if (kind === "win") {
    // Short, crisp, slightly lifted arrival tap (no chime tail or chord).
    air(ac, swell(ac, dest, t, 0.068 * loud, 0.0008, 0.017), t, 4100 * p, 2800 * p, 1.5, 0.017, off)
    tone(ac, swell(ac, dest, t, 0.056 * loud, 0.001, 0.048), t, 960 * p, 1180 * p, 0.048)
    tone(ac, swell(ac, dest, t, 0.02 * loud, 0.0012, 0.036), t, 480 * p, 440 * p, 0.036)
    return
  }
  if (kind === "ratchet") {
    // A pawl drops into the next tooth of a small steel rack.
    air(ac, swell(ac, dest, t, 0.075 * loud, 0.0005, 0.007), t, 4100 * p, 2600 * p, 2.6, 0.007, off)
    tone(ac, swell(ac, dest, t, 0.03 * loud, 0.0006, 0.012), t, 1900 * p, 1500 * p, 0.012)
    air(ac, swell(ac, dest, t + 0.009, 0.05 * loud, 0.0006, 0.012), t + 0.009, 1500 * p, 900 * p, 2.2, 0.012, off)
    return
  }
  if (kind === "stop") {
    // The carriage meets its end stop.
    tone(ac, swell(ac, dest, t, 0.085 * loud, 0.0012, 0.07), t, 168 * p, 92 * p, 0.07)
    air(ac, swell(ac, dest, t, 0.075 * loud, 0.0006, 0.02), t, 1250 * p, 620 * p, 1.8, 0.02, off)
    tone(ac, swell(ac, dest, t + 0.004, 0.02 * loud, 0.0008, 0.05), t + 0.004, 1420 * p, 1380 * p, 0.05)
    return
  }
  if (kind === "error") {
    // Two short low notes, the second one lower.
    for (const [i, hz] of [233, 165].entries()) {
      const s = t + i * 0.095
      tone(ac, swell(ac, dest, s, 0.07 * loud, 0.002, 0.085), s, hz * p, hz * 0.94 * p, 0.085)
      tone(ac, swell(ac, dest, s, 0.026 * loud, 0.002, 0.06), s, hz * 3 * p, hz * 2.8 * p, 0.06)
      air(ac, swell(ac, dest, s, 0.03 * loud, 0.001, 0.016), s, 1300 * p, 700 * p, 2.2, 0.016, off)
    }
    return
  }
  if (kind === "print" || kind === "feed" || kind === "strip") {
    // A small dot-matrix printer. Pins strike the paper, and a stepper motor advances it.
    const pins = (at: number, count: number, gap: number, pitch: number, gain: number) => {
      for (let i = 0; i < count; i++) {
        const s = at + i * gap, bright = i % 3 === 1 ? 1.16 : 1
        air(ac, swell(ac, dest, s, gain * (i ? 1 : 1.25), 0.0006, 0.0075), s, 3300 * pitch * bright, 2500 * pitch, 3.2, 0.0075, (off + i * 0.031) % 0.45)
        tone(ac, swell(ac, dest, s, gain * 0.3, 0.0006, 0.006), s, 1180 * pitch * bright, 900 * pitch, 0.006)
      }
    }
    const motor = (at: number, steps: number, gap: number) => {
      for (let i = 0; i < steps; i++) {
        const s = at + i * gap
        tone(ac, swell(ac, dest, s, 0.03 * loud, 0.001, gap * 0.9), s, (210 + 16 * i) * p, (165 + 16 * i) * p, gap * 0.9)
        air(ac, swell(ac, dest, s, 0.026 * loud, 0.0008, 0.009), s, 1250 * p, 860 * p, 2.4, 0.009, (off + i * 0.047) % 0.45)
      }
    }
    if (kind === "print") pins(t, 5, 0.0085, p, 0.06 * loud)
    else if (kind === "feed") motor(t, 4, 0.017)
    else {
      // The short tape: three quick lines, then the paper runs out.
      for (let i = 0; i < 3; i++) pins(t + i * 0.105, 6, 0.0085, p * (1 + i * 0.07), 0.058 * loud)
      motor(t + 0.32, 7, 0.016)
    }
    return
  }
  // Incremental arrival tick: light paper tap, clearly pitched higher for "rerun" than "recheck".
  const tk = opts.tick ?? "cached"
  if (tk === "rerun") {
    air(ac, swell(ac, dest, t, 0.082 * loud, 0.0007, 0.016), t, 4600 * p, 3400 * p, 2.0, 0.016, off)
    tone(ac, swell(ac, dest, t, 0.052 * loud, 0.0008, 0.028), t, 1340 * p, 1460 * p, 0.028)
  } else if (tk === "recheck") {
    air(ac, swell(ac, dest, t, 0.068 * loud, 0.0007, 0.015), t, 3200 * p, 2300 * p, 1.9, 0.015, off)
    tone(ac, swell(ac, dest, t, 0.042 * loud, 0.0008, 0.024), t, 860 * p, 710 * p, 0.024)
  } else if (tk === "may") {
    air(ac, swell(ac, dest, t, 0.05 * loud, 0.0007, 0.013), t, 2800 * p, 2000 * p, 1.8, 0.013, off)
    tone(ac, swell(ac, dest, t, 0.028 * loud, 0.0008, 0.02), t, 720 * p, 580 * p, 0.02)
  } else {
    air(ac, swell(ac, dest, t, 0.038 * loud, 0.0007, 0.012), t, 2400 * p, 1750 * p, 1.7, 0.012, off)
    tone(ac, swell(ac, dest, t, 0.02 * loud, 0.0008, 0.017), t, 590 * p, 470 * p, 0.017)
  }
}

const MIN_GAP_MS: Record<StreamCue, number> = {
  launch: 48,
  fail: 70,
  cancel: 26,
  win: 70,
  tick: 24,
  print: 44,
  feed: 90,
  strip: 400,
  error: 160,
  ratchet: 26,
  stop: 180,
}
const lastCue: Record<StreamCue, number> = {launch: -1e9, fail: -1e9, cancel: -1e9, win: -1e9, tick: -1e9, print: -1e9, feed: -1e9, strip: -1e9, error: -1e9, ratchet: -1e9, stop: -1e9}
let heat = 0
let lastAny = -1e9
// Live cues share one output, so muting also cuts the notes already scheduled.
let bus: GainNode | undefined
if (typeof window !== "undefined") subscribeSfx(() => {
  if (sfxAudible()) return
  bus?.disconnect()
  bus = undefined
})

/** Call strictly inside a user click, tap, or key handler before starting an audible run. */
export function unlockStreamSfx(): boolean {
  if (!sfxAudible()) return false
  const ac = sfxContext()
  if (!ac) return false
  if (ac.state === "suspended") ac.resume().catch(() => {})
  return true
}

/** Play a rate-limited cue only when armed by a user gesture, audible, and on screen. */
export function playStreamCue(kind: StreamCue, opts: CueOptions, armed: boolean, visible: boolean) {
  if (!armed || !visible || typeof document === "undefined" || document.hidden || !sfxAudible()) return
  const ac = sfxContext()
  if (!ac) return
  if (ac.state !== "running") {
    // The first gesture on the page also starts the audio. Wait for it, but never play late.
    const asked = performance.now()
    void ac.resume().then(() => {
      if (ac.state === "running" && performance.now() - asked < 200) playStreamCue(kind, opts, armed, visible)
    }, () => {})
    return
  }
  const now = performance.now()
  if (now - lastCue[kind] < MIN_GAP_MS[kind]) return
  lastCue[kind] = now
  heat = nextHeat(heat, lastAny, now, 700, 0.09)
  lastAny = now
  const damp = 1 - 0.65 * Math.max(0, heat - 0.35)
  if (damp < 0.15) return
  if (!bus) { bus = ac.createGain(); bus.connect(ac.destination) }
  renderCue(ac, kind, {...opts, gain: (opts.gain ?? 1) * damp}, bus)
}
