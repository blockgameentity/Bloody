/**
 * Procedural UI micro-foley for blood-lang.org:
 *  - Short tactile UI cues (buttons, tabs, links, copy, drop): a soft paper press rendered
 *    offline at 48 kHz with nothing below 300 Hz (SfxVoice.ts, routed under "Paper press").
 *  - Kawaii Mode toy-box cues (including "pop"), synthesized on the same AudioContext when
 *    `data-hemo-mode="1"` is set.
 */

import { nextHeat, playPaper, type Paper } from "./SfxVoice"

export type SfxKind = "tab" | "copy" | "drop" | "tick" | "star" | "pop"

const MUTE_KEY = "blood:sfx-muted"

let ctx: AudioContext | null = null
const lastByKind: Record<SfxKind, number> = { tab: 0, copy: 0, drop: 0, tick: 0, star: 0, pop: 0 }
/** When the last cue sounded, so the page-wide click listener (Click.ts) never adds a second one. */
let cueAt = -1e9

let muted = false
const subs = new Set<() => void>()

if (typeof window !== "undefined") {
  try {
    muted = window.localStorage.getItem(MUTE_KEY) === "1"
  } catch {}
}

export function isSfxMuted(): boolean { return muted }

/** Whether anything may sound at all: not muted, and no reduced-motion preference. */
export function sfxAudible(): boolean {
  return typeof window !== "undefined" && !muted && !reducedMotion()
}

/** The page's one AudioContext, made on demand. Ask inside a user gesture, as playSfx does. */
export function sfxContext(): AudioContext | null { return ensureCtx() }

let tabHushUntil = 0
let tabGainScale = 1

export function setTabSfxGain(gain: number): void {
  tabGainScale = Math.max(0, Math.min(1, gain))
}
/**
 * Keep the next tab click silent for a moment. The arrow-key groove (bloodGroove.ts) plays a
 * note of its riff for each tab it steps, in place of the click.
 */
export function hushTabSfx(ms = 90): void {
  if (typeof performance !== "undefined") tabHushUntil = performance.now() + ms
}
export function subscribeSfx(fn: () => void): () => void {
  subs.add(fn)
  return () => { subs.delete(fn) }
}
export function toggleSfxMuted(): boolean {
  muted = !muted
  try { window.localStorage.setItem(MUTE_KEY, muted ? "1" : "0") } catch {}
  for (const fn of subs) fn()
  if (!muted) playSfx("tab", 2)
  return muted
}

function reducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true
}

// Opening the audio device can block for 150 ms. Do it once the page is idle,
// not inside the first click. It stays suspended until someone plays a sound.
if (sfxAudible()) {
  const warm = () => { if (sfxAudible()) ensureCtx() }
  const idle = () => typeof window.requestIdleCallback === "function"
    ? window.requestIdleCallback(warm, { timeout: 2000 })
    : window.setTimeout(warm, 600)
  if (typeof document !== "undefined" && document.readyState === "complete") idle()
  else window.addEventListener("load", idle, { once: true })
}

function ensureCtx(): AudioContext | null {
  if (typeof window === "undefined") return null
  if (!ctx) {
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!Ctor) return null
    try { ctx = new Ctor() } catch { return null }
  }
  return ctx
}

/* ------------------------------------------------------------------ Kawaii Mode voices */

/**
 * Kawaii Mode (hemoKawaiiMode.ts sets `data-hemo-mode="1"`) swaps the paper-press cues for bright,
 * soft toy-box ones, synthesized right here on the same AudioContext, and owns the "pop" cue.
 * The dark sheet never reaches this code.
 */
const kawaiiOn = (): boolean => typeof document !== "undefined" && document.documentElement.dataset.hemoMode === "1"

/** Japanese-flavoured major pentatonic from C5: each tab owns a note, so ← → walks a scale. */
const KAWAII_SCALE = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66, 1318.51, 1567.98, 1760.0] as const
const NOTE = { C6: 1046.5, E6: 1318.51, G6: 1567.98, B6: 1975.53, D7: 2349.32 } as const
const GLOCK = [NOTE.E6, NOTE.G6, NOTE.B6, NOTE.D7] as const

/** Round-robin cursor for unindexed Kawaii Mode tab and pop cues. */
let kawaiiRr = 0
let kawaiiBus: { ac: AudioContext; in: GainNode } | null = null

/** One soft bus for every kawaii voice: a gentle high shelf trim and a limiter so stacks never clip. */
function kawaiiOut(ac: AudioContext): GainNode {
  if (kawaiiBus?.ac === ac) return kawaiiBus.in
  const input = ac.createGain()
  const shelf = ac.createBiquadFilter()
  shelf.type = "highshelf"
  shelf.frequency.value = 5200
  shelf.gain.value = -6
  const limit = ac.createDynamicsCompressor()
  limit.threshold.value = -10
  limit.knee.value = 6
  limit.ratio.value = 8
  limit.attack.value = 0.002
  limit.release.value = 0.08
  input.connect(shelf).connect(limit).connect(ac.destination)
  kawaiiBus = { ac, in: input }
  return input
}

/** One sine (or triangle) partial: a 2–3 ms attack, then an exponential fall to silence at `at + dur`. */
function partial(ac: AudioContext, out: AudioNode, at: number, hz: number, peak: number, dur: number,
  opts?: { type?: OscillatorType; toHz?: number; glide?: number; from?: number }): void {
  const osc = ac.createOscillator()
  const g = ac.createGain()
  osc.type = opts?.type ?? "sine"
  osc.frequency.setValueAtTime(hz * (opts?.from ?? 1), at)
  if (opts?.from !== undefined) osc.frequency.exponentialRampToValueAtTime(hz, at + 0.018)
  if (opts?.toHz !== undefined) osc.frequency.exponentialRampToValueAtTime(opts.toHz, at + (opts.glide ?? dur))
  g.gain.setValueAtTime(0.0001, at)
  g.gain.linearRampToValueAtTime(peak, at + 0.0025)
  g.gain.exponentialRampToValueAtTime(0.0001, at + dur)
  osc.connect(g).connect(out)
  osc.start(at)
  osc.stop(at + dur + 0.02)
  osc.onended = () => { osc.disconnect(); g.disconnect() }
}

function kawaiiVoice(ac: AudioContext, kind: SfxKind, index: number | undefined, scale: number): void {
  const out = kawaiiOut(ac)
  const t = ac.currentTime + 0.002
  const s = scale
  switch (kind) {
    case "tab": {
      // Kalimba / marimba chime: warm sine with a tiny strike-drop, a soft 3x bell, a breath of 2x.
      const i = index ?? (kawaiiRr++ % KAWAII_SCALE.length)
      const hz = KAWAII_SCALE[((i % KAWAII_SCALE.length) + KAWAII_SCALE.length) % KAWAII_SCALE.length]!
      partial(ac, out, t, hz, 0.15 * s, 0.13, { from: 1.012 })
      partial(ac, out, t, hz * 3, 0.034 * s, 0.065)
      partial(ac, out, t, hz * 2, 0.022 * s, 0.05)
      return
    }
    case "star":
    case "tick": {
      // A pastel bubble plip: one sine bending up a fifth-and-a-bit in 45 ms.
      partial(ac, out, t, 660, 0.12 * s, 0.05, { toHz: 920, glide: 0.045 })
      partial(ac, out, t, 1320, 0.018 * s, 0.03, { toHz: 1840, glide: 0.03, type: "triangle" })
      return
    }
    case "copy": {
      // Fairy harp: C6, E6, G6, D7, 28 ms apart, the last one left to ring.
      const notes = [NOTE.C6, NOTE.E6, NOTE.G6, NOTE.D7]
      notes.forEach((hz, k) => {
        const at = t + k * 0.028
        const last = k === notes.length - 1
        partial(ac, out, at, hz, (last ? 0.085 : 0.07) * s, last ? 0.42 : 0.24)
        partial(ac, out, at, hz * 2, 0.016 * s, last ? 0.16 : 0.1)
      })
      return
    }
    case "pop": {
      // Glockenspiel star ping (the bar's inharmonic 2.76x partial) and a quieter twinkle a step up.
      const k = index ?? (kawaiiRr++ & 3)
      const hz = GLOCK[((k % GLOCK.length) + GLOCK.length) % GLOCK.length]!
      const up = GLOCK[(((k + 1) % GLOCK.length) + GLOCK.length) % GLOCK.length]!
      partial(ac, out, t, hz, 0.1 * s, 0.34)
      partial(ac, out, t, hz * 2.76, 0.022 * s, 0.09)
      partial(ac, out, t + 0.045, up, 0.045 * s, 0.24)
      return
    }
    case "drop": {
      // A bouncy jelly bloop: up from 420 to 780 Hz with a little settle, plus a soft fifth.
      partial(ac, out, t, 420, 0.14 * s, 0.17, { toHz: 780, glide: 0.075 })
      partial(ac, out, t, 630, 0.035 * s, 0.11, { toHz: 1170, glide: 0.075, type: "triangle" })
      return
    }
  }
}

/** Play a kawaii cue now, or as soon as a suspended context resumes inside this gesture. */
function fireKawaii(ac: AudioContext, kind: SfxKind, index: number | undefined): void {
  const scale = kind === "tab" ? tabGainScale : 1
  if (scale <= 0.005) return
  const go = () => { try { kawaiiVoice(ac, kind, index, scale) } catch { /* audio is a nicety */ } }
  if (ac.state === "running") go()
  else void ac.resume().then(go).catch(() => {})
}

/* ------------------------------------------------------------------ Paper press */

/** The plain cues all play the soft paper press from SfxVoice.ts; "pop" is Kawaii Mode only. */
const PAPER_CUE: Partial<Record<SfxKind, Paper>> = { tab: "button", tick: "button", star: "star", copy: "copy", drop: "drop" }

// Quick plain presses in a row, or a held arrow key, get quieter. The groove can also fade them
// (setTabSfxGain), as it did the old tab and tick clicks.
let pressHeat = 0, pressAt = -1e9

function firePaper(ac: AudioContext, paper: Paper): void {
  let gain = 1
  if (paper === "button" || paper === "star") {
    const now = performance.now()
    pressHeat = nextHeat(pressHeat, pressAt, now, 900, 0.12)
    pressAt = now
    gain = tabGainScale * (1 - 1.06 * Math.max(0, pressHeat - 0.2))
  }
  if (!(gain >= 0.01)) return
  const go = () => { try { playPaper(ac, paper, gain) } catch { /* audio is a nicety */ } }
  if (ac.state === "running") { go(); return }
  // Safari and iOS only start audio inside the gesture that asked for it, so resume now. A press
  // still waiting when the reader mutes, or after 180 ms, is dropped rather than played late.
  const asked = performance.now()
  void ac.resume().then(() => {
    if (ac.state === "running" && sfxAudible() && performance.now() - asked < 180) go()
  }, () => {})
}

/** True when a cue sounded in the last `ms`; a tab or chart that already pressed wins over the page-wide click. */
export function cuedRecently(ms = 60): boolean {
  return typeof performance !== "undefined" && performance.now() - cueAt < ms
}

export function playSfx(kind: SfxKind, index?: number): void {
  if (typeof window === "undefined" || muted || reducedMotion()) return
  const kawaii = kawaiiOn()
  const paper = PAPER_CUE[kind]
  if (!kawaii && !paper) return
  const now = performance.now()
  // A hushed tab step still counts as this gesture's cue, so the page-wide click stays quiet too.
  if (kind === "tab" && now < tabHushUntil) { cueAt = now; return }
  if (now - lastByKind[kind] < 16) return
  lastByKind[kind] = now
  const ac = ensureCtx()
  if (!ac) return
  // Stamped once the context exists: creating it can take longer than the click window.
  cueAt = performance.now()
  if (kawaii) fireKawaii(ac, kind, index)
  else if (paper) firePaper(ac, paper)
}