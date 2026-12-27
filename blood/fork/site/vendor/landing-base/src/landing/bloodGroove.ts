/**
 * The arrow-key groove and per-page Requiem launcher.
 *
 * A single tap of ←/→ steps the active section's tabs with its ordinary tab click (0 extra code
 * fetched). Holding ← or → lazily loads `requiemLive.ts` (WebGPU/WebGL2 coarse-ink shaders +
 * pre-rendered studio drums + Gregorian choir), playing each page's own Requiem variation through
 * the full 20-bar escalation:
 *   /        07 INFINITE BLOOD (104 BPM · B Phrygian · GPU Shatter)
 *   /bgrep   01 IRON ABBEY     (122 BPM · D Phrygian · GPU Shatter)
 *   /bfd     03 CATACOMB DRIVE (130 BPM · E Phrygian · Arterial Bloom)
 *   /bdu     04 ACID MONASTERY (128 BPM · F# Phrygian · Crimson Caustic)
 *   /bjq     05 PHANTOM SYNTH  (120 BPM · C# Phrygian · Arterial Bloom)
 *   /bawk    06 SUB RITUAL     (116 BPM · A Phrygian · Crimson Caustic)
 *
 * Releasing the key early fades out cleanly; releasing during Bar 18..20 lets the finale and
 * reverse GPU ink-mask wipe complete on its own. Blur, hidden tab, route change, or mute stop
 * synchronously with zero leaked nodes. Under reduced motion or mute, the held key only steps
 * tabs on a steady cap.
 */

import { sfxAudible, subscribeSfx } from "./bloodSfx"
import { GROOVE_BPM, STEM_COUNT } from "./grooveSynth"
import { pulseInkField } from "./InkFieldBg"
import type { RequiemLiveHandle } from "./requiemLive"

export type ArrowKey = "ArrowLeft" | "ArrowRight"
/** Step the reader's tabs one way; false when there was nothing to step. */
export type GrooveStep = (delta: 1 | -1) => boolean

/** Cadence once OS key-repeat (a real hold) begins, before Requiem's musical clock takes over. */
const CAP_MS = 95
const PUMP_MS = 16

interface Hold {
  key: ArrowKey
  downAt: number
  seenAt: number
  gap: number
  repeats: number
  k: number
  summoned: boolean
}

let stepper: GrooveStep | null = null
let hold: Hold | null = null
let holdId = 0
let wired = false
let liveChunk: Promise<typeof import("./requiemLive")> | null = null
let liveHandle: RequiemLiveHandle | null = null
let fadingHandle: RequiemLiveHandle | null = null
let liveToken = 0

/* ------------------------------------------------------------------ what the page reads */

export interface GrooveFrame {
  stage: 0 | 2
  bar: number
  chord: number
  hits: readonly number[]
  levels: readonly number[]
  peaks: readonly number[]
  song: string
  stems: readonly string[]
  rack: readonly string[] | null
  act: string | null
  bpm?: number
}

const NONE: readonly number[] = Array.from({ length: STEM_COUNT }, () => 0)
const NO_STEMS: readonly string[] = ["", "", "", "", ""]
const REST: GrooveFrame = {
  stage: 0, bar: 0, chord: 0, hits: NONE, levels: NONE, peaks: NONE,
  song: "", stems: NO_STEMS, rack: null, act: null,
}
let frame: GrooveFrame = REST
const watchers = new Set<() => void>()

export function subscribeGroove(fn: () => void): () => void {
  watchers.add(fn)
  return () => { watchers.delete(fn) }
}
export const grooveFrame = (): GrooveFrame => frame
export const grooveRestFrame = (): GrooveFrame => REST

function publish(next: GrooveFrame): void {
  if (next === frame) return
  frame = next
  for (const fn of watchers) fn()
}

let beatAt = 0
let beatAmp = 0
export function grooveBeat(): number {
  if (!beatAt) return 0
  const dt = (performance.now() - beatAt) / 1000
  if (dt > 0.9) { beatAt = 0; return 0 }
  return dt <= 0 ? beatAmp : beatAmp * Math.exp(-dt / 0.11)
}

const FALL = [0.085, 0.07, 0.1, 0.075, 0.05, 0.12] as const
const raw = new Float32Array(STEM_COUNT)
const level = new Float32Array(STEM_COUNT)
const peaks = new Float32Array(STEM_COUNT)
let meteredAt = 0

export function grooveMeters(): Float32Array | null {
  if (!liveHandle || frame.stage < 2) return null
  const now = performance.now()
  const dt = Math.min(0.1, (now - meteredAt) / 1000)
  if (dt >= 0.003) {
    meteredAt = now
    if (liveHandle.readLevels(raw)) {
      for (let i = 0; i < STEM_COUNT; i++) {
        const v = Math.max(raw[i]!, level[i]! * Math.exp(-dt / FALL[i]!))
        level[i] = v
        if (v > peaks[i]!) peaks[i] = v
      }
    }
  }
  return level
}

const INK_PATH: readonly (readonly [number, number, number])[] = [
  [-1, -1, 1.14], [0.74, 0.34, 0.72], [0.42, 0.74, 1.04], [0.88, 0.64, 0.72],
  [-1, -1, 1.14], [0.3, 0.4, 0.72], [0.66, 0.72, 1.04], [0.84, 0.3, 0.72],
]

function inkBeat(beat: number, strength?: number): void {
  const field = document.querySelector<HTMLElement>(".ink-field")
  if (!field) return
  const box = field.getBoundingClientRect()
  if (box.width === 0 || box.bottom < 0 || box.top > window.innerHeight) return
  const [fx, fy, power] = INK_PATH[beat & 7]!
  const drop = fx < 0 ? document.querySelector(".bs-lockup-drop")?.getBoundingClientRect() : undefined
  if (drop) pulseInkField(drop.left + drop.width / 2, drop.top + drop.height * 0.62, strength ?? power)
  else if (fx < 0) pulseInkField(box.left + box.width * 0.2, box.top + box.height * 0.4, strength ?? power)
  else pulseInkField(box.left + box.width * fx, box.top + box.height * fy, strength ?? power)
}

let kickFlip = false
let beatCount = 0

function clearPage(): void {
  const el = document.documentElement
  delete el.dataset.groove
  delete el.dataset.kick
  el.style.removeProperty("--bs-beat")
  level.fill(0)
  peaks.fill(0)
  publish(REST)
}

function reducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
}

function stopLive(): void {
  liveToken++
  liveHandle?.stop()
  liveHandle = null
  fadingHandle?.stop()
  fadingHandle = null
  clearPage()
}

function releaseLive(): void {
  const h = liveHandle
  if (!h) return
  if (h.releaseOnKeyUp()) {
    // Detach immediately so subsequent ←/→ taps work with 0ms dead zone while the nave tail fades!
    liveToken++
    fadingHandle?.stop()
    fadingHandle = h
    liveHandle = null
    clearPage()
  }
}

function dropHold(): void {
  if (holdId) { window.clearInterval(holdId); holdId = 0 }
  hold = null
}

function summonLive(h: Hold): void {
  if (h.summoned || !sfxAudible() || reducedMotion()) return
  if (window.location.pathname === "/requiem-lab") return
  h.summoned = true
  const token = ++liveToken
  const dir: 1 | -1 = h.key === "ArrowRight" ? 1 : -1
  liveChunk ??= import("./requiemLive")
  void liveChunk.then(mod => {
    if (token !== liveToken || hold !== h || !sfxAudible()) return
    fadingHandle?.stop()
    fadingHandle = null
    const path = window.location.pathname
    peaks.fill(0)
    level.fill(0)
    beatCount = 0
    liveHandle = mod.startLiveRequiem(path, dir, {
      stepTab: d => { stepper?.(d) },
      onUpdate: u => {
        if (token !== liveToken) return
        if (!u.active) return
        const el = document.documentElement
        if (el.dataset.groove !== "2") {
          el.dataset.groove = "2"
          el.style.setProperty("--bs-beat", `${(60 / u.bpm).toFixed(4)}s`)
        }
        if (u.kick > 0.35) {
          kickFlip = !kickFlip
          el.dataset.kick = kickFlip ? "a" : "b"
          beatAt = performance.now()
          beatAmp = Math.min(1, 0.55 + u.kick * 0.45)
          inkBeat(beatCount++, beatAmp)
        }
        const lvPct = u.levels.map((v, i) => {
          if (v > peaks[i]!) peaks[i] = v
          return Math.round(v * 100)
        })
        const pkPct = Array.from(peaks, p => Math.round(p * 100))
        publish({
          stage: 2,
          bar: Math.max(0, u.bar),
          chord: Math.max(0, u.bar) & 3,
          hits: u.hits,
          levels: lvPct,
          peaks: pkPct,
          song: u.song,
          stems: u.stems,
          rack: u.rack,
          act: u.act,
          bpm: u.bpm,
        })
      },
      onEnded: () => {
        if (token !== liveToken) return
        liveHandle = null
        clearPage()
      },
    })
  }, () => { liveChunk = null })
}

function pumpHold(): void {
  const h = hold
  if (!h) { if (holdId) { window.clearInterval(holdId); holdId = 0 } return }
  const now = performance.now()
  if (h.repeats > 2 && now - h.seenAt > Math.max(600, h.gap * 4)) {
    dropHold()
    releaseLive()
    return
  }
  if (liveHandle) return
  // Never step or summon on a single tap: only advance once OS key-repeat confirms an intentional hold!
  if (h.repeats === 0) return
  if (!h.summoned) summonLive(h)
  const elapsed = now - h.downAt
  const stepAt = h.k * CAP_MS
  if (elapsed < stepAt) return
  h.k = Math.floor(elapsed / CAP_MS) + 1
  const delta: 1 | -1 = h.key === "ArrowRight" ? 1 : -1
  // Keep stepping steadily until liveHandle actually takes over the clock (0ms gap during chunk load).
  stepper?.(delta)
}

function halt(): void {
  dropHold()
  stopLive()
}

function onKeyUp(e: KeyboardEvent): void {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
  if (!hold || hold.key !== e.key) return
  dropHold()
  releaseLive()
}

function wire(): void {
  if (wired) return
  wired = true
  window.addEventListener("keyup", onKeyUp)
  window.addEventListener("blur", halt)
  window.addEventListener("pagehide", halt)
  document.addEventListener("visibilitychange", () => { if (document.hidden) halt() })
  subscribeSfx(() => { if (!sfxAudible()) stopLive() })
}

export function grooveKey(key: ArrowKey, repeat: boolean, step: GrooveStep): void {
  if (typeof window === "undefined") return
  wire()
  stepper = step
  const now = performance.now()
  const delta: 1 | -1 = key === "ArrowRight" ? 1 : -1

  if (liveHandle && liveHandle.isFinishing()) {
    // Previous run already hit its Bar 20 finale/reveal — detach cleanly so a fresh hold starts Run #2 right away!
    fadingHandle?.stop()
    fadingHandle = liveHandle
    liveHandle = null
    liveToken++
    clearPage()
  }

  if (liveHandle) {
    liveHandle.setDir(delta)
    if (!repeat) stepper?.(delta)
    if (!hold || hold.key !== key) {
      dropHold()
      hold = { key, downAt: now, seenAt: now, gap: 0, repeats: 0, k: 1, summoned: true }
      holdId = window.setInterval(pumpHold, PUMP_MS)
    } else {
      if (hold.repeats > 0) hold.gap = now - hold.seenAt
      hold.seenAt = now
      hold.repeats++
    }
    return
  }

  if (hold && hold.key !== key) dropHold()
  if (!hold) {
    hold = { key, downAt: now, seenAt: now, gap: 0, repeats: 0, k: 1, summoned: false }
    stepper(delta)
    return
  }
  if (!repeat) {
    // Fresh non-repeat tap while previous keyup was missed — treat cleanly as a single tap, never a hold!
    dropHold()
    hold = { key, downAt: now, seenAt: now, gap: 0, repeats: 0, k: 1, summoned: false }
    stepper(delta)
    return
  }
  if (hold.repeats === 0) {
    // First OS repeat event confirms an intentional hold: start smooth cadence + summon Requiem!
    hold.downAt = now
    hold.k = 1
    if (!holdId) holdId = window.setInterval(pumpHold, PUMP_MS)
    stepper(delta)
    summonLive(hold)
  } else {
    hold.gap = now - hold.seenAt
  }
  hold.seenAt = now
  hold.repeats++
}

export function grooveDetach(step: GrooveStep): void {
  if (stepper !== step) return
  stepper = null
  halt()
}