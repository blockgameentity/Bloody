import { grooveBeat, grooveFrame, grooveMeters, subscribeGroove } from "./bloodGroove"
import { advance } from "./Spring"

const TAU = Math.PI * 2

export interface DanceFrame {
  active: boolean
  amount: number
  intensity: number
  gain: number
  beatPos: number
  beat: number
  phase: number
  barPhase: number
  bar: number
  bpm: number
  parity: 1 | -1
  kick: number
  snare: number
  hat: number
  sub: number
  lead: number
  sway: number
  swayCos: number
  bounce: number
  freeze: boolean
  kawaii: boolean
}

export const REST_DANCE: Readonly<DanceFrame> = Object.freeze({
  active: false,
  amount: 0,
  intensity: 0,
  gain: 0,
  beatPos: 0,
  beat: 0,
  phase: 0,
  barPhase: 0,
  bar: 0,
  bpm: 104,
  parity: 1,
  kick: 0,
  snare: 0,
  hat: 0,
  sub: 0,
  lead: 0,
  sway: 0,
  swayCos: 1,
  bounce: 0,
  freeze: false,
  kawaii: false,
})

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x)
const isReduced = () =>
  typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches

export function isKawaii(): boolean {
  return typeof document !== "undefined" && document.documentElement.hasAttribute("data-hemo-mode")
}

export function intensityForBar(bar: number, act: string | null): number {
  if (act === "freeze") return 0.28
  if (act === "return") return 1
  if (act === "finale") return 0.96
  if (bar < 0) return 0
  if (bar < 4) return 0.24 + (bar / 3) * 0.14
  if (bar < 8) return 0.44 + ((bar - 4) / 3) * 0.18
  if (bar < 12) return 0.68 + ((bar - 8) / 3) * 0.14
  if (bar < 16) return 0.86 + ((bar - 12) / 3) * 0.11
  return 1
}

export interface DanceInput {
  playing: boolean
  bar: number
  step16: number
  bpm: number
  act: string | null
  kick: number
  snareHit: number
  meters: ArrayLike<number> | null
  choir?: boolean
  kawaii: boolean
  reduced: boolean
}

export function createDanceClock() {
  let amount = 0
  let vAmount = 0
  let intensity = 0
  let vIntensity = 0
  let beatPos = 0
  let bpm = 104
  let bar = 0
  let kickEnv = 0
  let snareEnv = 0
  let hatEnv = 0
  let subEnv = 0
  let leadEnv = 0
  let lastNow = -1
  let wasPlaying = false
  let lastStamp = ""
  let lastStepped = true

  const out: DanceFrame = { ...REST_DANCE }

  function step(now: number, input: DanceInput): Readonly<DanceFrame> {
    lastStepped = true
    if (input.reduced) {
      amount = vAmount = intensity = vIntensity = 0
      kickEnv = snareEnv = hatEnv = subEnv = leadEnv = 0
      lastNow = -1
      wasPlaying = false
      lastStamp = ""
      return REST_DANCE
    }
    if (!input.playing && amount === 0 && vAmount === 0) {
      lastNow = -1
      wasPlaying = false
      lastStamp = ""
      return REST_DANCE
    }
    if (lastNow >= 0 && now <= lastNow) { lastStepped = false; return out }
    const rawDt = lastNow < 0 ? 0 : Math.max(0, (now - lastNow) / 1000)
    const dt = Math.min(0.05, rawDt)
    lastNow = now
    if (!input.playing && rawDt > 1.2) {
      amount = vAmount = intensity = vIntensity = 0
      kickEnv = snareEnv = hatEnv = subEnv = leadEnv = 0
      lastNow = -1
      wasPlaying = false
      lastStamp = ""
      return REST_DANCE
    }

    const freeze = input.playing && input.act === "freeze"
    if (input.playing) {
      bpm = input.bpm > 30 ? input.bpm : 104
      bar = input.bar
      const targetBeat = input.bar * 4 + input.step16 * 0.25
      const stamp = `${input.bar}:${input.step16}`
      if (!wasPlaying) {
        if (amount === 0) beatPos = targetBeat
        lastStamp = stamp
      } else if (stamp !== lastStamp) {
        lastStamp = stamp
        const diff = targetBeat - beatPos
        if (Math.abs(diff) > 2.5) beatPos = targetBeat
        else if (diff > 0) beatPos += diff * 0.35
      }
      if (input.snareHit > 0.25) snareEnv = Math.max(snareEnv, clamp01(input.snareHit))
    }
    wasPlaying = input.playing

    const rate = freeze ? 0.14 : 1
    beatPos += dt * (bpm / 60) * rate

    const targetAmt = input.playing ? 1 : 0
    const nextAmt = advance(amount, vAmount, targetAmt, dt, input.playing ? 0.55 : 0.65)
    if (!input.playing && nextAmt.x < 0.0005 && Math.abs(nextAmt.v) < 0.002) {
      amount = 0
      vAmount = 0
      intensity = 0
      vIntensity = 0
      kickEnv = snareEnv = hatEnv = subEnv = leadEnv = 0
      lastNow = -1
      return REST_DANCE
    }
    amount = clamp01(nextAmt.x)
    vAmount = nextAmt.v

    const targetInt = input.playing ? intensityForBar(input.bar, input.act) : intensity
    if (intensity === 0 && input.playing) intensity = targetInt
    const nextInt = advance(intensity, vIntensity, targetInt, dt, freeze ? 0.22 : 0.55)
    intensity = clamp01(nextInt.x)
    vIntensity = nextInt.v

    const rawKick = input.playing ? clamp01(input.kick) : 0
    kickEnv = Math.max(rawKick, kickEnv * Math.exp(-dt / 0.11))

    const m = input.playing ? input.meters : null
    // Requiem choir phases remap meters to [CLOW, CHIGH, NAVE, KICK, SUB, FX].
    const choir = !!input.choir && !input.kawaii
    const rawSnare = m && !choir ? clamp01(input.kawaii ? (m[1] ?? 0) : (m[2] ?? 0)) : 0
    const rawSub = m ? clamp01(choir ? (m[4] ?? 0) : input.kawaii ? (m[2] ?? 0) : (m[1] ?? 0)) : 0
    const rawHat = m && !choir ? clamp01(m[3] ?? 0) : 0
    const rawLead = m && !choir ? clamp01(Math.max(m[4] ?? 0, m[5] ?? 0)) : 0
    snareEnv = Math.max(rawSnare, snareEnv * Math.exp(-dt / 0.13))
    subEnv = Math.max(rawSub, subEnv * Math.exp(-dt / 0.14))
    hatEnv = Math.max(rawHat, hatEnv * Math.exp(-dt / 0.08))
    leadEnv = Math.max(rawLead, leadEnv * Math.exp(-dt / 0.18))

    const beat = Math.floor(beatPos)
    const phase = beatPos - beat
    const barPhase = (((beatPos % 4) + 4) % 4) * 0.25
    const gain = amount * (0.28 + 0.72 * intensity)
    // Shape a crisp lift on the beat hit with a soft hang and quick anticipation dip.
    const bounce = Math.sin(Math.pow(phase, 0.72) * Math.PI) * amount

    out.active = true
    out.amount = amount
    out.intensity = intensity
    out.gain = gain
    out.beatPos = beatPos
    out.beat = beat
    out.phase = phase
    out.barPhase = barPhase
    out.bar = bar
    out.bpm = bpm
    out.parity = (beat & 1) === 0 ? 1 : -1
    out.kick = kickEnv * amount
    out.snare = snareEnv * amount
    out.hat = hatEnv * amount
    out.sub = subEnv * amount
    out.lead = leadEnv * amount
    out.sway = Math.sin(beatPos * Math.PI) * amount
    out.swayCos = Math.cos(beatPos * Math.PI) * amount
    out.bounce = bounce
    out.freeze = freeze
    out.kawaii = input.kawaii
    return out
  }

  return {
    step,
    active: () => amount > 0 || vAmount !== 0,
    stepped: () => lastStepped,
  }
}

const clock = createDanceClock()
const danceListeners = new Set<() => void>()
const kawaiiListeners = new Set<(on: boolean) => void>()
let unsubGroove: (() => void) | null = null
let kawaiiObserver: MutationObserver | null = null
let lastKawaii = false
let lastStage = 0
let stoppedAt = -1
let hadDance = false
let lastSnareFrame = 0
let lastFrameRef: unknown = null
let reducedMq: MediaQueryList | null = null
let onVis: (() => void) | null = null
let onReduced: (() => void) | null = null

const scratch: DanceInput = {
  playing: false,
  bar: 0,
  step16: 0,
  bpm: 104,
  act: null,
  kick: 0,
  snareHit: 0,
  meters: null,
  kawaii: false,
  reduced: false,
}

function notifyDance() {
  for (const fn of danceListeners) fn()
}

function resetClock(now = performance.now()) {
  scratch.playing = false
  scratch.reduced = true
  clock.step(now, scratch)
  stoppedAt = -1
  lastSnareFrame = 0
}

function ensureGroove() {
  if (unsubGroove) return
  unsubGroove = subscribeGroove(() => {
    const f = grooveFrame() as ReturnType<typeof grooveFrame> & { snare?: number }
    if (f !== lastFrameRef) {
      lastFrameRef = f
      if (f.snare && f.snare > 0.25) lastSnareFrame = Math.max(lastSnareFrame, f.snare)
    }
    const nowStage = f.stage
    if (nowStage >= 2) hadDance = true
    if (nowStage !== lastStage) {
      if (lastStage >= 2 && nowStage < 2) stoppedAt = performance.now()
      else if (nowStage >= 2) stoppedAt = -1
      lastStage = nowStage
      notifyDance()
    }
  })
  if (typeof document !== "undefined") {
    onVis = () => {
      if (document.hidden || (!hadDance && !clock.active())) return
      const now = performance.now()
      if (grooveFrame().stage < 2 && stoppedAt > 0 && now - stoppedAt > 1400) resetClock(now)
      if (grooveFrame().stage < 2 && !clock.active()) hadDance = false
      notifyDance()
    }
    document.addEventListener("visibilitychange", onVis)
  }
  if (typeof window !== "undefined" && window.matchMedia) {
    reducedMq = window.matchMedia("(prefers-reduced-motion: reduce)")
    onReduced = () => {
      if (reducedMq?.matches) {
        resetClock()
        hadDance = false
        notifyDance()
      } else if (grooveFrame().stage >= 2) {
        hadDance = true
        notifyDance()
      }
    }
    reducedMq.addEventListener("change", onReduced)
  }
}

export function isDanceActive(): boolean {
  if (isReduced()) return false
  if (grooveFrame().stage >= 2) return true
  if (stoppedAt > 0 && performance.now() - stoppedAt > 1400) {
    resetClock()
    return false
  }
  return clock.active()
}

export function sampleDance(now?: number): Readonly<DanceFrame> {
  const ts = now ?? performance.now()
  if (isReduced()) {
    if (clock.active()) resetClock(ts)
    return REST_DANCE
  }
  const f = grooveFrame() as ReturnType<typeof grooveFrame> & { step16?: number; snare?: number }
  const playing = f.stage >= 2
  if (playing) hadDance = true
  if (!playing && !clock.active()) return REST_DANCE
  if (f !== lastFrameRef) {
    lastFrameRef = f
    if (f.snare && f.snare > 0.25) lastSnareFrame = Math.max(lastSnareFrame, f.snare)
  }
  scratch.playing = playing
  scratch.bar = f.bar
  scratch.step16 = f.step16 ?? 0
  scratch.bpm = f.bpm ?? 104
  scratch.act = f.act
  scratch.kick = playing ? grooveBeat() : 0
  scratch.snareHit = playing ? lastSnareFrame : 0
  scratch.meters = playing ? grooveMeters() : null
  scratch.kawaii = isKawaii()
  scratch.choir = f.rack !== null && !scratch.kawaii
  if (!playing && stoppedAt > 0 && ts - stoppedAt > 1400) {
    resetClock(ts)
    return REST_DANCE
  }
  scratch.reduced = false
  const frame = clock.step(ts, scratch)
  if (!playing || clock.stepped()) lastSnareFrame = 0
  return frame
}

export function subscribeDance(fn: () => void): () => void {
  danceListeners.add(fn)
  ensureGroove()
  return () => {
    danceListeners.delete(fn)
    if (danceListeners.size === 0 && unsubGroove) {
      unsubGroove()
      unsubGroove = null
      if (onVis) { document.removeEventListener("visibilitychange", onVis); onVis = null }
      if (reducedMq && onReduced) { reducedMq.removeEventListener("change", onReduced); reducedMq = null; onReduced = null }
      lastStage = 0
      hadDance = false
    }
  }
}

export function subscribeKawaii(fn: (on: boolean) => void): () => void {
  kawaiiListeners.add(fn)
  if (!kawaiiObserver && typeof document !== "undefined") {
    lastKawaii = isKawaii()
    kawaiiObserver = new MutationObserver(() => {
      const next = isKawaii()
      if (next === lastKawaii) return
      lastKawaii = next
      for (const cb of kawaiiListeners) cb(next)
    })
    kawaiiObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-hemo-mode"] })
  }
  return () => {
    kawaiiListeners.delete(fn)
    if (kawaiiListeners.size === 0 && kawaiiObserver) {
      kawaiiObserver.disconnect()
      kawaiiObserver = null
    }
  }
}

export function beatWhip(d: Readonly<DanceFrame>, delay = 0): number {
  return Math.sin((d.barPhase - delay) * TAU) * d.amount
}
