/**
 * Main-thread TypeScript bridge to `/wasm/blood_requiem_seq.wasm` + `/wasm/blood_seq_worklet.js`.
 *
 * Streams lock-free stereo 48 kHz audio directly from the zero-`unsafe`, zero-import Blood `wasm32`
 * Step-Sequencer & Polyphonic Studio Synthesizer running on the OS audio thread inside an
 * `AudioWorkletProcessor`, dispatching exact sample-accurate 16th-note `BeatEvent`, `onPhase`,
 * `onLeadStep`, `onStop`, and 60 Hz 6-stem meter updates back to `RequiemLabPage` / `requiemStageFx`.
 */

import type { BeatEvent, RequiemPhase, StemLevels, VariationCallbacks } from "./requiemLabTypes"

export const BLOOD_SEQ_WASM_URL = "/wasm/blood_requiem_seq.wasm"
export const BLOOD_SEQ_WORKLET_URL = "/wasm/blood_seq_worklet.js"
export const BLOOD_SEQ_WORKLET_NAME = "blood-requiem-seq"

export const SEQ_TRACK = {
  animeOp: 0,
  choirSolo: 1,
} as const

export type SeqTrackId = (typeof SEQ_TRACK)[keyof typeof SEQ_TRACK]
export type AnimeVariantIndex = 0 | 1 | 2 | 3 | 4 | 5 | 6
export type ActivePhase = Exclude<RequiemPhase, "idle">

export const SEQ_PHASE_ID: Record<RequiemPhase, number> = {
  idle: 0,
  leadin: 1,
  lockin: 2,
  doubletime: 3,
  choir: 4,
  rain: 5,
  freeze: 6,
  return: 7,
  verdict: 8,
}

const PHASE_BY_ID: readonly RequiemPhase[] = [
  "idle",
  "leadin",
  "lockin",
  "doubletime",
  "choir",
  "rain",
  "freeze",
  "return",
  "verdict",
]

const GEAR_BY_ID: readonly BeatEvent["gear"][] = ["still", "8th", "1x", "2x", "1/2x", "1/4x"]

const PHASE_START_BAR: Record<ActivePhase, number> = {
  leadin: -3,
  lockin: 0,
  doubletime: 4,
  choir: 8,
  rain: 12,
  freeze: 18,
  return: 19,
  verdict: 20,
}

const PHASE_DEFAULT_GEAR: Record<ActivePhase, BeatEvent["gear"]> = {
  leadin: "8th",
  lockin: "1x",
  doubletime: "2x",
  choir: "1x",
  rain: "1x",
  freeze: "still",
  return: "1x",
  verdict: "1/4x",
}

const EV_STRIDE_MSG = 12
const EV_FLAG_BEAT = 1
const EV_FLAG_PHASE = 2
const EV_FLAG_LEAD_STEP = 4
const EV_FLAG_STOP = 8

export interface RequiemSeqRuntimeStats {
  backend: "idle" | "blood-wasm-worklet" | "webaudio-fallback"
  workletLoaded: boolean
  wasmBytes: number
  blocksOrEvents: number
  lastPhase: RequiemPhase
  lastBar: number
}

const runtimeStats: RequiemSeqRuntimeStats = {
  backend: "idle",
  workletLoaded: false,
  wasmBytes: 0,
  blocksOrEvents: 0,
  lastPhase: "idle",
  lastBar: 0,
}

if (typeof globalThis !== "undefined") {
  ;(globalThis as Record<string, unknown>).__bloodRequiemSeqStats = runtimeStats
}

export function getRequiemSeqStats(): Readonly<RequiemSeqRuntimeStats> {
  return runtimeStats
}

export function noteRequiemSeqFallback(): void {
  runtimeStats.backend = "webaudio-fallback"
}

interface SeqAssets {
  readonly wasmBytes: ArrayBuffer
  readonly wasmModule: WebAssembly.Module
}

let assetsPromise: Promise<SeqAssets> | null = null
let resolvedAssets: SeqAssets | null = null
const workletRegMap = new WeakMap<AudioContext, Promise<void>>()
const readyContexts = new WeakSet<AudioContext>()

export function canUseRequiemSeqWorklet(ac: BaseAudioContext | null | undefined): ac is AudioContext {
  return (
    Boolean(ac) &&
    typeof AudioWorkletNode === "function" &&
    "audioWorklet" in ac! &&
    Boolean((ac as AudioContext).audioWorklet)
  )
}

function loadSeqAssets(wasmUrl = BLOOD_SEQ_WASM_URL, workletUrl = BLOOD_SEQ_WORKLET_URL): Promise<SeqAssets> {
  if (!assetsPromise) {
    assetsPromise = (async () => {
      const [res, workletRes] = await Promise.all([fetch(wasmUrl), fetch(workletUrl)])
      if (!res.ok) throw new Error(`HTTP ${res.status} loading ${wasmUrl}`)
      if (!workletRes.ok) throw new Error(`HTTP ${workletRes.status} loading ${workletUrl}`)
      const [wasmBytes] = await Promise.all([res.arrayBuffer(), workletRes.text()])
      const wasmModule = await WebAssembly.compile(wasmBytes)
      const out: SeqAssets = { wasmBytes, wasmModule }
      runtimeStats.wasmBytes = wasmBytes.byteLength
      resolvedAssets = out
      return out
    })().catch((err) => {
      assetsPromise = null
      throw err
    })
  }
  return assetsPromise
}

/** Pre-fetches and compiles `/wasm/blood_requiem_seq.wasm` ahead of user gesture. */
export function prefetchRequiemSeqAssets(): void {
  if (typeof window === "undefined" || typeof fetch !== "function") return
  void loadSeqAssets().catch(() => {})
}

/** Pre-fetches `/wasm/blood_requiem_seq.wasm` and registers `/wasm/blood_seq_worklet.js` on `ac`. */
export function warmRequiemSeqWorklet(ac: AudioContext): Promise<SeqAssets> {
  let reg = workletRegMap.get(ac)
  if (!reg) {
    reg = ac.audioWorklet
      .addModule(BLOOD_SEQ_WORKLET_URL)
      .then(() => {
        readyContexts.add(ac)
        runtimeStats.workletLoaded = true
      })
      .catch((err) => {
        workletRegMap.delete(ac)
        throw err
      })
    workletRegMap.set(ac, reg)
  }
  return Promise.all([loadSeqAssets(), reg]).then(([assets]) => assets)
}

function disconnectQuiet(node: AudioNode | null): void {
  if (!node) return
  try {
    node.disconnect()
  } catch {
    /* already disconnected */
  }
}

export class RequiemSeqWorkletSession {
  readonly ac: AudioContext
  readonly trackId: SeqTrackId
  readonly variantId: AnimeVariantIndex
  phase: RequiemPhase = "idle"
  dead = false

  private readonly cb: VariationCallbacks
  private readonly onGone: () => void
  private readonly onFallback: (resumePhase: ActivePhase) => void

  private node: AudioWorkletNode | null = null
  private outGain: GainNode | null = null
  private releasing = false
  private currentBar = 0
  private targetPhase: ActivePhase = "leadin"
  private pendingLeadSteps = 0
  private readonly meterState: StemLevels = {
    levels: [0, 0, 0, 0, 0, 0],
    hits: [0, 0, 0, 0, 0, 0],
    energy: 0,
  }

  constructor(
    ac: AudioContext,
    trackId: SeqTrackId,
    cb: VariationCallbacks,
    onGone: () => void,
    onFallback: (resumePhase: ActivePhase) => void,
    variantId: AnimeVariantIndex = 0,
  ) {
    this.ac = ac
    this.trackId = trackId
    this.variantId = variantId
    this.cb = cb
    this.onGone = onGone
    this.onFallback = onFallback
  }

  begin(from: ActivePhase): void {
    if (this.dead) return
    this.targetPhase = from
    this.phase = from
    this.currentBar = PHASE_START_BAR[from]

    if (resolvedAssets && readyContexts.has(this.ac)) {
      try {
        this.attachNode(resolvedAssets, from)
        return
      } catch {
        this.dead = true
        this.onFallback(from)
        return
      }
    }

    void warmRequiemSeqWorklet(this.ac)
      .then((assets) => {
        if (this.dead) return
        if (this.releasing) {
          this.kill(false)
          return
        }
        this.attachNode(assets, this.targetPhase)
      })
      .catch(() => {
        if (this.dead) return
        this.dead = true
        this.onFallback(this.targetPhase)
      })
  }

  private attachNode(assets: SeqAssets, startPhase: ActivePhase): void {
    const phaseId = SEQ_PHASE_ID[startPhase]
    let node: AudioWorkletNode
    try {
      node = new AudioWorkletNode(this.ac, BLOOD_SEQ_WORKLET_NAME, {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: {
          wasmModule: assets.wasmModule,
          wasmBytes: assets.wasmBytes,
          sampleRate: this.ac.sampleRate,
          autoStart: true,
          trackId: this.trackId,
          variantId: this.variantId,
          phaseId,
        },
      })
    } catch {
      // Fallback for engines whose structured clone rejects WebAssembly.Module across worklet ports
      node = new AudioWorkletNode(this.ac, BLOOD_SEQ_WORKLET_NAME, {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: {
          wasmBytes: assets.wasmBytes,
          sampleRate: this.ac.sampleRate,
          autoStart: true,
          trackId: this.trackId,
          variantId: this.variantId,
          phaseId,
        },
      })
    }

    const out = this.ac.createGain()
    out.gain.value = 1
    node.connect(out)
    out.connect(this.ac.destination)

    this.node = node
    this.outGain = out
    runtimeStats.backend = "blood-wasm-worklet"

    node.port.onmessage = (e: MessageEvent) => {
      if (this.dead) return
      const msg = e.data
      if (!msg || typeof msg !== "object") return

      if (msg.type === "meters" && Array.isArray(msg.m)) {
        this.applyMeters(msg.m)
      } else if (msg.type === "events") {
        if (Array.isArray(msg.m)) this.applyMeters(msg.m)
        if (Array.isArray(msg.ev)) this.dispatchEvents(msg.ev)
      } else if (msg.type === "released") {
        this.kill(false)
      } else if (msg.type === "error") {
        const resume = this.targetPhase
        this.kill(true)
        this.onFallback(resume)
      }
    }

    while (this.pendingLeadSteps > 0) {
      this.pendingLeadSteps--
      node.port.postMessage({ type: "stepLead" })
    }
  }

  private applyMeters(m: readonly number[]): void {
    if (m.length < 13) return
    for (let i = 0; i < 6; i++) {
      this.meterState.levels[i] = m[i]!
      this.meterState.hits[i] = m[6 + i]!
    }
    this.meterState.energy = m[12]!
  }

  private dispatchEvents(ev: readonly number[]): void {
    for (let off = 0; off + EV_STRIDE_MSG <= ev.length; off += EV_STRIDE_MSG) {
      const flags = ev[off + 0]! | 0
      const phaseId = ev[off + 1]! | 0
      const bar = ev[off + 2]! | 0
      const step16 = ev[off + 3]! | 0
      const gearId = ev[off + 4]! | 0

      const phase: RequiemPhase = PHASE_BY_ID[phaseId] ?? "idle"
      const gear: BeatEvent["gear"] = GEAR_BY_ID[gearId] ?? "still"
      this.currentBar = bar
      runtimeStats.blocksOrEvents++
      runtimeStats.lastPhase = phase
      runtimeStats.lastBar = bar

      if (flags & EV_FLAG_STOP) {
        this.kill(false)
        return
      }

      if (flags & EV_FLAG_PHASE) {
        this.phase = phase
        if (phase !== "idle") this.targetPhase = phase
        this.cb.onPhase?.(phase, bar, gear)
      }

      if (flags & EV_FLAG_LEAD_STEP) {
        const leadIdx = ev[off + 11]! | 0
        if (leadIdx >= 0) this.cb.onLeadStep?.(leadIdx)
      }

      if ((flags & EV_FLAG_BEAT) && phase !== "idle") {
        this.cb.onBeat?.({
          phase,
          bar,
          step16,
          gear,
          kick: ev[off + 5]!,
          snare: ev[off + 6]!,
          sub: ev[off + 7]!,
          hat: ev[off + 8]!,
          choir: ev[off + 9]!,
          bell: ev[off + 10]!,
        })
      }
    }
  }

  jump(phase: ActivePhase): void {
    if (this.dead || this.releasing) return
    this.targetPhase = phase
    this.phase = phase
    this.currentBar = PHASE_START_BAR[phase]
    if (this.node) {
      this.node.port.postMessage({ type: "jump", phaseId: SEQ_PHASE_ID[phase] })
    } else {
      this.cb.onPhase?.(phase, this.currentBar, PHASE_DEFAULT_GEAR[phase])
    }
  }

  stepLead(): boolean {
    if (this.dead || this.releasing || this.phase !== "leadin") return false
    if (this.node) {
      this.node.port.postMessage({ type: "stepLead" })
    } else {
      this.pendingLeadSteps++
    }
    return true
  }

  release(): void {
    if (this.dead || this.releasing) return
    this.releasing = true
    this.phase = "idle"
    this.cb.onPhase?.("idle", this.currentBar, "still")
    if (this.node) {
      this.node.port.postMessage({ type: "release" })
    } else {
      this.kill(false)
    }
  }

  kill(silent: boolean): void {
    if (this.dead) return
    this.dead = true
    const wasIdle = this.phase === "idle"
    this.phase = "idle"

    const node = this.node
    const out = this.outGain
    this.node = null
    this.outGain = null

    if (out) {
      try {
        const t = this.ac.currentTime
        out.gain.cancelScheduledValues(t)
        out.gain.setValueAtTime(out.gain.value, t)
        out.gain.linearRampToValueAtTime(0, t + 0.02)
      } catch {
        /* context closed */
      }
    }
    if (node) {
      try {
        node.port.onmessage = null
        node.port.postMessage({ type: "stop" })
      } catch {
        /* port closed */
      }
    }
    setTimeout(() => {
      disconnectQuiet(node)
      disconnectQuiet(out)
    }, 45)

    for (let i = 0; i < 6; i++) this.meterState.levels[i] = 0
    this.meterState.energy = 0

    this.onGone()
    if (!silent) {
      if (!wasIdle) this.cb.onPhase?.("idle", this.currentBar, "still")
      this.cb.onStop?.()
    }
  }

  meters(): StemLevels {
    if (this.dead) {
      for (let i = 0; i < 6; i++) this.meterState.levels[i] = 0
      this.meterState.energy = 0
    }
    return this.meterState
  }
}