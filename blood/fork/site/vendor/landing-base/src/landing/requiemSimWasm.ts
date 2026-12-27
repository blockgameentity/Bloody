/**
 * Lazy zero-copy bridge to `/wasm/blood_requiem_sim.wasm` (compiled from `site/wasm/requiem_sim.blood`
 * to `wasm32-unknown-unknown`, zero host imports, zero `unsafe`, zero heap allocations per tick).
 *
 * Powers the Requiem floating-word rigid-body simulation (`MAX_SIM_BODIES = 256`, `12` floats/body)
 * and the high-density storm / bullet-time / 4-wave log-spiral vortex / Bar 20 obsidian-dust
 * particle engine (`MAX_SIM_PARTICLES = 2400`, `MARK_FLOATS = 8` floats/mark matching `requiemGpu.ts`).
 *
 * Nothing is fetched or instantiated on cold page load: `loadRequiemSimWasm()` runs only when
 * explicitly requested.
 */

import { MARK_FLOATS } from "./requiemGpu"

export const MAX_SIM_BODIES = 256
export const BODY_FLOATS = 12

/** Per-body float offsets inside `bodiesF32` (`i * BODY_FLOATS + BODY_*`). */
export const BODY_OX = 0
export const BODY_OY = 1
export const BODY_W = 2
export const BODY_H = 3
export const BODY_MASS = 4
export const BODY_X = 5
export const BODY_Y = 6
export const BODY_VX = 7
export const BODY_VY = 8
export const BODY_ROT = 9
export const BODY_VROT = 10
export const BODY_Z = 11

export const MAX_SIM_PARTICLES = 2400
export const SIM_MARK_FLOATS = MARK_FLOATS

/** Simulation mode codes shared across `stepBodies` and `stepParticles`. */
export const SIM_MODE = {
  down: 0,
  stir: 1,
  float: 2,
  storm: 3,
  freeze: 4,
  return: 5,
  shatterDust: 6,
} as const

export type SimModeCode = (typeof SIM_MODE)[keyof typeof SIM_MODE]

export interface RequiemSimRawExports {
  memory: WebAssembly.Memory
  __wasm_call_ctors?: () => void
  blood_alloc: (size: number, align: number) => number
  blood_free: (ptr: number, size: number) => void
  blood_sim_bodies_ptr: () => number
  blood_sim_marks_ptr: () => number
  blood_sim_reset_bodies: (n: number) => void
  blood_sim_set_body: (i: number, ox: number, oy: number, w: number, h: number, mass: number, z: number) => void
  blood_sim_step_bodies: (
    dt: number,
    mode: number,
    gust: number,
    vw: number,
    vh: number,
    logoX: number,
    logoY: number,
    logoW: number,
    logoH: number,
    dropX: number,
    dropY: number,
    retProg: number,
  ) => void
  blood_sim_impulse_radial: (cx: number, cy: number, strength: number, spinScale: number) => void
  blood_sim_impulse_lift: (strength: number, spread: number) => void
  blood_sim_step_particles: (
    dt: number,
    mode: number,
    fury: number,
    vw: number,
    vh: number,
    sx: number,
    sy: number,
    dropX: number,
    dropY: number,
    slant: number,
    retProg: number,
    freezeK: number,
  ) => number
  blood_sim_burst_embers: (
    count: number,
    dropX: number,
    dropY: number,
    vw: number,
    vh: number,
    sx: number,
    sy: number,
  ) => void
  blood_sim_prefill_droplets: (
    count: number,
    vw: number,
    vh: number,
    sx: number,
    sy: number,
    dropX: number,
    dropY: number,
  ) => void
  blood_sim_reset: () => void
}

export interface RequiemSimWasm {
  readonly wasm: RequiemSimRawExports
  readonly wasmBytes: number
  readonly loadMs: number
  readonly bodiesPtr: number
  readonly marksPtr: number
  /** Zero-copy `[ox, oy, w, h, mass, x, y, vx, vy, rot, vrot, z]` view (`256 * 12` floats). */
  readonly bodiesF32: Float32Array
  /** Zero-copy `[tailX, tailY, headX, headY, width, kind, tone, seed]` view (`2400 * 8` floats). */
  readonly marksF32: Float32Array
  resetBodies(n: number): void
  setBody(i: number, ox: number, oy: number, w: number, h: number, mass: number, z?: number): void
  stepBodies(
    dt: number,
    mode: number,
    gust: number,
    vw: number,
    vh: number,
    logoX: number,
    logoY: number,
    logoW: number,
    logoH: number,
    dropX: number,
    dropY: number,
    retProg: number,
  ): void
  impulseRadial(cx: number, cy: number, strength: number, spinScale?: number): void
  impulseLift(strength: number, spread?: number): void
  stepParticles(
    dt: number,
    mode: number,
    fury: number,
    vw: number,
    vh: number,
    sx: number,
    sy: number,
    dropX: number,
    dropY: number,
    slant: number,
    retProg: number,
    freezeK: number,
  ): number
  burstEmbers(count: number, dropX: number, dropY: number, vw: number, vh: number, sx?: number, sy?: number): void
  prefillDroplets(
    count: number,
    vw: number,
    vh: number,
    sx?: number,
    sy?: number,
    dropX?: number,
    dropY?: number,
  ): void
  reset(): void
}

const BODIES_TOTAL_FLOATS = MAX_SIM_BODIES * BODY_FLOATS
const MARKS_TOTAL_FLOATS = MAX_SIM_PARTICLES * SIM_MARK_FLOATS

function wrapRequiemSimExports(wasm: RequiemSimRawExports, wasmBytes: number, loadMs: number): RequiemSimWasm {
  if (typeof wasm.__wasm_call_ctors === "function") wasm.__wasm_call_ctors()

  // Initialize state and reserve linear-memory headroom once so typed views stay stable.
  const bodiesPtr = wasm.blood_sim_bodies_ptr() >>> 0
  const marksPtr = wasm.blood_sim_marks_ptr() >>> 0
  const reserve = wasm.blood_alloc(1 << 19, 16)
  if (reserve) wasm.blood_free(reserve, 1 << 19)

  let bodiesView = new Float32Array(wasm.memory.buffer, bodiesPtr, BODIES_TOTAL_FLOATS)
  let marksView = new Float32Array(wasm.memory.buffer, marksPtr, MARKS_TOTAL_FLOATS)

  return {
    wasm,
    wasmBytes,
    loadMs,
    bodiesPtr,
    marksPtr,
    get bodiesF32(): Float32Array {
      if (bodiesView.buffer !== wasm.memory.buffer) {
        bodiesView = new Float32Array(wasm.memory.buffer, bodiesPtr, BODIES_TOTAL_FLOATS)
      }
      return bodiesView
    },
    get marksF32(): Float32Array {
      if (marksView.buffer !== wasm.memory.buffer) {
        marksView = new Float32Array(wasm.memory.buffer, marksPtr, MARKS_TOTAL_FLOATS)
      }
      return marksView
    },
    resetBodies(n: number): void {
      wasm.blood_sim_reset_bodies(n | 0)
    },
    setBody(i: number, ox: number, oy: number, w: number, h: number, mass: number, z = 0): void {
      wasm.blood_sim_set_body(i | 0, ox, oy, w, h, mass, z)
    },
    stepBodies(
      dt: number,
      mode: number,
      gust: number,
      vw: number,
      vh: number,
      logoX: number,
      logoY: number,
      logoW: number,
      logoH: number,
      dropX: number,
      dropY: number,
      retProg: number,
    ): void {
      wasm.blood_sim_step_bodies(dt, mode | 0, gust, vw, vh, logoX, logoY, logoW, logoH, dropX, dropY, retProg)
    },
    impulseRadial(cx: number, cy: number, strength: number, spinScale = 1): void {
      wasm.blood_sim_impulse_radial(cx, cy, strength, spinScale)
    },
    impulseLift(strength: number, spread = 1): void {
      wasm.blood_sim_impulse_lift(strength, spread)
    },
    stepParticles(
      dt: number,
      mode: number,
      fury: number,
      vw: number,
      vh: number,
      sx: number,
      sy: number,
      dropX: number,
      dropY: number,
      slant: number,
      retProg: number,
      freezeK: number,
    ): number {
      return (
        wasm.blood_sim_step_particles(
          dt,
          mode | 0,
          fury,
          vw,
          vh,
          sx,
          sy,
          dropX,
          dropY,
          slant,
          retProg,
          freezeK,
        ) | 0
      )
    },
    burstEmbers(count: number, dropX: number, dropY: number, vw: number, vh: number, sx = 0, sy = 0): void {
      wasm.blood_sim_burst_embers(count | 0, dropX, dropY, vw, vh, sx, sy)
    },
    prefillDroplets(
      count: number,
      vw: number,
      vh: number,
      sx = 0,
      sy = 0,
      dropX = vw * 0.5,
      dropY = vh * 0.42,
    ): void {
      wasm.blood_sim_prefill_droplets(count | 0, vw, vh, sx, sy, dropX, dropY)
    },
    reset(): void {
      wasm.blood_sim_reset()
    },
  }
}

export function instantiateRequiemSimFromBytes(bytes: BufferSource, loadMs = 0): RequiemSimWasm {
  const mod = new WebAssembly.Module(bytes)
  const inst = new WebAssembly.Instance(mod, {})
  return wrapRequiemSimExports(inst.exports as unknown as RequiemSimRawExports, bytes.byteLength, loadMs)
}

let cachedPromise: Promise<RequiemSimWasm> | null = null
let resolvedInstance: RequiemSimWasm | null = null

/** Synchronous peek once loaded (returns `null` until `loadRequiemSimWasm()` resolves). */
export function peekRequiemSimWasm(): RequiemSimWasm | null {
  return resolvedInstance
}

/** Lazily fetches and instantiates `/wasm/blood_requiem_sim.wasm` once per page session. */
export function loadRequiemSimWasm(url = "/wasm/blood_requiem_sim.wasm"): Promise<RequiemSimWasm> {
  if (!cachedPromise) {
    cachedPromise = (async () => {
      const t0 = performance.now()
      const res = await fetch(url)
      if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`)
      const buf = await res.arrayBuffer()
      const { instance } = await WebAssembly.instantiate(buf, {})
      const sim = wrapRequiemSimExports(
        instance.exports as unknown as RequiemSimRawExports,
        buf.byteLength,
        performance.now() - t0,
      )
      resolvedInstance = sim
      return sim
    })()
    cachedPromise.catch(() => {
      cachedPromise = null
    })
  }
  return cachedPromise
}