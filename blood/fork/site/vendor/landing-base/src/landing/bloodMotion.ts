/**
 * The one door to `/wasm/blood_motion.wasm`: Blood's closed-form `ui.motion.sample` spring
 * (zero heap allocs, zero host imports, zero unsafe) for the site's bars, DOM rolls and the
 * WebGPU chart, and the viscous blood-ink field behind the wordmark. Every buffer here is a
 * view straight into wasm memory.
 */

export interface BloodMotionWasm {
  memory: WebAssembly.Memory
  blood_alloc: (size: number, align: number) => number
  blood_free: (ptr: number, size: number) => void
  blood_bars_step: (
    bufPtr: number, bufLen: number, count: number, dt: number,
    waveElapsed: number, staggerSec: number, duration: number, bounce: number,
  ) => number
  blood_spring_bank_step: (tracksPtr: number, tracksLen: number, dt: number) => number
  blood_ink_field_step: (
    statePtr: number, stateLen: number, texPtr: number, texLen: number,
    gridN: number, dt: number,
    ptrX: number, ptrY: number, ptrVx: number, ptrVy: number,
    kickX: number, kickY: number, kickStrength: number,
  ) => number
  blood_chart_emit: (
    barsPtr: number, barsLen: number, tracksPtr: number, tracksLen: number,
    runsPtr: number, runsLen: number, runCount: number, textsPtr: number, textsLen: number,
    metaPtr: number, metaLen: number, quadsPtr: number, quadsLen: number,
    glyphsPtr: number, glyphsLen: number,
  ) => number
  blood_bench_springs: (n: number, steps: number) => number
}

export interface BloodMotion {
  wasm: BloodMotionWasm
  wasmBytes: number
  loadMs: number
}

/** A spring as Kit writes them: omega = 2π / duration, zeta = 1 - bounce. */
export interface SpringSpec {
  duration: number
  bounce: number
}

/**
 * Blood durations that reproduce the landing page's own motion exactly:
 * motion/react's `visualDuration` v is omega = 2π / (1.2 v), and rolling-number's critically
 * damped curve over d ms is omega = 10 / d.
 */
export const fromVisualDuration = (v: number, bounce = 0): SpringSpec => ({ duration: 1.2 * v, bounce })
export const fromRollingMs = (ms: number): SpringSpec => ({ duration: (2 * Math.PI * ms) / 10000, bounce: 0 })

let cached: Promise<BloodMotion> | null = null

export function loadBloodMotion(): Promise<BloodMotion> {
  if (!cached) {
    cached = (async () => {
      const t0 = performance.now()
      const res = await fetch("/wasm/blood_motion.wasm")
      if (!res.ok) throw new Error(`HTTP ${res.status} loading /wasm/blood_motion.wasm`)
      const buf = await res.arrayBuffer()
      const { instance } = await WebAssembly.instantiate(buf, {})
      const wasm = instance.exports as unknown as BloodMotionWasm
      // Grow linear memory once up front so the views below are never detached by a later grow.
      const scratch = wasm.blood_alloc(1 << 20, 16)
      wasm.blood_free(scratch, 1 << 20)
      return { wasm, wasmBytes: buf.byteLength, loadMs: performance.now() - t0 }
    })()
    cached.catch(() => { cached = null })
  }
  return cached
}

export interface BarTargetRow {
  frac: number
  loss?: boolean
  muted?: boolean
  rivalMark?: number
}

const STRIDE = 44
const PLANES = 12
const BAR_FLOATS = STRIDE * PLANES

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v)

/**
 * The bar chart's 12 planes in wasm memory, stepped by `blood_bars_step`. Planes 0..5
 * (fracs, alphas, loss, muted, marks, energies) go straight to `gl.uniform1fv` or
 * `blood_chart_emit` with no per-frame copy.
 */
export class BloodBarEngine {
  readonly wasm: BloodMotionWasm
  readonly ptr: number
  readonly len = BAR_FLOATS
  private slots: number
  private view: Float32Array

  constructor(motion: BloodMotion, slots = 6) {
    this.wasm = motion.wasm
    this.slots = Math.min(STRIDE, Math.max(1, slots))
    this.ptr = this.wasm.blood_alloc(BAR_FLOATS * 4, 16)
    this.view = new Float32Array(this.wasm.memory.buffer, this.ptr, BAR_FLOATS)
    this.view.fill(0)
    this.view.fill(0.5, STRIDE * 4, STRIDE * 5)
    this.view.fill(0.5, STRIDE * 11, STRIDE * 12)
  }

  private planes(): Float32Array {
    if (this.view.buffer !== this.wasm.memory.buffer) {
      this.view = new Float32Array(this.wasm.memory.buffer, this.ptr, BAR_FLOATS)
    }
    return this.view
  }

  plane(i: number): Float32Array { return this.planes().subarray(STRIDE * i, STRIDE * (i + 1)) }
  get fracs(): Float32Array { return this.plane(0) }
  get alphas(): Float32Array { return this.plane(1) }
  get loss(): Float32Array { return this.plane(2) }
  get muted(): Float32Array { return this.plane(3) }
  get marks(): Float32Array { return this.plane(4) }
  get energies(): Float32Array { return this.plane(5) }
  /** Each bar's speed, in fractions a second. */
  get vels(): Float32Array { return this.plane(6) }

  /** Copy a JS-stepped state in so a hand-off mid-flight keeps position and velocity. */
  adopt(state: { fracs: ArrayLike<number>; vels: ArrayLike<number>; alphas: ArrayLike<number>; loss: ArrayLike<number>; muted: ArrayLike<number>; marks: ArrayLike<number>; energies: ArrayLike<number> }): void {
    const v = this.planes()
    for (let i = 0; i < this.slots; i++) {
      v[i] = state.fracs[i] ?? 0
      v[STRIDE + i] = state.alphas[i] ?? 0
      v[STRIDE * 2 + i] = state.loss[i] ?? 0
      v[STRIDE * 3 + i] = state.muted[i] ?? 0
      v[STRIDE * 4 + i] = state.marks[i] ?? 0.5
      v[STRIDE * 5 + i] = state.energies[i] ?? 0
      v[STRIDE * 6 + i] = state.vels[i] ?? 0
    }
  }

  /** Land every slot on rows at once (first paint). */
  seed(rows: readonly BarTargetRow[]): void {
    this.setTargets(rows)
    const v = this.planes()
    for (let i = 0; i < this.slots; i++) {
      for (let p = 0; p < 5; p++) v[STRIDE * p + i] = v[STRIDE * (7 + p) + i]!
      v[STRIDE * 5 + i] = 0
      v[STRIDE * 6 + i] = 0
    }
  }

  /** New targets; a slot past rows fades out holding its fraction. */
  setTargets(rows: readonly BarTargetRow[]): void {
    const v = this.planes()
    for (let i = 0; i < this.slots; i++) {
      const r = rows[i]
      if (r) {
        v[STRIDE * 7 + i] = clamp01(r.frac)
        v[STRIDE * 8 + i] = 1
        v[STRIDE * 9 + i] = r.loss ? 1 : 0
        v[STRIDE * 10 + i] = r.muted ? 1 : 0
        v[STRIDE * 11 + i] = r.rivalMark ?? 0.5
      } else {
        v[STRIDE * 8 + i] = 0
      }
    }
  }

  /** One Blood step; returns how many slots are still moving. */
  step(dt: number, waveElapsed: number, spring: SpringSpec, stagger = 0.022): number {
    return this.wasm.blood_bars_step(this.ptr, BAR_FLOATS, this.slots, dt, waveElapsed, stagger, spring.duration, spring.bounce)
  }

  dispose(): void { this.wasm.blood_free(this.ptr, BAR_FLOATS * 4) }
}

/**
 * A bank of 8-float spring tracks (x, v, target, duration, bounce, delay, eps, active) in wasm
 * memory, stepped as one by `blood_spring_bank_step`. Tracks are allocated and recycled by id.
 * With frame listeners it drives itself on requestAnimationFrame and sleeps (no rAF at all)
 * the moment every track has landed.
 */
export class BloodSpringPool {
  readonly wasm: BloodMotionWasm
  readonly ptr: number
  readonly capacity: number
  /** How long the last Blood step took, in microseconds of wall time. */
  lastStepUs = 0
  /** Self-driven frames since load: count, and total wall time in the Blood step and in the listeners. */
  readonly stats = { frames: 0, stepMs: 0, listenMs: 0, maxActive: 0 }
  private tracks: Float32Array
  private high = 0
  private freeIds: number[] = []
  private listeners = new Set<(pool: BloodSpringPool) => void>()
  private raf = 0
  private last = 0

  constructor(motion: BloodMotion, capacity = 256) {
    this.wasm = motion.wasm
    this.capacity = Math.max(1, capacity)
    this.ptr = this.wasm.blood_alloc(this.capacity * 32, 16)
    this.tracks = new Float32Array(this.wasm.memory.buffer, this.ptr, this.capacity * 8)
    this.tracks.fill(0)
  }

  private t(): Float32Array {
    if (this.tracks.buffer !== this.wasm.memory.buffer) {
      this.tracks = new Float32Array(this.wasm.memory.buffer, this.ptr, this.capacity * 8)
    }
    return this.tracks
  }

  /** Floats the Blood step and emitter need to see: every track ever handed out. */
  get liveLen(): number { return this.high * 8 }

  alloc(x: number, eps = 0.001): number {
    const id = this.freeIds.pop() ?? this.high++
    if (id >= this.capacity) throw new Error(`BloodSpringPool capacity ${this.capacity} exceeded`)
    const t = this.t()
    const o = id * 8
    t[o] = x; t[o + 1] = 0; t[o + 2] = x; t[o + 3] = 0.25; t[o + 4] = 0; t[o + 5] = 0; t[o + 6] = eps; t[o + 7] = 0
    return id
  }

  free(id: number): void {
    if (id < 0) return
    this.t()[id * 8 + 7] = 0
    this.freeIds.push(id)
  }

  /** Put it at x, at rest, with no animation. */
  snap(id: number, x: number): void {
    const t = this.t()
    const o = id * 8
    t[o] = x; t[o + 1] = 0; t[o + 2] = x; t[o + 5] = 0; t[o + 7] = 0
  }

  /** Put it at x moving at v, keeping its target and spring: a FLIP retarget that carries velocity. */
  place(id: number, x: number, v: number): void {
    const t = this.t()
    const o = id * 8
    t[o] = x; t[o + 1] = v; t[o + 5] = 0
    if (x !== t[o + 2] || v !== 0) { t[o + 7] = 1; this.wake() }
  }

  /** Send it to target on spring s after delay, keeping its position and velocity. */
  set(id: number, target: number, s: SpringSpec, delay = 0): void {
    const t = this.t()
    const o = id * 8
    if (t[o + 2] === target && t[o + 7] === 0 && t[o] === target) return
    t[o + 2] = target; t[o + 3] = s.duration; t[o + 4] = s.bounce; t[o + 5] = delay; t[o + 7] = 1
    this.wake()
  }

  x(id: number): number { return this.t()[id * 8]! }
  v(id: number): number { return this.t()[id * 8 + 1]! }
  target(id: number): number { return this.t()[id * 8 + 2]! }
  moving(id: number): boolean { return this.t()[id * 8 + 7]! > 0 }

  step(dt: number): number {
    const t0 = performance.now()
    const active = this.wasm.blood_spring_bank_step(this.ptr, this.liveLen, dt)
    this.lastStepUs = (performance.now() - t0) * 1000
    return active
  }

  /** Called after every self-driven step; the pool sleeps when nothing moves. */
  onFrame(fn: (pool: BloodSpringPool) => void): () => void {
    this.listeners.add(fn)
    // Springs set before anyone listened (a FLIP kick in the same effect) still need frames.
    this.wake()
    return () => { this.listeners.delete(fn) }
  }

  wake(): void {
    if (this.raf !== 0 || this.listeners.size === 0 || typeof requestAnimationFrame === "undefined") return
    this.last = performance.now()
    const tick = (now: number) => {
      this.raf = 0
      const dt = Math.min(1 / 30, Math.max(0, (now - this.last) / 1000))
      this.last = now
      const t0 = performance.now()
      const active = this.step(dt)
      const t1 = performance.now()
      for (const fn of this.listeners) fn(this)
      const st = this.stats
      st.frames++
      st.stepMs += t1 - t0
      st.listenMs += performance.now() - t1
      if (active > st.maxActive) st.maxActive = active
      if (active > 0 && this.listeners.size > 0) this.raf = requestAnimationFrame(tick)
    }
    this.raf = requestAnimationFrame(tick)
  }

  get awake(): boolean { return this.raf !== 0 }

  dispose(): void {
    if (this.raf !== 0) cancelAnimationFrame(this.raf)
    this.raf = 0
    this.listeners.clear()
    this.wasm.blood_free(this.ptr, this.capacity * 32)
  }
}

/**
 * The landing page's real 2D viscous blood-ink field, stepped in Blood and uploaded as bytes.
 * `state` is `n * n * 4` floats of [vx, vy, dx, dy] per cell; after every step the field writes
 * `n * n * 4` RGBA bytes of (dx, dy, speed, 1) straight into wasm memory, so `rgba` is the
 * `gl.texSubImage2D` view itself — no per-cell JS math, no copy. The step returns the field's
 * energy and exactly `0` once it has settled, so a caller can stop stepping (and sleeping) it.
 */
export class BloodInkField {
  readonly wasm: BloodMotionWasm
  /** Grid cells per side; the site's field is 48 x 48. */
  readonly n: number
  readonly statePtr: number
  readonly texPtr: number
  /** Floats of field state: `n * n * 4`. */
  readonly stateLen: number
  /** Bytes of texel data: `n * n * 4`. */
  readonly texLen: number
  private stateView: Float32Array
  private texView: Uint8Array

  constructor(motion: BloodMotion, n = 48) {
    this.wasm = motion.wasm
    this.n = Math.min(1024, Math.max(2, Math.floor(n)))
    this.stateLen = this.n * this.n * 4
    this.texLen = this.stateLen
    this.statePtr = this.wasm.blood_alloc(this.stateLen * 4, 16)
    this.texPtr = this.wasm.blood_alloc(this.texLen, 16)
    this.stateView = new Float32Array(this.wasm.memory.buffer, this.statePtr, this.stateLen)
    this.texView = new Uint8Array(this.wasm.memory.buffer, this.texPtr, this.texLen)
    this.stateView.fill(0)
    // 128 is neutral displacement, and a field at rest is a flat (128, 128, 128, 255) texel.
    this.resetTex()
  }

  private resetTex(): void {
    const tex = this.tex()
    for (let i = 0; i < tex.length; i += 4) {
      tex[i] = 128
      tex[i + 1] = 128
      tex[i + 2] = 128
      tex[i + 3] = 255
    }
  }

  private state(): Float32Array {
    if (this.stateView.buffer !== this.wasm.memory.buffer) {
      this.stateView = new Float32Array(this.wasm.memory.buffer, this.statePtr, this.stateLen)
    }
    return this.stateView
  }

  private tex(): Uint8Array {
    if (this.texView.buffer !== this.wasm.memory.buffer) {
      this.texView = new Uint8Array(this.wasm.memory.buffer, this.texPtr, this.texLen)
    }
    return this.texView
  }

  /** The RGBA texels to upload: (dx, dy, speed, 1), 128 neutral, displacement -0.25..0.25. */
  get rgba(): Uint8Array { return this.tex() }

  /** The raw field state, `n * n * 4` floats of [vx, vy, dx, dy] per cell, straight from wasm. */
  get state32(): Float32Array { return this.state() }

  /**
   * One Blood step. The hand is at (px, py) in unit coordinates moving (pvx, pvy) U/s; a press
   * at (kx, ky) with strength ks pushes radially outward. Returns the field's total energy, 0.0
   * once settled.
   */
  step(dt: number, px: number, py: number, pvx: number, pvy: number, kx: number, ky: number, ks: number): number {
    return this.wasm.blood_ink_field_step(
      this.statePtr, this.stateLen, this.texPtr, this.texLen,
      this.n, dt, px, py, pvx, pvy, kx, ky, ks,
    )
  }

  /** Put the field at rest: every cell neutral, every texel flat. */
  clear(): void {
    this.state().fill(0)
    this.resetTex()
  }

  dispose(): void {
    this.wasm.blood_free(this.statePtr, this.stateLen * 4)
    this.wasm.blood_free(this.texPtr, this.texLen)
  }
}

const TAU = 6.2831855

/** The same closed form as `pkg/ui/spring.blood`, in JS, for the side-by-side benchmark. */
function jsSampleSpring(duration: number, bounce: number, x0: number, v0: number, target: number, t: number): [number, number] {
  const d = duration > 0.01 ? duration : 0.01
  const w = TAU / d
  const b = bounce > 0.999 ? 0.999 : bounce < -0.999 ? -0.999 : bounce
  const z = b >= 0 ? 1 - b : 1 / (1 + b)
  const a = x0 - target
  if (a === 0 && v0 === 0) return [target, 0]
  if (Math.abs(z - 1) < 1e-4) {
    const lin = v0 + w * a
    const e = Math.exp(-w * t)
    return [target + (a + lin * t) * e, (lin - w * a - w * lin * t) * e]
  }
  if (z < 1) {
    const sigma = z * w
    const wd = w * Math.sqrt(1 - z * z)
    const sb = (v0 + sigma * a) / wd
    const e = Math.exp(-sigma * t)
    const s = Math.sin(wd * t)
    const c = Math.cos(wd * t)
    return [target + e * (a * c + sb * s), e * ((sb * wd - sigma * a) * c + (-(a * wd) - sigma * sb) * s)]
  }
  const root = Math.sqrt(z * z - 1)
  const sum = z + root
  const slow = -w / sum
  const fast = -(w * sum)
  const gap = slow - fast
  const xSlow = (v0 - fast * a) / gap
  const xFast = a - xSlow
  const dx1 = xSlow * Math.exp(slow * t)
  const dx2 = xFast * Math.exp(fast * t)
  return [target + dx1 + dx2, dx1 * slow + dx2 * fast]
}

/** Apples-to-apples JS twin of `blood_bench_springs(n, steps)`. */
export function jsBenchSprings(n: number, steps: number): number {
  const dt = 0.008333
  let sum = 0
  for (let i = 0; i < n; i++) {
    const phase = i % 4
    const bounce = phase === 0 ? 0.0 : phase === 1 ? 0.35 : phase === 2 ? 0.8 : -0.3
    const duration = 0.42 + phase * 0.11
    const target = 1.0 + (i % 7) * 0.5
    let x = 0
    let v = 0
    for (let k = 0; k < steps; k++) {
      const [nx, nv] = jsSampleSpring(duration, bounce, x, v, target, dt)
      x = nx
      v = nv
    }
    sum += x + v * 0.001
  }
  return sum
}