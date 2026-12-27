/**
 * Flat-array 48 kHz DSP kernels for IRON ABBEY's studio engine in the Requiem Audition Lab
 * (dev-only :5295 `/requiem-lab`, excluded from the public build like the rest of the lab).
 *
 * Every kernel here is written so Phase 2 can port it 1:1 into `site/wasm/requiem.blood`:
 *
 *   - kernels take `Float32Array` / `Float64Array` buffers plus plain numbers and return numbers;
 *   - all state lives in typed arrays allocated once at setup, never inside a per-sample loop;
 *   - randomness is xorshift32 only, seeded per voice, layer and round-robin, so every render is
 *     bit-for-bit deterministic;
 *   - Web Audio appears only in the wrappers at the bottom (`buildStudioDrumBank`,
 *     `buildFdnReverbIRs`), which turn finished arrays into `AudioBuffer`s.
 *
 * The drum bank synthesizes oversampled (4x / 192 kHz on every nonlinear or discontinuous voice,
 * see `VoiceDef.os`), decimates through linear-phase half-band FIRs, blocks DC at 15 Hz, bakes a
 * parallel FET smash (so the live graph never stacks a Chrome DynamicsCompressor in parallel and
 * comb-filters), adds its own gated stone room, and lands each hit at -1 dBFS through a soft knee. The reverbs are 8x8 Hadamard feedback delay networks with
 * three-band damping, rendered to impulse responses for a ConvolverNode.
 */

export type F32 = Float32Array<ArrayBuffer>
export type F64 = Float64Array<ArrayBuffer>

export const SR = 48000
export const OS = 4
export const SR_OS = SR * OS
const TAU = Math.PI * 2

/* ================================================================== Lazy Blood WASM DSP bridge */

interface RequiemDspRawExports {
  memory: WebAssembly.Memory
  __wasm_call_ctors?: () => void
  blood_alloc: (byteSize: number, align: number) => number
  blood_free: (ptr: number, byteSize: number) => void
  blood_requiem_init: (sinTabPtr: number, sinTabLen: number, hbPtr: number, hbLen: number) => number
  blood_requiem_drum_voice: (
    voiceId: number,
    layer: number,
    rr: number,
    kickHz: number,
    snareHz: number,
    anvilHz: number,
    taikoHz: number,
    sinTabPtr: number,
    sinTabLen: number,
    hbPtr: number,
    hbLen: number,
    outLPtr: number,
    outLLen: number,
    outRPtr: number,
    outRLen: number,
    osLPtr: number,
    osLLen: number,
    osRPtr: number,
    osRLen: number,
    halfPtr: number,
    halfLen: number,
    tmpLPtr: number,
    tmpLLen: number,
    tmpRPtr: number,
    tmpRLen: number,
    fdnBufPtr: number,
    fdnBufLen: number,
  ) => number
  blood_requiem_fdn_ir: (
    paramsPtr: number,
    paramsLen: number,
    outLPtr: number,
    outLLen: number,
    outRPtr: number,
    outRLen: number,
    fdnBufPtr: number,
    fdnBufLen: number,
    apBufPtr: number,
    apBufLen: number,
  ) => number
  blood_requiem_fdn_preset_ir: (
    presetId: number,
    sr: number,
    outLPtr: number,
    outLLen: number,
    outRPtr: number,
    outRLen: number,
    fdnBufPtr: number,
    fdnBufLen: number,
    apBufPtr: number,
    apBufLen: number,
  ) => number
  blood_requiem_reese_phrase: (
    nFrames: number,
    notesPtr: number,
    notesLen: number,
    noteCount: number,
    grit: number,
    seed: number,
    hbPtr: number,
    hbLen: number,
    outLPtr: number,
    outLLen: number,
    outRPtr: number,
    outRLen: number,
    osLPtr: number,
    osLLen: number,
    osRPtr: number,
    osRLen: number,
    halfPtr: number,
    halfLen: number,
  ) => number
}

interface WasmSlice {
  ptr: number
  len: number
}

interface RequiemWasmCtx {
  readonly wasm: RequiemDspRawExports
  readonly sinTab: WasmSlice
  readonly hb: WasmSlice
  outL: WasmSlice
  outR: WasmSlice
  osL: WasmSlice
  osR: WasmSlice
  half: WasmSlice
  readonly tmpL: WasmSlice
  readonly tmpR: WasmSlice
  readonly fdnBuf: WasmSlice
  readonly fdnParams: WasmSlice
  reeseNotes: WasmSlice
}

interface PendingJsBank {
  readonly voices: Partial<Record<DrumVoiceId, AudioBuffer[][]>>
  readonly full: DrumCfg
  readonly jsIds: Set<DrumVoiceId>
}

const WASM_URL = "/wasm/blood_requiem.wasm"

let wasmCtx: RequiemWasmCtx | null = null
let wasmEngineActive = false
let wasmWarmPromise: Promise<boolean> | null = null
const pendingJsBanks = new Set<PendingJsBank>()

/** Reports which DSP kernel backend is currently active (`"js"` until `/wasm/blood_requiem.wasm` is warm). */
export function requiemDspEngine(): "blood-wasm" | "js" {
  return wasmEngineActive ? "blood-wasm" : "js"
}

function allocF32(wasm: RequiemDspRawExports, len: number): WasmSlice {
  const ptr = wasm.blood_alloc(len * 4, 16) >>> 0
  if (!ptr) throw new Error("blood_requiem.wasm out of linear memory")
  return { ptr, len }
}

function allocF64(wasm: RequiemDspRawExports, len: number): WasmSlice {
  const ptr = wasm.blood_alloc(len * 8, 16) >>> 0
  if (!ptr) throw new Error("blood_requiem.wasm out of linear memory")
  return { ptr, len }
}

function ensureWasmOutCap(ctx: RequiemWasmCtx, n: number): void {
  if (n <= ctx.outL.len) return
  const next = Math.max(n, ctx.outL.len * 2)
  ctx.wasm.blood_free(ctx.outL.ptr, ctx.outL.len * 4)
  ctx.wasm.blood_free(ctx.outR.ptr, ctx.outR.len * 4)
  ctx.outL = allocF32(ctx.wasm, next)
  ctx.outR = allocF32(ctx.wasm, next)
}

function ensureWasmOsCap(ctx: RequiemWasmCtx, nOs: number): void {
  if (nOs <= ctx.osL.len && (nOs >> 1) <= ctx.half.len) return
  const nextOs = Math.max(nOs, ctx.osL.len * 2)
  const nextHalf = (nextOs >> 1) + 8
  ctx.wasm.blood_free(ctx.osL.ptr, ctx.osL.len * 4)
  ctx.wasm.blood_free(ctx.osR.ptr, ctx.osR.len * 4)
  ctx.wasm.blood_free(ctx.half.ptr, ctx.half.len * 4)
  ctx.osL = allocF32(ctx.wasm, nextOs)
  ctx.osR = allocF32(ctx.wasm, nextOs)
  ctx.half = allocF32(ctx.wasm, nextHalf)
}

function ensureWasmNotesCap(ctx: RequiemWasmCtx, floats: number): void {
  if (floats <= ctx.reeseNotes.len) return
  const next = Math.max(floats, ctx.reeseNotes.len * 2)
  ctx.wasm.blood_free(ctx.reeseNotes.ptr, ctx.reeseNotes.len * 8)
  ctx.reeseNotes = allocF64(ctx.wasm, next)
}

async function instantiateRequiemDspWasm(): Promise<RequiemDspRawExports> {
  if (typeof document !== "undefined" || (typeof location !== "undefined" && /^https?:/i.test(location.href))) {
    const res = await fetch(WASM_URL)
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${WASM_URL}`)
    if (
      typeof WebAssembly.instantiateStreaming === "function" &&
      (res.headers.get("content-type") ?? "").includes("application/wasm")
    ) {
      try {
        const { instance } = await WebAssembly.instantiateStreaming(res, {})
        return instance.exports as unknown as RequiemDspRawExports
      } catch {
        const retry = await fetch(WASM_URL)
        if (!retry.ok) throw new Error(`HTTP ${retry.status} loading ${WASM_URL}`)
        const { instance } = await WebAssembly.instantiate(await retry.arrayBuffer(), {})
        return instance.exports as unknown as RequiemDspRawExports
      }
    }
    const { instance } = await WebAssembly.instantiate(await res.arrayBuffer(), {})
    return instance.exports as unknown as RequiemDspRawExports
  }

  // Headless Bun / Node runtime fallback without static bundler asset imports
  const fsSpec = "node:" + "fs/promises"
  const urlSpec = "node:" + "url"
  const pathSpec = "node:" + "path"
  const [{ readFile }, { fileURLToPath }, { dirname, resolve }] = await Promise.all([
    import(/* @vite-ignore */ fsSpec) as Promise<{ readFile: (p: string) => Promise<Uint8Array> }>,
    import(/* @vite-ignore */ urlSpec) as Promise<{ fileURLToPath: (u: string) => string }>,
    import(/* @vite-ignore */ pathSpec) as Promise<{ dirname: (p: string) => string; resolve: (...p: string[]) => string }>,
  ])
  const here = dirname(fileURLToPath(import.meta.url))
  const diskBytes = await readFile(resolve(here, "..", "..", "public", "wasm", "blood_requiem.wasm"))
  const { instance } = await WebAssembly.instantiate(diskBytes, {})
  return instance.exports as unknown as RequiemDspRawExports
}

function initRequiemWasmCtx(wasm: RequiemDspRawExports): RequiemWasmCtx {
  if (typeof wasm.__wasm_call_ctors === "function") wasm.__wasm_call_ctors()
  const sinTab = allocF32(wasm, 4098)
  const hb = allocF64(wasm, 16)
  const outL = allocF32(wasm, 420000)
  const outR = allocF32(wasm, 420000)
  const osL = allocF32(wasm, 420000)
  const osR = allocF32(wasm, 420000)
  const half = allocF32(wasm, 210008)
  const tmpL = allocF32(wasm, 110000)
  const tmpR = allocF32(wasm, 110000)
  const fdnBuf = allocF32(wasm, 65536)
  const fdnParams = allocF64(wasm, 32)
  const reeseNotes = allocF64(wasm, 256)
  const ok = wasm.blood_requiem_init(sinTab.ptr, sinTab.len, hb.ptr, hb.len)
  if (ok !== 1) throw new Error("blood_requiem_init failed")
  const ctx: RequiemWasmCtx = { wasm, sinTab, hb, outL, outR, osL, osR, half, tmpL, tmpR, fdnBuf, fdnParams, reeseNotes }
  return ctx
}

/**
 * Lazily fetches and initializes `/wasm/blood_requiem.wasm` (0 bytes loaded on cold page load).
 * Upgrades any in-flight or cached JS-fallback drum banks in-place and resolves `true` when active.
 */
export function warmRequiemDspWasm(): Promise<boolean> {
  if (wasmEngineActive && wasmCtx) return Promise.resolve(true)
  if (!wasmWarmPromise) {
    wasmWarmPromise = (async () => {
      try {
        const raw = await instantiateRequiemDspWasm()
        const ctx = initRequiemWasmCtx(raw)
        // Pre-tier WASM SIMD hot loops (1 short hit per kernel family) before marking warm
        const warmCfg: DrumCfg = { kickHz: 49, snareHz: 196, anvilHz: 311.1, taikoHz: 73.4 }
        for (const id of ["kickApoc", "hatC", "snare", "clap", "anvil", "rim", "taiko"] as const) {
          renderVoiceWasm(ctx, id, 0, 0, warmCfg)
        }
        wasmCtx = ctx
        for (const pending of pendingJsBanks) {
          upgradePendingBankToWasm(ctx, pending)
        }
        pendingJsBanks.clear()
        wasmEngineActive = true
        return true
      } catch {
        wasmWarmPromise = null
        return false
      }
    })()
  }
  return wasmWarmPromise
}

/* ================================================================== PRNG and fast math */

/** xorshift32: the next state. A non-zero state never reaches zero. */
export function xorshift32(s: number): number {
  s ^= s << 13
  s ^= s >>> 17
  s ^= s << 5
  return s >>> 0
}

/** A non-zero xorshift32 seed from three small integers (voice, layer, round-robin). */
export function seedOf(a: number, b: number, c: number): number {
  let h = (0x811c9dc5 ^ a) >>> 0
  h = Math.imul(h ^ (b + 0x9e37), 0x01000193) >>> 0
  h = Math.imul(h ^ (c + 0x79b9), 0x01000193) >>> 0
  h = xorshift32(h | 1)
  return h === 0 ? 0x9e3779b9 : h
}

/** Uniform in [-1, 1) from an xorshift32 state. */
export function bipolar(s: number): number {
  return s / 2147483648 - 1
}

/** Lambert's 7th-order continued fraction for tanh: under 2e-5 error, clamped past |x| = 4.97. */
export function fastTanh(x: number): number {
  if (x > 4.97) return 1
  if (x < -4.97) return -1
  const x2 = x * x
  return (x * (135135 + x2 * (17325 + x2 * (378 + x2)))) / (135135 + x2 * (62370 + x2 * (3150 + x2 * 28)))
}

/** The bounded asymmetric triode/tape stage: tanh(g x + 0.16 tanh(x)^2). Grows a 2nd harmonic, |out| <= 1. */
export function asymSat(x: number, g: number): number {
  const t = fastTanh(x)
  return fastTanh(g * x + 0.16 * t * t)
}

/** Unity below `T`, then a tanh knee that approaches `C` (> T). Monotonic, C1-continuous, |out| < C. */
export function kneeClip(x: number, T: number, C: number): number {
  const a = x < 0 ? -x : x
  if (a <= T) return x
  const y = T + (C - T) * fastTanh((a - T) / (C - T))
  return x < 0 ? -y : y
}

const SIN_N = 4096
const SIN_TAB: F32 = (() => {
  const t = new Float32Array(SIN_N + 1)
  for (let i = 0; i <= SIN_N; i++) t[i] = Math.sin((TAU * i) / SIN_N)
  return t
})()

/** sin(2 pi p) for a phase p in [0, 1), from a 4096-point table with linear interpolation (7e-8 error). */
export function sinCycle(p: number): number {
  const x = p * SIN_N
  const i = x | 0
  const a = SIN_TAB[i]!
  return a + (SIN_TAB[i + 1]! - a) * (x - i)
}

/** PolyBLEP residual for a band-limited step at phase t (0..1) with phase increment dt. */
export function polyBlep(t: number, dt: number): number {
  if (t < dt) { const x = t / dt; return x + x - x * x - 1 }
  if (t > 1 - dt) { const x = (t - 1) / dt; return x * x + x + x + 1 }
  return 0
}

/* ================================================================== WaveShaper curves */

/** Every shaper curve spans x in [-4, +4]: feed it through this 0.25 pre-gain so it never clamps at +-1 or folds back. */
export const CURVE_SPAN = 4
export const CURVE_PRE = 1 / CURVE_SPAN

/** f(u) = tanh(g * 4u + 0.16 * tanh(4u)^2) over u in [-1, 1] (odd length, so 0 maps exactly to 0). */
export function boundedAsymCurve(n: number, g: number): F32 {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const x = CURVE_SPAN * ((2 * i) / (n - 1) - 1)
    const t = Math.tanh(x)
    c[i] = Math.tanh(g * x + 0.16 * t * t)
  }
  return c
}

/** A symmetric soft clipper over x in [-4, 4]: unity below T, a tanh knee into the ceiling C. */
export function kneeClipCurve(n: number, T: number, C: number): F32 {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const x = CURVE_SPAN * ((2 * i) / (n - 1) - 1)
    const a = Math.abs(x)
    const y = a <= T ? a : T + (C - T) * Math.tanh((a - T) / (C - T))
    c[i] = x < 0 ? -y : y
  }
  return c
}

/** The final safety ceiling: identity over [-1, 1] clamped at +-C. Run it with oversample "none" (no filter overshoot). */
export function ceilingCurve(n: number, C: number): F32 {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const x = (2 * i) / (n - 1) - 1
    c[i] = x > C ? C : x < -C ? -C : x
  }
  return c
}

/** A sidechain shaper: input is the summed duck envelopes (>= 0), output -depth * clamp(x, 0, 1) added to a gain of 1. */
export function duckCurve(n: number, depth: number): F32 {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const x = (2 * i) / (n - 1) - 1
    c[i] = -depth * (x <= 0 ? 0 : x >= 1 ? 1 : x)
  }
  return c
}

/**
 * The kick duck's shape: 0 -> 1 in `attackMs` (raised cosine), held under the kick body for `holdMs`,
 * then an S-curve (smoothstep) back to 0 at `totalMs`.
 */
export function duckEnvelope(out: F32, sr: number, attackMs: number, holdMs: number, totalMs: number): number {
  const a = Math.max(1, Math.round((attackMs * sr) / 1000))
  const h = a + Math.round((holdMs * sr) / 1000)
  const n = Math.min(out.length, Math.round((totalMs * sr) / 1000))
  for (let i = 0; i < n; i++) {
    if (i < a) out[i] = 0.5 - 0.5 * Math.cos((Math.PI * i) / a)
    else if (i < h) out[i] = 1
    else { const x = (i - h) / Math.max(1, n - h); out[i] = 1 - x * x * (3 - 2 * x) }
  }
  return n
}

/* ================================================================== mid/side */

/** In place: (L, R) -> (M, S) with M = (L + R) / 2, S = (L - R) / 2. */
export function encodeMS(L: F32, R: F32, n: number): void {
  for (let i = 0; i < n; i++) { const l = L[i]!, r = R[i]!; L[i] = 0.5 * (l + r); R[i] = 0.5 * (l - r) }
}

/** In place: (M, S) -> (L, R) with the side scaled by `width` (0 = mono, 1 = unchanged). */
export function decodeMS(M: F32, S: F32, n: number, width = 1): void {
  for (let i = 0; i < n; i++) { const m = M[i]!, s = S[i]! * width; M[i] = m + s; S[i] = m - s }
}

/* ================================================================== biquads, SVF, DC */

export const BQ_LP = 0
export const BQ_HP = 1
export const BQ_BP = 2
export const BQ_PEAK = 3
export const BQ_LOSHELF = 4
export const BQ_HISHELF = 5

/** RBJ cookbook biquad into c[o..o+4] = b0 b1 b2 a1 a2 (a0-normalised). Band-pass has 0 dB peak gain. */
export function biquadDesign(c: F64, o: number, type: number, f: number, q: number, db: number, sr: number): void {
  const w = (TAU * Math.min(f, sr * 0.49)) / sr
  const cs = Math.cos(w), sn = Math.sin(w)
  const al = sn / (2 * q)
  const A = Math.pow(10, db / 40)
  let b0 = 1, b1 = 0, b2 = 0, a0 = 1, a1 = 0, a2 = 0
  if (type === BQ_LP) { b0 = (1 - cs) / 2; b1 = 1 - cs; b2 = b0; a0 = 1 + al; a1 = -2 * cs; a2 = 1 - al }
  else if (type === BQ_HP) { b0 = (1 + cs) / 2; b1 = -(1 + cs); b2 = b0; a0 = 1 + al; a1 = -2 * cs; a2 = 1 - al }
  else if (type === BQ_BP) { b0 = al; b1 = 0; b2 = -al; a0 = 1 + al; a1 = -2 * cs; a2 = 1 - al }
  else if (type === BQ_PEAK) { b0 = 1 + al * A; b1 = -2 * cs; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * cs; a2 = 1 - al / A }
  else {
    const sq = 2 * Math.sqrt(A) * al
    if (type === BQ_LOSHELF) {
      b0 = A * (A + 1 - (A - 1) * cs + sq); b1 = 2 * A * (A - 1 - (A + 1) * cs); b2 = A * (A + 1 - (A - 1) * cs - sq)
      a0 = A + 1 + (A - 1) * cs + sq; a1 = -2 * (A - 1 + (A + 1) * cs); a2 = A + 1 + (A - 1) * cs - sq
    } else {
      b0 = A * (A + 1 + (A - 1) * cs + sq); b1 = -2 * A * (A - 1 + (A + 1) * cs); b2 = A * (A + 1 + (A - 1) * cs - sq)
      a0 = A + 1 - (A - 1) * cs + sq; a1 = 2 * (A - 1 - (A + 1) * cs); a2 = A + 1 - (A - 1) * cs - sq
    }
  }
  c[o] = b0 / a0; c[o + 1] = b1 / a0; c[o + 2] = b2 / a0; c[o + 3] = a1 / a0; c[o + 4] = a2 / a0
}

/** Transposed direct form II over x[n0..n1) in place; st[so], st[so + 1] carry state between calls. */
export function biquadRun(x: F32, n0: number, n1: number, c: F64, o: number, st: F64, so: number): void {
  const b0 = c[o]!, b1 = c[o + 1]!, b2 = c[o + 2]!, a1 = c[o + 3]!, a2 = c[o + 4]!
  let z1 = st[so]!, z2 = st[so + 1]!
  for (let i = n0; i < n1; i++) {
    const xi = x[i]!
    const y = b0 * xi + z1
    z1 = b1 * xi - a1 * y + z2
    z2 = b2 * xi - a2 * y
    x[i] = y
  }
  st[so] = z1
  st[so + 1] = z2
}

/** One sample of a TDF-II biquad (for loops that mix several filters per sample). */
export function biquadTick(xi: number, c: F64, o: number, st: F64, so: number): number {
  const y = c[o]! * xi + st[so]!
  st[so] = c[o + 1]! * xi - c[o + 3]! * y + st[so + 1]!
  st[so + 1] = c[o + 2]! * xi - c[o + 4]! * y
  return y
}

/** TPT state-variable filter prewarp: g = tan(pi f / sr). */
export function svfG(f: number, sr: number): number {
  return Math.tan((Math.PI * Math.min(f, sr * 0.49)) / sr)
}

/**
 * One sample of Zavalishin's TPT state-variable filter (zero-delay feedback, stable under fast
 * modulation). st[so..so+1] are the integrator states; the low/band/high outputs land in
 * st[so+2], st[so+3], st[so+4]. k = 1 / Q.
 */
export function svfTick(x: number, g: number, k: number, st: F64, so: number): void {
  const ic1 = st[so]!, ic2 = st[so + 1]!
  const a1 = 1 / (1 + g * (g + k))
  const a2 = g * a1
  const a3 = g * a2
  const v3 = x - ic2
  const v1 = a1 * ic1 + a2 * v3
  const v2 = ic2 + a2 * ic1 + a3 * v3
  st[so] = 2 * v1 - ic1
  st[so + 1] = 2 * v2 - ic2
  st[so + 2] = v2
  st[so + 3] = v1
  st[so + 4] = x - k * v1 - v2
}

/** One-pole DC blocker y = x - x1 + R y1 at `hz`, in place; st[so] = x1, st[so + 1] = y1. */
export function dcBlock(x: F32, n0: number, n1: number, sr: number, hz: number, st: F64, so: number): void {
  const R = Math.exp((-TAU * hz) / sr)
  let x1 = st[so]!, y1 = st[so + 1]!
  for (let i = n0; i < n1; i++) {
    const xi = x[i]!
    const y = xi - x1 + R * y1
    x1 = xi
    y1 = y
    x[i] = y
  }
  st[so] = x1
  st[so + 1] = y1
}

/* ================================================================== 4x decimation */

/** One side of a Blackman half-band FIR: the odd taps h1, h3, ... (the centre tap is 0.5, the even taps 0). */
function halfbandTaps(N: number): F64 {
  const M = (N - 1) / 2
  const J = (M + 1) >> 1
  const h = new Float64Array(J)
  let sum = 0
  for (let k = 0; k < J; k++) {
    const j = 2 * k + 1
    const n = M + j
    const w = 0.42 - 0.5 * Math.cos((TAU * n) / (N - 1)) + 0.08 * Math.cos((2 * TAU * n) / (N - 1))
    h[k] = (0.5 * Math.sin((Math.PI * j) / 2)) / ((Math.PI * j) / 2) * w
    sum += 2 * h[k]!
  }
  const s = 0.5 / sum
  for (let k = 0; k < J; k++) h[k]! *= s
  return h
}
/** 192 -> 96 kHz: only has to keep 72 kHz+ from folding onto 0..24 kHz, so 15 taps. */
const HB_A = halfbandTaps(15)
/** 96 -> 48 kHz: flat to about 18 kHz, -74 dB from 29.6 kHz. */
const HB_B = halfbandTaps(47)

/** Zero-phase half-band decimate-by-2: y[m] = x[2m]/2 + sum h_j (x[2m-j] + x[2m+j]). Returns floor(n / 2). */
export function decimate2(x: F32, n: number, y: F32, taps: F64): number {
  const m = n >> 1
  const J = taps.length
  const reach = 2 * J - 1
  for (let i = 0; i < m; i++) {
    const c = 2 * i
    let acc = 0.5 * x[c]!
    if (c >= reach && c + reach < n) {
      for (let k = 0; k < J; k++) { const j = 2 * k + 1; acc += taps[k]! * (x[c - j]! + x[c + j]!) }
    } else {
      for (let k = 0; k < J; k++) {
        const j = 2 * k + 1
        acc += taps[k]! * ((c - j >= 0 ? x[c - j]! : 0) + (c + j < n ? x[c + j]! : 0))
      }
    }
    y[i] = acc
  }
  return m
}

/** Bring a render at 48 kHz x os (1, 2 or 4) down to 48 kHz. */
export function downsample(x: F32, n: number, y: F32, half: F32, os: number): number {
  if (os === 4) return decimate4(x, n, y, half)
  if (os === 2) return decimate2(x, n, y, HB_B)
  for (let i = 0; i < n; i++) y[i] = x[i]!
  return n
}

/** 192 kHz -> 48 kHz through both half-bands; `half` needs n / 2 samples. Returns floor(n / 4). */
export function decimate4(x: F32, n: number, y: F32, half: F32): number {
  const m = decimate2(x, n, half, HB_A)
  return decimate2(half, m, y, HB_B)
}

/* ================================================================== dynamics */

/**
 * The baked parallel FET smash. A copy (high-passed at `hpHz` when > 0) is crushed 20:1 above
 * `thrDb` under its own peak with a 0.1 ms attack and `relMs` release, brought back up to the
 * copy's peak, and mixed under the dry at `mix`. Stereo-linked when R is given. tmpL/tmpR hold the copy.
 */
export function parallelSmash(L: F32, R: F32 | null, n: number, sr: number, mix: number, thrDb: number, relMs: number, hpHz: number, tmpL: F32, tmpR: F32 | null): void {
  if (mix <= 0 || n === 0) return
  const stereo = R !== null && tmpR !== null
  for (let i = 0; i < n; i++) tmpL[i] = L[i]!
  if (stereo) for (let i = 0; i < n; i++) tmpR![i] = R![i]!
  if (hpHz > 0) {
    const c = new Float64Array(5)
    const st = new Float64Array(4)
    biquadDesign(c, 0, BQ_HP, hpHz, 0.7071, 0, sr)
    biquadRun(tmpL, 0, n, c, 0, st, 0)
    if (stereo) biquadRun(tmpR!, 0, n, c, 0, st, 2)
  }
  let pk = 0
  for (let i = 0; i < n; i++) {
    const a = Math.abs(tmpL[i]!)
    const b = stereo ? Math.abs(tmpR![i]!) : 0
    if (a > pk) pk = a
    if (b > pk) pk = b
  }
  if (pk < 1e-9) return
  const thr = pk * Math.pow(10, thrDb / 20)
  const att = Math.exp(-1 / (0.0001 * sr))
  const rel = Math.exp(-1 / ((relMs / 1000) * sr))
  const expo = 1 - 1 / 20
  let env = 0, opk = 0
  for (let i = 0; i < n; i++) {
    const a = Math.abs(tmpL[i]!)
    const b = stereo ? Math.abs(tmpR![i]!) : 0
    const lvl = a > b ? a : b
    env = lvl > env ? att * env + (1 - att) * lvl : rel * env + (1 - rel) * lvl
    const g = env > thr ? Math.pow(thr / env, expo) : 1
    const l = tmpL[i]! * g
    tmpL[i] = l
    if (Math.abs(l) > opk) opk = Math.abs(l)
    if (stereo) { const r = tmpR![i]! * g; tmpR![i] = r; if (Math.abs(r) > opk) opk = Math.abs(r) }
  }
  const k = opk > 1e-9 ? (mix * pk) / opk : 0
  for (let i = 0; i < n; i++) L[i]! += k * tmpL[i]!
  if (stereo) for (let i = 0; i < n; i++) R![i]! += k * tmpR![i]!
}

/** Scale so the peak lands at `over` x `ceiling`, then a soft knee from `kneeAt` x ceiling: the hit tops out at `ceiling`. */
export function normalizeKnee(L: F32, R: F32 | null, n: number, ceiling: number, over: number, kneeAt: number): void {
  let pk = 0
  for (let i = 0; i < n; i++) {
    const a = Math.abs(L[i]!)
    if (a > pk) pk = a
    if (R) { const b = Math.abs(R[i]!); if (b > pk) pk = b }
  }
  if (pk < 1e-12) return
  const k = (ceiling * over) / pk
  const T = ceiling * kneeAt
  for (let i = 0; i < n; i++) {
    L[i] = kneeClip(L[i]! * k, T, ceiling)
    if (R) R[i] = kneeClip(R[i]! * k, T, ceiling)
  }
}

/* ================================================================== 8x8 Hadamard FDN */

export interface FdnSpec {
  /** Eight line lengths (ms); each is rounded up to a prime sample count so no two share a factor. */
  delaysMs: readonly number[]
  /** RT60 (s) below `fLow`, between `fLow` and `fHigh`, and above `fHigh`. */
  rtLow: number
  rtMid: number
  rtHigh: number
  fLow: number
  fHigh: number
  /** Series input allpass diffusers per channel (ms) and their gain. */
  diffuseMs: readonly number[]
  diffuseG: number
  /** The diffused input sent straight to the outputs: the early onset before the first line returns. */
  early: number
}

export interface Fdn {
  len: Int32Array
  off: Int32Array
  pos: Int32Array
  buf: F32
  gLo: F64
  gMid: F64
  gHi: F64
  cLo: number
  cHi: number
  lo: F64
  hi: F64
  y: F64
  apLen: Int32Array
  apOff: Int32Array
  apPos: Int32Array
  apBuf: F32
  apG: number
  early: number
}

function isPrime(n: number): boolean {
  if (n < 2) return false
  if (n % 2 === 0) return n === 2
  for (let d = 3; d * d <= n; d += 2) if (n % d === 0) return false
  return true
}
function primeAtLeast(n: number): number {
  let p = Math.max(2, Math.round(n))
  while (!isPrime(p)) p++
  return p
}

/** Mutually-prime line lengths, per-line three-band loop gains (10^(-3 d / (RT sr))), and diffuser buffers. */
export function fdnCreate(spec: FdnSpec, sr: number): Fdn {
  const len = new Int32Array(8)
  const off = new Int32Array(8)
  let total = 0
  for (let k = 0; k < 8; k++) {
    let p = primeAtLeast((spec.delaysMs[k]! * sr) / 1000)
    for (let j = 0; j < k; j++) if (len[j] === p) p = primeAtLeast(p + 1)
    len[k] = p
    off[k] = total
    total += p
  }
  const gLo = new Float64Array(8), gMid = new Float64Array(8), gHi = new Float64Array(8)
  for (let k = 0; k < 8; k++) {
    gLo[k] = Math.pow(10, (-3 * len[k]!) / (spec.rtLow * sr))
    gMid[k] = Math.pow(10, (-3 * len[k]!) / (spec.rtMid * sr))
    gHi[k] = Math.pow(10, (-3 * len[k]!) / (spec.rtHigh * sr))
  }
  const nd = spec.diffuseMs.length
  const apLen = new Int32Array(2 * nd)
  const apOff = new Int32Array(2 * nd)
  let apTotal = 0
  for (let ch = 0; ch < 2; ch++) {
    for (let j = 0; j < nd; j++) {
      // The right channel's diffusers run 7 % longer: the two inputs never smear alike.
      const p = primeAtLeast((spec.diffuseMs[j]! * (ch ? 1.07 : 1) * sr) / 1000)
      apLen[ch * nd + j] = p
      apOff[ch * nd + j] = apTotal
      apTotal += p
    }
  }
  return {
    len, off, pos: new Int32Array(8), buf: new Float32Array(total),
    gLo, gMid, gHi,
    cLo: 1 - Math.exp((-TAU * spec.fLow) / sr),
    cHi: 1 - Math.exp((-TAU * spec.fHigh) / sr),
    lo: new Float64Array(8), hi: new Float64Array(8), y: new Float64Array(8),
    apLen, apOff, apPos: new Int32Array(2 * nd), apBuf: new Float32Array(Math.max(1, apTotal)), apG: spec.diffuseG,
    early: spec.early,
  }
}

/**
 * Run the FDN over output samples [n0, n1): inputs are read while i < inN (zero after), and the
 * wet result is written (not added) to outL / outR.
 */
export function fdnRun(f: Fdn, inL: F32 | null, inR: F32 | null, inN: number, outL: F32, outR: F32, n0: number, n1: number): void {
  const { len, off, pos, buf, gLo, gMid, gHi, lo, hi, y, apLen, apOff, apPos, apBuf } = f
  const cLo = f.cLo, cHi = f.cHi, apG = f.apG, early = f.early
  const nd = apLen.length >> 1
  const norm = 1 / Math.sqrt(8)
  for (let i = n0; i < n1; i++) {
    let xl = inL && i < inN ? inL[i]! : 0
    let xr = inR && i < inN ? inR[i]! : inL && i < inN ? inL[i]! : 0
    // Series Schroeder allpasses: v = x + g d; y = d - g v.
    for (let j = 0; j < nd; j++) {
      const a = j, b = nd + j
      const pa = apOff[a]! + apPos[a]!, pb = apOff[b]! + apPos[b]!
      const da = apBuf[pa]!, db = apBuf[pb]!
      const va = xl + apG * da, vb = xr + apG * db
      apBuf[pa] = va
      apBuf[pb] = vb
      xl = da - apG * va
      xr = db - apG * vb
      apPos[a] = apPos[a]! + 1 === apLen[a]! ? 0 : apPos[a]! + 1
      apPos[b] = apPos[b]! + 1 === apLen[b]! ? 0 : apPos[b]! + 1
    }
    for (let k = 0; k < 8; k++) {
      const d = buf[off[k]! + pos[k]!]!
      const l = lo[k]! + cLo * (d - lo[k]!)
      const h = hi[k]! + cHi * (d - hi[k]!)
      lo[k] = l
      hi[k] = h
      // DC gets gLo, the band between fLow and fHigh gets gMid, the top gets gHi.
      y[k] = gHi[k]! * d + (gMid[k]! - gHi[k]!) * h + (gLo[k]! - gMid[k]!) * l
    }
    const y0 = y[0]!, y1 = y[1]!, y2 = y[2]!, y3 = y[3]!, y4 = y[4]!, y5 = y[5]!, y6 = y[6]!, y7 = y[7]!
    // Output taps: Hadamard rows 1 and 2 (orthogonal, so L and R decorrelate).
    outL[i] = (early * xl + (y0 - y1 + y2 - y3 + y4 - y5 + y6 - y7)) * norm
    outR[i] = (early * xr + (y0 + y1 - y2 - y3 + y4 + y5 - y6 - y7)) * norm
    // Fast Walsh-Hadamard, unrolled: three butterfly stages, then 1/sqrt(8) keeps the loop lossless.
    const a0 = y0 + y1, a1 = y0 - y1, a2 = y2 + y3, a3 = y2 - y3, a4 = y4 + y5, a5 = y4 - y5, a6 = y6 + y7, a7 = y6 - y7
    const b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3, b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7
    // Inputs enter on Hadamard rows 3 (L) and 4 (R): +-+- patterns orthogonal to the output taps.
    const il = 0.5 * xl, ir = 0.5 * xr
    y[0] = (b0 + b4) * norm + il + ir
    y[1] = (b1 + b5) * norm - il + ir
    y[2] = (b2 + b6) * norm - il + ir
    y[3] = (b3 + b7) * norm + il + ir
    y[4] = (b0 - b4) * norm + il - ir
    y[5] = (b1 - b5) * norm - il - ir
    y[6] = (b2 - b6) * norm - il - ir
    y[7] = (b3 - b7) * norm + il - ir
    for (let k = 0; k < 8; k++) {
      const p = pos[k]!
      buf[off[k]! + p] = y[k]!
      pos[k] = p + 1 === len[k]! ? 0 : p + 1
    }
  }
}

/** The 8.6 s limestone cathedral nave: stone mids linger, highs die warm by 2.2 s. */
export const NAVE_FDN: FdnSpec = {
  delaysMs: [23.3, 29.9, 37.1, 43.7, 53.9, 61.3, 71.9, 83.3],
  rtLow: 6.8, rtMid: 7.6, rtHigh: 2.2, fLow: 260, fHigh: 2600,
  diffuseMs: [4.7, 7.9, 11.3, 16.1], diffuseG: 0.62, early: 0.35,
}
/** EMT-140 style plate: dense, bright, 1.6 s. */
export const PLATE_FDN: FdnSpec = {
  delaysMs: [6.1, 7.3, 8.9, 10.3, 11.9, 13.7, 15.7, 17.9],
  rtLow: 1.2, rtMid: 1.6, rtHigh: 1.0, fLow: 300, fHigh: 7000,
  diffuseMs: [1.3, 2.1, 3.7, 5.3], diffuseG: 0.7, early: 0.4,
}
/** The dark, small stone room the industrial snare and clap are gated through. */
export const STONE_ROOM_FDN: FdnSpec = {
  delaysMs: [5.3, 6.9, 8.3, 9.7, 11.3, 12.9, 14.7, 16.9],
  rtLow: 0.62, rtMid: 0.55, rtHigh: 0.24, fLow: 250, fHigh: 3200,
  diffuseMs: [1.1, 1.9, 3.1], diffuseG: 0.6, early: 0.5,
}
/** A wooden-floored hall for the taiko ensemble: 0.9 s. */
export const TAIKO_ROOM_FDN: FdnSpec = {
  delaysMs: [9.7, 12.1, 14.9, 17.3, 20.3, 23.9, 27.1, 31.3],
  rtLow: 1.0, rtMid: 0.9, rtHigh: 0.42, fLow: 220, fHigh: 2800,
  diffuseMs: [1.7, 2.9, 4.3], diffuseG: 0.62, early: 0.45,
}

export interface IrPost {
  /** 2nd-order Butterworth high-pass (Hz), 0 for none. */
  hpHz: number
  /** A peaking cut (dB) at `scoopHz`, 0 for none. */
  scoopDb: number
  scoopHz: number
  /** Seconds faded to silence at the end. */
  fade: number
}

/**
 * An FDN's stereo impulse response: `preMs` of silence, the network's answer to one impulse, the
 * post EQ, a fade, and each channel energy-normalised to 1 (so a ConvolverNode with normalize = false
 * neither booms nor vanishes).
 */
export function renderFdnIR(spec: FdnSpec, sr: number, seconds: number, preMs: number, post: IrPost): [F32, F32] {
  const n = Math.floor(seconds * sr)
  const ctx = wasmCtx
  if (ctx && n > 0 && spec.delaysMs.length === 8 && spec.diffuseMs.length <= 8) {
    ensureWasmOutCap(ctx, n)
    const pView = new Float64Array(ctx.wasm.memory.buffer, ctx.fdnParams.ptr, 32)
    for (let k = 0; k < 8; k++) pView[k] = spec.delaysMs[k]!
    pView[8] = spec.rtLow
    pView[9] = spec.rtMid
    pView[10] = spec.rtHigh
    pView[11] = spec.fLow
    pView[12] = spec.fHigh
    pView[13] = spec.diffuseMs.length
    for (let k = 0; k < 8; k++) pView[14 + k] = spec.diffuseMs[k] ?? 0
    pView[22] = spec.diffuseG
    pView[23] = spec.early
    pView[24] = sr
    pView[25] = seconds
    pView[26] = preMs
    pView[27] = post.hpHz
    pView[28] = post.scoopDb
    pView[29] = post.scoopHz
    pView[30] = post.fade
    const rendered = ctx.wasm.blood_requiem_fdn_ir(
      ctx.fdnParams.ptr,
      31,
      ctx.outL.ptr,
      ctx.outL.len,
      ctx.outR.ptr,
      ctx.outR.len,
      ctx.fdnBuf.ptr,
      ctx.fdnBuf.len,
      ctx.osR.ptr,
      ctx.osR.len,
    ) >>> 0
    if (rendered === n) {
      const mem = ctx.wasm.memory.buffer
      const L: F32 = new Float32Array(n)
      const R: F32 = new Float32Array(n)
      L.set(new Float32Array(mem, ctx.outL.ptr, n))
      R.set(new Float32Array(mem, ctx.outR.ptr, n))
      return [L, R]
    }
  }
  const pre = Math.floor((preMs * sr) / 1000)
  const L = new Float32Array(n), R = new Float32Array(n)
  const f = fdnCreate(spec, sr)
  const imp = new Float32Array(1)
  imp[0] = 1
  const m = n - pre
  const wl = new Float32Array(m), wr = new Float32Array(m)
  fdnRun(f, imp, null, 1, wl, wr, 0, m)
  const c = new Float64Array(10)
  const st = new Float64Array(8)
  if (post.hpHz > 0) {
    biquadDesign(c, 0, BQ_HP, post.hpHz, 0.7071, 0, sr)
    biquadRun(wl, 0, m, c, 0, st, 0)
    biquadRun(wr, 0, m, c, 0, st, 2)
  }
  if (post.scoopDb !== 0) {
    biquadDesign(c, 5, BQ_PEAK, post.scoopHz, 1, post.scoopDb, sr)
    biquadRun(wl, 0, m, c, 5, st, 4)
    biquadRun(wr, 0, m, c, 5, st, 6)
  }
  L.set(wl, pre)
  R.set(wr, pre)
  const fadeN = Math.min(n, Math.floor(post.fade * sr))
  for (let i = n - fadeN; i < n; i++) { const g = (n - i) / fadeN; L[i]! *= g; R[i]! *= g }
  for (const ch of [L, R]) {
    let e = 0
    for (let i = 0; i < n; i++) e += ch[i]! * ch[i]!
    const k = e > 0 ? 1 / Math.sqrt(e) : 1
    for (let i = 0; i < n; i++) ch[i]! *= k
  }
  return [L, R]
}

/** The 0.42 s decorrelated dark stone room the gated snare and clap are baked through (as an IR, for a live convolver). */
export function buildShortStoneRoomIR(sr: number): [F32, F32] {
  return renderFdnIR(STONE_ROOM_FDN, sr, 0.42, 3, { hpHz: 160, scoopDb: 0, scoopHz: 400, fade: 0.08 })
}

/* ================================================================== the drum voices (at 4x) */

export type DrumVoiceId = "kick" | "kickFury" | "kickApoc" | "snare" | "cavern" | "clap" | "hatC" | "hatO" | "crash" | "anvil" | "taiko" | "rim"

export interface StudioDrumConfig {
  /** The kick's locked sub floor: G1. */
  kickHz?: number
  /** The snare shell: G3. */
  snareHz?: number
  /** The struck-iron anvil: E flat 4, in key. */
  anvilHz?: number
  /** The taiko ensemble: D2, a fifth clear of the kick. */
  taikoHz?: number
}

interface DrumCfg { kickHz: number; snareHz: number; anvilHz: number; taikoHz: number }

/** Scratch for one voice render, sized once for the longest voice (setup-time allocation only). */
interface Scratch {
  osL: F32
  osR: F32
  half: F32
  L: F32
  R: F32
  tmpL: F32
  tmpR: F32
  roomL: F32
  roomR: F32
  st: F64
  c: F64
}

function makeScratch(maxOutS: number, maxDryS: number): Scratch {
  const nOs = Math.ceil(maxDryS * SR_OS) + 8
  const n = Math.ceil(maxOutS * SR) + 8
  return {
    osL: new Float32Array(nOs), osR: new Float32Array(nOs), half: new Float32Array((nOs >> 1) + 4),
    L: new Float32Array(n), R: new Float32Array(n), tmpL: new Float32Array(n), tmpR: new Float32Array(n),
    roomL: new Float32Array(n), roomR: new Float32Array(n),
    st: new Float64Array(64), c: new Float64Array(64),
  }
}


/**
 * The tuned warehouse kick (a slammed MPC/909 French-electro kick). One phase-locked sine (starting
 * at 0 degrees) with a three-stage pitch contour: 780 -> 175 Hz beater snap (1.1 ms), -> 54 Hz chest
 * punch (11 ms), -> the locked sub floor. The sub stays clean (a 100 Hz low-pass of the body, never
 * clipped). The chest is the body through the asymmetric saturator, focused on 95..260 Hz, plus a
 * dedicated 180 -> 110 Hz knock you hear on a laptop. The snap is 2.5..4.5 kHz leather/iron noise
 * with a 4.1 kHz ring, crunched through the same saturator.
 */
/**
 * Clean, punchy TR-909 / French-electro kick (tuned to G1 = 49 Hz).
 * Zero metallic 4 kHz ping, zero muddy 700 ms boom: tight analog pitch sweep (175 -> 49 Hz),
 * warm round sub + 110-160 Hz chest body + crisp 1.6-2.8 kHz electro snap, gently rolled off above 4.5 kHz.
 */
function kickOs(o: F32, n: number, cfg: DrumCfg, kind: 0 | 1 | 2, layer: number, rr: number, s: Scratch, fs: number): void {
  const dt = 1 / fs
  const tau = kind === 0 ? 0.145 : kind === 1 ? 0.095 : 0.055
  const hold = kind === 0 ? 0.012 : kind === 1 ? 0.008 : 0.004
  const startHz = (kind === 2 ? 155 : 195) * ([0.9, 0.96, 1.02][layer]!) * (rr ? 1.008 : 0.994)
  const kPitch1 = Math.exp(-dt / 0.0055)
  const kPitch2 = Math.exp(-dt / 0.026)
  const kEnv = Math.exp(-dt / tau)
  const attN = Math.max(2, Math.round(0.0006 * fs))
  const holdN = Math.round(hold * fs)
  const fadeN = Math.round(0.025 * fs)
  // Clean electro click: short broadband burst shaped smoothly around 1.8 kHz (no harsh 4 kHz whistle!)
  const clickG = [0.22, 0.34, 0.44][layer]! * (kind === 2 ? 0.85 : 1)
  const kClick = Math.exp(-dt / 0.0032)
  const kPop = Math.exp(-dt / 0.0085)
  const c = s.c, st = s.st
  st.fill(0)
  biquadDesign(c, 0, BQ_BP, 1850, 0.85, 0, fs)
  biquadDesign(c, 5, BQ_LP, 4200, 0.7071, 0, fs)
  const drive = [1.15, 1.32, 1.48][layer]!
  let p1 = 1, p2 = 1, ph = 0, env = 1, cEnv = 1, popEnv = 1, popPh = 0
  let rs = seedOf(0x4b1c + kind, layer, rr)
  for (let i = 0; i < n; i++) {
    const f = cfg.kickHz + (startHz - cfg.kickHz) * (0.45 * p1 + 0.55 * p2)
    p1 *= kPitch1; p2 *= kPitch2
    let e: number
    if (i < attN) e = i / attN
    else if (i < holdN) e = 1
    else { e = env; env *= kEnv }
    if (i > n - fadeN) e *= (n - i) / fadeN
    const sub = sinCycle(ph) * e
    ph += f * dt
    if (ph >= 1) ph -= 1
    // Warm chest punch pulse (145 -> 95 Hz over 9 ms) for clear laptop/club knock
    let pop = 0
    if (popEnv > 1e-4) {
      pop = sinCycle(popPh) * popEnv * 0.36
      popPh += (95 + 65 * popEnv) * dt
      if (popPh >= 1) popPh -= 1
      popEnv *= kPop
    }
    // Smooth electro beater snap (1.8 kHz band-shaped noise, zero ice-pick)
    let click = 0
    if (cEnv > 1e-4) {
      rs = xorshift32(rs)
      const nb = bipolar(rs) * cEnv
      cEnv *= kClick
      click = biquadTick(nb, c, 0, st, 0) * clickG * 2.2
    }
    const raw = fastTanh((sub + pop) * drive) + click
    o[i] = biquadTick(raw, c, 5, st, 2)
  }
}

/**
 * Classic punchy electro / LinnDrum / 909 snare (and cavernous half-time sibling).
 * Short tight 185 -> 142 Hz punch (zero hollow 200 Hz boing!) balanced evenly with
 * creamy full-band 500 Hz - 6.8 kHz snare crack (smooth LP so it NEVER pierces ears!).
 */
function snareOs(o: F32, n: number, cfg: DrumCfg, cavern: boolean, layer: number, rr: number, s: Scratch, fs: number): void {
  const dt = 1 / fs
  const fBase = (cavern ? 168 : 186) * (layer === 0 ? 0.96 : 1) * (rr ? 1.005 : 0.996)
  const bodyTau = cavern ? 0.085 : 0.042
  const noiseTau = cavern ? 0.24 : [0.068, 0.095, 0.125][layer]!
  const kBody = Math.exp(-dt / bodyTau)
  const kPitch = Math.exp(-dt / 0.012)
  const kNoise = Math.exp(-dt / noiseTau)
  const kSnap = Math.exp(-dt / 0.016)
  const attN = Math.max(2, Math.round(0.0005 * fs))
  const fadeN = Math.round(0.025 * fs)
  const c = s.c, st = s.st
  st.fill(0)
  // Creamy electro snare wire band: 420 Hz HP -> gentle 1.3 kHz body -> smooth 6.8 kHz LP (zero screech!)
  biquadDesign(c, 0, BQ_HP, 420, 0.7071, 0, fs)
  biquadDesign(c, 5, BQ_LP, layer === 0 ? 4800 : cavern ? 5600 : 6800, 0.7071, 0, fs)
  biquadDesign(c, 10, BQ_PEAK, 1250, 0.9, 3.0, fs)
  // Slight silky dip at 3.2 kHz ear-fatigue zone
  biquadDesign(c, 15, BQ_PEAK, 3200, 1.1, -2.5, fs)
  const bodyG = [0.42, 0.56, 0.64][layer]!
  const wireG = [0.46, 0.68, 0.82][layer]!
  let ph = 0, ph2 = 0, bEnv = 1, pEnv = 1, nEnv = 1, sEnv = 1
  let rs = seedOf(cavern ? 0x5c4 : 0x5a3, layer, rr)
  for (let i = 0; i < n; i++) {
    const atk = i < attN ? i / attN : 1
    const fade = i > n - fadeN ? (n - i) / fadeN : 1
    const f = fBase * (0.78 + 0.38 * pEnv)
    pEnv *= kPitch
    // Tight punchy drumhead tone (fundamental + subtle 1.58x overtone, short decay)
    const body = (sinCycle(ph) * 0.82 + sinCycle(ph2) * 0.18) * bEnv * bodyG
    ph += f * dt; if (ph >= 1) ph -= 1
    ph2 += f * 1.58 * dt; if (ph2 >= 1) ph2 -= 1
    bEnv *= kBody
    // Creamy full-band electro snare snap + tail
    rs = xorshift32(rs)
    const wn = bipolar(rs)
    let wire = biquadTick(wn, c, 0, st, 0)
    wire = biquadTick(wire, c, 5, st, 2)
    wire = biquadTick(wire, c, 10, st, 4)
    wire = biquadTick(wire, c, 15, st, 6)
    const wireOut = wire * (0.55 * nEnv + 0.55 * sEnv) * wireG
    nEnv *= kNoise; sEnv *= kSnap
    o[i] = fastTanh((body + wireOut) * 1.18) * atk * fade
  }
}

/**
 * Classic warm TR-808 / 909 stereo electro handclap.
 * Three crisp micro-flams + velvet tail through a warm 1.15 kHz band + smooth 5.8 kHz LP (zero ear screech!).
 */
function clapOs(oL: F32, oR: F32, n: number, layer: number, rr: number, s: Scratch, fs: number): void {
  const dt = 1 / fs
  const tapsL = [0, 0.011, 0.022, 0.032]
  const tapsR = [0.0025, 0.0135, 0.0245, 0.0335]
  const gains = [0.75, 0.88, 0.82, 1.0]
  const tailTau = layer === 0 ? 0.065 : 0.095
  const kTap = Math.exp(-dt / 0.0055)
  const kTail = Math.exp(-dt / tailTau)
  const c = s.c, st = s.st
  st.fill(0)
  // Warm 808/909 clap bandpass: centered at 1150 Hz, rolled off cleanly above 5.8 kHz
  biquadDesign(c, 0, BQ_BP, 1150 * (rr ? 1.02 : 0.985), 0.9, 0, fs)
  biquadDesign(c, 5, BQ_LP, 5800, 0.7071, 0, fs)
  biquadDesign(c, 10, BQ_HP, 380, 0.7071, 0, fs)
  const renderCh = (out: F32, taps: readonly number[], seed: number, so: number) => {
    let rs = seed
    const idx = taps.map(t => Math.round(t * fs))
    let e0 = 0, e1 = 0, e2 = 0, e3 = 0
    for (let i = 0; i < n; i++) {
      if (i === idx[0]) e0 = gains[0]!
      if (i === idx[1]) e1 = gains[1]!
      if (i === idx[2]) e2 = gains[2]!
      if (i === idx[3]) e3 = gains[3]!
      const env = e0 + e1 + e2 + e3
      e0 *= kTap; e1 *= kTap; e2 *= kTap; e3 *= kTail
      rs = xorshift32(rs)
      const wn = bipolar(rs) * env
      let y = biquadTick(wn, c, 0, st, so) * 1.65 + biquadTick(wn, c, 10, st, so + 2) * 0.25
      y = biquadTick(y, c, 5, st, so + 4)
      out[i] = fastTanh(y * 1.15)
    }
  }
  renderCh(oL, tapsL, seedOf(0xc1a9, layer, rr * 2), 0)
  renderCh(oR, tapsR, seedOf(0xc1a9 + 7, layer, rr * 2 + 1), 8)
}

/**
 * Silky electro TR-909 hi-hats & crash: crisp warm noise + subtle metallic shimmer,
 * smoothly low-passed at 10.2 kHz so there is ZERO 12-14 kHz ice-pick fatigue.
 */
function metalOs(o: F32, n: number, baseScale: number, seed: number, tau: number, crash: boolean, s: Scratch, fs: number): void {
  const dt = 1 / fs
  // Classic 808/909 metallic ratio cluster, blended gently UNDER silky filtered noise
  const freqs = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]
  const ph = new Float64Array(6)
  let rs = seed | 1
  for (let k = 0; k < 6; k++) { rs = xorshift32(rs); ph[k] = rs / 4294967296 }
  const inc = freqs.map(f => (f * baseScale) * dt)
  const c = s.c, st = s.st
  st.fill(0)
  biquadDesign(c, 0, BQ_HP, crash ? 3200 : 5400, 0.7071, 0, fs)
  biquadDesign(c, 5, BQ_LP, crash ? 8800 : 10200, 0.7071, 0, fs)
  biquadDesign(c, 10, BQ_PEAK, crash ? 5200 : 7400, 0.85, 2.5, fs)
  const kEnv = Math.exp(-dt / tau)
  const kTick = Math.exp(-dt / 0.004)
  const attN = Math.max(2, Math.round(0.0004 * fs))
  const fadeN = Math.round(Math.min(0.04, tau * 0.4) * fs)
  let env = 1, tEnv = 1, lpCrash = 0
  for (let i = 0; i < n; i++) {
    const atk = i < attN ? i / attN : 1
    const fade = i > n - fadeN ? (n - i) / fadeN : 1
    let met = 0
    for (let k = 0; k < 6; k++) {
      const p = ph[k]!
      met += p < 0.5 ? 1 : -1
      const np = p + inc[k]!
      ph[k] = np >= 1 ? np - 1 : np
    }
    met *= 0.1667
    rs = xorshift32(rs)
    const wn = bipolar(rs)
    // Smooth electro mix: 65% silky noise + 35% metallic texture (no harsh square buzz!)
    let sig = biquadTick(wn * 0.65 + met * 0.35, c, 0, st, 0)
    sig = biquadTick(sig, c, 5, st, 2)
    sig = biquadTick(sig, c, 10, st, 4)
    if (crash) {
      // Gentle LP darkening over crash tail
      const cut = 0.22 + 0.55 * env
      lpCrash += cut * (sig - lpCrash)
      sig = lpCrash
    }
    o[i] = sig * (env + (crash ? 0.25 : 0.45) * tEnv) * atk * fade * 0.72
    env *= kEnv
    tEnv *= kTick
  }
}

/**
 * Clean, tight electro metallic perc / cowbell accent (replaces the old -3.3 dB clipped anvil!).
 * Musical, warm LP at 3.8 kHz, short 130 ms decay, zero harshness or clipping.
 */
function anvilOs(o: F32, n: number, cfg: DrumCfg, layer: number, rr: number, s: Scratch, fs: number): void {
  const dt = 1 / fs
  const f0 = cfg.anvilHz * (rr ? 1.004 : 0.996)
  // Clean 808-cowbell-meets-industrial-perc ratios (warm, musical, short)
  const ratios = [1, 1.498, 2.38, 3.12]
  const amps = [0.42, 0.32, 0.16, 0.08]
  const taus = [0.14, 0.11, 0.065, 0.035]
  const ph = new Float64Array(4)
  const env = new Float64Array([1, 1, 1, 1])
  const dec = taus.map(t => Math.exp(-dt / (t * (layer === 0 ? 0.75 : 1))))
  const c = s.c, st = s.st
  st.fill(0)
  biquadDesign(c, 0, BQ_LP, 3800, 0.7071, 0, fs)
  biquadDesign(c, 5, BQ_HP, 260, 0.7071, 0, fs)
  const attN = Math.max(2, Math.round(0.0008 * fs))
  let rs = seedOf(0xa117, layer, rr), cEnv = 1
  const kC = Math.exp(-dt / 0.004)
  for (let i = 0; i < n; i++) {
    const atk = i < attN ? i / attN : 1
    let sum = 0
    for (let k = 0; k < 4; k++) {
      sum += sinCycle(ph[k]!) * amps[k]! * env[k]!
      ph[k]! += f0 * ratios[k]! * dt
      if (ph[k]! >= 1) ph[k]! -= 1
      env[k]! *= dec[k]!
    }
    rs = xorshift32(rs)
    const tick = bipolar(rs) * cEnv * 0.18
    cEnv *= kC
    let y = biquadTick(sum + tick, c, 0, st, 0)
    y = biquadTick(y, c, 5, st, 2)
    o[i] = y * atk * 0.55
  }
}

/**
 * Tight, woody electro 909 rimshot (14 ms knock, zero loud 400 Hz beep!).
 */
function rimOs(o: F32, n: number, layer: number, rr: number, s: Scratch, fs: number): void {
  const dt = 1 / fs
  const f1 = 1520 * (rr ? 1.015 : 0.985), f2 = 490 * (rr ? 1.01 : 0.99)
  const k1 = Math.exp(-dt / 0.0065), k2 = Math.exp(-dt / 0.011), kN = Math.exp(-dt / 0.003)
  const c = s.c, st = s.st
  st.fill(0)
  biquadDesign(c, 0, BQ_BP, 1700, 1.1, 0, fs)
  biquadDesign(c, 5, BQ_LP, 4800, 0.7071, 0, fs)
  let ph1 = 0, ph2 = 0, e1 = 1, e2 = 1, eN = 1
  let rs = seedOf(0x7107, layer, rr)
  for (let i = 0; i < n; i++) {
    rs = xorshift32(rs)
    const click = biquadTick(bipolar(rs) * eN, c, 0, st, 0) * 0.65
    const body = sinCycle(ph1) * e1 * 0.45 + sinCycle(ph2) * e2 * 0.35
    ph1 += f1 * dt; if (ph1 >= 1) ph1 -= 1
    ph2 += f2 * dt; if (ph2 >= 1) ph2 -= 1
    e1 *= k1; e2 *= k2; eN *= kN
    o[i] = biquadTick(fastTanh((body + click) * 1.4), c, 5, st, 2) * 0.65
  }
}

/**
 * Warm deep electro floor-tom / taiko hit (D2 = 73.4 Hz, clean, round, zero clipping).
 */
function taikoOs(o: F32, n: number, f0: number, layer: number, seed: number, s: Scratch, fs: number): void {
  const dt = 1 / fs
  const kP = Math.exp(-dt / 0.028), kE = Math.exp(-dt / 0.28), kN = Math.exp(-dt / 0.012)
  const attN = Math.max(2, Math.round(0.0012 * fs))
  const c = s.c, st = s.st
  st.fill(0)
  biquadDesign(c, 0, BQ_LP, 1400, 0.7071, 0, fs)
  let ph = 0, ph2 = 0, pE = 1, env = 1, nE = 1, rs = seed
  for (let i = 0; i < n; i++) {
    const atk = i < attN ? i / attN : 1
    const f = f0 * (1 + 0.35 * pE)
    const skin = (sinCycle(ph) * 0.85 + sinCycle(ph2) * 0.15) * env
    ph += f * dt; if (ph >= 1) ph -= 1
    ph2 += f * 1.59 * dt; if (ph2 >= 1) ph2 -= 1
    rs = xorshift32(rs)
    const stick = biquadTick(bipolar(rs) * nE, c, 0, st, 0) * 0.28
    pE *= kP; env *= kE; nE *= kN
    o[i] = fastTanh((skin + stick) * 1.1) * atk * 0.75
  }
}

interface VoiceDef {
  os: 1 | 2 | 4
  layers: number
  rrs: number
  dry: number
  out: number
  smash: number
  smashHp: number
  smashThrDb: number
  smashRelMs: number
  room: FdnSpec | null
  roomSend: readonly number[]
  gateMs: number
  gateTauMs: number
  over: number
  kneeAt: number
}
const VOICES: Record<DrumVoiceId, VoiceDef> = {
  kick:     { os: 2, layers: 3, rrs: 2, dry: 0.38, out: 0.38, smash: 0,    smashHp: 60, smashThrDb: -14, smashRelMs: 50, room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.88 },
  kickFury: { os: 2, layers: 3, rrs: 2, dry: 0.28, out: 0.28, smash: 0,    smashHp: 60, smashThrDb: -14, smashRelMs: 45, room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.88 },
  kickApoc: { os: 2, layers: 3, rrs: 2, dry: 0.18, out: 0.18, smash: 0,    smashHp: 60, smashThrDb: -15, smashRelMs: 35, room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.88 },
  snare:    { os: 2, layers: 3, rrs: 2, dry: 0.26, out: 0.36, smash: 0.12, smashHp: 0,  smashThrDb: -16, smashRelMs: 40, room: STONE_ROOM_FDN, roomSend: [0.10, 0.18, 0.22], gateMs: 95,  gateTauMs: 14, over: 1.0, kneeAt: 0.86 },
  cavern:   { os: 2, layers: 2, rrs: 2, dry: 0.45, out: 0.95, smash: 0.14, smashHp: 0,  smashThrDb: -16, smashRelMs: 60, room: TAIKO_ROOM_FDN, roomSend: [0.35, 0.42],       gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.86 },
  clap:     { os: 2, layers: 2, rrs: 2, dry: 0.24, out: 0.36, smash: 0.10, smashHp: 0,  smashThrDb: -15, smashRelMs: 40, room: STONE_ROOM_FDN, roomSend: [0.20, 0.26],       gateMs: 95,  gateTauMs: 14, over: 1.0, kneeAt: 0.88 },
  hatC:     { os: 2, layers: 3, rrs: 2, dry: 0.11, out: 0.11, smash: 0,    smashHp: 0,  smashThrDb: 0,   smashRelMs: 0,  room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.95 },
  hatO:     { os: 2, layers: 2, rrs: 2, dry: 0.45, out: 0.45, smash: 0,    smashHp: 0,  smashThrDb: 0,   smashRelMs: 0,  room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.95 },
  crash:    { os: 1, layers: 1, rrs: 2, dry: 2.2,  out: 2.2,  smash: 0,    smashHp: 0,  smashThrDb: 0,   smashRelMs: 0,  room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.95 },
  anvil:    { os: 1, layers: 2, rrs: 2, dry: 0.42, out: 0.42, smash: 0,    smashHp: 0,  smashThrDb: 0,   smashRelMs: 0,  room: null,           roomSend: [0],               gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.92 },
  taiko:    { os: 1, layers: 2, rrs: 2, dry: 0.9,  out: 1.2,  smash: 0.12, smashHp: 0,  smashThrDb: -15, smashRelMs: 70, room: TAIKO_ROOM_FDN, roomSend: [0.22, 0.26],       gateMs: 0,   gateTauMs: 0,  over: 1.0, kneeAt: 0.88 },
  rim:      { os: 1, layers: 2, rrs: 2, dry: 0.09, out: 0.14, smash: 0,    smashHp: 0,  smashThrDb: 0,   smashRelMs: 0,  room: STONE_ROOM_FDN, roomSend: [0.08, 0.12],       gateMs: 55,  gateTauMs: 12, over: 1.0, kneeAt: 0.92 },
}

/** Build order: what the groove needs first (kick, hats, snare, clap) lands first. */
export const DRUM_ORDER: readonly DrumVoiceId[] = ["kick", "hatC", "snare", "clap", "hatO", "kickFury", "kickApoc", "rim", "anvil", "taiko", "cavern", "crash"]

export function drumLayers(id: DrumVoiceId): number {
  return VOICES[id].layers
}

/** Map a 0..1 velocity onto a voice's layers: under 0.5 ghost, under 0.9 mid, else accent. */
export function layerFor(id: DrumVoiceId, vel: number): number {
  const n = VOICES[id].layers
  const want = vel < 0.5 ? 0 : vel < 0.9 ? 1 : 2
  return n === 3 ? want : n === 2 ? (want === 0 ? 0 : 1) : 0
}

function maxDry(): number {
  let m = 0
  for (const id of DRUM_ORDER) m = Math.max(m, VOICES[id].dry)
  return m
}
function maxOut(): number {
  let m = 0
  for (const id of DRUM_ORDER) m = Math.max(m, VOICES[id].out)
  return m
}

/**
 * Render one finished stereo hit at 48 kHz into s.L / s.R; returns its length. The pipeline: synthesize
 * at 4x, decimate, DC-block at 15 Hz, bake the parallel smash, add the (gated) room, soft-knee to -1 dBFS.
 */
function renderVoice(id: DrumVoiceId, layer: number, rr: number, cfg: DrumCfg, s: Scratch): number {
  const v = VOICES[id]
  const os = v.os
  const fs = SR * os
  const nOs = Math.ceil(v.dry * fs) & ~(os - 1)
  const nOut = Math.ceil(v.out * SR)
  const down = (x: F32, y: F32): number => downsample(x, nOs, y, s.half, os)
  const L = s.L, R = s.R
  L.fill(0, 0, nOut)
  R.fill(0, 0, nOut)
  let stereo = false
  const st = new Float64Array(8)
  const timbre = v.layers === 3 ? layer : v.layers === 2 ? (layer === 0 ? 0 : 2) : 2
  if (id === "kick" || id === "kickFury" || id === "kickApoc") {
    kickOs(s.osL, nOs, cfg, id === "kick" ? 0 : id === "kickFury" ? 1 : 2, timbre, rr, s, fs)
    down(s.osL, L)
  } else if (id === "snare" || id === "cavern") {
    snareOs(s.osL, nOs, cfg, id === "cavern", timbre, rr, s, fs)
    down(s.osL, L)
  } else if (id === "clap") {
    clapOs(s.osL, s.osR, nOs, timbre, rr, s, fs)
    down(s.osL, L)
    down(s.osR, R)
    stereo = true
  } else if (id === "hatC" || id === "hatO" || id === "crash") {
    // Two decorrelated renders (detuned 0.35 %, own phases and noise) blended for width, then placed.
    const crash = id === "crash"
    const tau = crash ? 0.95 : id === "hatO" ? [0.14, 0.18, 0.22][timbre]! : [0.011, 0.016, 0.021][timbre]!
    const base = crash ? 1.42 : 1.08
    const spread = crash ? 0.006 : 0.0035
    metalOs(s.osL, nOs, base * (1 - (crash ? spread : 0)) * (rr ? 1.002 : 1), seedOf(id.length * 31, timbre, rr * 2), tau, crash, s, fs)
    down(s.osL, L)
    metalOs(s.osL, nOs, base * (1 + spread) * (rr ? 1.002 : 1), seedOf(id.length * 31 + 1, timbre, rr * 2 + 1), tau, crash, s, fs)
    down(s.osL, R)
    const w = crash ? 1 : 0.5
    const n = nOut
    for (let i = 0; i < n; i++) {
      const a = L[i]!, b = R[i]!
      L[i] = 0.5 * (1 + w) * a + 0.5 * (1 - w) * b
      R[i] = 0.5 * (1 - w) * a + 0.5 * (1 + w) * b
    }
    if (!crash) {
      // Closed hats alternate +-0.18 by round-robin; the open hat sits at +0.22.
      const pan = id === "hatO" ? 0.22 : rr ? 0.18 : -0.18
      const th = ((pan + 1) * Math.PI) / 4
      const gl = Math.cos(th) * Math.SQRT2, gr = Math.sin(th) * Math.SQRT2
      for (let i = 0; i < n; i++) { L[i]! *= gl; R[i]! *= gr }
    }
    stereo = true
  } else if (id === "anvil") {
    anvilOs(s.osL, nOs, cfg, timbre, rr, s, fs)
    down(s.osL, L)
  } else if (id === "rim") {
    rimOs(s.osL, nOs, timbre, rr, s, fs)
    down(s.osL, L)
  } else {
    // The taiko ensemble: three detuned drums, flammed 0 / 6 / 11 ms, panned L / C / R.
    const det = [0.986, 1, 1.013], pans = [-0.35, 0, 0.35], at = [0.006, 0, 0.011], gains = [0.8, 1, 0.75]
    for (let d = 0; d < 3; d++) {
      taikoOs(s.osL, nOs, cfg.taikoHz * det[d]! * (rr ? 1.003 : 1), timbre, seedOf(0x7a1c0 + d, timbre, rr), s, fs)
      const m = down(s.osL, s.tmpL)
      const off = Math.round(at[d]! * SR)
      const th = ((pans[d]! + 1) * Math.PI) / 4
      const gl = Math.cos(th) * gains[d]!, gr = Math.sin(th) * gains[d]!
      for (let i = 0; i < m && i + off < nOut; i++) { L[i + off]! += gl * s.tmpL[i]!; R[i + off]! += gr * s.tmpL[i]! }
    }
    stereo = true
  }
  dcBlock(L, 0, nOut, SR, 15, st, 0)
  if (stereo) dcBlock(R, 0, nOut, SR, 15, st, 2)
  parallelSmash(L, stereo ? R : null, nOut, SR, v.smash, v.smashThrDb, v.smashRelMs, v.smashHp, s.tmpL, stereo ? s.tmpR : null)
  if (!stereo) R.set(L.subarray(0, nOut))
  if (v.room) {
    const send = v.roomSend[Math.min(layer, v.roomSend.length - 1)]!
    const f = fdnCreate(v.room, SR)
    fdnRun(f, L, R, nOut, s.roomL, s.roomR, 0, nOut)
    const holdN = Math.round((v.gateMs * SR) / 1000)
    const kG = v.gateTauMs > 0 ? Math.exp(-1000 / (v.gateTauMs * SR)) : 1
    let g = 1
    // A crunchy stone slap: a 7 kHz one-pole on the returns keeps it bright without fizz.
    const a = 1 - Math.exp((-TAU * 4200) / SR)
    let lpL = 0, lpR = 0
    for (let i = 0; i < nOut; i++) {
      if (v.gateMs > 0 && i >= holdN) g *= kG
      lpL += a * (s.roomL[i]! - lpL)
      lpR += a * (s.roomR[i]! - lpR)
      L[i]! += send * g * lpL
      R[i]! += send * g * lpR
    }
  }
  const fadeN = Math.min(nOut, Math.round(0.012 * SR))
  for (let i = nOut - fadeN; i < nOut; i++) { const g = (nOut - i) / fadeN; L[i]! *= g; R[i]! *= g }
  normalizeKnee(L, R, nOut, 0.891, v.over, v.kneeAt)
  return nOut
}

/** Lab/test entry: render one hit's 48 kHz stereo data (copies out of the scratch). */
const VOICE_WASM_ID: Record<DrumVoiceId, number> = {
  kick: 0,
  hatC: 1,
  snare: 2,
  clap: 3,
  hatO: 4,
  kickFury: 5,
  kickApoc: 6,
  rim: 7,
  anvil: 8,
  taiko: 9,
  cavern: 10,
  crash: 11,
}

function renderVoiceWasm(ctx: RequiemWasmCtx, id: DrumVoiceId, layer: number, rr: number, cfg: DrumCfg): number {
  return (
    ctx.wasm.blood_requiem_drum_voice(
      VOICE_WASM_ID[id],
      layer >>> 0,
      rr >>> 0,
      cfg.kickHz,
      cfg.snareHz,
      cfg.anvilHz,
      cfg.taikoHz,
      ctx.sinTab.ptr,
      ctx.sinTab.len,
      ctx.hb.ptr,
      ctx.hb.len,
      ctx.outL.ptr,
      ctx.outL.len,
      ctx.outR.ptr,
      ctx.outR.len,
      ctx.osL.ptr,
      ctx.osL.len,
      ctx.osR.ptr,
      ctx.osR.len,
      ctx.half.ptr,
      ctx.half.len,
      ctx.tmpL.ptr,
      ctx.tmpL.len,
      ctx.tmpR.ptr,
      ctx.tmpR.len,
      ctx.fdnBuf.ptr,
      ctx.fdnBuf.len,
    ) >>> 0
  )
}

function upgradePendingBankToWasm(ctx: RequiemWasmCtx, pending: PendingJsBank): void {
  for (const id of pending.jsIds) {
    const layers = pending.voices[id]
    if (!layers) continue
    for (let l = 0; l < layers.length; l++) {
      const rrs = layers[l]!
      for (let r = 0; r < rrs.length; r++) {
        const buf = rrs[r]!
        const n = renderVoiceWasm(ctx, id, l, r, pending.full)
        if (n > 0 && n === buf.length) {
          const mem = ctx.wasm.memory.buffer
          buf.copyToChannel(new Float32Array(mem, ctx.outL.ptr, n), 0)
          buf.copyToChannel(new Float32Array(mem, ctx.outR.ptr, n), 1)
        }
      }
    }
    pending.jsIds.delete(id)
  }
}

export function renderDrumVoiceData(id: DrumVoiceId, layer: number, rr: number, cfg: StudioDrumConfig = {}): { L: F32; R: F32; n: number } {
  const full = fullCfg(cfg)
  const ctx = wasmCtx
  if (ctx) {
    const n = renderVoiceWasm(ctx, id, layer, rr, full)
    if (n > 0) {
      const mem = ctx.wasm.memory.buffer
      const L: F32 = new Float32Array(n)
      const R: F32 = new Float32Array(n)
      L.set(new Float32Array(mem, ctx.outL.ptr, n))
      R.set(new Float32Array(mem, ctx.outR.ptr, n))
      return { L, R, n }
    }
  }
  const s = makeScratch(VOICES[id].out, VOICES[id].dry)
  const n = renderVoice(id, layer, rr, full, s)
  return { L: s.L.slice(0, n), R: s.R.slice(0, n), n }
}

function fullCfg(c: StudioDrumConfig): DrumCfg {
  return { kickHz: c.kickHz ?? 49, snareHz: c.snareHz ?? 196, anvilHz: c.anvilHz ?? 311.1, taikoHz: c.taikoHz ?? 73.4 }
}

/* ================================================================== ZDF ladder and the Reese phrase */

/**
 * One sample of a 4-pole TPT/ZDF ladder (Zavalishin, "The Art of VA Filter Design", ch. 5-6): four
 * trapezoidal one-poles with the global feedback solved instantaneously (no unit delay), the
 * resolved input pushed through tanh so resonance saturates like a transistor ladder.
 * g = tan(pi fc / fs), k = 0..4 (self-oscillation near 4). st = 4 integrator states. Returns LP4.
 */
export function zdfLadderTick(x: number, g: number, k: number, st: F64): number {
  const G = g / (1 + g)
  const ig = 1 / (1 + g)
  const s1 = st[0]!, s2 = st[1]!, s3 = st[2]!, s4 = st[3]!
  const G2 = G * G, G3 = G2 * G, G4 = G3 * G
  const S = (G3 * s1 + G2 * s2 + G * s3 + s4) * ig
  const u = fastTanh((x - k * S) / (1 + k * G4))
  let v = (u - s1) * G
  let y = v + s1
  st[0] = y + v
  v = (y - s2) * G
  y = v + s2
  st[1] = y + v
  v = (y - s3) * G
  y = v + s3
  st[2] = y + v
  v = (y - s4) * G
  y = v + s4
  st[3] = y + v
  return y
}

export interface ReeseNote {
  /** Seconds from the phrase start. */
  at: number
  dur: number
  midi: number
  vel: number
  /** Glide target (midi), between 40 % and 75 % of the note. */
  glideTo?: number
}

/**
 * Render a wide-stereo Super-Reese phrase at 4x into 48 kHz L / R (length n): five PolyBLEP saws
 * (centre, +-9 ct, +-22 ct, panned 0 / +-0.45 / +-0.9) through a pair of ZDF ladders whose cutoff
 * snaps open on each note and closes over 220 ms, then the asymmetric drive. `grit` 0..1.2.
 */
export function renderReesePhrase(L: F32, R: F32, n: number, notes: readonly ReeseNote[], grit: number, seed: number): void {
  const ctx = wasmCtx
  if (ctx && n > 0) {
    ensureWasmOutCap(ctx, n)
    ensureWasmOsCap(ctx, n * OS)
    const noteCount = notes.length
    const neededFloats = Math.max(8, noteCount * 5)
    ensureWasmNotesCap(ctx, neededFloats)
    const nv = new Float64Array(ctx.wasm.memory.buffer, ctx.reeseNotes.ptr, noteCount * 5)
    for (let idx = 0; idx < noteCount; idx++) {
      const nt = notes[idx]!
      const b = idx * 5
      nv[b] = nt.at
      nv[b + 1] = nt.dur
      nv[b + 2] = nt.midi
      nv[b + 3] = nt.vel
      nv[b + 4] = nt.glideTo !== undefined ? nt.glideTo : nt.midi
    }
    const rendered = ctx.wasm.blood_requiem_reese_phrase(
      n >>> 0,
      ctx.reeseNotes.ptr,
      ctx.reeseNotes.len,
      noteCount >>> 0,
      grit,
      seed >>> 0,
      ctx.hb.ptr,
      ctx.hb.len,
      ctx.outL.ptr,
      ctx.outL.len,
      ctx.outR.ptr,
      ctx.outR.len,
      ctx.osL.ptr,
      ctx.osL.len,
      ctx.osR.ptr,
      ctx.osR.len,
      ctx.half.ptr,
      ctx.half.len,
    ) >>> 0
    if (rendered === n) {
      const mem = ctx.wasm.memory.buffer
      L.set(new Float32Array(mem, ctx.outL.ptr, n))
      R.set(new Float32Array(mem, ctx.outR.ptr, n))
      return
    }
  }
  const fs = SR_OS, dt = 1 / fs
  const nOs = n * OS
  const osL = new Float32Array(nOs), osR = new Float32Array(nOs), half = new Float32Array((nOs >> 1) + 4)
  const det = [0, -9, 9, -22, 22], pan = [0, -0.45, 0.45, -0.9, 0.9]
  const gl = new Float64Array(5), gr = new Float64Array(5), ph = new Float64Array(5)
  let rs = seed | 1
  for (let v = 0; v < 5; v++) {
    const th = ((pan[v]! + 1) * Math.PI) / 4
    gl[v] = Math.cos(th) / Math.sqrt(2.5)
    gr[v] = Math.sin(th) / Math.sqrt(2.5)
    rs = xorshift32(rs)
    ph[v] = rs / 4294967296
  }
  const stL = new Float64Array(4), stR = new Float64Array(4)
  const k = Math.min(3.6, 1.2 + 2.2 * grit)
  const drive = 1 + 3.2 * grit
  for (const nt of notes) {
    const i0 = Math.max(0, Math.round(nt.at * fs)), i1 = Math.min(nOs, Math.round((nt.at + nt.dur) * fs))
    const relN = Math.round(0.03 * fs), attN = Math.round(0.003 * fs)
    const lf0 = Math.log2(440) + (nt.midi - 69) / 12
    const lf1 = nt.glideTo !== undefined ? Math.log2(440) + (nt.glideTo - 69) / 12 : lf0
    const g0 = i0 + Math.round(nt.dur * 0.4 * fs), g1 = i0 + Math.round(nt.dur * 0.75 * fs)
    let g = svfG(200, fs)
    for (let i = i0; i < Math.min(nOs, i1 + relN); i++) {
      const j = i - i0
      const x = i < g0 ? 0 : i >= g1 ? 1 : (i - g0) / (g1 - g0)
      const hz = Math.pow(2, lf0 + (lf1 - lf0) * x * x * (3 - 2 * x))
      if ((j & 31) === 0) {
        const t = j * dt
        g = svfG(150 + 3600 * grit * nt.vel * Math.exp(-t / 0.22) + 380 * grit, fs)
      }
      let e = j < attN ? j / attN : 1
      if (i >= i1) e *= 1 - (i - i1) / relN
      let l = 0, r = 0
      for (let v = 0; v < 5; v++) {
        const d = (hz * Math.pow(2, det[v]! / 1200)) / fs
        const p = ph[v]!
        const saw = 2 * p - 1 - polyBlep(p, d)
        const np = p + d
        ph[v] = np >= 1 ? np - 1 : np
        l += gl[v]! * saw
        r += gr[v]! * saw
      }
      const yl = zdfLadderTick(l * 0.7, g, k, stL)
      const yr = zdfLadderTick(r * 0.7, g, k, stR)
      osL[i]! += asymSat(yl * drive, 1) * e * nt.vel
      osR[i]! += asymSat(yr * drive, 1) * e * nt.vel
    }
  }
  decimate4(osL, nOs, L, half)
  decimate4(osR, nOs, R, half)
  const st = new Float64Array(4)
  dcBlock(L, 0, n, SR, 20, st, 0)
  dcBlock(R, 0, n, SR, 20, st, 2)
}

/* ================================================================== Web Audio wrappers */

export interface StudioDrumBank {
  readonly sr: number
  /** [layer][round-robin], filled progressively in DRUM_ORDER; a missing voice is not ready yet. */
  readonly voices: Partial<Record<DrumVoiceId, AudioBuffer[][]>>
  /** Compute milliseconds per voice. */
  readonly ms: Partial<Record<DrumVoiceId, number>>
  /** Total compute milliseconds (excluding the yields between voices). */
  computeMs: number
  /** Milliseconds from the call until the kick and closed hats were ready. */
  firstMs: number
  /** Wall milliseconds from the call until every voice was ready. */
  wallMs: number
  done: boolean
  readonly ready: Promise<StudioDrumBank>
}

function createHeadlessAudioBuffer(L: Float32Array, R: Float32Array, n: number, sr: number): AudioBuffer {
  const ch0 = new Float32Array(n)
  const ch1 = new Float32Array(n)
  ch0.set(L.subarray(0, n))
  ch1.set(R.subarray(0, n))
  const chans = [ch0, ch1]
  return {
    sampleRate: sr,
    length: n,
    duration: n / sr,
    numberOfChannels: 2,
    getChannelData(channel: number): F32 {
      const c = chans[channel]
      if (!c) throw new RangeError(`Channel ${channel} out of range`)
      return c
    },
    copyFromChannel(destination: F32, channelNumber: number, bufferOffset = 0): void {
      const c = chans[channelNumber]
      if (!c) throw new RangeError(`Channel ${channelNumber} out of range`)
      destination.set(c.subarray(bufferOffset, bufferOffset + destination.length))
    },
    copyToChannel(source: F32, channelNumber: number, bufferOffset = 0): void {
      const c = chans[channelNumber]
      if (!c) throw new RangeError(`Channel ${channelNumber} out of range`)
      c.set(source.subarray(0, Math.min(source.length, n - bufferOffset)), bufferOffset)
    },
  } as AudioBuffer
}

function toBuffer(ac: BaseAudioContext | null, L: Float32Array, R: Float32Array, n: number, sr: number): AudioBuffer {
  if (typeof AudioBuffer !== "function" && !ac) {
    return createHeadlessAudioBuffer(L, R, n, sr)
  }
  const buf = typeof AudioBuffer === "function"
    ? new AudioBuffer({ numberOfChannels: 2, length: n, sampleRate: sr })
    : ac!.createBuffer(2, n, sr)
  buf.copyToChannel(L.subarray(0, n) as F32, 0)
  buf.copyToChannel(R.subarray(0, n) as F32, 1)
  return buf
}

/** Yield to the event loop between voices (MessageChannel: no 4 ms setTimeout clamp). */
function yieldTask(): Promise<void> {
  if (typeof MessageChannel === "undefined") return Promise.resolve()
  return new Promise(res => {
    const ch = new MessageChannel()
    ch.port1.onmessage = () => { ch.port1.close(); res() }
    ch.port2.postMessage(0)
  })
}

/**
 * Pre-render the stereo studio drum bank at 48 kHz: every voice in velocity layers (ghost / mid /
 * accent) x 2 round-robins. Returns at once; voices land in DRUM_ORDER (kick and hats first) with a
 * yield between slices so the page never stalls, and `ready` resolves when the bank is complete.
 * Uses `/wasm/blood_requiem.wasm` automatically when warm (or kicks off lazy warming in the background
 * with seamless JS fallback + in-place WASM upgrade).
 */
export function buildStudioDrumBank(ac: BaseAudioContext | null, cfg: StudioDrumConfig = {}): StudioDrumBank {
  const t0 = performance.now()
  const voices: Partial<Record<DrumVoiceId, AudioBuffer[][]>> = {}
  const ms: Partial<Record<DrumVoiceId, number>> = {}
  const full = fullCfg(cfg)
  let resolve!: (b: StudioDrumBank) => void
  const ready = new Promise<StudioDrumBank>(r => { resolve = r })
  const bank: StudioDrumBank = { sr: SR, voices, ms, computeMs: 0, firstMs: 0, wallMs: 0, done: false, ready }

  let s: Scratch | null = null
  const pending: PendingJsBank | null = wasmCtx ? null : { voices, full, jsIds: new Set<DrumVoiceId>() }
  if (pending) {
    if (pendingJsBanks.size >= 8) {
      const oldest = pendingJsBanks.values().next().value
      if (oldest) pendingJsBanks.delete(oldest)
    }
    pendingJsBanks.add(pending)
    void warmRequiemDspWasm()
  }

  void (async () => {
    let sliceT0 = performance.now()
    for (const id of DRUM_ORDER) {
      const c0 = performance.now()
      const v = VOICES[id]
      const layers: AudioBuffer[][] = []
      const ctx = wasmCtx
      if (ctx) {
        for (let l = 0; l < v.layers; l++) {
          const rrs: AudioBuffer[] = []
          for (let r = 0; r < v.rrs; r++) {
            const n = renderVoiceWasm(ctx, id, l, r, full)
            const mem = ctx.wasm.memory.buffer
            rrs.push(toBuffer(ac, new Float32Array(mem, ctx.outL.ptr, n), new Float32Array(mem, ctx.outR.ptr, n), n, SR))
          }
          layers.push(rrs)
        }
      } else {
        s ??= makeScratch(maxOut(), maxDry())
        for (let l = 0; l < v.layers; l++) {
          const rrs: AudioBuffer[] = []
          for (let r = 0; r < v.rrs; r++) {
            const n = renderVoice(id, l, r, full, s)
            rrs.push(toBuffer(ac, s.L, s.R, n, SR))
          }
          layers.push(rrs)
        }
        pending?.jsIds.add(id)
      }
      voices[id] = layers
      const dt = performance.now() - c0
      ms[id] = dt
      bank.computeMs += dt
      if (id === "hatC") bank.firstMs = performance.now() - t0
      if (!ctx || id === "hatC" || performance.now() - sliceT0 >= 12) {
        await yieldTask()
        sliceT0 = performance.now()
      }
    }
    if (wasmCtx && pending && pending.jsIds.size > 0) {
      upgradePendingBankToWasm(wasmCtx, pending)
      pendingJsBanks.delete(pending)
    }
    bank.wallMs = performance.now() - t0
    bank.done = true
    resolve(bank)
  })()
  return bank
}

export interface FdnReverbIRs {
  /** The 8.6 s limestone nave, 42 ms pre-delay, 130 Hz high-pass, -2.5 dB at 320 Hz. */
  nave: AudioBuffer
  /** The 1.6 s EMT-140 style plate. */
  plate: AudioBuffer
  ms: number
}

/**
 * Render both FDN impulse responses at the context's rate (a ConvolverNode needs a matching rate).
 * Without a context (prewarming before the first gesture) pass the expected rate.
 */
export function buildFdnReverbIRs(ac: BaseAudioContext | null, sr = ac?.sampleRate ?? SR): FdnReverbIRs {
  if (!wasmCtx) void warmRequiemDspWasm()
  const t0 = performance.now()
  const [nL, nR] = renderFdnIR(NAVE_FDN, sr, 8.6, 42, { hpHz: 130, scoopDb: -2.5, scoopHz: 320, fade: 0.4 })
  const [pL, pR] = renderFdnIR(PLATE_FDN, sr, 1.6, 10, { hpHz: 90, scoopDb: 0, scoopHz: 320, fade: 0.15 })
  const nave = toBuffer(ac, nL, nR, nL.length, sr)
  const plate = toBuffer(ac, pL, pR, pL.length, sr)
  return { nave, plate, ms: performance.now() - t0 }
}