// Shared grainy halftone comet renderer for streams and dependency wires.
// Every dot is deterministic from its curve coordinate and parameters (no hidden history).
import {black, disc, KAWAII, kawaiiHeart, kawaiiSparkle, noise, plate, screen, seed, sq, starlight, tau, unit, type Ink} from "./Halftone"

export type Pt = readonly [number, number]

export const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v)
export const smooth01 = (v: number) => {
  const c = unit(v)
  return c * c * (3 - 2 * c)
}

const hash01 = (a: number, b: number, c: number) => {
  let h = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b)
  h = Math.imul(h ^ Math.imul(b, 0xc2b2ae35), 0x27d4eb2f)
  h = Math.imul(h ^ Math.imul(c, 0x165667b1), 0x9e3779b1)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}

export interface Curve {
  readonly len: number
  readonly ds: number
  readonly count: number
  readonly xs: Float32Array
  readonly ys: Float32Array
  readonly txs: Float32Array
  readonly tys: Float32Array
  readonly ax: number
  readonly ay: number
  readonly bx: number
  readonly by: number
  readonly ex: number
  readonly ey: number
}

interface Sample { x: number; y: number; tx: number; ty: number }
const pt: Sample = {x: 0, y: 0, tx: 1, ty: 0}

function finishCurve(pts: readonly Pt[], spacing: number): Curve {
  const n = pts.length
  const cum = new Float64Array(n)
  for (let i = 1; i < n; i++) {
    cum[i] = cum[i - 1]! + Math.hypot(pts[i]![0] - pts[i - 1]![0], pts[i]![1] - pts[i - 1]![1])
  }
  const len = cum[n - 1]!
  const count = Math.max(2, Math.ceil(len / spacing) + 1)
  const ds = len > 0 ? len / (count - 1) : 1
  const xs = new Float32Array(count)
  const ys = new Float32Array(count)
  let seg = 0
  for (let i = 0; i < count; i++) {
    const target = i * ds
    while (seg < n - 2 && cum[seg + 1]! < target) seg++
    const span = cum[seg + 1]! - cum[seg]!
    const u = span > 1e-6 ? (target - cum[seg]!) / span : 0
    xs[i] = pts[seg]![0] + (pts[seg + 1]![0] - pts[seg]![0]) * u
    ys[i] = pts[seg]![1] + (pts[seg + 1]![1] - pts[seg]![1]) * u
  }
  const txs = new Float32Array(count)
  const tys = new Float32Array(count)
  for (let i = 0; i < count; i++) {
    const a = Math.max(0, i - 1), b = Math.min(count - 1, i + 1)
    const dx = xs[b]! - xs[a]!, dy = ys[b]! - ys[a]!
    const h = Math.hypot(dx, dy) || 1
    txs[i] = dx / h
    tys[i] = dy / h
  }
  const ex = xs[count - 1]!, ey = ys[count - 1]!
  const back = Math.max(0, count - 4)
  const ang = Math.atan2(ey - ys[back]!, ex - xs[back]!)
  return {
    len, ds, count, xs, ys, txs, tys, ex, ey,
    ax: ex - Math.cos(ang - 0.5) * 6.2,
    ay: ey - Math.sin(ang - 0.5) * 6.2,
    bx: ex - Math.cos(ang + 0.5) * 6.2,
    by: ey - Math.sin(ang + 0.5) * 6.2,
  }
}

export function lineCurve(x0: number, y0: number, x1: number, y1: number): Curve {
  const len = Math.hypot(x1 - x0, y1 - y0)
  const tx = len > 1e-6 ? (x1 - x0) / len : 1
  const ty = len > 1e-6 ? (y1 - y0) / len : 0
  return {
    len, ds: len || 1, count: 2,
    xs: new Float32Array([x0, x1]),
    ys: new Float32Array([y0, y1]),
    txs: new Float32Array([tx, tx]),
    tys: new Float32Array([ty, ty]),
    ex: x1, ey: y1,
    ax: x1 - tx * 5.4 - ty * 3, ay: y1 - ty * 5.4 + tx * 3,
    bx: x1 - tx * 5.4 + ty * 3, by: y1 - ty * 5.4 - tx * 3,
  }
}

/** A chain of cubic Beziers: start, then (control, control, end) per segment. */
export function cubicCurve(route: readonly Pt[], spacing = 1.6): Curve {
  const pts: Pt[] = [route[0]!]
  for (let k = 0; k + 3 < route.length; k += 3) {
    const [a, b, c, e] = [route[k]!, route[k + 1]!, route[k + 2]!, route[k + 3]!]
    const steps = 36
    for (let i = 1; i <= steps; i++) {
      const t = i / steps, m = 1 - t
      const m2 = m * m, t2 = t * t
      pts.push([
        m2 * m * a[0] + 3 * m2 * t * b[0] + 3 * m * t2 * c[0] + t2 * t * e[0],
        m2 * m * a[1] + 3 * m2 * t * b[1] + 3 * m * t2 * c[1] + t2 * t * e[1],
      ])
    }
  }
  return finishCurve(pts, spacing)
}

export function sampleCurve(curve: Curve, s: number, out: Sample): void {
  const last = curve.count - 1
  if (s <= 0) {
    out.tx = curve.txs[0]!
    out.ty = curve.tys[0]!
    out.x = curve.xs[0]! + out.tx * s
    out.y = curve.ys[0]! + out.ty * s
    return
  }
  if (s >= curve.len) {
    const over = s - curve.len
    out.tx = curve.txs[last]!
    out.ty = curve.tys[last]!
    out.x = curve.xs[last]! + out.tx * over
    out.y = curve.ys[last]! + out.ty * over
    return
  }
  const u = s / curve.ds
  const i = Math.min(last - 1, u | 0)
  const f = u - i
  out.x = curve.xs[i]! + (curve.xs[i + 1]! - curve.xs[i]!) * f
  out.y = curve.ys[i]! + (curve.ys[i + 1]! - curve.ys[i]!) * f
  out.tx = curve.txs[i]! + (curve.txs[i + 1]! - curve.txs[i]!) * f
  out.ty = curve.tys[i]! + (curve.tys[i + 1]! - curve.tys[i]!) * f
}

// Quantized ink palette (R_N redness x C_N coolness x A_N alpha levels), plus pure hot white.
// Batching squares by bucket avoids per-dot fillStyle parsing and globalAlpha switches.
const R_N = 6, C_N = 4, A_N = 24
const BUCKETS = R_N * C_N * A_N
const HOT_BUCKET = BUCKETS
type Rgb = readonly [number, number, number]
function buildPalette(base: Rgb, baseCool: Rgb, tint: Rgb, tintCool: Rgb, hot: string): string[] {
  const out: string[] = new Array(BUCKETS + 1)
  for (let ri = 0; ri < R_N; ri++) {
    const red = ri / (R_N - 1)
    for (let ci = 0; ci < C_N; ci++) {
      const cool = ci / (C_N - 1)
      const pr = base[0] + (baseCool[0] - base[0]) * cool
      const pg = base[1] + (baseCool[1] - base[1]) * cool
      const pb = base[2] + (baseCool[2] - base[2]) * cool
      const rr = tint[0] + (tintCool[0] - tint[0]) * cool
      const rg = tint[1] + (tintCool[1] - tint[1]) * cool
      const rb = tint[2] + (tintCool[2] - tint[2]) * cool
      const r = Math.round(pr + (rr - pr) * red)
      const g = Math.round(pg + (rg - pg) * red)
      const b = Math.round(pb + (rb - pb) * red)
      for (let ai = 0; ai < A_N; ai++) {
        const a = 0.09 + 0.91 * (ai / (A_N - 1))
        out[(ri * C_N + ci) * A_N + ai] = `rgba(${r},${g},${b},${a.toFixed(2)})`
      }
    }
  }
  out[HOT_BUCKET] = hot
  return out
}
const PALETTE = buildPalette([239, 238, 233], [150, 146, 140], [248, 54, 78], [168, 50, 66], "#ffffff")
const KAWAII_PALETTE = buildPalette([255, 244, 232], [216, 192, 255], [255, 96, 154], [236, 132, 204], KAWAII.butter)

export class InkBatch {
  private data: (Float32Array | null)[] = new Array(BUCKETS + 1).fill(null)
  private len = new Int32Array(BUCKETS + 1)
  private touched: number[] = []

  push(x: number, y: number, d: number, red: number, cool: number, alpha: number) {
    if (d <= 0.24 || alpha <= 0.035) return
    let idx: number
    if (alpha >= 0.99 && red < 0.04 && cool < 0.04 && d > 1.75) {
      idx = HOT_BUCKET
    } else {
      const ri = clamp(Math.round(red * (R_N - 1)), 0, R_N - 1)
      const ci = clamp(Math.round(cool * (C_N - 1)), 0, C_N - 1)
      const ai = clamp(Math.round(((alpha - 0.09) / 0.91) * (A_N - 1)), 0, A_N - 1)
      idx = (ri * C_N + ci) * A_N + ai
    }
    let arr = this.data[idx]
    const n = this.len[idx]!
    if (!arr) {
      arr = this.data[idx] = new Float32Array(384)
    } else if (n + 3 > arr.length) {
      const grown = new Float32Array(arr.length * 2)
      grown.set(arr)
      arr = this.data[idx] = grown
    }
    if (n === 0) this.touched.push(idx)
    arr[n] = x - d * 0.5
    arr[n + 1] = y - d * 0.5
    arr[n + 2] = d
    this.len[idx] = n + 3
  }

  flush(c: Ink, kawaii = false) {
    const pal = kawaii ? KAWAII_PALETTE : PALETTE
    for (let t = 0; t < this.touched.length; t++) {
      const idx = this.touched[t]!
      const n = this.len[idx]!
      const arr = this.data[idx]!
      c.fillStyle = pal[idx]!
      if (kawaii) {
        c.beginPath()
        for (let i = 0; i < n; i += 3) {
          const d = arr[i + 2]! * 1.34
          const r = d * 0.5
          const cx = arr[i]! + arr[i + 2]! * 0.5
          const cy = arr[i + 1]! + arr[i + 2]! * 0.5
          c.moveTo(cx + r, cy)
          c.arc(cx, cy, r, 0, tau)
        }
        c.fill()
      } else {
        for (let i = 0; i < n; i += 3) {
          c.fillRect(arr[i]!, arr[i + 1]!, arr[i + 2]!, arr[i + 2]!)
        }
      }
      this.len[idx] = 0
    }
    this.touched.length = 0
  }
}

export interface CometOptions {
  s0: number
  s1: number
  seed: number
  power?: number
  rest?: number
  headGain?: number
  turn?: number
  turnSoft?: number
  turnAmt?: number
  cold?: number
  tint?: number
  /** Keep the head paper-white over the last `whiteHead` px even when `tint` is high. */
  whiteHead?: number
  scale?: number
  step?: number
  tailLen?: number
  trail?: number
  /** 0..1 cutoff/dissolution progress: head drains, grains drift and settle. */
  die?: number
  /** True when the whole comet dissolves away (e.g. an aborted wire pulse). */
  dissolveAll?: boolean
  /** Squash/stretch around launch (+) or weighty arrival (-), roughly -0.4..0.9. */
  stretch?: number
  dy?: number
}

export function drawComet(batch: InkBatch, curve: Curve, opts: CometOptions) {
  const s0 = opts.s0
  const s1 = opts.s1
  const power = opts.power ?? 1
  if (power <= 0.01 || s1 <= s0 + 0.25) return

  const scale = opts.scale ?? 1
  const step = opts.step ?? 1.9
  const half = step * 0.5
  const rest = unit(opts.rest ?? 0)
  const headGain = unit(opts.headGain ?? 1)
  const turn = opts.turn ?? Infinity
  const turnSoft = opts.turnSoft ?? 13
  const turnAmt = unit(opts.turnAmt ?? (turn < Infinity ? 1 : 0))
  const cold = unit(opts.cold ?? 0)
  const tint = unit(opts.tint ?? 0)
  const whiteHead = opts.whiteHead ?? 0
  const tailLen = opts.tailLen ?? 170
  const trail = opts.trail ?? Infinity
  const die = unit(opts.die ?? 0)
  const dissolveAll = !!opts.dissolveAll
  const rowSeed = opts.seed
  const offY = opts.dy ?? 0

  const stretch = clamp(opts.stretch ?? 0, -0.45, 0.9)
  const wideMul = 1 - stretch * 0.17
  const headXMul = 1 + stretch * 0.42
  const born = unit((s1 - s0) / (12 * scale + 2))
  const sStart = Math.max(s0 - 4 * scale, s1 - trail - 6 * scale)
  const sEnd = s1 + (11 - 4 * rest) * scale * (0.45 + 0.55 * headGain) * Math.max(0.75, headXMul)
  const i0 = Math.floor(sStart / half)
  const i1 = Math.ceil(sEnd / half)
  const invTrail = trail < Infinity ? 1 / Math.max(12, trail * 0.6) : 0
  const invStart = 1 / Math.max(10, 38 * scale)
  const headRadSq = 54 * scale * scale
  const headXRadSq = headRadSq * headXMul * headXMul
  const headStrength = (1.65 - 0.58 * rest) * headGain
  const driftEase = 1 - (1 - die) * (1 - die) * (1 - die)
  const scatterEase = 1 - (1 - die) * (1 - die)
  // Brief warm ember blush as a stream is cut off, then cools to quiet ash-rose.
  const blush = die > 0 ? Math.sin(Math.min(1, die / 0.65) * Math.PI) * 0.55 : 0

  for (let i = i0; i <= i1; i++) {
    const s = i * half
    const dx = s1 - s
    const odd = i & 1
    let soft = smooth01((s - s0 + 4 * scale) * invStart)
    if (trail < Infinity) {
      soft *= smooth01((s - (s1 - trail)) * invTrail)
    }
    if (soft <= 0.004 && dx > 12 * scale) continue

    const turnRed = turnAmt > 0 && turn < Infinity
      ? unit((s - turn + turnSoft * 0.22) / turnSoft) * turnAmt
      : 0
    const wh = whiteHead > 0 ? smooth01(dx / whiteHead) : 1
    const baseRed = Math.max(tint * wh, turnRed)

    // For a cancelled stream, dissolve the post-cancel cut zone and head cluster smoothly.
    let cutZone = 0
    if (die > 0) {
      cutZone = dissolveAll
        ? 1
        : turn < Infinity
          ? Math.max(smooth01((s - (turn - 12 * scale)) / (26 * scale)), Math.exp(-sq(dx / (22 * scale))) * 0.75)
          : Math.exp(-sq(dx / (34 * scale)))
    }
    const localDie = die * cutZone

    // Feather the forward edge as it dies so there is never a truncated brush stub.
    const tipFeather = localDie > 0
      ? smooth01((dx + 9 * scale * (1 - localDie)) / (20 * scale))
      : 1

    const frontFall = dx < 0 ? Math.exp(dx / (2.9 * scale)) : 1
    const wide = (2.85 + (5.4 - 2.9 * rest) * Math.exp(-Math.abs(dx) / (30 * scale)) * (0.4 + 0.6 * headGain) * wideMul + Math.max(0, dx) * 0.009) * scale
    const alongFall = 0.36 + 0.76 * Math.exp(-Math.max(0, dx) / tailLen)
    const headBase = headStrength * Math.exp(-(dx * dx) / headXRadSq) * (1 - localDie * 0.97)

    // Cool the surviving pre-cut paper tail; cool the cut zone from blush into quiet ember mist.
    let colCool = Math.max(cold * (1 - baseRed * 0.4), localDie * 0.88 * (1 - blush * 0.65))
    let colAlpha = (1 - cold * (1 - baseRed) * 0.34)
    let colRed = baseRed
    if (localDie > 0) {
      // Softly cool the red after the initial cancel blush; no lingering neon red bar.
      colRed = baseRed * (1 - localDie * 0.32 + blush * 0.38)
      if (dissolveAll) colAlpha *= 1 - localDie
      else colAlpha *= 1 - localDie * 0.34
    }
    colRed = unit(colRed)
    colCool = unit(colCool)

    sampleCurve(curve, s, pt)
    const nx = -pt.ty, ny = pt.tx
    const jLim = Math.min(9, Math.ceil((wide * 2.2) / step))
    const jStart = -jLim + ((jLim & 1) ^ odd)
    const invWide = 1 / Math.max(0.8, wide)
    const nxCoord = s * 0.052 + rowSeed * 31.7

    for (let j = jStart; j <= jLim; j += 2) {
      const dy = j * step
      const nVal = noise(nxCoord, (j + 11) * 0.62)
      const tail = Math.exp(-sq(dy * invWide)) * alongFall * (0.42 + 0.94 * nVal) * frontFall
      const head = headBase * Math.exp(-(dy * dy) / headRadSq)
      let lum = (tail * soft * (1 - localDie * 0.35 * (1 - tipFeather)) + head) * power * born

      let px = pt.x + nx * dy
      let py = pt.y + ny * dy + offY
      let a = colAlpha
      let r = colRed

      if (localDie > 0.005) {
        const h1 = hash01(i, j, rowSeed)
        const h2 = hash01(i + 17, j - 9, rowSeed + 3)
        const h3 = hash01(i - 5, j + 23, rowSeed + 7)
        // Grains nearer the cut tip detach more strongly and drift forward & settle slightly downward.
        const nearTip = dissolveAll ? 1 : smooth01(1.15 - Math.abs(dx) / (28 * scale))
        const lift = localDie * (0.28 + 0.95 * nearTip)
        const driftS = (1.5 + h1 * 11.5) * driftEase * lift * scale
        const driftN = ((h2 - 0.5) * 14 + (0.6 + h3 * 4.5) * localDie) * scatterEase * lift * scale
        px += pt.tx * driftS + nx * driftN
        py += pt.ty * driftS + ny * driftN

        // Staggered grain fade: most grains evaporate into dark space, leaving sparse readable dust.
        if (nearTip > 0.05 || dissolveAll) {
          const keep = dissolveAll ? 0 : (h3 > 0.52 ? (0.28 + 0.38 * (h3 - 0.52) / 0.48) : 0)
          const fade = smooth01(1 - (localDie - h1 * 0.24) / (0.44 + h2 * 0.38))
          const survive = Math.max(keep, fade)
          const mixSurv = 1 - nearTip + nearTip * survive
          lum *= 0.46 + 0.54 * mixSurv
          a *= mixSurv * (0.58 + 0.42 * tipFeather + keep * 0.5)
        } else {
          lum *= 1 - localDie * 0.26 * (1 - tipFeather * 0.4)
          a *= 1 - localDie * 0.28
        }
        // Drifting outer motes briefly catch a faint ember glint while cooling.
        if (blush > 0.1 && h2 > 0.55) r = unit(r + blush * 0.4)
      }

      const d = step * Math.min(1, lum)
      if (d > 0.26 && a > 0.04) batch.push(px, py, d, r, colCool, a)
    }
  }
}

/**
 * Travelling crimson halftone shockwave from a trigger stream, leaving a quiet
 * stippled wake behind it. Strictly C1-smooth in reach and alpha (no hard cutoff
 * or bright frontier spike) so brightness rises and settles without flashing.
 */
export function drawShock(
  batch: InkBatch,
  x: number,
  y0: number,
  y1: number,
  opts: {originY: number; reach: number; waveAlpha: number; wakeAlpha: number; seed: number},
) {
  const {originY, reach, waveAlpha, wakeAlpha, seed: s0} = opts
  if (reach <= 0.5 || (waveAlpha <= 0.005 && wakeAlpha <= 0.005)) return
  const pitch = 2.15
  const j0 = Math.floor(y0 / pitch)
  const j1 = Math.ceil(y1 / pitch)
  const height = Math.max(1, y1 - y0)
  const edgeSpan = Math.min(20, height * 0.16)

  for (let j = j0; j <= j1; j++) {
    const y = j * pitch
    const dy = y - originY
    const dist = Math.abs(dy)
    if (dist > reach + 24) continue
    const edge = smooth01((y - y0) / edgeSpan) * smooth01((y1 - y) / edgeSpan)
    if (edge <= 0.005) continue
    const n = 0.58 + 0.42 * noise(s0 * 11.3, j * 0.42)
    const jx = (hash01(j, s0, 2) - 0.5) * 1.1
    const behind = smooth01((reach - dist + 14) / 30)
    // Soft Gaussian ripple drifting outward with the shock front (no hard snap at end).
    const pulse = waveAlpha > 0.005 ? waveAlpha * Math.exp(-sq((reach - dist) / 16)) : 0
    const a = edge * (wakeAlpha * behind * (0.7 + 0.3 * n) + pulse * 0.32)
    if (a <= 0.01) continue
    const d = (0.92 + 0.32 * n) * (0.38 + 0.62 * Math.max(behind, pulse)) + pulse * 0.28
    const cool = 0.32 * (1 - Math.min(1, pulse))
    batch.push(x + jx, y, d, 0.92, cool, unit(a))
    // Subtle paired side grains on the travelling pulse so it reads as a physical ripple.
    if (pulse > 0.05) {
      const spread = 2.0 + 3.6 * (1 - Math.exp(-dist / 36))
      const sideA = edge * pulse * 0.32
      const sideD = 0.76 + 0.32 * pulse
      batch.push(x - spread + jx, y, sideD, 0.96, 0.14, unit(sideA))
      batch.push(x + spread + jx, y, sideD, 0.96, 0.14, unit(sideA))
    }
  }
}

/**
 * Quiet paper-white halftone plumb line rising gently from the final landing
 * row, paired with a soft landing cushion/tick at `originY`. Strictly smooth
 * with no flash or abrupt frontier pulse.
 */
export function drawPlumb(
  batch: InkBatch,
  x: number,
  y0: number,
  y1: number,
  opts: {originY: number; reach: number; alpha: number; cushion: number; seed: number},
) {
  const {originY, reach, alpha, cushion, seed: s0} = opts
  if (alpha <= 0.005 && cushion <= 0.005) return
  const pitch = 2.15
  const j0 = Math.floor(y0 / pitch)
  const j1 = Math.ceil(y1 / pitch)
  const height = Math.max(1, y1 - y0)
  const edgeSpan = Math.min(20, height * 0.16)

  for (let j = j0; j <= j1; j++) {
    const y = j * pitch
    const dist = Math.abs(y - originY)
    if (dist > reach + 22) continue
    const edge = smooth01((y - y0) / edgeSpan) * smooth01((y1 - y) / edgeSpan)
    const rise = smooth01((reach - dist + 16) / 38)
    const n = 0.6 + 0.4 * noise(s0 * 7.7, j * 0.44)
    const jx = (hash01(j, s0, 13) - 0.5) * 1.0
    const d = (0.88 + 0.32 * n) * (0.35 + 0.65 * rise)
    const a = alpha * edge * rise * (0.68 + 0.32 * n)
    if (a > 0.01) batch.push(x + jx, y, d, 0, 0.22, unit(a))
  }

  // Soft landing cushion at originY: brief gentle horizontal bloom that settles into a tiny tick.
  if (alpha > 0.02 || cushion > 0.01) {
    const span = 5.5 + 8.5 * cushion
    const baseA = alpha * 0.42 + cushion * 0.38
    for (let dx = -span; dx <= span; dx += 2.0) {
      const fall = Math.exp(-sq(dx / (3.4 + 4.8 * cushion)))
      const d = (0.9 + 0.45 * cushion) * (0.45 + 0.55 * fall)
      batch.push(x + dx, originY, d, 0, 0.12 * (1 - cushion), unit(baseA * fall))
    }
  }
}

/** Delicate vertical halftone baton connecting a finished task to the one claiming its slot. */
export function drawHandoff(
  batch: InkBatch,
  x: number,
  y0: number,
  y1: number,
  opts: {progress: number; settle: number; alpha?: number; seed: number},
) {
  const {progress, settle, alpha = 1, seed: s0} = opts
  if (progress <= 0.005 || alpha <= 0.01) return
  const dir = y1 >= y0 ? 1 : -1
  const top = y0 + dir * 6
  const bot = y1 - dir * 6
  const span = Math.abs(bot - top)
  if (span < 2) return
  const p = smooth01(progress)
  const reach = span * p
  const restAlpha = (0.76 - 0.34 * smooth01(settle)) * alpha
  const pitch = 2.4
  const steps = Math.ceil(span / pitch)
  for (let i = 0; i <= steps; i++) {
    const dist = i * pitch
    if (dist > reach + 4) continue
    const y = top + dir * dist
    const front = smooth01((reach - dist + 3) / 7)
    const head = progress < 0.99 ? Math.exp(-sq((reach - dist) / 5.5)) * (1 - settle * 0.85) : 0
    const ends = smooth01(dist / 6) * smooth01((span - dist) / 6)
    const n = 0.65 + 0.35 * noise(s0 * 9.1, i * 0.55)
    const jx = (hash01(i, s0, 5) - 0.5) * 0.8
    const d = (0.88 + 0.32 * n + 0.85 * head) * (0.45 + 0.55 * front)
    const a = restAlpha * (0.45 + 0.55 * ends) * front + head * alpha * 0.55
    batch.push(x + jx, y, d, 0, 0.16 * settle, unit(a))
  }
  // Tiny halftone chevron and launch seed dot where the baton meets the next stream.
  if (p > 0.65) {
    const land = smooth01((p - 0.65) / 0.35)
    const tipA = restAlpha * land * 1.18
    for (let k = 1; k <= 3; k++) {
      const o = k * 1.25
      const d = 1.08 - k * 0.12
      batch.push(x - o, bot - dir * o, d, 0, 0.12 * settle, unit(tipA))
      batch.push(x + o, bot - dir * o, d, 0, 0.12 * settle, unit(tipA))
    }
    const seedA = (0.72 - 0.32 * smooth01(settle)) * alpha * land
    batch.push(x, y1, 1.85, 0, 0.08 * settle, unit(seedA))
    batch.push(x + 2.2, y1, 1.15, 0, 0.18 * settle, unit(seedA * 0.65))
    batch.push(x + 4.4, y1, 0.9, 0, 0.22 * settle, unit(seedA * 0.45))
  }
}

/** Compact halftone arrival burst or failure scatter sparks. */
export function drawBurst(
  batch: InkBatch,
  x: number,
  y: number,
  opts: {progress: number; radius: number; red: number; alpha: number; seed: number; count?: number},
) {
  const {progress, radius, red, alpha, seed: s0, count = 14} = opts
  if (progress <= 0 || progress >= 1 || alpha <= 0.01) return
  const expand = 1 - (1 - progress) * (1 - progress) * (1 - progress)
  const fade = smooth01(progress / 0.14) * smooth01((1 - progress) / 0.78)
  for (let i = 0; i < count; i++) {
    const h1 = hash01(i, s0, 11)
    const h2 = hash01(i, s0, 29)
    const ang = (i / count) * tau + (h1 - 0.5) * 0.55
    const dist = radius * (0.28 + 0.72 * h2) * expand
    const px = x + Math.cos(ang) * dist
    const py = y + Math.sin(ang) * dist
    const d = (0.65 + 0.95 * h1) * (0.35 + 0.65 * fade)
    batch.push(px, py, d, red, 0.2 * progress, alpha * fade * (0.55 + 0.45 * h2))
  }
}

/** Delicate halftone-stippled idle wire track, matching the comet material. */
export function drawTrack(c: Ink, curve: Curve, seedVal: number, alpha = 0.24, kawaii = false) {
  if (kawaii) {
    c.save()
    c.strokeStyle = `rgba(197,176,206,${(alpha * 1.1).toFixed(2)})`
    c.lineWidth = 1.35
    c.lineCap = "round"
    c.setLineDash([2.2, 4.2])
    c.beginPath()
    for (let i = 0; i < curve.count; i++) {
      if (i === 0) c.moveTo(curve.xs[i]!, curve.ys[i]!)
      else c.lineTo(curve.xs[i]!, curve.ys[i]!)
    }
    c.stroke()
    c.setLineDash([])
    c.strokeStyle = `rgba(205,184,255,${(alpha * 1.35).toFixed(2)})`
    c.lineWidth = 1.35
    c.lineJoin = "round"
    c.beginPath()
    c.moveTo(curve.ax, curve.ay)
    c.lineTo(curve.ex, curve.ey)
    c.lineTo(curve.bx, curve.by)
    c.stroke()
    c.restore()
    return
  }
  const pitch = 2.9
  c.fillStyle = `rgba(176,172,164,${alpha})`
  for (let s = 3; s <= curve.len - 2; s += pitch) {
    sampleCurve(curve, s, pt)
    const edge = smooth01(s / 10) * smooth01((curve.len - s) / 8)
    const n = noise(s * 0.07 + seedVal * 17, seedVal * 5)
    const off = (n - 0.5) * 1.1
    const d = (0.68 + 0.42 * n) * (0.45 + 0.55 * edge)
    if (d > 0.28) c.fillRect(pt.x - pt.ty * off - d * 0.5, pt.y + pt.tx * off - d * 0.5, d, d)
  }
  c.strokeStyle = `rgba(156,152,144,${(alpha * 0.85).toFixed(2)})`
  c.lineWidth = 0.95
  c.lineCap = "round"
  c.lineJoin = "round"
  c.beginPath()
  c.moveTo(curve.ax, curve.ay)
  c.lineTo(curve.ex, curve.ey)
  c.lineTo(curve.bx, curve.by)
  c.stroke()
}

/** Subtle lit chevron matching a curve's active halftone tint. */
export function drawArrow(c: Ink, curve: Curve, red: number, alpha: number, kawaii = false) {
  if (alpha <= 0.03) return
  if (kawaii) {
    const r = Math.round(159 + (255 - 159) * red)
    const g = Math.round(240 + (147 - 240) * red)
    const b = Math.round(208 + (174 - 208) * red)
    c.strokeStyle = `rgba(${r},${g},${b},${Math.min(1, alpha * 1.15).toFixed(2)})`
    c.lineWidth = 1.65
  } else {
    const r = Math.round(218 + (244 - 218) * red)
    const g = Math.round(216 + (68 - 216) * red)
    const b = Math.round(210 + (88 - 210) * red)
    c.strokeStyle = `rgba(${r},${g},${b},${alpha.toFixed(2)})`
    c.lineWidth = 1.1
  }
  c.lineCap = "round"
  c.lineJoin = "round"
  c.beginPath()
  c.moveTo(curve.ax, curve.ay)
  c.lineTo(curve.ex, curve.ey)
  c.lineTo(curve.bx, curve.by)
  c.stroke()
}

let cachedWin: HTMLCanvasElement | undefined
let cachedWinKawaii: HTMLCanvasElement | undefined
function kawaiiWinStar() {
  const c = plate(64, 64)
  c.translate(32, 32)
  const g = c.createRadialGradient(0, 0, 2, 0, 0, 25)
  g.addColorStop(0, "rgba(255,230,163,0.92)")
  g.addColorStop(0.5, "rgba(255,147,174,0.34)")
  g.addColorStop(1, "rgba(255,147,174,0)")
  c.fillStyle = g
  disc(c, 0, 0, 25)
  kawaiiSparkle(c, 0, 0, 21, KAWAII.gold)
  kawaiiSparkle(c, 0, 0, 12.5, KAWAII.butter)
  kawaiiSparkle(c, -13, -12, 4.4, KAWAII.pinkSoft)
  kawaiiSparkle(c, 14, 11, 3.8, KAWAII.sky)
  kawaiiHeart(c, 0, 0.5, 4.2, KAWAII.pinkHot, KAWAII.butter)
  return c.canvas
}
export const winStar = (kawaii = false) => (kawaii ? (cachedWinKawaii ??= kawaiiWinStar()) : (cachedWin ??= starlight()))

let cachedFail: HTMLCanvasElement | undefined
let cachedFailKawaii: HTMLCanvasElement | undefined
function kawaiiFailStar() {
  const c = plate(40, 40)
  c.translate(20, 20)
  const g = c.createRadialGradient(0, 0, 1.5, 0, 0, 16)
  g.addColorStop(0, "rgba(255,94,144,0.58)")
  g.addColorStop(1, "rgba(255,94,144,0)")
  c.fillStyle = g
  disc(c, 0, 0, 16)
  c.save()
  c.rotate(Math.PI / 4)
  c.lineCap = "round"
  for (const [col, w] of [[KAWAII.outline, 6.2], [KAWAII.pinkHot, 3.6], [KAWAII.pinkSoft, 1.4]] as const) {
    c.strokeStyle = col
    c.lineWidth = w
    c.beginPath()
    c.moveTo(-7.2, 0); c.lineTo(7.2, 0)
    c.moveTo(0, -7.2); c.lineTo(0, 7.2)
    c.stroke()
  }
  c.restore()
  kawaiiSparkle(c, 10, -10, 2.8, KAWAII.gold)
  return c.canvas
}
/** Crisp 45-degree Blood-red halftone cross-spark, distinct from the winner's white starlight. */
export function failStar(kawaii = false) {
  if (kawaii) return (cachedFailKawaii ??= kawaiiFailStar())
  if (cachedFail) return cachedFail
  const c = plate(40, 40)
  c.translate(20, 20)
  c.fillStyle = black
  disc(c, 0, 0, 4.2)
  c.fillStyle = "#f2304a"
  const rand = seed(919)
  screen(c, 16, 16, (x, y) => {
    const u = (x + y) * 0.7071, v = (y - x) * 0.7071
    const r = Math.hypot(x, y)
    const ray = Math.min(Math.abs(u), Math.abs(v))
    const core = 1.45 * Math.exp(-r / 3.4)
    const halo = (0.28 + 0.36 * rand()) * Math.exp(-r / 7.5)
    return (core + halo + 1.55 * Math.exp(-ray * 2.1 - r / 9.5)) * unit((16 - r) / 8)
  }, 1.25)
  c.rotate(Math.PI / 4)
  c.fillStyle = "#ff4b64"
  for (let i = 0; i < 4; i++) {
    c.rotate(tau / 4)
    c.beginPath()
    c.moveTo(-1.25, 0)
    c.lineTo(0, 12.2)
    c.lineTo(1.25, 0)
    c.fill()
  }
  c.fillStyle = "#ffd0d6"
  disc(c, 0, 0, 2.2)
  return (cachedFail = c.canvas)
}
