/**
 * One model of how the benchmark chart's text moves, shared by the WebGPU and the DOM renderer.
 *
 * Every piece of text is a run: a face on its cell's reel. A cell (a label, or a metric like
 * "1.68× faster") is a Ticker. A change that keeps the cell's shape (same unit) rolls each
 * changed digit on its own wheel in the direction the value moved, glides columns to their new
 * places, and fades columns in and out, as @kitlangton/rolling-number does. A change of words or
 * unit rolls the whole cell to a new face, up when moving forward and down when moving back, as
 * the landing page's RollWord does. Nothing animates its own opacity during a roll; the
 * renderers' masks do that.
 *
 * All motion lives in a Blood spring bank (`BloodSpringPool`); this module only decides targets.
 */
import { type BloodSpringPool, type SpringSpec, fromRollingMs, fromVisualDuration } from "./bloodMotion"

export interface NumVal {
  n?: number
  d?: number
  prefix?: string
  suffix?: string
  text?: string
  /** Group thousands with commas, as Intl.NumberFormat does ("1,545"). */
  group?: boolean
}

export interface MotionTokens {
  /** Whole-face rolls: labels, units, headers. */
  roll: SpringSpec
  /** Digit wheels, column glides and their fades. */
  digit: SpringSpec
  /** Bar fractions. */
  bar: SpringSpec
  /** The tab underline. */
  tab: SpringSpec
  /** Seconds between one row starting and the next. */
  stagger: number
}

/** The landing page's own motion — pkg/ui's tactile `morph` preset (0.30 s, bounce 0.16). */
export const SITE_MOTION: MotionTokens = tokenMotion(0.30, 0.16)

/** A token preset from pkg/ui/motion_tokens.blood applied across the chart; digits keep the site's 1.5x ratio. */
export function tokenMotion(duration: number, bounce: number): MotionTokens {
  const s = { duration, bounce }
  return { roll: s, digit: { duration: duration * 1.5, bounce }, bar: s, tab: s, stagger: 0.022 }
}

/** Where a run's text is pinned: the cell's left edge (labels) or its right edge (metrics). */
export type Align = "left" | "right"

export interface Run {
  readonly id: number
  /** Glyphs of a text run; "" for a digit wheel. */
  text: string
  /** Advances from the anchor, used while xTrack is -1. */
  xStatic: number
  xTrack: number
  /** The face's place on its ticker's reel. */
  face: number
  /** Digit wheel track, or -1 for a text run. */
  wheel: number
  alpha: number
  /** Extra drop in digit pitches (an entering digit rises from 1 to 0). */
  lift: number
}

interface Token {
  key: string
  text: string
  digit?: number
  x: number
}

interface Shape {
  sig: string
  text: string
  value?: number
  toks: Token[]
}

interface Face {
  pos: number
  shape: Shape
  live: Map<string, Run>
  leaving: Run[]
}

let nextRunId = 1

function width(t: Token): number { return t.digit === undefined ? [...t.text].length : 1 }

/** A value's glyph tokens, each with its x in advances from the anchor. */
export function shapeOf(v: NumVal | string, align: Align): Shape {
  const toks: Token[] = []
  if (typeof v === "string" || v.n === undefined) {
    const text = typeof v === "string" ? v : (v.text ?? "—")
    toks.push({ key: "text", text, x: 0 })
    if (align === "right") toks[0]!.x = -[...text].length
    return { sig: `text:${text}`, text, toks }
  }
  const d = v.d ?? 0
  const body = Math.abs(v.n).toFixed(d)
  const [int = "", frac = ""] = body.split(".")
  const pre = (v.n < 0 ? "-" : "") + (v.prefix ?? "")
  if (pre) toks.push({ key: "pre", text: pre, x: 0 })
  for (let i = 0; i < int.length; i++) {
    const e = int.length - 1 - i
    toks.push({ key: `d${e}`, text: int[i]!, digit: Number(int[i]), x: 0 })
    if (v.group && e > 0 && e % 3 === 0) toks.push({ key: `g${e}`, text: ",", x: 0 })
  }
  if (frac) {
    toks.push({ key: "dot", text: ".", x: 0 })
    for (let i = 0; i < frac.length; i++) toks.push({ key: `d-${i + 1}`, text: frac[i]!, digit: Number(frac[i]), x: 0 })
  }
  if (v.suffix) toks.push({ key: "suf", text: v.suffix, x: 0 })
  let total = 0
  for (const t of toks) total += width(t)
  let c = align === "right" ? -total : 0
  for (const t of toks) { t.x = c; c += width(t) }
  const text = toks.map(t => t.text).join("")
  return { sig: `num:${pre}|${v.suffix ?? ""}`, text, value: v.n, toks }
}

/** rolling-number's wheel target: the nearest place showing digit, reached by turning in dir. */
function wheelTarget(pos: number, digit: number, dir: number): number {
  let r = Math.floor(pos / 10) * 10 + digit
  if (dir > 0 && r < pos - 0.001) r += 10
  else if (dir < 0 && r > pos + 0.001) r -= 10
  else if (dir === 0) r += Math.round((pos - r) / 10) * 10
  return r
}

const scaled = (s: SpringSpec, k: number): SpringSpec => ({ duration: s.duration * k, bounce: 0 })
/** rolling-number's duration in seconds for a Blood digit spring (inverse of fromRollingMs). */
const rollingSeconds = (s: SpringSpec) => (s.duration * 10) / (2 * Math.PI)

export class Ticker {
  readonly reel: number
  /** Bumps whenever runs appear or go, so renderers know to rebuild. */
  version = 0
  ink: number
  private target = 0
  private faces: Face[] = []

  constructor(private readonly bank: BloodSpringPool, readonly align: Align, initial: NumVal | string, ink: number) {
    this.ink = ink
    this.reel = bank.alloc(0)
    this.faces.push(this.build(shapeOf(initial, align), 0))
  }

  /** The text the cell is heading to (the sizer's text). */
  get text(): string { return this.current().shape.text }

  setInk(ink: number): void {
    if (ink !== this.ink) { this.ink = ink; this.version++ }
  }

  /** Every run, current and leaving, with its face. */
  *runs(): Generator<Run> {
    for (const f of this.faces) {
      for (const r of f.live.values()) yield r
      for (const r of f.leaving) yield r
    }
  }

  /** Whether the reel or any current or leaving run track is still in motion. */
  moving(): boolean {
    const busy = (id: number) => id >= 0 && this.bank.moving(id)
    if (busy(this.reel)) return true
    for (const r of this.runs()) {
      if (busy(r.wheel) || busy(r.xTrack) || busy(r.alpha) || busy(r.lift)) return true
    }
    return false
  }

  update(next: NumVal | string, dir: 1 | -1, delay: number, m: MotionTokens): void {
    const shape = shapeOf(next, this.align)
    const cur = this.current()
    this.sweep()
    if (cur.shape.sig === shape.sig) {
      if (cur.shape.text !== shape.text && shape.value !== undefined) this.morph(cur, shape, delay, m)
      return
    }
    const pos = this.target + dir
    this.faces = this.faces.filter(f => {
      if (f.pos !== pos) return true
      this.drop(f)
      return false
    })
    this.faces.push(this.build(shape, pos))
    this.target = pos
    this.bank.set(this.reel, pos, m.roll, delay)
    this.version++
  }

  dispose(): void {
    for (const f of this.faces) this.drop(f)
    this.faces = []
    this.bank.free(this.reel)
  }

  private current(): Face {
    return this.faces.find(f => f.pos === this.target) ?? this.faces[this.faces.length - 1]!
  }

  /** Drop faces two or more places off target and leaving columns that have faded out. */
  private sweep(): void {
    this.faces = this.faces.filter(f => {
      if (Math.abs(f.pos - this.target) < 2) return true
      this.drop(f)
      return false
    })
    for (const f of this.faces) {
      f.leaving = f.leaving.filter(r => {
        if (r.alpha >= 0 && (this.bank.moving(r.alpha) || this.bank.x(r.alpha) > 0.002)) return true
        this.free(r)
        this.version++
        return false
      })
    }
  }

  private build(shape: Shape, pos: number): Face {
    const live = new Map<string, Run>()
    for (const t of shape.toks) {
      live.set(t.key, {
        id: nextRunId++,
        text: t.digit === undefined ? t.text : "",
        xStatic: t.x,
        xTrack: -1,
        face: pos,
        wheel: t.digit === undefined ? -1 : this.bank.alloc(t.digit),
        alpha: -1,
        lift: -1,
      })
    }
    return { pos, shape, live, leaving: [] }
  }

  /** Same unit, new number: rolling-number's commit, on Blood springs. */
  private morph(face: Face, shape: Shape, delay: number, m: MotionTokens): void {
    const bank = this.bank
    const dir = Math.sign((shape.value ?? 0) - (face.shape.value ?? 0))
    const xOf = (r: Run) => (r.xTrack >= 0 ? bank.x(r.xTrack) : r.xStatic)
    const widthOf = (r: Run) => (r.wheel >= 0 ? 1 : [...r.text].length)
    const live = face.live
    const next = new Map(shape.toks.map(t => [t.key, t]))

    // New columns open from the left edge of the next kept column (or the right edge of the last).
    const startX = new Map<string, number>()
    let pending: string[] = []
    let edge: number | undefined
    for (const t of shape.toks) {
      const r = live.get(t.key)
      if (!r) { pending.push(t.key); continue }
      for (const k of pending) startX.set(k, xOf(r))
      pending = []
      edge = xOf(r) + widthOf(r)
    }
    for (const k of pending) startX.set(k, edge ?? next.get(k)!.x)

    // Leaving columns close onto where the next kept column is going.
    const exitX = new Map<string, number>()
    pending = []
    let newEdge: number | undefined
    for (const [k, r] of [...live.entries()].sort((a, b) => xOf(a[1]) - xOf(b[1]))) {
      const t = next.get(k)
      if (!t) { pending.push(k); continue }
      for (const p of pending) exitX.set(p, t.x)
      pending = []
      newEdge = t.x + width(t)
      void r
    }
    for (const p of pending) exitX.set(p, newEdge ?? xOf(live.get(p)!))

    // Outward cascade: a new column waits by its distance from the nearest kept digit.
    const kept = shape.toks.map(t => t.digit !== undefined && live.has(t.key))
    const ranks = shape.toks.map((_, i) => {
      if (kept[i]) return 0
      let best = Infinity
      kept.forEach((k, j) => { if (k) best = Math.min(best, Math.abs(i - j)) })
      return best === Infinity ? i + 1 : best
    })
    const span = rollingSeconds(m.digit)
    const maxRank = Math.max(0, ...ranks.map(r => r - 1))
    const step = Math.min(span * 0.045, (span * 0.3) / Math.max(1, maxRank))
    const fadeShort = scaled(m.digit, 0.39)

    shape.toks.forEach((t, i) => {
      const r = live.get(t.key)
      if (r) {
        if (r.xTrack < 0 && r.xStatic !== t.x) r.xTrack = bank.alloc(r.xStatic)
        if (r.xTrack >= 0) bank.set(r.xTrack, t.x, m.digit, delay)
        if (t.digit !== undefined && r.wheel >= 0) {
          const target = wheelTarget(bank.target(r.wheel), t.digit, dir)
          bank.set(r.wheel, target, m.digit, delay)
        }
        return
      }
      const wait = delay + Math.max(0, ranks[i]! - 1) * step
      const run: Run = {
        id: nextRunId++,
        text: t.digit === undefined ? t.text : "",
        xStatic: t.x,
        xTrack: bank.alloc(startX.get(t.key) ?? t.x),
        face: face.pos,
        wheel: t.digit === undefined ? -1 : bank.alloc(t.digit),
        alpha: bank.alloc(0),
        lift: t.digit === undefined ? -1 : bank.alloc(1),
      }
      bank.set(run.xTrack, t.x, m.digit, wait)
      bank.set(run.alpha, 1, t.digit === undefined ? fadeShort : scaled(m.digit, 1), wait)
      if (run.lift >= 0) bank.set(run.lift, 0, m.digit, wait + span * 0.14)
      live.set(t.key, run)
      this.version++
    })

    for (const [k, r] of [...live.entries()]) {
      if (next.has(k)) continue
      live.delete(k)
      if (r.xTrack < 0) r.xTrack = bank.alloc(r.xStatic)
      bank.set(r.xTrack, exitX.get(k) ?? r.xStatic, m.digit, delay)
      if (r.alpha < 0) r.alpha = bank.alloc(1)
      bank.set(r.alpha, 0, r.wheel >= 0 ? scaled(m.digit, 0.65) : fadeShort, delay)
      face.leaving.push(r)
      this.version++
    }
    face.shape = shape
  }

  private drop(f: Face): void {
    for (const r of f.live.values()) this.free(r)
    for (const r of f.leaving) this.free(r)
    f.live.clear()
    f.leaving = []
  }

  private free(r: Run): void {
    this.bank.free(r.xTrack)
    this.bank.free(r.wheel)
    this.bank.free(r.alpha)
    this.bank.free(r.lift)
    r.xTrack = r.wheel = r.alpha = r.lift = -1
  }
}

/** Ink codes both renderers share: 0 gain, 1 muted, 2 blood, 3 rival, 4 label. */
export const INK = { gain: 0, muted: 1, blood: 2, rival: 3, label: 4 } as const

export interface ChartRow {
  label: string
  frac: number
  gain: NumVal
  bloodVal: NumVal
  rivalVal: NumVal
  loss?: boolean
  muted?: boolean
  rivalMark?: number
}

export interface RowTickers {
  label: Ticker
  gain: Ticker
  blood: Ticker
  rival: Ticker
}

/** Six rows of tickers: the chart's whole text state. Hidden rows keep their last text. */
export class ChartText {
  readonly rows: RowTickers[]

  constructor(bank: BloodSpringPool, initial: readonly ChartRow[], slots = 6) {
    this.rows = Array.from({ length: slots }, (_, i) => {
      const r = initial[i] ?? initial[initial.length - 1]!
      return {
        label: new Ticker(bank, "left", r.label, INK.label),
        gain: new Ticker(bank, "right", r.gain, r.loss || r.muted ? INK.muted : INK.gain),
        blood: new Ticker(bank, "right", r.bloodVal, INK.blood),
        rival: new Ticker(bank, "right", r.rivalVal, INK.rival),
      }
    })
  }

  apply(next: readonly ChartRow[], dir: 1 | -1, m: MotionTokens): void {
    next.forEach((r, i) => {
      const t = this.rows[i]
      if (!t) return
      const delay = i * m.stagger
      t.label.update(r.label, dir, delay, m)
      t.gain.setInk(r.loss || r.muted ? INK.muted : INK.gain)
      t.gain.update(r.gain, dir, delay, m)
      t.blood.update(r.bloodVal, dir, delay, m)
      t.rival.update(r.rivalVal, dir, delay, m)
    })
  }

  /** Sum of every ticker's version: changes whenever any run appears, goes or changes ink. */
  get version(): number {
    let v = 0
    for (const r of this.rows) v += r.label.version + r.gain.version + r.blood.version + r.rival.version
    return v
  }

  dispose(): void {
    for (const r of this.rows) { r.label.dispose(); r.gain.dispose(); r.blood.dispose(); r.rival.dispose() }
  }
}