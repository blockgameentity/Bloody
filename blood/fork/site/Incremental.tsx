import {type KeyboardEvent, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState} from "react"
import {BloodText} from "./bloodUi"
import {clamp, cubicCurve, drawArrow, drawBurst, drawComet, drawTrack, InkBatch, sampleCurve, smooth01, type Curve, type Pt} from "./Comet"
import {Tabs} from "./FeatureSections"
import {KAWAII, kawaiiHeart, kawaiiSparkle, unit} from "./Halftone"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"
import {reducedMotion, simClock, useNarrowSim} from "./inkSim"
import {CodeRow, Source, Syntax} from "./NeoBloodCode"
import {advance} from "./Spring"
import {playStreamCue, unlockStreamSfx} from "./StreamSfx"
import {Pages} from "./Travel"
import {Try} from "./Try"
import "./Incremental.css"

type Mode = "body" | "sig"
type State = "idle" | "edited" | "cached" | "may" | "recheck" | "rerun"
type EdgeKind = Exclude<State, "edited">

// Kept in sync with Incremental.blood (checked by examples.test.ts).
const FNS = [
  ["price", "qty: u64", "u64", "if qty >= 10 { 20 } else { 25 }", "if qty >= 10 { 18 } else { 25 }", "bulk_at: u64 = 10", "if qty >= bulk_at { 20 } else { 25 }"],
  ["subtotal", "qty: u64", "u64", "price(qty) * qty", "price(qty) * qty * 9 / 10", "pct_off: u64 = 0", "price(qty) * qty * (100 - pct_off) / 100"],
  ["price_tag", "qty: u64", "str", "\"${price(qty)} USD each\"", "\"${price(qty)} USD / item\"", "currency: str = \"USD\"", "\"${price(qty)} ${currency} each\""],
  ["with_tax", "qty: u64", "u64", "subtotal(qty) * 108 / 100", "subtotal(qty) * 110 / 100", "rate: u64 = 8", "subtotal(qty) * (100 + rate) / 100"],
  ["shipping", "qty: u64", "u64", "if subtotal(qty) >= 50 { 0 } else { 8 }", "if subtotal(qty) >= 75 { 0 } else { 8 }", "free_at: u64 = 50", "if subtotal(qty) >= free_at { 0 } else { 8 }"],
  ["receipt", "qty: u64", "str", "\"total: ${with_tax(qty) + shipping(qty)} USD\"", "\"due: ${with_tax(qty) + shipping(qty)} USD\"", "label: str = \"total\"", "\"${label}: ${with_tax(qty) + shipping(qty)} USD\""],
] as const
const LABELS = [...FNS.map(f => f[0]), "test_receipt", "test_shipping", "test_price_tag"] as const
const EDGES: readonly Pt[] = [[0, 1], [0, 2], [1, 3], [1, 4], [3, 5], [4, 5], [5, 6], [4, 7], [2, 8]]
const TABS: [Mode, string][] = [["body", "edit body"], ["sig", "change signature"]]
// One quiet word only where needed; edited, reused and unchanged states speak for themselves.
const TAG: Record<State, string> = {idle: "", edited: "", cached: "", may: "maybe", recheck: "recheck", rerun: "rerun"}
const ARIA_STATE: Record<State, string> = {idle: "unchanged", edited: "edited", cached: "check reused", may: "may recheck", recheck: "recheck", rerun: "rerun"}
const NAV: readonly (readonly Record<string, number>[])[] = [
  [{ArrowRight: 1, ArrowDown: 2, ArrowUp: 3}, {ArrowLeft: 0, ArrowRight: 4, ArrowUp: 3, ArrowDown: 2}, {ArrowLeft: 0, ArrowUp: 1, ArrowRight: 4}, {ArrowLeft: 1, ArrowRight: 5, ArrowDown: 4}, {ArrowLeft: 1, ArrowUp: 3, ArrowRight: 5, ArrowDown: 2}, {ArrowLeft: 3, ArrowDown: 4}],
  [{ArrowDown: 1, ArrowRight: 2}, {ArrowUp: 0, ArrowDown: 3, ArrowRight: 2}, {ArrowLeft: 1, ArrowUp: 0, ArrowDown: 4}, {ArrowUp: 1, ArrowDown: 5, ArrowRight: 4}, {ArrowLeft: 5, ArrowUp: 2}, {ArrowUp: 3, ArrowRight: 4}],
]
const WIDE_POS: readonly [number, number, boolean?][] = [[42, 116], [212, 116], [212, 190], [392, 42], [392, 116], [570, 42], [728, 42, true], [728, 116, true], [728, 190, true]]
const NARROW_POS: readonly [number, number, boolean?][] = [[80, 32], [80, 124], [254, 124], [80, 216], [254, 308], [80, 308], [80, 400], [254, 400], [254, 216]]
// Each route is a chain of cubic Beziers: start, then (control, control, end) per segment.
// Long edges carry two cubics sharing the same tangent at the join. Endpoints stay docked.
const WIDE_ROUTES: readonly (readonly Pt[])[] = [
  [[84, 111], [108, 95], [132, 102], [156, 111]],
  [[84, 121], [96, 158], [120, 193], [151, 190]],
  [[268, 111], [292, 111], [294, 42], [336, 42]],
  [[268, 121], [286, 133], [316, 136], [336, 121]],
  [[448, 37], [470, 22], [496, 22], [518, 35]],
  [[448, 111], [478, 108], [488, 54], [518, 49]],
  [[622, 42], [652, 61], [682, 52], [710, 42]],
  [[448, 121], [500, 96], [568, 150], [606, 125], [644, 100], [674, 138], [710, 121]],
  [[273, 190], [326, 220], [412, 208], [488, 193], [564, 178], [634, 168], [710, 190]],
]
const NARROW_ROUTES: readonly (readonly Pt[])[] = [
  [[80, 68], [97, 74], [80, 90], [80, 103]],
  [[121, 32], [168, 18], [244, 48], [254, 103]],
  [[80, 160], [63, 166], [80, 182], [80, 195]],
  [[135, 124], [168, 124], [130, 294], [199, 302]],
  [[80, 252], [97, 258], [80, 274], [80, 287]],
  [[199, 314], [176, 326], [150, 326], [130, 312]],
  [[80, 344], [63, 350], [80, 366], [80, 379]],
  [[254, 344], [271, 350], [254, 366], [254, 379]],
  [[254, 160], [237, 166], [254, 182], [254, 195]],
]

const WIDE_CURVES: readonly Curve[] = WIDE_ROUTES.map(r => cubicCurve(r))
const NARROW_CURVES: readonly Curve[] = NARROW_ROUTES.map(r => cubicCurve(r))

function analyze(sel: number, mode: Mode) {
  const dist = new Array<number>(LABELS.length).fill(99)
  dist[sel] = 0
  for (const q = [sel]; q.length;) {
    const u = q.shift()!
    for (const [a, b] of EDGES) if (a === u && dist[b]! > dist[u]! + 1) { dist[b] = dist[u]! + 1; q.push(b) }
  }
  const states: State[] = LABELS.map((_, i) =>
    dist[i] === 0 ? "edited" : dist[i]! >= 99 ? "idle" : i >= FNS.length ? "rerun" : mode === "body" ? "cached" : dist[i] === 1 ? "recheck" : "may",
  )
  const edges = EDGES.map(([a, b]) => {
    const to = states[b]!
    return {hop: dist[a]!, kind: (dist[a]! >= 99 || to === "idle" || to === "edited" ? "idle" : to) as EdgeKind, src: states[a]!}
  })
  return {dist, states, edges}
}

function formatStat(sel: number, mode: Mode, states: readonly State[]) {
  const name = FNS[sel]![0]
  const tests = LABELS.filter((_, i) => i >= FNS.length && states[i] === "rerun")
  const rechecked = LABELS.filter((_, i) => i < FNS.length && states[i] === "recheck")
  const reused = states.filter((st, i) => i < FNS.length && st === "cached").length
  const testList = tests.length ? tests.join(", ") : "no tests"
  return mode === "body"
    ? `${name} · ${reused ? "type checks reused" : "no other functions"} · rerun ${testList}`
    : `${name} · ${rechecked.length ? `recheck ${rechecked.join(", ")}` : "no other functions"} · rerun ${testList}`
}
const ALL_STATS: readonly string[] = FNS.flatMap((_, i) =>
  (["body", "sig"] as const).map(m => formatStat(i, m, analyze(i, m).states)),
)

function Edits({index, mode}: {index: number; mode: Mode}) {
  const signature = mode === "sig"
  const row = (mark: "+" | "-" | " ", code: string) => <span className="ic-line" data-mark={mark}>
    <span className="ic-mark" aria-hidden="true">{mark}</span><CodeRow><Syntax code={code}/></CodeRow>
  </span>
  return <div className="ic-diff" aria-label={`edit to ${FNS[index]![0]}`}>
    <Source>
      <Pages index={index * 2 + Number(signature)}>
        {FNS.flatMap(([name, args, ty, before, body, param, revised]) => [
          <div key={name}>
            {row(" ", `fn ${name}(${args}) -> ${ty} {`)}
            {row("-", `    ${before}`)}
            {row("+", `    ${body}`)}
            {row(" ", "}")}
          </div>,
          <div key={`${name}-sig`}>
            {row("-", `fn ${name}(${args}) -> ${ty} {`)}
            {row("-", `    ${before}`)}
            {row("+", `fn ${name}(${args}, ${param}) -> ${ty} {`)}
            {row("+", `    ${revised}`)}
            {row(" ", "}")}
          </div>,
        ])}
      </Pages>
    </Source>
  </div>
}

const wireDuration = (curve: Curve) => clamp(0.085 + curve.len / 2800, 0.1, 0.21)
const NODE_PAUSE = 0.022
const TICK_PRIORITY: Record<State, number> = {rerun: 4, recheck: 3, may: 2, cached: 1, edited: 0, idle: 0}
const kindStyle = (kind: EdgeKind): [number, number, number] => {
  // [settledLit, tint, cold]
  if (kind === "recheck" || kind === "rerun") return [0.88, 0.94, 0.1]
  if (kind === "may") return [0.64, 0.34, 0.24]
  if (kind === "cached") return [0.54, 0, 0.22]
  return [0, 0, 0.28]
}

interface Pulse {
  edge: number
  s: number
  dur: number
  tint: number
  power: number
  die: number
  dying: boolean
  tailReveal: boolean
}

interface WireSim {
  /** Settled trail brightness 0..1 */
  lit: number; vLit: number; toLit: number
  /** Settled trail redness 0..1 */
  tint: number; vTint: number; toTint: number
  /** Settled trail coolness 0..1 */
  cold: number; vCold: number; toCold: number
  /** Visible arc-length fraction of the settled trail (0..1) */
  reach: number
  /** Scheduled pulse launch time, or -1 */
  launchAt: number
  launchKind: EdgeKind
}

interface NodeSim {
  state: State
  next: State
  arriveAt: number
  hop: number
  burstX: number
  burstY: number
  burst: number // 0..1, >= 1 when finished
  burstRed: number
  burstAlpha: number
  dirX: number
  dirY: number
  bump: number
  vBump: number
}

function buildTrackPlate(curves: readonly Curve[], w: number, h: number, dpr: number, kawaii: boolean) {
  const plate = document.createElement("canvas")
  plate.width = Math.round(w * dpr)
  plate.height = Math.round(h * dpr)
  const c = plate.getContext("2d")!
  c.setTransform(dpr, 0, 0, dpr, 0, 0)
  curves.forEach((curve, i) => drawTrack(c, curve, i + 1, 0.28, kawaii))
  return plate
}

export function Incremental() {
  const [sel, setSel] = useState(1)
  const [mode, setMode] = useState<Mode>("body")
  const [wave, setWave] = useState(0)
  const narrow = useNarrowSim()
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const nodes = useRef<(SVGGElement | null)[]>([])
  const clock = useRef<ReturnType<typeof simClock> | null>(null)
  const seen = useRef(-1)
  const plates = useRef<{wide?: HTMLCanvasElement; narrow?: HTMLCanvasElement; dpr?: number; kawaii?: boolean}>({})
  const plan = useMemo(() => analyze(sel, mode), [sel, mode])

  const curves = narrow ? NARROW_CURVES : WIDE_CURVES
  const pos = narrow ? NARROW_POS : WIDE_POS
  const viewW = narrow ? 340 : 880
  const viewH = narrow ? 440 : 232
  const ch = narrow ? 9.1 : 9.6

  const sim = useRef({
    t: 0,
    curves: WIDE_CURVES as readonly Curve[],
    viewW: 880,
    viewH: 232,
    narrow: false,
    armed: false,
    visible: false,
    batch: new InkBatch(),
    pulses: [] as Pulse[],
    wires: EDGES.map<WireSim>(() => ({
      lit: 0, vLit: 0, toLit: 0,
      tint: 0, vTint: 0, toTint: 0,
      cold: 0.3, vCold: 0, toCold: 0.3,
      reach: 1, launchAt: -1, launchKind: "idle",
    })),
    nodes: LABELS.map<NodeSim>(() => ({
      state: "idle", next: "idle", arriveAt: -1, hop: 0,
      burstX: 0, burstY: 0, burst: 1, burstRed: 0, burstAlpha: 0,
      dirX: 1, dirY: 0, bump: 0, vBump: 0,
    })),
  })

  const paint = useCallback((now = performance.now()) => {
    const canvas = canvasRef.current
    if (!canvas) return
    const c = canvas.getContext("2d")
    if (!c) return
    const s = sim.current
    const kawaii = isKawaii()
    const d = reducedMotion() ? REST_DANCE : sampleDance(now)
    const dg = d.active ? d.gain : 0
    const scale = canvas.width / s.viewW
    c.setTransform(scale, 0, 0, scale, 0, 0)
    c.clearRect(0, 0, s.viewW, s.viewH)

    const dpr = scale
    if (plates.current.dpr !== dpr || plates.current.kawaii !== kawaii) plates.current = {dpr, kawaii}
    const key = s.narrow ? "narrow" : "wide"
    const plate = (plates.current[key] ??= buildTrackPlate(s.curves, s.viewW, s.viewH, dpr, kawaii))
    c.drawImage(plate, 0, 0, s.viewW, s.viewH)

    const wireScale = s.narrow ? 0.56 : 0.62
    const step = s.narrow ? 1.65 : 1.75

    // Settled grainy trails left along lit wires.
    for (let i = 0; i < s.wires.length; i++) {
      const w = s.wires[i]!
      if (w.lit <= 0.015 || w.reach <= 0.01) continue
      const curve = s.curves[i]!
      drawComet(s.batch, curve, {
        s0: 0,
        s1: curve.len * unit(w.reach),
        seed: 20 + i * 3,
        power: w.lit * 0.82 * (1 + d.kick * 0.42 * dg),
        rest: 1,
        headGain: 0.16 * w.reach,
        tint: w.tint,
        cold: w.cold,
        scale: wireScale * (0.78 + d.kick * 0.22 * dg),
        step,
        tailLen: curve.len * 1.6 + 60,
      })
      // Purely visual beat ripple riding lit wires (never touches real pulses or SFX).
      if (d.active && w.reach > 0.85 && w.lit > 0.18) {
        const [a] = EDGES[i]!
        const hop = s.nodes[a]?.hop ?? 0
        const cycle = d.intensity > 0.52 ? 1 : 2
        const u = (((d.beatPos - hop * 0.28) / cycle) % 1 + 1) % 1
        const trail = clamp(curve.len * 0.42, 34, 86)
        const ps = u * (curve.len + trail)
        const fade = smooth01(u * 6) * smooth01((1 - u) * 3.5) * d.amount
        if (fade > 0.02) {
          drawComet(s.batch, curve, {
            s0: 0, s1: Math.min(curve.len, ps), seed: 180 + i * 7,
            power: w.lit * (0.55 + 0.55 * dg) * fade, rest: 0,
            headGain: smooth01((curve.len - ps + 12) / 18),
            tint: w.tint, whiteHead: 20, cold: 0,
            scale: wireScale * (0.85 + 0.28 * dg), step, tailLen: trail, trail,
          })
        }
      }
      if (w.reach > 0.92) {
        drawArrow(c, curve, w.tint, w.lit * smooth01((w.reach - 0.92) / 0.08) * 0.68 * (1 + d.kick * 0.35 * dg), kawaii)
      }
    }

    // Active (and softly dissolving retargeted) comets riding the wires.
    for (let i = 0; i < s.pulses.length; i++) {
      const p = s.pulses[i]!
      const curve = s.curves[p.edge]!
      const trail = clamp(curve.len * 0.58, 54, 128)
      const headExit = smooth01((curve.len - p.s + 14) / 22)
      const tailFade = smooth01((curve.len + trail - p.s) / (trail * 0.75))
      const live = p.dying ? 1 : tailFade
      drawComet(s.batch, curve, {
        s0: 0,
        s1: Math.min(curve.len + 2, p.s),
        seed: 70 + p.edge * 11,
        power: p.power * live,
        rest: 0,
        headGain: headExit * (1 - p.die),
        tint: p.tint,
        whiteHead: p.tint > 0.1 ? 26 : 0,
        cold: 0,
        scale: wireScale * 1.05,
        step,
        tailLen: trail,
        trail,
        die: p.die,
        dissolveAll: true,
        stretch: p.dying ? -0.15 * p.die : 0.65 * Math.exp(-p.s / 28),
      })
    }

    // Subtle arrival halftone bursts and springy micro-nudge on reached words.
    for (let i = 0; i < s.nodes.length; i++) {
      const n = s.nodes[i]!
      if (n.burst > 0 && n.burst < 1) {
        drawBurst(s.batch, n.burstX, n.burstY, {
          progress: n.burst, radius: 13 * wireScale * 1.45, red: n.burstRed, alpha: n.burstAlpha, seed: 101 + i * 5, count: 10,
        })
      }
      const el = nodes.current[i]
      if (el) {
        if (el.dataset.state !== n.state) el.dataset.state = n.state
        let tx = n.dirX * n.bump
        let ty = n.dirY * n.bump
        let rot = 0
        if (d.active) {
          const hop = n.state === "edited" ? 0 : n.state === "idle" ? 2.5 : n.hop
          const amp = n.state === "edited" ? 1.15 : n.state === "recheck" || n.state === "rerun" ? 0.95 : n.state === "cached" ? 0.55 : n.state === "may" ? 0.65 : 0.28
          const wave = Math.sin(d.beatPos * Math.PI - hop * 0.62)
          ty -= Math.abs(wave) * (2.6 + 10.5 * dg) * amp
          if (n.state === "edited") ty -= d.kick * (2.2 + 6 * dg)
          rot = wave * (1.8 + 5.8 * dg) * amp
        }
        if (Math.abs(tx) > 0.04 || Math.abs(ty) > 0.04 || Math.abs(rot) > 0.05) {
          const pt = (s.narrow ? NARROW_POS : WIDE_POS)[i]!
          const cx = pt[2] ? pt[0] + (LABELS[i]!.length * (s.narrow ? 9.1 : 9.6)) * 0.5 : pt[0]
          const cy = pt[1]
          el.setAttribute("transform", `translate(${tx.toFixed(2)} ${ty.toFixed(2)}) rotate(${rot.toFixed(2)} ${cx.toFixed(1)} ${cy.toFixed(1)})`)
        } else if (el.hasAttribute("transform")) {
          el.removeAttribute("transform")
        }
      }
    }

    s.batch.flush(c, kawaii)
    if (kawaii) {
      const sample = {x: 0, y: 0, tx: 1, ty: 0}
      for (let i = 0; i < s.wires.length; i++) {
        const w = s.wires[i]!
        if (w.lit <= 0.25 || w.reach < 0.7) continue
        const curve = s.curves[i]!
        const u = d.active ? (((d.beatPos * 0.5 - i * 0.19) % 1) + 1) % 1 : 0.5
        sampleCurve(curve, curve.len * u, sample)
        const sz = (3.4 + (d.active ? d.kick * 3.2 * dg : 0)) * (w.tint > 0.5 ? 1.15 : 0.9)
        if (w.tint > 0.5) kawaiiHeart(c, sample.x, sample.y, sz * 0.85, KAWAII.pinkSoft, KAWAII.cocoa)
        else kawaiiSparkle(c, sample.x, sample.y, sz * 1.25, w.tint > 0.2 ? KAWAII.gold : KAWAII.mint)
      }
    }
  }, [])

  useEffect(() => {
    const svg = svgRef.current
    if (!svg) return
    clock.current = simClock(svg, (dt, now) => {
      const s = sim.current
      s.visible = true
      s.t += dt
      let busy = false

      for (let i = 0; i < s.wires.length; i++) {
        const w = s.wires[i]!
        const curve = s.curves[i]!
        if (w.launchAt >= 0 && s.t >= w.launchAt) {
          const kind = w.launchKind
          const [lit, tint, cold] = kindStyle(kind)
          const dur = wireDuration(curve)
          const over = Math.min(0.4, (s.t - w.launchAt) / dur)
          w.launchAt = -1
          w.toLit = lit
          w.toTint = tint
          w.toCold = cold
          if (w.lit < 0.36) {
            w.reach = over
            w.tint = tint
            w.cold = cold
          } else {
            w.reach = Math.max(w.reach, over)
          }
          s.pulses.push({
            edge: i,
            s: over * curve.len,
            dur,
            tint: kind === "recheck" || kind === "rerun" ? 0.96 : kind === "may" ? 0.36 : 0,
            power: kind === "recheck" || kind === "rerun" ? 1.05 : kind === "may" ? 0.8 : 0.72,
            die: 0,
            dying: false,
            tailReveal: true,
          })
          busy = true
        }

        const nLit = advance(w.lit, w.vLit, w.toLit, dt, w.toLit > w.lit ? 0.16 : 0.18)
        w.lit = Math.abs(nLit.x - w.toLit) < 0.003 && Math.abs(nLit.v) < 0.02 ? (w.vLit = 0, w.toLit) : (w.vLit = nLit.v, nLit.x)
        const nTint = advance(w.tint, w.vTint, w.toTint, dt, 0.18)
        w.tint = Math.abs(nTint.x - w.toTint) < 0.003 && Math.abs(nTint.v) < 0.02 ? (w.vTint = 0, w.toTint) : (w.vTint = nTint.v, nTint.x)
        const nCold = advance(w.cold, w.vCold, w.toCold, dt, 0.18)
        w.cold = Math.abs(nCold.x - w.toCold) < 0.003 && Math.abs(nCold.v) < 0.02 ? (w.vCold = 0, w.toCold) : (w.vCold = nCold.v, nCold.x)

        if (w.launchAt >= 0 || w.lit !== w.toLit || w.tint !== w.toTint || w.cold !== w.toCold) busy = true
      }

      for (let i = s.pulses.length - 1; i >= 0; i--) {
        const p = s.pulses[i]!
        const curve = s.curves[p.edge]!
        const trail = clamp(curve.len * 0.58, 54, 128)
        if (p.dying) {
          p.die = Math.min(1, p.die + dt / 0.14)
          p.s += (curve.len / p.dur) * dt * (1 - p.die) * 0.25
          if (p.die >= 1) s.pulses.splice(i, 1)
          else busy = true
        } else {
          p.s += (curve.len / p.dur) * dt
          if (p.tailReveal) {
            const w = s.wires[p.edge]!
            w.reach = Math.min(1, Math.max(w.reach, p.s / curve.len))
          }
          if (p.s >= curve.len + trail) s.pulses.splice(i, 1)
          else busy = true
        }
      }

      // Track highest-priority arrival in this frame so simultaneous hits don't double-tick.
      let bestTick: {kind: "cached" | "may" | "recheck" | "rerun"; pan: number; hop: number; prio: number} | null = null
      for (let i = 0; i < s.nodes.length; i++) {
        const n = s.nodes[i]!
        if (n.arriveAt >= 0 && s.t >= n.arriveAt) {
          n.arriveAt = -1
          n.state = n.next
          if (n.next !== "idle" && n.next !== "edited") {
            n.burst = 0.001
            n.burstRed = n.next === "recheck" || n.next === "rerun" ? 0.92 : n.next === "may" ? 0.35 : 0
            n.burstAlpha = n.next === "recheck" || n.next === "rerun" ? 0.82 : n.next === "may" ? 0.45 : 0.34
            n.vBump = n.next === "recheck" || n.next === "rerun" ? 56 : 30
            const prio = TICK_PRIORITY[n.next]
            if (!bestTick || prio > bestTick.prio) {
              bestTick = {kind: n.next, pan: ((n.burstX / s.viewW) * 2 - 1) * 0.34, hop: n.hop, prio}
            }
          }
          busy = true
        }
        if (n.burst > 0 && n.burst < 1) {
          n.burst = Math.min(1, n.burst + dt / 0.21)
          if (n.burst < 1) busy = true
        }
        if (Math.abs(n.bump) > 0.04 || Math.abs(n.vBump) > 0.5) {
          const nb = advance(n.bump, n.vBump, 0, dt, 0.2)
          n.bump = nb.x; n.vBump = nb.v
          busy = true
        } else {
          n.bump = 0; n.vBump = 0
        }
        if (n.arriveAt >= 0) busy = true
      }
      if (bestTick) {
        playStreamCue("tick", {tick: bestTick.kind, pan: bestTick.pan, pitch: 1 + bestTick.hop * 0.045}, s.armed, s.visible)
      }
      if (!busy) s.armed = false
      const d = reducedMotion() ? REST_DANCE : sampleDance(now)
      if (d.active) busy = true

      paint(now)
      return busy
    }, undefined, () => { sim.current.visible = false; sim.current.armed = false })
    const offDance = subscribeDance(() => clock.current?.wake())
    const offKawaii = subscribeKawaii(() => { paint(); clock.current?.wake() })
    return () => { offDance(); offKawaii(); clock.current?.dispose(); clock.current = null }
  }, [paint])

  useLayoutEffect(() => {
    const s = sim.current
    // A wave in flight follows the old wires, so a new layout shows the finished state.
    const moved = s.narrow !== narrow
    s.curves = curves
    s.viewW = viewW
    s.viewH = viewH
    s.narrow = narrow
    const canvas = canvasRef.current
    if (canvas) {
      const dpr = Math.min(3, Math.max(2, window.devicePixelRatio || 1))
      const cw = Math.round(viewW * dpr), chPx = Math.round(viewH * dpr)
      if (canvas.width !== cw) canvas.width = cw
      if (canvas.height !== chPx) canvas.height = chPx
    }

    const still = moved || seen.current < 0 || reducedMotion()
    const fired = wave !== seen.current
    seen.current = wave

    // Compute exact branching arrival times along the DAG from `sel`.
    const arrive = new Array<number>(LABELS.length).fill(Infinity)
    arrive[sel] = 0
    for (let pass = 0; pass < LABELS.length; pass++) {
      for (let i = 0; i < EDGES.length; i++) {
        const [a, b] = EDGES[i]!
        if (arrive[a]! < Infinity) {
          const hit = arrive[a]! + (a === sel ? 0 : NODE_PAUSE) + wireDuration(curves[i]!)
          if (hit < arrive[b]!) arrive[b] = hit
        }
      }
    }

    if (fired || still) {
      if (still) {
        s.pulses.length = 0
        plan.edges.forEach(({kind}, i) => {
          const w = s.wires[i]!
          const [lit, tint, cold] = kindStyle(kind)
          Object.assign(w, {lit, vLit: 0, toLit: lit, tint, vTint: 0, toTint: tint, cold, vCold: 0, toCold: cold, reach: 1, launchAt: -1, launchKind: kind})
        })
        s.armed = false
        plan.states.forEach((state, i) => {
          Object.assign(s.nodes[i]!, {state, next: state, arriveAt: -1, hop: plan.dist[i]!, burst: 1, bump: 0, vBump: 0})
        })
      } else {
        // Softly dissolve any currently flying pulses from the previous wave right where they are.
        for (const p of s.pulses) {
          p.dying = true
          p.tailReveal = false
        }
        plan.edges.forEach(({kind}, i) => {
          const w = s.wires[i]!
          const [a] = EDGES[i]!
          const on = kind !== "idle"
          if (on) {
            w.launchAt = s.t + arrive[a]! + (a === sel ? 0 : NODE_PAUSE)
            w.launchKind = kind
            // Gently fade any stale trail before the fresh comet unfurls across this wire.
            w.toLit = 0
          } else {
            w.launchAt = -1
            w.launchKind = "idle"
            w.toLit = 0
          }
        })
        plan.states.forEach((state, i) => {
          const n = s.nodes[i]!
          n.next = state
          if (state === "edited" || state === "idle") {
            n.state = state
            n.hop = plan.dist[i]!
            n.arriveAt = -1
          } else {
            let incoming = -1, bestHit = Infinity
            for (let e = 0; e < EDGES.length; e++) {
              const [a, b] = EDGES[e]!
              if (b === i && arrive[a]! < Infinity) {
                const hit = arrive[a]! + (a === sel ? 0 : NODE_PAUSE) + wireDuration(curves[e]!)
                if (hit < bestHit) { bestHit = hit; incoming = e }
              }
            }
            const c = incoming >= 0 ? curves[incoming]! : null
            n.hop = plan.dist[i]!
            n.burstX = c ? c.ex : pos[i]![0]
            n.burstY = c ? c.ey : pos[i]![1]
            n.dirX = c ? c.txs[c.count - 1]! : 1
            n.dirY = c ? c.tys[c.count - 1]! : 0
            // Recede quietly until the arriving comet lights this word into its new state.
            if (n.state === "edited" || n.state !== state) n.state = "idle"
            n.arriveAt = s.t + Math.max(0.015, arrive[i]! - 0.015)
          }
        })
      }
    }

    paint()
    if (!still) clock.current?.wake()
  }, [plan, wave, sel, narrow, curves, pos, viewW, viewH, paint])

  const arm = () => { if (!reducedMotion()) { unlockStreamSfx(); sim.current.armed = true } }
  const pick = (i: number) => { arm(); setSel(i); setWave(w => w + 1) }
  const onKey = (i: number, e: KeyboardEvent<SVGGElement>) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(i); return }
    const next = e.key === "Home" ? 0 : e.key === "End" ? FNS.length - 1 : NAV[narrow ? 1 : 0]![i]?.[e.key]
    if (next === undefined) return
    e.preventDefault(); e.stopPropagation(); pick(next); nodes.current[next]?.focus({preventScroll: true})
  }

  const stat = formatStat(sel, mode, plan.states)

  return (
    <section id="store" className="bs-band" aria-label="Incremental compilation">
      <div className="bs-rail">
        <h2>incremental compilation</h2>
        <Pages index={Number(mode === "sig")}>
          <p>when only the body changes, Blood reuses type checks for callers. affected tests rerun.</p>
          <p>when the signature changes, Blood rechecks direct callers. affected tests rerun.</p>
        </Pages>
      </div>
      <div className="bs-body bs-explain">
        <div className="bs-charts-head bs-charts-head-only">
          <Tabs items={TABS} value={mode} onChange={m => { arm(); setMode(m); setWave(w => w + 1) }} label="Edit kind"/>
        </div>
        <Try act="click a function to edit it.">an online order.</Try>
        <div className="ic-stat-box">
          <p className="bs-store-stat ic-stat" aria-live="polite"><BloodText text={stat}/></p>
          {ALL_STATS.map((text, i) => <p key={i} className="bs-store-stat ic-stat" aria-hidden="true">{text}</p>)}
        </div>
        <div className="ic-stage" data-narrow={narrow ? "" : undefined}>
          <canvas ref={canvasRef} className="ic-canvas" width={viewW * 2} height={viewH * 2} aria-hidden="true"/>
          <svg ref={svgRef} className="ic-svg" data-narrow={narrow ? "" : undefined} viewBox={`0 0 ${viewW} ${viewH}`} aria-label={stat}>
            <g role="group" aria-label="Functions">
              {LABELS.map((label, i) => {
                const [x, y, start] = pos[i]!, st = plan.states[i]!, isFn = i < FNS.length, w = label.length * ch
                const left = start ? x : x - w / 2, anchor = start ? "start" : "middle"
                const hw = Math.max(w + 28, narrow ? 108 : 84)
                const word = {x, y, textAnchor: anchor, dominantBaseline: "central"} as const
                const inner = <>
                  {isFn && <rect className="ic-hit" x={x - hw / 2} y={y - 24} width={hw} height={52}/>}
                  <rect className="ic-pill" x={left - 10} y={y - 11.5} width={w + 20} height={23} rx={11.5}/>
                  <rect className="ic-stamp" x={left - 7} y={y - 12.5} width={w + 14} height={25} rx={1.5}/>
                  <text className="ic-name" {...word}>{label}</text>
                  {(["may", "recheck", "rerun"] as const).map(kind =>
                    <text key={kind} className="ic-tag" data-tag={kind} x={x} y={y + 18.5} textAnchor={anchor} aria-hidden="true">{TAG[kind]}</text>)}
                </>
                const attach = (el: SVGGElement | null) => { nodes.current[i] = el }
                return isFn
                  ? <g key={label} ref={attach} className="ic-node" role="button" tabIndex={i === sel ? 0 : -1} aria-pressed={i === sel} aria-label={`${label}, ${ARIA_STATE[st]}`} onClick={() => pick(i)} onKeyDown={e => onKey(i, e)}>{inner}</g>
                  : <g key={label} ref={attach} className="ic-node ic-test">{inner}</g>
              })}
            </g>
          </svg>
        </div>
        <Edits index={sel} mode={mode}/>
      </div>
    </section>
  )
}
