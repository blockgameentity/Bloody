import {Children, type ReactNode, useEffect, useLayoutEffect, useRef, useState} from "react"
import {Try} from "./Try"
import {drawBurst, drawComet, drawHandoff, drawPlumb, drawShock, failStar, InkBatch, lineCurve, smooth01, winStar, type Curve} from "./Comet"
import {Tabs} from "./FeatureSections"
import {KAWAII, kawaiiHeart, kawaiiSparkle, unit} from "./Halftone"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"
import {reducedMotion, simClock, useNarrowSim, type SimClock} from "./inkSim"
import {CodeRow, Source, Syntax} from "./NeoBloodCode"
import {playStreamCue, unlockStreamSfx} from "./StreamSfx"
import {useTravel} from "./Travel"
import "./Concurrency.css"

type Mode = "all" | "race" | "race_ok" | "scope"
type Combinator = Exclude<Mode, "scope">
type Outcome = "ok" | "won" | "discarded" | "failed" | "cancelled"
type StatusWord = "queued" | "running" | "cleaning up" | "failed" | "cancelled" | "ok" | "discarded" | "first"
interface Arm { key: string; start: number; at: number; end: number; outcome: Outcome; trigger?: boolean }
interface Story {
  note: string; summary: string; result: string; err?: boolean
  cancelAt: number | null; exitAt: number; axisMax: number
  /** Target real-time playback duration from 0 to exitAt, in seconds. */
  duration: number
  arms: readonly Arm[]
  moments: readonly (readonly [number, string])[]
}

const MODES: [Mode, string][] = [["all", "all"], ["race", "race"], ["race_ok", "race_ok"], ["scope", "scope"]]
const COMBS: Combinator[] = ["all", "race", "race_ok"]
const STATUS_WORDS: readonly StatusWord[] = ["queued", "running", "cleaning up", "failed", "cancelled", "ok", "discarded", "first"]
const SERVERS = [
  ["east", ".East", "a"],
  ["eu", ".Eu", "b"],
  ["west", ".West", "c"],
  ["asia", ".Asia", "d"],
] as const

const arm = (key: string, at: number, end: number, outcome: Outcome, trigger?: boolean, start = 0): Arm =>
  ({key, start, at, end, outcome, trigger})

/** Fixed schedules verified in `Concurrency.blood` under `std.tasks.Tasks.Deterministic`. */
const STORIES: Record<Mode, Story> = {
  all: {
    note: "all four requests must succeed. eu fails, cancelling west and asia.",
    summary: "cancel at 20 ms · return at 26 ms.",
    result: "raises .Down(.Eu)", err: true, cancelAt: 20, exitAt: 26, axisMax: 48, duration: 0.86,
    arms: [
      arm("east", 12, 14, "discarded"),
      arm("eu", 16, 20, "failed", true),
      arm("west", 20, 24, "cancelled"),
      arm("asia", 20, 26, "cancelled"),
    ],
    moments: [[0, "0 ms · all four start"], [16, "16 ms · eu fails, cleaning up"], [20, "20 ms · west and asia cancelled"]],
  },
  race: {
    note: "race takes the first result, including errors. east finishes first.",
    summary: "cancel at 14 ms · return at 20 ms.",
    result: "returns .East", cancelAt: 14, exitAt: 20, axisMax: 48, duration: 0.8,
    arms: [
      arm("east", 12, 14, "won", true),
      arm("eu", 14, 18, "cancelled"),
      arm("west", 14, 18, "cancelled"),
      arm("asia", 14, 20, "cancelled"),
    ],
    moments: [[0, "0 ms · all four start"], [14, "14 ms · east wins, others cancelled"]],
  },
  race_ok: {
    note: "race_ok takes the first success. east fails, then eu succeeds.",
    summary: "cancel at 28 ms · return at 34 ms.",
    result: "returns .Eu", cancelAt: 28, exitAt: 34, axisMax: 48, duration: 0.94,
    arms: [
      arm("east", 10, 12, "failed"),
      arm("eu", 24, 28, "won", true),
      arm("west", 28, 32, "cancelled"),
      arm("asia", 28, 34, "cancelled"),
    ],
    moments: [[0, "0 ms · all four start"], [10, "10 ms · east fails, still waiting"], [28, "28 ms · eu wins, others cancelled"]],
  },
  scope: {
    note: "up to two requests run at once. all four succeed.",
    summary: "return at 56 ms.",
    result: "returns all four", cancelAt: null, exitAt: 56, axisMax: 60, duration: 0.98,
    arms: [
      arm("east", 48, 50, "ok"),
      arm("eu", 10, 14, "ok"),
      arm("west", 28, 32, "ok", false, 14),
      arm("asia", 50, 56, "ok", false, 32),
    ],
    moments: [[0, "0 ms · two start, two queued"], [14, "14 ms · eu finishes, west starts"], [32, "32 ms · west finishes, asia starts"]],
  },
}

// Gentle pace breath near cancellation, normalized so 0..exitAt matches `duration`.
const paceFactor = (s: Story, t: number) =>
  s.cancelAt === null ? 1 : Math.max(0.84, 1 - 0.16 * Math.exp(-Math.pow((t - (s.cancelAt + 1)) / 2.8, 2)))

const paceGain = (s: Story) => {
  if (s.cancelAt === null) return 1
  let sum = 0
  for (let i = 0; i < 64; i++) sum += 1 / paceFactor(s, ((i + 0.5) / 64) * s.exitAt)
  return sum / 64
}
const PACE_GAIN: Record<Mode, number> = {
  all: paceGain(STORIES.all),
  race: paceGain(STORIES.race),
  race_ok: paceGain(STORIES.race_ok),
  scope: paceGain(STORIES.scope),
}

const playSpeed = (mode: Mode) => (STORIES[mode].exitAt / STORIES[mode].duration) * PACE_GAIN[mode]

// Exact analytical damped harmonic oscillator toward 0 (frame-rate independent).
function bounce(x: number, v: number, dt: number, w: number, zeta: number): [number, number] {
  if (dt <= 0) return [x, v]
  const decay = Math.exp(-zeta * w * dt)
  if (zeta < 1) {
    const wd = w * Math.sqrt(1 - zeta * zeta)
    const c = Math.cos(wd * dt), s = Math.sin(wd * dt)
    const b = (v + zeta * w * x) / wd
    return [decay * (x * c + b * s), decay * ((b * wd - zeta * w * x) * c - (x * wd + zeta * w * b) * s)]
  }
  const k = v + w * x
  return [decay * (x + k * dt), decay * (v - w * k * dt)]
}

function statusAt(a: Arm, closed: boolean, t: number, struck: boolean): [StatusWord, string] {
  if (t < a.start) return ["queued", ""]
  if (a.outcome === "cancelled") {
    if (t >= a.end - 0.001) return ["cancelled", "cancel"]
    if (struck) return ["cleaning up", "cancel"]
    return ["running", ""]
  }
  if (t < a.at) return ["running", ""]
  if (a.outcome === "failed") return ["failed", "warn"]
  if (t < a.end) return ["cleaning up", ""]
  if (a.outcome === "won") return ["first", "win"]
  if (a.outcome === "discarded") return closed ? ["discarded", ""] : ["ok", "ok"]
  return ["ok", "ok"]
}

function captionAt(story: Story, now: number, done: boolean): string {
  if (done) return story.summary
  let caption = story.summary
  for (const [mt, text] of story.moments) if (mt <= now + 0.001) caption = text
  return caption
}

// Strict out-then-in spring swap: outgoing vanishes before incoming enters, so
// text is never doubled, clipped, or sliced mid-transition, even across rapid clicks.
function SwapPane({active, children}: {active: boolean; children: ReactNode}) {
  const ref = useRef<HTMLSpanElement>(null)
  useTravel(Number(active), raw => {
    const el = ref.current
    if (!el) return
    const a = unit(raw)
    const reduced = reducedMotion()
    const vis = reduced ? a : unit((a - 0.54) / 0.46)
    el.style.opacity = vis.toFixed(3)
    el.style.visibility = vis > 0.002 ? "" : "hidden"
    el.style.transform = reduced || vis >= 0.999 ? "" : `translate3d(0,${((1 - vis) * 3.5).toFixed(2)}px,0)`
  }, false, active ? 0.24 : 0.17, true)
  return <span ref={ref} className="race-swap-pane" aria-hidden={!active} inert={!active}>{children}</span>
}

function Swap({index, inline, className = "", children}: {index: number; inline?: boolean; className?: string; children: ReactNode}) {
  return <span className={`race-swap${inline ? " race-swap-inline" : ""}${className ? ` ${className}` : ""}`}>
    {Children.map(children, (node, i) => <SwapPane active={i === index}>{node}</SwapPane>)}
  </span>
}

function RunCode({mode, comb, litIndex, closed}: {mode: Mode; comb: Combinator; litIndex: number; closed: boolean}) {
  const story = STORIES[comb]
  const combIdx = COMBS.indexOf(comb)
  const combNote = mode === comb && closed
  const scopeNote = mode === "scope" && closed
  return <Source>
    <Swap index={Number(mode === "scope")} className="race-code-pages">
      <div className="source-lines">
        <CodeRow>
          <Syntax code="let "/>
          <Swap index={combIdx} inline className="race-head-swap">
            <Syntax code="(a, b, c, d) = all {"/>
            <Syntax code="hit = race {"/>
            <Syntax code="hit = race_ok {"/>
          </Swap>
        </CodeRow>
        {SERVERS.map(([key, variant], i) =>
          <CodeRow key={key}>
            {"    "}<span className="source-args" data-lit={(mode === comb && litIndex === i) || undefined}><Syntax code={`fetch(${variant})?,`}/></span>
          </CodeRow>
        )}
        <CodeRow>
          <Syntax code="}"/>
          <i className="source-note race-res" data-tone={story.err ? "warn" : "fact"} data-on={combNote || undefined} aria-hidden={!combNote}>
            <Swap index={combIdx} inline>
              {COMBS.map(c => <span key={c}>{STORIES[c].result}</span>)}
            </Swap>
          </i>
        </CodeRow>
      </div>
      <div className="source-lines">
        <CodeRow><Syntax code="scope("/><mark>max_concurrency = 2</mark><Syntax code=") {"/></CodeRow>
        {SERVERS.map(([key, variant, binder]) =>
          <CodeRow key={key}><Syntax code={`    let ${binder} = fork { fetch(${variant})? }`}/></CodeRow>
        )}
        <CodeRow><Syntax code="    (a.join(), b.join(), c.join(), d.join())"/></CodeRow>
        <CodeRow>
          <Syntax code="}"/>
          <i className="source-note race-res" data-tone="fact" data-on={scopeNote || undefined} aria-hidden={!scopeNote}>{STORIES.scope.result}</i>
        </CodeRow>
      </div>
    </Swap>
  </Source>
}

interface Lane { x0: number; x1: number; y: readonly number[]; w: number; h: number; narrow: boolean; ruleTop: number; waveSpeed: number; plumbSpeed: number; curves: readonly Curve[] }
const makeLane = (x0: number, x1: number, y: readonly number[], w: number, h: number, narrow: boolean, ruleTop: number): Lane =>
  ({x0, x1, y, w, h, narrow, ruleTop, waveSpeed: narrow ? 1950 : 1450, plumbSpeed: narrow ? 1650 : 1180, curves: y.map(rowY => lineCurve(0, rowY, w, rowY))})
const lanePx = (lane: Lane, axisMax: number, ms: number) => lane.x0 + ((lane.x1 - lane.x0) * ms) / axisMax
const WIDE_LANE = makeLane(84, 720, [46, 98, 150, 202], 880, 236, false, 24)
const SMALL_LANE = makeLane(4, 330, [52, 124, 196, 268], 360, 300, true, 38)

const ALL_CAPTIONS: readonly string[] = Array.from(new Set(
  MODES.flatMap(([m]) => [...STORIES[m].moments.map(([, text]) => text), STORIES[m].summary]),
))

// Slot handoffs for scope: when a queued arm begins the moment a prior arm finishes.
interface Handoff { from: number; to: number; at: number }
const HANDOFFS: Record<Mode, readonly Handoff[]> = {
  all: [], race: [], race_ok: [],
  scope: [{from: 1, to: 2, at: 14}, {from: 2, to: 3, at: 32}],
}

// Flat scalar pose, computed from the clock each frame.
const ARM_STRIDE = 11 // s0, s1, power, rest, headGain, turnX, turnAmt, cold, die, win, fail
const HEAD_STRIDE = 5 // cancelX, cancelWake, exitX, exitAlpha, handoffAlpha
const POSE_LEN = HEAD_STRIDE + 4 * ARM_STRIDE

const CANCEL_WAKE_MAX = 0.6
const PLUMB_ALPHA_MAX = 0.48
const DIE_WALL_S = 0.22
const FADE_S = 0.2

const triggerRow = (story: Story) => {
  for (let i = 0; i < 4; i++) if (story.arms[i]!.trigger) return i
  return 0
}
const lastEndRow = (story: Story) => {
  let best = 3
  for (let i = 0; i < 4; i++) if (story.arms[i]!.end >= story.arms[best]!.end) best = i
  return best
}

interface UiSnap {
  statuses: [StatusWord, string][]
  caption: string
  litIndex: number
  done: boolean
}

function snapAt(mode: Mode, t: number, struck: readonly boolean[]): UiSnap {
  const story = STORIES[mode]
  const now = Math.min(t, story.exitAt)
  const done = now >= story.exitAt - 0.001
  let litIndex = -1
  const statuses = story.arms.map((a, i) => {
    if (a.trigger && now >= a.at - 0.001) litIndex = i
    return statusAt(a, done, now, !!struck[i])
  })
  return {statuses, caption: captionAt(story, now, done), litIndex, done}
}

const sameSnap = (a: UiSnap, b: UiSnap) =>
  a.done === b.done && a.litIndex === b.litIndex && a.caption === b.caption &&
  a.statuses.every((s, i) => s[0] === b.statuses[i]![0] && s[1] === b.statuses[i]![1])

interface Sim {
  mode: Mode
  lane: Lane
  t: number
  elapsed: number
  playing: boolean
  armed: boolean
  visible: boolean
  // Event timestamps in wall seconds (-1 until triggered).
  cancelAtWall: number
  returnAtWall: number
  launched: boolean
  armStarted: boolean[]
  armFailed: boolean[]
  armWon: boolean[]
  armDone: boolean[]
  shockHit: boolean[]
  armDieAt: Float64Array
  armFailAt: Float64Array
  armWinAt: Float64Array
  armEndAt: Float64Array
  hitBurst: Float64Array
  failBurst: Float64Array
  handoffAt: Float64Array
  // Underdamped secondary-motion springs (tip offset px, head stretch, star scale).
  off: Float64Array; vOff: Float64Array
  stretch: Float64Array; vStretch: Float64Array
  star: Float64Array; vStar: Float64Array
  target: Float64Array
  // The last run, as it looked when the reader picked another mode. It fades in place.
  past: HTMLCanvasElement | null
  fade: number
  pastCancel: number; pastReturn: number
  batch: InkBatch
}

function makeSim(lane: Lane): Sim {
  return {
    mode: "race_ok", lane, t: STORIES.race_ok.exitAt, elapsed: 10,
    playing: false, armed: false, visible: false,
    cancelAtWall: 0, returnAtWall: 0, launched: true,
    armStarted: [true, true, true, true],
    armFailed: [true, false, false, false],
    armWon: [false, true, false, false],
    armDone: [true, true, true, true],
    shockHit: [true, true, true, true],
    armDieAt: new Float64Array(4),
    armFailAt: new Float64Array(4),
    armWinAt: new Float64Array(4),
    armEndAt: new Float64Array(4),
    hitBurst: new Float64Array(4).fill(1),
    failBurst: new Float64Array(4).fill(1),
    handoffAt: new Float64Array(2).fill(-1),
    off: new Float64Array(4), vOff: new Float64Array(4),
    stretch: new Float64Array(4), vStretch: new Float64Array(4),
    star: new Float64Array([1, 1, 0, 0]), vStar: new Float64Array(4),
    target: new Float64Array(POSE_LEN),
    past: null, fade: 0, pastCancel: 0, pastReturn: 0,
    batch: new InkBatch(),
  }
}

function setSettled(s: Sim, mode: Mode) {
  const story = STORIES[mode]
  s.mode = mode
  s.t = story.exitAt
  s.elapsed = 10
  s.playing = false
  s.fade = 0
  s.armed = false
  s.off.fill(0); s.vOff.fill(0)
  s.stretch.fill(0); s.vStretch.fill(0)
  s.star.fill(0); s.vStar.fill(0)
  s.hitBurst.fill(1); s.failBurst.fill(1)
  s.cancelAtWall = story.cancelAt !== null ? 0 : -1
  s.returnAtWall = 0
  s.launched = true
  for (let i = 0; i < 4; i++) {
    const a = story.arms[i]!
    s.armStarted[i] = true
    s.armFailed[i] = a.outcome === "failed"
    s.armWon[i] = a.outcome === "won"
    s.armDone[i] = true
    s.shockHit[i] = story.cancelAt !== null
    s.armDieAt[i] = a.outcome === "cancelled" || a.outcome === "failed" ? 0 : -1
    s.armFailAt[i] = a.outcome === "failed" ? 0 : -1
    s.armWinAt[i] = a.outcome === "won" ? 0 : -1
    s.armEndAt[i] = 0
    if (a.outcome === "won" || a.outcome === "failed") s.star[i] = 1
  }
  s.handoffAt.fill(-1)
  HANDOFFS[mode].forEach((_, i) => { s.handoffAt[i] = 0 })
}

function computeTarget(s: Sim) {
  const story = STORIES[s.mode]
  const L = s.lane
  const out = s.target
  const now = Math.min(s.t, story.exitAt)
  const closed = now >= story.exitAt - 0.001
  const px = (ms: number) => lanePx(L, story.axisMax, ms)

  out[0] = story.cancelAt !== null ? px(story.cancelAt) : px(story.exitAt)
  if (story.cancelAt !== null && s.cancelAtWall >= 0) {
    const age = s.elapsed - s.cancelAtWall
    out[1] = CANCEL_WAKE_MAX * smooth01(age / 0.26)
  } else {
    out[1] = 0
  }

  out[2] = px(story.exitAt)
  if (s.returnAtWall >= 0) {
    const age = s.elapsed - s.returnAtWall
    out[3] = PLUMB_ALPHA_MAX * smooth01(age / 0.24)
  } else {
    out[3] = 0
  }

  out[4] = HANDOFFS[s.mode].length ? 1 : 0

  for (let i = 0; i < 4; i++) {
    const a = story.arms[i]!
    const o = HEAD_STRIDE + i * ARM_STRIDE
    const xStart = px(a.start)
    const xEnd = px(Math.min(now, a.end))
    const active = now > a.start + 0.001
    const restAge = s.armEndAt[i]! >= 0 ? s.elapsed - s.armEndAt[i]! : 0
    const rest = smooth01(restAge / 0.2)

    let power = active ? 1 - 0.14 * rest : 0
    let headGain = active ? 1 - 0.16 * rest : 0
    let turnX = (active ? xEnd : xStart) + 40
    let turnAmt = 0
    let cold = 0
    let die = 0
    let win = 0
    let fail = 0

    if (active) {
      if (a.outcome === "cancelled") {
        turnX = px(a.at)
        const da = s.armDieAt[i]!
        if (da >= 0) {
          const age = s.elapsed - da
          die = unit(age / DIE_WALL_S)
          turnAmt = smooth01(age / 0.06)
          headGain *= Math.pow(1 - smooth01(die / 0.36), 1.6)
          cold = smooth01(age / 0.2) * 0.9
          power = 1 - 0.12 * die
        }
      } else if (a.outcome === "failed") {
        turnX = px(a.at) - 4
        const fa = s.armFailAt[i]!
        if (fa >= 0) {
          const age = s.elapsed - fa
          fail = smooth01(age / 0.06)
          turnAmt = smooth01(age / 0.05)
          headGain *= 1 - 0.92 * fail
          cold = smooth01(age / 0.2) * 0.88
          die = smooth01(age / 0.22) * 0.48
          power = 1 - 0.18 * rest
        }
      } else if (a.outcome === "won") {
        const wa = s.armWinAt[i]!
        if (wa >= 0) {
          win = smooth01((s.elapsed - wa) / 0.115)
          headGain = 0.72 + 0.28 * (1 - win)
        }
        power = 1 - 0.06 * rest
      } else if (a.outcome === "discarded") {
        const coolAge = s.shockHit[i] && s.cancelAtWall >= 0 ? s.elapsed - s.cancelAtWall : closed && s.returnAtWall >= 0 ? s.elapsed - s.returnAtWall : -1
        cold = coolAge >= 0 ? smooth01(coolAge / 0.22) * 0.72 : rest * 0.18
        headGain = 1 - 0.34 * rest - 0.24 * cold
        power = 1 - 0.24 * rest - 0.12 * cold
      } else {
        headGain = 1 - 0.24 * rest
        power = 1 - 0.1 * rest
      }
    }

    out[o] = xStart
    out[o + 1] = active ? xEnd : xStart
    out[o + 2] = power
    out[o + 3] = rest
    out[o + 4] = headGain
    out[o + 5] = turnX
    out[o + 6] = turnAmt
    out[o + 7] = cold
    out[o + 8] = die
    out[o + 9] = win
    out[o + 10] = fail
  }
}

export function Concurrency() {
  const [mode, setMode] = useState<Mode>("race_ok")
  const [comb, setComb] = useState<Combinator>("race_ok")
  const [ui, setUi] = useState<UiSnap>(() => snapAt("race_ok", STORIES.race_ok.exitAt, [true, true, true, true]))
  const narrow = useNarrowSim()
  const L = narrow ? SMALL_LANE : WIDE_LANE

  const sectionRef = useRef<HTMLElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const cancelTextRef = useRef<SVGTextElement>(null)
  const returnTextRef = useRef<SVGTextElement>(null)
  const clockRef = useRef<SimClock | null>(null)
  const lastWinEndRef = useRef<number[]>([14, 28, 0, 0])
  const uiRef = useRef(ui)
  uiRef.current = ui
  const simRef = useRef<Sim | null>(null)
  if (!simRef.current) {
    simRef.current = makeSim(L)
    setSettled(simRef.current, "race_ok")
  }

  STORIES[mode].arms.forEach((a, i) => { if (a.outcome === "won") lastWinEndRef.current[i] = a.end })

  const syncUi = (s: Sim) => {
    const next = snapAt(s.mode, s.t, s.shockHit)
    if (!sameSnap(uiRef.current, next)) {
      uiRef.current = next
      setUi(next)
    }
  }

  const renderCanvas = (now = performance.now()) => {
    const canvas = canvasRef.current
    const s = simRef.current
    if (!canvas || !s) return
    const c = canvas.getContext("2d")
    if (!c) return
    const lane = s.lane
    const scale = canvas.width / lane.w
    c.setTransform(scale, 0, 0, scale, 0, 0)
    c.clearRect(0, 0, lane.w, lane.h)

    const p = s.target
    const story = STORIES[s.mode]
    const px = (ms: number) => lanePx(lane, story.axisMax, ms)
    const {waveSpeed, plumbSpeed} = lane

    // Cancel travelling shockwave & quiet stippled wake (never flashes full-height).
    const cancelX = p[0]!
    const cancelWake = unit(p[1]!)
    const trigY = lane.y[triggerRow(story)]!
    const cOrigin = trigY
    let cReach = 0, cWave = 0
    if (s.cancelAtWall >= 0) {
      const age = s.elapsed - s.cancelAtWall
      cReach = Math.max(0, age * waveSpeed)
      // Smooth bell rise and gentle decay; vanishes naturally with no hard cutoff.
      cWave = smooth01(age / 0.07) * Math.exp(-age / 0.16)
    }
    if (cancelWake > 0.008 || cWave > 0.008) {
      drawShock(s.batch, cancelX, lane.ruleTop, lane.h - 10, {
        originY: cOrigin, reach: cReach, waveAlpha: cWave, wakeAlpha: cancelWake, seed: 3,
      })
    }

    // Return landing plumb line rising smoothly from the final closing stream.
    const exitX = p[2]!
    const exitAlpha = unit(p[3]!)
    const endY = lane.y[lastEndRow(story)]!
    const eOrigin = endY
    let eReach = 0, eCushion = 0
    if (s.returnAtWall >= 0) {
      const age = s.elapsed - s.returnAtWall
      eReach = Math.max(0, age * plumbSpeed)
      eCushion = smooth01(age / 0.065) * Math.exp(-age / 0.14)
    }
    if (exitAlpha > 0.008 || eCushion > 0.008) {
      drawPlumb(s.batch, exitX, lane.ruleTop, lane.h - 10, {
        originY: eOrigin, reach: eReach, alpha: exitAlpha, cushion: eCushion, seed: 11,
      })
    }

    // Scope vertical halftone baton handoffs (eu -> west at 14 ms, west -> asia at 32 ms).
    const handoffA = unit(p[4]!)
    const cometScale = lane.narrow ? 0.88 : 1
    if (handoffA > 0.01) {
      const spx = (ms: number) => lanePx(lane, STORIES.scope.axisMax, ms)
      HANDOFFS.scope.forEach((h, i) => {
        const at = s.handoffAt[i]!
        const prog = at >= 0 ? smooth01((s.elapsed - at) / 0.055) : 0
        const set = at >= 0 ? smooth01((s.elapsed - at) / 0.22) : 0
        if (prog > 0.005) {
          const hx = spx(h.at)
          drawHandoff(s.batch, hx, lane.y[h.from]!, lane.y[h.to]!, {progress: prog, settle: set, alpha: handoffA, seed: 17 + i * 9})
          if (set > 0.04 && set < 0.92) {
            drawBurst(s.batch, hx, lane.y[h.to]!, {
              progress: (set - 0.04) / 0.88, radius: 10 * cometScale, red: 0, alpha: 0.56, seed: 61 + i * 11, count: 8,
            })
          }
        }
      })
    }

    const kawaii = isKawaii()
    const d = reducedMotion() ? REST_DANCE : sampleDance(now)
    const dg = d.active ? d.gain : 0
    if (kawaii) {
      c.save()
      c.lineCap = "round"
      for (let i = 0; i < 4; i++) {
        const ly = lane.y[i]!
        c.strokeStyle = "rgba(205,184,255,0.16)"
        c.lineWidth = lane.narrow ? 4.5 : 5.5
        c.beginPath(); c.moveTo(lane.x0, ly); c.lineTo(lane.x1, ly); c.stroke()
        c.strokeStyle = "rgba(255,196,213,0.22)"
        c.lineWidth = 1.2; c.setLineDash([2, 6])
        c.beginPath(); c.moveTo(lane.x0, ly); c.lineTo(lane.x1, ly); c.stroke()
        c.setLineDash([])
      }
      c.restore()
    }
    const laneDy = [0, 0, 0, 0]
    const laneS1 = [0, 0, 0, 0]
    const step = lane.narrow ? 1.7 : 1.9
    const tailLen = lane.narrow ? 120 : 175
    for (let i = 0; i < 4; i++) {
      const o = HEAD_STRIDE + i * ARM_STRIDE
      const s0 = p[o]!
      const die = p[o + 8]!
      const headPulse = d.active
        ? (d.kick * (8 + 30 * dg) * (0.45 + 0.55 * Math.sin(d.beatPos * Math.PI + i * 1.45)) + d.snare * (i % 2 ? 16 : 6) * dg) * (1 - die * 0.85)
        : 0
      const dy = d.active
        ? Math.sin(d.beatPos * Math.PI + i * 0.95) * (3.2 + 12 * dg) - d.kick * (2.4 + 7 * dg) * (i % 2 === 0 ? 1 : -0.55)
        : 0
      laneDy[i] = dy
      const maxS1 = lane.w - (lane.narrow ? 14 : 18)
      const s1 = Math.min(maxS1, Math.max(s0, p[o + 1]! + s.off[i]! + headPulse))
      laneS1[i] = s1
      const power = p[o + 2]! * (1 + d.kick * 0.25 * dg)
      const rest = p[o + 3]! * (1 - 0.35 * dg)
      const headGain = p[o + 4]! * (1 + d.kick * 0.3 * dg)
      const turnX = p[o + 5]!
      const turnAmt = p[o + 6]!
      const cold = p[o + 7]!

      if (power > 0.01 && s1 > s0 + 0.3) {
        drawComet(s.batch, lane.curves[i]!, {
          s0, s1, seed: i + 1, power, rest, headGain,
          turn: turnAmt > 0.01 ? turnX : Infinity,
          turnSoft: 17 * cometScale,
          turnAmt, cold, die, step, scale: cometScale * (1 + d.kick * 0.22 * dg), tailLen,
          stretch: s.stretch[i]! + d.kick * 0.32 * dg,
          dy,
        })
      }

      const hb = s.hitBurst[i]!
      if (hb > 0 && hb < 1) {
        drawBurst(s.batch, cancelX, lane.y[i]!, {
          progress: hb, radius: 11 * cometScale, red: 0.96, alpha: 0.68, seed: 23 + i * 13, count: 10,
        })
      }
      const fb = s.failBurst[i]!
      if (fb > 0 && fb < 1) {
        drawBurst(s.batch, px(story.arms[i]!.at), lane.y[i]!, {
          progress: fb, radius: 14 * cometScale, red: 1, alpha: 0.8, seed: 41 + i * 7, count: 12,
        })
      }
    }

    const kCols = [KAWAII.pinkSoft, KAWAII.gold, KAWAII.mint, KAWAII.sky] as const
    if (kawaii) {
      c.save()
      c.lineCap = "round"
      for (let i = 0; i < 4; i++) {
        const o = HEAD_STRIDE + i * ARM_STRIDE
        const s0 = p[o]!, s1 = laneS1[i]!, power = p[o + 2]!, die = p[o + 8]!
        if (power <= 0.04 || s1 <= s0 + 2) continue
        const ly = lane.y[i]! + laneDy[i]!
        c.globalAlpha = power * (1 - die * 0.65) * 0.42
        c.strokeStyle = kCols[i]!
        c.lineWidth = (lane.narrow ? 4.2 : 5.2) * (1 + d.kick * 0.25 * dg)
        c.beginPath(); c.moveTo(s0, ly); c.lineTo(s1, ly); c.stroke()
      }
      c.restore()
    }
    s.batch.flush(c, kawaii)
    const wImg = winStar(kawaii), fImg = failStar(kawaii)
    for (let i = 0; i < 4; i++) {
      const o = HEAD_STRIDE + i * ARM_STRIDE
      const s0 = p[o]!
      const s1 = laneS1[i]!
      const power = p[o + 2]!
      const die = p[o + 8]!
      const win = unit(p[o + 9]!)
      const fail = unit(p[o + 10]!)
      const y = lane.y[i]! + laneDy[i]!
      const st = Math.max(0, s.star[i]!) * (1 + (d.active ? (d.kick * (0.18 + 0.5 * dg) + d.snare * 0.2 * dg) : 0))
      const spin = d.active ? Math.sin(d.beatPos * Math.PI * 0.5 + i) * (0.18 + 0.75 * dg) : 0
      if (kawaii && power > 0.08 && s1 > s0 + 6 && win < 0.3 && fail < 0.3 && die < 0.65) {
        // Cute pastel candy sparkle bead riding non-star comet tips.
        c.globalAlpha = power * (1 - die * 0.75) * 0.92
        kawaiiSparkle(c, s1, y, 6.2 * cometScale * (1 + d.kick * 0.4 * dg), kCols[i]!, spin)
        if (s1 - s0 > 60) {
          kawaiiHeart(c, s0 + (s1 - s0) * 0.5, y - 5 * cometScale, 3.2 * cometScale, kCols[i]!, KAWAII.cocoa, 0.2)
        }
      }
      if (kawaii && d.active && d.intensity > 0.32 && power > 0.1 && s1 > s0 + 18) {
        const trailX = s0 + (s1 - s0) * ((d.phase + i * 0.25) % 1)
        c.globalAlpha = power * d.amount * 0.78
        if (i % 2 === 0) kawaiiHeart(c, trailX, y - 7 - d.bounce * 5 * dg, 3.4 * cometScale, KAWAII.pinkSoft)
        else kawaiiSparkle(c, trailX, y + 6 + d.bounce * 4 * dg, 4.4 * cometScale, KAWAII.gold)
      }
      if (win > 0.01 && st > 0.01) {
        const r = 24 * cometScale * st
        c.save(); c.globalAlpha = win; c.translate(s1, y); if (spin) c.rotate(spin)
        c.drawImage(wImg, -r, -r, 2 * r, 2 * r)
        c.restore()
      }
      if (fail > 0.01 && st > 0.01) {
        const a = story.arms[i]!
        const fx = a.outcome === "failed" ? px(a.at) + s.off[i]! * 0.45 : s1
        const r = 16.5 * cometScale * st
        c.save(); c.globalAlpha = fail; c.translate(fx, y); if (spin) c.rotate(-spin)
        c.drawImage(fImg, -r, -r, 2 * r, 2 * r)
        c.restore()
      }
    }
    if (s.past && s.fade > 0) {
      c.globalAlpha = smooth01(s.fade)
      c.drawImage(s.past, 0, 0, lane.w, lane.h)
    }
    c.globalAlpha = 1

    if (!lane.narrow) {
      if (cancelTextRef.current) {
        if (s.cancelAtWall < 0) cancelTextRef.current.setAttribute("opacity", (s.pastCancel * smooth01(s.fade)).toFixed(3))
        else {
          const topDist = Math.max(0, cOrigin - lane.ruleTop)
          const show = smooth01((cReach - topDist + 26) / 48)
          cancelTextRef.current.setAttribute("x", (cancelX - 10).toFixed(1))
          cancelTextRef.current.setAttribute("y", (16 - (1 - show) * 2.5).toFixed(1))
          cancelTextRef.current.setAttribute("opacity", (unit(cancelWake / CANCEL_WAKE_MAX) * show * 0.88).toFixed(3))
        }
      }
      if (returnTextRef.current) {
        if (s.returnAtWall < 0) returnTextRef.current.setAttribute("opacity", (s.pastReturn * smooth01(s.fade)).toFixed(3))
        else {
          const topDist = Math.max(0, eOrigin - lane.ruleTop)
          const show = smooth01((eReach - topDist + 48) / 76)
          returnTextRef.current.setAttribute("x", (exitX + 10).toFixed(1))
          returnTextRef.current.setAttribute("y", (16 - (1 - show) * 3).toFixed(1))
          returnTextRef.current.setAttribute("opacity", (unit(exitAlpha / PLUMB_ALPHA_MAX) * show * 0.8).toFixed(3))
        }
      }
    }
  }

  useLayoutEffect(() => {
    const s = simRef.current!
    s.lane = L
    const canvas = canvasRef.current
    if (canvas) {
      const dpr = Math.min(3, Math.max(2, window.devicePixelRatio || 1))
      const cw = Math.round(L.w * dpr), ch = Math.round(L.h * dpr)
      if (canvas.width !== cw) canvas.width = cw
      if (canvas.height !== ch) canvas.height = ch
    }
    setSettled(s, s.mode)
    computeTarget(s)
    renderCanvas()
    syncUi(s)
  }, [L])

  useEffect(() => {
    const stage = sectionRef.current
    if (!stage) return
    const s = simRef.current!
    clockRef.current = simClock(stage, (dt, now) => {
      s.visible = true
      if (reducedMotion() && (s.playing || s.fade)) setSettled(s, s.mode)
      const story = STORIES[s.mode]
      const lane = s.lane
      const px = (ms: number) => lanePx(lane, story.axisMax, ms)
      const panAt = (x: number) => ((x / lane.w) * 2 - 1) * 0.34
      const {waveSpeed, plumbSpeed} = lane
      let busy = false

      if (dt > 0) {
        s.elapsed += dt
        s.fade = Math.max(0, s.fade - dt / FADE_S)
        if (s.fade) busy = true
        else s.past = null
        if (s.playing) {
          s.t = Math.min(story.exitAt, s.t + dt * playSpeed(s.mode) * paceFactor(story, s.t))
          if (s.t >= story.exitAt - 0.0005 && s.returnAtWall < 0) {
            s.t = story.exitAt
            s.playing = false
            s.returnAtWall = s.elapsed
            if (story.cancelAt === null) {
              // Gentle completion tap when all four scope tasks succeed.
              playStreamCue("win", {pan: panAt(px(story.exitAt)), pitch: 0.92, gain: 0.62}, s.armed, s.visible)
            }
          }
          if (s.playing) busy = true
        }

        // Fire one soft collective launch puff ~22 ms into the run so it clears the tab click.
        if (!s.launched && s.elapsed >= 0.022 && s.playing) {
          s.launched = true
          playStreamCue("launch", {pan: panAt(lane.x0), pitch: 1, gain: 0.92}, s.armed, s.visible)
        }

        // Per-arm lifecycle events: launch stretch, failure, win, arrival settle.
        for (let i = 0; i < 4; i++) {
          const a = story.arms[i]!
          if (!s.armStarted[i] && s.t > a.start + 0.001) {
            s.armStarted[i] = true
            s.vStretch[i]! += a.start > 0 ? 11 : 7.5
            if (a.start > 0) {
              s.vOff[i]! += 42
              playStreamCue("launch", {pan: panAt(px(a.start)), pitch: 1 + i * 0.08, gain: 0.72}, s.armed, s.visible)
            }
          }
          if (a.outcome === "failed" && !s.armFailed[i] && s.t >= a.at - 0.001) {
            s.armFailed[i] = true
            s.armFailAt[i] = s.elapsed
            s.failBurst[i] = 0.001
            s.vOff[i]! -= 115
            s.vStretch[i]! -= 5.5
            s.star[i] = 0.25
            s.vStar[i] = 16
            playStreamCue("fail", {pan: panAt(px(a.at)), pitch: 1}, s.armed, s.visible)
          }
          if (a.outcome === "won" && !s.armWon[i] && s.t >= a.end - 0.001) {
            s.armWon[i] = true
            s.armWinAt[i] = s.elapsed
            s.vOff[i]! += 96
            s.vStretch[i]! -= 6
            s.star[i] = 0.22
            s.vStar[i] = 13.5
            playStreamCue("win", {pan: panAt(px(a.end)), pitch: 1}, s.armed, s.visible)
          }
          if (!s.armDone[i] && s.t >= a.end - 0.001) {
            s.armDone[i] = true
            s.armEndAt[i] = s.elapsed
            if (a.outcome === "ok" || a.outcome === "discarded") {
              s.vOff[i]! += 58
              s.vStretch[i]! -= 4.2
            }
          }
        }

        // Scope baton handoff triggers.
        HANDOFFS[s.mode].forEach((h, i) => {
          if (s.handoffAt[i]! < 0 && s.t >= h.at - 0.001) s.handoffAt[i] = s.elapsed
        })

        // Trigger the cancel shockwave and strike each row when the wave reaches it.
        if (story.cancelAt !== null && s.cancelAtWall < 0 && s.t >= story.cancelAt - 0.001) {
          s.cancelAtWall = s.elapsed
        }
        if (story.cancelAt !== null && s.cancelAtWall >= 0) {
          const trigY = lane.y[triggerRow(story)]!
          const reach = (s.elapsed - s.cancelAtWall) * waveSpeed
          const cx = px(story.cancelAt)
          for (let i = 0; i < 4; i++) {
            if (s.shockHit[i]) continue
            if (reach >= Math.abs(lane.y[i]! - trigY)) {
              s.shockHit[i] = true
              const a = story.arms[i]!
              if (a.outcome === "cancelled") {
                s.armDieAt[i] = s.elapsed
                s.hitBurst[i] = 0.001
                s.vOff[i]! -= 165
                s.vStretch[i]! -= 5.2
                playStreamCue("cancel", {pan: panAt(cx), pitch: 1.06 - i * 0.09}, s.armed, s.visible)
              }
            }
          }
        }

        // Advance bursts and underdamped secondary-motion springs.
        for (let i = 0; i < 4; i++) {
          if (s.hitBurst[i]! > 0 && s.hitBurst[i]! < 1) { s.hitBurst[i] = Math.min(1, s.hitBurst[i]! + dt / 0.22); busy = true }
          if (s.failBurst[i]! > 0 && s.failBurst[i]! < 1) { s.failBurst[i] = Math.min(1, s.failBurst[i]! + dt / 0.24); busy = true }
          const [ox, ov] = bounce(s.off[i]!, s.vOff[i]!, dt, 29, 0.58)
          if (Math.abs(ox) > 0.08 || Math.abs(ov) > 0.8) { s.off[i] = ox; s.vOff[i] = ov; busy = true }
          else { s.off[i] = 0; s.vOff[i] = 0 }
          const [sx, sv] = bounce(s.stretch[i]!, s.vStretch[i]!, dt, 30, 0.6)
          if (Math.abs(sx) > 0.004 || Math.abs(sv) > 0.04) { s.stretch[i] = sx; s.vStretch[i] = sv; busy = true }
          else { s.stretch[i] = 0; s.vStretch[i] = 0 }
          const starGoal = (s.armWinAt[i]! >= 0 || s.armFailAt[i]! >= 0) ? 1 : 0
          const [tx, tv] = bounce(s.star[i]! - starGoal, s.vStar[i]!, dt, 30, 0.6)
          if (Math.abs(tx) > 0.004 || Math.abs(tv) > 0.04) { s.star[i] = starGoal + tx; s.vStar[i] = tv; busy = true }
          else { s.star[i] = starGoal; s.vStar[i] = 0 }
        }
      }

      computeTarget(s)
      // Keep stepping while waves, deaths, handoffs, or return plumb are still settling.
      if (s.cancelAtWall >= 0) {
        const age = s.elapsed - s.cancelAtWall
        const maxD = Math.max(lane.y[triggerRow(story)]! - lane.ruleTop, lane.h - lane.y[triggerRow(story)]!)
        if (age < 0.55 || age * waveSpeed < maxD + 60) busy = true
      }
      if (s.returnAtWall >= 0) {
        const age = s.elapsed - s.returnAtWall
        const maxD = lane.y[lastEndRow(story)]! - lane.ruleTop
        if (age < 0.55 || age * plumbSpeed < maxD + 60) busy = true
      }
      for (let i = 0; i < 4; i++) {
        if (s.armDieAt[i]! >= 0 && s.elapsed - s.armDieAt[i]! < DIE_WALL_S + 0.06) busy = true
      }
      if (!busy && !s.playing) s.armed = false
      const d = reducedMotion() ? REST_DANCE : sampleDance(now)
      if (d.active) busy = true

      renderCanvas(now)
      syncUi(s)
      return s.playing || busy
    }, undefined, () => {
      // Disarm audio if scrolled offscreen mid-run so resuming never surprises with late sounds.
      s.visible = false
      s.armed = false
    })

    const offDance = subscribeDance(() => clockRef.current?.wake())
    const offKawaii = subscribeKawaii(() => { s.fade = 0; renderCanvas(); clockRef.current?.wake() })
    return () => { offDance(); offKawaii(); clockRef.current?.dispose(); clockRef.current = null }
  }, [])

  const launch = (nextMode: Mode, fromUser: boolean) => {
    const s = simRef.current!
    const still = reducedMotion()

    if (fromUser && !still) unlockStreamSfx()

    if (!still) {
      const view = canvasRef.current!
      s.past ??= document.createElement("canvas")
      s.past.width = view.width
      s.past.height = view.height
      s.past.getContext("2d")!.drawImage(view, 0, 0)
      s.fade = 1
      s.pastCancel = Number(cancelTextRef.current?.getAttribute("opacity") ?? 0)
      s.pastReturn = Number(returnTextRef.current?.getAttribute("opacity") ?? 0)
      s.mode = nextMode
      s.t = 0
      s.elapsed = 0
      s.cancelAtWall = -1; s.returnAtWall = -1
      s.launched = false
      s.armStarted.fill(false); s.armFailed.fill(false); s.armWon.fill(false); s.armDone.fill(false); s.shockHit.fill(false)
      s.armDieAt.fill(-1); s.armFailAt.fill(-1); s.armWinAt.fill(-1); s.armEndAt.fill(-1)
      s.hitBurst.fill(1); s.failBurst.fill(1); s.handoffAt.fill(-1)
      s.off.fill(0); s.vOff.fill(0); s.stretch.fill(0); s.vStretch.fill(0); s.star.fill(0); s.vStar.fill(0)
      computeTarget(s)
      s.playing = true
      s.armed = fromUser
    } else {
      setSettled(s, nextMode)
      computeTarget(s)
    }

    renderCanvas()
    syncUi(s)
    if (!still) clockRef.current?.wake()
  }

  const story = STORIES[mode]
  const description = `${story.note} ${story.summary} ${story.result}.`

  return <section ref={sectionRef} id="concurrency" className="bs-band">
    <div className="bs-rail">
      <h2>concurrency</h2>
      <p>run tasks together, or race them and cancel the rest.</p>
      <p>a scope waits for every task to finish, including cleanup after cancellation.</p>
    </div>
    <div className="bs-body bs-explain">
      <div className="bs-charts-head bs-charts-head-only">
        <Tabs items={MODES} value={mode} label="Task mode" onChange={next => {
          setMode(next)
          if (next !== "scope") setComb(next)
          launch(next, true)
        }}/>
      </div>
      <Try act="pick a mode to run them.">four requests for the same file.</Try>
      <div className="race-note">
        <Swap index={MODES.findIndex(([m]) => m === mode)}>
          {MODES.map(([m]) => <p key={m}>{STORIES[m].note}</p>)}
        </Swap>
      </div>
      <div className="race">
        <canvas ref={canvasRef} width={L.w * 2} height={L.h * 2} aria-hidden="true"/>
        <svg viewBox={`0 0 ${L.w} ${L.h}`} role="img" aria-label={description}>
          {!L.narrow && <text ref={cancelTextRef} className="race-rule-label" data-tone="cancel" y="16" textAnchor="end" opacity="0">cancel</text>}
          {!L.narrow && <text ref={returnTextRef} className="race-rule-label" y="16" opacity="0">return</text>}
          {story.arms.map((a, i) => {
            const y = L.narrow ? L.y[i]! - 27 : L.y[i]!
            const [activeWord, activeTone] = ui.statuses[i]!
            return <g key={a.key}>
              <text x="2" y={y + 5}>{a.key}</text>
              {STATUS_WORDS.map(word => {
                const on = word === activeWord
                const tone = on ? activeTone : word === "failed" ? "warn" : word === "cancelled" || word === "cleaning up" ? "cancel" : word === "first" ? "win" : word === "ok" ? "ok" : ""
                return <text key={word} className="race-status" data-on={on || undefined} data-tone={tone || undefined}
                  x={L.narrow ? L.w - 4 : L.w - 2} y={y + 5} textAnchor="end" aria-hidden={!on || undefined}>
                  {word === "first" && !L.narrow ? `first, ${lastWinEndRef.current[i]} ms` : word}
                </text>
              })}
            </g>
          })}
        </svg>
      </div>
      <p className="race-caption" role="status">
        <span className="race-cap-sr">{ui.caption}</span>
        {ALL_CAPTIONS.map(text => <span key={text} className="race-cap-item" data-on={text === ui.caption || undefined} aria-hidden="true">{text}</span>)}
      </p>
      <RunCode mode={mode} comb={comb} litIndex={ui.litIndex} closed={ui.done}/>
    </div>
  </section>
}
