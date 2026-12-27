/**
 * The site's motion primitives, every one stepped by Blood: one app-wide spring bank in
 * blood_motion.wasm (`BloodSpringPool`) moves the tab spotlight, the changing text, the digit
 * wheels and the chart rows. Frames write straight onto the DOM, with no React render per frame,
 * and the bank stops requesting frames the moment every spring lands.
 *
 * The real text is always in the DOM, so the server render, selection, copying and screen readers
 * are unchanged. Until the wasm arrives (a few ms after hydration), and under
 * prefers-reduced-motion, every change simply snaps.
 */
import { type CSSProperties, type HTMLAttributes, type MouseEvent, type ReactNode, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react"
import { playSfx } from "./bloodSfx"
import { pulseInkField } from "./InkFieldBg"
import { TickerView } from "./bloodDom"
import { BloodSpringPool, type SpringSpec, loadBloodMotion } from "./bloodMotion"
import { SITE_MOTION, Ticker, shapeOf } from "./rollModel"

const useIso = typeof window === "undefined" ? useEffect : useLayoutEffect

/* ------------------------------------------------------------------ the shared bank */

let shared: BloodSpringPool | null = null
let started = false
let reduced = false
let motionQuery: MediaQueryList | null = null
const subscribers = new Set<() => void>()

function notify(): void {
  for (const s of subscribers) s()
}

function ensurePool(): void {
  if (started || reduced || typeof window === "undefined") return
  started = true
  void loadBloodMotion().then(m => {
    shared = new BloodSpringPool(m, 4096)
    ;(window as unknown as { __bloodUi?: unknown }).__bloodUi = { pool: shared, wasm: m }
    notify()
  }).catch(() => { /* everything keeps snapping */ })
}

function onMotionChange(e: MediaQueryListEvent): void {
  reduced = e.matches
  if (!reduced) ensurePool()
  notify()
}

function subscribe(fn: () => void): () => void {
  subscribers.add(fn)
  if (typeof window !== "undefined") {
    if (!motionQuery && window.matchMedia) {
      motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)")
      reduced = motionQuery.matches
      motionQuery.addEventListener("change", onMotionChange)
    }
    if (!reduced) ensurePool()
  }
  return () => {
    subscribers.delete(fn)
    if (subscribers.size === 0 && motionQuery) {
      motionQuery.removeEventListener("change", onMotionChange)
      motionQuery = null
    }
  }
}

function getPool(): BloodSpringPool | null {
  return (motionQuery ? reduced : reducedMotion()) ? null : shared
}

/** The page's one Blood spring bank, or null on the server, before the wasm loads, or under reduced motion. */
export function useBloodPool(): BloodSpringPool | null {
  return useSyncExternalStore(subscribe, getPool, () => null)
}

/** The chart rows' fade (visualDuration 0.16, bounce 0). */
export const ROW_SPRING: SpringSpec = SITE_MOTION.roll

/* ------------------------------------------------------------------ tab spotlight */

/** The spotlight's glide between tabs (0.18 s, no bounce): there by the time the eye is. */
const SPOT_SPRING: SpringSpec = { duration: 0.18, bounce: 0 }

/**
 * One white window over a row of tabs. Drop it inside the element that holds the `role="tab"`
 * buttons: every label is printed dim, and a single lit span (its left and right edges on two
 * Blood springs) glides from the old tab's box straight across to the new one, lighting whatever
 * it passes over. The labels carry the window as a text-clipped gradient, so the lit ink is the
 * label's own glyphs, pixel for pixel. Before hydration the selected tab is simply white.
 */
export function BloodTabSpot() {
  const pool = useBloodPool()
  const ref = useRef<HTMLSpanElement>(null)
  const paintRef = useRef<(() => void) | null>(null)
  const st = useRef<{ tab: Element | null; l: number; r: number; tl: number; tr: number; pool: BloodSpringPool | null }>(
    { tab: null, l: -1, r: -1, tl: 0, tr: 0, pool: null },
  )

  // Where every tab sits along the row, and the selected one's edges. A row that wraps on a narrow
  // screen is measured as one long line, each wrapped line laid after the one above it, so the
  // window only ever lights the selected label and glides between lines in reading order.
  const measure = () => {
    const row = ref.current?.parentElement
    if (!row) return null
    const tabs = [...row.querySelectorAll<HTMLElement>('[role="tab"]')]
    const box = row.getBoundingClientRect()
    const top = tabs[0]?.getBoundingClientRect().top ?? box.top
    let sel: { tab: HTMLElement; l: number; r: number } | null = null
    for (const t of tabs) {
      const b = t.getBoundingClientRect()
      const line = b.height > 0 ? Math.round((b.top - top) / b.height) : 0
      // Along the row's own content, so a row that has scrolled sideways measures the same.
      const l = b.left - box.left + row.scrollLeft + line * box.width
      t.style.setProperty("--spot-o", `${l.toFixed(2)}px`)
      if (t.getAttribute("aria-selected") === "true") sel = { tab: t, l, r: l + b.width }
    }
    return { row, sel }
  }

  useIso(() => {
    const m = measure()
    if (!m) return
    const { row } = m
    const s = st.current
    if (s.pool !== pool) {
      if (s.pool && s.l >= 0) { s.pool.free(s.l); s.pool.free(s.r) }
      s.pool = pool
      s.l = pool ? pool.alloc(s.tl, 0.05) : -1
      s.r = pool ? pool.alloc(s.tr, 0.05) : -1
    }
    let shown = ""
    const paint = () => {
      const l = pool && s.l >= 0 ? pool.x(s.l) : s.tl
      const r = pool && s.r >= 0 ? pool.x(s.r) : s.tr
      const k = `${l.toFixed(2)}|${r.toFixed(2)}`
      if (k === shown) return
      shown = k
      row.style.setProperty("--spot-l", `${l.toFixed(2)}px`)
      row.style.setProperty("--spot-r", `${r.toFixed(2)}px`)
    }
    let disposed = false
    // Layout changes (fonts, resize, wrapping) move the window with the tab, no glide.
    const snap = () => {
      if (disposed) return
      const n = measure()
      if (!n?.sel) return
      s.tl = n.sel.l
      s.tr = n.sel.r
      if (pool && s.l >= 0 && !pool.moving(s.l) && !pool.moving(s.r)) { pool.snap(s.l, s.tl); pool.snap(s.r, s.tr) }
      paint()
    }
    if (m.sel) { s.tab = m.sel.tab; s.tl = m.sel.l; s.tr = m.sel.r }
    if (pool && s.l >= 0) { pool.snap(s.l, s.tl); pool.snap(s.r, s.tr) }
    paint()
    row.dataset.spot = ""
    const ro = new ResizeObserver(snap)
    ro.observe(row)
    for (const t of row.querySelectorAll('[role="tab"]')) ro.observe(t)
    void document.fonts?.ready.then(snap)
    const off = pool ? pool.onFrame(paint) : () => {}
    paintRef.current = paint
    return () => {
      disposed = true
      off()
      ro.disconnect()
      paintRef.current = null
      delete row.dataset.spot
      if (s.pool) { s.pool.free(s.l); s.pool.free(s.r) }
      s.pool = null
      s.l = s.r = -1
    }
  }, [pool])

  // Every render: if the selection moved, glide both edges to the new tab.
  useIso(() => {
    const m = measure()
    const s = st.current
    if (!m?.sel) return
    const moved = m.sel.tab !== s.tab
    s.tab = m.sel.tab
    s.tl = m.sel.l
    s.tr = m.sel.r
    if (pool && s.l >= 0) {
      if (moved) { pool.set(s.l, s.tl, SPOT_SPRING); pool.set(s.r, s.tr, SPOT_SPRING) }
      else if (!pool.moving(s.l) && !pool.moving(s.r)) { pool.snap(s.l, s.tl); pool.snap(s.r, s.tr) }
    }
    paintRef.current?.()
  })

  return <span ref={ref} className="bs-spot-anchor" aria-hidden="true" hidden />
}

/* ------------------------------------------------------------------ a row of tabs that never wraps */

/** How far a tab is kept from the strip's edge: the width of the ink fade (landing.css). */
const STRIP_FADE = 44

/**
 * A row of tabs is one line at any width. Where it does not fit it scrolls sideways under a soft
 * fade at whichever edge has more tabs beyond it (`data-more`, `data-less`), and the selected tab
 * is brought clear of the fade whenever the selection moves, by a click or by ← →.
 */
export function useTabStrip(current: number) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const row = ref.current
    if (!row) return
    const mark = () => {
      row.toggleAttribute("data-more", row.scrollLeft + row.clientWidth < row.scrollWidth - 1)
      row.toggleAttribute("data-less", row.scrollLeft > 1)
    }
    mark()
    const ro = new ResizeObserver(mark)
    ro.observe(row)
    row.addEventListener("scroll", mark, { passive: true })
    void document.fonts?.ready.then(mark)
    return () => { ro.disconnect(); row.removeEventListener("scroll", mark) }
  }, [])
  useEffect(() => {
    const row = ref.current
    const tab = row?.querySelectorAll<HTMLElement>('[role="tab"]')[current]
    if (!row || !tab || row.scrollWidth <= row.clientWidth + 1) return
    const rb = row.getBoundingClientRect(), tb = tab.getBoundingClientRect()
    const left = tb.left - rb.left + row.scrollLeft
    const right = left + tb.width
    let to: number | null = null
    if (left - STRIP_FADE < row.scrollLeft) to = left - STRIP_FADE
    else if (right + STRIP_FADE > row.scrollLeft + row.clientWidth) to = right + STRIP_FADE - row.clientWidth
    if (to === null) return
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches
    row.scrollTo({ left: Math.max(0, to), behavior: still ? "instant" : "smooth" })
  }, [current])
  return ref
}

/* ------------------------------------------------------------------ which way the reader moved */

let travelDir: 1 | -1 = 1
let travelAt = -1e9

/** Say which way the reader just stepped (→ is 1). Text that changes in the same gesture travels that way. */
export function setTravel(dir: 1 | -1): void {
  travelDir = dir
  travelAt = performance.now()
}

/** A clicked tab's direction, from its place in the row; ignored when the gesture already said (a key that clicks). */
export function suggestTravel(from: number, to: number): void {
  if (from === to) return
  playSfx("tab", to)
  if (performance.now() - travelAt < 60) return
  setTravel(to > from ? 1 : -1)
}

/** Changes that follow no step (a result arriving, "copy" turning to "copied") read forward. */
const currentTravel = (): 1 | -1 => (performance.now() - travelAt < 250 ? travelDir : 1)

/* ------------------------------------------------------------------ the sweep */

/** One character cell: a glyph and the classes it is printed with (a syntax token, a mark). */
export interface Cell { ch: string; cls: string }

/** The cells that change: the first and the last, and how many cells the line has. */
interface Span { a: number; b: number; n: number }

const smooth = (t: number) => t * t * (3 - 2 * t)

// Blood's critically damped spring from rest has covered 1 - (1 + τ) e^-τ of its way by τ = ωt.
// A sweep keeps its own time, so progress is read back as time: τ is looked up from the spring's
// position, and the sweep is over at τ = 6.5 (98.9 % of the way), well before the spring lands.
const CLOCK_TAU = 6.5
const sprung = (tau: number) => 1 - (1 + tau) * Math.exp(-tau)
const SPRUNG_END = sprung(CLOCK_TAU)
/** How far that spring has come at time u (0..1) of a sweep, as a share of how far it gets: quick away, soft to land. */
const landed = (u: number) => sprung(u * CLOCK_TAU) / SPRUNG_END

/** How long a sweep takes, in seconds. Every line that changes in one gesture sweeps at once. */
const SWEEP_SECONDS = 0.22
/** The wipe's feather: this share of the cells it crosses, between these many cells. */
const FEATHER = { share: 0.36, min: 3, max: 26 }
/** The feather's alpha at seven stops along it, on an S curve: neither end of the ramp shows as an edge. */
const RAMP = Array.from({ length: 7 }, (_, k) => smooth(k / 6))

/**
 * How text changes into other text: one feathered frontier crosses the cells that change, the
 * way the reader stepped, leaving with Blood's spring and landing softly. It is drawn as two
 * masks that add to one everywhere: the outgoing text ahead of the frontier, the incoming behind
 * it. Nothing is left behind: at rest the line is the plain text in the DOM, with no mask on it.
 */
function sweepMasks(u: number, d: 1 | -1, span: Span): { out: string; inn: string } {
  // How far the changing cells are from the edge the wipe sets out from, and how wide they are.
  const first = d > 0 ? span.a : span.n - 1 - span.b
  const width = span.b - span.a + 1
  const feather = Math.min(FEATHER.max, Math.max(FEATHER.min, width * FEATHER.share))
  const from = first - feather + (width + feather) * landed(u)
  let ahead = "", behind = ""
  for (let k = 0; k < RAMP.length; k++) {
    const at = `${(from + (feather * k) / (RAMP.length - 1)).toFixed(2)}ch`
    ahead += `,rgba(0,0,0,${RAMP[k]!.toFixed(3)}) ${at}`
    behind += `,rgba(0,0,0,${(1 - RAMP[k]!).toFixed(3)}) ${at}`
  }
  const toward = d > 0 ? "90deg" : "270deg"
  return { out: `linear-gradient(${toward}${ahead})`, inn: `linear-gradient(${toward}${behind})` }
}

/** Write one layer's mask, if it changed since the last frame. */
function writeMask(el: HTMLElement, mask: string, cache: string[], at: number): void {
  if (mask === cache[at]) return
  el.style.setProperty("-webkit-mask-image", mask)
  el.style.setProperty("mask-image", mask)
  cache[at] = mask
}
/* ------------------------------------------------------------------ changing text */

const TAU_STEPS = 96
const TAU_TABLE = Float32Array.from({ length: TAU_STEPS + 1 }, (_, k) => sprung((k / TAU_STEPS) * CLOCK_TAU))
/** The spring that takes a sweep's time to get as far as a sweep reads it. */
const SWEEP_SPRING: SpringSpec = { duration: (2 * Math.PI * SWEEP_SECONDS) / CLOCK_TAU, bounce: 0 }

/** The elapsed share (0..1) of a sweep whose spring has covered `x` of its way from rest. */
function clock(x: number): number {
  if (x <= 0) return 0
  if (x >= TAU_TABLE[TAU_STEPS]!) return 1
  let lo = 0, hi = TAU_STEPS
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (TAU_TABLE[mid]! <= x) lo = mid
    else hi = mid
  }
  const a = TAU_TABLE[lo]!, b = TAU_TABLE[hi]!
  return (lo + (b > a ? (x - a) / (b - a) : 0)) / TAU_STEPS
}

const BLANK: Cell = { ch: " ", cls: "" }
const isBlank = (c: Cell) => c.ch === " " && c.cls === ""

function plainCells(text: string): Cell[] {
  const out: Cell[] = []
  for (const ch of text) out.push({ ch, cls: "" })
  return out
}

/** Both lines as cells on one grid, padded with blanks on the side away from their anchor. */
function onOneGrid(from: readonly Cell[], to: readonly Cell[], alignRight: boolean): { from: Cell[]; to: Cell[] } {
  const n = Math.max(from.length, to.length)
  const pad = (cells: readonly Cell[]) => {
    const fill = Array<Cell>(n - cells.length).fill(BLANK)
    return alignRight ? [...fill, ...cells] : [...cells, ...fill]
  }
  return { from: pad(from), to: pad(to) }
}

/** Cells as DOM: a text node per plain run, a span per run of one class. */
function cellNodes(n: number, at: (i: number) => Cell): Node[] {
  const nodes: Node[] = []
  let cls = "", text = ""
  const flush = () => {
    if (!text) return
    if (!cls) nodes.push(document.createTextNode(text))
    else {
      const span = document.createElement("span")
      span.className = cls
      span.textContent = text
      nodes.push(span)
    }
    text = ""
  }
  for (let i = 0; i < n; i++) {
    const c = at(i)
    if (c.cls !== cls) { flush(); cls = c.cls }
    text += c.ch
  }
  flush()
  return nodes
}

interface TextState {
  track: number
  /** What the DOM holds: its identity and its cells. */
  key: string
  cells: Cell[]
  /** Whether a sweep toward it is running. */
  live: boolean
  dir: 1 | -1
  from: Cell[]
  to: Cell[]
  span: Span
  out: HTMLElement | null
  inn: HTMLElement | null
  /** The two layers' masks as last written. */
  css: string[]
}

/**
 * Lines that wrap cannot keep a character grid, so there they snap: always on a phone, and at any
 * width where a line that may wrap (its white-space is not `pre`) already wraps, or where the
 * sweep's grid (`nextCellCount` cells, the longer of the two texts) would run past its container.
 * A caption that wraps on a tablet then never flashes a one-line overlay across the link beside it.
 * A phone's install command hangs its later lines under the first word, so it snaps there too.
 */
const WRAPPING = ".bs-foot, .bs-store-stat, .bs-term, .bs-rival-tag"
const HANGING = ".bs-install-inline .bs-command"
const PHONE = "(max-width: 640px)"
const wrapsHere = (host: Element, nextCellCount?: number): boolean => {
  const phone = window.matchMedia(PHONE).matches
  if (host.closest(HANGING)) return phone
  if (!host.closest(WRAPPING)) return false
  if (phone) return true
  const textEl = host.querySelector<HTMLElement>(":scope > .bs-dec-text")
  if (!textEl) return false
  const ws = getComputedStyle(textEl).whiteSpace
  if (ws === "pre" || ws === "nowrap") return false
  if (textEl.getClientRects().length > 1) return true
  const room = host.parentElement?.clientWidth ?? Infinity
  const width = textEl.getBoundingClientRect().width
  if (width > room + 0.5) return true
  const shown = [...(textEl.textContent ?? "")].length
  return nextCellCount !== undefined && shown > 0 && (width / shown) * nextCellCount > room + 0.5
}

const onPhoneChange = (changed: () => void) => {
  const query = window.matchMedia(PHONE)
  query.addEventListener("change", changed)
  return () => query.removeEventListener("change", changed)
}
/** True on a phone-width screen, where long lines wrap. False on the server and while hydrating. */
export const usePhone = (): boolean => useSyncExternalStore(onPhoneChange, () => window.matchMedia(PHONE).matches, () => false)

/**
 * Drive one line of text: whenever `key` changes, sweep from the cells on screen to
 * `cellsOf()`, the way the reader stepped (or `travel`, when the caller knows better). Returns
 * the refs for the host and its overlay.
 */
function useChangingText(key: string, cellsOf: () => Cell[], right: boolean, travel?: 1 | -1) {
  const pool = useBloodPool()
  const hostRef = useRef<HTMLSpanElement>(null)
  const liveRef = useRef<HTMLSpanElement>(null)
  const st = useRef<TextState | null>(null)
  if (!st.current) {
    st.current = {
      track: -1, key, cells: cellsOf(), live: false, dir: 1, from: [], to: [],
      span: { a: 0, b: 0, n: 0 }, out: null, inn: null, css: [],
    }
  }

  const rest = () => {
    const s = st.current!
    s.live = false
    s.out = s.inn = null
    hostRef.current?.removeAttribute("data-live")
    liveRef.current?.replaceChildren()
  }

  const paint = (u: number) => {
    const s = st.current!
    if (!s.live) return
    if (u >= 1 || !s.out || !s.inn) { rest(); return }
    const masks = sweepMasks(u, s.dir, s.span)
    writeMask(s.out, masks.out, s.css, 0)
    writeMask(s.inn, masks.inn, s.css, 1)
  }

  useIso(() => {
    if (!pool) return
    const s = st.current!
    s.track = pool.alloc(1)
    const off = pool.onFrame(p => { if (s.live) paint(clock(p.x(s.track))) })
    return () => {
      off()
      pool.free(s.track)
      s.track = -1
      rest()
    }
  }, [pool])

  useIso(() => {
    const s = st.current!
    if (s.key === key) return
    const host = hostRef.current, el = liveRef.current
    let prev = s.cells
    s.key = key
    s.cells = cellsOf()
    if (!pool || s.track < 0 || !host || !el || wrapsHere(host, Math.max(prev.length, s.cells.length))) { rest(); return }

    if (s.live) {
      // Interrupted: carry on from whichever text is nearer what is on screen.
      const seen = clock(pool.x(s.track)) < 0.5 ? s.from : s.to
      let a = 0, b = seen.length
      if (right) while (a < b && isBlank(seen[a]!)) a++
      else while (b > a && isBlank(seen[b - 1]!)) b--
      prev = seen.slice(a, b)
    }

    const grid = onOneGrid(prev, s.cells, right)
    const n = grid.to.length
    s.from = grid.from
    s.to = grid.to
    s.dir = travel ?? currentTravel()
    s.out = s.inn = null

    const moves: boolean[] = []
    let first = -1, last = -1
    for (let i = 0; i < n; i++) {
      const was = s.from[i]!, now = s.to[i]!
      const differs = was.ch !== now.ch || was.cls !== now.cls
      // A short unchanged run between two changing ones goes with them, so a word never splits.
      if (differs && last >= 0 && i - last <= 3) for (let k = last + 1; k < i; k++) moves[k] = true
      moves.push(differs)
      if (differs) { if (first < 0) first = i; last = i }
    }
    if (first < 0) { rest(); return }
    s.span = { a: first, b: last, n }
    const layer = (cls: string, at: (i: number) => Cell) => {
      const span = document.createElement("span")
      span.className = cls
      span.append(...cellNodes(n, at))
      return span
    }
    const keep = layer("bs-tx-keep", i => (moves[i] ? BLANK : s.to[i]!))
    s.out = layer("bs-tx-move", i => (moves[i] ? s.from[i]! : BLANK))
    s.inn = layer("bs-tx-move", i => (moves[i] ? s.to[i]! : BLANK))
    s.css = ["", ""]
    el.replaceChildren(keep, s.out, s.inn)

    s.live = true
    host.setAttribute("data-live", "")
    pool.snap(s.track, 0)
    pool.set(s.track, 1, SWEEP_SPRING)
    paint(0)
  })

  return { hostRef, liveRef }
}

/**
 * Text that changes by the sweep. `align` is the edge the text is anchored to: a right-aligned
 * value keeps its last character in place when its length changes. `travel` sets the way the
 * wipe runs when it should not follow the reader.
 */
export function BloodText({
  text,
  className = "",
  align = "left",
  travel,
}: {
  text: string
  className?: string
  align?: "left" | "right"
  travel?: 1 | -1
}) {
  const { hostRef, liveRef } = useChangingText(text, () => plainCells(text), align === "right", travel)
  return (
    <span ref={hostRef} className={`bs-dec bs-dec-${align}${className ? ` ${className}` : ""}`}>
      <span className="bs-dec-text">{text}</span>
      <span ref={liveRef} className="bs-dec-live" aria-hidden="true" />
    </span>
  )
}

/** A line of highlighted code that changes the same way, keeping every cell's token colour. */
export function BloodCode({ html, cells }: { html: string; cells: readonly Cell[] }) {
  const { hostRef, liveRef } = useChangingText(html, () => [...cells], false)
  return (
    <span ref={hostRef} className="bs-dec bs-dec-left">
      <span className="bs-dec-text" dangerouslySetInnerHTML={{ __html: html }} />
      <span ref={liveRef} className="bs-dec-live" aria-hidden="true" />
    </span>
  )
}

/* ------------------------------------------------------------------ rolling numbers */

/**
 * How far apart the digits stand on one of the sheet's wheels, in em. A digit is 0.7 em tall, so
 * mid-turn the foot of the one leaving and the head of the one arriving are both in the window,
 * a third of a digit apart, and the wheel reads as one reel and never as an empty window.
 */
const WHEEL_PITCH_EM = 1

/** A number as the wheels and the DOM both print it: fixed decimals, thousands grouped. */
const numberText = (n: number, d: number) => shapeOf({ n, d, group: true }, "right").text

interface NumberState {
  /** What the DOM holds, and how many cells follow it on its line. */
  n: number | undefined
  d: number
  after: number
  /** The wheels, while any of them turns. */
  ticker: Ticker | null
  view: TickerView | null
  /** The glide to a new place on the line, in character cells, and how it was last written. */
  shift: number
  transform: string
  /** How far a number that took a word's place has come in, 0..1, and how it was last written. */
  shown: number
  opacity: string
}

/**
 * A number on Blood's digit wheels. Whenever it changes, each digit that differs turns on its own
 * wheel the way the value moved, columns glide to their new places and columns that come or go
 * fade, on the page's spring bank (rollModel's Ticker, drawn by bloodDom's TickerView). `after`
 * is how many character cells follow it on its line: when the unit beside it changes length the
 * layout moves the number, and it glides there instead of jumping. A number that takes a word's
 * place has nothing to turn from, so it comes in with the word's sweep. At rest it is the plain
 * text in the DOM with nothing drawn over it and no style on it.
 */
export function BloodNumber({ n, d = 0, after = 0 }: { n: number | undefined; d?: number; after?: number }) {
  const pool = useBloodPool()
  const hostRef = useRef<HTMLSpanElement>(null)
  const layerRef = useRef<HTMLSpanElement>(null)
  const st = useRef<NumberState | null>(null)
  if (!st.current) st.current = { n, d, after, ticker: null, view: null, shift: -1, transform: "", shown: -1, opacity: "" }

  const rest = () => {
    const s = st.current!
    s.view?.dispose()
    s.ticker?.dispose()
    s.view = s.ticker = null
    hostRef.current?.removeAttribute("data-live")
  }
  const glide = (x: number) => {
    const s = st.current!
    const t = Math.abs(x) < 0.003 ? "" : `translate3d(${x.toFixed(3)}ch,0,0)`
    if (t !== s.transform && hostRef.current) { hostRef.current.style.transform = t; s.transform = t }
  }
  const show = (a: number) => {
    const s = st.current!
    const o = a >= 0.995 ? "" : Math.max(0, a).toFixed(3)
    if (o !== s.opacity && hostRef.current) { hostRef.current.style.opacity = o; s.opacity = o }
  }

  useIso(() => {
    if (!pool) return
    const s = st.current!
    s.shift = pool.alloc(0, 0.002)
    s.shown = pool.alloc(1, 0.004)
    const off = pool.onFrame(() => {
      if (s.ticker && s.view) {
        s.view.frame()
        if (!s.ticker.moving()) rest()
      }
      glide(pool.x(s.shift))
      show(pool.x(s.shown))
    })
    return () => {
      off()
      rest()
      pool.free(s.shift)
      pool.free(s.shown)
      s.shift = s.shown = -1
      glide(0)
      show(1)
    }
  }, [pool])

  useIso(() => {
    const s = st.current!
    const was = { n: s.n, d: s.d, after: s.after }
    if (was.n === n && was.d === d && was.after === after) return
    s.n = n
    s.d = d
    s.after = after
    const host = hostRef.current, layer = layerRef.current
    if (!pool || s.shift < 0 || !host || !layer) return
    if (after !== was.after && n !== undefined && was.n !== undefined) {
      // The layout has already moved the number: start it where it was drawn. Cells the old unit
      // is still leaving are cleared by its wipe first.
      pool.place(s.shift, pool.x(s.shift) + after - was.after, pool.v(s.shift))
      pool.set(s.shift, 0, SITE_MOTION.digit, after < was.after ? SWEEP_SECONDS * 0.45 : 0)
      glide(pool.x(s.shift))
    }
    if (n === was.n && d === was.d) return
    if (n === undefined || was.n === undefined) {
      rest()
      pool.snap(s.shown, n === undefined ? 1 : 0)
      if (n !== undefined) pool.set(s.shown, 1, SWEEP_SPRING, SWEEP_SECONDS * 0.4)
      show(pool.x(s.shown))
      return
    }
    if (!s.ticker || !s.view) {
      s.ticker = new Ticker(pool, "right", { n: was.n, d: was.d, group: true }, 0)
      s.view = new TickerView(host, layer, s.ticker, pool, WHEEL_PITCH_EM)
      host.setAttribute("data-live", "")
    }
    s.ticker.update({ n, d, group: true }, 1, 0, SITE_MOTION)
    s.view.frame()
  })

  return (
    <span ref={hostRef} className="bn">
      <span className="bn-copy">{n === undefined ? "" : numberText(n, d)}</span>
      <span ref={layerRef} className="bm-layer bn-layer" aria-hidden="true" />
    </span>
  )
}

/** A chart value: a number and its unit ("1.68× faster", "3.3 ms"), or a plain word. */
export interface MetricVal { n?: number; d?: number; suffix?: string; text?: string }

/**
 * A chart value that changes in two ways at once: its number always turns on the digit wheels,
 * and its unit (or the word that stands in for a value) changes by the sweep beside it.
 */
export function BloodMetricVal({ value }: { value: MetricVal }) {
  // A measurement that came out as no number (a rate over zero seconds) has no digits to turn.
  const n = value.n !== undefined && Number.isFinite(value.n) ? value.n : undefined
  const words = n === undefined ? (value.text ?? "—") : (value.suffix ?? "")
  const cells = [...words].length
  // When the unit changes length the number beside it has to move. The unit's wipe then starts
  // at the number's side if it got shorter, clearing the number's way, and ends there if it got
  // longer, after the number has left.
  const last = useRef<{ words: string; cells: number; travel: 1 | -1 | undefined }>({ words, cells, travel: undefined })
  if (last.current.words !== words) {
    const had = last.current.cells
    last.current = { words, cells, travel: n === undefined || cells === had ? undefined : cells < had ? 1 : -1 }
  }
  return (
    <span className="bn-val">
      <BloodNumber n={n} d={value.d ?? 0} after={cells} />
      <BloodText text={words} align="right" travel={last.current.travel} />
    </span>
  )
}

/* ------------------------------------------------------------------ chart rows */

/**
 * A chart row that fades up and out when its slot empties and back in when it fills, a
 * stagger after the row above: opacity and a 4 px lift from one Blood spring.
 */
export function BloodSlotRow({
  visible,
  delay = 0,
  spring = ROW_SPRING,
  style,
  children,
  ...rest
}: HTMLAttributes<HTMLDivElement> & { visible: boolean; delay?: number; spring?: SpringSpec }) {
  const pool = useBloodPool()
  const ref = useRef<HTMLDivElement>(null)
  const [initial] = useState<CSSProperties | null>(() => (visible ? null : { opacity: 0, transform: "translate3d(0,-4px,0)" }))
  const track = useRef(-1)
  const shown = useRef({ o: initial ? "0" : "", t: initial ? "translate3d(0,-4px,0)" : "" })

  const paint = (a: number) => {
    const el = ref.current
    if (!el) return
    const k = Math.max(0, Math.min(1, a))
    const o = k >= 0.999 ? "" : k.toFixed(3)
    const t = k >= 0.999 ? "" : `translate3d(0,${((1 - k) * -4).toFixed(3)}px,0)`
    if (o !== shown.current.o) { el.style.opacity = o; shown.current.o = o }
    if (t !== shown.current.t) { el.style.transform = t; shown.current.t = t }
  }

  useIso(() => {
    if (!pool) return
    const id = pool.alloc(visible ? 1 : 0)
    track.current = id
    const off = pool.onFrame(p => paint(p.x(id)))
    return () => {
      off()
      pool.free(id)
      track.current = -1
    }
  }, [pool])

  useIso(() => {
    const id = track.current
    if (pool && id >= 0) pool.set(id, visible ? 1 : 0, spring, delay)
    else paint(visible ? 1 : 0)
  }, [visible, pool])

  return (
    <div ref={ref} style={initial ? { ...style, ...initial } : style} {...rest}>
      {children}
    </div>
  )
}

/* ------------------------------------------------------------------ stamps */

/**
 * A stamp: bold black capitals on a block of the drop's crimson whose edge is worn like a rubber
 * stamp's (landing.css's .bs-stamp, sheet.tsx's #bs-stamp-ink). Every page strikes its claims
 * with this one. With `href` it is a link, and dips a pixel under the press.
 */
export function BloodStamp({ href, onClick, className, children, ...rest }: {
  href?: string
  onClick?: (e: MouseEvent<HTMLAnchorElement>) => void
  className?: string
  children: ReactNode
} & Pick<HTMLAttributes<HTMLElement>, "role" | "aria-hidden" | "style">) {
  const cls = className ? `bs-stamp ${className}` : "bs-stamp"
  return href !== undefined
    ? <a className={cls} href={href} onClick={onClick} {...rest}>{children}</a>
    : <span className={cls} {...rest}>{children}</span>
}

/** How long a COPIED stamp stays, in ms (landing.css's bs-copied-in runs as long). */
const COPIED_MS = 1380

/** The hand-stamped tilt COPIED lands at, one per copy count: a person, not a printer. */
const STAMP_TILTS = [-2.4, 1.5, -1.3, 2.2, -1.9, 1.1] as const

/** Whether the sheet asks for less motion right now (false on the server). */
function reducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true
}

/**
 * Copy `text` on demand. The count is how many times it has been copied while the stamp shows:
 * 0 is no stamp, and each copy strikes a fresh one.
 */
export function useCopy(text: string): readonly [number, () => void] {
  const [copied, setCopied] = useState(0)
  const timer = useRef(0)
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      window.clearTimeout(timer.current)
    }
  }, [])
  const copy = () => {
    const clipboard = typeof navigator !== "undefined" ? navigator.clipboard : undefined
    if (!clipboard?.writeText) return
    void (async () => {
      try {
        await clipboard.writeText(text)
      } catch {
        return
      }
      if (!mounted.current) return
      setCopied(n => n + 1)
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(() => {
        if (mounted.current) setCopied(0)
      }, COPIED_MS)
    })()
  }
  return [copied, copy]
}

/**
 * The word "copy" after something that copies on a click, and the COPIED stamp struck over it
 * when it has. The stamp lies over the word's own cells, so nothing beside it moves: it comes
 * down large and lands hard, holds at its own hand-stamped tilt, then dries into the paper while
 * the word fades back in under it. Each press also sends a real fluid crimson-wine bloom through the hero's InkFieldBg.
 */
export function CopyHint({ copied }: { copied: number }) {
  const host = useRef<HTMLSpanElement>(null)
  const seen = useRef(0)

  useEffect(() => {
    const from = seen.current
    seen.current = copied
    if (copied <= 0 || copied <= from || typeof window === "undefined") return
    const el = host.current
    if (!el || reducedMotion()) return
    const r = el.getBoundingClientRect()
    if (r.width <= 0) return
    pulseInkField(r.left + r.width / 2, r.top + r.height / 2, 1.45)
    playSfx("copy", copied)
  }, [copied])

  return (
    <span
      ref={host}
      className="bs-copy"
      data-copied={copied > 0 ? "" : undefined}
      data-odd={copied > 0 && copied % 2 === 1 ? "" : undefined}
    >
      <BloodText text="copy" />
      {copied > 0 && (
        <BloodStamp
          key={copied}
          className="bs-copied"
          role="status"
          style={{ "--bs-tilt": `${STAMP_TILTS[copied % STAMP_TILTS.length]}deg` } as CSSProperties}
        >
          COPIED
        </BloodStamp>
      )}
    </span>
  )
}