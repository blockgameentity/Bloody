import { useEffect, useLayoutEffect, useRef } from "react"
import type { BloodSpringPool } from "./bloodMotion"
import { type MotionTokens, type NumVal, type Run, Ticker } from "./rollModel"

/**
 * The DOM renderer for rollModel's tickers: one absolutely positioned span per run inside the
 * landing page's own `.bs-roll` window (same padding, same mask), moved by `translate3d` from
 * Blood spring tracks on the pool's frame. No React render happens per frame, and the pool
 * stops requesting frames once every track has landed.
 */

/** In em: the line box, one face's travel (RollWord's 125%), and `.bs-roll`'s top padding. */
const LINE_EM = 1.38
const FACE_EM = LINE_EM * 1.25
const PAD_EM = 0.34
/** Vertical blur: css px of smear per px/s of speed, capped (the GPU shader uses the same scale). */
const BLUR_PER_SPEED = 0.0042
const BLUR_MAX = 2.4

interface RunEl {
  el: HTMLSpanElement
  reel?: HTMLSpanElement
  d0?: HTMLSpanElement
  d1?: HTMLSpanElement
  floor: number
  transform: string
  inner: string
  opacity: string
  shadow: string
}

const fmt = (v: number) => (Math.abs(v) < 0.0005 ? "0" : v.toFixed(4))

/**
 * Binds one Ticker to one `.bs-roll` host: reconciles run spans and writes their transforms.
 * `pitch` is how far apart, in em, the digits stand on a wheel: a line by default, as the GPU
 * renderer has them. The sheet's numbers set theirs closer, as an odometer's are.
 */
export class TickerView {
  private els = new Map<number, RunEl>()
  private seen = -1
  private px = 13

  constructor(
    private readonly host: HTMLElement,
    private readonly layer: HTMLElement,
    private readonly ticker: Ticker,
    private readonly pool: BloodSpringPool,
    private readonly pitch = LINE_EM,
  ) {
    this.px = parseFloat(getComputedStyle(host).fontSize) || 13
    // landing.css spaces a reel's digits by it.
    layer.style.setProperty("--bm-pitch", `${pitch}em`)
  }

  frame(): void {
    if (this.ticker.version !== this.seen) this.sync()
    const pool = this.pool
    const reelX = pool.x(this.ticker.reel)
    const reelV = pool.v(this.ticker.reel)
    const em = this.px
    for (const run of this.ticker.runs()) {
      const r = this.els.get(run.id)
      if (!r) continue
      const off = run.face - reelX
      const lift = run.lift >= 0 ? pool.x(run.lift) : 0
      const x = run.xTrack >= 0 ? pool.x(run.xTrack) : run.xStatic
      const alpha = run.alpha >= 0 ? Math.max(0, Math.min(1, pool.x(run.alpha))) : 1
      let speed = -reelV * FACE_EM * em
      let y = off * FACE_EM
      let inner = ""
      if (run.wheel >= 0) {
        const w = pool.x(run.wheel)
        const fl = Math.floor(w)
        if (fl !== r.floor) {
          r.floor = fl
          r.d0!.textContent = String(((fl % 10) + 10) % 10)
          r.d1!.textContent = String((((fl + 1) % 10) + 10) % 10)
        }
        inner = `translate3d(0,${fmt((lift - (w - fl)) * this.pitch)}em,0)`
        speed += ((run.lift >= 0 ? pool.v(run.lift) : 0) - pool.v(run.wheel)) * this.pitch * em
      } else {
        y += lift * LINE_EM
        if (run.lift >= 0) speed += pool.v(run.lift) * LINE_EM * em
      }
      const transform = `translate3d(${fmt(x)}ch,${fmt(y)}em,0)`
      if (transform !== r.transform) { r.el.style.transform = transform; r.transform = transform }
      if (r.reel && inner !== r.inner) { r.reel.style.transform = inner; r.inner = inner }
      const opacity = alpha >= 0.999 ? "" : alpha.toFixed(3)
      if (opacity !== r.opacity) { r.el.style.opacity = opacity; r.opacity = opacity }
      const blur = Math.min(BLUR_MAX, Math.abs(speed) * BLUR_PER_SPEED)
      const shadow = blur < 0.2 ? "" : `0 ${(blur / 2).toFixed(2)}px 0 var(--bm-smear), 0 ${(-blur / 2).toFixed(2)}px 0 var(--bm-smear)`
      if (shadow !== r.shadow) { r.el.style.textShadow = shadow; r.shadow = shadow }
    }
  }

  private sync(): void {
    this.seen = this.ticker.version
    const keep = new Set<number>()
    for (const run of this.ticker.runs()) {
      keep.add(run.id)
      if (!this.els.has(run.id)) this.els.set(run.id, this.make(run))
    }
    for (const [id, r] of this.els) {
      if (keep.has(id)) continue
      r.el.remove()
      this.els.delete(id)
    }
  }

  private make(run: Run): RunEl {
    const el = document.createElement("span")
    el.className = run.wheel >= 0 ? "bm-run bm-wheel" : "bm-run"
    el.dataset.align = this.ticker.align
    const r: RunEl = { el, floor: NaN, transform: "", inner: "", opacity: "", shadow: "" }
    if (run.wheel >= 0) {
      const reel = document.createElement("span")
      reel.className = "bm-reel"
      const d0 = document.createElement("span")
      const d1 = document.createElement("span")
      d1.className = "bm-next"
      reel.append(d0, d1)
      el.append(reel)
      Object.assign(r, { reel, d0, d1 })
    } else {
      el.textContent = run.text
    }
    this.layer.append(el)
    return r
  }

  dispose(): void {
    for (const r of this.els.values()) r.el.remove()
    this.els.clear()
    this.layer.style.removeProperty("--bm-pitch")
  }

  get hostEl(): HTMLElement { return this.host }
}

/** The CSS a ticker host needs; the host itself is `.bs-roll` from landing.css. */
export function rollHostClass(align: "left" | "right", extra = ""): string {
  return `bs-roll bs-roll-${align} bm-host${extra ? ` ${extra}` : ""}`
}

/**
 * A `.bs-roll` word (or number) driven by Blood: the same window, mask and spring as the
 * landing page's RollWord, with the motion stepped in wasm. Until the pool exists it shows the
 * text statically, so first paint and SSR match.
 */
export function BloodRoll({
  pool,
  value,
  dir,
  motion,
  delay = 0,
  align = "left",
  className = "",
}: {
  pool: BloodSpringPool | null
  value: string | NumVal
  dir: 1 | -1
  motion: MotionTokens
  delay?: number
  align?: "left" | "right"
  className?: string
}) {
  const hostRef = useRef<HTMLSpanElement>(null)
  const layerRef = useRef<HTMLSpanElement>(null)
  const viewRef = useRef<{ ticker: Ticker; view: TickerView } | null>(null)
  const text = typeof value === "string" ? value : value.n === undefined ? (value.text ?? "—") : `${value.prefix ?? ""}${value.n.toFixed(value.d ?? 0)}${value.suffix ?? ""}`
  const latest = useRef({ value, dir, motion, delay })
  latest.current = { value, dir, motion, delay }

  useLayoutEffect(() => {
    const host = hostRef.current
    const layer = layerRef.current
    if (!pool || !host || !layer) return
    const ticker = new Ticker(pool, align, latest.current.value, 0)
    const view = new TickerView(host, layer, ticker, pool)
    viewRef.current = { ticker, view }
    view.frame()
    host.dataset.live = ""
    const off = pool.onFrame(() => view.frame())
    return () => {
      off()
      view.dispose()
      ticker.dispose()
      viewRef.current = null
      delete host.dataset.live
    }
  }, [pool, align])

  useEffect(() => {
    const v = viewRef.current
    if (!v) return
    const cur = latest.current
    v.ticker.update(cur.value, cur.dir, cur.delay, cur.motion)
    v.view.frame()
  }, [text])

  return (
    <span ref={hostRef} className={rollHostClass(align, className)}>
      <span className="bs-roll-sizer" aria-hidden="true">{text}</span>
      <span className="bm-static" aria-hidden="true">{text}</span>
      <span ref={layerRef} className="bm-layer" aria-hidden="true" />
      <span className="bs-sr-only">{text}</span>
    </span>
  )
}