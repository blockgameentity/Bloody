/**
 * Act V of the requiem (bloodRequiem.ts): the page's crimson weeps, then it rains blood, then
 * time stops, and every drop goes home to its owner. One fixed, full-viewport canvas over the
 * page (pointer-events: none), in the site's own coarse crimson and wet highlight.
 *
 *   weep    drops swell on the bottom edges of crimson already on screen (the stamps, the hero
 *           drop, the chart's bars), hang on a neck, and let go.
 *   pour    up to 320–512 motion-streaked drops fall under gravity, splash on the top edges of
 *           headings, rules and bands, bead where they land, and strike the hero's ink when they
 *           splash on it (at most 2.4 strikes a second).
 *   freeze  on a bar line every drop stops where it is, its streak gathering into a bead.
 *   gather  every drop springs back to one owner: the hero drop if it is on screen, else the tip
 *           of Blood's own bar, and is counted as it arrives. A drop never leaves the screen to
 *           be lost: one that falls past the bottom rains again from the top, so every drop the
 *           page made is still there to come home.
 *   blot    letting go at any moment: each drop sinks and spreads into the paper and is gone.
 *
 * Drops live in fixed typed arrays in page coordinates, so they scroll with the page and the
 * frame loop allocates nothing.
 */

const RED = "#dc1f3a"
const WET = "#f46876"
const DRIED = "#8f1729"

const DEAD = 0, HANG = 1, FALL = 2, BEAD = 3, SPRAY = 4, FROZEN = 5, HOME = 6, BLOT = 7
const CAP = 720
const GRAVITY = 2400
const TERMINAL = 1700
const WIND = 26
/** The shutter: a falling drop is drawn as the path it covered in this many seconds. */
const SHUTTER = 0.016
const MAX_BEADS = 160
/** The hero's ink is struck at most this often. */
const INK_GAP_MS = 420
const ROW_H = 46
const BAR_HALF_H = 6

export interface RainHost {
  pulseInk(x: number, y: number, strength?: number): void
  /** The chart's live levels (its bars' lengths), if it is up. */
  meters(): Float32Array | null
}

interface Ledge { x0: number; x1: number; y: number; hero: boolean }

export class BloodRain {
  private readonly canvas: HTMLCanvasElement
  private readonly g: CanvasRenderingContext2D
  private readonly x = new Float32Array(CAP)
  private readonly y = new Float32Array(CAP)
  private readonly vx = new Float32Array(CAP)
  private readonly vy = new Float32Array(CAP)
  private readonly r = new Float32Array(CAP)
  private readonly t = new Float32Array(CAP)
  /** Hanging: the anchor and swell time. Going home: the delay before the spring lets go. */
  private readonly ax = new Float32Array(CAP)
  private readonly ay = new Float32Array(CAP)
  private readonly aux = new Float32Array(CAP)
  private readonly seed = new Float32Array(CAP)
  private readonly st = new Uint8Array(CAP)
  /** 1 for a drop the page owns (counted home), 0 for spray. */
  private readonly owned = new Uint8Array(CAP)
  private count = 0
  private beads = 0
  private raf = 0
  private last = 0
  private dpr = 1
  private w = 0
  private h = 0
  private weepFrom = Infinity
  private pourFrom = Infinity
  private freezeAt = Infinity
  private gatherAt = Infinity
  private gatherBy = Infinity
  private blotAt = Infinity
  private frozen = false
  private gathering = false
  private spawnDebt = 0
  private weepDebt = 0
  private ledges: Ledge[] = []
  private ledgesAt = 0
  private inkAt = 0
  private owner: [number, number] = [0, 0]
  private rings: number[] = []
  private onBlotted: (() => void) | null = null
  /** Drops the page made, and drops that came home. */
  spawned = 0
  returned = 0

  constructor(private readonly host: RainHost) {
    const c = document.createElement("canvas")
    c.setAttribute("aria-hidden", "true")
    c.dataset.requiem = "rain"
    c.style.cssText = "position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:30;"
    this.canvas = c
    this.g = c.getContext("2d")!
    for (let i = 0; i < CAP; i++) this.seed[i] = Math.random()
  }

  get mounted(): boolean { return this.canvas.isConnected }
  /** Drops still on the page (spray included). */
  get live(): number {
    let n = 0
    for (let i = 0; i < this.count; i++) if (this.st[i] !== DEAD) n++
    return n
  }

  mount(): void {
    if (this.canvas.isConnected) return
    document.body.appendChild(this.canvas)
    this.resize()
    window.addEventListener("resize", this.resize)
    this.last = performance.now()
    this.raf = requestAnimationFrame(this.frame)
  }

  /** From perf time `at`, the crimson on screen begins to weep. */
  weep(at: number): void { this.weepFrom = at }
  /** From `at`, it rains. */
  pour(at: number): void { this.pourFrom = at; this.ledgesAt = 0 }
  /** At `at`, everything stops where it is. */
  freeze(at: number): void { this.freezeAt = at }
  /** At `at`, every drop springs home; by `by`, every one is home. */
  gather(at: number, by: number): void { this.gatherAt = at; this.gatherBy = by }

  /** Let go: every drop sinks into the paper, then the canvas goes; `done` after. */
  blot(done?: () => void): void {
    if (!this.canvas.isConnected) { done?.(); return }
    if (this.blotAt !== Infinity) return
    this.onBlotted = done ?? null
    const now = performance.now() / 1000
    this.blotAt = now
    for (let i = 0; i < this.count; i++) {
      if (this.st[i] === DEAD) continue
      this.st[i] = BLOT
      this.t[i] = now
      this.vx[i]! *= 0.15
      this.vy[i] = Math.max(this.vy[i]!, 0) * 0.25 + 260
    }
  }

  /** Gone now: the canvas, the loop, every drop. */
  destroy(): void {
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = 0
    window.removeEventListener("resize", this.resize)
    this.canvas.remove()
    this.count = 0
    const done = this.onBlotted
    this.onBlotted = null
    done?.()
  }

  private readonly resize = () => {
    this.dpr = Math.min(2, window.devicePixelRatio || 1)
    this.w = window.innerWidth
    this.h = window.innerHeight
    this.canvas.width = Math.round(this.w * this.dpr)
    this.canvas.height = Math.round(this.h * this.dpr)
    this.ledgesAt = 0
  }

  /* ---------------------------------------------------------------- the page as weather */

  private refreshLedges(now: number): void {
    this.ledgesAt = now
    const sx = window.scrollX, sy = window.scrollY
    const hero = document.querySelector(".ink-field")?.getBoundingClientRect()
    const out: Ledge[] = []
    for (const el of document.querySelectorAll("h2, h3, hr, dt, .bs-stamp, .bs-band, .bs-install-bar, .bs-canvas-layer, .bs-charts-head, .bs-footer, .bs-lockup, .bs-hero-lead")) {
      const b = el.getBoundingClientRect()
      if (b.width < 40 || b.bottom < -this.h || b.top > this.h * 2) continue
      const isHero = hero ? b.top >= hero.top - 4 && b.top <= hero.bottom && b.left < hero.right && b.right > hero.left : false
      out.push({ x0: b.left + sx, x1: b.right + sx, y: b.top + sy, hero: isHero })
    }
    this.ledges = out
  }

  /** A point on the bottom edge of some crimson on screen, in page coordinates. */
  private weepSource(): [number, number] | null {
    const sx = window.scrollX, sy = window.scrollY
    const picks: [number, number][] = []
    const seen = (b: DOMRect) => b.width > 0 && b.bottom > 0 && b.bottom < this.h
    for (const el of document.querySelectorAll(".bs-stamp, .rd-ink-bar")) {
      const b = el.getBoundingClientRect()
      if (seen(b)) picks.push([b.left + sx + 3 + Math.random() * Math.max(0, b.width - 6), b.bottom + sy])
    }
    const drop = document.querySelector(".bs-lockup-drop")?.getBoundingClientRect()
    if (drop && seen(drop)) for (let k = 0; k < 3; k++) picks.push([drop.left + sx + drop.width * (0.42 + Math.random() * 0.16), drop.bottom + sy - drop.height * 0.04])
    const bars = document.querySelector(".bs-canvas-layer")?.getBoundingClientRect()
    const lv = this.host.meters()
    if (bars && seen(bars)) {
      for (let row = 0; row < 6; row++) {
        const y = bars.top + (row + 0.5) * ROW_H + BAR_HALF_H
        if (y > bars.bottom || y < 0 || y > this.h) continue
        const len = bars.width * Math.max(0.08, Math.min(1, lv?.[row] ?? 0.4))
        picks.push([bars.left + sx + Math.random() * len, y + sy])
      }
    }
    return picks.length ? picks[Math.floor(Math.random() * picks.length)]! : null
  }

  private add(st: number, x: number, y: number, vx: number, vy: number, r: number, own: boolean, now: number): number {
    let i = -1
    for (let k = 0; k < this.count; k++) if (this.st[k] === DEAD) { i = k; break }
    if (i < 0) {
      if (this.count >= CAP) return -1
      i = this.count++
    }
    this.st[i] = st
    this.x[i] = x; this.y[i] = y; this.vx[i] = vx; this.vy[i] = vy; this.r[i] = r; this.t[i] = now
    this.owned[i] = own ? 1 : 0
    if (own) this.spawned++
    return i
  }

  /** Bring home at once any drop still on its way: by the verdict, every one is home. */
  settle(): void {
    for (let i = 0; i < this.count; i++) {
      if (this.st[i] === DEAD) continue
      if (this.owned[i]) this.returned++
      this.st[i] = DEAD
    }
  }

  private owned_live(): number {
    let n = 0
    for (let i = 0; i < this.count; i++) if (this.owned[i] && this.st[i] !== DEAD) n++
    return n
  }

  /** Where the drops go home: the hero drop if it is on screen, else Blood's bar tip. Client coordinates. */
  private findOwner(): [number, number] {
    const on = (b: DOMRect | undefined) => b && b.width > 0 && b.bottom > 0 && b.top < this.h
    const drop = document.querySelector(".bs-lockup-drop")?.getBoundingClientRect()
    if (on(drop)) return [drop!.left + drop!.width / 2, drop!.top + drop!.height * 0.62]
    const bars = document.querySelector(".bs-canvas-layer")?.getBoundingClientRect()
    if (on(bars)) {
      const lv = this.host.meters()?.[0] ?? 0.5
      return [bars!.left + bars!.width * Math.max(0.12, Math.min(1, lv)), bars!.top + ROW_H / 2]
    }
    const dot = document.querySelector(".bs-corner-groove")?.getBoundingClientRect()
    if (on(dot)) return [dot!.left + dot!.width / 2, dot!.top + dot!.height / 2]
    return [this.w / 2, this.h * 0.4]
  }

  /* ---------------------------------------------------------------- the loop */

  private readonly frame = (ms: number) => {
    this.raf = requestAnimationFrame(this.frame)
    const now = ms / 1000
    const dt = Math.min(0.05, Math.max(0, (ms - this.last) / 1000))
    this.last = ms
    const perf = performance.now()
    if (this.blotAt === Infinity) {
      if (!this.frozen && perf >= this.freezeAt) this.doFreeze(now)
      if (!this.gathering && perf >= this.gatherAt) this.doGather(now)
      if (!this.frozen) this.spawn(perf, now, dt)
    }
    if (!this.frozen && perf - this.ledgesAt > 1000 && perf >= this.pourFrom) this.refreshLedges(perf)
    this.step(now, dt, perf)
    this.draw(now)
    if (this.blotAt !== Infinity && now - this.blotAt > 0.62) this.destroy()
  }

  private spawn(perf: number, now: number, dt: number): void {
    const sx = window.scrollX, sy = window.scrollY
    if (perf >= this.weepFrom) {
      // A slow weep, quickening until the rain comes, and a trickle under it after.
      const k = Math.min(1, (perf - this.weepFrom) / 3900)
      const rate = perf >= this.pourFrom ? 4 : 5 + 12 * k
      this.weepDebt += rate * dt
      while (this.weepDebt >= 1) {
        this.weepDebt--
        const at = this.weepSource()
        if (!at) continue
        const i = this.add(HANG, at[0], at[1], 0, 0, 0, true, now)
        if (i < 0) break
        this.ax[i] = at[0]; this.ay[i] = at[1]
        this.aux[i] = 0.7 + Math.random() * 0.9
        this.r[i] = 2 + Math.random() * 2.4
      }
    }
    if (perf >= this.pourFrom) {
      const cap = Math.max(320, Math.min(512, Math.round((this.w * this.h) / 2600)))
      const k = Math.min(1, (perf - this.pourFrom) / 3900)
      this.spawnDebt += (60 + 360 * k * k * (3 - 2 * k)) * dt
      while (this.spawnDebt >= 1) {
        this.spawnDebt--
        if (this.owned_live() >= cap) { this.spawnDebt = 0; break }
        const r = 0.9 + Math.random() ** 2 * 2.2
        if (this.add(FALL, sx - 40 + Math.random() * (this.w + 80), sy - 10 - Math.random() * this.h * 0.3, WIND, 450 + Math.random() * 550, r, true, now) < 0) break
      }
    }
  }

  private doFreeze(now: number): void {
    this.frozen = true
    for (let i = 0; i < this.count; i++) {
      const s = this.st[i]!
      if (s === DEAD) continue
      if (s === HANG) {
        // A hanging drop freezes as its bulb, where it is drawn now.
        const p = Math.min(1, (now - this.t[i]!) / this.aux[i]!)
        this.y[i] = this.ay[i]! + this.r[i]! * (0.4 + 1.6 * p)
        this.r[i] = Math.max(0.8, this.r[i]! * p * p * (3 - 2 * p))
        this.aux[i] = 0
      } else if (s === BEAD) {
        this.y[i]! -= this.r[i]! * 0.8
        this.aux[i] = 0
      } else {
        // Keep the streak's length a moment, so it can gather into the bead.
        this.aux[i] = s === FALL || s === SPRAY ? Math.hypot(this.vx[i]!, this.vy[i]!) * SHUTTER : 0
      }
      this.st[i] = FROZEN
      this.t[i] = now
    }
  }

  private doGather(now: number): void {
    this.gathering = true
    if (!this.frozen) this.doFreeze(now)
    const [ox, oy] = this.findOwner()
    const sx = window.scrollX, sy = window.scrollY
    this.owner = [ox + sx, oy + sy]
    let far = 1
    for (let i = 0; i < this.count; i++) if (this.st[i] !== DEAD) far = Math.max(far, Math.hypot(this.x[i]! - this.owner[0], this.y[i]! - this.owner[1]))
    for (let i = 0; i < this.count; i++) {
      if (this.st[i] === DEAD) continue
      const d = Math.hypot(this.x[i]! - this.owner[0], this.y[i]! - this.owner[1])
      this.st[i] = HOME
      this.t[i] = now
      this.vx[i] = 0
      this.vy[i] = 0
      this.aux[i] = 0.04 + 0.55 * (d / far) + this.seed[i]! * 0.08
    }
  }

  private step(now: number, dt: number, perf: number): void {
    const sy = window.scrollY
    const bottom = sy + this.h + 40
    const ledges = this.ledges
    if (this.gathering) {
      const [ox, oy] = this.findOwner()
      this.owner = [ox + window.scrollX, oy + sy]
    }
    const force = perf >= this.gatherBy
    let gulped = 0
    for (let i = 0; i < this.count; i++) {
      const s = this.st[i]!
      if (s === DEAD || s === FROZEN || s === BEAD) continue
      if (s === HANG) {
        if ((now - this.t[i]!) / this.aux[i]! >= 1) {
          this.st[i] = FALL
          this.y[i] = this.ay[i]! + this.r[i]! * 2
          this.vy[i] = 40
          this.vx[i] = 0
        }
        continue
      }
      if (s === HOME) {
        const tt = now - this.t[i]! - this.aux[i]!
        if (tt < 0) continue
        // A spring a little under critical: each drop overshoots its owner a hair, then is home.
        const dx = this.owner[0] - this.x[i]!, dy = this.owner[1] - this.y[i]!
        const w = 15, z = 0.58
        const sub = Math.ceil(dt / (1 / 120))
        const h = dt / sub
        for (let k = 0; k < sub; k++) {
          this.vx[i]! += (w * w * (this.owner[0] - this.x[i]!) - 2 * z * w * this.vx[i]!) * h
          this.vy[i]! += (w * w * (this.owner[1] - this.y[i]!) - 2 * z * w * this.vy[i]!) * h
          this.x[i]! += this.vx[i]! * h
          this.y[i]! += this.vy[i]! * h
        }
        const near = Math.hypot(dx, dy) < 3 + this.r[i]! && Math.hypot(this.vx[i]!, this.vy[i]!) < 420
        if (near || tt > 1.15 || force) {
          this.st[i] = DEAD
          if (this.owned[i]) { this.returned++; gulped++ }
        }
        continue
      }
      // Falling, spraying or sinking: gravity and a little wind.
      const g = s === BLOT ? GRAVITY * 1.6 : GRAVITY
      this.vy[i] = Math.min(TERMINAL, this.vy[i]! + g * dt)
      if (s !== BLOT) this.vx[i]! += (WIND - this.vx[i]!) * Math.min(1, dt * 0.5)
      const py = this.y[i]!
      this.x[i]! += this.vx[i]! * dt
      this.y[i]! += this.vy[i]! * dt
      if (s === BLOT) continue
      if (s === SPRAY) {
        if (now - this.t[i]! > 0.5 + this.seed[i]! * 0.4 || this.y[i]! > bottom) this.st[i] = DEAD
        continue
      }
      // A drop past the bottom of the screen rains again from the top: it is never lost.
      if (this.y[i]! > bottom) {
        this.y[i] = sy - 10 - Math.random() * 60
        this.x[i] = window.scrollX - 40 + Math.random() * (this.w + 80)
        this.vy[i] = 450 + Math.random() * 400
        continue
      }
      const x = this.x[i]!, y = this.y[i]!
      for (let k = 0; k < ledges.length; k++) {
        const L = ledges[k]!
        if (py > L.y || y <= L.y || x < L.x0 || x > L.x1) continue
        this.land(i, L, now, perf)
        break
      }
    }
    if (gulped > 0) {
      this.rings.push(now)
      if (perf - this.inkAt > INK_GAP_MS) {
        this.inkAt = perf
        this.host.pulseInk(this.owner[0] - window.scrollX, this.owner[1] - sy, Math.min(1.3, 0.5 + gulped * 0.04))
      }
    }
  }

  /** Drop `i` meets ledge `L`: it beads, or it bursts and rains again with its spray left behind. */
  private land(i: number, L: Ledge, now: number, perf: number): void {
    const v = this.vy[i]!
    const x = this.x[i]!
    if (this.beads < MAX_BEADS && (v < 220 || this.seed[i]! < 0.32)) {
      this.st[i] = BEAD
      this.y[i] = L.y
      this.r[i] = Math.max(1.4, this.r[i]! * 1.08)
      this.beads++
      return
    }
    const n = 2 + Math.floor(this.seed[i]! * 3)
    for (let k = 0; k < n; k++) {
      const j = this.add(SPRAY, x, L.y - 1, (Math.random() * 2 - 1) * 150, -(0.16 + Math.random() * 0.18) * v, this.r[i]! * (0.4 + Math.random() * 0.25), false, now)
      if (j < 0) break
    }
    if (L.hero && perf - this.inkAt > INK_GAP_MS) {
      this.inkAt = perf
      this.host.pulseInk(x - window.scrollX, L.y - window.scrollY, 0.45 + Math.random() * 0.35)
    }
    this.y[i] = window.scrollY - 10 - Math.random() * 80
    this.x[i] = window.scrollX - 40 + Math.random() * (this.w + 80)
    this.vy[i] = 450 + Math.random() * 400
  }

  /* ---------------------------------------------------------------- the ink */

  private draw(now: number): void {
    const g = this.g
    const ox = window.scrollX, oy = window.scrollY
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    g.clearRect(0, 0, this.w, this.h)
    const vis = (y: number) => y - oy > -60 && y - oy < this.h + 60

    // Streaks: falling drops drawn as the path they covered, in three widths.
    g.lineCap = "round"
    g.strokeStyle = RED
    for (const [lo, hi, width] of [[0, 1.6, 1.5], [1.6, 2.4, 2.4], [2.4, 9, 3.4]] as const) {
      g.beginPath()
      g.lineWidth = width
      let any = false
      for (let i = 0; i < this.count; i++) {
        const s = this.st[i]!
        const r = this.r[i]!
        if (r < lo || r >= hi || !vis(this.y[i]!)) continue
        let len = 0
        if (s === FALL || s === SPRAY) len = SHUTTER
        else if (s === FROZEN && this.aux[i]! > 0) {
          const k = 1 - Math.min(1, (now - this.t[i]!) / 0.09)
          if (k <= 0) continue
          const sp = Math.hypot(this.vx[i]!, this.vy[i]!) || 1
          const x = this.x[i]! - ox, y = this.y[i]! - oy
          g.moveTo(x - (this.vx[i]! / sp) * this.aux[i]! * k, y - (this.vy[i]! / sp) * this.aux[i]! * k)
          g.lineTo(x, y)
          any = true
          continue
        } else continue
        const x = this.x[i]! - ox, y = this.y[i]! - oy
        g.moveTo(x - this.vx[i]! * len, y - Math.max(2, this.vy[i]! * len))
        g.lineTo(x, y)
        any = true
      }
      if (any) g.stroke()
    }

    // Bodies: hanging drops with their necks, beads, the frozen, the homeward.
    g.fillStyle = RED
    g.beginPath()
    for (let i = 0; i < this.count; i++) {
      const s = this.st[i]!
      if (s === DEAD || s === BLOT || !vis(this.y[i]!)) continue
      const x = this.x[i]! - ox
      let y = this.y[i]! - oy
      let r = this.r[i]!
      if (s === HANG) {
        const p = Math.min(1, (now - this.t[i]!) / this.aux[i]!)
        const e = p * p * (3 - 2 * p)
        r = Math.max(0.6, r * e)
        const ay = this.ay[i]! - oy
        y = ay + this.r[i]! * (0.4 + 1.6 * p)
        const nw = Math.max(0.8, r * 0.55)
        g.moveTo(x - nw, ay)
        g.lineTo(x + nw, ay)
        g.lineTo(x + r * 0.7, y)
        g.lineTo(x - r * 0.7, y)
        g.closePath()
      } else if (s === BEAD) {
        g.moveTo(x + r * 1.3, y - r * 0.8)
        g.ellipse(x, y - r * 0.8, r * 1.3, r * 0.85, 0, 0, Math.PI * 2)
        continue
      } else if (s === FROZEN || s === HOME) {
        r *= 1.12
        if (s === HOME) {
          // Homeward drops stretch a little along their flight.
          const sp = Math.hypot(this.vx[i]!, this.vy[i]!)
          if (sp > 60) {
            const k = Math.min(3, sp / 900) * r
            g.moveTo(x, y)
            g.ellipse(x, y, r + k, r, Math.atan2(this.vy[i]!, this.vx[i]!), 0, Math.PI * 2)
            continue
          }
        }
      } else if (s === SPRAY) {
        r *= 0.9
      }
      g.moveTo(x + r, y)
      g.arc(x, y, r, 0, Math.PI * 2)
    }
    g.fill()

    // Sinking into the paper: spreading, drying, fading.
    if (this.blotAt !== Infinity) {
      for (let i = 0; i < this.count; i++) {
        if (this.st[i] !== BLOT || !vis(this.y[i]!)) continue
        const p = Math.min(1, (now - this.t[i]!) / 0.45)
        g.globalAlpha = 1 - p
        g.fillStyle = p > 0.4 ? DRIED : RED
        g.beginPath()
        const r = this.r[i]! * (1 + 1.4 * p)
        g.ellipse(this.x[i]! - ox, this.y[i]! - oy, r * 1.2, r * (1 - 0.45 * p), 0, 0, Math.PI * 2)
        g.fill()
      }
      g.globalAlpha = 1
    }

    // The wet glint on every drop; frozen ones glisten, each on its own breath.
    for (const bright of [true, false]) {
      g.fillStyle = WET
      g.globalAlpha = bright ? 0.95 : 0.5
      g.beginPath()
      for (let i = 0; i < this.count; i++) {
        const s = this.st[i]!
        if (s === DEAD || s === BLOT || s === SPRAY || !vis(this.y[i]!)) continue
        let r = this.r[i]!
        if (r < 1.2) continue
        const tw = s === FROZEN ? Math.sin(now * 3.1 + this.seed[i]! * 6.283) > 0 : true
        if (tw !== bright) continue
        const x = this.x[i]! - ox
        let y = this.y[i]! - oy
        if (s === HANG) {
          const p = Math.min(1, (now - this.t[i]!) / this.aux[i]!)
          r *= p * p * (3 - 2 * p)
          y = this.ay[i]! - oy + this.r[i]! * (0.4 + 1.6 * p)
        } else if (s === BEAD) {
          y -= r * 0.8
        } else if (s === FROZEN || s === HOME) {
          r *= 1.12
        }
        const hr = r * 0.36
        g.moveTo(x - r * 0.32 + hr, y - r * 0.38)
        g.arc(x - r * 0.32, y - r * 0.38, hr, 0, Math.PI * 2)
      }
      g.fill()
    }
    g.globalAlpha = 1

    // The owner drinking: a ring for every gulp.
    if (this.rings.length) {
      this.rings = this.rings.filter(t => now - t < 0.5)
      g.strokeStyle = WET
      g.lineWidth = 1.5
      for (const t of this.rings) {
        const p = (now - t) / 0.5
        g.globalAlpha = 0.5 * (1 - p)
        g.beginPath()
        g.arc(this.owner[0] - ox, this.owner[1] - oy, 6 + 22 * p, 0, Math.PI * 2)
        g.stroke()
      }
      g.globalAlpha = 1
    }
  }
}