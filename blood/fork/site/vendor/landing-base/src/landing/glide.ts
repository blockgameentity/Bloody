import type { BloodSpringPool, SpringSpec } from "./bloodMotion"

/*
 * The page's one scroll glide: the window's scroll position on a Blood spring, for a step
 * between sections with the keyboard and a click in the index. There is one at a time; a new
 * target takes over the one in flight with its velocity, and a hand on the wheel or the screen
 * stops it (useSectionKeys listens for those). Under reduced motion it is a jump.
 */

const SCROLL_SPRING: SpringSpec = { duration: 0.44, bounce: 0 }

let bank: BloodSpringPool | null = null
let track = -1
let off: (() => void) | null = null
let jsRaf = 0

/** Stop the glide where it is. */
export function stopGlide(): void {
  if (off) { off(); off = null }
  if (track >= 0 && bank) bank.free(track)
  track = -1
  bank = null
  if (jsRaf) { cancelAnimationFrame(jsRaf); jsRaf = 0 }
}

/** Glide the window to scrollY `targetY`, on `pool` when the page has it. */
export function glideTo(pool: BloodSpringPool | null, targetY: number): void {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches
  if (reduced || Math.abs(targetY - window.scrollY) < 2) {
    stopGlide()
    window.scrollTo({ top: targetY, behavior: "auto" })
    return
  }
  if (pool) {
    if (track < 0 || bank !== pool) {
      stopGlide()
      bank = pool
      track = pool.alloc(window.scrollY, 0.5)
      off = pool.onFrame(p => {
        if (track < 0) return
        window.scrollTo({ top: p.x(track), behavior: "instant" })
        if (!p.moving(track)) {
          window.scrollTo({ top: p.target(track), behavior: "instant" })
          stopGlide()
        }
      })
    }
    pool.set(track, targetY, SCROLL_SPRING)
    return
  }
  // The same critically damped curve in JS, until the wasm bank has loaded.
  stopGlide()
  const startY = window.scrollY
  const w = (2 * Math.PI) / SCROLL_SPRING.duration
  const t0 = performance.now() / 1000
  const step = () => {
    const t = performance.now() / 1000 - t0
    const k = 1 - (1 + w * t) * Math.exp(-w * t)
    if (k > 0.999) { window.scrollTo({ top: targetY, behavior: "instant" }); jsRaf = 0; return }
    window.scrollTo({ top: startY + (targetY - startY) * k, behavior: "instant" })
    jsRaf = requestAnimationFrame(step)
  }
  jsRaf = requestAnimationFrame(step)
}