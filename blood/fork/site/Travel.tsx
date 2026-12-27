import {Children, useLayoutEffect, useRef, useState, type ReactNode} from "react"
import {advance} from "./Spring"

const motion = matchMedia("(prefers-reduced-motion: reduce)")

// Each property owns its position and velocity for the lifetime of the view.
// A new destination cancels the pending frame, not the spring.
export function useTravel(target: number, paint: (x: number) => void, direct: boolean | "follow" = false, duration = .4, fade = false) {
  const state = useRef({x: target, v: 0})
  const previous = useRef(target)
  const draw = useRef(paint)
  const clock = useRef(0)
  useLayoutEffect(() => { draw.current = paint })
  useLayoutEffect(() => {
    if (direct === "follow") state.current.x += target - previous.current
    previous.current = target
    // A drag can retarget on every frame. Carry the clock over so the spring keeps moving.
    const start = performance.now()
    let frame = 0, last = clock.current || start
    function tick(now: number) {
      const {x, v} = state.current
      const reduced = motion.matches
      const dt = Math.max(0, Math.min(32, now - last)) / 1000
      last = clock.current = Math.max(now, last)
      const next = advance(x, v, target, dt, reduced && fade ? .18 : duration)
      if (direct === true || (reduced && !fade) || (Math.abs(next.x - target) < .0005 && Math.abs(next.v) < .008)) {
        state.current = {x: target, v: 0}
        clock.current = 0
      } else {
        state.current = next
        frame = requestAnimationFrame(tick)
      }
      draw.current(state.current.x)
    }
    tick(start)
    return () => cancelAnimationFrame(frame)
  }, [target, direct, duration, fade])
  return state
}

export function usePosition(target: number, direct = false, duration = .4) {
  const [value, set] = useState(target)
  useTravel(target, set, direct, duration)
  return value
}

type Change = "page" | "replace" | "roll"

// Two texts in one place are unreadable together. The old one leaves before
// the new one arrives, and a quick third click never shows the one between.
const reveal = (a: number) => motion.matches ? a : Math.max(0, a-.5)*2

// A jump over a tab changes its side without ever revealing it. Opacity and
// position are independent; both reverse from their current velocity.
export function useLayer<T extends HTMLElement>(offset: number, change: Change = "page") {
  const ref = useRef<T>(null)
  const hidden = useRef(!!offset)
  const roll = change === "roll", replace = change === "replace"
  // Changing sides while hidden must not carry momentum into a later entry.
  useTravel(replace ? 0 : Math.sign(offset), d => {
    if (!ref.current || replace) return
    ref.current.style.transform = motion.matches || !d ? "" : roll
      ? `translate3d(0,${d * 100}%,0)` : `translate3d(${d * 24}px,0,0)`
  }, !!offset && hidden.current, roll ? .45 : .3)
  useTravel(Number(!offset), amount => {
    const el = ref.current
    if (!el) return
    const a = Math.min(1, Math.max(0, amount))
    hidden.current = !a
    const soft = replace && !motion.matches && a > 0 && a < .995
    el.style.opacity = String(roll && !motion.matches ? Math.min(1, a*3.2) : reveal(a))
    el.style.visibility = a ? "" : "hidden"
    if (replace) {
      el.style.transform = soft ? `scale(${.96 + .04*a})` : ""
      el.style.filter = soft ? `blur(${(1-a)*4}px)` : ""
    }
  }, false, roll ? .45 : offset ? .25 : .3, true)
  return ref
}

export function Scene({offset, children, change = "page"}: {offset: number, children: ReactNode, change?: Change}) {
  const ref = useLayer<HTMLDivElement>(offset, change)
  return <div className="ink-scene" ref={ref} aria-hidden={!!offset} inert={!!offset}>{children}</div>
}

// Intrinsic grid sizing reserves the tallest alternative, including wrapped
// lines on phones. Each alternative stays mounted and keeps its own inputs.
export function Pages({index, children, change, className="ink-pages"}: {index:number, children:ReactNode, change?:Change, className?:string}) {
  return <div className={className}>{Children.map(children, (node, i) =>
    <Scene offset={i-index} change={change}>{node}</Scene>
  )}</div>
}