import { groovePlaying } from "./bloodGroove"

// Up and down go to the previous or next section, and left and right then work that
// section's tabs (BenchCharts listens for "blood-section"). The page rides one spring,
// so a second press mid-scroll carries on from the current speed.
const rate = 13
const gap = 70 // .bs-band's scroll margin

export function jumps() {
  const still = matchMedia("(prefers-reduced-motion: reduce)")
  let raf = 0, last = 0, y = 0, v = 0, goal = 0, tabbed = false, pressed = 0, place = -1

  function stop() { cancelAnimationFrame(raf); raf = 0; v = 0 }
  function frame(now: number) {
    if (still.matches) { stop(); scrollTo({top:goal, behavior:"instant"}); return }
    const dt = Math.min(.04, Math.max(0, (now-last)/1000)), d = y-goal, k = v+rate*d, decay = Math.exp(-rate*dt)
    last = Math.max(last, now)
    y = goal+(d+k*dt)*decay
    v = (v-rate*k*dt)*decay
    const done = Math.abs(y-goal) < .4 && Math.abs(v) < 8
    scrollTo({top:done ? goal : y, behavior:"instant"})
    if (done) stop(); else raf = requestAnimationFrame(frame)
  }
  function glide(to: number) {
    goal = to
    if (still.matches) { stop(); scrollTo({top:goal, behavior:"instant"}); return }
    if (raf) return
    y = scrollY; v = 0; last = performance.now()
    raf = requestAnimationFrame(frame)
  }
  function take(section: HTMLElement) {
    dispatchEvent(new CustomEvent("blood-section", {detail:section}))
    const old = document.activeElement
    if (!(old instanceof HTMLElement || old instanceof SVGElement) || old === document.body || section.contains(old)) return
    const tab = tabbed ? section.querySelector<HTMLElement>('[role=tab][aria-selected=true]') : null
    if (tab) { tab.focus({preventScroll:true}); return }
    if (!section.hasAttribute("tabindex")) section.tabIndex = -1
    section.focus({preventScroll:true})
  }
  function key(e: KeyboardEvent) {
    if (e.key === "Tab") { tabbed = true; return }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp" || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return
    const at = e.target instanceof HTMLElement || e.target instanceof SVGElement ? e.target : null
    if (at?.closest("input,textarea")) return
    // Someone who tabbed to a control is steering it, except while the song is playing.
    if (tabbed && !groovePlaying() && at?.closest("[role=slider],[role=radio],[role=img],svg [role=button],canvas[role=button],.draggable-star")) return
    e.preventDefault()
    e.stopPropagation()
    if (e.repeat && performance.now()-pressed < 260) return
    const down = e.key === "ArrowDown", from = raf ? goal : scrollY
    const end = document.documentElement.scrollHeight-innerHeight
    const stops = Array.from(document.querySelectorAll<HTMLElement>("main > .bs-hero, main > section"), (section,i) =>
      ({section, y:i ? Math.min(end, Math.round(section.getBoundingClientRect().top+scrollY-gap)) : 0}))
    const last = stops[stops.length-1]
    if (!last) return
    if (end > last.y+4) stops.push({section:last.section, y:end})
    // On a tall screen the last sections share one scroll position, so count from the last stop.
    const known = stops[place]
    const next = known && (raf || Math.abs(known.y-from) < 4) ? place+(down ? 1 : -1)
      : down ? stops.findIndex(s => s.y > from+4) : stops.filter(s => s.y < from-4).length-1
    const to = stops[next]
    if (!to) return
    place = next
    pressed = performance.now()
    take(to.section)
    glide(to.y)
  }
  const free = () => { place = -1; stop() }
  const pointer = () => { tabbed = false; free() }
  addEventListener("keydown", key, true)
  addEventListener("pointerdown", pointer, {capture:true, passive:true})
  addEventListener("wheel", free, {passive:true})
  addEventListener("touchstart", free, {passive:true})
  const onMotion = () => { if (still.matches && raf) { stop(); scrollTo({top:goal, behavior:"instant"}) } }
  still.addEventListener("change", onMotion)
  return () => {
    stop()
    still.removeEventListener("change", onMotion)
    removeEventListener("keydown", key, true)
    removeEventListener("pointerdown", pointer, true)
    removeEventListener("wheel", free)
    removeEventListener("touchstart", free)
  }
}
