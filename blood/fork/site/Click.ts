import {cuedRecently, playSfx, sfxAudible, sfxContext} from "./bloodSfx"
import {air as playAir, noiseBuffer, swell as makeSwell, tone as playTone} from "./SfxVoice"

// Every plain press is the soft paper press (bloodSfx.ts). The Star on GitHub link
// next to the install box gets a slightly brighter one.
const STAR = ".star-link,.start-github[href=\"https://github.com/anomalyco/blood\"]"

const swell = (ac: AudioContext, peak: number, attack: number, length: number) =>
  makeSwell(ac, ac.destination, ac.currentTime, peak, attack, length)
const tone = (ac: AudioContext, from: number, to: number, out: AudioNode, length: number) =>
  playTone(ac, out, ac.currentTime, from, to, length, .02)
const air = (ac: AudioContext, from: number, to: number, q: number, out: AudioNode, length: number) => {
  const buf = noiseBuffer(ac, 1)
  playAir(ac, out, ac.currentTime, from, to, q, length, Math.random()*.4, buf, .02)
}

/** The camera moving through the sky: up when it closes in, down when it backs away. */
export function whoosh(steps: number) {
  if (!steps || !sfxAudible()) return
  const ac = sfxContext()
  if (!ac) return
  const away = steps > 0, far = 1 + .3*(Math.abs(steps)-1)
  air(ac, away ? 1300 : 260, away ? 220 : 1500*far, 1.3, swell(ac, .09, .13, .5), .5)
  tone(ac, away ? 174 : 87, away ? 65 : 174, swell(ac, .08, .1, .5), .5)
}

/** One listener covers every button on the page that has no sound of its own. */
export function clicks() {
  let x = 0, y = 0
  const down = (e: PointerEvent) => { x = e.clientX; y = e.clientY }
  const up = (e: MouseEvent) => {
    if (!(e.target instanceof Element) || cuedRecently()) return
    if (e.detail && Math.hypot(e.clientX-x, e.clientY-y) > 5) return
    const hit = e.target.closest("button,[role=button],a")
    if (hit && !hit.closest(".bs-command,.bs-lockup,.liquid,.ui-controls,[disabled],[role=slider]")) playSfx(hit.closest(STAR) ? "star" : "tick")
  }
  document.addEventListener("pointerdown", down, {passive:true})
  document.addEventListener("click", up)
  return () => { document.removeEventListener("pointerdown", down); document.removeEventListener("click", up) }
}
