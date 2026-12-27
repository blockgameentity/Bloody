/**
 * The Requiem Audition Lab's whole-page stage (dev-only, `/requiem-lab`): what the page itself does
 * while a variation (requiemVariations.ts) plays. The audio drives it through `onPhase` and `onBeat`
 * (requiemLabTypes.ts); everything here is light and ink over the page, never its layout.
 *
 * All of the ink is printed by requiemGpu.ts (WebGPU, or WebGL2 where there is none) in the
 * sheet's own material: the #0a0a0a ground, two wines, one spot crimson, bone for pinpoints, every
 * tone a hard dither. The hero's drop is the only light: halos, wavefronts and all three finales
 * start at it and go back into it. This file keeps the physics, the score and the page.
 *
 *   lockin      the drop starts to breathe with the kick and takes a stippled halo.
 *   doubletime  2x overdrive: a double wavefront and a crimson flash off the drop with a camera kick,
 *               a twin wavefront and a halo throb on every kick, embers streaming up the viewport
 *               twice as thick as the storm's (faster every bar, through the choir and the storm),
 *               the page shaken on the snares, and from bar 6 the hero's words come a hair off
 *               their lines. The headings and lockup knocked a few pixels off register on every
 *               kick and snare, and every number on the sheet spins on an
 *               odometer into the hex of its hash (`21.50 ms` → `9f.3c ms`, same width, nothing
 *               reflows). Heavy hits glitch a few runs of characters for a tenth of a second.
 *               In bar 6 gravity weakens and buoyancy lifts the lightest words off their lines.
 *   choir       wine fog gathers overhead, fine motes rise, and gravity is cut: from the top of the
 *               page down, a buoyant impulse frees every word, and each drifts on its own inertia,
 *               mass and spin through thin air, bouncing softly off the viewport, the lockup and
 *               each other; every kick is a shockwave out of the drop (`Levitation`, a rigid-body
 *               simulation, nothing choreographed). They never come down until the verdict.
 *   rain        rain as needles: three depths of hair-thin streaks, each a hard head and a
 *               shutter's worth of tail that thins into stipple, falling clean through the sheet
 *               behind the floating type (it lands on nothing). On the big snares and bells,
 *               lightning: a forked bolt down from the top of the viewport (forks on forks from
 *               overdrive, the ink field flashing down its stem), a bone hairline in a
 *               tight stippled crimson corona, struck twice and gone inside a quarter second,
 *               and with it the darkroom flash, a backlight behind the fog that rims every
 *               billow. The words stay up, dragged by the storm's draft and blasted aside by every
 *               bolt. Bar 14 (overdrive): more rain (to 1,600 needles), a harder slant, more
 *               glitching, more lightning, a stronger draft. Bar 16 (apocalypse): all of it again
 *               (to 2,000), and the page shudders on the kick.
 *   freeze      one flash, then dark, and bullet time: the storm's clock eases down to about
 *               1/30 speed and every needle (1,100 and more hang there) is the droplet it always was, a bead of dark glass
 *               with a crimson crescent of refracted light and a bone pinpoint facing the drop,
 *               drifting almost weightless. The words' clock stops dead: each hangs where it was.
 *   return      a sink opens at the drop. Everything flinches outward for a tenth of the bar, then
 *               the droplets go in, in four waves, along the same log spirals the shader draws
 *               as streamlines, accelerating hard, each drawn out into a streak that burns
 *               crimson to white the faster it goes. Every wave that lands throbs the drop, flares
 *               its corona, closes a suction ring on it, shakes the page and jumps the hairline
 *               cracks further out along the very lines bar 20 breaks on. The words flinch out with
 *               the pressure, then an inverse-square well with a vortex in it pulls each along a
 *               spiral, leaning into its flight, until the drop swallows it; the verdict snaps them home.
 *   verdict     no words: one of three finales (`FinaleKind`) takes the viewport, then gives back
 *               the page it found. shatter: a bone shockwave with a crimson compression ring on its
 *               heels, and the sheet is volcanic glass that breaks along its cracks, in splinters
 *               round the drop and slabs beyond, thrown apart and tumbling in depth, rimmed crimson
 *               to bone where their edges face the white drop, glass dust and molten sparks hanging
 *               in the gaps; then the camera pushes in and the film runs backwards: the pieces come
 *               home down the paths they left by, the dust goes back into the seams, the cracks
 *               knit, and the drop cools from bone through ember to its own crimson.
 *               bloom: a curl-warped ink plume, lit from the drop, marbled in contour lines.
 *               caustic: the drop's ripples and their reflections refract a topographic sheet
 *               into razor caustics. None of them fades out: the dark sheet is ink, and it parts
 *               from the drop across the viewport and leaves the live page under it.
 *
 * From double-time on, a massive hit can redact one real word under a dry-brush crimson bar for
 * a few frames (canvas only; the word itself is never touched).
 *
 * The liturgy: from the lock-in the chart sings (grooveRack.ts `chantRack`): its rows, heads and
 * caption turn into the kit, then the compiler's vows, then BLOOD FOR THE BLOOD GOD, louder every
 * act, and a whisper through the freeze and the return. From the choir the chart tabs chant it
 * (`BLOOD` · `FOR` · `THE` · `BLOOD` · `GOD` on the home page's five), and through the
 * choir and the storm a word on the sheet is now and then stamped over with a line of it for half
 * a second, exactly as wide as the word. All of it goes through the one ledger and comes back.
 *
 * Run #2 (the anime encore, `setAnimeEncore`) begins in starlight rain. The idol's stage
 * throws pastel hearts and confetti; lightning blooms inside the clouds at the chorus.
 * One pool of light and a solo voice in the rain at 12. At 14 the blood moon ignites;
 * at 16 its jaw opens and the beam blasts the actual controls off the page. Bar 18 is
 * the dark turn: the mic goes off, `data-rqfx-encore-dark` snaps the pink to cold crimson and black,
 * everything hangs and goes dark, the storm's droplets come back, bar 19 swallows it all into the drop
 * and bar 20's bell hands back the serious sheet.
 *
 * The whiplash: a breath after the wipe has given the page back, a bright, dry voice says BLOOD IS
 * NEATO (`/audio/blood-is-neato.mp3`, fetched only from bar 18; silence if it cannot be had) and
 * a sunny stamp pops out beside the drop for 2.6 s (`Neato`). It outlives the graceful teardown
 * and goes at once on `reset`.
 *
 * One style tag (`<style data-requiem-fx>`, with nothing in it that moves with the beat), two fixed overlays and the GPU canvas, all removed
 * by `reset()` (at once) or `release()` (gracefully), and the stinger's one stamp, which removes itself. Every text change sits in one ledger that
 * puts the true words back, and every lifted word's text node goes back as the node it was.
 * Code and command text are never touched.
 */

import type { HemoSkyDrive as SkyFrame } from "./hemoCloudSky"
import { pulseInkField } from "./InkFieldBg"
import {
  type GpuBackend, type GpuScene, type RequiemGpu,
  MARK_BOLT, MARK_DOT, MARK_DROPLET, MARK_EMBER, MARK_FLOATS, MARK_NEEDLE, MARK_REDACT, MAX_MARKS, MAX_RINGS,
  U, UNIFORM_FLOATS, requiemGpu, warmRequiemGpu,
} from "./requiemGpu"
import type { BeatEvent, RequiemPhase, StemLevels, VariationId, VariationMeta } from "./requiemLabTypes"
import { hashNumbers } from "./requiemLiturgy"
import { sfxAudible, sfxContext, subscribeSfx } from "./bloodSfx"
import { chantRack, type Rite } from "./grooveRack"
import { activateHemoKawaiiMode, deactivateHemoKawaiiMode, isHemoKawaiiActive, prefetchHemoKawaii } from "./hemoKawaiiMode"
import { requiemDspEngine, warmRequiemDspWasm } from "./requiemDsp"
import {
  BODY_FLOATS, BODY_ROT, BODY_VROT, BODY_VX, BODY_VY, BODY_X, BODY_Y, BODY_Z,
  MAX_SIM_BODIES, SIM_MODE, loadRequiemSimWasm, peekRequiemSimWasm,
} from "./requiemSimWasm"

type Gear = BeatEvent["gear"]

const RED = "#dc1f3a"

const RANK: Record<RequiemPhase, number> = {
  idle: 0, leadin: 1, lockin: 2, doubletime: 3, choir: 4, rain: 5, freeze: 6, return: 7, verdict: 8,
}

/* ================================================================== the yin-yang */

/** Kawaii Mode is on: the module says so and the page still wears it. */
export function hemoKawaiiOn(): boolean {
  return typeof document !== "undefined" && isHemoKawaiiActive() && document.documentElement.hasAttribute("data-hemo-mode")
}

/** Back to the dead-serious sheet (idempotent and cheap: the finale calls it every wipe frame). */
export function leaveHemoKawaiiMode(): void {
  if (typeof document === "undefined") return
  if (isHemoKawaiiActive() || document.documentElement.hasAttribute("data-hemo-mode")) deactivateHemoKawaiiMode()
}

/* ================================================================== the three signatures */

interface Look {
  /** Peak red-plate offset in px, how fast it settles (s), and whether it snaps in whole steps. */
  slip: number
  slipTau: number
  slipStep: boolean
  /** Vertical share of the slip. */
  slipY: number
  /** A stippled cut on every snare (0..1), 0 for none. */
  snareCut: number
  /** Least gap between ink-field surges on kicks. */
  inkGapMs: number
  /** The choir's air: motes a second, their rise (px/s, negative is up), their size and a kick's burst. */
  mote: { rate: number; rise: number; size: number; burst: number }
  rain: { rate: number; vMin: number; vMax: number; slant: number; size: number; mist: number }
}

const LOOKS: Record<VariationId, Look> = {
  "iron-abbey": {
    slip: 4, slipTau: 0.085, slipStep: true, slipY: 0, snareCut: 0, inkGapMs: 260,
    mote: { rate: 26, rise: -62, size: 1, burst: 6 },
    rain: { rate: 520, vMin: 980, vMax: 1560, slant: 0.1, size: 1, mist: 0.42 },
  },
  "dies-irae": {
    slip: 3.5, slipTau: 0.12, slipStep: false, slipY: 0.2, snareCut: 0.5, inkGapMs: 320,
    mote: { rate: 20, rise: 30, size: 0.95, burst: 4 },
    rain: { rate: 640, vMin: 1150, vMax: 1850, slant: 0.27, size: 0.95, mist: 0.55 },
  },
  catacomb: {
    slip: 3, slipTau: 0.3, slipStep: false, slipY: 0.6, snareCut: 0, inkGapMs: 460,
    mote: { rate: 16, rise: -20, size: 1.25, burst: 3 },
    rain: { rate: 300, vMin: 540, vMax: 880, slant: 0.03, size: 1.2, mist: 0.3 },
  },
}

/* ================================================================== the style */

const NOT_SACRED = ":not(:is(pre,code,.bs-command,.bs-install-inline,[data-rqfx-sacred]) *)"

/*
 * Nothing here moves with the beat. Every per-frame thing on the page is a composited property
 * written straight onto the few elements that move (`PagePlate`, the lifted words), never a
 * variable on the root (which restyles the whole document every frame) and never a filter or a
 * text-shadow (which repaints every glyph it touches). The light, the halo and the glow are the
 * press's: the GPU canvas prints them at no cost to the page.
 */
const FX_CSS = `
html[data-rqfx]{overflow-x:clip}
html[data-rqfx] body{overflow-x:clip}
/* An inline span has no transform box. Unclip only the two nested chart
   viewports; the page itself still clips at the window. */
html[data-rqfx-break] [data-rqfx-root] .bs-stamp{display:inline-block}
html[data-rqfx-break] [data-rqfx-root] :is(.bs-stage,.bs-chart-tabs){overflow:visible!important;mask-image:none!important}
/* Let the flying letters composite independently instead of filtering a
   single expanding texture the size of their combined bounding box. */
html[data-rqfx-break=flight] [data-rqfx-root] .hemo-logo-wrap{filter:none}
html[data-rqfx-break=flight] [data-rqfx-root] .hm-rim-puffs{animation-play-state:paused}
html[data-rqfx-break=flight] [data-rqfx-root] .bs-band-first::before,
html[data-rqfx-break=flight] [data-rqfx-root] .bs-band-first>.hm-cloud-rim{filter:sepia(1) saturate(6) hue-rotate(315deg) brightness(.62) drop-shadow(0 0 9px #ff3008)}
html[data-rqfx-break][data-rqfx-encore-dark] [data-rqfx-root] :is(.hm-ch-img,.hm-kana-img,.hm-rim-puffs),
html[data-rqfx-break][data-rqfx-encore-dark] [data-rqfx-root] :is(.bs-stamp,.bs-install-link,[role=tab])::after{animation-play-state:paused}
html[data-rqfx-break=flight][data-rqfx-encore-dark] [data-rqfx-layer=dark]{opacity:.66}
html[data-rqfx-break=flight][data-rqfx-encore-dark] [data-rqfx-layer=vignette]{opacity:.52!important}
html[data-rqfx] .blood-root,html[data-rqfx] [data-rqfx-root]{overflow:clip}
/* dies irae: the headline burns bone for the act (set once; the press prints its light), stamps invert on the 808 */
html[data-rqfx-glow] [data-rqfx-root] :is(h1,h2,h3)${NOT_SACRED}{color:#f4ede4}
html[data-rqfx-inv] [data-rqfx-root] .bs-stamp{color:${RED}!important}
html[data-rqfx-inv] [data-rqfx-root] .bs-stamp::before{background:#0a0a0a!important;box-shadow:inset 0 0 0 2px ${RED}}
/* overlays: the room going dark, nothing else (all ink is the GPU canvas; no rules, underlines or scanlines) */
[data-rqfx-layer]{position:fixed;inset:0;pointer-events:none;user-select:none;-webkit-user-select:none}
[data-rqfx-layer=vignette]{z-index:28;opacity:0;transition:opacity .9s ease;will-change:opacity;
background:radial-gradient(130% 100% at 50% 45%,rgba(0,0,0,0) 52%,rgba(12,1,3,.5) 84%,rgba(4,0,1,.9) 100%)}
[data-rqfx-layer=dark]{z-index:29;opacity:0;transition:opacity .7s ease;background:radial-gradient(120% 95% at 50% 40%,rgba(0,0,0,.4),rgba(0,0,0,.84))}
html[data-rqfx-dark] [data-rqfx-layer=dark]{opacity:1;transition:none}
html[data-rqfx-out] [data-rqfx-layer]{opacity:0!important;transition:opacity .9s ease!important}
/* bar 19 and bar 20: the drop itself takes its heat's colour, crimson to bone and back (the press prints the same colour over it; --rq-drop is set on the drop alone) */
html[data-rqfx-heat] [data-rqfx-root] .bs-lockup-drop{color:var(--rq-drop)}
/* a lifted word: one inline block where the word stood, set as its line was set (the sheet zeroes every element's tracking), moved only by composited animations */
rq-w{display:inline-block;text-indent:0;letter-spacing:inherit!important}
/* the anime encore (Run #2): the same press, tinted hot pink, flashing gold on every downbeat */
html[data-rqfx-encore] [data-rqfx-layer=gpu]{filter:hue-rotate(-18deg) saturate(1.35) brightness(1.12)}
html[data-rqfx-encore][data-rqfx-gold] [data-rqfx-layer=gpu]{filter:hue-rotate(40deg) saturate(1.55) brightness(1.2)}
html[data-rqfx-encore] [data-rqfx-layer=vignette]{background:radial-gradient(130% 100% at 50% 45%,rgba(0,0,0,0) 50%,rgba(70,8,40,.45) 82%,rgba(26,2,16,.9) 100%)}
html[data-rqfx-encore] [data-rqfx-layer=dark]{background:radial-gradient(120% 95% at 50% 40%,rgba(48,6,30,.42),rgba(12,0,9,.86))}
/* bars 0..17 of the encore: an idol's stage, the room's edges glowing pastel instead of going dark */
html[data-rqfx-encore]:not([data-rqfx-encore-dark]) [data-rqfx-layer=vignette]{background:radial-gradient(130% 100% at 50% 45%,rgba(255,170,220,0) 55%,rgba(255,140,205,.2) 84%,rgba(190,140,255,.36) 100%)}
/* bar 18 of the encore, the dark turn: the pink glow snaps to cold abyssal crimson and black */
html[data-rqfx-encore][data-rqfx-encore-dark] [data-rqfx-layer=gpu]{filter:saturate(1.15) brightness(.88) contrast(1.08)}
html[data-rqfx-encore][data-rqfx-encore-dark] [data-rqfx-layer=vignette]{background:radial-gradient(130% 100% at 50% 45%,rgba(0,0,0,0) 40%,rgba(40,0,6,.62) 78%,rgba(0,0,0,.96) 100%)}
html[data-rqfx-encore][data-rqfx-encore-dark] [data-rqfx-layer=dark]{background:radial-gradient(120% 95% at 50% 40%,rgba(30,0,4,.55),rgba(0,0,0,.93))}
/* ...but the room's dark parts around the blood-eclipsed supermoon (hemoCloudSky.ts), so it burns through */
html[data-rqfx-encore][data-rqfx-encore-dark] :is([data-rqfx-layer=dark],[data-rqfx-layer=vignette]){-webkit-mask-image:radial-gradient(var(--rq-aperture, circle 200px at 72% 20%),rgba(0,0,0,.16) 58%,#000 100%);mask-image:radial-gradient(var(--rq-aperture, circle 200px at 72% 20%),rgba(0,0,0,.16) 58%,#000 100%)}
`
/* ================================================================== the words */

const SACRED = [
  "code", "pre", "kbd", "samp", "a[href]", "button", "input", "textarea", "select", "option", "label",
  "script", "style", "noscript", "svg", "[contenteditable]", "[role=button]", "[role=tab]", "[role=tablist]",
  ".bs-install-inline", ".bs-install-bar", ".bs-command", ".bs-copy", ".bs-code", ".bs-out", ".bs-tabs",
  ".bs-charts", ".bs-sr-only", ".bs-corner", ".bg-verify-code", "[data-copy]", "[data-rqfx-sacred]", "[data-rqfx-layer]",
].join(", ")
/** Words that look like something to type or paste. */
const COPYABLE = /:\/\/|\bbrew\b|\bcurl\b|\bnpx\b|\birm\b|\$ |\.sh\b|\.md\b|\.ps1\b/i
const HEX = "0123456789abcdef"
/** How long a number spins on its odometer before it lands on its hash. */
const ROLL_MS = 320
const WORD = /[A-Za-z][A-Za-z'’-]{2,}/g
/** A run a glitch may take a bite of, and what it may print there if the face draws it one cell wide. */
const RUN = /\S{3,}/g
const GLITCH_GLYPHS = "0123456789abcdef#/\\|<>=+*%$_░▒▓█▌▐▀▄■"

/** A run a liturgy stamp may cover: letters and digits only, so it holds no break opportunity of its own. */
const STAMP_RUN = /[A-Za-z0-9]{3,}/g
/** The liturgy a stamp prints, joined so no line can break inside it (middle dots, never spaces or hyphens). */
const LITANY = [
  "GOD", "HEX", "AMEN", "GODS", "BLOOD", "SKULL", "NO·GC", "KYRIE", "BLOOD!", "THRONE", "PROVED", "SKULLS",
  "DROPPED", "0·UNSAFE", "NO·MERCY", "BLOOD·GOD", "HEX·HASHES", "ZERO·UNSAFE", "PROVED·SAFE", "SKULL·THRONE",
  "DROPPED·ONCE", "NO·GC·NO·MERCY", "BLOOD·FOR·BLOOD", "FOR·THE·BLOOD·GOD", "BLOOD·FOR·THE·BLOOD·GOD",
] as const
/** The encore's liturgy (Run #2): the same rules, a much happier choir. */
const ANIME_LITANY = [
  "UWU", "NYA", "HEMO", "CHAN", "SUGOI", "KAWAII", "BLOOD!", "SENPAI", "GANBARE", "BLOOD·GOD", "HEMO·CHAN",
  "VERY·GOOD", "SUPREMACY", "KIRA·KIRA", "DOKI·DOKI", "SUGOI·SUGOI", "HEMO·SUPREMACY", "CHAN·SUPREMACY",
  "BLOOD·VERY·GOOD", "BLOOD·IS·KAWAII", "HEMO·CHAN·DAISUKI", "HEMO·CHAN·SUPREMACY",
] as const
/** A line of the liturgy exactly `n` cells long: one that fits, or the longest shorter one centred in dots. */
function litanyFor(n: number, lines: readonly string[] = LITANY): string | null {
  const exact = lines.filter(w => w.length === n)
  if (exact.length > 0) return exact[Math.floor(Math.random() * exact.length)]!
  let best = ""
  for (const w of lines) if (w.length < n && w.length > best.length) best = w
  const pad = n - best.length
  if (!best || pad > 4) return null
  const left = Math.floor(pad / 2)
  return "·".repeat(left) + best + "·".repeat(pad - left)
}
/** The chart tabs' chant, by how many tabs the strip has: five on the home page sing it whole. */
const TAB_LITANY: Record<number, readonly string[]> = {
  1: ["BLOOD"],
  2: ["SAFE", "BLOOD"],
  3: ["BLOOD", "FOR", "GOD"],
  4: ["BLOOD", "FOR", "THE", "GOD"],
  5: ["BLOOD", "FOR", "THE", "BLOOD", "GOD"],
}
const tabLitany = (n: number): readonly string[] => TAB_LITANY[n] ?? [...TAB_LITANY[5]!, "SKULLS", "FOR", "THE", "SKULL", "THRONE"]
/** The encore's tab chant: HEMO · CHAN · SUPREMACY / BLOOD · VERY · GOOD, rolling a line per bar. */
const ANIME_TABS = ["HEMO", "CHAN", "SUPREMACY", "BLOOD", "VERY", "GOOD"] as const
const animeTabs = (bar: number) => (n: number): readonly string[] =>
  Array.from({ length: n }, (_, i) => ANIME_TABS[(((bar & 1) * 3 + i) % ANIME_TABS.length + ANIME_TABS.length) % ANIME_TABS.length]!)
/** The encore's dark turn (bars 18..19): the tabs wake up. */
const WAKE_TABS = ["WAIT", "WAKE", "UP", "BLOOD", "RUNS", "DEEP"] as const
const wakeTabs = (n: number): readonly string[] => Array.from({ length: n }, (_, i) => WAKE_TABS[i % WAKE_TABS.length]!)

/** Hemo-chan's karaoke mic (hemoCharacter.ts listens): on with every beat of Run #2's bars 0..17, off at the dark turn. */
export interface HemoIdolDetail { active: boolean; beat?: number; beatPhase?: number; bar?: number; energy?: number; kick?: number }
function hemoIdol(detail: HemoIdolDetail): void {
  window.dispatchEvent(new CustomEvent<HemoIdolDetail>("hemo:idol", { detail }))
}
/** An element's first Text node that shows something. */
function firstText(el: Element): Text | null {
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT)
  for (let n = walker.nextNode(); n; n = walker.nextNode()) if (/\S/.test((n as Text).data)) return n as Text
  return null
}
/**
 * The ledger of every number the stage has turned. Writes only to existing Text nodes' `data`; a
 * node the app rewrites keeps the app's words as its truth. Only digits change, each to one hex
 * digit, so on the site's monospace faces nothing can move a pixel.
 *
 * A glitch borrows the same ledger for a tenth of a second: a short run of characters becomes
 * hex, punctuation or blocks, each proven to be exactly one cell wide in that element's own face
 * (measured, never assumed), then snaps back to the text it replaced.
 */
class TextPress {
  /** The lines a stamp prints (the encore swaps in its own). */
  litany: readonly string[] = LITANY
  private readonly ledger = new Map<Text, { orig: string; now: string }>()
  /** Every word the redaction may cover (never sacred, never copyable). */
  private nodes: Text[] = []
  private healRaf = 0
  private rollRaf = 0
  private range: Range | null = null
  /** Glitches in flight: what the node showed before, what it shows now, and when it snaps back (ms). */
  private readonly glitches: { node: Text; back: string; shown: string; until: number; made: boolean }[] = []
  /** Per font: the glitch glyphs that are exactly one cell wide in it ("" for a proportional face). */
  private readonly cells = new Map<string, string>()
  private ruler: CanvasRenderingContext2D | null = null

  constructor(private readonly root: HTMLElement) {}

  get size(): number { return this.ledger.size }

  /** Every number on the sheet spins into the hex of its hash: `21.50 ms` → `9f.3c ms`. */
  possess(): void {
    if (this.healRaf) { cancelAnimationFrame(this.healRaf); this.healRaf = 0 }
    const rolls: [Text, string][] = []
    this.nodes = []
    const walker = document.createTreeWalker(this.root, NodeFilter.SHOW_TEXT)
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const node = n as Text
      const parent = node.parentElement
      if (!parent || !/\S/.test(node.data) || parent.closest(SACRED)) continue
      let p = this.ledger.get(node)
      if (p && node.data !== p.now) { p.orig = node.data; p.now = node.data }
      const orig = p ? p.orig : node.data
      if (COPYABLE.test(orig)) continue
      this.nodes.push(node)
      const goal = hashNumbers(orig)
      if (goal === orig || goal === node.data) continue
      if (!p) { p = { orig, now: orig }; this.ledger.set(node, p) }
      rolls.push([node, goal])
    }
    if (rolls.length > 0) this.roll(rolls)
  }

  /** The odometer: each changed digit spins through hex, landing left to right. */
  private roll(list: [Text, string][]): void {
    if (this.rollRaf) cancelAnimationFrame(this.rollRaf)
    const start = performance.now()
    const step = () => {
      this.rollRaf = 0
      const k = (performance.now() - start) / ROLL_MS
      for (const [node, goal] of list) {
        const p = this.ledger.get(node)
        if (!p || node.data !== p.now) continue
        let next = goal
        if (k < 1) {
          next = ""
          const n = goal.length
          for (let i = 0; i < n; i++) {
            const c = goal[i]!
            next += c !== p.orig[i] && k < 0.35 + 0.65 * (i / n) ? HEX[(Math.random() * 16) | 0]! : c
          }
        }
        node.data = next
        p.now = next
      }
      if (k < 1) this.rollRaf = requestAnimationFrame(step)
    }
    step()
  }

  /** The glyphs a glitch may print in `el`: only those as wide as every other character in its face. */
  private glyphsFor(el: Element): string {
    const cs = getComputedStyle(el)
    const font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`
    let set = this.cells.get(font)
    if (set !== undefined) return set
    const g = this.ruler ??= document.createElement("canvas").getContext("2d")
    set = ""
    if (g) {
      g.font = font
      const cell = g.measureText("0").width
      const same = (ch: string) => Math.abs(g.measureText(ch).width - cell) < 0.01
      // A proportional face gets no glitches at all: nothing may reflow.
      if (cell > 0 && same("i") && same("M") && same("W") && same(".")) for (const ch of GLITCH_GLYPHS) if (same(ch)) set += ch
    }
    this.cells.set(font, set)
    return set
  }

  /**
   * `bursts` short runs of characters on screen flicker into fixed-width glyphs for 60 to 140 ms.
   * Same length, same cell width, spaces untouched, so no line can rewrap; `tick` puts each back.
   */
  glitch(bursts: number, perf: number): void {
    const n = this.nodes.length
    if (n === 0) return
    const range = this.range ??= document.createRange()
    const vh = window.innerHeight
    for (let done = 0, tries = 0; done < bursts && tries < bursts * 8; tries++) {
      const node = this.nodes[Math.floor(Math.random() * n)]!
      const parent = node.parentElement
      if (!node.isConnected || !parent || this.glitches.some(g => g.node === node)) continue
      const p = this.ledger.get(node)
      if (p && node.data !== p.now) continue
      const text = node.data
      const runs = [...text.matchAll(RUN)]
      if (runs.length === 0) continue
      const m = runs[Math.floor(Math.random() * runs.length)]!
      const len = Math.min(m[0].length, 2 + Math.floor(Math.random() * 5))
      const at = m.index! + Math.floor(Math.random() * (m[0].length - len + 1))
      range.setStart(node, at)
      range.setEnd(node, at + len)
      const r = range.getClientRects()[0]
      if (!r || r.width < 4 || r.bottom < 8 || r.top > vh - 8) continue
      const set = this.glyphsFor(parent)
      if (set.length < 8) continue
      let bite = ""
      for (let k = 0; k < len; k++) bite += set[Math.floor(Math.random() * set.length)]!
      const shown = text.slice(0, at) + bite + text.slice(at + len)
      node.data = shown
      if (p) p.now = shown
      else this.ledger.set(node, { orig: text, now: shown })
      this.glitches.push({ node, back: text, shown, until: perf + 60 + Math.random() * 80, made: !p })
      done++
    }
  }

  /** Once a frame: every glitch whose time is up snaps back. */
  tick(perf: number): void {
    for (let i = this.glitches.length - 1; i >= 0; i--) {
      if (perf < this.glitches[i]!.until) continue
      this.unglitch(this.glitches[i]!)
      this.glitches.splice(i, 1)
    }
  }

  private unglitch(g: { node: Text; back: string; shown: string; made: boolean }): void {
    const p = this.ledger.get(g.node)
    // Something else wrote the node meanwhile (the odometer, or the app): its words stand.
    if (g.node.data !== g.shown) {
      if (p && g.made && p.now === g.shown) this.ledger.delete(g.node)
      return
    }
    g.node.data = g.back
    if (!p) return
    if (g.made) this.ledger.delete(g.node)
    else p.now = g.back
  }

  /** Every glitch in flight back now (before anything copies the words). */
  calm(): void { this.flushGlitches() }

  private flushGlitches(): void {
    for (const g of this.glitches) this.unglitch(g)
    this.glitches.length = 0
  }

  /**
   * The chart tabs sing (Bar 8 to the return): every `.bs-chart-tabs` tab's label becomes a word
   * of the chant (`words(n)` for a strip of n tabs). Tabs are sacred to everything else here; this
   * writes only their label's Text node, through the same ledger, so `restore` and `heal` put
   * every one back. A label the app rewrote meanwhile is the app's new truth.
   */
  chant(words: (n: number) => readonly string[]): void {
    for (const strip of this.root.querySelectorAll(".bs-chart-tabs")) {
      const tabs = [...strip.querySelectorAll<HTMLElement>('[role="tab"]')]
      const sung = words(tabs.length)
      for (let i = 0; i < tabs.length; i++) {
        const node = firstText(tabs[i]!)
        if (!node) continue
        let p = this.ledger.get(node)
        if (p && node.data !== p.now) { p.orig = node.data; p.now = node.data }
        if (!p) { p = { orig: node.data, now: node.data }; this.ledger.set(node, p) }
        const lead = /^\s*/.exec(p.orig)![0], trail = /\s*$/.exec(p.orig)![0]
        const next = lead + sung[i % sung.length]! + trail
        if (node.data !== next) { node.data = next; p.now = next }
      }
    }
  }

  /**
   * `n` words on screen are stamped over with a line of the liturgy for half a second or so:
   * `milliseconds` → `SKULL·THRONE`. A stamp only goes where it measures exactly as wide as the
   * word it covers in that element's own face (so in practice the monospace sheet), and it adds or
   * removes no break opportunity, so no line can rewrap; `tick` puts each word back.
   */
  stamp(n: number, perf: number): void {
    const count = this.nodes.length
    if (count === 0) return
    const range = this.range ??= document.createRange()
    const g = this.ruler ??= document.createElement("canvas").getContext("2d")
    if (!g) return
    const vh = window.innerHeight
    for (let done = 0, tries = 0; done < n && tries < n * 10; tries++) {
      const node = this.nodes[Math.floor(Math.random() * count)]!
      const parent = node.parentElement
      if (!node.isConnected || !parent || this.glitches.some(x => x.node === node)) continue
      const p = this.ledger.get(node)
      if (p && node.data !== p.now) continue
      const text = node.data
      const runs = [...text.matchAll(STAMP_RUN)]
      if (runs.length === 0) continue
      const m = runs[Math.floor(Math.random() * runs.length)]!
      const at = m.index!, len = m[0].length
      range.setStart(node, at)
      range.setEnd(node, at + len)
      const rects = range.getClientRects()
      const r = rects[0]
      if (rects.length !== 1 || !r || r.width < 8 || r.bottom < 8 || r.top > vh - 8) continue
      const cs = getComputedStyle(parent)
      if (cs.textTransform !== "none" || cs.fontVariantCaps !== "normal") continue
      const word = litanyFor(len, this.litany)
      if (!word) continue
      g.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`
      if (Math.abs(g.measureText(word).width - g.measureText(m[0]).width) > 0.05) continue
      const shown = text.slice(0, at) + word + text.slice(at + len)
      node.data = shown
      if (p) p.now = shown
      else this.ledger.set(node, { orig: text, now: shown })
      this.glitches.push({ node, back: text, shown, until: perf + 380 + Math.random() * 520, made: !p })
      done++
    }
  }
  /** A real word on screen to redact, as its client rect (or null). */
  pickWord(): DOMRect | null {
    const n = this.nodes.length
    if (n === 0) return null
    const range = this.range ??= document.createRange()
    const vh = window.innerHeight
    for (let tries = 0; tries < 12; tries++) {
      const node = this.nodes[Math.floor(Math.random() * n)]!
      if (!node.isConnected) continue
      const words = [...node.data.matchAll(WORD)]
      if (words.length === 0) continue
      const m = words[Math.floor(Math.random() * words.length)]!
      range.setStart(node, m.index!)
      range.setEnd(node, m.index! + m[0].length)
      const r = range.getClientRects()[0]
      if (!r || r.width < 8 || r.bottom < 8 || r.top > vh - 8) continue
      return r
    }
    return null
  }

  /** Every word back now. */
  restore(): void {
    if (this.healRaf) { cancelAnimationFrame(this.healRaf); this.healRaf = 0 }
    if (this.rollRaf) { cancelAnimationFrame(this.rollRaf); this.rollRaf = 0 }
    this.flushGlitches()
    for (const [node, p] of this.ledger) if (node.data === p.now) node.data = p.orig
    this.ledger.clear()
    this.nodes = []
  }

  /** Every word back over `ms`, nearest the eye first. */
  heal(ms: number): void {
    if (this.rollRaf) { cancelAnimationFrame(this.rollRaf); this.rollRaf = 0 }
    this.flushGlitches()
    if (this.healRaf) return
    this.nodes = []
    const vh = window.innerHeight
    const order = [...this.ledger.entries()].map(([node, p]) => {
      const r = node.parentElement?.getBoundingClientRect()
      const d = r ? Math.abs((r.top + r.bottom) / 2 - vh / 2) : 1e9
      return { node, p, d }
    }).sort((a, b) => a.d - b.d)
    const start = performance.now()
    let i = 0
    const step = () => {
      this.healRaf = 0
      const k = (performance.now() - start) / ms
      const goal = k >= 1 ? order.length : Math.ceil(order.length * k * k)
      for (; i < goal; i++) {
        const { node, p } = order[i]!
        if (node.data === p.now) node.data = p.orig
        this.ledger.delete(node)
      }
      if (i < order.length) this.healRaf = requestAnimationFrame(step)
    }
    this.healRaf = requestAnimationFrame(step)
  }
}

/* ================================================================== the weather */

const CAP = 4000
const DEAD = 0, RAIN = 1, MOTE = 2, HOME = 3, EMBER = 4
const GRAVITY = 2300
/** The storm's ceiling per fury (calm, overdrive, apocalypse), and how hard it rains toward it. */
const RAIN_AT = [700, 1600, 2000] as const
const RATE_AT = [1.1, 2.7, 3.8] as const
/** Extra slant the wind adds per fury. */
const WIND_AT = [0, 0.16, 0.26] as const
/** Per depth (far, mid, near): the shutter a needle's tail covers (s), its speed and its width (CSS px). */
const SHUTTER = [0.02, 0.027, 0.036] as const
const SPEED = [0.62, 0.88, 1.1] as const
const WIDTH = [0.75, 1, 1.35] as const
/** The most straight runs in one bolt (the stem and its forks), and a bolt's whole life (s): struck, all but out, struck again, and its afterimage gone. */
const BOLT_RUNS = 280
const BOLT_LIFE = 0.24
/** Redaction bars at once, and how long one holds before it snaps off (s). */
const REDACTS = 8
const REDACT_LIFE = 0.24
/** How hard the return turns every path on its way in (radians per e-fold of distance): the shader's own streamlines (requiemGpu.ts, STORM), so the flow is laminar. */
const SWIRL = 1.12
/** Where in bar 19 each of the return's four waves lands in the drop (0..1). */
const WAVES = [0.4, 0.585, 0.77, 0.95] as const
/** The return's flinch: everything gives outward for this share of the bar before the sink takes it. */
const RECOIL = 0.1
/** The drop a droplet's flight never comes nearer than (CSS px). */
const SINK_R = 12
/** Bar 18's bullet time: the storm's clock runs at this fraction of the room's. */
const SLOW_MO = 0.032
/** Bar 18's suspended storm: how many droplets a caught storm is filled to, and thinned to. */
const FREEZE_FILL = 1300
const FREEZE_KEEP = 1250
/** Bar 19's ribbons: how far back along its spiral each streak reaches (share of the bar), in two runs. */
const RIBBON = 0.075
/** A droplet's radius per depth (far, mid, near) in CSS px: the least, and how much its seed adds. */
const BEAD_R = [1.1, 2, 3.4] as const
const BEAD_VAR = [0.6, 1.1, 2.2] as const

type Mode = "calm" | "drive" | "choir" | "rain" | "frozen" | "home" | "done"
type Fury = 0 | 1 | 2

/**
 * The storm's physics, and nothing drawn: every particle lives in fixed typed arrays in page
 * coordinates (so the weather stays on the page when it scrolls), allocated from a free list, and
 * `pack` writes the frame's marks for the GPU. The frame loop allocates nothing and never reads
 * the page: the rain lands on nothing, it falls clean through the sheet behind the type and comes
 * round again from the top.
 */
class Storm {
  private readonly x = new Float32Array(CAP)
  private readonly y = new Float32Array(CAP)
  private readonly vx = new Float32Array(CAP)
  private readonly vy = new Float32Array(CAP)
  /** Width in CSS px. */
  private readonly r = new Float32Array(CAP)
  private readonly t = new Float32Array(CAP)
  private readonly life = new Float32Array(CAP)
  /** The return: where each one started, as distance and bearing from the drop. */
  private readonly hr = new Float32Array(CAP)
  private readonly ha = new Float32Array(CAP)
  private readonly seed = new Float32Array(CAP)
  private readonly st = new Uint8Array(CAP)
  /** Depth: 0 far, 1 mid, 2 near. */
  private readonly layer = new Uint8Array(CAP)
  private readonly free = new Int32Array(CAP)
  private freeTop = 0
  private hw = 0
  private live = 0
  private rainLive = 0

  /** The bolt: its runs (tail x, y, head x, y in page coords, core width), how many, and when it struck (s). */
  private readonly bolt = new Float32Array(BOLT_RUNS * 5)
  private boltN = 0
  private boltAt = -9

  /** Redactions (x, y, w, h, t, seed) in page coords. */
  private readonly red = new Float32Array(REDACTS * 6).fill(-9)
  private redAt = 0

  private w = 0
  private h = 0
  private mode: Mode = "calm"
  private modeAt = 0
  private rainDebt = 0
  private moteDebt = 0
  private emberDebt = 0
  /** Droplets that have landed in the drop since the last gulp was reported. */
  private gulpN = 0
  /** How far the song's crescendo has built (0..1): embers come thicker and faster with it. */
  climb = 0
  private ownerX = 0
  private ownerY = 0
  private inkAt = 0
  private readonly tmp2 = new Float32Array(2)
  look: Look
  /** 0 calm storm, 1 overdrive (bar 14), 2 apocalypse (bar 16). */
  fury: Fury = 0
  /** One beat, in seconds (for the return's timing). */
  beatSec = 0.5
  /** A gust off the kick, a whip back off the snare, decaying. */
  private gust = 0
  wind = 0
  /** The storm's own clock against the room's: 1, falling to SLOW_MO in bullet time. */
  timeScale = 1

  constructor(look: Look, private readonly onGulp: (cx: number, cy: number, n: number) => void) {
    this.look = look
    for (let i = 0; i < CAP; i++) this.seed[i] = Math.random()
  }

  attach(): void {
    this.resize()
    window.addEventListener("resize", this.resize)
  }

  detach(): void {
    window.removeEventListener("resize", this.resize)
    this.clear()
  }

  clear(): void {
    this.st.fill(DEAD)
    this.hw = 0
    this.freeTop = 0
    this.live = this.rainLive = 0
    this.red.fill(-9)
    this.boltAt = -9
    this.gust = 0
    this.timeScale = 1
    this.fury = 0
    this.mode = "calm"
    this.rainDebt = this.moteDebt = this.emberDebt = this.gulpN = 0
  }

  get count(): number { return this.live }
  get current(): Mode { return this.mode }

  private readonly resize = () => {
    this.w = window.innerWidth
    this.h = window.innerHeight
  }

  setMode(mode: Mode, now: number): void {
    if (mode === this.mode) return
    const was = this.mode
    this.mode = mode
    this.modeAt = now
    if (mode === "rain") this.rainDebt = 0
    if (mode === "frozen") {
      if (this.rainLive < 400) this.prefill(now)
      else this.thin(FREEZE_KEEP)
    } else if (mode === "home") {
      if (was !== "frozen" && this.rainLive < 400) this.prefill(now)
      this.gather(now)
    }
  }

  /** How far into bullet time the storm is, 0..1: needles become droplets with it. */
  get bullet(): number {
    const k = 1 - (this.timeScale - SLOW_MO) / (1 - SLOW_MO)
    return k < 0 ? 0 : k > 1 ? 1 : k
  }

  /** The return's progress, 0..1 across its bar. */
  returnK(now: number): number {
    if (this.mode !== "home") return 0
    return Math.min(1, Math.max(0, (now - this.modeAt) / (this.beatSec * 4 * 0.97)))
  }

  /* ---------------------------------------------------------------- pool */

  private alloc(st: number, x: number, y: number, vx: number, vy: number, r: number, now: number): number {
    let i: number
    if (this.freeTop > 0) i = this.free[--this.freeTop]!
    else if (this.hw < CAP) i = this.hw++
    else return -1
    this.st[i] = st
    this.x[i] = x; this.y[i] = y; this.vx[i] = vx; this.vy[i] = vy; this.r[i] = r; this.t[i] = now
    this.life[i] = 0; this.layer[i] = 0
    this.live++
    if (st === RAIN) this.rainLive++
    return i
  }

  private kill(i: number): void {
    const s = this.st[i]
    if (s === DEAD) return
    if (s === RAIN) this.rainLive--
    this.st[i] = DEAD
    this.free[this.freeTop++] = i
    this.live--
  }

  /* ---------------------------------------------------------------- spawning */

  /** A fresh drop's x at the top: upwind of the screen when the wind leans hard. */
  private respawnX(sx: number): number {
    const lean = this.wind * this.h * 0.8
    return sx - 80 - Math.max(0, lean) + Math.random() * (this.w + 160 + Math.abs(lean))
  }

  private spawnRain(now: number): number {
    const rl = this.look.rain
    const sx = window.scrollX, sy = window.scrollY
    const roll = Math.random()
    const layer = roll < rl.mist ? 0 : roll < rl.mist + (1 - rl.mist) * 0.6 ? 1 : 2
    const v = (rl.vMin + Math.random() * (rl.vMax - rl.vMin)) * SPEED[layer as 0 | 1 | 2]
    const i = this.alloc(RAIN, this.respawnX(sx), sy - 20 - Math.random() * this.h * 0.35, v * this.wind, v, WIDTH[layer as 0 | 1 | 2] * rl.size * (0.9 + Math.random() * 0.2), now)
    if (i >= 0) this.layer[i] = layer
    return i
  }

  /** A mote (ash, incense): the choir's air. */
  private spawnMote(now: number, fromX?: number, fromY?: number): void {
    const e = this.look.mote
    const sx = window.scrollX, sy = window.scrollY
    const up = e.rise < 0
    const x = fromX ?? sx + Math.random() * this.w
    const y = fromY ?? (up ? sy + this.h + 10 - Math.random() * this.h * 0.25 : sy - 10 + Math.random() * this.h * 0.25)
    const i = this.alloc(MOTE, x, y, (Math.random() - 0.5) * 16, e.rise * (0.6 + Math.random() * 0.8), e.size * (0.9 + Math.random() * 0.7), now)
    if (i >= 0) this.life[i] = 4 + Math.random() * 6
  }

  /** An ember: a spark of the press thrown up the viewport, hot at the head. From the foot of the screen, or from (x, y) in page px. */
  private spawnEmber(now: number, fromX?: number, fromY?: number, burst = false): void {
    const sy = window.scrollY, sx = window.scrollX
    const c = this.climb
    const x = fromX ?? sx + Math.random() * this.w
    const y = fromY ?? sy + this.h + 6 + Math.random() * 60
    const up = (360 + Math.random() * 560) * (0.75 + 0.9 * c) * (burst ? 1.25 : 1)
    const side = burst ? (Math.random() - 0.5) * 520 : (Math.random() - 0.5) * 90
    const i = this.alloc(EMBER, x, y, side, -up, 1.1 + Math.random() * (1 + 0.8 * c), now)
    if (i < 0) return
    this.layer[i] = 1
    // An ember's heat: a third burn white at the head.
    this.life[i] = Math.random() < 0.34 + 0.2 * c ? 1 : 0.3 + Math.random() * 0.35
  }

  /** A spray of embers out of the drop (client px), on a kick. */
  embers(now: number, n: number, cx: number, cy: number): void {
    if (this.mode !== "drive" && this.mode !== "choir" && this.mode !== "rain") return
    const sx = window.scrollX, sy = window.scrollY
    for (let k = 0; k < n; k++) {
      if (k % 3 === 2) this.spawnEmber(now)
      else this.spawnEmber(now, sx + cx + (Math.random() - 0.5) * 70, sy + cy + (Math.random() - 0.5) * 30, true)
    }
  }

  /** A few motes loosed into the air on a kick (Act IV). */
  sparks(now: number, n: number): void {
    if (this.mode !== "choir") return
    const sx = window.scrollX, sy = window.scrollY
    for (let k = 0; k < n; k++) this.spawnMote(now, sx + Math.random() * this.w, sy + this.h * (0.25 + 0.7 * Math.random()))
  }

  private spawn(now: number, dt: number): void {
    const m = this.mode
    const k = Math.min(1, (now - this.modeAt) / 3)
    // The embers: a stream up the viewport from the 2x on, thicker every bar.
    const c = this.climb
    this.emberDebt += (m === "drive" ? 60 + 190 * c : m === "choir" ? 60 + 60 * c : 90 + 80 * c + 60 * this.fury) * dt
    while (this.emberDebt >= 1) { this.emberDebt--; this.spawnEmber(now) }
    if (m === "choir") {
      this.moteDebt += this.look.mote.rate * (0.4 + 0.6 * k) * dt
      while (this.moteDebt >= 1) { this.moteDebt--; this.spawnMote(now) }
    }
    if (m === "rain") {
      const ease = k * k * (3 - 2 * k)
      this.rainDebt += this.look.rain.rate * RATE_AT[this.fury] * (0.12 + 0.88 * ease) * dt
      while (this.rainDebt >= 1) {
        this.rainDebt--
        if (this.rainLive >= RAIN_AT[this.fury]) { this.rainDebt = 0; break }
        if (this.spawnRain(now) < 0) break
      }
    }
  }

  /** A storm caught mid-air: for a jump straight to the freeze or the return. */
  private prefill(now: number): void {
    const sx = window.scrollX, sy = window.scrollY
    this.wind = this.look.rain.slant + WIND_AT[1]
    for (let k = 0; k < FREEZE_FILL; k++) {
      const i = this.spawnRain(now)
      if (i < 0) break
      this.y[i] = sy - 20 + Math.random() * (this.h + 40)
      this.x[i] = sx - 60 + Math.random() * (this.w + 120)
      // A caught storm hangs in every depth, so the nearer beads are plentiful too.
      const roll = Math.random()
      this.layer[i] = roll < 0.34 ? 0 : roll < 0.72 ? 1 : 2
    }
  }

  /** Bullet time reads best uncrowded: thin a storm caught at its height down to `max` drops, the far ones first (under the freeze's flash). */
  private thin(max: number): void {
    for (let pass = 0; pass < 3 && this.rainLive > max; pass++) {
      const odds = ((this.rainLive - max) / Math.max(1, this.rainLive)) * (pass === 0 ? 1.6 : 1.2)
      for (let i = 0; i < this.hw && this.rainLive > max; i++) {
        if (this.st[i] !== RAIN || (pass === 0 && this.layer[i] !== 0)) continue
        if (Math.random() < odds) this.kill(i)
      }
    }
  }

  /* ---------------------------------------------------------------- the weather's hits */

  /** The kick throws a gust. */
  shake(k: number): void {
    if (this.mode === "rain") this.gust += k * (0.1 + 0.07 * this.fury) * (this.look.rain.slant >= 0 ? 1 : -1)
  }

  /** The snare whips the rain back against the wind for a moment. */
  whip(k: number): void {
    if (this.mode === "rain") this.gust -= k * (0.07 + 0.05 * this.fury)
  }

  /**
   * Lightning from the top of the viewport at client x `cx`: a stem that comes down in short
   * straight runs, each kinked off the last and all of them leaning one way, thinning as it
   * goes; and two to four forks that leave it at a kink, run out to one side and taper to
   * nothing, the longest with a twig of its own.
   */
  strike(cx: number, now: number, power = 0): void {
    const sx = window.scrollX, sy = window.scrollY
    const B = this.bolt
    let n = 0
    // The harder the storm, the more the bolt forks, and its forks fork again.
    const forkOdds = 0.2 + 0.11 * power
    // One limb: from (x, y), heading `th` off straight down, `runs` runs, core from w0 to w1.
    const limb = (x: number, y: number, th: number, lean: number, runs: number, w0: number, w1: number, stride: number, forks: number): void => {
      let left = forks
      for (let k = 0; k < runs && n < BOLT_RUNS; k++) {
        // The heading wanders and is pulled back to the limb's lean, with the odd hard kink.
        th = lean + (th - lean) * 0.55 + (Math.random() - 0.5) * (Math.random() < 0.22 ? 2.1 : 0.95)
        const len = stride * (0.45 + Math.random() * 1.1)
        const nx = x + Math.sin(th) * len, ny = y + Math.cos(th) * len
        const o = n++ * 5
        B[o] = x + sx; B[o + 1] = y + sy; B[o + 2] = nx + sx; B[o + 3] = ny + sy
        B[o + 4] = w0 + (w1 - w0) * (k / Math.max(1, runs - 1))
        x = nx; y = ny
        // A fork leaves at a kink, to the side the kink threw it.
        if (left > 0 && k > 1 && k < runs - 3 && Math.random() < forkOdds) {
          left--
          const side = th >= lean ? 1 : -1
          const w = B[o + 4]! * 0.62
          const twigs = forks > 2 && left >= forks - 1 - power ? 1 + (power === 2 && Math.random() < 0.5 ? 1 : 0) : 0
          limb(x, y, th + side * 0.5, lean + side * (0.55 + Math.random() * 0.5), 5 + Math.floor(Math.random() * (7 + 3 * power)), w, 0.55, stride * 0.62, twigs)
        }
      }
    }
    const lean = (Math.random() - 0.5) * 0.5
    limb(cx, -28, lean, lean, Math.round((this.h * (0.6 + Math.random() * 0.32)) / 23), 2.4 + 0.3 * power, 1.5, 30, 4 + 2 * power)
    this.boltN = n
    this.boltAt = now
  }

  /** A dry-brush crimson bar over one real word (client rect), held a few frames, then gone. */
  redact(x: number, y: number, w: number, h: number, now: number): void {
    const o = (this.redAt++ % REDACTS) * 6
    const R = this.red
    R[o] = x + window.scrollX; R[o + 1] = y + window.scrollY; R[o + 2] = w; R[o + 3] = h; R[o + 4] = now; R[o + 5] = Math.random()
  }

  /* ---------------------------------------------------------------- the return, the end */

  /** Where the drop is (page px): the stage reads it from its cached rect and hands it over, so the storm never reads the page. */
  aim(x: number, y: number): void {
    this.ownerX = x
    this.ownerY = y
  }

  /**
   * The return: everything hangs a little longer, then one sink at the drop draws it all in. Every
   * particle follows the same flow (the same turn, the same easing, the inner ones leaving first),
   * so at any instant the streaks lie along one spiral field and no two paths cross.
   */
  private gather(_now: number): void {
    const far = Math.hypot(this.w, this.h)
    for (let i = 0; i < this.hw; i++) {
      const s = this.st[i]
      if (s === DEAD) continue
      if (s !== RAIN && s !== EMBER) { this.kill(i); continue }
      if (s === RAIN) this.rainLive--
      else this.layer[i] = 1
      this.st[i] = HOME
      const dx = this.x[i]! - this.ownerX, dy = this.y[i]! - this.ownerY
      const d = Math.max(SINK_R + 1, Math.hypot(dx, dy))
      this.hr[i] = d
      this.ha[i] = Math.atan2(dy, dx)
      // Its wave: mostly by distance, so each wave is a ring of the storm closing on the drop,
      // and partly by chance, so every wave reaches across the whole sheet.
      const wave = Math.min(3, Math.floor(4 * (0.62 * Math.min(1, d / (far * 0.75)) + 0.38 * Math.random())))
      this.life[i] = WAVES[wave]! + (Math.random() - 0.5) * 0.024
      // How far it flinches outward before the sink takes it (px).
      this.t[i] = 5 + 7 * Math.random()
    }
  }

  /**
   * Where homeward particle `i` is at the return's progress `k` (0..1), into `tmp2` (page coords).
   * The flinch, then the flight: drawn in on a steep curve (barely moving, then gone), along a
   * log spiral (the turn per e-fold of distance is the shader's), so it whips round the drop
   * faster the nearer it gets.
   */
  private homeXY(i: number, k: number): void {
    const arrive = this.life[i]!
    const flinch = k <= 0 ? 0 : Math.sin((Math.PI / 2) * Math.min(1, k / (RECOIL * 0.7)))
    const p = clamp01((k - RECOIL) / (arrive - RECOIL))
    const e = p * p * Math.sqrt(p) * (0.25 + 0.75 * p)
    const r0 = this.hr[i]!
    const d = SINK_R + (r0 - SINK_R + this.t[i]! * flinch * (1 - p) * (1 - p)) * (1 - e)
    const th = this.ha[i]! + SWIRL * Math.log(r0 / d)
    this.tmp2[0] = this.ownerX + Math.cos(th) * d
    this.tmp2[1] = this.ownerY + Math.sin(th) * d
  }

  /** Everything home at once: the verdict. */
  settle(): void {
    for (let i = 0; i < this.hw; i++) this.kill(i)
    this.mode = "done"
  }

  /** The storm lets go: no more rain, and what is in the air falls out of it. */
  blot(): void {
    this.mode = "done"
    this.fury = 0
    for (let i = 0; i < this.hw; i++) if (this.st[i] === HOME) this.kill(i)
  }

  /* ---------------------------------------------------------------- the loop */

  frame(now: number, dt: number, perf: number): void {
    const m = this.mode
    // The wind: the look's slant, harder with the fury, bent by each gust.
    this.gust *= Math.exp(-dt / 0.38)
    if (this.gust > 0.5) this.gust = 0.5
    else if (this.gust < -0.3) this.gust = -0.3
    // Bullet time: the storm's clock eases down to a few hundredths of the room's, and back.
    const slow = m === "frozen" || m === "home"
    this.timeScale += ((slow ? SLOW_MO : 1) - this.timeScale) * (1 - Math.exp(-dt / (slow ? 0.13 : 0.3)))
    if (!slow) {
      const target = m === "rain" ? this.look.rain.slant + WIND_AT[this.fury] + this.gust : this.look.rain.slant
      this.wind += (target - this.wind) * Math.min(1, dt * 10)
    }
    if (m === "drive" || m === "choir" || m === "rain") this.spawn(now, dt)
    if (this.live > 0) this.step(now, dt * this.timeScale, perf)
  }

  private step(now: number, dt: number, perf: number): void {
    const sy = window.scrollY, sx = window.scrollX
    const bottom = sy + this.h + 40
    const top = sy - this.h * 0.5
    const slant = this.wind
    const raining = this.mode === "rain"
    let gulped = 0
    const homeK = this.returnK(now)
    for (let i = 0; i < this.hw; i++) {
      const s = this.st[i]!
      if (s === DEAD) continue
      if (s === RAIN) {
        const layer = this.layer[i]!
        const term = this.look.rain.vMax * SPEED[layer as 0 | 1 | 2] * 1.15
        const vy = Math.min(term, this.vy[i]! + GRAVITY * dt * (0.5 + 0.25 * layer))
        this.vy[i] = vy
        this.vx[i]! += (vy * slant - this.vx[i]!) * Math.min(1, dt * (3 + 3 * this.fury))
        this.x[i]! += this.vx[i]! * dt
        this.y[i]! += vy * dt
        if (this.y[i]! > bottom) {
          if (!raining) { this.kill(i); continue }
          // Never lost: it rains again from the top.
          this.y[i] = sy - 10 - Math.random() * 80
          this.x[i] = this.respawnX(sx)
        }
        continue
      }
      if (s === MOTE) {
        const sd = this.seed[i]!
        this.x[i]! += (Math.sin(now * (0.9 + sd * 1.3) + sd * 40) * 18 + this.vx[i]!) * dt
        this.y[i]! += this.vy[i]! * dt
        if (now - this.t[i]! > this.life[i]! || this.y[i]! < top || this.y[i]! > bottom + 60 || this.mode === "done") this.kill(i)
        continue
      }
      if (s === EMBER) {
        // Thrown up, and still climbing: it accelerates as it goes and wavers on the draft.
        const sd = this.seed[i]!
        this.vy[i]! -= (240 + 520 * this.climb) * dt
        this.vx[i]! += (Math.sin(now * (2.6 + sd * 3.5) + sd * 30) * 150 + this.wind * 260 - this.vx[i]! * 0.9) * dt
        this.x[i]! += this.vx[i]! * dt
        this.y[i]! += this.vy[i]! * dt
        if (this.y[i]! < sy - 80 || this.y[i]! > bottom + 120) this.kill(i)
        continue
      }
      if (s === HOME && homeK >= this.life[i]!) { this.kill(i); gulped++ }
    }
    this.gulpN += gulped
    if (this.gulpN > 0 && perf - this.inkAt > 90) {
      this.inkAt = perf
      this.onGulp(this.ownerX - sx, this.ownerY - sy, this.gulpN)
      this.gulpN = 0
    }
  }
  /* ---------------------------------------------------------------- the frame's marks */

  /** Write this frame's marks (client coords) into `out`; returns how many. */
  pack(out: Float32Array, now: number): number {
    const ox = window.scrollX, oy = window.scrollY
    const top = oy - 90, bot = oy + this.h + 90
    const st = this.st, X = this.x, Y = this.y, VX = this.vx, VY = this.vy
    let n = 0
    const put = (ax: number, ay: number, bx: number, by: number, w: number, kind: number, tone: number, seed: number) => {
      if (n >= MAX_MARKS) return
      const o = n++ * MARK_FLOATS
      out[o] = ax; out[o + 1] = ay; out[o + 2] = bx; out[o + 3] = by
      out[o + 4] = w; out[o + 5] = kind; out[o + 6] = tone; out[o + 7] = seed
    }

    // The weather, far to near: needles, or in bullet time the droplets they really are.
    const bead = this.bullet
    const homeK = this.returnK(now)
    for (let layer = 0; layer < 3; layer++) {
      const shut = SHUTTER[layer as 0 | 1 | 2]
      const beadR = BEAD_R[layer as 0 | 1 | 2], beadVar = BEAD_VAR[layer as 0 | 1 | 2]
      for (let i = 0; i < this.hw; i++) {
        const s = st[i]!
        if (s === HOME && this.layer[i] === layer) {
          // In flight: the droplet drawn out along the path it has just covered, a ribbon of two
          // runs that follows the spiral's bend, and the faster it goes the longer and hotter
          // the ribbon, crimson to white, aimed at the drop.
          const R = beadR + beadVar * this.seed[i]!
          const p = clamp01((homeK - RECOIL) / (this.life[i]! - RECOIL))
          this.homeXY(i, Math.max(0, homeK - RIBBON))
          const fx = this.tmp2[0]!, fy = this.tmp2[1]!
          this.homeXY(i, Math.max(0, homeK - RIBBON * 0.45))
          const tx = this.tmp2[0]!, ty = this.tmp2[1]!
          this.homeXY(i, homeK)
          let hx = this.tmp2[0]!, hy = this.tmp2[1]!
          if (homeK < RECOIL) {
            // The vacuum takes hold: a shiver through everything.
            const sh = Math.sin((Math.PI * homeK) / RECOIL) * 1.3
            hx += Math.sin(now * 97 + this.seed[i]! * 61) * sh
            hy += Math.cos(now * 89 + this.seed[i]! * 43) * sh
          }
          if (hy < top || hy > bot) continue
          const stretch = Math.hypot(hx - tx, hy - ty)
          const fade = p > 0.9 ? (1 - p) / 0.1 : 1
          if (stretch < 2 * R + 3) {
            put(tx - ox, ty - oy, hx - ox, hy - oy, Math.max(0.8, 2 * R * (0.45 + 0.55 * fade)), MARK_DROPLET, layer, this.seed[i]!)
            continue
          }
          const burn = clamp01((stretch - 2 * R) / 70) * (0.5 + 0.5 * p)
          const rw = Math.max(0.9, Math.min(2 * R * 0.9, 1 + stretch / 45, 3.6)) * (0.5 + 0.5 * fade)
          // the ribbon's older run, cooler and finer, then the run that has just gone, white-hot
          if (Math.hypot(tx - fx, ty - fy) > 1.5) put(fx - ox, fy - oy, tx - ox, ty - oy, rw * 0.7, MARK_EMBER, burn * 0.5, this.seed[i]!)
          put(tx - ox, ty - oy, hx - ox, hy - oy, rw, MARK_EMBER, burn, this.seed[i]!)
          const ux = (hx - tx) / stretch, uy = (hy - ty) / stretch
          const beadW = Math.max(1, 2 * R * (1 - 0.65 * p)) * fade
          put(hx - ox - ux * 0.5, hy - oy - uy * 0.5, hx - ox, hy - oy, beadW, MARK_DROPLET, layer, this.seed[i]!)
          continue
        }
        if (s !== RAIN || this.layer[i] !== layer || Y[i]! < top || Y[i]! > bot) continue
        const R = beadR + beadVar * this.seed[i]!
        const vx = VX[i]!, vy = VY[i]!
        const sp = Math.hypot(vx, vy) || 1
        const x = X[i]! - ox, y = Y[i]! - oy
        if (bead > 0.02) {
          const len = sp * shut * this.timeScale
          put(x - (vx / sp) * len, y - (vy / sp) * len, x, y, this.r[i]! + (2 * R - this.r[i]!) * bead, MARK_DROPLET, layer, this.seed[i]!)
        } else {
          const len = Math.max(5, sp * shut)
          put(x - (vx / sp) * len, y - (vy / sp) * len, x, y, this.r[i]!, MARK_NEEDLE, layer, this.seed[i]!)
        }
      }
      if (layer === 0) {
        for (let i = 0; i < this.hw; i++) {
          if (st[i] !== MOTE || Y[i]! < top || Y[i]! > bot) continue
          const age = now - this.t[i]!
          const fade = Math.min(1, age * 2, (this.life[i]! - age) * 1.5)
          if (fade <= 0.05) continue
          put(X[i]! - ox, Y[i]! - oy, X[i]! - ox, Y[i]! - oy, this.r[i]! * (0.6 + 0.4 * fade), MARK_DOT, 0, this.seed[i]!)
        }
      }
    }

    // The embers, over the rain: a streak a shutter long, or in bullet time a hanging spark.
    for (let i = 0; i < this.hw; i++) {
      if (st[i] !== EMBER || Y[i]! < top || Y[i]! > bot) continue
      const vx = VX[i]!, vy = VY[i]!
      const sp = Math.hypot(vx, vy) || 1
      const len = Math.max(2.5, Math.min(70, sp * 0.034 * this.timeScale))
      const x = X[i]! - ox, y = Y[i]! - oy
      put(x - (vx / sp) * len, y - (vy / sp) * len, x, y, this.r[i]!, MARK_EMBER, this.life[i]!, this.seed[i]!)
    }

    // The bolt: at full light, all but out, at full light again, and then only its afterimage.
    const lit = now - this.boltAt
    if (lit >= 0 && lit < BOLT_LIFE) {
      const tone = lit < 0.045 ? 1 : lit < 0.075 ? 0.22 : lit < 0.115 ? 0.85 : 0.85 * Math.exp(-(lit - 0.115) / 0.045)
      const B = this.bolt
      for (let k = 0; k < this.boltN; k++) {
        const o = k * 5
        put(B[o]! - ox, B[o + 1]! - oy, B[o + 2]! - ox, B[o + 3]! - oy, 9 + 4.5 * B[o + 4]!, MARK_BOLT, tone, B[o + 4]!)
      }
    }

    // Redactions over everything.
    for (let k = 0; k < REDACTS; k++) {
      const o = k * 6
      const R = this.red
      const age = now - R[o + 4]!
      if (age < 0 || age >= REDACT_LIFE) continue
      const w = (R[o + 2]! + 8) * Math.min(1, age / 0.035), h = R[o + 3]! + 4
      if (w < 2) continue
      const x = R[o]! - ox - 4, y = R[o + 1]! - oy - 2 + h / 2
      const tilt = (R[o + 5]! - 0.5) * 0.05 * w
      put(x, y - tilt / 2, x + w, y + tilt / 2, h, MARK_REDACT, 0, R[o + 5]!)
    }
    return n
  }
}
/* ================================================================== the levitation */

/** One lifted word. A custom element, so no `span` rule or `:nth-of-type` on the page ever counts it. */
const LEV_TAG = "rq-w"
/** What is never cut into words: everything the stage holds sacred, and the stamps (a stamp's word is knocked out of its block). */
const LEV_WHOLE = `${SACRED}, .bs-stamp, ${LEV_TAG}`
/** What lifts whole with the sentence it stands in: a stamp, a link, a run of code. Moved, and not one character of it touched. */
const LEV_ATOM = "code, kbd, samp, a[href], .bs-stamp"
/** The most words lifted at once (matches Blood wasm32 MAX_SIM_BODIES = 256). */
const LEV_MAX = MAX_SIM_BODIES

/*
 * Zero-g, in numbers (px, s, deg). Every word is a rigid body with a mass that grows with its
 * width, so "at" and "in" are light and zippy and "milliseconds" or a stamp drifts slow and heavy.
 */
const MASS_MIN = 0.7, MASS_MAX = 3.2
/** Bar 6's weakened gravity (px/s²; its line is still a floor), and the buoyant kick that lifts the light words off it (px/s, over mass). */
const G_STIR = 9
const STIR_KICK = [6, 16] as const
/** The choir's release, over mass: gentle slow buoyant lift, drift (px/s), and spin (deg/s). */
const FLOAT_KICK = [9, 20] as const
const FLOAT_DRIFT = 4.5
const FLOAT_SPIN = [0.6, 3.2] as const
/** Air: the share of speed kept per 60 Hz frame, in still air and in the return's thick vortex. */
const AIR_DRAG = 0.996
const SINK_DRAG = 0.985
/** Spin bleeds off faster than drift (a tumbling word fans the air), so a word turns, never whirls. */
const SPIN_DRAG = 0.98
/** The fastest a word may turn (deg/s): past this the air's drag on a tumbling word wins. */
const SPIN_MAX = 75
/**
 * A blow off a word's centre of mass: angular impulse = lever × impulse / moment of inertia, and a
 * bar's inertia goes with the square of its length, so Δω ≈ 6·f·Δv / w (f is where along it the
 * blow lands, a few percent off centre). Long words barely turn; "at" tumbles.
 */
const LEVER = [0.01, 0.03] as const
const DEG = 180 / Math.PI
/** The storm's draft: how hard the moving air drags a word toward its own speed (1/s, over mass), and how much of that pushes down the slant. */
const DRAFT = 0.9
const DRAFT_DOWN = 0.3
/** The walls: the viewport's margin (px), and the share of speed a bounce keeps. */
const WALL = 6
const RESTITUTION = 0.55
/**
 * Word on word, on the box shrunk to its glyphs' core height: a real collision (momentum kept,
 * RESTITUTION of the closing speed given back), then a gentle spring (px/s² per px of overlap) and
 * a positional nudge for words left resting against each other; the spatial hash's cell (px).
 */
const PUSH = 36
const CORE_H = 0.62
const GRID = 72
/** A shockwave: impulse ~ strength × SHOCK / (distance + 80) px/s, over mass, at most SHOCK_MAX. */
const SHOCK = 9000
const SHOCK_MAX = 80
/**
 * The return: the recoil's outward push (px/s², over mass); the well (pull = WELL / (r² + R0²)
 * px/s², softened inside R0 so nothing is flung out the far side); the vortex's share of that
 * pull, turned a quarter; and how near the drop a word must come to be swallowed (px).
 */
const RECOIL_PUSH = 420
const WELL = 1.1e8
const WELL_R0 = 150
const VORTEX = 0.62
const SWALLOW_R = 22

const rand = (r: readonly [number, number]) => r[0] + Math.random() * (r[1] - r[0])
const sign = () => (Math.random() < 0.5 ? -1 : 1)
/** The spin (deg/s) a blow of `dv` px/s, landing `s`-wards off centre, gives a word `w` px long. */
const torque = (dv: number, w: number, s = sign()) => s * rand(LEVER) * 6 * dv / Math.max(24, w) * DEG

/** A text node the levitation has cut into words: the node itself is kept and goes back exactly as it was. */
interface LevCut { orig: Text; parent: Node; parts: ChildNode[]; els: HTMLElement[]; was: DOMRect[] }
/** An inline element lifted whole: where it stood, and its style attribute as found (it goes back exactly). */
interface LevAtom { el: HTMLElement; was: DOMRect; style: string | null }

/** One word in the air. */
interface Body {
  el: HTMLElement
  /** Rest centre (page px) and size. */
  ox: number; oy: number; w: number; h: number
  /** The highest its top may rise (page px): the viewport's top when it was cut, or its own top if it stood above that. */
  ceil: number
  m: number
  /** Offset from rest (px), velocity (px/s), roll (deg) and spin (deg/s), depth (-1..1) and its speed. */
  x: number; y: number; vx: number; vy: number
  rot: number; vrot: number
  z: number; vz: number
  /** When the choir's release reaches it (s, on the levitation's clock); -1 once it has. */
  wake: number
  /** It stood inside the lockup: the lockup is no wall to it. */
  inLock: boolean
  /** Swallowed by the drop (0..1). */
  gone: number
  /** What was last written (px, deg, scale, opacity), so a still word costs nothing. */
  wx: number; wy: number; wr: number; ws: number; wsy: number; wo: number
  /** Its pose goes in one `transform` (a word we cut, or an atom with none of its own); else in `translate`, `rotate` and `scale`, which compose with the sheet's. */
  tf: boolean
}

type LevMode = "rest" | "stir" | "float" | "return" | "home"

/**
 * The choir lets go of gravity, and nothing gives it back until the verdict: a Newtonian
 * simulation of every word on or near the screen, stepped once a frame on the stage's clock.
 * Nothing is choreographed and nothing oscillates; every motion is a force or an impulse.
 *
 *   stir     bar 6..7: gravity weakens to a breath. Buoyancy kicks the lightest words near the
 *            top of the screen off their lines, and each kick of the 2x lifts a few more; they
 *            arc up a few px and settle back like dust in a cabin losing pressure.
 *   float    the choir: gravity is gone. A wave of buoyant impulses runs down the page, each
 *            word drifts on its own inertia through thin air (drag 0.996 a frame), turning slowly
 *            on its own spin and in depth, bouncing softly off the viewport, off the lockup and
 *            off each other (a soft spring on overlap, so they nudge like cargo and never mush).
 *            Every kick is a shockwave out of the drop. The storm adds a draft: the moving air
 *            drags each word toward its speed (light ones first) and down its slant, and every
 *            bolt of lightning is a shockwave from where it struck.
 *   freeze   the clock stops dead: every word hangs exactly where and how it was.
 *   return   a sink opens at the drop. For a tenth of the bar the pressure pushes everything
 *            out; then an inverse-square well with a vortex in it pulls every word in along a
 *            spiral, leaning into its flight, until the drop swallows it.
 *   home     (a release) a critically damped spring brings each word back to its line.
 *
 * Words are not elements, so each lifted text node is cut into `<rq-w>` inline blocks, one per
 * word, with the white space between them left as it was. That must not move a pixel, and it is
 * measured, never assumed: every word's box is read before the cut and after, and a node whose
 * words came out anywhere else (a flex row, a face that kerns across the cut, a balanced heading
 * that rebalanced) is put straight back and stays on the ground. The inline things that stand in
 * a sentence and are never cut (a stamp, a link, a run of code) lift whole with it: each is made
 * an inline block of exactly the box it had, under the same measurement, and one that will not
 * keep its box (or that the sheet already moves with `translate`, `rotate` or `scale`) stays
 * down. A body is moved only by one composited `transform` on its own layer (`will-change` while
 * it is up), or by `translate`, `rotate` and `scale` on an atom the sheet already transforms
 * (no layout, no repaint), and `restore` returns the very Text nodes it took and puts back every style attribute
 * as it found it, so the document afterwards is the document as found. (While a word is up, the
 * app must not remove or replace its text node; if it rewrites the whole element the cut is simply dropped.)
 */
class Levitation {
  private readonly cuts: LevCut[] = []
  private atoms: LevAtom[] = []
  private bodies: Body[] = []
  private state: "down" | "up" = "down"
  /** How far the float has gone: 0 not at all, 1 the 2x's stir, 2 the choir's float. */
  private stage = 0
  private mode: LevMode = "rest"
  /** The simulation's clock (s), its rate against the room's (0 in the freeze), and where that rate is going. */
  private clock = 0
  private dil = 1
  private dilGoal = 1
  /** The storm's hold (0 none, 1 rain, 2 overdrive, 3 apocalypse), and the air's speed this frame (px/s). */
  private gust = 0
  private air = 0
  /** The return: the sink (page px), when it opened (s, the levitation's clock) and how long its bar runs (s). */
  private sinkX = 0
  private sinkY = 0
  private tugAt = 0
  private tugFor = 1
  /** The way home's spring (rad/s). */
  private homeW = 10
  /** The lockup's box (page px), read when the words lift and again only after the layout changes (`relayout`), never in the frame loop. */
  private lock: { l: number; t: number; r: number; b: number } | null = null
  private lockDirty = true
  private readonly grid = new Map<number, number[]>()
  private readonly spare: number[][] = []
  private wasmSynced = false
  private wasmUsed = false
  private wasmSx = 0
  private wasmSy = 0

  constructor(private readonly root: HTMLElement) {}

  get count(): number { return this.bodies.length }
  /** 0 on the ground, 1 stirring (bar 6), 2 afloat. */
  get level(): number { return this.stage }
  /** Which physics engine is driving the floating words. */
  get engine(): "blood-wasm" | "js" { return this.wasmUsed || peekRequiemSimWasm() !== null ? "blood-wasm" : "js" }

  private syncToWasm(sim: NonNullable<ReturnType<typeof peekRequiemSimWasm>>, sx: number, sy: number): void {
    const n = Math.min(this.bodies.length, MAX_SIM_BODIES)
    sim.resetBodies(n)
    const buf = sim.bodiesF32
    for (let i = 0; i < n; i++) {
      const b = this.bodies[i]!
      // Pass client-relative rest coordinates so viewport walls, logo box, and drop sink all share one frame.
      sim.setBody(i, b.ox - sx, b.oy - sy, b.w, b.h, b.m, b.z)
      const o = i * BODY_FLOATS
      buf[o + BODY_X] = b.x
      buf[o + BODY_Y] = b.y
      buf[o + BODY_VX] = b.vx
      buf[o + BODY_VY] = b.vy
      buf[o + BODY_ROT] = b.rot
      buf[o + BODY_VROT] = b.vrot
      buf[o + BODY_Z] = b.z
    }
    this.wasmSx = sx
    this.wasmSy = sy
    this.wasmSynced = true
  }

  /**
   * Lift every word in reach. `settled`: already afloat (a jump straight into the freeze).
   * `stir`: only bar 6's first breath of it; the choir's float takes them on from there.
   */
  lift(beatSec: number, settled = false, stir = false): void {
    if (this.state === "down") {
      if (!this.cutAll()) return
      this.state = "up"
      this.build()
    }
    if (stir) {
      if (this.stage < 1) {
        this.stage = 1
        this.mode = "stir"
        this.puff(1, 0.7)
      }
      return
    }
    if (this.stage < 2) {
      this.stage = 2
      this.release(beatSec, settled)
    }
  }

  /** Cut and measure; false (and nothing changed) when nothing could be lifted. */
  private cutAll(): boolean {
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return false
    const tall = this.root.getBoundingClientRect().height
    this.cut()
    // Measured, never assumed. The atoms first: one whose box moved or changed size goes back down.
    for (let i = this.atoms.length - 1; i >= 0; i--) {
      const a = this.atoms[i]!, b = a.el.getBoundingClientRect()
      if (Math.abs(a.was.left - b.left) < 0.5 && Math.abs(a.was.top - b.top) < 0.5 && Math.abs(a.was.width - b.width) < 0.5 && Math.abs(a.was.height - b.height) < 0.5) continue
      this.ground(a)
      this.atoms.splice(i, 1)
    }
    // Then the words: one that is not exactly where it stood takes its whole node back down.
    for (let i = this.cuts.length - 1; i >= 0; i--) {
      const c = this.cuts[i]!
      let same = true
      for (let k = 0; k < c.els.length && same; k++) {
        const a = c.was[k]!, b = c.els[k]!.getBoundingClientRect()
        same = Math.abs(a.left - b.left) < 0.5 && Math.abs(a.width - b.width) < 0.5 && Math.abs(a.top + a.bottom - b.top - b.bottom) < 2
      }
      if (same) continue
      this.undo(c)
      this.cuts.splice(i, 1)
    }
    // And the sheet as a whole: not a hair taller or shorter, with the atoms or else without them.
    if (Math.abs(this.root.getBoundingClientRect().height - tall) > 0.01) {
      for (const a of this.atoms) this.ground(a)
      this.atoms = []
    }
    if (this.cuts.length === 0 || Math.abs(this.root.getBoundingClientRect().height - tall) > 0.01) { this.restore(); return false }
    return true
  }

  /** Cut every eligible text node on or near the screen into words, reading each word's box first. */
  private cut(): void {
    const vh = window.innerHeight
    const range = document.createRange()
    const plans: { node: Text; tokens: string[]; was: DOMRect[] }[] = []
    let total = 0
    const walker = document.createTreeWalker(this.root, NodeFilter.SHOW_TEXT)
    for (let n = walker.nextNode(); n && total < LEV_MAX; n = walker.nextNode()) {
      const node = n as Text
      const parent = node.parentElement
      if (!parent || !/\S/.test(node.data) || parent.closest(LEV_WHOLE)) continue
      range.selectNodeContents(node)
      const box = range.getBoundingClientRect()
      if (box.width < 2 || box.height < 4 || box.bottom < -vh * 0.3 || box.top > vh * 1.5) continue
      if (getComputedStyle(parent).whiteSpace.startsWith("pre")) continue
      const tokens = node.data.split(/(\s+)/)
      const was: DOMRect[] = []
      let at = 0
      for (const tok of tokens) {
        if (tok !== "" && !/^\s/.test(tok)) {
          range.setStart(node, at)
          range.setEnd(node, at + tok.length)
          const rects = range.getClientRects()
          // A word in two boxes (hyphenated, or broken to fit) cannot be one block.
          if (rects.length !== 1) { was.length = 0; break }
          was.push(rects[0]!)
        }
        at += tok.length
      }
      if (was.length === 0) continue
      plans.push({ node, tokens, was })
      total += was.length
    }
    // The atoms standing in those sentences: read each one's box and what will keep it. An inline
    // box is as tall as its face and its vertical padding takes no room; an inline block is as
    // tall as its line height and its padding does, so the line height becomes the face's own
    // height and the padding is taken back out with margins.
    const hosts = new Set<Element>()
    for (const p of plans) if (p.node.parentElement) hosts.add(p.node.parentElement)
    for (const host of hosts) {
      for (const el of host.children) {
        if (!(el instanceof HTMLElement) || !el.matches(LEV_ATOM)) continue
        const cs = getComputedStyle(el)
        const rects = el.getClientRects()
        if ((cs.display !== "inline" && cs.display !== "inline-block") || rects.length !== 1) continue
        // The sheet moves it already: its own translate, rotate and scale are not ours to take.
        if (cs.translate !== "none" || cs.rotate !== "none" || cs.scale !== "none") continue
        const was = rects[0]!
        this.atoms.push({ el, was, style: el.getAttribute("style") })
        // An inline block already (a stamp) lifts as it is.
        if (cs.display === "inline-block") continue
        const pt = parseFloat(cs.paddingTop) + parseFloat(cs.borderTopWidth), pb = parseFloat(cs.paddingBottom) + parseFloat(cs.borderBottomWidth)
        const st = el.style
        st.display = "inline-block"
        st.lineHeight = `${was.height - pt - pb}px`
        st.marginTop = `${-pt}px`
        st.marginBottom = `${-pb}px`
        st.textIndent = "0"
      }
    }
    for (const { node, tokens, was } of plans) {
      const parent = node.parentNode
      if (!parent) continue
      const frag = document.createDocumentFragment()
      const parts: ChildNode[] = []
      const els: HTMLElement[] = []
      for (const tok of tokens) {
        if (tok === "") continue
        if (/^\s/.test(tok)) {
          parts.push(frag.appendChild(document.createTextNode(tok)))
          continue
        }
        const el = document.createElement(LEV_TAG)
        el.textContent = tok
        els.push(el)
        parts.push(frag.appendChild(el))
      }
      parent.replaceChild(frag, node)
      this.cuts.push({ orig: node, parent, parts, els, was })
    }
  }

  /** A body for every lifted word and atom, at rest where it was measured. */
  private build(): void {
    const sx = window.scrollX, sy = window.scrollY
    const add = (el: HTMLElement, q: DOMRect, tf: boolean) => {
      const w = q.width, h = q.height
      // Its own compositor layer for as long as it is up: a word in flight never repaints the page.
      el.style.willChange = "transform"
      this.bodies.push({
        el, ox: q.left + w / 2 + sx, oy: q.top + h / 2 + sy, w, h,
        ceil: Math.min(q.top + sy, sy + WALL),
        m: Math.min(MASS_MAX, Math.max(MASS_MIN, 0.6 + w / 70)),
        x: 0, y: 0, vx: 0, vy: 0, rot: 0, vrot: 0, z: 0, vz: 0,
        wake: Infinity, inLock: false, gone: 0,
        wx: 0, wy: 0, wr: 0, ws: 1, wsy: 1, wo: 1, tf,
      })
    }
    for (const c of this.cuts) for (let k = 0; k < c.els.length; k++) add(c.els[k]!, c.was[k]!, true)
    for (const a of this.atoms) add(a.el, a.was, getComputedStyle(a.el).transform === "none")
    this.readLock(true)
    const L = this.lock
    if (L) for (const b of this.bodies) b.inLock = b.ox > L.l && b.ox < L.r && b.oy > L.t && b.oy < L.b
    this.wasmSynced = false
  }

  /** The layout may have moved (a resize): read the lockup again before the next step. */
  relayout(): void { this.lockDirty = true }

  /** The lockup's box in page px (the lockup is a wall to every word that did not stand in it). */
  private readLock(force = false): void {
    if (!force && !this.lockDirty) return
    this.lockDirty = false
    const lock = this.root.querySelector(".bs-lockup-mark") ?? this.root.querySelector(".bs-lockup")
    const q = lock?.getBoundingClientRect()
    if (!q || q.width < 4 || q.height < 4) { this.lock = null; return }
    const sx = window.scrollX, sy = window.scrollY
    this.lock = { l: q.left + sx, t: q.top + sy, r: q.right + sx, b: q.bottom + sy }
  }

  /**
   * Bar 6..7: buoyancy finds the lightest words first. A share of the light words near the top of
   * the screen still on their lines get a little kick up, harder with the kick `k` (0..1) that threw it.
   */
  puff(k: number, share = 0.14): void {
    if (this.mode !== "stir") return
    const vh = window.innerHeight, sy = window.scrollY
    const light = 1.2 + 0.45 * k
    for (const b of this.bodies) {
      if (b.m > light || b.y < -0.5 || Math.random() > share) continue
      const cy = b.oy - sy
      if (cy < 0 || cy > vh * 0.72) continue
      b.vy -= (rand(STIR_KICK) * (0.6 + 0.4 * k)) / b.m
      b.vx += ((Math.random() * 2 - 1) * 2) / b.m
      b.vrot += ((Math.random() * 2 - 1) * 5) / b.m
      b.vz += (Math.random() * 2 - 1) * 0.08
    }
    this.wasmSynced = false
  }

  /**
   * The choir: gravity is cut, and a wave of buoyant impulses runs down the page over about two
   * bars, the top first. `settled`: as if the words had been afloat a while already.
   */
  private release(beatSec: number, settled: boolean): void {
    this.mode = "float"
    if (this.bodies.length === 0) return
    let y0 = Infinity, y1 = -Infinity
    for (const b of this.bodies) { if (b.oy < y0) y0 = b.oy; if (b.oy > y1) y1 = b.oy }
    // Gravity releases smoothly from top of screen to bottom over ~4 s as the Choir enters.
    const wave = Math.min(5.2, Math.max(3.6, beatSec * 8))
    for (const b of this.bodies) {
      if (settled) this.drift(b)
      else b.wake = this.clock + ((b.oy - y0) / Math.max(1, y1 - y0)) * wave + Math.random() * 0.08
    }
    if (settled) this.write()
  }

  /** The release reaches one word: a buoyant impulse up, a little drift aside, a little spin. */
  private loose(b: Body): void {
    b.wake = -1
    b.vy -= rand(FLOAT_KICK) / b.m
    b.vx += ((Math.random() * 2 - 1) * FLOAT_DRIFT) / b.m
    b.vrot += (sign() * rand(FLOAT_SPIN)) / b.m
    b.vz += (Math.random() * 2 - 1) * 0.22
  }

  /** Where a word would be after a few seconds afloat: its impulse carried through the drag (v·τ·(1 − e^(−t/τ))). */
  private drift(b: Body): void {
    this.loose(b)
    const tau = 1 / (60 * -Math.log(AIR_DRAG)), t = 3.2
    const reach = tau * (1 - Math.exp(-t / tau)), keep = Math.exp(-t / tau)
    b.x = b.vx * reach
    b.y = Math.max(b.vy * reach, b.ceil - (b.oy - b.h / 2))
    b.rot = b.vrot * reach
    b.z = Math.max(-1, Math.min(1, b.vz * reach))
    b.vx *= keep; b.vy *= keep; b.vrot *= keep; b.vz *= keep
  }

  /** A shockwave out of a client point: every word pushed away from it, ~1/(d + 80), and set spinning. */
  shock(cx: number, cy: number, strength: number): void {
    if (this.state !== "up" || (this.mode !== "float" && this.mode !== "stir")) return
    const sx = window.scrollX, sy = window.scrollY
    for (const b of this.bodies) {
      if (b.gone > 0) continue
      const dx = b.ox + b.x - sx - cx, dy = b.oy + b.y - sy - cy
      const d = Math.hypot(dx, dy) || 1
      const imp = Math.min(SHOCK_MAX, (strength * SHOCK) / (d + 80)) / b.m
      if (imp < 0.4) continue
      b.vx += (dx / d) * imp
      b.vy += (dy / d) * imp
      // Struck a little off its centre of mass: a torque.
      b.vrot += torque(imp, b.w)
      b.vz += (Math.random() * 2 - 1) * imp * 0.004
    }
    this.wasmSynced = false
  }

  /** Lightning at client x `bx`: a blast out from the bolt's whole stem, sideways and a little down. */
  bolt(bx: number, strength: number): void {
    if (this.state !== "up" || this.mode !== "float") return
    const sx = window.scrollX
    for (const b of this.bodies) {
      if (b.gone > 0) continue
      const dx = b.ox + b.x - sx - bx
      const imp = Math.min(SHOCK_MAX, (strength * SHOCK * 0.9) / (Math.abs(dx) + 80)) / b.m
      if (imp < 0.4) continue
      const s = dx < 0 ? -1 : 1
      b.vx += s * imp
      b.vy += imp * 0.25
      b.vrot += torque(imp, b.w, s)
    }
    this.wasmSynced = false
  }

  /** The storm takes hold: only ever up a level (1 the rain, 2 overdrive, 3 apocalypse). */
  storm(level: number): void {
    if (this.state !== "up" || this.stage < 2 || level <= this.gust) return
    this.gust = level
  }

  /** The freeze: the clock stops, and every word hangs exactly where it is. */
  hold(): void {
    if (this.state !== "up") return
    this.dilGoal = 0
  }

  /** The return: the clock runs again and a sink opens at the drop (client px); its bar runs `ms`. */
  tug(cx: number, cy: number, ms: number): void {
    if (this.state !== "up" || this.mode === "return" || this.mode === "home") return
    this.mode = "return"
    this.dilGoal = 1
    this.sinkX = cx + window.scrollX
    this.sinkY = cy + window.scrollY
    this.tugAt = this.clock
    this.tugFor = Math.max(0.3, ms / 1000)
    for (const b of this.bodies) b.wake = -1
  }

  /** Back down: a critically damped spring brings each word home, all of them inside `ms`. */
  home(ms: number): void {
    if (this.state !== "up" || this.mode === "home") return
    this.mode = "home"
    this.dilGoal = this.dil = 1
    this.homeW = 9 / Math.max(0.2, ms / 1000)
  }

  /** One frame of the room's time (s); `air` is the storm's draft this frame (px/s). */
  step(dt: number, air: number): void {
    if (this.state !== "up" || this.bodies.length === 0 || this.mode === "rest") return
    this.air = air
    this.dil += (this.dilGoal - this.dil) * (1 - Math.exp(-dt / 0.045))
    if (this.dilGoal === 0 && this.dil < 0.004) this.dil = 0
    const h = dt * this.dil
    if (h <= 0) return
    const n = Math.min(4, Math.ceil(h * 60 - 1e-6))
    for (let k = 0; k < n; k++) this.integrate(h / n)
    this.write()
  }

  private integrate(dt: number): void {
    this.clock += dt
    const mode = this.mode
    const sx = window.scrollX, sy = window.scrollY, vw = window.innerWidth, vh = window.innerHeight
    if (mode === "float" || mode === "stir") this.readLock()

    // Real compiled Blood wasm32 rigid-body physics solver (0 unsafe, ~0.049 ms/frame)!
    const sim = peekRequiemSimWasm()
    if (sim && mode !== "home" && this.bodies.length > 0 && this.bodies.length <= MAX_SIM_BODIES) {
      let wokeAny = false
      if (mode === "float") {
        for (const b of this.bodies) {
          if (b.wake >= 0 && this.clock >= b.wake) { this.loose(b); wokeAny = true }
        }
      }
      if (!this.wasmSynced || wokeAny || sx !== this.wasmSx || sy !== this.wasmSy) this.syncToWasm(sim, sx, sy)
      const simMode =
        mode === "stir" ? SIM_MODE.stir
        : mode === "return" ? SIM_MODE.return
        : this.gust > 0 ? SIM_MODE.storm
        : SIM_MODE.float
      const L = this.lock
      const retProg = mode === "return" ? Math.max(0, Math.min(1, (this.clock - this.tugAt) / this.tugFor)) : 0
      sim.stepBodies(
        dt,
        simMode,
        this.gust > 0 ? Math.max(0.4, Math.abs(this.air) / 480) : 0,
        vw,
        vh,
        L ? L.l - sx : -9999,
        L ? L.t - sy : -9999,
        L ? L.r - L.l : 0,
        L ? L.b - L.t : 0,
        this.sinkX - sx,
        this.sinkY - sy,
        retProg,
      )
      const buf = sim.bodiesF32
      for (let i = 0; i < this.bodies.length; i++) {
        const b = this.bodies[i]!
        const o = i * BODY_FLOATS
        b.x = buf[o + BODY_X]!
        b.y = buf[o + BODY_Y]!
        b.vx = buf[o + BODY_VX]!
        b.vy = buf[o + BODY_VY]!
        b.rot = buf[o + BODY_ROT]!
        b.vrot = buf[o + BODY_VROT]!
        b.z = buf[o + BODY_Z]!
        // Respect ceiling & Bar 19 drop swallow seamlessly
        const top = b.oy - b.h / 2 + b.y
        if ((mode === "stir" || mode === "float") && top < b.ceil) {
          b.y += b.ceil - top
          if (b.vy < 0) b.vy = -b.vy * RESTITUTION
          buf[o + BODY_Y] = b.y
          buf[o + BODY_VY] = b.vy
        }
        if (mode === "return" && retProg >= RECOIL) {
          const r = Math.hypot(this.sinkX - (b.ox + b.x), this.sinkY - (b.oy + b.y))
          if (r < SWALLOW_R + b.w * 0.12) b.gone = Math.min(1, b.gone + dt / 0.12)
        }
      }
      this.wasmUsed = true
      return
    }
    const drag = Math.pow(mode === "return" ? SINK_DRAG : AIR_DRAG, dt * 60)
    const spin = Math.pow(SPIN_DRAG, dt * 60)
    const k = mode === "return" ? (this.clock - this.tugAt) / this.tugFor : 0
    const w = this.homeW
    const draft = mode === "float" && this.gust > 0 ? DRAFT * (0.8 + 0.1 * this.gust) : 0
    for (const b of this.bodies) {
      if (b.gone >= 1 && mode !== "home") continue
      let ax = 0, ay = 0
      if (mode === "home") {
        // Critically damped, every degree of freedom: no overshoot, all home together.
        ax = -w * w * b.x - 2 * w * b.vx
        ay = -w * w * b.y - 2 * w * b.vy
        b.vrot += (-w * w * b.rot - 2 * w * b.vrot) * dt
        b.vz += (-w * w * b.z - 2 * w * b.vz) * dt
        b.gone = Math.max(0, b.gone - dt / 0.25)
      } else if (mode === "stir") {
        ay = G_STIR
      } else if (mode === "float") {
        if (b.wake >= 0 && this.clock >= b.wake) this.loose(b)
        if (draft > 0) {
          // The moving air drags the word toward its own speed, and the rain beats it down the slant.
          const fx = (draft * (this.air - b.vx)) / b.m
          ax += fx
          ay += Math.abs(fx) * DRAFT_DOWN
        }
      } else {
        // The return: first the pressure's recoil, then the well and its vortex.
        let dx = this.sinkX - (b.ox + b.x), dy = this.sinkY - (b.oy + b.y)
        const r = Math.hypot(dx, dy) || 1
        dx /= r
        dy /= r
        if (k < RECOIL) {
          ax -= (dx * RECOIL_PUSH) / b.m
          ay -= (dy * RECOIL_PUSH) / b.m
        } else {
          const pull = WELL / (r * r + WELL_R0 * WELL_R0)
          ax += (dx + dy * VORTEX) * pull
          ay += (dy - dx * VORTEX) * pull
          // It leans into its flight: the roll is drawn toward its heading (folded to stay upright), the faster the more.
          const sp = Math.hypot(b.vx, b.vy)
          if (sp > 15) {
            let head = (Math.atan2(b.vy, b.vx) * 180) / Math.PI
            if (head > 90) head -= 180
            else if (head < -90) head += 180
            const goal = head * Math.min(1, sp / 420) * 0.7
            b.vrot += ((goal - b.rot) * 30 - b.vrot * 6) * dt
          }
          if (r < SWALLOW_R + b.w * 0.12) b.gone = Math.min(1, b.gone + dt / 0.12)
        }
      }
      b.vx = (b.vx + ax * dt) * drag
      b.vy = (b.vy + ay * dt) * drag
      b.x += b.vx * dt
      b.y += b.vy * dt
      if (mode !== "home") {
        b.vrot *= mode === "return" ? drag : spin
        if (b.vrot > SPIN_MAX) b.vrot = SPIN_MAX
        else if (b.vrot < -SPIN_MAX) b.vrot = -SPIN_MAX
        b.vz *= drag
      }
      b.rot += b.vrot * dt
      b.z += b.vz * dt
      if (b.z > 1) { b.z = 1; b.vz = -Math.abs(b.vz) * RESTITUTION }
      else if (b.z < -1) { b.z = -1; b.vz = Math.abs(b.vz) * RESTITUTION }
      if (mode === "stir" || mode === "float") this.walls(b, sx, vw)
    }
    if (mode === "stir" || mode === "float") this.collide(dt)
  }

  /** The viewport's walls, its ceiling, the lockup, and (in the stir) the word's own line as a floor. */
  private walls(b: Body, sx: number, vw: number): void {
    if (this.mode === "stir" && b.y > 0) {
      b.y = 0
      b.vy = b.vy > 6 ? -b.vy * 0.3 : 0
      b.vx *= 0.8
      b.vrot *= 0.6
      b.rot *= 0.85
    }
    let l = b.ox - b.w / 2 + b.x - sx
    if (l < WALL) {
      b.x += WALL - l
      l = WALL
      if (b.vx < 0) { b.vrot += torque(b.vx, b.w, b.vy > 0 ? -1 : 1); b.vx = -b.vx * RESTITUTION }
    }
    if (l + b.w > vw - WALL && b.w < vw - 2 * WALL) {
      b.x -= l + b.w - (vw - WALL)
      if (b.vx > 0) { b.vrot += torque(b.vx, b.w, b.vy > 0 ? 1 : -1); b.vx = -b.vx * RESTITUTION }
    }
    const top = b.oy - b.h / 2 + b.y
    if (top < b.ceil) {
      b.y += b.ceil - top
      if (b.vy < 0) { b.vrot += torque(b.vy, b.w, b.vx > 0 ? 1 : -1); b.vy = -b.vy * RESTITUTION }
    }
    const L = this.lock
    if (!L || b.inLock) return
    const bl = b.ox - b.w / 2 + b.x, br = bl + b.w
    const bt = b.oy + b.y - (b.h * CORE_H) / 2, bb = bt + b.h * CORE_H
    if (br <= L.l || bl >= L.r || bb <= L.t || bt >= L.b) return
    // Out along the shallowest way in, the speed into it reflected.
    const pl = br - L.l, pr = L.r - bl, pt = bb - L.t, pb = L.b - bt
    const m = Math.min(pl, pr, pt, pb)
    if (m === pl) { b.x -= pl; if (b.vx > 0) b.vx = -b.vx * RESTITUTION }
    else if (m === pr) { b.x += pr; if (b.vx < 0) b.vx = -b.vx * RESTITUTION }
    else if (m === pt) { b.y -= pt; if (b.vy > 0) b.vy = -b.vy * RESTITUTION }
    else { b.y += pb; if (b.vy < 0) b.vy = -b.vy * RESTITUTION }
  }

  /** Word on word: a soft spring on every overlap of their cores, shared by inverse mass, through a spatial hash. */
  private collide(dt: number): void {
    const B = this.bodies, grid = this.grid
    for (const list of grid.values()) { list.length = 0; this.spare.push(list) }
    grid.clear()
    for (let i = 0; i < B.length; i++) {
      const b = B[i]!
      if (b.gone > 0) continue
      const l = b.ox - b.w / 2 + b.x, t = b.oy + b.y - (b.h * CORE_H) / 2
      const c0 = Math.floor(l / GRID), c1 = Math.floor((l + b.w) / GRID)
      const r0 = Math.floor(t / GRID), r1 = Math.floor((t + b.h * CORE_H) / GRID)
      for (let cx = c0; cx <= c1; cx++) {
        for (let cy = r0; cy <= r1; cy++) {
          const key = (cx + 32768) * 65536 + (cy + 32768)
          let list = grid.get(key)
          if (!list) { list = this.spare.pop() ?? []; grid.set(key, list) }
          list.push(i)
        }
      }
    }
    for (const [key, list] of grid) {
      if (list.length < 2) continue
      const cx = Math.floor(key / 65536) - 32768, cy = (key % 65536) - 32768
      for (let p = 0; p < list.length; p++) {
        const a = B[list[p]!]!
        const al = a.ox - a.w / 2 + a.x, ar = al + a.w, at = a.oy + a.y - (a.h * CORE_H) / 2, ab = at + a.h * CORE_H
        for (let q = p + 1; q < list.length; q++) {
          const b = B[list[q]!]!
          const bl = b.ox - b.w / 2 + b.x, br = bl + b.w, bt = b.oy + b.y - (b.h * CORE_H) / 2, bb = bt + b.h * CORE_H
          const ox = Math.min(ar, br) - Math.max(al, bl), oy = Math.min(ab, bb) - Math.max(at, bt)
          if (ox <= 0 || oy <= 0) continue
          // Once per pair: only in the cell that holds the overlap's corner.
          if (Math.floor(Math.max(al, bl) / GRID) !== cx || Math.floor(Math.max(at, bt) / GRID) !== cy) continue
          let nx = 0, ny = 0, pen: number
          if (ox < oy) { nx = al + ar < bl + br ? -1 : 1; pen = ox }
          else { ny = at + ab < bt + bb ? -1 : 1; pen = oy }
          const ia = 1 / a.m, ib = 1 / b.m, share = ia + ib
          // The normal runs from b to a: closing when their relative speed along it is negative.
          const vn = (a.vx - b.vx) * nx + (a.vy - b.vy) * ny
          let j = PUSH * pen * dt
          if (vn < 0) j += (-(1 + RESTITUTION) * vn) / share
          a.vx += nx * j * ia; a.vy += ny * j * ia
          b.vx -= nx * j * ib; b.vy -= ny * j * ib
          // Never left sunk in each other: a fifth of the overlap is taken out at once (position only, no speed).
          const fix = (0.2 * pen) / share
          a.x += nx * fix * ia; a.y += ny * fix * ia
          b.x -= nx * fix * ib; b.y -= ny * fix * ib
          // A glancing blow: friction on the contact (μ ≈ 0.3 of the impulse) turns each a little, opposite ways.
          const slide = nx !== 0 ? a.vy - b.vy : a.vx - b.vx
          if (Math.abs(slide) > 1 && j > 0.5) {
            const f = (slide > 0 ? 1 : -1) * (nx !== 0 ? nx : -ny)
            a.vrot += torque(0.3 * j * ia, a.w, -f)
            b.vrot += torque(0.3 * j * ib, b.w, f)
          }
        }
      }
    }
  }

  /** Every body's pose onto its element: translate, roll, and depth as scale (no layout, no 3D layers). */
  private write(): void {
    for (const b of this.bodies) {
      const depth = 1 + 0.06 * b.z
      const s = depth * (1 - 0.7 * b.gone)
      // A faint pitch in depth: the word foreshortens as it tips toward or away from the eye.
      const sy = s * (1 - 0.05 * Math.abs(b.z))
      const o = 1 - b.gone
      if (Math.abs(b.x - b.wx) < 0.04 && Math.abs(b.y - b.wy) < 0.04 && Math.abs(b.rot - b.wr) < 0.04 && Math.abs(s - b.ws) < 0.0015 && Math.abs(sy - b.wsy) < 0.0015 && o === b.wo) continue
      const st = b.el.style
      if (b.tf) st.transform = `translate3d(${b.x.toFixed(2)}px,${b.y.toFixed(2)}px,0) rotate(${b.rot.toFixed(2)}deg) scale(${s.toFixed(4)},${sy.toFixed(4)})`
      else {
        st.translate = `${b.x.toFixed(2)}px ${b.y.toFixed(2)}px`
        st.rotate = `${b.rot.toFixed(2)}deg`
        st.scale = `${s.toFixed(4)} ${sy.toFixed(4)}`
      }
      if (o !== b.wo) st.opacity = o < 1 ? o.toFixed(3) : ""
      b.wx = b.x; b.wy = b.y; b.wr = b.rot; b.ws = s; b.wsy = sy; b.wo = o
    }
  }

  /** Every word down and every text node back, now. */
  restore(): void {
    for (let i = this.cuts.length - 1; i >= 0; i--) this.undo(this.cuts[i]!)
    this.cuts.length = 0
    for (const a of this.atoms) this.ground(a)
    this.atoms = []
    this.bodies = []
    for (const list of this.grid.values()) list.length = 0
    this.grid.clear()
    this.lock = null
    this.lockDirty = true
    this.stage = 0
    this.gust = 0
    this.air = 0
    this.clock = 0
    this.dil = this.dilGoal = 1
    this.mode = "rest"
    this.state = "down"
  }

  /** An atom's style attribute back exactly as it was found. */
  private ground(a: LevAtom): void {
    if (a.style === null) a.el.removeAttribute("style")
    else a.el.setAttribute("style", a.style)
  }

  private undo(c: LevCut): void {
    const first = c.parts[0]
    // The app may have rewritten the element meanwhile: then its words stand and the cut is only dropped.
    if (first && first.parentNode === c.parent && !c.orig.isConnected) c.parent.insertBefore(c.orig, first)
    for (const part of c.parts) part.remove()
  }
}
/* ================================================================== the finales */

/** Bar 20, wordless: what the boom does to the whole viewport before the page is given back. */
export type FinaleKind = "shatter" | "bloom" | "caustic"

/** One finale in flight. */
interface FinaleRun {
  kind: FinaleKind
  /** When the boom landed (s, on rAF's clock). */
  at: number
  beat: number
  /** How long it holds the viewport (s): two bars of the song, the way back, and the wipe that returns the page. */
  total: number
  /** The caustic's wave phase: run forward, then back into the drop. */
  wave: number
  /** The second bell has rung; the shatter's plates have slammed home. */
  rung: boolean
  slammed: boolean
  /** Run #2: the return stinger is on its way to the moment the page goes back to the dark sheet. */
  tolled: boolean
}

const TAU = Math.PI * 2
/** How long the ink-mask wipe takes to part the dark sheet off the page (s). */
const WIPE_S = 1.8
/** The drop's colours, as the press has them: its own crimson, the ember it cools through, bone. */
const HEAT_RGB = [[0.8627, 0.1216, 0.2275], [0.97, 0.36, 0.25], [0.9569, 0.9294, 0.8941]] as const
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v)
const smooth = (v: number) => { const k = clamp01(v); return k * k * (3 - 2 * k) }
/** A sharp rise and a slow fall that peaks at 1 when `x === a`. */
const pulseAt = (x: number, a: number) => (x <= 0 ? 0 : (x / a) * Math.exp(1 - x / a))

/**
 * A camera shake on any element, as a composited translate. It jolts only up and to the left and
 * back, never right of or below where it stands: a translate that way would push the document's
 * edge out and grow its scroll width or height (on a page whose stage is `<body>` itself).
 */
function shakeEl(el: HTMLElement, px: number, ms: number): Animation {
  const f: Keyframe[] = []
  const n = 7
  for (let k = 0; k <= n; k++) {
    const d = k === n ? 0 : px * (1 - k / n) ** 1.4
    const s = k % 2 === 0 ? 1 : -1
    f.push({ translate: `${(-d * (s > 0 ? 1 : 0.2)).toFixed(2)}px ${(-d * 0.7 * (k % 3 === 0 ? 1 : 0.45)).toFixed(2)}px` })
  }
  f[0] = { translate: "0px 0px" }
  return el.animate(f, { duration: ms, easing: "linear" })
}

/* ================================================================== the stinger */

/** The voice line, fetched only once the song reaches bar 18 (nothing on a cold load). */
const NEATO_URL = "/audio/blood-is-neato.mp3"
const NEATO_TEXT = "blood for the blood god..."
/** How long the stamp holds (ms), and the voice's level: dry, no nave, so the whiplash lands. */
const NEATO_HOLD = 2600
const NEATO_GAIN = 0.92
let neatoBuf: AudioBuffer | null = null
let neatoLoad: Promise<AudioBuffer | null> | null = null

/** Fetch and decode the voice once per page; any failure (missing file, a page served in its place, a codec) is silence. */
function loadNeato(): Promise<AudioBuffer | null> {
  if (neatoLoad) return neatoLoad
  const ac = typeof fetch === "function" ? sfxContext() : null
  if (!ac) return Promise.resolve(null)
  neatoLoad = fetch(NEATO_URL)
    .then(res => (res.ok && !/text\/html/i.test(res.headers.get("content-type") ?? "") ? res.arrayBuffer() : null))
    .then(bytes => (bytes ? ac.decodeAudioData(bytes) : null))
    .then(buf => (neatoBuf = buf), () => null)
  return neatoLoad
}

/**
 * The whiplash after the Requiem: the sheet has parted and the page is whole again, a breath of
 * silence, and then a bright, dry, far too happy voice says it, and a sunny little stamp pops
 * out beside the drop, holds, and pops away. It outlives the stage's graceful teardown (the page
 * is already clean under it) and dies at once on `kill` (a reset, a stop, a new run).
 */
class Neato {
  private el: HTMLElement | null = null
  private src: AudioBufferSourceNode | null = null
  private gain: GainNode | null = null
  private timer = 0
  private run = 0
  /** Muting the site silences the voice and takes the stamp at once. */
  private unmute: (() => void) | null = null

  /** Start fetching the voice (bars 18 to 20, and only if anything may sound). */
  prefetch(): void {
    if (sfxAudible()) void loadNeato()
  }

  get live(): boolean { return this.el !== null }

  fire(root: HTMLElement): void {
    this.kill()
    const run = ++this.run
    if (sfxAudible()) {
      if (neatoBuf) this.say(neatoBuf)
      else if (neatoLoad) {
        const asked = performance.now()
        void neatoLoad.then(buf => { if (buf && run === this.run && this.el && performance.now() - asked < 700) this.say(buf) })
      }
    }
    // Summon Hemo-chan the Blood God: Midnight Berry Dark Kawaii Mode stays until reload!
    activateHemoKawaiiMode()
    this.pop(root)
    this.unmute = subscribeSfx(() => { if (!sfxAudible()) this.kill() })
  }

  private say(buf: AudioBuffer): void {
    const ac = sfxContext()
    if (!ac || buf.sampleRate <= 0) return
    try {
      const src = ac.createBufferSource()
      src.buffer = buf
      const gain = ac.createGain()
      gain.gain.value = NEATO_GAIN
      const analyser = ac.createAnalyser()
      analyser.fftSize = 256
      analyser.smoothingTimeConstant = 0.45
      src.connect(gain).connect(analyser).connect(ac.destination)
      window.dispatchEvent(new CustomEvent("hemo:speak", { detail: { analyser, speaking: true } }))
      src.onended = () => {
        if (this.src !== src) return
        window.dispatchEvent(new CustomEvent("hemo:speak", { detail: { analyser: null, speaking: false } }))
        src.disconnect()
        gain.disconnect()
        analyser.disconnect()
        this.src = null
        this.gain = null
      }
      src.start()
      this.src = src
      this.gain = gain
    } catch {
      this.src = this.gain = null
    }
  }

  /** The stamp: a bone pill printed in crimson beside the drop, sprung in, held, sprung out, gone. */
  private pop(root: HTMLElement): void {
    const el = document.createElement("div")
    el.dataset.rqfxNeato = ""
    el.setAttribute("role", "status")
    el.textContent = NEATO_TEXT
    const st = el.style
    st.cssText = [
      "position:fixed", "left:0", "top:0", "z-index:2147483000", "pointer-events:none", "user-select:none", "-webkit-user-select:none",
      "padding:7px 15px 7px 14px", "border-radius:999px", "background:#f4ede4", "color:#dc1f3a", "border:2px solid #dc1f3a",
      "font:700 15px/1.2 \"IBM Plex Mono\",ui-monospace,monospace", "letter-spacing:.08em", "white-space:nowrap",
      "box-shadow:0 0 0 3px #0a0a0a,0 8px 28px rgba(220,31,58,.38)", "transform-origin:12% 50%", "opacity:0",
    ].join(";")
    document.body.appendChild(el)
    this.el = el
    // Beside the drop and a little below it, kept wholly on screen (it never adds a scrollbar).
    const vw = document.documentElement.clientWidth, vh = window.innerHeight
    const hemoLogo = (root.querySelector(".hemo-logo-wrap") ?? root.querySelector(".hemo-logo-svg"))?.getBoundingClientRect()
    const drop = (hemoLogo && hemoLogo.width > 0 ? hemoLogo : root.querySelector(".bs-lockup-drop")?.getBoundingClientRect())
    const mark = (hemoLogo && hemoLogo.width > 0 ? hemoLogo : (root.querySelector(".bs-lockup-mark") ?? root.querySelector(".bs-lockup"))?.getBoundingClientRect())
    const box = el.getBoundingClientRect()
    let x: number, y: number
    if (drop && drop.width > 0 && drop.bottom > 0 && drop.top < vh) {
      // Right beside Hemo-chan's transformed logo: her own cheerful speech bubble!
      const right = Math.max(drop.right, mark && mark.width < vw * 0.7 ? mark.right : drop.right)
      x = right + 18
      y = drop.top + drop.height * 0.56 - box.height / 2
    } else { x = vw / 2 - box.width / 2; y = vh * 0.4 }
    x = Math.max(8, Math.min(vw - box.width - 8, x))
    y = Math.max(8, Math.min(vh - box.height - 8, y))
    st.left = `${x.toFixed(1)}px`
    st.top = `${y.toFixed(1)}px`
    st.opacity = "1"
    el.animate(
      [
        { transform: "scale(0.6) rotate(-4deg)", opacity: 0 },
        { transform: "scale(1.06) rotate(-2.6deg)", opacity: 1, offset: 0.55 },
        { transform: "scale(0.98) rotate(-1.8deg)", opacity: 1, offset: 0.8 },
        { transform: "scale(1) rotate(-2deg)", opacity: 1 },
      ],
      { duration: 460, easing: "cubic-bezier(0.2, 0.9, 0.3, 1.2)", fill: "forwards" },
    )
    this.timer = window.setTimeout(() => {
      this.timer = 0
      if (this.el !== el) return
      const out = el.animate(
        [
          { transform: "scale(1) rotate(-2deg)", opacity: 1 },
          { transform: "scale(1.08) rotate(-3deg)", opacity: 1, offset: 0.3 },
          { transform: "scale(0.4) rotate(6deg)", opacity: 0 },
        ],
        { duration: 260, easing: "cubic-bezier(0.5, 0, 0.75, 0)", fill: "forwards" },
      )
      out.onfinish = () => { if (this.el === el) this.drop() }
    }, 460 + NEATO_HOLD)
  }

  private drop(): void {
    this.el?.remove()
    this.el = null
    this.unmute?.()
    this.unmute = null
  }

  /** Gone now: the stamp, its timer, and the voice. */
  kill(): void {
    this.run++
    if (this.timer) { clearTimeout(this.timer); this.timer = 0 }
    this.drop()
    document.querySelectorAll("[data-rqfx-neato]").forEach(el => el.remove())
    const src = this.src
    this.src = null
    if (src) {
      src.onended = null
      try { src.stop() } catch { /* already over */ }
      src.disconnect()
    }
    this.gain?.disconnect()
    this.gain = null
  }
}
/* ================================================================== the page's moving parts */

/**
 * The few things on the page itself that move with the beat, written straight onto them and
 * nothing else: the headings and the lockup struck off register (`translate`), the drop breathing
 * on the kick (`scale`) and taking its heat's colour (`--rq-drop`, on the drop alone), and the
 * vignette's weight (`opacity`). Each is composited, promoted with `will-change` only while it
 * moves, and each property goes back exactly as it was found.
 */
class PagePlate {
  private slips: HTMLElement[] = []
  private drop: HTMLElement | null = null
  private vig: HTMLElement | null = null
  /** What each touched element had of the properties we write, as found. */
  private readonly found = new Map<HTMLElement, { attr: boolean; translate: string; scale: string; willChange: string; heat: string }>()
  private sx = 0
  private sy = 0
  private slipOn = false
  /** The drop's scale as last written (the stage reads the drop's rect at rest through it). */
  dropScale = 1
  private breatheOn = false
  private vo = -1

  attach(root: HTMLElement, vignette: HTMLElement | null): void {
    this.restore()
    this.vig = vignette
    this.slips = [...root.querySelectorAll<HTMLElement>("h2, h3, .bs-lockup")]
    this.drop = root.querySelector<HTMLElement>(".bs-lockup-drop")
  }

  private keep(el: HTMLElement): CSSStyleDeclaration {
    const st = el.style
    if (!this.found.has(el)) this.found.set(el, { attr: el.hasAttribute("style"), translate: st.translate, scale: st.scale, willChange: st.willChange, heat: st.getPropertyValue("--rq-drop") })
    return st
  }

  /** The red plate off register: the headings and the lockup at (x, y) px, or home. */
  slip(on: boolean, x: number, y: number): void {
    if (!on) x = y = 0
    if (on !== this.slipOn) {
      this.slipOn = on
      for (const el of this.slips) this.keep(el).willChange = on ? "translate" : this.found.get(el)!.willChange
    }
    if (Math.abs(x - this.sx) < 0.05 && Math.abs(y - this.sy) < 0.05) return
    this.sx = x
    this.sy = y
    const v = x === 0 && y === 0 ? "" : `${x.toFixed(2)}px ${y.toFixed(2)}px`
    for (const el of this.slips) this.keep(el).translate = v || this.found.get(el)!.translate
  }

  /** The drop breathing with the kick (`s` its scale), or at rest. */
  breathe(on: boolean, s: number): void {
    const el = this.drop
    if (!el) return
    if (!on) s = 1
    if (on !== this.breatheOn) {
      this.breatheOn = on
      this.keep(el).willChange = on ? "scale" : this.found.get(el)!.willChange
    }
    if (Math.abs(s - this.dropScale) < 0.0015) return
    this.dropScale = s
    this.keep(el).scale = s === 1 ? this.found.get(el)!.scale : s.toFixed(4)
  }

  /** The drop's own colour (an `rgb()`), or its own again. */
  heat(rgb: string | null): void {
    const el = this.drop
    if (!el) return
    const st = this.keep(el)
    if (rgb) st.setProperty("--rq-drop", rgb)
    else st.removeProperty("--rq-drop")
  }

  vignette(v: number): void {
    if (!this.vig || Math.abs(v - this.vo) < 0.004) return
    this.vo = v
    this.vig.style.opacity = v.toFixed(3)
  }

  /** Home: off register no more, the drop at rest (the vignette and the heat keep their own). */
  calm(): void {
    this.slip(false, 0, 0)
    this.breathe(false, 1)
  }

  /** Every property back exactly as found. */
  restore(): void {
    for (const [el, f] of this.found) {
      const st = el.style
      st.translate = f.translate
      st.scale = f.scale
      st.willChange = f.willChange
      if (f.heat) st.setProperty("--rq-drop", f.heat)
      else st.removeProperty("--rq-drop")
      if (!f.attr && el.getAttribute("style") === "") el.removeAttribute("style")
    }
    this.found.clear()
    this.slips = []
    this.drop = this.vig = null
    this.sx = this.sy = 0
    this.slipOn = this.breatheOn = false
    this.dropScale = 1
    this.vo = -1
  }
}

/* ================================================================== the idol stage (Run #2) */

/** What the encore's idol stage throws: hearts, twinkles, notes, ribbon confetti and sparks. */
const P_HEART = 0, P_STAR = 1, P_NOTE = 2, P_NOTE2 = 3, P_RIBBON = 4, P_SPARK = 5
const IDOL_GLYPHS = ["♥", "✦", "♪", "♫"] as const
/** Pastel candy: pink, rose, gold, sky, lilac, mint, coral, butter. */
const IDOL_COLORS = ["#ff8fc7", "#ffb3d9", "#ffd36e", "#9fe3ff", "#c6a8ff", "#a8ffcf", "#ff9a8b", "#fff2a8"] as const
const IDOL_CAP = 900
const IDOL_SPRITE = 64
/** Radial speedlines per frame. */
const SPEEDLINES = 56
/** A sakura petal, whirled by the key change's hurricane (drawn, not a glyph). */
const P_PETAL = 6
const PETAL_COLORS = ["#ffc9de", "#ffb3d9", "#fff0f6", "#ff9ccc"] as const

/** Set-piece 1, the dome's light rig: six follow-spots from the stage floor (where, colour, phase). */
const BEAMS = [
  { fx: 0.05, col: "#ff6fb5", ph: 0.0 },
  { fx: 0.23, col: "#ffd36e", ph: 1.7 },
  { fx: 0.4, col: "#8fe3ff", ph: 3.1 },
  { fx: 0.6, col: "#b99cff", ph: 0.9 },
  { fx: 0.77, col: "#ffd36e", ph: 2.4 },
  { fx: 0.95, col: "#ff8fc7", ph: 4.2 },
] as const

/** Set-piece 2, the shooting-star strikes: a prismatic beam (pink and cyan halos either side of a white-gold core). */
const STRIKE_LAYERS = [
  { col: "#ff6fb5", w: 20, off: -3.5, a: 0.42 },
  { col: "#7fe6ff", w: 20, off: 3.5, a: 0.42 },
  { col: "#ffe39a", w: 8, off: 0, a: 0.9 },
  { col: "#ffffff", w: 2.6, off: 0, a: 1 },
] as const
const STRIKE_CAP = 16
/** The shockwave's pastel rainbow, round the ring. */
const RAINBOW = ["#ff8fc7", "#ffd36e", "#fff2a8", "#a8ffcf", "#9fe3ff", "#c6a8ff", "#ff8fc7"] as const

/** Set-piece 3, the meteor shower: comet sprites (tail to a white head at COMET_HEAD), per colour. */
const COMET_COLORS = ["#ffd36e", "#ff8fc7", "#9fe3ff", "#fff2a8", "#ffb3d9"] as const
const METEOR_CAP = 280
const COMET_W = 256, COMET_H = 24, COMET_HEAD = 236

/** A hex colour at alpha `a` (#rrggbbaa). */
const hexA = (hex: string, a: number) => hex + Math.round(clamp01(a) * 255).toString(16).padStart(2, "0")

interface Strike { x0: number; y0: number; x1: number; y1: number; age: number; travel: number; life: number; boomed: boolean; power: number }
interface Flare { x: number; y: number; age: number; life: number; size: number; rot: number }
interface Shock { x: number; y: number; age: number; life: number; r: number }

/**
 * The idol's concert through bar 13. At the key change the rig goes dark,
 * and the last airborne confetti chars and blows away into the firestorm.
 * A jump straight to the eclipse freezes any remaining particles in crimson.
 * Nothing here touches the page; `detach` removes the canvas.
 */
class IdolShow {
  private canvas: HTMLCanvasElement | null = null
  private ctx: CanvasRenderingContext2D | null = null
  private sprites: HTMLCanvasElement[] = []
  private darkSprites: HTMLCanvasElement[] = []
  private dpr = 1
  private w = 0
  private h = 0
  private readonly x = new Float32Array(IDOL_CAP)
  private readonly y = new Float32Array(IDOL_CAP)
  private readonly vx = new Float32Array(IDOL_CAP)
  private readonly vy = new Float32Array(IDOL_CAP)
  private readonly rot = new Float32Array(IDOL_CAP)
  private readonly vr = new Float32Array(IDOL_CAP)
  private readonly size = new Float32Array(IDOL_CAP)
  private readonly age = new Float32Array(IDOL_CAP)
  private readonly life = new Float32Array(IDOL_CAP)
  private readonly seed = new Float32Array(IDOL_CAP)
  private readonly kind = new Uint8Array(IDOL_CAP)
  private readonly color = new Uint8Array(IDOL_CAP)
  private readonly alive = new Uint8Array(IDOL_CAP)
  /** Where each one was when the drop began to swallow it: distance and bearing from the drop. */
  private readonly r0 = new Float32Array(IDOL_CAP)
  private readonly a0 = new Float32Array(IDOL_CAP)
  private next = 0
  private live = 0
  private lines = 0
  private flashAmp = 0
  /** The dark turn: 0 candy, 1 crimson and black; the freeze's clock; the drop's pull. */
  private darkK = 0
  private dark = false
  private timeScale = 1
  private suckAt = -1
  private suckFor = 1
  private suckX = 0
  private suckY = 0
  private cleared = true
  private burning = false
  /** Which of the stage's particles ride the key change's hurricane. */
  private readonly swirlF = new Uint8Array(IDOL_CAP)
  /** Set-piece 1: the rig's level (eased to its goal), its kick flare, how wide it throws, its sweep clock. */
  private beamK = 0
  private beamGoal = 0
  private beamFlare = 0
  private beamWide = 0
  private beamWideGoal = 0
  private beamT = 0
  private beamOmega = 1.4
  /** Set-piece 2: the strikes in flight, their star-flares and their shockwaves. */
  private readonly strikes: Strike[] = []
  private readonly flares: Flare[] = []
  private readonly shocks: Shock[] = []
  /** Set-piece 3: the shower's rate (comets/s, eased to its goal) and its comets. */
  private showerGoal = 0
  private showerK = 0
  private meteorAcc = 0
  private meteors = 0
  private cometSprites: HTMLCanvasElement[] = []
  private readonly mx = new Float32Array(METEOR_CAP)
  private readonly my = new Float32Array(METEOR_CAP)
  private readonly mvx = new Float32Array(METEOR_CAP)
  private readonly mvy = new Float32Array(METEOR_CAP)
  private readonly mlen = new Float32Array(METEOR_CAP)
  private readonly msz = new Float32Array(METEOR_CAP)
  private readonly ma = new Float32Array(METEOR_CAP)
  private readonly mage = new Float32Array(METEOR_CAP)
  private readonly mcol = new Uint8Array(METEOR_CAP)
  private readonly malive = new Uint8Array(METEOR_CAP)

  get count(): number { return this.live + this.meteors }

  attach(): void {
    if (this.canvas?.isConnected) return
    const c = document.createElement("canvas")
    c.dataset.rqfxLayer = "idol"
    c.setAttribute("aria-hidden", "true")
    c.style.cssText = "z-index:32;width:100vw;height:100vh"
    document.body.appendChild(c)
    this.canvas = c
    this.ctx = c.getContext("2d")
    if (this.sprites.length === 0) this.paintSprites()
    this.resize()
    window.addEventListener("resize", this.resize)
  }

  detach(): void {
    window.removeEventListener("resize", this.resize)
    this.canvas?.remove()
    this.canvas = null
    this.ctx = null
    this.clear()
  }

  clear(): void {
    this.alive.fill(0)
    this.live = 0
    this.lines = this.flashAmp = this.darkK = 0
    this.dark = false
    this.timeScale = 1
    this.suckAt = -1
    this.burning = false
    this.cutLights()
  }

  /** One follow-spot tracks the actual singer through layout, scroll and the
   * last bounce of her entrance. Draw this on the dormant concert canvas. */
  solo(bar: number, sky: SkyFrame): void {
    const ctx = this.ctx
    if (!ctx) return
    const singer = document.querySelector<HTMLElement>(".hm-char-slot")?.getBoundingClientRect()
    const w = this.w, h = this.h
    const x = singer ? singer.left + singer.width / 2 : .11 * w
    const y = singer ? singer.top + singer.height * .51 : 130
    const r = (singer?.width || 96) * .5
    const floor = y + .91 * r
    const top = x + 2.18 * r, start = -1.21 * r
    // The rain shader catches the same beam on drops crossing its path.
    sky.spotX = top
    sky.spotY = start
    sky.poolX = x
    sky.poolY = floor
    const fade = smooth((bar - 11.98) / .15), flare = smooth((bar - 13.75) / .25)
    ctx.save()
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)
    this.cleared = false
    // The velvet scrim has an opening over the singer, so even the little
    // features on her face and the grille of the mic stay at full contrast.
    const scrim = ctx.createRadialGradient(x, y, r * .74, x, y, Math.max(r * 6, w * .65))
    scrim.addColorStop(0, "#08082800")
    scrim.addColorStop(.12, "#09072b73")
    scrim.addColorStop(.39, "#06082495")
    scrim.addColorStop(1, "#08072883")
    ctx.globalAlpha = fade
    ctx.fillStyle = scrim
    ctx.fillRect(0, 0, w, h)
    if (floor < 0 || start >= floor) { ctx.restore(); return }
    ctx.globalCompositeOperation = "lighter"
    // A soft cone made from angular slices of varying optical density.
    const beam = ctx.createLinearGradient(0, 0, 0, floor)
    beam.addColorStop(0, "#fff7dc")
    beam.addColorStop(.37, "#ffd68d")
    beam.addColorStop(.69, "#ffa55170")
    beam.addColorStop(1, "#ffad4300")
    ctx.fillStyle = beam
    for (let i = 1; i <= 32; i++) {
      const a = i / 32, half = r * (1.1 + .97 * a)
      ctx.globalAlpha = fade * (.006 + .011 * (1 - a) + .021 * flare)
      ctx.beginPath()
      ctx.moveTo(top - r * .26 * a, start)
      ctx.lineTo(top + r * .26 * a, start)
      ctx.lineTo(x + half + (x - top) * .06, floor + r * .19)
      ctx.lineTo(x - half + (x - top) * .06, floor + r * .19)
      ctx.fill()
    }
    const glow = (cx: number, cy: number, rx: number, ry: number, alpha: number) => {
      ctx.save()
      ctx.translate(cx, cy)
      ctx.scale(rx, ry)
      const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1)
      g.addColorStop(0, "#fff6ca")
      g.addColorStop(.25, "#ffc86797")
      g.addColorStop(.6, "#ff963d3f")
      g.addColorStop(1, "#ff843200")
      ctx.globalAlpha = fade * Math.min(1, alpha)
      ctx.fillStyle = g
      ctx.fillRect(-1, -1, 2, 2)
      ctx.restore()
    }
    glow(top - r * .45, -5, r * 1.66, r * 1.15, .49 + flare)
    glow(x, floor, r * 2.28, r * .32, .75 + .24 * flare)
    glow(x, floor, r * 1.79, r * .09, .71)
    glow(x, y, r * 2.5, r * 2.5, .13 + .87 * flare)
    if (flare > 0) glow(x, y, w, h, flare * flare)
    const t = bar - 12
    for (let i = 0; i < 69; i++) {
      const u = (i * .618034 + t * (.09 + .02 * (i % 5))) % 1
      const dx = Math.sin(i * 135.4 + t * .76) * r * (.4 + 1.35 * u)
      const sx = top + u * (x - top) + dx, sy = start + u * (floor - start)
      if (Math.hypot(sx - x, sy - y) < .92 * r) continue
      const pulse = .5 + .5 * Math.sin(i * 42 + t * 9)
      ctx.globalAlpha = fade * (.18 + .73 * pulse)
      ctx.fillStyle = "#fff4c8"
      ctx.beginPath()
      ctx.arc(sx, sy, .46 + .74 * pulse, 0, TAU)
      ctx.fill()
      if (pulse > .82) glow(sx, sy, 5, 6, pulse * .54)
    }
    ctx.textAlign = "center"
    ctx.textBaseline = "middle"
    for (let i = 0; i < 5; i++) {
      const u = (t * .91 + i / 5) % 1
      const nx = x + r * (.69 + 1.37 * u + .23 * Math.sin(u * 7 + i))
      const ny = y + r * (.11 - 2.53 * u)
      glow(nx, ny, 17, 17, .33)
      ctx.globalAlpha = fade * Math.sin(Math.PI * u) ** .6
      ctx.font = `${Math.round(14 + 9 * u)}px Georgia, serif`
      ctx.fillStyle = i % 2 ? "#ffe8b9" : "#ffd6e6"
      ctx.fillText(i % 2 ? "♪" : "♡", nx, ny)
    }
    ctx.restore()
  }
  /** The last few notes char and blow away in the updraft. */
  burn(): void {
    this.cutLights()
    this.burning = true
    this.lines = this.flashAmp = 0
    for (let i=0; i<IDOL_CAP; i++) {
      if (!this.alive[i]) continue
      this.swirlF[i] = 0
      this.kind[i] = P_SPARK
      this.vy[i] = -180-this.seed[i]!*320
      this.vx[i]! += (this.x[i]! < this.w*.6 ? -1 : 1)*160
      this.size[i] = 1+this.seed[i]!*3
      this.life[i] = this.age[i]!+.12+.37*this.seed[i]!
    }
  }

  /** The concert's lights, strikes and shower, gone at once (the dark turn and the teardown). */
  private cutLights(): void {
    this.beamK = this.beamGoal = this.beamFlare = this.beamWide = this.beamWideGoal = 0
    this.strikes.length = this.flares.length = this.shocks.length = 0
    this.showerGoal = this.showerK = this.meteorAcc = 0
    this.malive.fill(0)
    this.meteors = 0
  }

  private readonly resize = () => {
    const c = this.canvas
    if (!c) return
    this.dpr = Math.min(2, window.devicePixelRatio || 1)
    this.w = window.innerWidth
    this.h = window.innerHeight
    c.width = Math.round(this.w * this.dpr)
    c.height = Math.round(this.h * this.dpr)
    this.cleared = false
  }

  /** Every glyph in every candy colour (a white sticker edge), and each again in crimson on black. */
  private paintSprites(): void {
    const S = IDOL_SPRITE
    const paint = (glyph: string, fill: string, edge: string, glow: string): HTMLCanvasElement => {
      const c = document.createElement("canvas")
      c.width = c.height = S
      const g = c.getContext("2d")!
      g.textAlign = "center"
      g.textBaseline = "middle"
      g.font = `700 ${Math.round(S * 0.7)}px "HemoMPlus", "Hiragino Maru Gothic ProN", "Segoe UI Symbol", system-ui, sans-serif`
      g.shadowColor = glow
      g.shadowBlur = S * 0.12
      g.lineJoin = "round"
      g.lineWidth = S * 0.09
      g.strokeStyle = edge
      g.strokeText(glyph, S / 2, S * 0.54)
      g.shadowBlur = 0
      g.fillStyle = fill
      g.fillText(glyph, S / 2, S * 0.54)
      return c
    }
    for (const glyph of IDOL_GLYPHS) {
      for (const col of IDOL_COLORS) this.sprites.push(paint(glyph, col, "#fffaf2", col))
      this.darkSprites.push(paint(glyph, "#3a0710", RED, "#000"))
    }
    // A comet: a tapering wedge of light, its colour thickening to a white-hot head in a glow.
    const mid = COMET_H / 2
    for (const col of COMET_COLORS) {
      const c = document.createElement("canvas")
      c.width = COMET_W
      c.height = COMET_H
      const g = c.getContext("2d")!
      const tail = g.createLinearGradient(0, 0, COMET_HEAD, 0)
      tail.addColorStop(0, hexA(col, 0))
      tail.addColorStop(0.55, hexA(col, 0.35))
      tail.addColorStop(0.88, hexA(col, 0.85))
      tail.addColorStop(1, "#ffffff")
      g.fillStyle = tail
      g.beginPath()
      g.moveTo(0, mid)
      g.lineTo(COMET_HEAD, mid - 3.6)
      g.arc(COMET_HEAD, mid, 3.6, -Math.PI / 2, Math.PI / 2)
      g.closePath()
      g.fill()
      const head = g.createRadialGradient(COMET_HEAD, mid, 0, COMET_HEAD, mid, 11)
      head.addColorStop(0, "#ffffff")
      head.addColorStop(0.3, hexA(col, 0.75))
      head.addColorStop(1, hexA(col, 0))
      g.fillStyle = head
      g.fillRect(COMET_HEAD - 12, 0, 24, COMET_H)
      this.cometSprites.push(c)
    }
  }

  private spawn(kind: number, x: number, y: number, vx: number, vy: number, size: number, life: number): number {
    let i = this.next
    // A full stage overwrites its oldest.
    for (let n = 0; n < IDOL_CAP && this.alive[i]; n++) i = (i + 1) % IDOL_CAP
    this.next = (i + 1) % IDOL_CAP
    if (!this.alive[i]) this.live++
    this.alive[i] = 1
    this.kind[i] = kind
    this.x[i] = x; this.y[i] = y
    this.vx[i] = vx; this.vy[i] = vy
    this.rot[i] = (Math.random() - 0.5) * 0.6
    this.vr[i] = (Math.random() - 0.5) * (kind === P_RIBBON ? 9 : kind === P_STAR ? 5 : 2.4)
    this.size[i] = size
    this.age[i] = 0
    this.life[i] = life
    this.seed[i] = Math.random()
    this.color[i] = (Math.random() * IDOL_COLORS.length) | 0
    this.swirlF[i] = 0
    return i
  }

  /** A burst out of (cx, cy): hearts, twinkles and notes (and some sparks), `n` of them, thrown with `power`. */
  burst(cx: number, cy: number, n: number, power: number): void {
    if (this.dark || !this.canvas) return
    for (let k = 0; k < n; k++) {
      const r = Math.random()
      const kind = r < 0.42 ? P_HEART : r < 0.66 ? P_STAR : r < 0.78 ? P_NOTE : r < 0.88 ? P_NOTE2 : P_SPARK
      const a = Math.random() * TAU
      const sp = (220 + Math.random() * 560) * power
      const size = kind === P_SPARK ? 3 + Math.random() * 3 : 18 + Math.random() * 26 * (0.7 + 0.3 * power)
      this.spawn(kind, cx, cy, Math.cos(a) * sp, Math.sin(a) * sp * 0.8 - 160 * power, size, 1.3 + Math.random() * 1.4)
    }
  }

  /** Ribbon confetti (and a few twinkles) raining in from the top of the viewport. */
  confetti(n: number): void {
    if (this.dark || !this.canvas) return
    for (let k = 0; k < n; k++) {
      const star = Math.random() < 0.18
      this.spawn(star ? P_STAR : P_RIBBON, Math.random() * this.w, -20 - Math.random() * 60,
        (Math.random() - 0.5) * 120, 90 + Math.random() * 220, star ? 14 + Math.random() * 12 : 10 + Math.random() * 10, 3.2 + Math.random() * 1.6)
    }
  }

  /** Anime focus lines rushing in from the edges, and a pastel flash. */
  speedlines(strength: number, flash = 0): void {
    if (this.dark) return
    this.lines = Math.max(this.lines, strength)
    this.flashAmp = Math.max(this.flashAmp, flash)
  }

  /**
   * Set-piece 1, the dome's rig: `level` 0..1 (0 dims it out), a `kick` to flare it, how wide it
   * throws (`wide`, 0..1; `slam` throws it wider still for a moment), and the bar's length.
   */
  rig(level: number, kick: number, wide: number, slam: boolean, barSec: number): void {
    if (this.dark || !this.canvas) return
    this.beamGoal = level
    this.beamFlare = Math.max(this.beamFlare, kick)
    this.beamWideGoal = wide
    if (slam) this.beamWide = Math.max(this.beamWide, 1.5)
    // One sweep there and back every two bars.
    this.beamOmega = Math.PI / Math.max(0.5, barSec)
  }

  /** Set-piece 2: a prismatic shooting star slashes down across the sky and detonates where it lands. */
  strike(power = 1): void {
    if (this.dark || !this.canvas) return
    const w = this.w, h = this.h
    const tx = w * (0.1 + Math.random() * 0.8), ty = h * (0.1 + Math.random() * 0.42)
    const ang = 0.5 + Math.random() * 0.4
    const dirx = (Math.random() < 0.5 ? 1 : -1) * Math.cos(ang), diry = Math.sin(ang)
    const dist = Math.hypot(w, h) * (0.55 + Math.random() * 0.25)
    if (this.strikes.length >= STRIKE_CAP) this.strikes.shift()
    this.strikes.push({ x0: tx - dirx * dist, y0: ty - diry * dist, x1: tx, y1: ty, age: 0, travel: 0.13 + Math.random() * 0.06, life: 0.9, boomed: false, power })
  }

  /** A star strike lands: an 8-point flare, a pastel-rainbow shockwave and a spray of starlight. */
  private detonate(x: number, y: number, p: number): void {
    this.flares.push({ x, y, age: 0, life: 0.62, size: (120 + 80 * Math.random()) * p, rot: (Math.random() - 0.5) * 0.5 })
    this.shocks.push({ x, y, age: 0, life: 0.8, r: (180 + 110 * Math.random()) * p })
    if (this.flares.length > STRIKE_CAP) this.flares.shift()
    if (this.shocks.length > STRIKE_CAP) this.shocks.shift()
    for (let k = 0; k < 30; k++) {
      const a = Math.random() * TAU, sp = (260 + Math.random() * 620) * p
      this.spawn(k < 22 ? P_SPARK : P_STAR, x, y, Math.cos(a) * sp, Math.sin(a) * sp - 80, k < 22 ? 2.5 + Math.random() * 3.5 : 12 + Math.random() * 12, 0.7 + Math.random() * 0.8)
    }
    this.flashAmp = Math.max(this.flashAmp, 0.14 * p)
  }

  /** Set-piece 3: the meteor shower's rate, in comets a second (0 lets it thin out). */
  shower(rate: number): void {
    if (this.dark || !this.canvas) return
    this.showerGoal = rate
  }

  private meteor(): void {
    let i = 0
    while (i < METEOR_CAP && this.malive[i]) i++
    if (i === METEOR_CAP) return
    const w = this.w, h = this.h
    // The whole shower slants one way, down and to the right, each comet a hair off the rest.
    const ang = 0.58 + (Math.random() - 0.5) * 0.16
    const dx = Math.cos(ang), dy = Math.sin(ang)
    const sp = 1000 + Math.random() * 1000
    // Aim through a point on the sheet, starting from above its top edge.
    const tx = Math.random() * (w + h * 0.6) - h * 0.3, ty = Math.random() * h
    const back = (ty + 80) / dy
    const big = Math.random() < 0.12 ? 1.7 : 1
    this.malive[i] = 1
    this.meteors++
    this.mx[i] = tx - dx * back
    this.my[i] = ty - dy * back
    this.mvx[i] = dx * sp
    this.mvy[i] = dy * sp
    this.mlen[i] = (130 + Math.random() * 230) * (sp / 1400) * big
    this.msz[i] = (0.65 + Math.random() * 0.6) * big
    this.ma[i] = 0.6 + Math.random() * 0.4
    this.mage[i] = 0
    this.mcol[i] = (Math.random() * COMET_COLORS.length) | 0
  }

  /** The hurricane: hearts, petals, notes and star dust whirled round the middle of the sheet. */
  swirl(n: number): void {
    if (this.dark || !this.canvas) return
    const w = this.w, h = this.h
    for (let k = 0; k < n; k++) {
      const r = Math.random()
      const kind = r < 0.34 ? P_HEART : r < 0.6 ? P_PETAL : r < 0.72 ? P_NOTE : r < 0.82 ? P_NOTE2 : P_STAR
      const a = Math.random() * TAU, rad = 70 + Math.random() * Math.min(w, h) * 0.6
      const size = kind === P_STAR ? 8 + Math.random() * 8 : kind === P_PETAL ? 12 + Math.random() * 10 : 14 + Math.random() * 16
      const i = this.spawn(kind, w / 2 + Math.cos(a) * rad, h * 0.48 + Math.sin(a) * rad * 0.7, 0, 0, size, 2.2 + Math.random() * 1.8)
      this.swirlF[i] = 1
      this.color[i] = kind === P_PETAL ? (Math.random() * PETAL_COLORS.length) | 0 : this.color[i]!
    }
  }

  /** Bar 18: the cheer dies. The concert lights cut dead; everything else stops where it hangs and turns crimson and black. */
  darken(): void {
    this.dark = true
    this.lines = this.flashAmp = 0
    this.cutLights()
  }

  /** Bar 19: the drop at (cx, cy) swallows everything on a spiral over `seconds`. */
  suck(cx: number, cy: number, seconds: number): void {
    this.dark = true
    this.suckAt = performance.now() / 1000
    this.suckFor = Math.max(0.3, seconds)
    this.suckX = cx
    this.suckY = cy
    for (let i = 0; i < IDOL_CAP; i++) {
      if (!this.alive[i]) continue
      this.r0[i] = Math.hypot(this.x[i]! - cx, this.y[i]! - cy)
      this.a0[i] = Math.atan2(this.y[i]! - cy, this.x[i]! - cx)
    }
  }

  frame(dt: number, ms: number): void {
    const ctx = this.ctx, c = this.canvas
    if (!ctx || !c) return
    const now = ms / 1000
    // The freeze's clock: everything hangs within a tenth of a second.
    this.timeScale += ((this.dark ? 0.03 : 1) - this.timeScale) * (1 - Math.exp(-dt / 0.06))
    this.darkK += ((this.dark ? 1 : 0) - this.darkK) * (1 - Math.exp(-dt / 0.12))
    const t = dt * this.timeScale
    const sucking = this.suckAt >= 0
    const sk = sucking ? clamp01((now - this.suckAt) / this.suckFor) : 0
    for (let i = 0; i < IDOL_CAP; i++) {
      if (!this.alive[i]) continue
      const kind = this.kind[i]!
      this.age[i]! += t
      if (this.age[i]! > this.life[i]! && !this.dark) { this.alive[i] = 0; this.live--; continue }
      if (sucking) {
        // Each goes at its own moment, faster and tighter the nearer it gets.
        const kk = clamp01((sk - this.seed[i]! * 0.35) / 0.65)
        const e = kk ** 2.2
        const a = this.a0[i]! + e * (4 + 3 * this.seed[i]!)
        const r = this.r0[i]! * (1 - e)
        this.x[i] = this.suckX + Math.cos(a) * r
        this.y[i] = this.suckY + Math.sin(a) * r
        this.rot[i]! += dt * 8 * e
        if (kk >= 1) { this.alive[i] = 0; this.live--; continue }
        continue
      }
      let vx = this.vx[i]!, vy = this.vy[i]!
      const s = this.seed[i]!
      if (this.swirlF[i]) {
        // The hurricane: round the middle, faster near the eye, drifting out as it goes.
        const ex = this.x[i]! - this.w / 2, ey = (this.y[i]! - this.h * 0.48) / 0.7
        const er = Math.hypot(ex, ey) + 1
        const om = 1.5 * (1 + 140 / (er + 80))
        const gx = -ey * om * 0.7 + (ex / er) * 45, gy = (ex * om + (ey / er) * 45) * 0.7
        const k = 1 - Math.exp(-t * 5)
        vx += (gx - vx) * k; vy += (gy - vy) * k
      } else if (kind === P_HEART) { vy -= 40 * t; vx += Math.sin(this.age[i]! * 3 + s * 9) * 60 * t; vx *= 1 - 1.4 * t; vy *= 1 - 1.2 * t }
      else if (kind === P_STAR) { vy += 60 * t; vx *= 1 - 2.2 * t; vy *= 1 - 2 * t }
      else if (kind === P_NOTE || kind === P_NOTE2) { vy -= 70 * t; vx += Math.sin(this.age[i]! * 4 + s * 7) * 90 * t; vx *= 1 - 1.6 * t; vy *= 1 - 1.4 * t }
      else if (kind === P_PETAL) { vy += 50 * t; vx += Math.sin(this.age[i]! * 3 + s * 9) * 70 * t; vx *= 1 - 1.2 * t; vy *= 1 - 1.2 * t }
      else if (kind === P_RIBBON) { vy += 240 * t; vx += Math.sin(this.age[i]! * 5 + s * 11) * 80 * t; vx *= 1 - 1.2 * t; vy *= 1 - 1.1 * t }
      else { vy += 200 * t; vx *= 1 - 3 * t; vy *= 1 - 3 * t }
      this.vx[i] = vx; this.vy[i] = vy
      this.x[i]! += vx * t
      this.y[i]! += vy * t
      this.rot[i]! += this.vr[i]! * t
      if (this.y[i]! > this.h + 80 || this.x[i]! < -120 || this.x[i]! > this.w + 120 || this.y[i]! < -220) { this.alive[i] = 0; this.live--; }
    }
    if (sucking && sk >= 1) this.suckAt = -1
    this.lines *= Math.exp(-dt / 0.2)
    this.flashAmp *= Math.exp(-dt / 0.16)
    if (!this.dark) this.stepLights(dt)
    this.draw(ctx, now)
  }

  /** The concert's set-pieces, one frame on: the rig, the strikes, the shower. */
  private stepLights(dt: number): void {
    this.beamT += dt
    this.beamK += (this.beamGoal - this.beamK) * (1 - Math.exp(-dt / 0.3))
    this.beamFlare *= Math.exp(-dt / 0.16)
    this.beamWide += (this.beamWideGoal - this.beamWide) * (1 - Math.exp(-dt / 0.5))
    for (let k = this.strikes.length - 1; k >= 0; k--) {
      const s = this.strikes[k]!
      s.age += dt
      if (!s.boomed) {
        // Starlight shed along the way.
        const hk = Math.min(1, s.age / s.travel)
        const hx = s.x0 + (s.x1 - s.x0) * hk, hy = s.y0 + (s.y1 - s.y0) * hk
        for (let n = 0; n < 2; n++) this.spawn(P_SPARK, hx, hy, (Math.random() - 0.5) * 160, (Math.random() - 0.5) * 160, 2 + Math.random() * 2.5, 0.4 + Math.random() * 0.4)
        if (s.age >= s.travel) { s.boomed = true; this.detonate(s.x1, s.y1, s.power) }
      }
      if (s.age >= s.life) this.strikes.splice(k, 1)
    }
    for (let k = this.flares.length - 1; k >= 0; k--) if ((this.flares[k]!.age += dt) >= this.flares[k]!.life) this.flares.splice(k, 1)
    for (let k = this.shocks.length - 1; k >= 0; k--) if ((this.shocks[k]!.age += dt) >= this.shocks[k]!.life) this.shocks.splice(k, 1)
    this.showerK += (this.showerGoal - this.showerK) * (1 - Math.exp(-dt / 0.5))
    if (this.showerK > 0.5) {
      this.meteorAcc += this.showerK * dt
      while (this.meteorAcc >= 1) { this.meteorAcc -= 1; this.meteor() }
    } else this.meteorAcc = 0
    if (this.meteors === 0) return
    const w = this.w, h = this.h
    for (let i = 0; i < METEOR_CAP; i++) {
      if (!this.malive[i]) continue
      this.mage[i]! += dt
      this.mx[i]! += this.mvx[i]! * dt
      this.my[i]! += this.mvy[i]! * dt
      const tail = this.mlen[i]!
      if (this.mage[i]! > 3 || this.my[i]! - tail > h + 40 || this.mx[i]! - tail > w + 40) { this.malive[i] = 0; this.meteors-- }
    }
  }

  private draw(ctx: CanvasRenderingContext2D, now: number): void {
    const dpr = this.dpr
    const lit = this.beamK > 0.005 || this.strikes.length > 0 || this.flares.length > 0 || this.shocks.length > 0 || this.meteors > 0
    if (this.live === 0 && this.lines < 0.01 && this.flashAmp < 0.01 && !lit) {
      if (!this.cleared) { ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height); this.cleared = true }
      return
    }
    this.cleared = false
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height)
    const w = this.w, h = this.h
    if (this.flashAmp > 0.01) {
      ctx.globalAlpha = Math.min(0.45, this.flashAmp * 0.45)
      const g = ctx.createRadialGradient(w * dpr / 2, h * dpr / 2, 0, w * dpr / 2, h * dpr / 2, Math.hypot(w, h) * dpr * 0.6)
      g.addColorStop(0, "#fff6fb")
      g.addColorStop(0.5, "#ffc2e2")
      g.addColorStop(1, "#c6a8ff")
      ctx.fillStyle = g
      ctx.fillRect(0, 0, w * dpr, h * dpr)
    }
    if (this.lines > 0.02) {
      // Focus lines: thin wedges from past the edge toward the middle, redrawn at random every frame.
      const cx = w / 2, cy = h / 2
      const far = Math.hypot(w, h) * 0.75
      const inner = Math.min(w, h) * (0.42 - 0.12 * this.lines)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      for (let k = 0; k < SPEEDLINES; k++) {
        const a = Math.random() * TAU
        const spread = 0.006 + Math.random() * 0.012
        const r1 = inner + Math.random() * far * 0.25
        ctx.globalAlpha = this.lines * (0.25 + 0.45 * Math.random())
        ctx.fillStyle = k % 3 === 0 ? "#ffd1ea" : "#ffffff"
        ctx.beginPath()
        ctx.moveTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1)
        ctx.lineTo(cx + Math.cos(a - spread) * far, cy + Math.sin(a - spread) * far)
        ctx.lineTo(cx + Math.cos(a + spread) * far, cy + Math.sin(a + spread) * far)
        ctx.closePath()
        ctx.fill()
      }
    }
    if (lit) {
      // The light is added, never laid over: the sky and the words under it stay as they are.
      ctx.globalCompositeOperation = "lighter"
      this.drawBeams(ctx)
      this.drawMeteors(ctx)
      this.drawStrikes(ctx)
      ctx.globalCompositeOperation = "source-over"
      ctx.globalAlpha = 1
    }
    const dk = this.darkK
    for (let i = 0; i < IDOL_CAP; i++) {
      if (!this.alive[i]) continue
      const kind = this.kind[i]!
      const age = this.age[i]!, life = this.life[i]!
      let alpha = Math.min(1, age / 0.06) * (this.dark ? 1 : Math.min(1, (life - age) / (life * 0.3)))
      if (alpha <= 0.01) continue
      let s = this.size[i]!
      if (kind === P_STAR) s *= 1 + 0.35 * Math.sin(now * 14 + this.seed[i]! * 40)
      if (this.suckAt >= 0) {
        const kk = clamp01((clamp01((now - this.suckAt) / this.suckFor) - this.seed[i]! * 0.35) / 0.65)
        s *= 1 - 0.75 * kk
        alpha *= 1 - smooth((kk - 0.85) / 0.15)
      }
      const rot = this.rot[i]!
      const cos = Math.cos(rot), sin = Math.sin(rot)
      const x = this.x[i]! * dpr, y = this.y[i]! * dpr
      if (kind === P_PETAL) {
        // A petal tumbles: its face turns as it goes, a soft blush with a paler heart.
        const flutter = 0.25 + 0.75 * Math.abs(Math.cos(age * 6 + this.seed[i]! * 20))
        ctx.setTransform(cos, sin, -sin, cos, x, y)
        ctx.globalAlpha = alpha
        ctx.fillStyle = dk > 0.5 ? (i % 3 === 0 ? RED : "#150205") : PETAL_COLORS[this.color[i]! % PETAL_COLORS.length]!
        ctx.beginPath()
        ctx.ellipse(0, 0, s * 0.3 * dpr, s * 0.5 * flutter * dpr, 0, 0, TAU)
        ctx.fill()
        if (dk < 0.5) {
          ctx.globalAlpha = alpha * 0.7
          ctx.fillStyle = "#ffffff"
          ctx.beginPath()
          ctx.ellipse(0, -s * 0.12 * flutter * dpr, s * 0.1 * dpr, s * 0.2 * flutter * dpr, 0, 0, TAU)
          ctx.fill()
        }
        continue
      }
      if (kind === P_RIBBON || kind === P_SPARK) {
        // A ribbon flutters (its face turns), a spark is a dot.
        const flutter = kind === P_RIBBON ? Math.abs(Math.cos(age * 9 + this.seed[i]! * 20)) : 1
        const rw = (kind === P_RIBBON ? s * 0.38 : s) * dpr
        const rh = (kind === P_RIBBON ? s * 1.25 * (0.2 + 0.8 * flutter) : s) * dpr
        ctx.setTransform(cos, sin, -sin, cos, x, y)
        ctx.globalAlpha = alpha
        ctx.fillStyle = dk > 0.5 ? (i % 3 === 0 ? RED : "#150205") : this.burning ? "#ff9b36" : IDOL_COLORS[this.color[i]!]!
        ctx.fillRect(-rw / 2, -rh / 2, rw, rh)
        continue
      }
      const g = kind === P_HEART ? 0 : kind === P_STAR ? 1 : kind === P_NOTE ? 2 : 3
      const px = s * dpr
      ctx.setTransform(cos, sin, -sin, cos, x, y)
      if (dk < 0.98) {
        ctx.globalAlpha = alpha * (1 - dk)
        ctx.drawImage(this.sprites[g * IDOL_COLORS.length + this.color[i]!]!, -px / 2, -px / 2, px, px)
      }
      if (dk > 0.02) {
        ctx.globalAlpha = alpha * dk
        ctx.drawImage(this.darkSprites[g]!, -px / 2, -px / 2, px, px)
      }
    }
    if (this.burning) cutMoon(ctx,dpr)
    ctx.globalCompositeOperation = "source-over"
    ctx.globalAlpha = 1
    ctx.setTransform(1, 0, 0, 1, 0, 0)
  }

  /** Set-piece 1: six follow-spots off the stage floor, sweeping the sky, flaring on the kick. */
  private drawBeams(ctx: CanvasRenderingContext2D): void {
    const k = this.beamK * (0.6 + 0.4 * this.beamFlare)
    if (k < 0.005) return
    const w = this.w, h = this.h, dpr = this.dpr
    const wide = this.beamWide, flare = this.beamFlare
    const L = h * 1.5
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    for (let i = 0; i < BEAMS.length; i++) {
      const b = BEAMS[i]!
      const bx = b.fx * w + Math.sin(this.beamT * 0.37 + b.ph) * w * 0.025, by = h + 24
      // Each leans in toward the stage and sweeps across it; neighbours sweep against each other.
      const sweep = Math.sin(this.beamT * this.beamOmega + b.ph + (i % 2) * Math.PI) * (0.36 + 0.16 * Math.min(1, wide))
      const a = (0.5 - b.fx) * 0.6 + sweep
      const dx = Math.sin(a), dy = -Math.cos(a)
      const px = -dy, py = dx
      const tx = bx + dx * L, ty = by + dy * L
      const half = 30 + 75 * wide + 35 * flare
      const cone = (hw: number, base: number) => {
        ctx.beginPath()
        ctx.moveTo(bx + px * base, by + py * base)
        ctx.lineTo(tx + px * hw, ty + py * hw)
        ctx.lineTo(tx - px * hw, ty - py * hw)
        ctx.lineTo(bx - px * base, by - py * base)
        ctx.closePath()
        ctx.fill()
      }
      const body = ctx.createLinearGradient(bx, by, tx, ty)
      body.addColorStop(0, hexA(b.col, 0.62))
      body.addColorStop(0.3, hexA(b.col, 0.26))
      body.addColorStop(0.75, hexA(b.col, 0.07))
      body.addColorStop(1, hexA(b.col, 0))
      ctx.globalAlpha = Math.min(1, k * 0.62)
      ctx.fillStyle = body
      cone(half, 7)
      const core = ctx.createLinearGradient(bx, by, tx, ty)
      core.addColorStop(0, "#ffffffb0")
      core.addColorStop(0.45, hexA(b.col, 0.22))
      core.addColorStop(1, hexA(b.col, 0))
      ctx.globalAlpha = Math.min(1, k * 0.5)
      ctx.fillStyle = core
      cone(half * 0.26, 3)
      // The lamp itself, a hot pool on the floor.
      const lr = 50 + 40 * flare
      const lamp = ctx.createRadialGradient(bx, by - 12, 0, bx, by - 12, lr)
      lamp.addColorStop(0, "#ffffffd0")
      lamp.addColorStop(0.35, hexA(b.col, 0.55))
      lamp.addColorStop(1, hexA(b.col, 0))
      ctx.globalAlpha = Math.min(1, k * 0.8)
      ctx.fillStyle = lamp
      ctx.fillRect(bx - lr, by - 12 - lr, lr * 2, lr * 2)
    }
  }

  /** Set-piece 3: the comets, each a sprite turned along its flight. */
  private drawMeteors(ctx: CanvasRenderingContext2D): void {
    if (this.meteors === 0) return
    const dpr = this.dpr
    for (let i = 0; i < METEOR_CAP; i++) {
      if (!this.malive[i]) continue
      const vx = this.mvx[i]!, vy = this.mvy[i]!
      const v = Math.hypot(vx, vy) || 1
      const c = (vx / v) * dpr, s = (vy / v) * dpr
      const sx = this.mlen[i]! / COMET_HEAD, sy = this.msz[i]!
      ctx.setTransform(c, s, -s, c, this.mx[i]! * dpr, this.my[i]! * dpr)
      ctx.globalAlpha = this.ma[i]! * Math.min(1, this.mage[i]! / 0.08)
      ctx.drawImage(this.cometSprites[this.mcol[i]!]!, -COMET_HEAD * sx, -(COMET_H / 2) * sy, COMET_W * sx, COMET_H * sy)
    }
  }

  /** Set-piece 2: the shooting stars in flight, their shockwaves and their star-flares. */
  private drawStrikes(ctx: CanvasRenderingContext2D): void {
    const dpr = this.dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.lineCap = "round"
    for (const s of this.strikes) {
      const hk = Math.min(1, s.age / s.travel)
      const after = Math.max(0, s.age - s.travel)
      const fade = 1 - clamp01(after / 0.32)
      if (fade <= 0) continue
      // The tail trails the head, then after the hit it reels in to where the star landed.
      const tk0 = Math.max(0, hk - 0.6)
      const tk = tk0 + (hk - tk0) * clamp01(after / 0.24)
      const ex = s.x1 - s.x0, ey = s.y1 - s.y0
      const hx = s.x0 + ex * hk, hy = s.y0 + ey * hk
      const tx = s.x0 + ex * tk, ty = s.y0 + ey * tk
      const el = Math.hypot(ex, ey) || 1
      const nx = -ey / el, ny = ex / el
      for (const l of STRIKE_LAYERS) {
        const ox = nx * l.off, oy = ny * l.off
        const g = ctx.createLinearGradient(tx + ox, ty + oy, hx + ox, hy + oy)
        g.addColorStop(0, hexA(l.col, 0))
        g.addColorStop(0.7, hexA(l.col, 0.7))
        g.addColorStop(1, l.col)
        ctx.strokeStyle = g
        ctx.lineWidth = l.w * (0.8 + 0.3 * s.power)
        ctx.globalAlpha = fade * l.a
        ctx.beginPath()
        ctx.moveTo(tx + ox, ty + oy)
        ctx.lineTo(hx + ox, hy + oy)
        ctx.stroke()
      }
    }
    for (const r of this.shocks) {
      const k = r.age / r.life
      const rad = r.r * (1 - (1 - k) ** 3)
      const a = (1 - k) ** 1.2
      const rainbow = typeof ctx.createConicGradient === "function" ? ctx.createConicGradient(k * 2, r.x, r.y) : null
      if (rainbow) RAINBOW.forEach((col, n) => rainbow.addColorStop(n / (RAINBOW.length - 1), col))
      ctx.strokeStyle = rainbow ?? "#ff8fc7"
      ctx.globalAlpha = a
      ctx.lineWidth = 1.5 + 9 * (1 - k)
      ctx.beginPath()
      ctx.arc(r.x, r.y, rad, 0, TAU)
      ctx.stroke()
      ctx.strokeStyle = "#ffffff"
      ctx.globalAlpha = a * 0.55
      ctx.lineWidth = 1 + 2 * (1 - k)
      ctx.beginPath()
      ctx.arc(r.x, r.y, rad * 0.84, 0, TAU)
      ctx.stroke()
    }
    for (const f of this.flares) {
      const k = f.age / f.life
      const s = f.size * (k < 0.1 ? smooth(k / 0.1) : 1 - 0.4 * (k - 0.1))
      const a = 1 - smooth((k - 0.2) / 0.8)
      if (a <= 0.01 || s <= 1) continue
      const c = Math.cos(f.rot + k * 0.6), sn = Math.sin(f.rot + k * 0.6)
      ctx.setTransform(c * dpr, sn * dpr, -sn * dpr, c * dpr, f.x * dpr, f.y * dpr)
      // The bloom under it, then the eight points: four long rays, four short between them.
      const bloom = ctx.createRadialGradient(0, 0, 0, 0, 0, s * 0.55)
      bloom.addColorStop(0, "#ffffff")
      bloom.addColorStop(0.25, "#ffe39acc")
      bloom.addColorStop(0.6, "#ff8fc755")
      bloom.addColorStop(1, "#c6a8ff00")
      ctx.globalAlpha = a
      ctx.fillStyle = bloom
      ctx.fillRect(-s * 0.55, -s * 0.55, s * 1.1, s * 1.1)
      const ray = ctx.createRadialGradient(0, 0, 0, 0, 0, s)
      ray.addColorStop(0, "#ffffff")
      ray.addColorStop(0.35, "#fff2a8")
      ray.addColorStop(0.7, "#ff8fc7aa")
      ray.addColorStop(1, "#9fe3ff00")
      ctx.fillStyle = ray
      for (const [R, turn] of [[s, 0], [s * 0.55, Math.PI / 4]] as const) {
        const w = R * 0.075
        ctx.beginPath()
        for (let n = 0; n < 4; n++) {
          const a0 = turn + (n * Math.PI) / 2
          const a1 = a0 + Math.PI / 4
          if (n === 0) ctx.moveTo(Math.cos(a0) * R, Math.sin(a0) * R)
          else ctx.lineTo(Math.cos(a0) * R, Math.sin(a0) * R)
          ctx.lineTo(Math.cos(a1) * w, Math.sin(a1) * w)
        }
        ctx.closePath()
        ctx.fill()
      }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0)
  }
}

/** The hero and the floating badges, dancing: what an idol does on every beat (composited, added on top of their own motion). */
const DANCERS = ".hemo-logo-wrap, .bs-lockup-stamp, .hm-tool-tag, .bs-stamp, h1"

class IdolDance {
  private els: HTMLElement[] = []
  private readonly anims = new Set<Animation>()
  private beatN = 0

  attach(root: HTMLElement): void {
    this.cancel()
    const vh = window.innerHeight
    this.els = [...root.querySelectorAll<HTMLElement>(DANCERS)].filter(el => {
      if (el.closest(LEV_TAG)) return false
      const q = el.getBoundingClientRect()
      return q.width > 0 && q.bottom > -40 && q.top < vh + 40
    }).slice(0, 14)
    if (this.els.length === 0) {
      const lockup = root.querySelector<HTMLElement>(".bs-lockup")
      if (lockup) this.els = [lockup]
    }
  }

  /** One beat: a hop with a squash on landing and a tilt that swings side to side; `big` adds a spin. */
  beat(beatSec: number, energy: number, big: boolean): void {
    if (this.els.length === 0) return
    const side = this.beatN++ % 2 === 0 ? 1 : -1
    const dur = Math.max(180, beatSec * 1000 * 0.92)
    this.els.forEach((el, i) => {
      const hero = i === 0
      const hop = (hero ? 7 : 5) + (hero ? 12 : 8) * energy + (big ? 10 : 0)
      const tilt = (hero ? 2.5 : 5) * (i % 2 === 0 ? side : -side)
      const kf: Keyframe[] = big && !hero
        ? [
            { transform: "translateY(0px) rotate(0deg) scale(1)" },
            { transform: `translateY(${-hop}px) rotate(${side * 180}deg) scale(1.12)`, offset: 0.45 },
            { transform: "translateY(0px) rotate(360deg) scale(1.04, 0.94)", offset: 0.82 },
            { transform: "translateY(0px) rotate(360deg) scale(1)" },
          ]
        : [
            { transform: "translateY(0px) rotate(0deg) scale(1)" },
            { transform: `translateY(${-hop}px) rotate(${tilt}deg) scale(1.04)`, offset: 0.4 },
            { transform: `translateY(0px) rotate(${tilt * 0.4}deg) scale(1.05, 0.93)`, offset: 0.78 },
            { transform: "translateY(0px) rotate(0deg) scale(1)" },
          ]
      const a = el.animate(kf, { duration: dur, delay: hero ? 0 : (i % 5) * 28, easing: "cubic-bezier(.3,.7,.4,1)", composite: "add" })
      this.anims.add(a)
      a.onfinish = a.oncancel = () => { this.anims.delete(a) }
    })
  }

  cancel(): void {
    for (const a of [...this.anims]) a.cancel()
    this.anims.clear()
    this.els = []
    this.beatN = 0
  }
}

/* ================================================================== the fiend's firestorm (Run #2, bars 14..17) */

/** The same disc that the sky rendered, with space for the prominences. */
function cutMoon(ctx: CanvasRenderingContext2D, dpr: number): void {
  const m = moonPoint()
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.globalCompositeOperation = "destination-out"
  ctx.globalAlpha = 1
  const g = ctx.createRadialGradient(m.x, m.y, m.r * 1.15, m.x, m.y, m.r * 1.61)
  g.addColorStop(0, "#000")
  g.addColorStop(1, "#0000")
  ctx.fillStyle = g
  ctx.fillRect(m.x - m.r * 1.62, m.y - m.r * 1.62, m.r * 3.24, m.r * 3.24)
  ctx.globalCompositeOperation = "source-over"
}

function moonPoint() {
  return window.__hemoMoonPos ?? { x: innerWidth * .607, y: 140, r: 120 }
}

const LOOSE = [
  ".hm-char-slot", ".hm-ch", ".hm-kana-slot", ".bs-stamp", ".bs-command", ".rd-command-redacted",
  ".bs-install-link", ".bs-install-bar .bs-tabs > :is(button,a,.rd-ink-bar)", ".rd-status",
  ".bs-chart-tabs button", ".bs-row", ".bs-row-text:not([aria-hidden=true])", ".bs-col-head",
  ".bs-canvas-layer", ".bs-rail h2", ".bs-rail p", ".bs-band-first",
].join(",")
const MOTION_PROPS = ["transform", "transform-origin", "will-change", "filter", "box-shadow",
  "transition-property", "transition-duration", "transition-delay", "transition-timing-function", "transition-behavior"]
const RIMS = [
  "", "drop-shadow(0 0 3px #ff3016)", "saturate(1.26) drop-shadow(0 0 6px #ff310d)",
  "brightness(1.32) drop-shadow(0 0 9px #ff530b)",
  "sepia(.42) saturate(1.7) drop-shadow(0 0 6px #ef1236)",
]

/** Only lease the properties we animate. The tab controller, rack and roll
 * springs still own their nodes and may change other inline styles mid-flight. */
function shard(el: HTMLElement, i: number) {
  const st = el.style, attr = el.hasAttribute("style")
  const saved = MOTION_PROPS.map(k => [k, st.getPropertyValue(k), st.getPropertyPriority(k)] as const)
  const q = el.getBoundingClientRect(), css = getComputedStyle(el)
  const base = css.transform === "none" ? "" : css.transform
  const filter = css.filter === "none" ? "" : css.filter
  const card = el.matches(".bs-band-first"), singer = el.matches(".hm-char-slot")
  return {
    st, q, base, filter, card, singer, rim: -1, seed: i * 2.399963,
    x: q.left + q.width / 2, y: q.top + q.height / 2,
    dx: 0, dy: 0, dz: 0, vx: 0, vy: 0, vz: 0, rx: 0, ry: 0, rz: 0, spin: 0,
    restore() {
      for (const [key, value, priority] of saved) st.setProperty(key, value, priority)
      if (!attr && !st.length) el.removeAttribute("style")
    },
  }
}

/** Positions are offsets from the live layout, in CSS px. Simulate only until
 * the cut. The return projects the last pose, never integrates negative time. */
class Rupture {
  readonly pieces: ReturnType<typeof shard>[]
  readonly blastX: number
  readonly blastY: number
  readonly faults = new Path2D()
  readonly splinters = new Path2D()
  arc = new Path2D()
  private strike = 0
  private kick = 0
  private time = 0
  private stopImpact?: () => void
  flying = false
  frozen = false
  home = 0
  flash = 0
  wave = 0

  constructor(root: HTMLElement, w: number, h: number) {
    document.documentElement.dataset.rqfxBreak = "tremor"
    this.pieces = [...root.querySelectorAll<HTMLElement>(LOOSE)].map(shard).filter(({ q }) =>
      q.width > 2 && q.height > 2 && q.bottom > 0 && q.top < h && q.left < w && q.right > 0)
    const card = this.pieces.find(p => p.card)?.q
    const m = moonPoint()
    this.blastX = w * .69
    this.blastY = Math.min(h * .88, Math.max(m.y + m.r * 1.6, (card?.top ?? h * .72) + 15))
    for (const p of this.pieces) {
      p.st.transition = "none"
      p.st.willChange = "transform"
      p.st.transformOrigin = p.card ? "50% 0" : p.singer ? "50% 96%" : "50% 50%"
    }

    // Split along the trim and back in from the viewport edges. Smaller
    // daughter faults share a vertex with their parent, never a floating line.
    const split = (x: number, y: number, angle: number, len: number, depth: number) => {
      const path = depth ? this.faults : this.splinters
      const steps = Math.max(4, Math.ceil(len / 14))
      path.moveTo(x, y)
      for (let i = 1; i <= steps; i++) {
        const a = angle + rand([-.64, .64])
        x += Math.cos(a) * len / steps
        y += Math.sin(a) * len / steps
        path.lineTo(x, y)
        if (depth && i % 4 === 2) {
          split(x, y, angle + sign() * rand([.54, 1.16]), Math.min(len * .32, 105), depth - 1)
          path.moveTo(x, y)
        }
      }
    }
    for (let i = 0; i < 11; i++) split(this.blastX, this.blastY, -.48 + i * .39, rand([.18, .49]) * h, i % 3 ? 1 : 2)
    for (let i = 0; i < 9; i++) {
      const bottom = i > 5
      split(bottom ? (i - 5.7) * w / 3 : i % 2 ? w : 0, bottom ? h : h * (.13 + i * .148),
        bottom ? -1.71 : i % 2 ? 2.86 : .25, rand([.12, .33]) * h, 1)
    }
    if (card) split(card.left, card.top, -.04, Math.max(0, this.blastX - card.left), 2)
    for (const p of this.pieces) {
      if (!p.card && !p.singer) split(p.x, p.y, Math.atan2(p.y - this.blastY, p.x - this.blastX), rand([35, 107]), 1)
    }
  }

  hit(strength: number, blast: boolean, down: boolean, w: number, h: number) {
    this.kick = Math.max(this.kick, strength)
    // Follow one live conductor per kick, from the limb to a real UI edge.
    // Keep the path for the whole strike so it flashes rather than crawls.
    this.arc = new Path2D()
    if (!blast) {
      const m = moonPoint()
      const targets = this.pieces.filter(p => !p.card && !p.singer)
      const target = targets[this.strike++ * 7 % targets.length]
      if (target) {
        const dx = target.x - m.x, dy = target.y - m.y
        const len = Math.hypot(dx, dy)
        this.arc.moveTo(m.x, m.y)
        for (let j = 1; j <= 49; j++) {
          const u = j / 49
          const dev = Math.sin(u * Math.PI) * (Math.sin(17 * u) * .041 + rand([-.028, .028]))
          const x = m.x + dx * u - dy * dev, y = m.y + dy * u + dx * dev
          this.arc.lineTo(x, y)
          if (j % 12 === 0) {
            this.arc.lineTo(x + dx * .05, y + dy * .05 + .042 * len)
            this.arc.lineTo(x + dx * .07, y + dy * .05 + .039 * len)
            this.arc.lineTo(x + dx * .12, y + dy * .11 + .09 * len)
            this.arc.moveTo(x, y)
          }
        }
      }
      return
    }
    if (down || !this.flying) {
      document.documentElement.dataset.rqfxBreak = "flight"
      this.stopImpact?.()
      this.stopImpact = playRupture()
      this.flash = 2
      this.wave = 1
    }
    const first = !this.flying
    this.flying = true
    for (const p of this.pieces) {
      if (p.card || p.singer) continue
      const x = p.x + p.dx - this.blastX, y = p.y + p.dy - this.blastY
      // On the second strike the pressure front has reached the left
      // wall. Its reflection crosses the primary blast in the other direction.
      const echo = !first && p.x + p.dx < w * .49
      const a = Math.atan2(y, echo ? Math.abs(x) : x) + rand([-.65, .65])
      const speed = (first ? 1.67 : down ? 1.12 : .117 * strength) * rand([.66, 1.31])
      const mass = p.q.width > w * .33 ? .64 : 1
      p.vx += w * speed * Math.cos(a) * mass * (down ? 1 : .32)
      p.vy += h * speed * (Math.sin(a) * .58 - rand([.56, 1.1]))
      p.vz += sign() * speed * rand([320, 690])
      p.spin += (first || down ? sign() : Math.sign(p.spin)) * speed * mass * rand([215, 490])
    }
  }

  freeze() {
    this.frozen = true
    this.flash = 0
    this.stopImpact?.()
    for (const p of this.pieces) p.vx = p.vy = p.vz = p.spin = 0
  }

  restore() {
    this.stopImpact?.()
    for (const p of this.pieces) p.restore()
    delete document.documentElement.dataset.rqfxBreak
  }

  frame(dt: number, w: number, h: number, back: number) {
    const home = back ** 3
    this.home = Math.max(this.home, home)
    if (this.frozen) dt = 0
    this.time += dt
    this.wave = Math.max(0, this.wave - dt * 1.85)
    this.kick *= Math.exp(-dt * 10)
    const k = this.kick, t = this.time, left = 1 - this.home
    const m = moonPoint()
    for (const p of this.pieces) {
      const s = p.seed, wide = p.q.width > w * .33
      if (p.card || p.singer || !this.flying) {
        const force = (this.flying ? .65 : .12) + k
        p.dx = Math.sin(t * 92 + s) * force * (p.singer ? 2 : 6)
        p.dy = Math.cos(t * 77 + s) * force * (p.singer ? 1.3 : 5)
        p.rz = Math.sin(t * 58 + s) * force * (p.card ? .55 : 2.7) + (this.flying ? p.card ? -3 : -6 : 0)
        if (p.card && this.flying) p.rx = 9 + 4 * k
      } else if (!this.frozen) {
        // Substep long frames. Glancing rebounds keep the cast in shot;
        // an outward pressure field keeps the face clear between impacts.
        const n = Math.ceil(dt * 120)
        for (let j = 0; j < n; j++) {
          const d = dt / n, x = p.x + p.dx, y = p.y + p.dy
          const r = Math.max(1, Math.hypot(x - m.x, y - m.y))
          const repel = Math.max(0, 1.75 * m.r - r) * 82 / r
          p.vx += ((x - m.x) * repel - 1.11 * p.vx + w * .33 * Math.sin(t * 3 + s)) * d
          p.vy += ((y - m.y) * repel - 1.25 * p.vy + h * 1.07) * d
          p.vz *= 1 - 1.7 * d
          p.spin *= 1 - 1.22 * d
          const pad = Math.min(w * .12, p.q.width * .35)
          if (x < pad && p.vx < 0 || x > w - pad && p.vx > 0) p.vx *= -.88
          if (y < h * .069 && p.vy < 0 || y > h * .92 && p.vy > 0) p.vy *= -.77
          if (Math.abs(p.dz) > 302 && p.vz * p.dz > 0) p.vz *= -.67
          p.dx += p.vx * d
          p.dy += p.vy * d
          p.dz += p.vz * d
          p.rz += p.spin * d * (wide ? .28 : .88)
          p.rx += p.spin * d * Math.cos(s) * .89
          p.ry += p.spin * d * Math.sin(s) * .72
        }
      }
      const rim = this.frozen ? 4 : this.flying ? 2 : k > .61 ? 3 : k > .29 ? 2 : k > .09 ? 1 : 0
      if (rim !== p.rim) {
        p.rim = rim
        if (p.card) p.st.boxShadow = rim ? `0 0 ${rim * 18}px 9px ${this.frozen ? "#b30026" : "#ff3009"}` : ""
        else p.st.filter = `${p.filter} ${RIMS[rim]}`
      }
      // Translate outside perspective so depth changes apparent size about
      // this piece's own centre. The kana's -50% and native letter slants stay.
      const scale = 1 + left * (this.flying && !p.card && !p.singer ? (wide ? -.28 : .14) : 0)
      // Linger on the broadside and move quickly through the edge-on pose.
      const rx = wide ? 41 * Math.sin(p.rx / 52) : p.rx - 21 * Math.sin(p.rx * 2 / DEG)
      const ry = wide ? 33 * Math.sin(p.ry / 48) : p.ry - 21 * Math.sin(p.ry * 2 / DEG)
      p.st.setProperty("transform", `translate3d(${p.dx * left}px,${p.dy * left}px,0) perspective(1100px) translateZ(${p.dz * left}px) rotateZ(${p.rz * left}deg) rotateY(${ry * left}deg) rotateX(${rx * left}deg) scale(${scale}) ${p.base}`, "important")
    }
  }
}

interface Cinder {
  ox: number; oy: number; shard: boolean
  x: number; y: number; vx: number; vy: number
  age: number; life: number; radius: number; seed: number
  meteor: boolean
}

/** The foreground of the eruption. Meteors follow ballistic arcs; render
 * their recent positions back along the parabola, including the acceleration.
 * A shower of much slower hot ash gets left behind at the separation point. */
class MoonFire {
  rupture?: Rupture
  private wind = 0
  private held = false
  private cracks?: HTMLCanvasElement
  private clock = 0
  private ctx: CanvasRenderingContext2D | null = null
  private dpr = 1
  private w = 0
  private h = 0
  private readonly particles: Cinder[] = []
  private readonly glow = document.createElement("canvas")
  private heat = 0
  private flare = 0
  private side = 1

  get count() { return this.particles.length }

  attach(): void {
    if (this.ctx) return
    const c = document.createElement("canvas")
    this.ctx = c.getContext("2d")
    if (!this.ctx) return
    c.dataset.rqfxLayer = "fire"
    c.setAttribute("aria-hidden", "true")
    c.style.cssText = "z-index:33;width:100%;height:100%"
    document.body.appendChild(c)
    const g = this.glow.getContext("2d")!
    this.glow.width = this.glow.height = 64
    const halo = g.createRadialGradient(32,32,0,32,32,32)
    halo.addColorStop(0,"#fffad2")
    halo.addColorStop(.09,"#ffbd36")
    halo.addColorStop(.23,"#ff5614b0")
    halo.addColorStop(.48,"#ff2c0945")
    halo.addColorStop(1,"#b90e1200")
    g.fillStyle = halo
    g.fillRect(0,0,64,64)
    this.resize()
    window.addEventListener("resize",this.resize)
  }

  private readonly resize = () => {
    if (!this.ctx) return
    // Thin emissive overlays sample at most 2.5 MP; the moon and DOM stay native.
    this.dpr = Math.min(2, window.devicePixelRatio || 1, Math.sqrt(2_500_000 / (innerWidth * innerHeight)))
    this.held = false
    this.cracks = undefined
    this.w = this.ctx.canvas.clientWidth
    this.h = this.ctx.canvas.clientHeight
    this.ctx.canvas.width = Math.round(this.w*this.dpr)
    this.ctx.canvas.height = Math.round(this.h*this.dpr)
  }

  detach(): void {
    window.removeEventListener("resize",this.resize)
    this.ctx?.canvas.remove()
    this.ctx = null
    this.clear()
  }

  clear(): void {
    this.rupture?.restore()
    this.rupture = undefined
    this.held = false
    this.cracks = undefined
    this.wind = this.clock = this.heat = this.flare = 0
    this.particles.length = 0
    if (this.ctx) this.ctx.clearRect(0,0,this.ctx.canvas.width,this.ctx.canvas.height)
  }

  private ember(x: number, y: number, vx: number, vy: number, life: number, shard = false): void {
    const seed = Math.random()
    this.particles.push({ x, y, ox: x, oy: y, vx, vy, life, age: 0, radius: shard ? 4+seed**3*14 : 1.5+seed**4*6, seed, meteor: false, shard })
  }

  ignite(root: HTMLElement): void {
    this.rupture = new Rupture(root, this.w, this.h)
    this.heat = .72
    const singer = document.querySelector(".hm-char-slot")?.getBoundingClientRect()
    if (singer) {
      for (let i=0; i<56; i++) {
        const a = Math.random()*TAU, speed = rand([160,660])
        this.ember(singer.left+singer.width*.5,singer.top+singer.height*.5,Math.cos(a)*speed,Math.sin(a)*speed,rand([.23,.69]))
      }
    }
    for (let i=0; i<92; i++) this.ember(Math.random()*this.w,Math.random()*this.h,rand([-43,43]),-rand([35,145]),rand([.5,2.7]))
  }

  private detonate(r: Rupture) {
    const { blastX: x, blastY: y } = r
    // Black clinker with one incandescent cut edge, born where the piece
    // actually was hit. On the second downbeat that can be across the room.
    for (const p of r.pieces) {
      if (p.singer || p.card) continue
      const px = p.x + p.dx, py = p.y + p.dy
      for (let j = 0; j < 7; j++) {
        const a = Math.atan2(py - y, px - x) + rand([-1.52, 1.52])
        const v = rand([156, 786])
        this.ember(px, py, v * Math.cos(a), v * Math.sin(a) - 165, rand([.47, 1.91]), j < 2)
      }
    }
    for (let j = 0; j < 130; j++) {
      const a = rand([-3.36, .2]), speed = rand([218, 1360])
      this.ember(x, y, speed * Math.cos(a), speed * Math.sin(a) * .78, rand([.4, 1.8]), j % 5 === 0)
    }
  }

  private contact(ctx: CanvasRenderingContext2D, r: Rupture, t: number) {
    const x = r.blastX, y = r.blastY, w = this.w, h = this.h
    const size = Math.min(1.32, w / 1240 + .06)
    const left = 1 - r.home
    ctx.save()
    ctx.globalCompositeOperation = "lighter"
    ctx.globalAlpha = left * (r.frozen ? .47 : r.flying ? .82 : .11 + .52 * this.flare)
    ctx.lineJoin = "round"
    if (!r.flying) {
      ctx.save()
      ctx.globalAlpha = this.flare ** 2
      ctx.lineWidth = 11
      ctx.strokeStyle = "#ff28122a"
      ctx.stroke(r.arc)
      ctx.lineWidth = 3
      ctx.strokeStyle = "#ff4b1899"
      ctx.stroke(r.arc)
      ctx.lineWidth = 1.15
      ctx.strokeStyle = "#fff9ba"
      ctx.stroke(r.arc)
      ctx.restore()
    }
    // The fault geometry is immutable; rasterize only on ignition, on the
    // colour cut to obsidian, and if the backing store changes size.
    if (!this.cracks || r.frozen && this.held) {
      const c = this.cracks ??= document.createElement("canvas")
      c.width = ctx.canvas.width
      c.height = ctx.canvas.height
      const ink = c.getContext("2d")!
      ink.scale(this.dpr, this.dpr)
      ink.globalCompositeOperation = "lighter"
      ink.lineJoin = "round"
      ink.lineWidth = 8
      ink.strokeStyle = "#ff130528"
      ink.stroke(r.faults)
      ink.lineWidth = 2.7
      ink.strokeStyle = r.frozen ? "#b00022" : "#ff2703b0"
      ink.stroke(r.faults)
      ink.lineWidth = .87
      ink.strokeStyle = r.frozen ? "#ff214a" : "#ffb770"
      ink.stroke(r.faults)
      ink.lineWidth = .68
      ink.strokeStyle = r.frozen ? "#e40027" : "#ff5517da"
      ink.stroke(r.splinters)
    }
    ctx.drawImage(this.cracks, 0, 0, w, h)
    if (r.flying && !r.frozen) {
      ctx.translate(x, y)
      ctx.scale(size, size)
      // A horizontal sheet of pressure spills over the real card lip. Two
      // offset caustics, a spray crown and a long anamorphic hot streak.
      const hot = .9 + .06 * Math.sin(42 * t) + .18 * this.flare
      ctx.globalAlpha = .75 * hot
      ctx.drawImage(this.glow, -563, -283, 1126, 566)
      ctx.drawImage(this.glow, -950, -61, 1900, 122)
      ctx.drawImage(this.glow, -282, -145, 564, 290)
      // Don't let foreground bloom lay an opaque red disc over the
      // white-hot stream behind it. Cut a soft channel up to the jaw.
      ctx.save()
      ctx.globalCompositeOperation = "destination-out"
      ctx.scale(1, 2.7)
      const gap = ctx.createRadialGradient(6, -72, 24, 6, -72, 90)
      gap.addColorStop(0, "#000")
      gap.addColorStop(1, "#0000")
      ctx.fillStyle = gap
      ctx.fillRect(-90, -162, 190, 178)
      ctx.restore()
      ctx.drawImage(this.glow, -144, -142, 288, 254)
      ctx.drawImage(this.glow, -570, -9, 1140, 18)
      for (let i = 0; i < 76; i++) {
        const a = i * 2.39996, u = (t * (1 + i % 6 * .19) + i * .618) % 1
        const vx = Math.cos(a) * (155 + i % 7 * 39), vy = -Math.abs(Math.sin(a)) * (183 + i % 5 * 41)
        const px = vx * u, py = (vy + 168 * u) * u
        const radius = (1 - u) * (14 + (i % 4) * 3)
        ctx.globalAlpha = (1 - u) * hot
        ctx.drawImage(this.glow, px - radius, py - radius, radius * 2, radius * 2)
        ctx.beginPath()
        ctx.moveTo(px, py)
        ctx.lineTo(px - vx * .053, py - (vy + 336 * u) * .053)
        ctx.strokeStyle = i % 3 ? "#ff890c" : "#fff6c6"
        ctx.lineWidth = (1 - u) * 2
        ctx.stroke()
      }
      if (r.wave > 0) {
        ctx.globalAlpha = r.wave ** 2
        ctx.strokeStyle = "#fffac9"
        ctx.lineWidth = 8 * r.wave
        ctx.beginPath()
        ctx.ellipse(0, 0, w * (1 - r.wave ** 3), h * .84 * (1 - r.wave ** 3), -.14, 0, TAU)
        ctx.stroke()
      }
    }
    ctx.restore()
  }

  /** Two exposed frames, negative then positive. A torn radial silhouette
   * rather than a translucent white wash. The cut is counted in paints. */
  private impact(ctx: CanvasRenderingContext2D, r: Rupture) {
    const neg = r.flash-- === 2
    const x = r.blastX, y = r.blastY, reach = Math.hypot(this.w, this.h)
    const m = moonPoint()
    ctx.globalAlpha = 1
    ctx.fillStyle = neg ? "#0b0006" : "#fffadc"
    ctx.fillRect(0, 0, this.w, this.h)
    for (let i = 0; i < 116; i++) {
      const a = i * 2.39996, b = a + .003 + .069 * Math.sin(i * 45) ** 6
      const d = i % 3 ? 8 : reach * .31
      ctx.beginPath()
      ctx.moveTo(x + d * Math.cos(a), y + d * Math.sin(a))
      ctx.lineTo(x + reach * Math.cos(a), y + reach * Math.sin(a))
      ctx.lineTo(x + reach * Math.cos(b), y + reach * Math.sin(b))
      ctx.fillStyle = i % 3 ? "#da0023" : neg ? "#fffadd" : "#070006"
      ctx.fill()
    }
    ctx.fillStyle = neg ? "#fffadd" : "#070006"
    ctx.beginPath()
    ctx.arc(m.x, m.y, m.r, 0, TAU)
    ctx.fill()
    ctx.beginPath()
    ctx.moveTo(m.x, m.y)
    ctx.lineTo(x - m.r * 1.25, y + 12)
    ctx.lineTo(x + m.r * 1.25, y + 12)
    ctx.fill()
    ctx.strokeStyle = "#f80d28"
    ctx.lineWidth = 3
    ctx.stroke(r.faults)
  }

  pulse(strength: number, downbeat: boolean, apoc: boolean): void {
    const r = this.rupture
    if (r && (downbeat || strength > 0)) {
      if (apoc && (downbeat || !r.flying)) this.detonate(r)
      r.hit(strength, apoc, downbeat, this.w, this.h)
      if (apoc) {
        for (let i = 0; i < 32; i++) {
          const a = rand([-3.22, .07]), v = rand([300, 963])
          this.ember(r.blastX, r.blastY, v * Math.cos(a), v * Math.sin(a), rand([.44, 1.53]), i % 9 === 0)
        }
      }
    }
    const m = moonPoint()
    this.flare = Math.max(this.flare,strength)
    this.heat = apoc ? 1 : .82
    // Alternate rather than filling every possible lane on every sixteenth.
    if (downbeat || (strength > .54 && this.particles.filter(p => p.meteor).length < (apoc ? 6 : 4))) {
      this.side *= -1
      for (let k=0; k<(downbeat ? 2 : 1); k++) {
        const side = k ? -this.side : this.side
        const angle = rand([-.23,1.19])
        const x = m.x+side*Math.cos(angle)*m.r*1.24
        const y = m.y+Math.sin(angle)*m.r*1.24
        this.particles.push({x,y,ox:x,oy:y,shard:false,vx:side*rand([314,626]),vy:rand([-261,67]),age:0,life:rand([.84,1.53]),
          radius:rand([3.4,6.1]),seed:Math.random(),meteor:true})
      }
    }
    for (let i=0; i<(apoc ? 18 : 12); i++) {
      if (i%3) this.ember(Math.random()*this.w,this.h+5,rand([-66,66]),-rand([115,341]),rand([1.4,3.1]))
      else {
        const a = Math.random()*TAU
        this.ember(m.x+Math.cos(a)*m.r*1.25,m.y+Math.sin(a)*m.r*1.25,
          Math.cos(a)*rand([72,240]),Math.sin(a)*135-60,rand([.66,1.6]))
      }
    }
  }

  frame(dt: number, back: number): void {
    const ctx = this.ctx, r = this.rupture
    if (!r || this.held && back === 0) return
    this.held = r.frozen && back === 0
    const w = this.w, h = this.h
    r.frame(dt, w, h, back)
    if (!ctx) return
    if (r.frozen) dt = 0
    this.flare *= Math.exp(-dt/.21)
    const t = this.clock += dt
    ctx.setTransform(this.dpr,0,0,this.dpr,0,0)
    ctx.clearRect(0,0,w,h)
    const edge = ctx.createRadialGradient(w*.56,h*.29,h*.24,w*.56,h*.29,Math.hypot(w,h)*.61)
    edge.addColorStop(0,"#24061b00")
    edge.addColorStop(.55,"#30071532")
    edge.addColorStop(.83,"#a0190c61")
    edge.addColorStop(1,"#ff5e167a")
    if (r.flash) {
      this.impact(ctx, r)
      ctx.setTransform(1,0,0,1,0,0)
      return
    }
    ctx.globalAlpha = r.frozen ? 0 : this.heat*(.71+.24*this.flare+.05*Math.sin(11*t))
    ctx.fillStyle = edge
    ctx.fillRect(0,0,w,h)
    this.contact(ctx, r, t)
    if (r.flying) {
      this.wind += dt * (105 + 170 * this.flare)
      while (this.wind >= 1) {
        this.wind--
        this.ember(w + 4, Math.random() * h, -w * rand([.64, 1.41]), rand([-165, 67]), 1.62)
      }
    }
    ctx.globalCompositeOperation = "lighter"
    const p = this.particles
    for (let i=p.length-1; i>=0; i--) {
      const a = p[i]!
      a.age += dt
      if (a.age>a.life || a.x < -180 || a.x>w+180 || a.y>h+140 || a.y < -120) {
        p[i] = p[p.length-1]!
        p.pop()
        continue
      }
      const fade = Math.min(1,a.age*10,(1-a.age/a.life)*3) * (1-r.home) * (r.frozen ? .68 : 1)
      const pullX = (a.ox-a.x)*r.home, pullY = (a.oy-a.y)*r.home
      const phase = a.seed*36+t*5
      if (!a.meteor) {
        a.vx += (Math.sin(phase)*159-a.vx*.43)*dt
        a.vy += (a.shard ? 748 : -27)*dt
        a.x += a.vx*dt
        a.y += a.vy*dt
        const size = a.radius, x = a.x+pullX, y = a.y+pullY
        ctx.globalAlpha = fade*(.77+.22*Math.sin(phase*2))
        const tail = Math.max(2, Math.abs(a.vx) * .023)
        if (a.shard) {
          const u = Math.cos(phase)*size, v = Math.sin(phase)*size
          ctx.drawImage(this.glow,x-2*size,y-2*size,4*size,4*size)
          ctx.globalCompositeOperation = "source-over"
          ctx.beginPath()
          ctx.moveTo(x-u,y-v)
          ctx.lineTo(x+.41*v,y-.41*u)
          ctx.lineTo(x+u,y+v)
          ctx.fillStyle = "#21060b"
          ctx.fill()
          ctx.strokeStyle = r.frozen ? "#fa1239" : "#ff8533"
          ctx.lineWidth = 1.13
          ctx.stroke()
          ctx.globalCompositeOperation = "lighter"
        } else if (r.flying && tail > 7) {
          ctx.drawImage(this.glow,x-tail,y-size,tail*2,size*2)
        } else ctx.drawImage(this.glow,x-size,y-size*1.51,2*size,3.02*size)
        continue
      }
      const gravity = 816
      a.x += a.vx*dt
      a.y += (a.vy+gravity*dt*.5)*dt
      a.vy += gravity*dt
      if (Math.random()<dt*34) this.ember(a.x,a.y,a.vx*.18+rand([-50,50]),a.vy*.13-52,rand([.31,.87]))
      // Soft overlapping knots taper into isolated sparks, not a solid line.
      const trail = Math.min(.266,a.age)
      const knots = Math.max(12,Math.ceil(trail*Math.hypot(a.vx,a.vy)*.42))
      for (let j=0; j<knots; j++) {
        const u = j/knots, back = trail*u
        const x = a.x+pullX-a.vx*back+u*2*Math.sin(phase+u*13)
        const y = a.y+pullY-(a.vy-gravity*back*.5)*back+u*3*Math.cos(phase+u*17)
        const r = a.radius*(3.13-2.61*u)*(.89+.11*Math.cos(phase+u*31))
        ctx.globalAlpha = fade*(1-u)**1.12*.58
        ctx.drawImage(this.glow,x-r,y-r,r*2,r*2)
      }
      const bloom = a.radius*6
      ctx.globalAlpha = fade
      ctx.drawImage(this.glow,a.x+pullX-bloom,a.y+pullY-bloom,bloom*2,bloom*2)
    }
    cutMoon(ctx,this.dpr)
    ctx.setTransform(1,0,0,1,0,0)
  }
}

/* ================================================================== Run #2's sky and stingers */

const SKY_REST: SkyFrame = { intensity: 0, moonScale: 1, eclipse: 0, kickPulse: 0, auroraBoost: 0, cometBoost: 0, spinBoost: 0, hueShift: 0, faceTurn: 0, firePower: 0, rage: 0, eyeGlare: 0, jawOpen: 0, solo: 0, rain: 0, thunder: 0, lightning: 0, strike: 0 }
function hemoSky(detail: SkyFrame): void {
  window.dispatchEvent(new CustomEvent<SkyFrame>("hemo:sky", { detail }))
}

/**
 * The encore's sky at bar `b` (continuous) in act rank `r`. The lead-in only hints: the moon
 * breathes on the beat, a comet or two, the aurora stirring. Bars 0..7 warm it to a 1.35x moon;
 * the chorus (8..11) draws a supermoon out of the storm, with just the shadow of the far side
 * visible in the stillness of the solo (12..13). The key change (14..17) swings a colossal
 * 3.1 → 3.4x moon all the way round, its evil face on you, breathing fire; bar 18 eclipses it in crimson.
 */
function encoreSky(r: number, b: number, kick: number): SkyFrame {
  if (r >= 6) return { intensity: 0.45, moonScale: 2.8, eclipse: 1, kickPulse: 0, auroraBoost: 0, cometBoost: 0, spinBoost: 0.15, hueShift: 0, faceTurn: 1, firePower: 0, rage: 0.3, eyeGlare: 0 }
  const calm = { faceTurn: 0, firePower: 0, rage: 0, eyeGlare: 0 }
  const beat = 1 - (((b * 4) % 1) + 1) % 1
  if (b < 0) {
    const u = clamp01((b + 3) / 3)
    return {
      intensity: 0.1 * u, moonScale: 1 + 0.07 * u, eclipse: 0,
      kickPulse: Math.max(kick * 0.5, beat * beat * beat * (0.22 + 0.38 * u)),
      auroraBoost: 0.6 * u * u, cometBoost: u > 0.15 ? 0.2 + 0.12 * u : 0, spinBoost: 0.4 * u, hueShift: 0, ...calm,
    }
  }
  if (b < 8) {
    const u = b / 8
    return { intensity: 0.38 + 0.22 * u, moonScale: 1.07 + 0.28 * smooth(u), eclipse: 0, kickPulse: kick, auroraBoost: 0.9 + 0.4 * u, cometBoost: 0.3 + 0.1 * u, spinBoost: 0.7 + 0.3 * u, hueShift: 0.3 * u, ...calm }
  }
  if (b >= 12 && b < 14) {
    const u = smooth((b - 12) / 2)
    return { ...SKY_REST, intensity: .12, moonScale: 2.1 + .28 * u, faceTurn: .255 + .075 * u,
      solo: 1, eyeGlare: .07, spinBoost: .2 }
  }
  if (b < 12) {
    const u = smooth((b - 8) / 4)
    return {
      intensity: 0.8, moonScale: 1.8 + 0.45 * u, eclipse: 0, kickPulse: kick, auroraBoost: 1.7, cometBoost: 0.75, spinBoost: 1.6, hueShift: b * 0.25,
      // Just a hint of the far hemisphere before the solo.
      faceTurn: 0.245 * u, firePower: 0, rage: 0.2 + 0.25 * u, eyeGlare: 0.3 + 0.4 * u + 0.3 * kick,
    }
  }
  const k = smooth((b - 14) / 4)
  return {
    intensity: 1, moonScale: 3.1 + 0.3 * k, eclipse: 0, kickPulse: kick, auroraBoost: 0, cometBoost: 0, spinBoost: 2.6, hueShift: b * 0.35,
    jawOpen: b < 16 ? .08 : .73 + .27 * smooth((b - 16) / .14),
    faceTurn: 1, firePower: 0.85 + 0.15 * smooth((b - 14) / 2), rage: 0.8 + 0.2 * k, eyeGlare: 0.75 + 0.25 * kick,
  }
}

/** Two seconds of white noise for the stingers, one per context. */
let stingNoise: AudioBuffer | null = null
function noiseFor(ac: BaseAudioContext): AudioBuffer {
  if (stingNoise && stingNoise.sampleRate === ac.sampleRate) return stingNoise
  const buf = ac.createBuffer(1, Math.ceil(ac.sampleRate * 2), ac.sampleRate)
  const d = buf.getChannelData(0)
  let seed = 0x5eed1e
  for (let i = 0; i < d.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    d[i] = seed / 2147483648 - 1
  }
  stingNoise = buf
  return buf
}

/** The stingers in flight, so a hard stop can silence them. */
const stingers = new Set<GainNode>()

/** A stinger's own bus: `dur` seconds long from now, then disconnected. Null if nothing may sound. */
function stingBus(gain: number, dur: number): { ac: AudioContext; out: GainNode } | null {
  if (!sfxAudible()) return null
  const ac = sfxContext()
  if (!ac || ac.state === "closed") return null
  if (ac.state === "suspended") void ac.resume().catch(() => {})
  const out = ac.createGain()
  out.gain.value = gain
  out.connect(ac.destination)
  stingers.add(out)
  window.setTimeout(() => { stingers.delete(out); out.disconnect() }, (dur + 0.3) * 1000)
  return { ac, out }
}

function hushStingers(): void {
  for (const g of stingers) {
    const t = g.context.currentTime
    g.gain.cancelScheduledValues(t)
    g.gain.setValueAtTime(g.gain.value, t)
    g.gain.setTargetAtTime(0, t, 0.03)
    window.setTimeout(() => g.disconnect(), 200)
  }
  stingers.clear()
}

/** An envelope: silent, up to `peak` in `atk` s, then down over `dec` s (exponential). */
function env(g: AudioParam, t: number, peak: number, atk: number, dec: number): void {
  g.setValueAtTime(0.0001, t)
  g.exponentialRampToValueAtTime(peak, t + atk)
  g.exponentialRampToValueAtTime(0.0001, t + atk + dec)
}

function noiseSrc(ac: AudioContext, t: number, dur: number): AudioBufferSourceNode {
  const n = ac.createBufferSource()
  n.buffer = noiseFor(ac)
  n.loop = true
  n.start(t, Math.random() * 1.5)
  n.stop(t + dur)
  return n
}

/**
 * Bar 18, the eclipse snaps over the supermoon: the band's cheer power-downs on a tape stop, a
 * crystalline crack splits it, and a deep 42 Hz sub-thump lands under the crimson corona.
 */
function playEclipseStinger(): void {
  const bus = stingBus(0.72, 2.4)
  if (!bus) return
  const { ac, out } = bus
  const t = ac.currentTime + 0.012
  // The tape stop: a detuned saw-and-square stack sagging from A3 to a growl, its lowpass closing.
  const lp = ac.createBiquadFilter()
  lp.type = "lowpass"
  lp.Q.value = 6
  lp.frequency.setValueAtTime(4200, t)
  lp.frequency.exponentialRampToValueAtTime(160, t + 0.95)
  const tg = ac.createGain()
  tg.gain.setValueAtTime(0.0001, t)
  tg.gain.exponentialRampToValueAtTime(0.22, t + 0.012)
  tg.gain.setValueAtTime(0.22, t + 0.5)
  tg.gain.exponentialRampToValueAtTime(0.0001, t + 1.05)
  lp.connect(tg).connect(out)
  for (const [type, f] of [["sawtooth", 220], ["sawtooth", 221.6], ["square", 110]] as const) {
    const o = ac.createOscillator()
    o.type = type
    o.frequency.setValueAtTime(f * 1.5, t)
    o.frequency.exponentialRampToValueAtTime(f * 0.1, t + 1)
    o.connect(lp)
    o.start(t)
    o.stop(t + 1.1)
  }
  // The crack: a hard, bright noise snap, then shards of glass ringing out high.
  const hp = ac.createBiquadFilter()
  hp.type = "highpass"
  hp.frequency.value = 3200
  const cg = ac.createGain()
  env(cg.gain, t, 0.55, 0.002, 0.16)
  noiseSrc(ac, t, 0.25).connect(hp).connect(cg).connect(out)
  for (let i = 0; i < 6; i++) {
    const at = t + 0.004 + i * 0.013 + Math.random() * 0.03
    const o = ac.createOscillator()
    o.type = "sine"
    o.frequency.value = 2900 + Math.random() * 4800
    const g = ac.createGain()
    env(g.gain, at, 0.05 + Math.random() * 0.05, 0.001, 0.22 + Math.random() * 0.45)
    o.connect(g).connect(out)
    o.start(at)
    o.stop(at + 0.8)
  }
  // The sub-thump: a sine punched in at 95 Hz and dropped to 42 Hz, long and deep.
  const sub = ac.createOscillator()
  sub.type = "sine"
  sub.frequency.setValueAtTime(95, t)
  sub.frequency.exponentialRampToValueAtTime(42, t + 0.09)
  const sg = ac.createGain()
  env(sg.gain, t, 0.95, 0.006, 1.6)
  sub.connect(sg).connect(out)
  sub.start(t)
  sub.stop(t + 1.75)
}

/** One exposed "la-ah" voice, opening on each half-bar of Ebmaj7, F7,
 * F#dim7, G7. Trigger each syllable from the score so seeks stay in time. */
function singSoloNote(midi: number, duration: number): (() => void) | undefined {
  const bus = stingBus(.32, duration)
  if (!bus) return
  const { ac, out } = bus
  const t = ac.currentTime + .005, end = t + duration
  const voice = ac.createOscillator(), vibrato = ac.createOscillator()
  const pitch = 440 * 2 ** ((midi - 69) / 12)
  voice.type = "sawtooth"
  voice.frequency.setValueAtTime(pitch * .956, t)
  voice.frequency.exponentialRampToValueAtTime(pitch, t + .058)
  vibrato.frequency.value = 5.4
  const depth = ac.createGain()
  depth.gain.setValueAtTime(0, t + .09)
  depth.gain.linearRampToValueAtTime(14, t + duration * .7)
  vibrato.connect(depth).connect(voice.detune)
  const breath = ac.createGain()
  breath.gain.setValueAtTime(0, t)
  breath.gain.linearRampToValueAtTime(1, t + .065)
  breath.gain.linearRampToValueAtTime(.79, end - .12)
  breath.gain.linearRampToValueAtTime(0, end)
  breath.connect(out)
  // A single glottal source through three moving vowel resonances.
  for (const [from, to, level] of [[390, 845, 1], [1490, 1190, .58], [2760, 2940, .13]] as const) {
    const vowel = ac.createBiquadFilter(), gain = ac.createGain()
    vowel.type = "bandpass"
    vowel.Q.value = 4
    vowel.frequency.setValueAtTime(from, t)
    vowel.frequency.setTargetAtTime(to, t + .025, .029)
    gain.gain.value = level
    voice.connect(vowel).connect(gain).connect(breath)
  }
  const stop = () => {
    out.gain.setTargetAtTime(0, ac.currentTime, .012)
    unsubscribe()
  }
  const unsubscribe = subscribeSfx(() => { if (!sfxAudible()) stop() })
  voice.onended = unsubscribe
  for (const source of [voice, vibrato]) {
    source.start(t)
    source.stop(end + .01)
  }
  return stop
}
/** A short pressure transient, the falling sub and a fan of delayed
 * splinters. Keep the sources as well as the bus so key-up stops the tail. */
function playRupture(): (() => void) | undefined {
  const bus = stingBus(.54, 1.26)
  if (!bus) return
  const { ac, out } = bus
  const t = ac.currentTime + .005
  const sub = ac.createOscillator(), body = ac.createGain()
  const sources: AudioScheduledSourceNode[] = [sub]
  sub.frequency.setValueAtTime(147, t)
  sub.frequency.exponentialRampToValueAtTime(48, t + .092)
  sub.frequency.exponentialRampToValueAtTime(26, t + .92)
  env(body.gain, t, .76, .004, 1.1)
  sub.connect(body).connect(out)
  sub.start(t)
  sub.stop(t + 1.15)
  for (let i = 0; i < 10; i++) {
    const at = t + (i ? .007 + i * i * .004 : 0)
    const dur = i ? rand([.09, .36]) : 1.23
    const src = noiseSrc(ac, at, dur)
    sources.push(src)
    const filter = ac.createBiquadFilter(), gain = ac.createGain()
    filter.type = i ? "bandpass" : "lowpass"
    filter.frequency.setValueAtTime(i ? rand([2200, 9400]) : 2900, at)
    filter.frequency.exponentialRampToValueAtTime(i ? rand([900, 3140]) : 134, at + dur * .37)
    filter.Q.value = i ? 3 + i : 1.7
    env(gain.gain, at, i ? .4 : .83, .002, dur - .005)
    src.connect(filter).connect(gain).connect(out)
  }
  const stop = () => {
    out.disconnect()
    for (const src of sources) src.stop()
    off()
  }
  const off = subscribeSfx(() => { if (!sfxAudible()) stop() })
  return stop
}

/**
 * Bar 14, the moon turns its evil face on you and breathes fire: a dragon-flame whoosh (noise
 * through a resonant band swept up and back down), a low furnace rumble under it, a sub drop and
 * a crackle of sparks. 1.4 s, on the stingers' bus, so a hard stop hushes it.
 */
function playFireRoar(): void {
  const bus = stingBus(0.5, 1.5)
  if (!bus) return
  const { ac, out } = bus
  const t = ac.currentTime + 0.01
  const bp = ac.createBiquadFilter()
  bp.type = "bandpass"
  bp.Q.value = 0.9
  bp.frequency.setValueAtTime(260, t)
  bp.frequency.exponentialRampToValueAtTime(2600, t + 0.32)
  bp.frequency.exponentialRampToValueAtTime(520, t + 1.35)
  const wg = ac.createGain()
  env(wg.gain, t, 0.7, 0.28, 1.08)
  noiseSrc(ac, t, 1.4).connect(bp).connect(wg).connect(out)
  const lp = ac.createBiquadFilter()
  lp.type = "lowpass"
  lp.frequency.value = 170
  lp.Q.value = 1.2
  const rg = ac.createGain()
  env(rg.gain, t, 0.85, 0.18, 1.2)
  noiseSrc(ac, t, 1.4).connect(lp).connect(rg).connect(out)
  const sub = ac.createOscillator()
  sub.type = "sine"
  sub.frequency.setValueAtTime(72, t)
  sub.frequency.exponentialRampToValueAtTime(36, t + 0.9)
  const sg = ac.createGain()
  env(sg.gain, t, 0.6, 0.05, 1.25)
  sub.connect(sg).connect(out)
  sub.start(t)
  sub.stop(t + 1.4)
  const hp = ac.createBiquadFilter()
  hp.type = "highpass"
  hp.frequency.value = 2400
  const cg = ac.createGain()
  cg.gain.setValueAtTime(0.0001, t)
  const pops = Array.from({ length: 14 }, () => t + 0.12 + Math.random() * 1.1).sort((x, y) => x - y)
  for (let i = 0; i < pops.length; i++) {
    const at = Math.max(pops[i]!, i > 0 ? pops[i - 1]! + 0.07 : 0)
    cg.gain.setValueAtTime(0.0001, at)
    cg.gain.exponentialRampToValueAtTime(0.18 + Math.random() * 0.22, at + 0.003)
    cg.gain.exponentialRampToValueAtTime(0.0001, at + 0.03 + Math.random() * 0.03)
  }
  noiseSrc(ac, t, 1.4).connect(hp).connect(cg).connect(out)
}

/**
 * Bar 20, the page snaps back to the dark sheet: a low metallic swell drawn in backwards that
 * locks shut on the impact `lead` s from now, and a dark bronze iron bell tolling out over it.
 */
function playReturnStinger(lead: number): void {
  const bus = stingBus(0.68, lead + 5.4)
  if (!bus) return
  const { ac, out } = bus
  const now = ac.currentTime + 0.01
  const hit = now + Math.max(0.06, lead)
  // The reverse swell: noise and an inharmonic square cluster through a resonant band sweeping up.
  const bp = ac.createBiquadFilter()
  bp.type = "bandpass"
  bp.Q.value = 7
  bp.frequency.setValueAtTime(320, now)
  bp.frequency.exponentialRampToValueAtTime(2300, hit)
  const swell = ac.createGain()
  swell.gain.setValueAtTime(0.0001, now)
  swell.gain.exponentialRampToValueAtTime(0.42, hit - 0.012)
  swell.gain.linearRampToValueAtTime(0.0001, hit + 0.01)
  bp.connect(swell).connect(out)
  noiseSrc(ac, now, hit - now + 0.05).connect(bp)
  for (const f of [87, 131.3, 197.1, 263.5]) {
    const o = ac.createOscillator()
    o.type = "square"
    o.frequency.setValueAtTime(f * 0.94, now)
    o.frequency.exponentialRampToValueAtTime(f, hit)
    const g = ac.createGain()
    g.gain.value = 0.16
    o.connect(g).connect(bp)
    o.start(now)
    o.stop(hit + 0.05)
  }
  // The lock: a heavy low thud, a 55 → 36 Hz body and one bright metal click.
  const lp = ac.createBiquadFilter()
  lp.type = "lowpass"
  lp.frequency.value = 190
  const thud = ac.createGain()
  env(thud.gain, hit, 0.8, 0.003, 0.32)
  noiseSrc(ac, hit, 0.4).connect(lp).connect(thud).connect(out)
  const body = ac.createOscillator()
  body.frequency.setValueAtTime(58, hit)
  body.frequency.exponentialRampToValueAtTime(36, hit + 0.25)
  const bg = ac.createGain()
  env(bg.gain, hit, 0.85, 0.004, 0.9)
  body.connect(bg).connect(out)
  body.start(hit)
  body.stop(hit + 1)
  const click = ac.createBiquadFilter()
  click.type = "highpass"
  click.frequency.value = 5200
  const kg = ac.createGain()
  env(kg.gain, hit, 0.4, 0.001, 0.035)
  noiseSrc(ac, hit, 0.06).connect(click).connect(kg).connect(out)
  // The bell: a dark bronze toll on D, its hum an octave down, minor-third tierce, beating pairs.
  const D = 73.42
  const partials: readonly (readonly [number, number, number])[] = [
    [1, 0.34, 5], [1.004, 0.16, 4.6], [2, 0.3, 4], [2.4, 0.2, 3.2], [3, 0.16, 2.6],
    [4, 0.15, 2], [5.04, 0.09, 1.5], [5.37, 0.07, 1.3], [6.72, 0.05, 1], [8.13, 0.035, 0.7],
  ]
  for (const [ratio, amp, dec] of partials) {
    const o = ac.createOscillator()
    o.type = "sine"
    o.frequency.value = D * ratio
    const g = ac.createGain()
    env(g.gain, hit, amp, 0.004, dec)
    o.connect(g).connect(out)
    o.start(hit)
    o.stop(hit + dec + 0.05)
  }
  const strike = ac.createBiquadFilter()
  strike.type = "bandpass"
  strike.frequency.value = 2400
  strike.Q.value = 2
  const stg = ac.createGain()
  env(stg.gain, hit, 0.22, 0.001, 0.08)
  noiseSrc(ac, hit, 0.12).connect(strike).connect(stg).connect(out)
}

/* ================================================================== the stage */

export interface StageFxOptions {
  /** The sheet the stage plays on: only words and edges inside it are touched. */
  root: HTMLElement
  meta: VariationMeta
  /** The playing variation's meters, read once a frame for glow and vignette. */
  meters?: () => StemLevels | null
}

export interface StageFx {
  readonly phase: RequiemPhase
  /** What the ink is printed with, once the press is built (null before, or with no GPU at all). */
  readonly backend: GpuBackend | null
  /** Swap the look (between auditions). */
  setVariation(meta: VariationMeta): void
  /** Wake: beats may re-arm the stage again (after a release or reset). */
  listen(): void
  onPhase(phase: RequiemPhase, bar: number, gear: Gear): void
  onBeat(ev: BeatEvent): void
  /** A crimson impact (a wavefront and a stippled flash off the drop, an ink surge) on demand. */
  impact(strength?: number): void
  /** Gracefully back to calm: the ink thins out, words heal, overlays fade, then everything is removed. */
  release(): void
  /** Everything removed now. */
  reset(): void
  /** Which wordless finale Bar 20 plays. */
  readonly finaleKind: FinaleKind
  setFinale(kind: FinaleKind): void
  /**
   * Run #2, the anime encore: the stage tints pink and gold and chants the happy liturgy, and Bar
   * 20's slam takes the page OUT of Kawaii Mode (the wipe reveals the dark sheet, no stinger).
   */
  readonly animeEncore: boolean
  setAnimeEncore(on: boolean): void
  /** For the lab's readout and leak checks. */
  stats(): { armed: boolean; particles: number; words: number; nodes: number; finale: FinaleKind | null; backend: GpuBackend | null; fps: number }
}

type LayerName = "vignette" | "dark"
const LAYERS: readonly LayerName[] = ["vignette", "dark"]
type Flag = "glow" | "inv" | "dark" | "out"
const PAGE_FLAGS: readonly Flag[] = ["glow", "inv", "dark"]
/** Bars of the storm that tip it into overdrive and apocalypse. */
const OVERDRIVE_BAR = 14
const APOCALYPSE_BAR = 16
/** The fog's weight per fury. */
const FOG_AT = [0.78, 0.92, 1] as const
const RINGS = 16
const RING_LIFE = 0.85
/** The shatter's glass dust and molten sparks: how many hang in the gaps. */
const DUST = 1100
const SPARKS = 420
/**
 * The crescendo, per bar from the 2x (bar 4) to the freeze (bar 18): how hard the page is struck,
 * how thick the embers fly and how far the halo throbs. Every step up is felt.
 */
const CLIMB = [0.35, 0.42, 0.5, 0.6, 0.66, 0.7, 0.74, 0.78, 0.82, 0.85, 0.9, 0.92, 1, 1] as const
const climbAt = (bar: number) => (bar < 4 ? 0 : bar >= 18 ? 1 : CLIMB[bar - 4]!)
const CLIMB_AT: Partial<Record<RequiemPhase, number>> = { doubletime: 0.35, choir: 0.66, rain: 0.82, freeze: 1, return: 1, verdict: 1 }
/** How long a suction ring takes to close on the drop (s), and how far out it starts (CSS px). */
const SUCK_RING_S = 0.3
const SUCK_RING_R = 250

export function createStageFx(opts: StageFxOptions): StageFx {
  return new Stage(opts)
}

class Stage implements StageFx {
  phase: RequiemPhase = "idle"
  private meta: VariationMeta
  private look: Look
  private armed = false
  private listening = true
  private style: HTMLStyleElement | null = null
  private readonly layers = new Map<LayerName, HTMLElement>()
  private storm: Storm | null = null
  private gpu: RequiemGpu | null = null
  private readonly press: TextPress
  private raf = 0
  private last = 0
  private readonly timers = new Set<number>()
  private outTimer = 0
  private invTimer = 0
  private rootMarked = false
  // Envelopes, 0..1.
  private kick = 0
  private snare = 0
  private sub = 0
  private choir = 0
  private energy = 0
  /** The red plate: a damped spring, struck off register and ringing home. */
  private slipPos = 0
  private slipVel = 0
  /** Beat 1 of the bar, decaying (the lockup flares). */
  private barEnv = 0
  private lastBar = -99
  private fury: Fury = 0
  private inkAt = 0
  private boltAt = 0
  private quakeAt = 0
  private quake: Animation | null = null
  private redactAt = 0
  private glitchAt = 0
  /** The crescendo (0..1), from the bar. */
  private climb = 0
  private ringKickAt = 0
  private snareQuakeAt = 0
  /** Bar 19: a wave of the storm has just landed in the drop (0..1, decaying), when (s), how far the cracks have jumped, and the last slam (ms). */
  private suck = 0
  private suckAt = -9
  private crack = 0
  private slamAt = 0
  finaleKind: FinaleKind = "shatter"
  animeEncore = false
  private goldTimer = 0
  /** Run #2's idol stage (bars 0..17), its dancers, whether Hemo-chan's mic is live, and the dark turn. */
  private readonly idol = new IdolShow()
  private readonly dance = new IdolDance()
  /** Run #2's key change: the moon's firestorm over the page, and whether its ignition has roared yet. */
  private readonly fire = new MoonFire()
  private spotlight = false
  private stopSoloNote?: () => void
  private roared = false
  private lightningAt = -Infinity
  private strikeSeed = 0
  private micLive = false
  private encoreDark = false
  private fin: FinaleRun | null = null
  private readonly lev: Levitation
  /** The whiplash after the finale (BLOOD IS NEATO :D). */
  private readonly neato = new Neato()
  private stampAt = 0
  /** When the idol stage last fired a shooting-star strike (ms). */
  private strikeAt = 0
  /** The drop's heat: 0 its own crimson, 1 bone. Charged across bar 19, held through the finale, cooled on the way home. */
  private heat = 0
  private heatShown = 0
  /** The page's own moving parts, and whether the act strikes the plate off register and breathes the drop. */
  private readonly plate = new PagePlate()
  private slipOn = false
  private breatheOn = false
  private ro: ResizeObserver | null = null
  /** The shatter's dust and sparks: each one's seam (radius, bearing), its throw, and its own draw. */
  private readonly dust = new Float32Array((DUST + SPARKS) * 4)
  /** How far the shatter's film has run backwards (0..1). */
  private finBack = 0
  /** Run #2's sky: the last beat's bar (continuous) and when it came (ms), and whether the sky is being driven. */
  private skyBar = -99
  private skyBarAt = 0
  private skyDriven = false

  // What the press prints from.
  private readonly ub = new Float32Array(UNIFORM_FLOATS)
  private readonly marks = new Float32Array(MAX_MARKS * MARK_FLOATS)
  /** The scene's clock (s): the room's, but for bullet time. */
  private clock = 0
  private fog = 0
  private gain = 1
  private cut = 0
  /** The flash: its strength, when it fired (ms), where (client px), and whether it is the darkroom's double pop. */
  private flashAmp = 0
  private flashAt = -1e9
  private flashX = 0
  private flashY = 0
  private flashPop = false
  /** Wavefronts: x, y (page px), start (s), strength. */
  private readonly rings = new Float32Array(RINGS * 4).fill(-9)
  private ringAt = 0
  /** The drop, in page px: bulb centre, bulb radius, bulb-to-tip. Re-read a few times a second. */
  private readonly drop = new Float32Array(4)
  /** The drop's radius as printed: the encore eases it, so the dark turn opens it out of nothing. */
  private dropR = 0
  /** Re-read only when the layout may have moved it: a resize, a scroll, a new act. Never on a timer in the frame loop. */
  private dropDirty = true
  /** The backing store's scale on a slow machine, and the frames that argued for lowering it. */
  private quality = 1
  private slowFrames = 0
  private frameEma = 1 / 60

  constructor(private readonly opts: StageFxOptions) {
    this.meta = opts.meta
    this.look = LOOKS[opts.meta.id]
    this.press = new TextPress(opts.root)
    this.lev = new Levitation(opts.root)
    // Build the GPU press + both Blood wasm32 kernels (physics & 48 kHz studio DSP) lazily.
    void warmRequiemGpu()
    void loadRequiemSimWasm().catch(() => {})
    void warmRequiemDspWasm().catch(() => {})
  }

  get backend(): GpuBackend | null { return requiemGpu()?.backend ?? null }

  setVariation(meta: VariationMeta): void {
    this.meta = meta
    this.look = LOOKS[meta.id]
    if (this.storm) {
      this.storm.look = this.look
      this.storm.beatSec = 60 / Math.max(40, meta.bpm)
    }
    if (this.armed) document.documentElement.dataset.rqfxVar = meta.id
  }

  listen(): void { this.listening = true }

  setFinale(kind: FinaleKind): void { this.finaleKind = kind }

  setAnimeEncore(on: boolean): void {
    this.animeEncore = on
    this.press.litany = on ? ANIME_LITANY : LITANY
    if (!on) this.skyRest()
    if (this.armed) {
      const html = document.documentElement
      if (on) html.dataset.rqfxEncore = "1"
      else { delete html.dataset.rqfxEncore; delete html.dataset.rqfxGold }
    }
    if (!on) this.idolOff()
  }

  /** Bars 0..17 of the encore: the idol's stage instead of the Requiem's storm. */
  private idolStage(r = RANK[this.phase]): boolean { return this.animeEncore && r >= 2 && r <= 5 }

  /** The encore before its dark turn (bars -3..17): no drop hole, no crimson halo, no ink needles. */
  private idolSky(r = RANK[this.phase]): boolean { return this.animeEncore && r < 6 }

  /** Hemo-chan's mic off, and (once) say so. */
  private micOff(): void {
    this.stopSoloNote?.()
    this.stopSoloNote = undefined
    if (!this.micLive) return
    this.micLive = false
    hemoIdol({ active: false })
  }

  /** The encore's dark turn on the page (`data-rqfx-encore-dark`), or off. */
  private setEncoreDark(on: boolean): void {
    if (on === this.encoreDark) return
    this.encoreDark = on
    const html = document.documentElement
    if (on) html.dataset.rqfxEncoreDark = "1"
    else delete html.dataset.rqfxEncoreDark
  }

  /** Everything of the idol's stage gone at once. */
  private idolOff(): void {
    this.micOff()
    this.dance.cancel()
    this.idol.detach()
    this.fire.detach()
    this.spotlight = false
    this.roared = false
    this.lightningAt = -Infinity
    if (this.gpu) this.gpu.canvas.style.visibility = ""
    this.setEncoreDark(false)
  }

  /** One beat of the idol's stage: the mic, the bursts, the confetti, the speedlines, the dance. */
  private idolBeat(ev: BeatEvent): void {
    const perf = performance.now(), now = perf / 1000
    const r = RANK[this.phase]
    this.setFury(0)
    this.setClimb(Math.max(CLIMB_AT[this.phase] ?? 0, climbAt(ev.bar)))
    // Beat 1 of every bar: the act's words, and the press flashes gold.
    if (ev.bar !== this.lastBar) {
      this.lastBar = ev.bar
      this.barEnv = 1
      this.sing(this.phase, ev.bar)
      if (ev.bar < 12) this.goldFlash(140)
    }
    const q = ev.step16 % 4 === 0
    const bar = ev.bar
    if (q && bar >= 0 && bar < 18) {
      this.micLive = true
      hemoIdol({ active: true, beat: ev.step16 >> 2, beatPhase: 0, bar, energy: bar >= 12 && bar < 14 ? Math.max(.65, this.energy) : this.energy, kick: ev.kick })
    }
    if (bar >= 12 && bar < OVERDRIVE_BAR) {
      if (ev.step16 % 8 === 0) {
        const syllable = (bar - 12) * 2 + ev.step16 / 8
        this.stopSoloNote?.()
        this.stopSoloNote = singSoloNote([67, 69, 72, 71][syllable]!, (syllable === 3 ? 60 : 120) / this.meta.bpm)
      }
      if (!q) hemoIdol({ active: true, beatPhase: (ev.step16 % 4) / 4, bar, energy: Math.max(.53, this.energy) })
      return
    }
    if (this.stopSoloNote) {
      this.stopSoloNote()
      this.stopSoloNote = undefined
    }
    if (bar >= 8 && (ev.step16 === 0 || ev.kick > .58 || (bar < OVERDRIVE_BAR && ev.snare > .58))) {
      this.lightningAt = perf
      this.strikeSeed = bar * 16 + ev.step16
    }
    if (bar >= OVERDRIVE_BAR && bar < 18) {
      this.fireBeat(ev, perf)
      return
    }
    // A soft pink halo off the drop on the kicks, and now and then a word stamped with the happy liturgy.
    if (r >= 3 && ev.kick > 0.45 && perf - this.ringKickAt > 160) {
      this.ringKickAt = perf
      const [rx, ry] = this.dropPoint()
      this.ring(rx, ry, now, 0.3 + 0.45 * this.climb * ev.kick)
    }
    if ((this.phase === "choir" || this.phase === "rain") && (ev.kick >= 0.7 || ev.snare >= 0.6 || ev.bell > 0.5) && perf - this.stampAt > 900) {
      this.stampAt = perf
      this.press.stamp(1, perf)
    }
    const [cx, cy] = this.dropPoint()
    const chorus = bar >= 8 && bar < 12
    const climb = this.climb
    const downbeat = ev.step16 === 0
    const blast = downbeat && (bar === 0 || bar === 8)
    if (blast) {
      const k = bar === 0 ? 1 : 1.3
      this.idol.burst(cx, cy, Math.round(150 * k), 1.25 * k)
      this.idol.confetti(Math.round(90 * k))
      this.idol.speedlines(1, 1)
      // Fireworks out on the sheet, too.
      for (let n = 0; n < 3; n++) this.idol.burst(window.innerWidth * (0.15 + Math.random() * 0.7), window.innerHeight * (0.15 + Math.random() * 0.5), 34, 0.8)
    } else if (q) {
      this.idol.burst(cx, cy, Math.round(4 + 10 * climb + 8 * ev.kick + (chorus ? 6 : 0)), 0.65 + 0.4 * climb)
      if (downbeat && bar >= 4) this.idol.speedlines(chorus ? 0.75 : 0.45, chorus ? 0.35 : 0.15)
    }
    if (chorus && ev.step16 % 2 === 0) this.idol.confetti(5)
    if (ev.snare > 0.6 && chorus) this.idol.speedlines(0.55)
    if (q) this.dance.beat(60 / Math.max(40, this.meta.bpm), Math.min(1, 0.35 + climb * 0.65), blast || (downbeat && chorus && bar % 2 === 0))
    this.idolSetPieces(ev, perf, blast)
  }

  /** The first overload loosens the sheet; the next two downbeats tear it apart. */
  private fireBeat(ev: BeatEvent, perf: number): void {
    const down = ev.step16 === 0
    const apoc = ev.bar >= APOCALYPSE_BAR
    if (!this.roared) {
      this.roared = true
      this.idol.burn()
      this.fire.ignite(this.opts.root)
      this.plate.vignette(0)
      playFireRoar()
    }
    if (down || ev.kick>0 || ev.step16%4===2) this.fire.pulse(down ? 1 : ev.kick,down,apoc)
    if (down || (ev.kick>.45 && perf-this.quakeAt>135)) {
      this.quakeAt = perf
      if (down && apoc) this.shudder(27, 286)
      else this.shudder(down ? 5 : (apoc ? 4.6 : 2.8)*ev.kick, down ? 175 : 98)
    }
  }

  /** Follow-spots and shooting stars yield to the weather at the key change. */
  private idolSetPieces(ev: BeatEvent, perf: number, blast: boolean): void {
    const bar = ev.bar
    const on = bar >= 0 && bar < 18
    const chorus = bar >= 8 && bar < 12
    const barSec = 4 * 60 / Math.max(40, this.meta.bpm)
    const slam = ev.step16 === 0 && bar === 8
    this.idol.rig(on ? .55 + .21 * this.climb : 0, ev.kick, chorus || bar >= 12 ? .45 : .15, slam, barSec)
    if (bar >= 4 && bar < OVERDRIVE_BAR) {
      const doubled = chorus
      const gap = doubled ? 200 : 700
      const hit = ev.snare >= 0.55 || ev.bell >= 0.5 || ev.step16 === 4 || ev.step16 === 12 || (doubled && ev.step16 % 4 === 0)
      if (blast) this.idol.strike(1)
      else if (hit && perf - this.strikeAt > gap) {
        this.strikeAt = perf
        this.idol.strike(.86)
      }
    }
    this.idol.shower(chorus ? 10 : 0)
    if (bar === 11 && ev.step16 % 2 === 0) this.idol.swirl(2)
  }

  /**
   * Run #2's Midnight sky, once a frame: the act and the bar (run on from the last beat at the
   * song's tempo) and the kick decide the moon, the aurora, the comets and the eclipse.
   */
  private driveSky(ms: number, dt: number): void {
    const r = RANK[this.phase]
    if (!this.animeEncore || !this.armed || r === 0 || this.outTimer) { this.skyRest(); return }
    const barSec = 240 / Math.max(40, this.meta.bpm)
    const b = this.skyBar <= -90 ? -3 : this.skyBar + Math.min(2 / 16, Math.max(0, ms - this.skyBarAt) / 1000 / barSec)
    if (this.encoreDark && window.__hemoMoonPos) {
      // The eclipse follows the projected disc as it settles and on resize.
      const { x, y, r } = window.__hemoMoonPos
      const aperture = `circle ${Math.round(1.8 * r)}px at ${Math.round(x)}px ${Math.round(y)}px`
      for (const layer of this.layers.values()) layer.style.setProperty("--rq-aperture", aperture)
    }
    const sky = encoreSky(r, b, this.kick)
    const rupture = this.fire.rupture
    if (rupture) {
      sky.blastX = rupture.blastX
      sky.blastY = rupture.blastY
      this.fire.frame(dt, r === 7 ? clamp01(b - 19) : 0)
    }
    sky.jawOpen ??= 0
    sky.solo ??= 0
    this.spotlight = sky.solo > 0
    if (this.spotlight) this.idol.solo(b, sky)
    const storm = b >= 8 && r < 6 && !sky.solo
    sky.rain = r >= 6 || storm ? 1 : sky.solo ? .81 : b < 0 ? 0 : .39 + .24 * smooth(b / 8)
    sky.thunder = r >= 6 || storm ? 1 : 0
    const age = Math.max(0, ms - this.lightningAt) / 1000
    sky.lightning = storm ? Math.exp(-age / .203) * (.83 + .17 * Math.cos(age * 63)) : 0
    sky.strike = this.strikeSeed
    hemoSky(sky)
    this.skyDriven = true
  }

  /** The sky back to its calm (once). */
  private skyRest(): void {
    this.spotlight = false
    if (!this.skyDriven) return
    this.skyDriven = false
    hemoSky(SKY_REST)
  }

  /** Where Bar 20 lands the page: Run #1 summons Hemo-chan, the encore gives the serious sheet back. */
  private landPage(): void {
    if (this.animeEncore) leaveHemoKawaiiMode()
    else activateHemoKawaiiMode()
  }

  stats() {
    return {
      armed: this.armed,
      particles: (this.storm?.count ?? 0) + this.idol.count + this.fire.count,
      words: this.press.size,
      nodes: document.querySelectorAll(`[data-rqfx-layer], style[data-requiem-fx], [data-rqfx-neato], ${LEV_TAG}`).length,
      finale: this.fin ? this.fin.kind : null,
      backend: this.backend,
      simEngine: this.lev.engine,
      dspEngine: requiemDspEngine(),
      fps: this.armed ? Math.round(1 / this.frameEma) : 0,
    }
  }

  /* ---------------------------------------------------------------- arming */

  private arm(): void {
    if (this.outTimer) { clearTimeout(this.outTimer); this.outTimer = 0 }
    const html = document.documentElement
    delete html.dataset.rqfxOut
    if (this.armed) return
    this.gain = 0
    this.armed = true
    if (!document.querySelector("style[data-requiem-fx]")) {
      const s = document.createElement("style")
      s.dataset.requiemFx = ""
      s.textContent = FX_CSS
      document.head.appendChild(s)
      this.style = s
    }
    html.dataset.rqfx = ""
    html.dataset.rqfxVar = this.meta.id
    if (this.animeEncore) html.dataset.rqfxEncore = "1"
    if (!this.opts.root.hasAttribute("data-rqfx-root")) {
      this.opts.root.setAttribute("data-rqfx-root", "")
      this.rootMarked = true
    }
    for (const name of LAYERS) {
      const el = document.createElement("div")
      el.dataset.rqfxLayer = name
      el.setAttribute("aria-hidden", "true")
      document.body.appendChild(el)
      this.layers.set(name, el)
    }
    this.storm = new Storm(this.look, (cx, cy, n) => this.gulp(cx, cy, n))
    this.storm.beatSec = 60 / Math.max(40, this.meta.bpm)
    this.storm.attach()
    window.addEventListener("resize", this.onResize)
    window.addEventListener("scroll", this.onScroll, { passive: true })
    // The sheet's own layout moving (a tab, an image) is a resize too.
    if (typeof ResizeObserver === "function") {
      this.ro = new ResizeObserver(this.onResize)
      this.ro.observe(this.opts.root)
    }
    this.plate.attach(this.opts.root, this.layers.get("vignette") ?? null)
    this.mountGpu()
    this.clock = 0
    this.fog = this.cut = this.flashAmp = 0
    this.rings.fill(-9)
    this.dropDirty = true
    this.last = performance.now()
    this.raf = requestAnimationFrame(this.frame)
  }

  /** Put the press's canvas on the page (now, or when it has finished building). */
  private mountGpu(): void {
    const ready = requiemGpu()
    if (ready) {
      this.gpu = ready
      ready.resize(this.quality)
      ready.mount()
      return
    }
    void warmRequiemGpu().then(g => {
      if (g && this.armed && !this.gpu) this.mountGpu()
    })
  }

  private readonly onResize = () => {
    this.gpu?.resize(this.quality)
    this.dropDirty = true
    this.lev.relayout()
  }

  private readonly onScroll = () => { this.dropDirty = true }

  private flag(name: Flag, on: boolean): void {
    const html = document.documentElement
    const key = `rqfx${name[0]!.toUpperCase()}${name.slice(1)}`
    if (on) html.dataset[key] = ""
    else delete html.dataset[key]
  }

  private later(ms: number, fn: () => void): number {
    const id = window.setTimeout(() => { this.timers.delete(id); fn() }, ms)
    this.timers.add(id)
    return id
  }

  /* ---------------------------------------------------------------- the score */

  onPhase(phase: RequiemPhase, bar: number, gear: Gear): void {
    this.listening = true
    if (phase === "idle") { this.release(); return }
    this.arm()
    const html = document.documentElement
    html.dataset.rqfxGear = gear
    if (this.animeEncore && (this.roared || phase === "rain") && bar < OVERDRIVE_BAR && RANK[phase] < 6) {
      // A seek from 16 back to 12 stays in "rain", so reset before the phase guard.
      this.idol.clear()
      this.fire.clear()
      this.roared = false
      this.lightningAt = -Infinity
      this.plate.vignette(0)
    }
    if (this.stopSoloNote && (phase !== "rain" || bar < 12 || bar >= OVERDRIVE_BAR)) this.micOff()
    if (phase === this.phase) return
    const from = this.phase
    this.phase = phase
    html.dataset.rqfxPhase = phase
    const r = RANK[phase]
    const now = performance.now() / 1000
    const w = this.storm!

    // Any act but the verdict ends a finale at once.
    if (this.fin && phase !== "verdict") this.fin = null
    // Going back (a jump to an earlier act): wipe the heavier acts first.
    if (r < RANK[from] && RANK[from] >= 3) {
      w.clear()
      this.press.restore()
      this.lev.restore()
      this.fog = 0
    }
    this.setFury(0)
    this.lastBar = -99
    this.setClimb(CLIMB_AT[phase] ?? 0)
    if (phase === "return") this.crack = this.suck = 0

    const v = this.meta.id
    const idol = this.idolStage(r)
    this.dropDirty = true
    this.breatheOn = r >= 2
    this.slipOn = r >= 3 && r <= 5 && !idol
    this.flag("glow", v === "dies-irae" && r >= 3 && r <= 6 && !this.animeEncore)
    this.flag("dark", r === 6 || r === 7)
    this.plate.vignette(r >= 5 ? 1 : r >= 3 ? 0.82 : r === 2 ? 0.4 : 0.18)

    // The choir lets gravity go and the storm keeps it gone; the freeze stops every word where it
    // hangs; the return brings them down to their lines (the verdict takes them back under the
    // boom); any earlier act has them home. Before the press reads the sheet, so it reads the words.
    // Don't wrap text or start a second physics owner inside suspended pieces.
    if (this.fire.rupture && r >= 6) this.press.calm()
    else if ((r === 4 || r === 5) && !idol) {
      if (this.lev.level === 1) this.press.calm()
      this.lev.lift(w.beatSec)
      if (r === 5) this.lev.storm(1)
    } else if (r === 6) { this.press.calm(); this.lev.lift(w.beatSec, true); this.lev.hold() }
    else if (r === 7) {
      // Still afloat, and now the drop's pull has them: they lean and go toward it.
      this.press.calm()
      this.lev.lift(w.beatSec, true)
      this.lev.hold()
      const [cx, cy] = this.dropPoint()
      this.lev.tug(cx, cy, w.beatSec * 4 * 1000 * 0.97)
    } else if (r < 4 || idol) this.lev.restore()

    if (r >= 3 && r <= 5) this.press.possess()
    this.sing(phase, bar)
    // Bars 18 to 20: the stinger's voice is fetched now, and never before.
    if (r >= 6 && !this.animeEncore) { this.neato.prefetch(); prefetchHemoKawaii() }
    // Run #2: the idol's stage through bar 17; at the freeze the cheer dies (the page turns dark, the
    // mic goes off, everything hangs and goes crimson); the return swallows it; the verdict clears it.
    if (this.animeEncore) {
      if (r < 6 && RANK[from] >= 6) {
        this.idol.clear()
        this.fire.clear()
        this.roared = false
        this.lightningAt = -Infinity
      }
      if (r >= 1 && r <= 5) { this.idol.attach(); this.fire.attach(); this.dance.attach(this.opts.root) }
      this.setEncoreDark(r >= 6)
      if (r >= 6) { this.micOff(); this.dance.cancel() }
      // ...and the eclipse snuffs the moon's fire dead where it hangs.
      if (r === 6) {
        this.idol.darken()
        this.quake?.cancel()
        this.fire.rupture?.freeze()
      }
      if (r === 7 && this.fire.rupture?.flying) playReturnStinger(w.beatSec * 4)
      // The eclipse snaps over the supermoon: the power-down, the crack and the sub-thump.
      if (r === 6 && RANK[from] < 6) playEclipseStinger()
      if (r === 7) { const [sx, sy] = this.dropPoint(); this.idol.suck(sx, sy, w.beatSec * 4 * 0.92) }
      // The physical shatter has already rewound. Land on the bell itself,
      // rather than starting another eight seconds of the GPU shatter.
      if (r === 8 && this.fire.rupture?.flying) {
        this.listening = false
        this.teardown()
        this.landPage()
        return
      }
      if (r === 8) { this.idol.clear(); this.fire.clear() }
    }

    switch (phase) {
      case "doubletime": {
        // The idol's 2x: a pink halo and a flash; the stage's own burst comes with the beat.
        if (idol) { w.setMode("calm", now); this.impact(1.1); this.barEnv = 1; break }
        // The first millisecond of the 2x: a double wavefront rips out of the drop with a crimson
        // flash, the camera kicks, embers spray out of it and the ink field erupts.
        w.setMode("drive", now)
        this.impact(1.3)
        const [cx, cy] = this.dropPoint()
        this.ring(cx, cy, now + 0.17, 0.95)
        this.flash(1, false, cx, cy)
        this.barEnv = 1
        this.inkBurst(5, 1.8)
        this.press.glitch(6, performance.now())
        this.shudder(2.8, 230)
        w.embers(now, 42, cx, cy)
        break
      }
      case "choir": w.setMode(idol ? "calm" : "choir", now); this.impact(0.7); break
      case "rain":
        w.setMode(idol ? "calm" : "rain", now)
        if (idol) { this.dance.cancel(); this.plate.vignette(0) }
        else this.impact(.95)
        break
      case "freeze":
        // One flash, then dark: the storm's clock all but stops, and every needle is the droplet it was.
        w.setMode("frozen", now)
        if (this.fire.rupture) w.timeScale = 0
        this.kick = this.snare = this.slipPos = this.slipVel = this.barEnv = 0
        this.fog = Math.max(this.fog, 0.9)
        this.flash(0.9, true, window.innerWidth * 0.56, -60)
        break
      case "return":
        w.setMode("home", now)
        this.fog = Math.max(this.fog, 0.9)
        break
      case "verdict": this.flag("dark", false); this.verdict(); break
      default: w.setMode("calm", now)
    }
  }

  onBeat(ev: BeatEvent): void {
    if (!this.listening) return
    if (ev.phase !== this.phase) this.onPhase(ev.phase, ev.bar, ev.gear)
    if (!this.armed) return
    this.skyBar = ev.bar + ev.step16 / 16
    this.skyBarAt = performance.now()
    const r = RANK[this.phase]
    if (r >= 6) return
    const L = this.look
    if (this.idolStage(r) && ev.bar >= 12 && ev.bar < OVERDRIVE_BAR) return this.idolBeat(ev)
    if (ev.kick > 0) {
      this.kick = Math.max(this.kick, ev.kick)
      if (r >= 3 && ev.kick > 0.3) this.strikePlate(1, ev.kick)
    }
    if (ev.snare > 0) {
      this.snare = Math.max(this.snare, ev.snare)
      if (r >= 3 && ev.snare > 0.3) this.strikePlate(-1, ev.snare)
    }
    if (ev.sub > 0) this.sub = Math.max(this.sub, ev.sub)
    if (ev.choir > 0) this.choir = Math.max(this.choir, ev.choir)
    if (this.idolStage(r)) { this.idolBeat(ev); return }
    if (r < 3) return
    const perf = performance.now()
    const now = perf / 1000
    const w = this.storm
    // The storm's bar decides its fury, and every bar of the song climbs.
    this.setFury(this.phase === "rain" ? (ev.bar >= APOCALYPSE_BAR ? 2 : ev.bar >= OVERDRIVE_BAR ? 1 : 0) : 0)
    const fury = this.fury
    this.setClimb(Math.max(CLIMB_AT[this.phase] ?? 0, climbAt(ev.bar)))
    const climb = this.climb
    if (this.phase === "rain") this.lev.storm(1 + fury)
    // Words stay 100% grounded through Double-Time; gravity releases slowly top-to-bottom at Bar 8 Choir.

    // Beat 1 of every bar: the lockup flares, stamps flip, the ink field erupts.
    if (ev.bar !== this.lastBar) {
      const first = this.lastBar === -99
      this.lastBar = ev.bar
      this.barEnv = 1
      this.sing(this.phase, ev.bar)
      this.flag("inv", true)
      if (this.invTimer) { clearTimeout(this.invTimer); this.timers.delete(this.invTimer) }
      this.invTimer = this.later(130, () => { this.invTimer = 0; this.flag("inv", false) })
      if (this.animeEncore) this.goldFlash(fury > 0 ? 190 : 140)
      if (!first) this.inkBurst(2, 0.92)
      // Overdrive and on: a wavefront off the drop on every bar.
      if (fury > 0 && !first) {
        const [cx, cy] = this.dropPoint()
        this.ring(cx, cy, now, 0.75 + 0.3 * fury)
      }
    }

    // Double-time and on: the press pounds and the ink surges.
    if (ev.kick > 0.35 && perf - this.inkAt > L.inkGapMs / (1 + 0.5 * fury)) {
      this.inkAt = perf
      const [cx, cy] = this.dropPoint()
      // Stirred, not stained: under 0.95 the ink water swirls without opening a bloom.
      pulseInkField(cx + (Math.random() - 0.5) * 220, cy + (Math.random() - 0.5) * 80, 0.55 + ev.kick * 0.38)
    }
    if (ev.snare > 0.3) w?.whip(ev.snare)
    // Lightning on the big hits: now and then in the first bars of the storm, on most of them once it turns.
    if (this.phase === "rain" && (ev.snare > 0.6 || ev.bell > 0.5)) {
      const gap = fury === 2 ? 340 : fury === 1 ? 620 : 1500
      const odds = fury === 2 ? 0.85 : fury === 1 ? 0.7 : 0.55
      if (perf - this.boltAt > gap && Math.random() < odds) {
        this.boltAt = perf
        // Lightning, forking harder as the storm turns, and the darkroom's flash from where it
        // struck; the ink field under the sheet flashes with it, down the bolt's stem.
        const bx = window.innerWidth * (0.12 + Math.random() * 0.76)
        this.flash(0.48 + 0.2 * fury, true, bx, -80)
        w?.strike(bx, now, fury)
        if (fury > 0) {
          const vh = window.innerHeight
          pulseInkField(bx, vh * 0.3, 0.7 + 0.1 * fury)
          pulseInkField(bx + (Math.random() - 0.5) * 160, vh * 0.62, 0.62 + 0.1 * fury)
        }
        // The blast off the stem throws the floating words aside.
        this.lev.bolt(bx, 0.7 + 0.25 * fury)
      }
    }
    // Every kick of the 2x and the storm: a wavefront off the drop and the halo throbs; and the
    // drop throws embers up the viewport.
    const driving = this.phase === "doubletime" || this.phase === "rain" || this.phase === "choir"
    if (driving && ev.kick > 0.45 && perf - this.ringKickAt > 160) {
      this.ringKickAt = perf
      const [cx, cy] = this.dropPoint()
      const amp = (this.phase === "choir" ? 0.3 : 0.42) + 0.5 * climb * ev.kick
      this.ring(cx, cy, now, amp)
      // The 2x strikes twice: a second, tighter front on the first one's heels.
      if (this.phase === "doubletime") this.ring(cx, cy, now + 0.075, amp * 0.72)
      w?.embers(now, Math.round((this.phase === "doubletime" ? 2 : 1) * (6 + 20 * climb) * ev.kick), cx, cy)
      // The wavefront is a real one: a shockwave out of the drop through every floating word.
      this.lev.shock(cx, cy, (this.phase === "doubletime" ? 0.12 : this.phase === "choir" ? 0.3 : 0.5 + 0.2 * fury) * ev.kick)
    }
    // The snares of the 2x and the storm's turn: the page takes the hit.
    if ((this.phase === "doubletime" || fury >= 1) && ev.snare > 0.5 && perf - this.snareQuakeAt > 140 && perf - this.quakeAt > 120) {
      this.snareQuakeAt = perf
      this.shudder(0.8 + 1.5 * climb * ev.snare, 115)
    }
    // Overdrive and the apocalypse: the page itself shudders on the kick.
    if (fury >= 1 && ev.kick > 0.5 && perf - this.quakeAt > 180) {
      this.quakeAt = perf
      this.shudder(fury === 2 ? 2.7 : 1.3, fury === 2 ? 165 : 130)
    }
    // The intense bars (the 2x, and the storm from overdrive on): heavy hits glitch a few runs of
    // characters for a tenth of a second, and a massive one redacts a real word.
    const hot = this.phase === "doubletime" || (this.phase === "rain" && fury >= 1)
    if (hot && (ev.kick >= 0.7 || ev.snare >= 0.6) && perf - this.glitchAt > 90) {
      this.glitchAt = perf
      this.press.glitch(1 + fury + (ev.kick >= 0.9 || ev.snare >= 0.9 ? 1 : 0) + Math.floor(Math.random() * 2), perf)
    }
    // Bars 8 to 17: now and then a word is stamped over with a line of the liturgy, more as the storm turns.
    if ((this.phase === "choir" || this.phase === "rain") && (ev.kick >= 0.7 || ev.snare >= 0.6 || ev.bell > 0.5) && perf - this.stampAt > (this.phase === "choir" ? 1100 : 700 - 180 * fury)) {
      this.stampAt = perf
      this.press.stamp(1 + (fury >= 1 ? 1 : 0) + (fury === 2 && Math.random() < 0.5 ? 1 : 0), perf)
    }
    const massive = ev.kick >= 0.9 || ev.bell >= 0.5 || ev.snare >= 0.9
    const redactGap = this.phase !== "rain" ? 2600 : fury === 2 ? 420 : fury === 1 ? 900 : 1700
    if (massive && perf - this.redactAt > redactGap) {
      this.redactAt = perf
      this.redact(fury === 2 ? 2 : 1, now)
    }
    if (ev.kick > 0.35 && this.meta.id === "dies-irae") {
      this.flag("inv", true)
      if (this.invTimer) { clearTimeout(this.invTimer); this.timers.delete(this.invTimer) }
      this.invTimer = this.later(120, () => { this.invTimer = 0; this.flag("inv", false) })
    }
    const cut = Math.max(L.snareCut, fury === 2 ? 0.4 : 0)
    if (ev.snare > 0.35 && cut > 0) this.cut = Math.max(this.cut, cut * ev.snare)
    if (w && ev.kick > 0.35) {
      w.shake(ev.kick)
      if (r === 4 && L.mote.burst > 0) w.sparks(now, Math.round(L.mote.burst * ev.kick))
    }
  }

  /**
   * The act's words: the chart's liturgy (grooveRack.ts, louder every act) and, from the choir to
   * the return, the tabs' chant (`BLOOD` · `FOR` · `THE` · `BLOOD` · `GOD`), through the ledger.
   */
  private sing(phase: RequiemPhase, bar: number): void {
    // Changing the chant reflows the tab strip. Hold its copy with the pose.
    if (this.fire.rupture?.flying && phase !== "verdict") return
    const rite: Rite | null =
      phase === "lockin" ? "lockin"
      : phase === "doubletime" ? "awake"
      : phase === "choir" ? "choir"
      : phase === "rain" ? (bar >= APOCALYPSE_BAR ? "apocalypse" : bar >= OVERDRIVE_BAR ? "overdrive" : "storm")
      : phase === "freeze" || phase === "return" ? "hush"
      : null
    const solo = this.animeEncore && rite === "storm" && bar >= 12
    chantRack(solo ? "choir" : rite, this.meta.bpm, this.animeEncore ? "idol" : "requiem")
    const r = RANK[phase]
    if (r >= 4 && r <= 7) this.press.chant(this.animeEncore ? (r >= 6 ? wakeTabs : animeTabs(bar)) : tabLitany)
  }

  /** The storm's draft on the floating words (px/s): mostly its gusts, a little of its lean. */
  private draft(): number {
    const w = this.storm
    if (!w || this.phase !== "rain") return 0
    const lean = this.look.rain.slant + WIND_AT[this.fury]
    return (w.wind - lean) * 170 + lean * 32
  }

  /* ---------------------------------------------------------------- moments */

  /** Read the drop (page px): the bulb's centre and radius and how far its tip stands above. */
  private measureDrop(): void {
    this.dropDirty = false
    const d = this.drop
    // Never teleport the drop/wipe origin to screen center mid-finale when Hemo-chan swaps the lockup!
    if (this.fin && d[2]! > 1) return
    // Run #2 stands on Hemo-chan, not on the mark: the drop is her body's centre. Through the idol
    // sky (bars -3..17) there is no mark to show through, so no hole and no crimson halo (tip 0 tells
    // the shader); from bar 18 a small dark drop sits in her middle for the vortex to swallow into.
    if (this.animeEncore) {
      const slot = this.opts.root.querySelector(".hm-char-slot")?.getBoundingClientRect()
      if (slot && slot.width > 0 && slot.bottom > -200 && slot.top < window.innerHeight + 200) {
        const rad = Math.min(22, slot.width * 0.18)
        d[0] = slot.left + slot.width * 0.5 + window.scrollX
        d[1] = slot.top + slot.height * 0.56 + window.scrollY
        if (this.idolSky()) { d[2] = 0.01; d[3] = 0 }
        else { d[2] = rad; d[3] = rad * 1.25 }
        this.storm?.aim(d[0]!, d[1]!)
        return
      }
    }
    const dropEl = this.opts.root.querySelector(".bs-lockup-drop")
    let q = dropEl?.getBoundingClientRect()
    if (!q || q.width <= 0) {
      q = this.opts.root.querySelector(".hm-char-slot")?.getBoundingClientRect()
    }
    if (q && q.width > 0 && q.bottom > -200 && q.top < window.innerHeight + 200) {
      // The drop swells on the kick about a point 70% down it: read it at rest.
      const s = this.plate.dropScale
      const pivot = q.top + (q.height * 0.7)
      const h = q.height / s
      const top = pivot - 0.7 * h
      const rad = (q.width / s) * 0.5
      d[0] = q.left + q.width / 2 + window.scrollX
      d[1] = top + h - rad + window.scrollY
      d[2] = rad
      d[3] = Math.max(1, h - rad - 1.4)
    } else {
      d[0] = window.innerWidth / 2 + window.scrollX
      d[1] = window.innerHeight * 0.38 + window.scrollY
      d[2] = 0.01
      d[3] = this.idolSky() ? 0 : 1
    }
    this.storm?.aim(d[0]!, d[1]!)
  }

  /** The drop's centre of light, in client px. */
  private dropPoint(): [number, number] {
    if (this.dropDirty) this.measureDrop()
    return [this.drop[0]! - window.scrollX, this.drop[1]! - window.scrollY]
  }

  impact(strength = 1, at?: [number, number]): void {
    this.arm()
    const [cx, cy] = at ?? this.dropPoint()
    const now = performance.now() / 1000
    // The front, and an echo a breath behind it.
    this.ring(cx, cy, now, Math.min(1.3, strength))
    if (strength >= 0.8) this.ring(cx, cy, now + 0.09, Math.min(1.3, strength) * 0.62)
    this.flash(0.55 * Math.min(1.4, strength), false, cx, cy)
    // Stirred, not stained: the eruptions are inkBurst's to call.
    pulseInkField(cx, cy, 0.6 + 0.3 * Math.min(1, strength))
    this.kick = 1
    this.strikePlate(1, 1)
  }

  /** A wavefront from a client point. */
  private ring(cx: number, cy: number, at: number, strength: number): void {
    const o = (this.ringAt++ % RINGS) * 4
    const R = this.rings
    R[o] = cx + window.scrollX; R[o + 1] = cy + window.scrollY; R[o + 2] = at; R[o + 3] = strength
  }

  /** Light: `pop` is the darkroom's double pop from behind the weather, else one flash that dies away. */
  private flash(amp: number, pop: boolean, cx: number, cy: number): void {
    this.flashAmp = amp
    this.flashAt = performance.now()
    this.flashPop = pop
    this.flashX = cx
    this.flashY = cy
  }

  private flashNow(perf: number): number {
    const age = (perf - this.flashAt) / 1000
    if (age < 0 || this.flashAmp <= 0) return 0
    if (!this.flashPop) return this.flashAmp * Math.exp(-age / 0.11)
    // On, nearly off, on again, and gone inside a quarter of a second.
    const f = age < 0.045 ? 1 : age < 0.075 ? 0.16 : age < 0.105 ? 0.8 : 0.8 * Math.exp(-(age - 0.105) / 0.07)
    return this.flashAmp * f
  }

  /** The plate struck off register: snapped out by `amt`, then the spring brings it home. */
  private strikePlate(sign: number, amt: number): void {
    const off = sign * this.look.slip * Math.min(1, amt) * (1 + 0.25 * this.fury) * (1 + 1.1 * this.climb)
    if (Math.abs(off) >= Math.abs(this.slipPos)) { this.slipPos = off; this.slipVel = 0 }
  }

  /** Splashes in the ink field at the drop and around it. */
  /** The encore's downbeat: the press flashes from hot pink to gold and back. */
  private goldFlash(ms: number): void {
    const html = document.documentElement
    html.dataset.rqfxGold = ""
    if (this.goldTimer) { clearTimeout(this.goldTimer); this.timers.delete(this.goldTimer) }
    this.goldTimer = this.later(ms, () => { this.goldTimer = 0; delete html.dataset.rqfxGold })
  }

  private inkBurst(n: number, strength: number): void {
    const [cx, cy] = this.dropPoint()
    pulseInkField(cx, cy, strength)
    for (let k = 1; k < n; k++) {
      const a = Math.random() * Math.PI * 2
      const d = 90 + Math.random() * 260
      pulseInkField(cx + Math.cos(a) * d, cy + Math.sin(a) * d * 0.45, strength * (0.6 + Math.random() * 0.3))
    }
  }

  /** A camera shake: the sheet only, as a composited translate (no layout, no scroll). */
  private shudder(px: number, ms: number): void {
    this.quake?.cancel()
    const anim = shakeEl(this.opts.root, px, ms)
    this.quake = anim
    anim.onfinish = () => { if (this.quake === anim) this.quake = null }
  }

  private setClimb(c: number): void {
    this.climb = c
    if (this.storm) this.storm.climb = c
  }

  /**
   * Bar 19: `n` droplets have just landed in the drop (client px). The drop throbs and flares
   * white, a suction ring closes on it, the cracks jump further out, the ink field under the
   * sheet answers, and a wave that lands hard slams the page.
   */
  private gulp(cx: number, cy: number, n: number): void {
    const perf = performance.now(), now = perf / 1000
    const s = Math.min(1, 0.3 + n / 70)
    this.suck = Math.max(this.suck, s)
    if (s > 0.45 || now - this.suckAt > SUCK_RING_S) this.suckAt = now
    this.kick = Math.max(this.kick, 0.55 + 0.45 * s)
    this.crack = Math.min(1, this.crack + 0.06 + 0.22 * s)
    pulseInkField(cx, cy, Math.min(0.92, 0.5 + n * 0.02))
    if (s > 0.5 && perf - this.slamAt > 220) {
      this.slamAt = perf
      this.shudder(1 + 2.2 * s, 140)
      this.flash(0.25 + 0.4 * s, false, cx, cy)
    }
  }

  private setFury(f: Fury): void {
    if (f === this.fury) return
    this.fury = f
    if (this.storm) this.storm.fury = f
    const html = document.documentElement
    if (f > 0) html.dataset.rqfxFury = String(f)
    else delete html.dataset.rqfxFury
  }

  /** `n` real words on screen under raw crimson ink for a few frames (never their text). */
  private redact(n: number, now: number): void {
    const w = this.storm
    if (!w) return
    for (let k = 0; k < n; k++) {
      const q = this.press.pickWord()
      if (q) w.redact(q.left, q.top, q.width, q.height, now + k * 0.05)
    }
  }

  /** Bar 20: the boom, and the selected finale takes the viewport. It releases the stage when the page is whole. */
  private verdict(): void {
    const w = this.storm
    if (!w) return
    w.settle()
    // The finale gives back the true page: every number is home and the act's page rules let go
    // under the boom, before anything else happens.
    this.press.restore()
    this.lev.restore()
    chantRack(null)
    for (const f of PAGE_FLAGS) this.flag(f, false)
    this.slipOn = this.breatheOn = false
    this.plate.calm()
    this.kick = this.snare = this.slipPos = this.slipVel = this.barEnv = 0
    const beat = w.beatSec
    this.fin = {
      kind: this.finaleKind,
      at: performance.now() / 1000,
      beat,
      total: this.finaleKind === "shatter" ? Math.min(8.8, Math.max(8.4, 14 * beat + 1.4)) : Math.min(8, Math.max(6.6, 10 * beat + 2.8)),
      wave: 0,
      rung: false,
      slammed: false,
      tolled: false,
    }
    this.dropDirty = true
    this.suck = 0
    this.seedDust()
    this.thump(1)
    this.shudder(4.6, 280)
  }

  /** The shatter's dust and sparks: each born on a seam of the glass, from the point of impact out. */
  private seedDust(): void {
    const D = this.dust
    const far = Math.hypot(window.innerWidth, window.innerHeight)
    for (let i = 0; i < DUST + SPARKS; i++) {
      const o = i * 4
      // Thick by the drop, thinning out to the edge of the sheet (log-uniform in radius).
      D[o] = 34 * Math.pow(far / 34, Math.pow(Math.random(), 1.25))
      D[o + 1] = Math.random() * TAU
      D[o + 2] = 0.35 + Math.random() * 0.9
      D[o + 3] = Math.random()
    }
  }

  /**
   * Bar 20's shatter, in the gaps between the pieces: obsidian dust hanging dead still in the slow
   * hold and molten sparks drifting, thrown out with the glass and drawn back into the seams as
   * the film runs backwards; each is gone as its seam knits or the ink-mask wipe passes it.
   * Client px, into `marks` from `n`; returns the new count.
   */
  private packDust(n: number, t: number, grow: number, back: number, seal: number, wipe: number, dx: number, dy: number, reach: number): number {
    const out = this.marks, D = this.dust
    if (t < 0.04) return n
    const put = (ax: number, ay: number, bx: number, by: number, w: number, kind: number, tone: number, seed: number) => {
      const o = n++ * MARK_FLOATS
      out[o] = ax; out[o + 1] = ay; out[o + 2] = bx; out[o + 3] = by
      out[o + 4] = w; out[o + 5] = kind; out[o + 6] = tone; out[o + 7] = seed
    }
    const vw = window.innerWidth, vh = window.innerHeight
    // The wipe's shoreline (requiemGpu.ts, inkWipe): nothing is left inside it.
    const ws = wipe * wipe * (3 - 2 * wipe)
    const shore = wipe > 0 ? -70 + (reach * 1.45 + 290) * ws - 60 : -1
    // How fast the glass is moving: the burst out, the hold, and the rush home.
    const burst = Math.exp(-t / 0.22)
    for (let i = 0; i < DUST + SPARKS && n < MAX_MARKS; i++) {
      const o = i * 4
      const r0 = D[o]!, a = D[o + 1]!, thr = D[o + 2]!, h = D[o + 3]!
      // Swallowed by the knit, from the edge of the sheet in, each at its own moment.
      const knit = seal * 1.3 - 0.85 * (1 - Math.min(r0 / reach, 1))
      if (knit > 0.12 + 0.2 * h) continue
      const spark = i >= DUST
      // Thrown out with the pieces (further the further out, as the slabs are), a slow swirl in the hold.
      const throwPx = grow * thr * (18 + 0.16 * r0) * (spark ? 1.5 : 1)
      const swirl = grow * (spark ? 0.05 : 0.018) * Math.sin(t * (0.5 + h) + h * 40)
      const r = r0 + throwPx
      const th = a + swirl
      const x = dx + Math.cos(th) * r, y = dy + Math.sin(th) * r
      if (x < -20 || y < -20 || x > vw + 20 || y > vh + 20 || r < shore) continue
      if (!spark) {
        // Dust: a grain of glass, most of it wine-dark crimson, a few bone where the light reaches.
        put(x, y, x, y, 0.9 + 1.3 * h * h, MARK_DOT, h > 0.93 ? 1 : 0, h)
        continue
      }
      // A molten spark: a streak along its flight, long in the burst and on the rush home (where
      // it points back at the seam it is going into).
      const rush = back > 0.02 && back < 0.98 ? 1 : 0
      const sp = 260 * burst + 26 + 520 * rush * Math.sin(Math.PI * back)
      const len = Math.max(2.5, Math.min(52, sp * 0.06))
      const dir = rush ? -1 : 1
      const ux = Math.cos(th) * dir, uy = Math.sin(th) * dir
      const heat = Math.min(1, 0.35 + 0.65 * Math.exp(-r0 / 340) + 0.4 * burst + 0.3 * rush) * (0.75 + 0.25 * h)
      put(x - ux * len, y - uy * len, x, y, 1.1 + 0.9 * h, MARK_EMBER, heat, h)
    }
    return n
  }

  /** A bell or a slam: the ink field under the sheet answers and the sheet shakes. */
  private thump(strength: number): void {
    const [cx, cy] = this.dropPoint()
    pulseInkField(cx, cy, 0.8 + strength)
    this.shudder(1.4 * strength, 150)
  }

  /* ---------------------------------------------------------------- the loop */

  private readonly frame = (ms: number) => {
    this.raf = requestAnimationFrame(this.frame)
    const dt = Math.min(0.05, Math.max(0, (ms - this.last) / 1000))
    this.last = ms
    const L = this.look
    const frozen = RANK[this.phase] >= 6
    this.kick *= Math.exp(-dt / (frozen ? 0.05 : L.slipTau * 1.4))
    this.snare *= Math.exp(-dt / 0.11)
    this.sub *= Math.exp(-dt / 0.4)
    this.choir *= Math.exp(-dt / 0.7)
    this.barEnv *= Math.exp(-dt / 0.3)
    this.cut *= Math.exp(-dt / 0.05)
    this.suck *= Math.exp(-dt / 0.17)
    // The plate's spring: tight and a touch under-damped, so it rings once past home.
    const w0 = 1.8 / L.slipTau, z = 0.42
    for (let k = 0; k < 2; k++) {
      const h = dt / 2
      this.slipVel += (-w0 * w0 * this.slipPos - 2 * z * w0 * this.slipVel) * h
      this.slipPos += this.slipVel * h
    }
    if (Math.abs(this.slipPos) < 0.01 && Math.abs(this.slipVel) < 0.5) this.slipPos = this.slipVel = 0
    const m = this.opts.meters?.()
    this.energy += ((m ? m.energy : 0) - this.energy) * (1 - Math.exp(-dt / 0.08))
    let sx = this.slipPos
    if (L.slipStep) sx = Math.round(sx)
    if (frozen) sx = 0
    this.press.tick(ms)
    this.driveSky(ms, dt)
    this.lev.step(dt, this.draft())
    // A finale holds every page var still: the page under it is the page as it was found.
    if (!this.fin) this.writePage(sx)
    if (!(this.fire.rupture && this.phase === "freeze")) this.storm?.frame(ms / 1000, dt, ms)
    if (!this.spotlight) this.idol.frame(dt, ms)
    this.print(ms, dt)
    const fin = this.fin
    if (fin && ms / 1000 - fin.at >= fin.total) {
      // The wipe has given the whole page back: nothing is left to print or to fade.
      this.fin = null
      this.gain = 0
      // Instant whiplash the exact moment the wipe opens onto Hemo-chan's Midnight Berry page!
      // The encore lands on the serious page instead: no voice, no stamp, a calm silence.
      if (this.animeEncore) leaveHemoKawaiiMode()
      else this.neato.fire(this.opts.root)
      this.release()
    }
  }

  /** The page's moving parts for this frame: composited writes onto a few elements, and only when they change. */
  private writePage(sx: number): void {
    const L = this.look
    this.plate.slip(this.slipOn, sx * 0.6, -Math.abs(sx) * L.slipY * 0.6)
    this.plate.breathe(this.breatheOn, 1 + 0.06 * this.kick)
  }

  /** Fill the press's block and marks for this frame, and print it. */
  private print(ms: number, dt: number): void {
    const gpu = this.gpu, w = this.storm
    if (!gpu || !w) return
    // The pink screen-print pass would clip the values in the firelight.
    const skyOwnsStage = (this.spotlight || this.roared) && this.idolStage() && !this.fin && !this.outTimer
    const visibility = skyOwnsStage ? "hidden" : ""
    if (gpu.canvas.style.visibility !== visibility) gpu.canvas.style.visibility = visibility
    if (dt > 0 && dt < 0.1) this.frameEma += (dt - this.frameEma) * 0.06
    if (skyOwnsStage) return
    // A machine that cannot hold the frame gets a smaller backing store, in steps, and keeps it.
    if (dt > 0 && dt < 0.1) {
      this.slowFrames = dt > 0.024 ? this.slowFrames + 1 : Math.max(0, this.slowFrames - 2)
      if (this.slowFrames > 50 && this.quality > 0.5) {
        this.quality -= 0.25
        this.slowFrames = 0
        gpu.resize(this.quality)
      }
    }
    if (this.dropDirty) this.measureDrop()
    const now = ms / 1000
    const sx = window.scrollX, sy = window.scrollY
    const vw = window.innerWidth, vh = window.innerHeight
    const ub = this.ub
    const r = RANK[this.phase]

    this.clock += dt * w.timeScale
    const fogGoal = this.fin || this.outTimer || this.idolStage(r) ? 0 : r === 4 ? 0.34 : r === 5 ? FOG_AT[this.fury] : r === 6 || r === 7 ? this.fog : 0
    this.fog += (fogGoal - this.fog) * (1 - Math.exp(-dt / 1.3))
    if (this.outTimer) {
      this.gain = Math.max(0, this.gain - dt / 0.7)
    } else {
      // Ease the GPU ink layer in gently during lead-in & lock-in so nothing pops on frame 1.
      const gainGoal = this.fin || r >= 3 ? 1 : r === 2 ? 0.85 : r === 1 ? Math.min(0.42, this.energy * 1.15) : 0
      const tau = this.fin ? 0.08 : r >= 3 ? 0.35 : r === 2 ? 1.5 : 2.2
      this.gain += (gainGoal - this.gain) * (1 - Math.exp(-dt / tau))
    }

    ub[U.res] = gpu.canvas.width
    ub[U.res + 1] = gpu.canvas.height
    ub[U.res + 2] = gpu.scale
    ub[U.res + 3] = 1
    ub[U.clock] = this.clock
    ub[U.clock + 1] = now % 1024
    ub[U.clock + 2] = sx
    ub[U.clock + 3] = sy
    const dx = this.drop[0]! - sx, dy = this.drop[1]! - sy
    ub[U.drop] = dx
    ub[U.drop + 1] = dy
    // The encore's drop opens out of nothing at the dark turn instead of popping in.
    this.dropR = this.animeEncore && !this.fin ? this.dropR + (this.drop[2]! - this.dropR) * (1 - Math.exp(-dt / 0.18)) : this.drop[2]!
    ub[U.drop + 2] = this.dropR
    ub[U.drop + 3] = this.drop[3]!
    ub[U.beat] = this.kick
    ub[U.beat + 1] = this.snare
    ub[U.beat + 2] = this.sub
    ub[U.beat + 3] = this.energy
    ub[U.storm] = this.fog
    ub[U.storm + 1] = this.fury
    ub[U.storm + 2] = w.wind
    ub[U.storm + 3] = this.fin ? 0 : this.suck
    ub[U.light] = this.flashNow(ms)
    ub[U.light + 1] = this.flashX
    ub[U.light + 2] = this.flashY
    const suckAge = now - this.suckAt
    ub[U.light + 3] = !this.fin && suckAge >= 0 && suckAge < SUCK_RING_S ? 8 + SUCK_RING_R * (1 - suckAge / SUCK_RING_S) ** 1.7 : 0
    const ret = w.returnK(now)
    ub[U.phase] = w.bullet
    ub[U.phase + 1] = ret
    ub[U.phase + 2] = this.cut
    ub[U.phase + 3] = this.gain
    ub[U.fin2 + 2] = Math.max(Math.hypot(dx, dy), Math.hypot(vw - dx, dy), Math.hypot(dx, vh - dy), Math.hypot(vw - dx, vh - dy))
    ub[U.fx2] = 1
    ub[U.fx2 + 1] = 0
    ub[U.fx2 + 2] = 0
    ub[U.fx2 + 3] = this.fin ? 1 : this.climb

    // The four freshest wavefronts.
    const reach = Math.hypot(vw, vh) * 0.75
    let n = 0
    for (let k = 0; k < RINGS && n < MAX_RINGS; k++) {
      const o = ((this.ringAt - 1 - k + RINGS * 2) % RINGS) * 4
      const p = (now - this.rings[o + 2]!) / RING_LIFE
      const strength = this.rings[o + 3]!
      if (p < 0 || p >= 1 || strength <= 0) continue
      const q = U.rings + n++ * 4
      ub[q] = this.rings[o]! - sx
      ub[q + 1] = this.rings[o + 1]! - sy
      ub[q + 2] = 10 + reach * strength * (1 - (1 - p) ** 3)
      ub[q + 3] = Math.min(1, strength) * (1 - p) ** 1.3
    }
    for (; n < MAX_RINGS; n++) ub[U.rings + n * 4 + 3] = 0

    const fin = this.fin
    let scene: GpuScene = "storm"
    let marks = 0
    if (fin) {
      scene = fin.kind
      const t = Math.max(0, now - fin.at)
      this.finale(fin, t, dt, dx, dy, vw, vh)
      if (fin.kind === "shatter") marks = this.packDust(0, t, ub[U.fin + 1]!, this.finBack, ub[U.fin2 + 3]!, ub[U.fx + 2]!, dx, dy, ub[U.fin2 + 2]!)
    } else {
      marks = w.pack(this.marks, now)
      // Run #2's idol sky prints no ink needles: the cotton-candy sky is the idol stage's alone.
      if (this.idolSky(r)) marks = 0
      // Bar 19: the drop charges with what it swallows, fast at first, bone before the bar is out;
      // and from the middle of the bar the sheet's tension cracks run out of it. Any other act lets
      // the heat go.
      const k = clamp01((ret - 0.15) / 0.85)
      this.heat = r === 7 ? Math.max(this.heat, 1 - (1 - k) * (1 - k)) : this.heat < 0.004 ? 0 : this.heat * Math.exp(-dt / 0.2)
      // The cracks run with the bar and jump with every wave that lands.
      ub[U.fx + 1] = r === 7 ? Math.max(clamp01((ret - 0.38) / 0.6), this.crack) : 0
      ub[U.fx + 2] = 0
      ub[U.fx + 3] = 1
    }
    // Each gulp flares the drop toward white for a moment.
    ub[U.fx] = fin ? this.heat : Math.min(1, this.heat + 0.45 * this.suck * (r === 7 ? 1 : 0))
    this.showHeat()
    // The weather prints behind the type (lighten: ink never dims a glyph); a finale covers the sheet.
    const blend = fin ? "normal" : "lighten"
    if (gpu.canvas.style.mixBlendMode !== blend) gpu.canvas.style.mixBlendMode = blend
    gpu.draw(scene, ub, this.marks, marks)
  }

  /** Bar 20's envelopes at `t` seconds after the boom, into the block. */
  private finale(fin: FinaleRun, t: number, dt: number, dx: number, dy: number, vw: number, vh: number): void {
    const ub = this.ub
    const beat = fin.beat, total = fin.total
    const second = 4 * beat
    // Out of the drop fast, then slower; two slow pulses, on the boom and on the second bell.
    const rise = 1 - Math.exp(-t / ((fin.kind === "shatter" ? 0.5 : 1.1) * beat))
    const pulse = Math.min(1, pulseAt(t, 0.15) + 0.9 * pulseAt(t - second, 0.17))
    if (!fin.rung && t >= second) { fin.rung = true; this.thump(0.6) }
    // Run #2: the return stinger swells in so its lock-shut and its bell land on the frame the
    // page goes back to the dark sheet (the shatter's slam, or the other finales' wipe).
    if (this.animeEncore && !fin.tolled) {
      const landAt = fin.kind === "shatter" ? total - 2.3 : total - WIPE_S - 0.1 + 0.01 * WIPE_S
      if (t >= landAt - 0.45) {
        fin.tolled = true
        playReturnStinger(landAt - t)
      }
    }
    let grow: number
    let fourth = 0
    let coolAt: number, coolFor: number
    if (fin.kind === "shatter") {
      // The plates fracture out fast and hang through the second bell. Then the film runs
      // backwards: every plate comes home down the path it left by, drawn in harder the nearer
      // it gets (it locks, it does not settle), the cracks knit from the edge of the sheet in to
      // the drop, and the drop cools as they close.
      const k = clamp01((t - (total - 4)) / 1.8)
      const home = 0.6 * smooth(k) + 0.4 * k * k * k
      this.finBack = home
      grow = (0.74 * rise + 0.26 * smooth((t - second) / (1.6 * beat))) * (1 - home)
      fourth = smooth((t - (total - 2.3)) / 0.7)
      coolAt = total - 3.3
      coolFor = 1.6
      if (!fin.slammed && t >= total - 2.3) {
        fin.slammed = true
        this.thump(0.65)
        this.shudder(1.6, 160)
        // Transform the page underneath the closing shatter right as it zaps back, so the ink-mask
        // wipe literally reveals Hemo-chan Midnight Berry Mode (Run #1), or, after the anime
        // encore, the dead-serious dark sheet again (Run #2).
        this.landPage()
      }
      // The camera: a slow push through the hold, then in harder while the film runs backwards.
      ub[U.fx2] = 1 + 0.035 * smooth(t / (total - 4)) + 0.2 * smooth((t - (total - 4.2)) / 2.7)
      // The shockwave: one ring out of the drop on the boom, a smaller one on the second bell.
      const reach = Math.hypot(vw, vh)
      const sw = (age: number, amp: number): [number, number] => {
        const k2 = clamp01(age / 0.95)
        return age < 0 || k2 >= 1 ? [0, 0] : [12 + reach * 1.15 * (1 - (1 - k2) ** 3), amp * (1 - k2) ** 1.25]
      }
      const [r2, a2] = sw(t - second, 0.72)
      const [r1, a1] = sw(t, 1)
      ub[U.fx2 + 1] = a2 > 0 ? r2 : r1
      ub[U.fx2 + 2] = a2 > 0 ? a2 : a1
    } else {
      ub[U.fx2 + 1] = ub[U.fx2 + 2] = 0
      // Bloom and caustic go back the way they came.
      const back = smooth((t - (total - 3.4)) / 1.5)
      grow = rise * (1 - back)
      coolAt = total - 3.2
      coolFor = 1.4
      if (fin.kind === "caustic") {
        fin.wave += dt * TAU * 1.05 * (1 + 0.7 * pulse) * (1 - 2.3 * back)
        fourth = fin.wave
      }
    }
    // The drop is bone inside a few frames of the boom (it arrives charged from bar 19 anyway),
    // burns through the hold, and is its own crimson again before the sheet lets go of it.
    this.heat = Math.min(1 - smooth((t - coolAt) / coolFor), this.heat + (1 - this.heat) * (1 - Math.exp(-dt / 0.07)))
    // Under the sheet the room's lights come back up, so the page the wipe uncovers is the page as found.
    if (t > 0.3) this.plate.vignette(0)
    // The open side of the sheet: where the finale has room to run.
    let ox = vw * 0.6 - dx, oy = vh * 0.4 - dy
    const ol = Math.hypot(ox, oy)
    if (ol < 80) { ox = 1; oy = 0.2 }
    const on = Math.hypot(ox, oy)
    ub[U.fin] = t
    ub[U.fin + 1] = grow
    ub[U.fin + 2] = pulse
    // The sheet comes down in a tenth of a second and is never faded out again: the wipe parts it.
    ub[U.fin + 3] = clamp01(t / 0.12)
    ub[U.fin2] = ox / on
    ub[U.fin2 + 1] = oy / on
    ub[U.fin2 + 3] = fourth
    // The tension lines stand ahead of the break for as long as it takes to run out.
    ub[U.fx + 1] = t < 0.3 ? 1 : 0
    const wipeK = clamp01((t - (total - WIPE_S - 0.1)) / WIPE_S)
    if (wipeK > 0.01) this.landPage()
    ub[U.fx + 2] = wipeK
    ub[U.fx + 3] = 0.25 + 0.6 * pulse
  }
  /** The page's own mark takes the drop's heat too, on the curve the press prints it with (requiemGpu.ts, heatCol). */
  private showHeat(): void {
    const h = this.heat
    if (h === this.heatShown || (h > 0 && this.heatShown > 0 && Math.abs(h - this.heatShown) < 0.004)) return
    this.heatShown = h
    const html = document.documentElement
    if (h <= 0) {
      delete html.dataset.rqfxHeat
      this.plate.heat(null)
      return
    }
    const a = smooth(h / 0.5), b = smooth((h - 0.35) / 0.65)
    const [red, ember, bone] = HEAT_RGB
    let rgb = ""
    for (let i = 0; i < 3; i++) rgb += ` ${Math.round(255 * ((red[i]! + (ember[i]! - red[i]!) * a) * (1 - b) + bone[i]! * b))}`
    // The colour goes on the drop alone (a root variable would restyle the whole page every frame).
    this.plate.heat(`rgb(${rgb.trim()})`)
    if (html.dataset.rqfxHeat === undefined) html.dataset.rqfxHeat = ""
  }

  /* ---------------------------------------------------------------- endings */

  release(): void {
    this.listening = false
    if (this.fire.rupture) {
      this.reset()
      this.landPage()
      return
    }
    // A finale always plays out; it releases the stage itself when the page is whole.
    if (!this.armed || this.outTimer || this.fin) return
    this.phase = "idle"
    chantRack(null)
    for (const f of PAGE_FLAGS) this.flag(f, false)
    this.slipOn = false
    this.setFury(0)
    this.micOff()
    this.dance.cancel()
    this.flag("out", true)
    this.storm?.blot()
    this.lev.home(850)
    this.press.heal(900)
    this.outTimer = window.setTimeout(() => { this.outTimer = 0; this.teardown() }, 1000)
  }

  reset(): void {
    this.listening = false
    this.neato.kill()
    hushStingers()
    this.teardown()
  }

  private teardown(): void {
    if (this.outTimer) { clearTimeout(this.outTimer); this.outTimer = 0 }
    for (const id of this.timers) clearTimeout(id)
    this.timers.clear()
    this.invTimer = 0
    this.goldTimer = 0
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = 0
    this.quake?.cancel()
    this.quake = null
    this.fin = null
    this.press.restore()
    this.lev.restore()
    chantRack(null)
    this.idolOff()
    this.storm?.detach()
    this.storm = null
    window.removeEventListener("resize", this.onResize)
    window.removeEventListener("scroll", this.onScroll)
    this.ro?.disconnect()
    this.ro = null
    this.plate.restore()
    this.gpu?.unmount()
    this.gpu = null
    for (const el of this.layers.values()) el.remove()
    this.layers.clear()
    this.style?.remove()
    this.style = null
    if (this.armed) document.querySelectorAll("style[data-requiem-fx], [data-rqfx-layer]").forEach(el => el.remove())
    const html = document.documentElement
    for (const key of Object.keys(html.dataset)) if (key.startsWith("rqfx")) delete html.dataset[key]
    if (this.rootMarked) { this.opts.root.removeAttribute("data-rqfx-root"); this.rootMarked = false }
    this.kick = this.snare = this.sub = this.choir = this.energy = this.slipPos = this.slipVel = this.barEnv = 0
    this.fog = this.cut = this.flashAmp = this.heat = this.heatShown = 0
    this.gain = 1
    this.fury = 0
    this.lastBar = -99
    this.slipOn = this.breatheOn = false
    this.finBack = 0
    this.skyBar = -99
    this.skyRest()
    this.phase = "idle"
    this.armed = false
  }
}