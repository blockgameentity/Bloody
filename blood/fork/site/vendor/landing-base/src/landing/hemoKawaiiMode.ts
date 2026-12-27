/**
 * Kawaii Mode: the Midnight Cotton-Candy edition of every Blood page. Run #1's finale (and the
 * Requiem lab's Preview 18→20) calls activateHemoKawaiiMode(); Run #2's Bar 20 wipe calls
 * deactivateHemoKawaiiMode() and the dark Swiss sheet comes back exactly as it was.
 *
 * Nothing here loads on a cold dark page: the stylesheet, the three self-hosted font families
 * (public/fonts/hemo) and the wordmark stickers are only fetched from prefetchHemoKawaii()
 * (Bar 18–20) or on activation. While the mode is on, an observer keeps the Hemo-chan lockup on
 * whichever page the router swaps in, so /bgrep, /bfd, /bdu, /bjq, /bawk and /changelog get it too.
 */
import { type HemoProgress, mountHemoCharacter } from "./hemoCharacter"
import { playSfx, sfxAudible, sfxContext } from "./bloodSfx"
import { disposeHemoCaptives, mountHemoCaptives } from "./hemoCaptives"

const STYLE_ID = "hemo-kawaii-style"
const PART_BASE = "/stickers/hemo"
const FONT_BASE = "/fonts/hemo"
const PARTS = ["kana", "b", "l", "o1", "o2", "d"] as const

/** One file a weight, all three families self-hosted (no CSP domains, zero bytes until summoned). */
const FONT_FILES: readonly (readonly [family: string, file: string, weight: string])[] = [
  ["HemoFredoka", "fredoka-500", "500"],
  ["HemoFredoka", "fredoka-600", "600"],
  ["HemoFredoka", "fredoka-700", "700"],
  ["HemoMPlus", "mplus-rounded-500", "500"],
  ["HemoMPlus", "mplus-rounded-700", "700"],
  ["HemoMPlus", "mplus-rounded-800", "800"],
  ["HemoMono", "jbmono-400", "400"],
  ["HemoMono", "jbmono-500", "500"],
  ["HemoMono", "jbmono-700", "700"],
]

let prefetched = false
let fontFaces: FontFace[] | null = null
/** The decoded wordmark layers, held for the session so every remount paints them in one frame. */
const partImages: HTMLImageElement[] = []
/** Whether a lockup has already cascaded in this session: later mounts are page swaps. */
let lockupShown = false

export function isHemoKawaiiActive(): boolean {
  return typeof document !== "undefined" && document.documentElement.dataset.hemoMode === "1"
}

/** The FontFace objects, created (and their bytes requested) on first use only. */
function hemoFonts(): FontFace[] {
  if (fontFaces) return fontFaces
  if (typeof FontFace === "undefined") return (fontFaces = [])
  fontFaces = FONT_FILES.map(([family, file, weight]) => {
    const face = new FontFace(family, `url("${FONT_BASE}/${file}.woff2") format("woff2")`, { weight, style: "normal", display: "swap" })
    face.load().catch(() => { /* a missing face falls back to the rounded system stack */ })
    return face
  })
  return fontFaces
}

/** Pre-decode the wordmark layers and fetch the fonts during Bar 18–20 (0 bytes on cold load). */
export function prefetchHemoKawaii(): void {
  if (prefetched || typeof Image === "undefined") return
  prefetched = true
  for (const p of PARTS) {
    const img = new Image()
    img.decoding = "async"
    img.src = `${PART_BASE}/${p}.webp`
    img.decode().catch(() => { /* the <img> in the lockup loads it again */ })
    partImages.push(img)
  }
  hemoFonts()
}

/** Tiny cheerful pentatonic boing chime when you click Hemo-chan or any individual letter. */
function playCuteBoing(idx: number): void {
  try {
    if (!sfxAudible()) return
    const chimeCtx = sfxContext()
    if (!chimeCtx) return
    if (chimeCtx.state === "suspended") void chimeCtx.resume()
    const now = chimeCtx.currentTime
    const freqs = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66]
    const f = freqs[((idx % freqs.length) + freqs.length) % freqs.length]
    const osc = chimeCtx.createOscillator()
    const g = chimeCtx.createGain()
    osc.type = "triangle"
    osc.frequency.setValueAtTime(f * 0.88, now)
    osc.frequency.exponentialRampToValueAtTime(f * 1.05, now + 0.055)
    osc.frequency.exponentialRampToValueAtTime(f, now + 0.14)
    g.gain.setValueAtTime(0.0001, now)
    g.gain.linearRampToValueAtTime(0.11, now + 0.014)
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.24)
    osc.connect(g)
    g.connect(chimeCtx.destination)
    osc.start(now)
    osc.stop(now + 0.26)
  } catch {
    /* ignore audio errors */
  }
}

/* ── Art: tiny inline SVGs, encoded once ── */
const svgUrl = (svg: string) => `url("data:image/svg+xml,${encodeURIComponent(svg)}")`

/** The four-point twinkle with two satellites (stamps, tabs, band corners). */
const SPARKLE = svgUrl(
  `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 18 19'><path d='M7 0Q8 6 13 7Q8 8 7 14Q6 8 1 7Q6 6 7 0Z' fill='#fff4cf' stroke='#a14c48' stroke-width='.55'/><path d='M15 1Q15 3 18 4Q15 4 15 7Q14 4 12 4Q14 3 15 1M3 13Q3 15 6 16Q3 16 3 19Q2 16 0 16Q2 15 3 13' fill='#ffe194'/></svg>`,
)
/** A soft heart for list bullets and the install prompt. */
const HEART = svgUrl(
  `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 20 18'><path d='M10 17.2C4.2 13 .8 9.6.8 5.6.8 2.9 2.9.9 5.5.9c1.9 0 3.5 1.1 4.5 2.7C11 2 12.6.9 14.5.9c2.6 0 4.7 2 4.7 4.7 0 4-3.4 7.4-9.2 11.6Z' fill='#ff8fb1'/><path d='M5.6 3.4c-1.3.1-2.3 1.1-2.4 2.4' stroke='#ffe4ee' stroke-width='1.4' stroke-linecap='round' fill='none'/></svg>`,
)
/** A single nine-slice: the middle arch tiles an integer number of times on each edge. */
function scallops(fill: string, stroke: string, weight: number) {
  return svgUrl(`<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120'>
    <path fill='${fill}' stroke='${stroke}' stroke-width='${weight}' stroke-linejoin='round'
      d='M40 14 Q60 -5 80 14 C101 0 120 19 106 40 Q125 60 106 80 C120 101 101 120 80 106 Q60 125 40 106 C19 120 0 101 14 80 Q-5 60 14 40 C0 19 19 0 40 14Z'/>
  </svg>`)
}
/** The little wave under every section title. */
const SQUIGGLE = svgUrl(
  `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 8'><path d='M2 5.5q5-5 10 0t10 0t10 0t10 0t10 0t10 0' fill='none' stroke='#ff8fb1' stroke-width='2.4' stroke-linecap='round'/></svg>`,
)

/* ── Design tokens and shared surfaces ── */
const H = `html[data-hemo-mode="1"]`
const INSET_BG = `#161127`
const INSET_SHADOW = `inset 0 0 0 1.5px #544061, inset 0 3px 0 #0c0917`
const CHIP_BG = `#352a4a`
const CHIP_SHADOW = `inset 0 0 0 1px #705576`
const ENAMEL = `linear-gradient(180deg, #ffffff63, transparent 52%), var(--pin, #ff6e91)`
const PIN_SHADOW = `inset 0 2px #ffffff9c, inset 0 -3px #69263630, 0 0 0 2px #2a1626, 0 3px 0 2px #130b1c`
const SPRING = `cubic-bezier(0.22, 1.5, 0.36, 1)`

const HEMO_STYLE_CSS = `
/* ═════════ MIDNIGHT COTTON-CANDY KAWAII MODE · Hemo-chan the Blood God ═════════ */
${H} {
  --hm-display: "HemoFredoka", "HemoMPlus", ui-rounded, "SF Pro Rounded", "Hiragino Maru Gothic ProN", sans-serif;
  --hm-body: "HemoMPlus", ui-rounded, "SF Pro Rounded", "Hiragino Maru Gothic ProN", sans-serif;
  --hm-mono: "HemoMono", ui-monospace, "SF Mono", Menlo, monospace;
  --hm-cream: #fff3ec;
  --hm-blush: #f1d5e3;
  --hm-mute: #c5b0ce;
  --hm-pink: #ff93ae;
  --hm-peach: #ffc9a8;
  --hm-gold: #ffe6a3;
  --hm-mint: #9ff0d0;
  --hm-lav: #cdb8ff;
  --hm-sky: #a8e0ff;
  --hm-cocoa: #2a1626;
  background: linear-gradient(#141126, #1e1838 42%, #45294b 73%, #8a5678) fixed !important;
  color-scheme: dark;
  scrollbar-color: #715678 #141126;
}
${H} body { background: transparent !important; }
${H} #hemo-cloud-sky {
  position: fixed; inset: 0; width: 100%; height: 100%; z-index: 0;
  pointer-events: none; image-rendering: auto;
}
${H} .blood-sheet {
  z-index: 1;
  --bs-ground: #1d1730;
  --bs-red: #ff8fb1;
  --bs-text: var(--hm-mono);
  --bs-ink-2: var(--hm-blush);
  --bs-ink-3: var(--hm-mute);
  --bs-head-ink: #fff3f6;
  --bs-head-face: var(--hm-display);
  --bs-head-weight: 600;
  --bs-head-size: 1.36;
  --bs-head-track: 0.005em;
  --bs-head-line: calc(1.74 * var(--bs-fs, 15px));
  background: transparent !important;
  color: var(--hm-cream);
  font-family: var(--hm-body);
  font-weight: 500;
  font-synthesis: none;
}
${H} .blood-sheet ::selection { background: #ff8fb1; color: var(--hm-cocoa); }
${H} .bs-ink-grain { display: none !important; }
${H} .blood-sheet a { transition: color 0.16s ease; }
${H} .blood-sheet :is(.bs-anote, .bs-fn, .bs-foot-left, .tk-c, .nb-note, .bs-chart-meta) { font-style: normal; }

/* Keep the title and prose in the clear patch beneath the left end of the bow. */
${H} .ink-field { visibility: hidden; }
${H} .bs-full .bs-hero { padding-top: clamp(72px, 5.4vw, 106px); padding-bottom: clamp(42px, 4vw, 64px); }
${H} .bs-full .bs-hero-sub { margin-top: 27px; gap: 1.45em; }
${H} .bs-full .bs-hero-lead {
  max-width: min(38em, 58vw); color: var(--hm-cream);
  font: 500 calc(var(--bs-fs, 15px) * 1.12) / 1.91 var(--hm-body);
  text-shadow: 0 1px 1px #141126;
}
${H} .bs-full .bs-hero-lead .bg-lead-2, ${H} .bg-lead-2 { color: var(--hm-blush); }
${H} .rd-status { max-width: 37em; color: var(--hm-blush); }
${H} .rd-status a { color: var(--hm-pink) !important; }
/* Inline code in prose: a little mono candy chip. */
${H} .bs-full :is(p, dd, .bs-hero-lead, .bp-rail-facts, .tp-notes, .tp-say, .rd-status, .bs-rail) code:not(:is(pre, .bs-acode, .tp-flags, .bg-chips, .nb-wrap) *) {
  font-family: var(--hm-mono) !important; font-weight: 500; font-size: 0.9em;
  color: #ffd9e6; background: rgba(255, 160, 196, 0.13); padding: 0.06em 0.42em; border-radius: 7px;
  box-shadow: inset 0 0 0 1px rgba(255, 176, 204, 0.22);
  -webkit-box-decoration-break: clone; box-decoration-break: clone;
}

${H} .bs-full .bs-hero-lead code { white-space: nowrap; }

/* The enamel stays put. Only its base colour and glow change with selection. */
${H} .bs-full :is([role="tab"], .bs-stamp):nth-child(4n+2) { --pin: #ffe6a3; }
${H} .bs-full :is([role="tab"], .bs-stamp):nth-child(4n+3) { --pin: #a8e0ff; }
${H} .bs-full :is([role="tab"], .bs-stamp):nth-child(4n) { --pin: #fff3ec; }
${H} .bs-full [role="tab"][aria-selected="false"]:nth-child(4n+1) { --pin: #c4c8ff; }
${H} .bs-full [role="tab"][aria-selected="true"] { --pin: #ff5e90; }
${H} .bs-full .bs-stamp {
  color: var(--hm-cocoa) !important;
  padding: 1px .69em 2px; margin-inline: 4px; text-shadow: none;
  border-radius: 999px; font: 600 .87em/1 var(--hm-display);
  --glint-delay: -1.2s;
}
${H} .bs-full .bs-stamp::before, ${H} .bs-full a.bs-stamp:is(:hover,:focus-visible)::before {
  inset: -1px; border-radius: inherit; filter: none;
  background: ${ENAMEL}; box-shadow: ${PIN_SHADOW};
}
${H} .bs-full .bs-stamp::after, ${H} .bs-full [role="tab"][aria-selected="true"]::after,
${H} .bs-full .bs-install-link::after {
  content: ""; position: absolute; right: -7px; top: -7px; bottom: auto;
  width: 16px; height: 17px; pointer-events: none;
  background: ${SPARKLE} center/contain no-repeat;
  animation: hm-glint 2.8s ease-in-out var(--glint-delay, -1s) infinite;
}
${H} .bs-full .bs-stamp:nth-child(odd)::after { left: -7px; --glint-delay: -.2s; }
@keyframes hm-glint {
  0%, 100% { transform: scale(.82) rotate(-6deg); }
  35% { transform: scale(1.1) rotate(6deg); }
  65% { transform: scale(.75); }
}

${H} .bs-full :is(.bs-chart-tabs, .bs-tabs, [role="tablist"]) { gap: .66em !important; align-items: center; }
${H} .bs-full :is(.bs-chart-tabs, .bs-tabs) { padding: 9px 6px 10px !important; margin: -9px -6px -4px !important; }
${H} .bs-chart-tabs .bs-spot, ${H} .bs-tabs .bs-spot { display: none !important; opacity: 0 !important; }
${H} .bs-full [data-spot]::after, ${H} .bs-tab-line, ${H} .bs-install-line { display: none !important; }
${H} .bs-full [role="tab"], ${H} .bs-full [data-spot] > [role="tab"], ${H} .bs-full .bs-install-link {
  position: relative; padding: .29em .86em .37em !important; border: 0 !important; margin: 0 !important; border-radius: 999px;
  font: 600 .96em/1.44 var(--hm-display) !important; letter-spacing: 0 !important;
  text-transform: none !important; color: var(--hm-cocoa) !important;
  background: ${ENAMEL} !important; background-clip: border-box !important;
  box-shadow: ${PIN_SHADOW} !important;
  transition: background-color .2s ease, color .2s ease, box-shadow .2s ease, transform .3s ${SPRING}, filter .2s;
}
${H} .bs-full .bs-install-link { --pin: var(--hm-gold); }
${H} .bs-full :is([role="tab"],.bs-install-link):hover { transform: translateY(-2px); filter: brightness(1.06); }
${H} .bs-full :is([role="tab"],.bs-install-link):active { transform: translateY(2px); }
${H} .bs-full :is([role="tab"],.bs-install-link):focus { outline: none; }
${H} .bs-full :is([role="tab"],.bs-install-link):focus-visible { outline: 2px solid #fff3ec !important; outline-offset: 3px; }

${H} .bs-full :is(.bs-chart-tabs,.bs-tabs) > [role="tab"][aria-selected="true"] {
  color: #220e1d !important;
  box-shadow: ${PIN_SHADOW}, 0 1px 11px #ff5e9080 !important;
}
${H} .bs-full .bs-chart-tabs > [role="tab"] {
  padding-inline: .72em !important;
  transition: background-color .2s ease, color .2s ease, box-shadow .2s ease;
}
${H} .bs-full .bs-chart-tabs > [role="tab"]:is(:hover,:active) { transform: none; }

/* Stitched ink for unreleased tools and the command line. */
${H} .bs-full :is(.rd-ink-bar, .rd-mask, .bs-redact) {
  border-radius: 999px; filter: none;
  background: radial-gradient(circle, #6a547e 32%, transparent 36%) center / 11px 11px repeat-x #271e39 !important;
}
${H} .bs-full [data-spot] > .rd-tab-bar {
  background: #211830 !important; box-shadow: 0 0 0 2px #f5b8cc, 0 4px 0 2px #130b1c !important;
}
${H} .bs-full [data-spot] > .rd-tab-bar[aria-selected="true"] { background: #65415c !important; }
${H} .bs-full .rd-tabs-redacted .rd-ink-bar {
  height: .6em; background: ${ENAMEL} !important; box-shadow: ${PIN_SHADOW};
}
${H} .rd-tabs-redacted .rd-ink-bar:nth-child(2) { --pin: #ffe6a3; }
${H} .rd-tabs-redacted .rd-ink-bar:nth-child(3) { --pin: #a8e0ff; }
${H} .rd-slot { align-items: center; gap: 1em 1.5em; }
${H} .rd-prompt { color: #ff93ae; font-weight: 700; }

/* The tab row sits on the scalloped command, including the split redacted bar. */
${H} .bs-full .bs-install-inline { gap: .8em; }
${H} .bs-full .bs-install-bar { gap: 1em; align-items: center; flex-wrap: wrap; }
${H} .bs-full .bs-install-inline .bs-command, ${H} .bs-full .bs-command {
  position: relative; isolation: isolate; overflow: visible; align-items: center;
  width: fit-content; max-width: 100%; min-width: 0;
  padding: .56em 1em .65em 1.25em !important; gap: 1.2em;
  font-family: var(--hm-mono); font-weight: 500; color: var(--hm-cream);
  transition: transform .4s ${SPRING};
}
${H} .bs-full .bs-install-bar + .bs-command::before,
${H} .bs-full .bs-install-bar + .rd-slot .bs-command::before {
  content: ""; pointer-events: none; position: absolute; inset: -6px; z-index: -1;
  background: #221b38 content-box; padding: 9px;
  border-image: ${scallops("#221b38", "#ffe6ee", 4)} 40 fill / 21px round;
  filter: drop-shadow(0 4px 0 #130b1c);
}
${H} .bs-full .bs-install-inline .rd-command-redacted {
  display: flex; width: min(100%, 22em); align-items: center; gap: .8em;
}
${H} .bs-full .rd-command-redacted .rd-ink-bar { flex: 1; background-size: .85em .85em !important; }
${H} .bs-full .bs-command > .bs-dec, ${H} .bs-full .bs-command .bs-dec-live { min-width: 0; overflow-wrap: anywhere; white-space: pre-wrap; }
${H} .bs-full .bs-command:not(.rd-command-redacted):hover { transform: translateY(-1px); }
${H} .bs-full .bs-copy {
  opacity: 1 !important; min-width: 0; flex: none;
  padding: .2em .9em .24em; border-radius: 999px;
  font: 600 .9em/1.4 var(--hm-display); color: var(--hm-cocoa);
  background: ${ENAMEL}; box-shadow: ${PIN_SHADOW};
  transition: transform .38s ${SPRING}, filter .16s;
}
${H} .bs-full :is(.bs-command, .bg-verify):hover .bs-copy { transform: translateY(-1px) scale(1.05); filter: brightness(1.05); }
${H} .bs-full .bs-copy[data-copied] { animation: hm-joy 0.62s ${SPRING}; }
${H} .bs-full .bs-copied {
  padding: 0.12em 0.75em; border-radius: 999px; white-space: nowrap;
  font: 700 0.92em/1.3 var(--hm-display); letter-spacing: 0.03em; text-transform: lowercase;
  --pin: #a8e0ff; color: var(--hm-cocoa); background: ${ENAMEL}; box-shadow: ${PIN_SHADOW};
}
@keyframes hm-joy {
  0% { transform: scale(1); }
  28% { transform: scale(1.26, 0.8) translateY(2px); }
  55% { transform: scale(0.9, 1.14) translateY(-4px) rotate(-4deg); }
  100% { transform: scale(1); }
}

/* Living cloud rims: a ring of puffs rides the outline and rolls clockwise, one puff per loop. */
${H} .bs-full .hm-rimmed::before { content: none !important; }
.hm-cloud-rim {
  position: absolute; z-index: -1; pointer-events: none; overflow: visible;
  left: calc(-1px * var(--rim-out)); top: calc(-1px * var(--rim-out));
  width: calc(100% + 2px * var(--rim-out)); height: calc(100% + 2px * var(--rim-out));
  will-change: transform;
}
.hm-cloud-rim path { stroke-linecap: round; stroke-linejoin: round; }
.hm-cloud-rim .hm-rim-puffs { stroke-dasharray: 0 1; animation: hm-rim-roll var(--rim-loop, 4s) linear infinite; }
@keyframes hm-rim-roll { to { stroke-dashoffset: -1; } }

/* Facts under the install: blush text, a pink twinkle between items. */
${H} .bs-full .bg-facts { color: var(--hm-blush); font-weight: 500; }
${H} .bs-full .bg-facts a { color: var(--hm-cream) !important; }
${H} .bs-full .bg-facts a:hover { color: var(--hm-pink) !important; }
${H} .bg-facts p > *::before, ${H} .cl-platforms > *::before { content: "✦"; color: #ff8fb1; opacity: 0.85; transform: scale(0.68); }

/* Nine-slice trim stays outside the layout, including long scrolling sections. */
${H} .bs-full .bs-band {
  isolation: isolate;
  margin-block: clamp(32px, 3vw, 44px);
  padding: clamp(24px, 2.8vw, 42px) clamp(22px, 3vw, 46px) !important;
}
${H} .bs-full .bs-band::before {
  content: ""; position: absolute; inset: -10px; z-index: -1; pointer-events: none;
  background: #221b38 content-box; padding: 17px;
  border-image: ${scallops("#221b38", "#f5b8cc", 2.8)} 40 fill / 38px round;
  filter: drop-shadow(0 6px 0 #0c0917);
}
${H} .bs-full .bs-band-first::before {
  background-color: #1d1730;
  border-image-source: ${scallops("#1d1730", "#ffe6ee", 2.7)};
  border-image-width: 44px;
}
${H} .bs-full .bs-band-first .bs-rail::before {
  content: ""; position: absolute; right: 2%; top: 12px; width: 23px; height: 24px; pointer-events: none;
  background: ${SPARKLE} center/contain no-repeat;
}
/* Section titles: Fredoka, a heart before, a little pink wave under. */
${H} .bs-full .bs-wide-main :is(.bs-rail h2, .bs-rail h1, .bs-doc-head h1, .bs-doc-prose h2) {
  text-transform: none !important; color: var(--hm-cream) !important;
  text-shadow: 0 2px 0 #130b1c;
}
${H} .bs-full .bs-rail h2::before {
  content: ""; display: inline-block; width: 0.74em; height: 0.66em; margin-right: 0.42em; vertical-align: 0.02em;
  background: ${HEART} center/contain no-repeat;
}
${H} .bs-full .bs-rail h2::after {
  content: ""; display: block; width: min(128px, 100%); height: 8px; margin-top: 0.4em;
  background: ${SQUIGGLE} left center/64px 8px repeat-x; opacity: 0.85;
}
${H} .bs-full .bs-rail p { color: var(--hm-blush); font-weight: 500; line-height: 1.8; }
${H} .bs-full .bp-rail-facts { color: var(--hm-blush); }
${H} .bs-full .bp-rail-facts span { color: var(--hm-pink); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .bs-rail-link, ${H} .bs-full .bs-idea-link, ${H} .bs-full .bs-foot-detail {
  color: var(--hm-pink) !important; font-family: var(--hm-display); font-weight: 600;
}
${H} .bs-full .bs-rail-link {
  padding: 0.24em 0.9em; border-radius: 999px; background: ${CHIP_BG}; box-shadow: ${CHIP_SHADOW};
  transition: transform 0.38s ${SPRING}, color 0.16s;
}
${H} .bs-full :is(.bs-rail-link, .bs-idea-link, .bs-foot-detail):hover { color: var(--hm-cream) !important; }
${H} .bs-full .bs-rail-link:hover { transform: translateY(-2px); }
${H} .bs-full .bs-kbd-hint { color: var(--hm-mute); }
${H} .bs-full .bs-wide-main:has(.bs-band[data-kb-active]) .bs-band:not([data-kb-active]) { opacity: 0.88; }

/* ── Benchmark charts ── */
${H} .bs-full .bs-charts-head { height: auto !important; margin-bottom: 0.7em; align-items: center; }
${H} .bs-full .bs-rival-tag, ${H} .bs-full .bs-chart-meta { color: var(--hm-mute); }
${H} .bs-full :is(.bs-col-head, .bs-bar-anchor, .bs-row-text) { padding-inline: 0.95em; font-family: var(--hm-mono); font-variant-numeric: tabular-nums; }
${H} .bs-full .bs-col-head {
  margin-top: 0.7em; padding-block: 0.5em !important; border-radius: 14px;
  color: var(--hm-mute); background: rgba(255, 178, 206, 0.07); box-shadow: inset 0 0 0 1px rgba(255, 176, 204, 0.14);
}
${H} :is(.bs-lbl, .bs-col-head > span) { font-family: var(--hm-body); font-weight: 700; }
${H} .bs-full :is(.bs-lbl, .bs-val-blood) { color: var(--hm-cream); }
${H} .bs-full .bs-val-blood { font-weight: 700; }
${H} .bs-full :is(.bs-val-rival, .bs-gain-muted) { color: var(--hm-mute); }
${H} .bs-ch-blood { color: var(--hm-pink); }
${H} .bs-full .bs-ch-rival { color: var(--hm-mute); }
${H} .bs-cell-right { font-variant-numeric: tabular-nums; }
/* Match TickerView's 1.38em viewport, not its shorter 1em digit pitch. Round the
   baseline and mask together and drop the two synthetic motion-blur copies. */
${H} .bs-charts :is(.bn-val, .bn, .bn-val .bs-dec, .bm-run, .bs-metric-roll, .bs-num-wrap) {
  font-family: var(--hm-mono); font-variant-numeric: tabular-nums;
  line-height: round(nearest, 1.38em, 1px);
  --bm-smear: transparent;
}
${H} .bs-charts .bm-wheel {
  height: 1lh;
  --bm-window: linear-gradient(transparent 5%, #000 28% 72%, transparent 95%);
}
/* A swept subject can lose its final letters between two fast tab changes.
   Keep the real subject and the literal space before “details” on screen. */
${H} .bs-full .bs-foot-detail .bs-dec-text { visibility: visible; }
${H} .bs-full .bs-foot-detail .bs-dec-live { display: none; }
${H} .bs-full .bs-foot-detail > .bs-dec + span { white-space: pre; }
${H} .bs-canvas-layer canvas { image-rendering: auto !important; }
/* A win and a loss share one face, one weight and the same two twinkle cells (a loss just
   leaves them dark), so a row that turns from "2.40× faster" to "1.02× slower" never changes
   font or right edge: only its colour and its twinkles fade. The face is the mono one because
   the digit wheels and word sweeps (bloodUi) move on character cells: a proportional face
   spreads mid-turn ("1. 02×") and snaps back when the turn ends. */
${H} .bs-full :is(.bs-gain, .bs-gain-muted) {
  font-family: var(--hm-mono); font-weight: 700; font-variant-numeric: tabular-nums;
  transition: color .24s ease;
}
${H} .bs-full .bs-gain { color: #ffb7cb; }
${H} .bs-full .bs-gain-muted { color: var(--hm-mute); }
${H} :is(.bs-gain, .bs-gain-muted)::before, ${H} :is(.bs-gain, .bs-gain-muted)::after {
  content: "✦"; color: var(--hm-gold); margin-inline: 3px; font-size: 0.62em; vertical-align: 0.5em; text-shadow: 0 0 6px rgba(255, 214, 140, 0.7);
  transition: opacity .24s ease;
}
${H} :is(.bs-gain-muted)::before, ${H} :is(.bs-gain-muted)::after { opacity: 0; }
${H} .bs-fb-fill { background: linear-gradient(#ffafbd, #ff8fab 32%, #e84f7a); border-radius: 999px; box-shadow: inset 0 2px 0 #ffe8f073; }
${H} .bs-fb-loss { background: #885268; border-radius: 999px; }
${H} .bs-fb-void { background: none; }
${H} .bs-fb-wrap { border-radius: 999px; background: #ffb4cd1f; }
${H} .bs-full .bs-foot { color: var(--hm-mute); }
${H} .bs-full .bs-foot-link { color: var(--hm-blush) !important; }

/* ── Code: soft midnight-plum terminal cards with pastel syntax ── */
${H} .blood-sheet :is(pre, code) { font-family: var(--hm-mono); }
${H} .bs-full :is(.nb-wrap, .bs-acode, pre.bg-verify-code, .bs-term, .sd-prose pre) {
  border-radius: 18px !important;
  padding: 1.05em 1.25em !important;
  background: ${INSET_BG} !important;
  box-shadow: ${INSET_SHADOW};
}
${H} .bs-full .bs-acode { margin-left: 0; }
${H} .bs-full .bg-verify-head { color: var(--hm-mute); }
${H} .blood-sheet .bs-code { color: #f7e6ee; }
${H} .blood-sheet .tk-k { color: #ff8fb1; }
${H} .blood-sheet .tk-t { color: var(--hm-lav); }
${H} .blood-sheet :is(.tk-f, .tk-a) { color: #fff3f6; }
${H} .blood-sheet .tk-s { color: var(--hm-mint); }
${H} .blood-sheet .tk-n { color: var(--hm-peach); }
${H} .blood-sheet .tk-p { color: #c497ad; }
${H} .blood-sheet .tk-c { color: #a4819a; }
${H} .bs-full .bs-aline > code { color: #f7e6ee; }
${H} .bs-mark, ${H} .nb-mark {
  border-radius: 7px !important; filter: none !important;
  background: linear-gradient(180deg, #ffb0c6, #ff86a7) !important;
  box-shadow: inset 0 1px 0 rgba(255, 240, 245, 0.7), 0 0 0 1px rgba(110, 42, 68, 0.6);
}
${H} .blood-sheet :is(.bs-acode, .nb-code) .bs-ref { color: #4a1428 !important; }
${H} .bs-anote, ${H} .bs-fn, ${H} .nb-note { color: var(--hm-mute); }
${H} :is(.bs-anote-ok, .bs-fn-ok, .nb-note-ok, .nb-note-fact) { color: var(--hm-blush); }
${H} :is(.bs-anote-fact, .bs-fn-fact) { color: var(--hm-cream); }
${H} :is(.bs-anote-warn, .bs-fn-warn, .nb-note-warn, .bs-sup) { color: var(--hm-pink); }
${H} .bs-full .bs-term-cmd { color: var(--hm-cream); }
${H} .bs-full .bs-term-say { color: var(--hm-blush); }
${H} .bs-full .bs-term-line { color: var(--hm-mute); }
${H} .bs-full .bs-term-hi { color: var(--hm-mint); }

/* Diagram inks: no graphite left, only berry, blush and cream. */
${H} .sw-track-ghost { stroke: #3a2030; }
${H} :is(.sw-track, .sw-arrow) { stroke: #6a3d55; }
${H} .ef-track-dim { stroke: #4a2a3c; }
${H} :is(.sw-node:not([data-edited]) text.sw-name, .ef-sub, .ef-step-num, .pf-root-name:not(.pf-root-fact), .pf-check-struck, .sw-tests text) { fill: #b88da2; }
${H} :is(.sw-node[data-edited] text.sw-name, .pf-root-fact) { fill: #4a1428 !important; }
${H} .sw-stamp { rx: 7px; filter: none !important; fill: #ff9ab5; }
${H} .sw-id-tag { stroke: #2c1624; }
${H} .rs-chip { color: #4a1428; }
${H} .bs-store-graph text[style*="rgb(220, 31, 58)"] { fill: #ff8fb1 !important; }
${H} .bs-store-graph stop[stop-color="#dc1f3a"] { stop-color: #ff8fb1; }
${H} .pf-site-dim { fill: #d8adc0; }
${H} .pf-site-ok { fill: #fff3f6; }
${H} .pf-rust-tag { fill: var(--hm-lav); }
${H} .ef-pill { color: #c99db2; font-family: var(--hm-display); }
${H} .ef-pill[data-on] { color: #fff; }
${H} :is(.rs-lane[data-idle] > *, .rs-slot) { color: #6a4558; }
${H} .sl-b[data-unseen] { color: #a07d90; }

/* ── Tool pages ── */
${H} .bs-full .tp-pane-head { color: var(--hm-mute); }
${H} .bs-full .tp-pane-other { color: #3a2160 !important; padding-inline: 0.7em; font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .tp-pane-other::before {
  border-radius: 999px; background: linear-gradient(180deg, #e7dcff, #c4adff 60%, #ad92f5);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8), 0 0 0 1.5px #4a2f7a, 0 2px 0 1px #2a1846;
}
${H} .bs-full .tp-pane-fact { color: var(--hm-blush); }
${H} .bs-full .tp-notes { color: var(--hm-blush); }
${H} .bs-full .tp-say { color: var(--hm-blush); }
${H} .bs-full .tp-flags { gap: 0.55em 0; }
${H} .bs-full .tp-flags code { color: #ffe0ea !important; font-family: var(--hm-mono) !important; }
${H} .tp-flag-join { color: #9a6c84; }
${H} .tp-flag-arg { color: var(--hm-lav); }
${H} .tp-ledger dt { color: var(--hm-cream); font-family: var(--hm-display); font-weight: 600; }
${H} .tp-ledger dd { color: var(--hm-blush); }
${H} .tp-ledger > [data-landed] > dt { color: var(--hm-pink); }
${H} .tp-works { --tp-prose: #d8adc0; }
${H} .bs-full .bg-chips { gap: 0.5em 0.5em; }
${H} .bs-full .bg-chips code {
  padding: 0.12em 0.7em !important; border-radius: 999px; font-family: var(--hm-mono) !important;
  color: #ffe0ea; background: ${CHIP_BG}; box-shadow: ${CHIP_SHADOW};
}
${H} .bs-full .bg-caveats dt { color: var(--hm-cream); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .bg-caveats dd { color: var(--hm-blush); }
${H} .bs-full .bp-why-col h3 { color: var(--hm-pink); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .bp-why-title { color: var(--hm-cream); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .bp-why-desc { color: var(--hm-blush); }
${H} .bs-full .bp-ico { color: var(--hm-pink); filter: drop-shadow(0 0 4px rgba(255, 130, 175, 0.5)); }
${H} .bs-full .bp-why-item {
  padding: 0.75em 0.95em; border-radius: 18px; background: rgba(255, 186, 212, 0.045); box-shadow: inset 0 0 0 1px rgba(255, 176, 204, 0.13);
  margin-bottom: 0.7em; transition: transform 0.4s ${SPRING}, background 0.2s;
}
${H} .bs-full .bp-why-item:hover { transform: translateY(-2px); background: rgba(255, 186, 212, 0.08); }
${H} .bs-full .bg-cta a { color: var(--hm-pink) !important; }
${H} .bs-full .bg-inline-link { text-decoration-color: rgba(255, 143, 177, 0.5); }
${H} .bs-full .bg-inline-link:hover { color: var(--hm-pink); }
${H} .tp-family a { color: var(--hm-blush) !important; }

/* The family index that closes a tool page: rows become soft hover pills. */
${H} .bs-full .tp-index { --rule: rgba(255, 168, 198, 0.16); }
${H} .bs-full .tp-index-head { color: var(--hm-mute); }
${H} .bs-full .tp-index-row { padding-inline: 0.8em; border-radius: 14px; transition: background 0.18s, transform 0.4s ${SPRING}; }
${H} .bs-full a.tp-index-row:hover { background: rgba(255, 168, 198, 0.09); transform: translateX(4px); }
${H} .bs-full .tp-index-row[aria-current] { background: rgba(255, 143, 177, 0.12); }
${H} .bs-full .tp-index-slug { font-family: var(--hm-display); font-weight: 600; color: var(--hm-cream); }
${H} .bs-full .tp-index-stat { color: var(--hm-peach); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full :is(.tp-index-n, .tp-index-role, .tp-index-go) { color: var(--hm-mute); }
${H} .bs-full .tp-index-back a { color: var(--hm-blush) !important; }

/* The ideas grid: four sticker cards. */
${H} .bs-full .bs-ideas { gap: 1.1em; }
${H} .bs-full .bs-idea {
  padding: 1.05em 1.25em 1.15em; border-radius: 22px;
  background: rgba(255, 186, 212, 0.05); box-shadow: inset 0 0 0 1.5px rgba(255, 176, 204, 0.16), inset 0 1px 0 rgba(255, 232, 240, 0.1);
  transition: transform 0.42s ${SPRING}, background 0.2s;
}
${H} .bs-full .bs-idea:hover { transform: translateY(-3px) rotate(-0.4deg); background: rgba(255, 186, 212, 0.08); }
${H} .bs-full .bs-idea dt { color: var(--hm-cream); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .bs-idea dd { color: var(--hm-blush); }
${H} .bs-idea-ico { color: var(--hm-pink); }
${H} .bs-full .bs-store-stat { color: var(--hm-cream); }

/* ── Changelog ── */
${H} .bs-full .cl-filters { gap: 0.5em; padding: 7px 6px 10px; margin: -7px -6px 1.2em; }
${H} .cl-filters button[aria-selected="true"]::after { content: none; }
${H} .bs-full .cl-count {
  opacity: 1; margin-left: 0.3em; padding: 0 0.45em; border-radius: 999px; font-size: 0.82em;
  background: rgba(255, 240, 246, 0.2);
}
${H} .bs-full .cl-entry {
  margin-bottom: 1em; padding: 1.25em 1.4em !important; border-radius: 24px;
  background: rgba(255, 186, 212, 0.045);
  box-shadow: inset 0 0 0 1.5px rgba(255, 176, 204, 0.17), inset 0 1px 0 rgba(255, 232, 240, 0.12), 0 10px 24px -16px rgba(8, 2, 6, 0.9);
}
${H} .bs-full .cl-tool { font-family: var(--hm-display); font-weight: 700; color: var(--hm-cream); font-size: 1.12em; }
${H} .bs-full .cl-tool:hover { color: var(--hm-pink); }
${H} .bs-full .cl-ver {
  font-family: var(--hm-display); font-weight: 600; color: #4a1a10; padding: 0.04em 0.62em; border-radius: 999px;
  background: linear-gradient(180deg, #ffe0c8, #ffbf98); box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7), 0 0 0 1px #7a4030;
}
${H} .bs-full .cl-date { color: var(--hm-mute); }
${H} .bs-full .cl-platforms { color: var(--hm-blush); }
${H} .bs-full .cl-links a { color: var(--hm-blush); }
${H} .bs-full .cl-links a:hover { color: var(--hm-pink); }
${H} .bs-full .cl-headline { color: var(--hm-cream); font-weight: 700; }
${H} .bs-full .cl-items li { color: var(--hm-blush); align-items: baseline; }
${H} .bs-full .cl-kind {
  justify-self: start; padding: 0.08em 0.62em; border-radius: 999px; font-size: 0.78em;
  font-family: var(--hm-display); font-weight: 600; letter-spacing: 0.04em;
  color: #2c1238; background: linear-gradient(180deg, #ecdfff, #cdb8ff); box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
}
${H} .bs-full .cl-kind-faster { color: #4a1428; background: linear-gradient(180deg, #ffc2d3, #ff8fb1); }
${H} .bs-full .cl-kind-added { color: #0f3a2c; background: linear-gradient(180deg, #c8f8e4, #8fe8c4); }
${H} .bs-full .cl-kind-packaging { color: #4a2a0c; background: linear-gradient(180deg, #ffe6c4, #ffc98e); }
${H} .bs-full .cl-upgrade { border-top: 1.5px dashed rgba(255, 168, 198, 0.24) !important; padding-top: 0.9em; }
${H} .bs-full .cl-upgrade-tabs { gap: 0.4em; margin-bottom: 0.55em; }
${H} .bs-full .cl-upgrade-tabs button { padding: 0.16em 0.8em !important; font-size: 0.86em; }
${H} .bs-full .cl-upgrade-cmd {
  padding: 0.45em 0.95em; border-radius: 14px; font-family: var(--hm-mono); color: var(--hm-cream);
  background: ${INSET_BG}; box-shadow: ${INSET_SHADOW};
  transition: transform 0.4s ${SPRING};
}
${H} .bs-full .cl-upgrade-cmd:hover { transform: translateY(-1px); color: #fff; }
${H} .cl-prompt { color: var(--hm-pink); }

/* ── Corner buttons, footer ── */
${H} .blood-sheet .bs-corner-btn {
  padding: 8px; margin: -8px; border-radius: 999px;
  --pin: #f5b8cc; color: var(--hm-cocoa); background: ${ENAMEL}; box-shadow: ${PIN_SHADOW};
  transition: transform 0.38s ${SPRING}, color 0.16s;
}
${H} .blood-sheet .bs-corner-btn:hover { color: #fff !important; transform: translateY(-2px) scale(1.06); }
${H} .bs-corner-btn[data-muted] { color: #8a5d73; }
${H} .bs-corner { gap: 18px; }
${H} .bs-full .bs-footer { padding-top: clamp(42px, 5vw, 76px); }
${H} .bs-full .bs-copyright { padding: 14px 24px; border-radius: 28px; background: #1d1730; box-shadow: 0 3px 0 #130b1c; }
${H} .bs-full .bs-sig-mark { background-color: var(--hm-pink); opacity: 0.85; }
${H} .blood-sheet .bs-colophon, ${H} .bs-full .bs-copyright { color: var(--hm-mute); font-family: var(--hm-body); }
${H} .blood-sheet .bs-colophon a { color: var(--hm-blush); }
${H} .blood-sheet .bs-colophon::after { content: " ♡"; color: var(--hm-pink); }

/* ── Docs prose on the same sheet ── */
${H} .bs-full .sd-prose, ${H} .bs-full .bs-doc-prose, ${H} .bs-doc-head p { color: var(--hm-blush); }
${H} .bs-full .sd-prose :is(h2, h3, strong) { color: var(--hm-cream); font-family: var(--hm-display); font-weight: 600; }
${H} .bs-full .sd-prose li::marker { color: var(--hm-pink); }

/* Stickers, pins and the wordmark are things to tap, never text to select: no selection box, no
   grey tap flash, no drag ghost. Keyboard focus stays a soft rounded cream ring. */
${H} :is(.bs-lockup, .hemo-lockup-host, .bs-stamp, .bs-copy, .bs-copied, .bs-rail-link, .bs-corner-btn,
  .bs-install-link, .bs-deck-action, .hm-tool-tag, .cl-kind, .cl-ver, .ef-pill, [role="tab"], [role="tablist"]) {
  -webkit-user-select: none; user-select: none; -webkit-tap-highlight-color: transparent;
}
${H} :is(.bs-stamp, .bs-copy, .bs-rail-link, .bs-corner-btn, .bs-deck-action):focus { outline: none; }
${H} :is(.bs-stamp, .bs-copy, .bs-rail-link, .bs-corner-btn, .bs-deck-action):focus-visible {
  outline: 2px solid #fff3ec; outline-offset: 3px; border-radius: 999px;
}

/* ═════════ 7-LAYER HEMO-CHAN + ブラッド + B L O★ O♥ D RIG ═════════ */
.hemo-lockup-host {
  display: inline-flex !important;
  align-items: center !important;
  width: auto !important;
  height: auto !important;
  min-height: var(--bs-cap, 48px);
  overflow: visible !important;
}
.hemo-lockup-host > :not(.hemo-logo-wrap) {
  display: none !important;
}
.hemo-logo-wrap {
  position: relative;
  display: inline-flex !important;
  align-items: flex-end;
  gap: 0;
  padding: 20px 6px 2px 4px;
  margin: -18px 0 -8px -10px;
  user-select: none;
  -webkit-user-select: none;
  -webkit-touch-callout: none;
  -webkit-tap-highlight-color: transparent;
  filter: drop-shadow(0 4px 0 #130b1c99);
}
.hemo-logo-wrap * { -webkit-user-select: none; user-select: none; -webkit-tap-highlight-color: transparent; }
.hemo-logo-wrap ::selection { background: transparent; }
.hemo-logo-wrap img { -webkit-user-drag: none; }
.hemo-logo-wrap :focus { outline: none; }
.hemo-logo-wrap .hm-char-slot:focus-visible { outline: 2px solid #fff3ec; outline-offset: 2px; border-radius: 999px; }
/* Mounted again by an SPA page swap: the lockup is simply there, all five letters and the kana in
   the same frame. Only the very first summon cascades in. */
.hemo-logo-wrap.hm-settled :is(.hm-char-slot, .hm-kana-slot, .hm-ch) { animation: none; }
.hm-char-slot {
  position: relative;
  z-index: 8;
  flex: none;
  width: 96px;
  height: 96px;
  margin: 0 3px -3px 0;
  cursor: pointer;
  animation: hm-char-enter 680ms ${SPRING} both;
}
.hm-char-slot canvas {
  position: absolute;
  left: -30%;
  top: -40%;
  width: 160%;
  height: 160%;
  pointer-events: none;
}
/* Hemo-chan's dialogue card (.hm-phrase) and dream bubble are styled by hemoCharacter.ts. */
.hm-word-col {
  position: relative;
  display: inline-flex;
  flex-direction: column;
  align-items: center;
}
.hm-kana-slot {
  position: absolute;
  top: -21px;
  left: 50%;
  transform: translateX(-50%);
  width: 82px;
  height: 26px;
  z-index: 6;
  cursor: pointer;
  animation: hm-kana-enter 560ms ${SPRING} 260ms both;
}
.hm-kana-img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
  animation: hm-kana-float 3.2s ease-in-out 820ms infinite;
}
.hm-letters {
  display: inline-flex;
  align-items: flex-end;
  position: relative;
  z-index: 4;
}
.hm-ch {
  position: relative;
  display: inline-block;
  flex: 0 0 auto;
  height: 58px;
  cursor: pointer;
  margin-left: var(--ml, -6px);
  z-index: var(--zi, 4);
  transform: rotate(var(--rot, 0deg)) translateY(var(--ty, 0px));
  animation: hm-ch-enter 600ms ${SPRING} var(--del, 0ms) both;
}
.hm-ch-img {
  display: block;
  height: 100%;
  width: auto;
  pointer-events: none;
  transform-origin: 50% 82%;
  animation: hm-ch-bob 2.5s ease-in-out var(--bob, 0s) infinite;
}
.hm-ch:hover .hm-ch-img, .hm-kana-slot:hover .hm-kana-img { filter: brightness(1.07); }
.hm-kana-img { pointer-events: none; }
/* Stars that pop out of a tapped letter: fixed to the viewport, gone within a second. */
.hm-burst { position: fixed; left: 0; top: 0; width: 0; height: 0; z-index: 2147483000; pointer-events: none; contain: layout style; }
.hm-burst > * { position: absolute; display: block; will-change: transform, opacity; }
.hm-burst.hm-moon-ripple {
  width: 25px; height: 25px; border: 1px solid #fff8bf; border-radius: 50%;
  box-shadow: 0 0 12px #fff6ad; transform: translate(-50%,-50%);
}
.hm-moon-ripple > svg { inset: 0; }
.hm-burst svg { display: block; width: 100%; height: 100%; overflow: visible; }
/* A tool page's name, stuck on beside the wordmark like a sticker. */
${H} .bs-full .hm-tool-tag {
  position: relative;
  z-index: 9;
  align-self: flex-end;
  margin: 0 0 6px 10px;
  padding: 3px 14px 5px;
  border-radius: 999px;
  font: 700 20px/1.1 var(--hm-display);
  letter-spacing: 0.01em;
  color: var(--hm-cocoa); white-space: nowrap;
  background: ${ENAMEL}; box-shadow: ${PIN_SHADOW};
  transform: rotate(-5deg);
  animation: hm-tag-enter 620ms ${SPRING} 380ms both;
}
.hm-tool-tag::after {
  content: ""; position: absolute; right: -9px; top: -10px; width: 20px; height: 21px; pointer-events: none;
  background: ${SPARKLE} center/contain no-repeat; animation: hm-glint 2.7s ease-in-out infinite;
}
.hm-boing > img, .hm-boing.hm-tool-tag {
  animation: hm-single-boing 480ms ${SPRING} !important;
}
@keyframes hm-tag-enter {
  0%   { opacity: 0; transform: translateY(14px) rotate(-18deg) scale(0.4); }
  60%  { opacity: 1; transform: translateY(-4px) rotate(-2deg) scale(1.1); }
  100% { opacity: 1; transform: rotate(-5deg) scale(1); }
}
@keyframes hm-char-enter {
  0%   { opacity: 0; transform: translate(18px, 12px) scale(0.22) rotate(-22deg); }
  50%  { opacity: 1; transform: translate(-3px, -8px) scale(1.16, 0.86) rotate(6deg); }
  78%  { transform: translate(0, 2px) scale(0.94, 1.07) rotate(-2deg); }
  100% { opacity: 1; transform: translate(0, 0) scale(1) rotate(0deg); }
}
@keyframes hm-kana-enter {
  0%   { opacity: 0; transform: translateX(-50%) translateY(10px) scale(0.4); }
  65%  { opacity: 1; transform: translateX(-50%) translateY(-3px) scale(1.1); }
  100% { opacity: 1; transform: translateX(-50%) translateY(0) scale(1); }
}
@keyframes hm-kana-float {
  0%, 100% { transform: translateY(0px); }
  50%      { transform: translateY(-2.5px); }
}
@keyframes hm-ch-enter {
  0%   { opacity: 0; transform: translateY(20px) scale(0.35, 1.35) rotate(calc(var(--rot, 0deg) * 2.5)); }
  50%  { opacity: 1; transform: translateY(-9px) scale(1.14, 0.86) rotate(calc(var(--rot, 0deg) * 1.2)); }
  78%  { transform: translateY(2px) scale(0.96, 1.05) rotate(var(--rot, 0deg)); }
  100% { opacity: 1; transform: rotate(var(--rot, 0deg)) translateY(var(--ty, 0px)) scale(1); }
}
@keyframes hm-ch-bob {
  0%, 100% { transform: translateY(0px) rotate(0deg); }
  50%      { transform: translateY(-3.5px) rotate(var(--wob, 2deg)); }
}
@keyframes hm-single-boing {
  0%   { transform: scale(1, 1) translateY(0); }
  25%  { transform: scale(1.22, 0.78) translateY(4px); }
  58%  { transform: scale(0.9, 1.15) translateY(-13px) rotate(-6deg); }
  100% { transform: scale(1, 1) translateY(0); }
}

/* ── Phones and tablets ── */
@media (max-width: 1024px) {
  ${H} .bs-full .bs-band { gap: 1.4em; }
}
@media (max-width: 769px) {
  ${H} .bs-full .bs-hero-lead { max-width: 100%; }
  ${H} .bs-full .bg-facts, ${H} .bs-full .rd-status { text-shadow: 0 1px 2px #141126; }
  ${H} .bs-full .bs-hero-lead code { white-space: normal; overflow-wrap: anywhere; }
  ${H} .bs-full .bg-facts { color: var(--hm-cream); }
}
@media (max-width: 640px) {
  ${H} .bs-full .bs-band { padding: 26px 15px !important; margin-inline: -3px; }
  ${H} .bs-full .bs-band::before { inset: -7px; border-image-width: 31px; padding: 13px; }
  ${H} .bs-full .bs-hero-lead { font-size: var(--bs-fs, 15px); line-height: 1.95; }
  ${H} .bs-full .bs-install-inline .bs-command { font-size: .88em; }
  ${H} .bs-full .cl-upgrade-tabs { flex-wrap: wrap; }
  ${H} .bs-full :is(.nb-wrap, .bs-acode, pre.bg-verify-code, .bs-term) { padding: 0.85em 0.9em !important; border-radius: 16px !important; }
  ${H} .bs-full :is(.bs-col-head, .bs-bar-anchor, .bs-row-text) { padding-inline: 0.5em; }
  ${H} .bs-full .cl-entry { padding: 1em !important; overflow-wrap: anywhere; }
  ${H} .bs-full .bs-idea { padding: 0.9em 1em 1em; }
}
@media (max-width: 540px) {
  .hm-char-slot { width: 73px; height: 73px; }
  .hm-ch { height: min(46px, 13vw); }
  .hm-kana-slot { width: 66px; height: 21px; top: -17px; }
  ${H} .bs-full .hm-tool-tag { font-size: min(4.1vw, 17px); padding: 3px 8px 4px; margin-left: 6px; }
  .hemo-logo-wrap:has(.hm-tool-tag) .hm-ch { height: min(42px, 10.6vw); }
}
@media (prefers-reduced-motion: reduce) {
  .hemo-logo-wrap *, .hemo-logo-wrap *::after, .hemo-logo-wrap .hm-boing > img, ${H} .bs-full .bs-stamp::after,
  ${H} .bs-full :is([role="tab"], .bs-install-link)::after, ${H} .bs-full .bs-copy[data-copied] { animation: none !important; }
  ${H} .bs-full :is([role="tab"], .bs-command, .bs-copy, .bs-idea, .bp-why-item, .tp-index-row, .bs-rail-link) { transition: none !important; }
  .hm-cloud-rim .hm-rim-puffs { animation: none !important; }
}
`

const LETTER_SPECS = [
  { id: "b",  idx: 1, del: "70ms",  bob: "0.7s",  rot: "-5deg", ty: "1px",  ml: "0px",  zi: 5, wob: "-2.2deg" },
  { id: "l",  idx: 2, del: "130ms", bob: "1.05s", rot: "3deg",  ty: "3px",  ml: "-7px", zi: 6, wob: "2.4deg"  },
  { id: "o1", idx: 3, del: "190ms", bob: "1.4s",  rot: "-4deg", ty: "0px",  ml: "-8px", zi: 7, wob: "-2.5deg" },
  { id: "o2", idx: 4, del: "250ms", bob: "1.75s", rot: "4deg",  ty: "2px",  ml: "-8px", zi: 6, wob: "2.4deg"  },
  { id: "d",  idx: 5, del: "310ms", bob: "2.1s",  rot: "-3deg", ty: "0px",  ml: "-7px", zi: 5, wob: "-2.2deg" },
] as const

/** Pages without a stamp of their own that still earn a sticker beside the wordmark. */
const PAGE_TAGS: Record<string, string> = { "/changelog": "changelog" }

/* ── Starburst: a tapped letter throws butter, strawberry and sky stars, and a heart or two ── */
const BURST_INKS = [
  ["#ffe08a", "#fff7d6"],
  ["#ff8fb1", "#ffdbe6"],
  ["#a8e0ff", "#e8f7ff"],
] as const
const BURST_SHAPES = {
  twinkle: "M12 .5Q13.6 10.4 23.5 12Q13.6 13.6 12 23.5Q10.4 13.6 .5 12Q10.4 10.4 12 .5Z",
  star: "M12 1.6Q13 1.6 14.1 4.6L15.8 8.6L20.2 9Q23.4 9.3 22.3 11.4L19 14.5L20 18.8Q20.4 22 17.6 20.9L12 17.8L6.4 20.9Q3.6 22 4 18.8L5 14.5L1.7 11.4Q.6 9.3 3.8 9L8.2 8.6L9.9 4.6Q11 1.6 12 1.6Z",
  heart: "M12 21.4C5.4 16.6 1.6 12.8 1.6 8.2 1.6 5.1 4 2.8 7 2.8c2.1 0 4 1.2 5 3.1 1-1.9 2.9-3.1 5-3.1 3 0 5.4 2.3 5.4 5.4 0 4.6-3.8 8.4-10.4 13.2Z",
} as const
type BurstShape = keyof typeof BURST_SHAPES
const BURST_ORDER: readonly BurstShape[] = ["twinkle", "star", "twinkle", "heart", "star", "twinkle", "star", "heart", "twinkle", "star", "twinkle", "star"]

function sticker(shape: BurstShape, fill: string, gleam: string): string {
  const shine = shape === "heart"
    ? `<path d="M6.6 6.2c-1.3.2-2.3 1.2-2.4 2.5" fill="none" stroke="${gleam}" stroke-width="1.8" stroke-linecap="round"/>`
    : `<circle cx="9.6" cy="9.4" r="1.5" fill="${gleam}"/>`
  return `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${BURST_SHAPES[shape]}" fill="${fill}" stroke="#4a2236" stroke-width="1.6" stroke-linejoin="round"/>${shine}</svg>`
}

/** One burst, 8–12 pieces, on spring-damped ballistic arcs; the layer removes itself. */
function burstStars(from: Element, seed: number, jackpot = false): void {
  const box = from.getBoundingClientRect()
  if (!box.width || !box.height) return
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches
  const layer = document.createElement("div")
  layer.className = "hm-burst"
  layer.setAttribute("aria-hidden", "true")
  layer.style.transform = `translate(${box.left + box.width / 2}px, ${box.top + box.height * 0.42}px)`
  let rng = (seed * 2654435761 + Math.floor(performance.now())) >>> 0
  const rand = () => ((rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0) / 4294967296)
  const count = jackpot ? 28 : 8 + Math.floor(rand() * 5)
  // A quick blush ring marks where the pop came from.
  const ring = document.createElement("span")
  ring.style.cssText = "left:-14px;top:-14px;width:28px;height:28px;border-radius:50%;box-shadow:0 0 0 2.5px #fff3f6, 0 0 12px 2px #ff8fb1aa"
  layer.appendChild(ring)
  ring.animate(still
    ? [{ opacity: 0.8 }, { opacity: 0 }]
    : [{ transform: "scale(.25)", opacity: 1 }, { transform: "scale(1.7)", opacity: 0 }],
  { duration: 380, easing: "cubic-bezier(.2,.8,.3,1)", fill: "forwards" })
  for (let i = 0; i < count; i++) {
    const shape = BURST_ORDER[(i + seed) % BURST_ORDER.length]
    const [fill, gleam] = BURST_INKS[(i + seed) % BURST_INKS.length]
    const size = ((shape === "heart" ? 13 : shape === "star" ? 16 : 18) + rand() * 6) * (jackpot ? 1.45 : 1)
    const piece = document.createElement("span")
    piece.style.cssText = `left:${-size / 2}px;top:${-size / 2}px;width:${size}px;height:${size}px;filter:drop-shadow(0 0 4px ${fill}99)`
    piece.innerHTML = sticker(shape, fill, gleam)
    layer.appendChild(piece)
    // Fan upward, never straight down into the page.
    const angle = -Math.PI / 2 + ((i + 0.5) / count - 0.5) * Math.PI * 1.45 + (rand() - 0.5) * 0.3
    const speed = (300 + rand() * 260) * (jackpot ? 1.55 : 1)
    const vx = Math.cos(angle) * speed, vy = Math.sin(angle) * speed
    const drag = 3.1, gravity = 820
    const spin = (rand() - 0.5) * 760
    const duration = 760 + rand() * 340
    const frames: Keyframe[] = []
    for (let f = 0; f <= 14; f++) {
      const u = f / 14, t = u * duration / 1000
      const fall = (1 - Math.exp(-drag * t)) / drag
      const x = still ? Math.cos(angle) * 26 : vx * fall
      const y = still ? Math.sin(angle) * 26 : vy * fall + 0.5 * gravity * t * t * 0.55
      // Pop: overshoot to 1.3, settle at 1, then shrink as it fades.
      const pop = u < 0.12 ? 0.2 + 1.1 * (u / 0.12) : u < 0.26 ? 1.3 - 0.3 * ((u - 0.12) / 0.14) : 1 - 0.55 * Math.max(0, (u - 0.5) / 0.5)
      frames.push({
        transform: `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) rotate(${(still ? 0 : spin * t).toFixed(1)}deg) scale(${(still ? 1 : pop).toFixed(3)})`,
        opacity: u < 0.06 ? u / 0.06 : u > 0.58 ? Math.max(0, 1 - (u - 0.58) / 0.42) : 1,
      })
    }
    piece.animate(frames, { duration, easing: "linear", fill: "forwards", delay: i * 9 })
  }
  document.body.appendChild(layer)
  const animations = layer.getAnimations({ subtree: true })
  void Promise.allSettled(animations.map(a => a.finished)).then(() => layer.remove())
}

function wireBoing(el: HTMLElement, idx: number): void {
  el.addEventListener("click", (e) => {
    e.preventDefault()
    e.stopPropagation()
    el.classList.remove("hm-boing")
    void el.offsetWidth
    el.classList.add("hm-boing")
    playCuteBoing(idx)
    playSfx("pop", idx)
    burstStars(el, idx)
  })
  el.addEventListener("animationend", e => {
    if (e.animationName === "hm-single-boing") el.classList.remove("hm-boing")
  })
}

/** The page's sticker word: a tool's stamp ("GREP" → "grep"), or the page's own name. */
function toolTagFor(host: HTMLElement): string | null {
  const stamp = host.querySelector(".bs-lockup-stamp")?.getAttribute("aria-label")
  if (stamp) return stamp.toLowerCase()
  const path = window.location.pathname.replace(/\/+$/, "") || "/"
  return PAGE_TAGS[path] ?? null
}

interface MountedLogo {
  tag: string | null
  host: HTMLElement
  wrap: HTMLElement
  dispose: () => void
}

/** Letter order and sky gestures belong to this lockup, progress belongs to the whole mode. */
function wireSecrets(wrap: HTMLElement, letters: HTMLElement) {
  let spelled = 0, taps = 0, idol = false
  const events = new AbortController()
  const { signal } = events
  const reset = () => { spelled = taps = 0 }
  const stage = new MutationObserver(reset)
  stage.observe(document.documentElement, { attributes: true, attributeFilter: ["data-rqfx"] })
  window.addEventListener("hemo:idol", event => {
    idol = !!(event as CustomEvent).detail?.active
    if (idol) reset()
  }, { signal })
  const quiet = () => !idol && !document.documentElement.hasAttribute("data-rqfx")
  const motion = matchMedia("(prefers-reduced-motion: reduce)")

  letters.addEventListener("click", e => {
    if (!quiet() || !(e.target instanceof Element)) return
    const ch = e.target.closest(".hm-ch")
    if (!ch) return
    const index = Array.prototype.indexOf.call(letters.children, ch)
    spelled = index === spelled ? spelled + 1 : index === 0 ? 1 : 0
    if (spelled !== LETTER_SPECS.length) return
    spelled = 0
    if (!motion.matches) {
      Array.from(letters.children).forEach((el, i) => {
        el.animate([
          { translate: "0 0", filter: "none" },
          { translate: "0 -11px", filter: `hue-rotate(${i * 72}deg) saturate(1.6) brightness(1.3) drop-shadow(0 0 6px #fff29a)`, offset: 0.28 },
          { translate: "0 3px", offset: 0.6 },
          { translate: "0 0", filter: "none" },
        ], { duration: 760, delay: i * 85, easing: "ease-in-out" })
      })
    }
    burstStars(letters, 5, true)
    window.dispatchEvent(new CustomEvent("hemo:true-name"))
  }, { capture: true, signal })

  document.addEventListener("click", e => {
    if (!quiet() || e.defaultPrevented || !(e.target instanceof Element) ||
        e.target.closest("button,a,input,textarea,select,label,[contenteditable],[role=button],[role=tab],.bs-corner,.bs-lockup,pre,code")) return
    // Match the calm sphere in hemoCloudSky.renderer, with a little forgiveness for parallax and touch.
    const scale = Math.max(1, Math.min(innerWidth / 1280, 1.25))
    const small = innerWidth / scale < 770
    const mx = innerWidth * (small ? 0.74 : 0.607)
    const my = (small ? 48 : 94) * scale
    if (Math.hypot(e.clientX - mx, e.clientY - my) > (small ? 34 : 46) * scale) return
    if (++taps === 3) {
      taps = 0
      window.dispatchEvent(new CustomEvent("hemo:moon-peek"))
      return
    }
    playSfx("pop")
    const ripple = document.createElement("span")
    ripple.className = "hm-burst hm-moon-ripple"
    ripple.setAttribute("aria-hidden", "true")
    ripple.style.left = `${e.clientX}px`
    ripple.style.top = `${e.clientY}px`
    ripple.innerHTML = sticker("twinkle", "#ffe477", "#fff")
    document.body.append(ripple)
    ripple.animate(motion.matches ? [{ opacity: 1 }, { opacity: 0 }] : [
      { transform: "translate(-50%,-50%) scale(.4)", opacity: 1 },
      { transform: "translate(-50%,-50%) scale(2) rotate(30deg)", opacity: 0 },
    ], { duration: 440, easing: "ease-out" }).onfinish = () => ripple.remove()
  }, { signal })

  return () => {
    events.abort()
    stage.disconnect()
    for (const animation of wrap.getAnimations({ subtree: true })) animation.cancel()
    document.querySelectorAll(".hm-burst").forEach(layer => {
      for (const animation of layer.getAnimations({ subtree: true })) animation.cancel()
      layer.remove()
    })
  }
}

function mountHemoLogo(primary: HTMLElement, progress: HemoProgress): MountedLogo {
  primary.classList.add("hemo-lockup-host")
  const wrap = document.createElement("span")
  wrap.className = lockupShown ? "hemo-logo-wrap hm-settled" : "hemo-logo-wrap"
  lockupShown = true
  wrap.setAttribute("role", "group")
  // A double or triple tap on a letter must not select the words around the lockup.
  wrap.addEventListener("mousedown", e => { if (e.detail > 1) e.preventDefault() })
  wrap.addEventListener("selectstart", e => e.preventDefault())
  wrap.addEventListener("dragstart", e => e.preventDefault())
  wrap.setAttribute("aria-label", "Hemo-chan · Blood kawaii logo")

  const charSlot = document.createElement("span")
  charSlot.className = "hm-char-slot"
  charSlot.title = "Hemo-chan!"
  charSlot.setAttribute("role", "button")
  charSlot.setAttribute("aria-label", "Talk to Hemo-chan")
  charSlot.tabIndex = 0
  // On a tool page the lockup is the link home: a tap on Hemo-chan is for Hemo-chan, not the router.
  charSlot.addEventListener("click", e => e.preventDefault())
  charSlot.addEventListener("keydown", e => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault()
      if (!e.repeat) charSlot.click()
    }
  })
  wrap.appendChild(charSlot)

  // ブラッド floats above the five independent letters.
  const wordCol = document.createElement("span")
  wordCol.className = "hm-word-col"

  const kanaSlot = document.createElement("span")
  kanaSlot.className = "hm-kana-slot"
  kanaSlot.innerHTML = `<img class="hm-kana-img" src="${PART_BASE}/kana.webp" alt="" draggable="false" decoding="sync" />`
  wireBoing(kanaSlot, 0)
  wordCol.appendChild(kanaSlot)

  const letters = document.createElement("span")
  letters.className = "hm-letters"
  for (const s of LETTER_SPECS) {
    const ch = document.createElement("span")
    ch.className = "hm-ch"
    ch.style.setProperty("--del", s.del)
    ch.style.setProperty("--bob", s.bob)
    ch.style.setProperty("--rot", s.rot)
    ch.style.setProperty("--ty", s.ty)
    ch.style.setProperty("--ml", s.ml)
    ch.style.setProperty("--zi", String(s.zi))
    ch.style.setProperty("--wob", s.wob)
    ch.innerHTML = `<img class="hm-ch-img" src="${PART_BASE}/${s.id}.webp" alt="" draggable="false" decoding="sync" />`
    wireBoing(ch, s.idx)
    letters.appendChild(ch)
  }
  wordCol.appendChild(letters)
  wrap.appendChild(wordCol)

  const tag = toolTagFor(primary)
  if (tag) {
    const sticker = document.createElement("span")
    sticker.className = "hm-tool-tag"
    sticker.textContent = tag
    sticker.addEventListener("animationend", e => {
      if (e.animationName === "hm-single-boing") sticker.classList.remove("hm-boing")
    })
    sticker.addEventListener("pointerenter", () => {
      sticker.classList.remove("hm-boing")
      void sticker.offsetWidth
      sticker.classList.add("hm-boing")
    })
    wrap.appendChild(sticker)
  }

  primary.appendChild(wrap)
  const character = mountHemoCharacter(charSlot, progress)
  const stopSecrets = wireSecrets(wrap, letters)
  return {
    host: primary,
    tag,
    wrap,
    dispose: () => {
      stopSecrets()
      character.dispose()
      wrap.remove()
      primary.classList.remove("hemo-lockup-host")
    },
  }
}

/**
 * Keeps the Hemo-chan lockup on whatever page is showing. The router swaps whole pages in place
 * (pushState), so a new `.bs-lockup` appears without a reload; one observer and one frame's
 * debounce follow it, and the old character is disposed with its page.
 */
function followLockup(): () => void {
  const progress: HemoProgress = { taps: 0, found: new Set(), crowned: false }
  let logo: MountedLogo | null = null
  let frame = 0
  const sync = () => {
    if (frame) { cancelAnimationFrame(frame); frame = 0 }
    const primary = document.querySelector<HTMLElement>(".bs-lockup")
    if (primary && logo?.host === primary && logo.wrap.isConnected && logo.tag === toolTagFor(primary)) return
    logo?.dispose()
    logo = primary ? mountHemoLogo(primary, progress) : null
  }
  const schedule = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; sync() }) }
  sync()
  // A page swap remounts in the same microtask as the router's DOM write, before anything paints,
  // so the new page never shows a frame of the plain wordmark or a half-built lockup.
  const observer = new MutationObserver(() => {
    const primary = document.querySelector<HTMLElement>(".bs-lockup")
    if (primary && (logo?.host !== primary || !logo.wrap.isConnected)) sync()
    else schedule()
  })
  observer.observe(document.body, { childList: true, subtree: true })
  window.addEventListener("popstate", schedule)
  return () => {
    observer.disconnect()
    window.removeEventListener("popstate", schedule)
    if (frame) cancelAnimationFrame(frame)
    frame = 0
    logo?.dispose()
    logo = null
  }
}

/* ── Living cloud rims ──
 * The scallops are a dashed stroke of zero-length round-capped dashes laid on a rounded
 * outline: each dash is a puff. pathLength makes the outline exactly N puffs long, so a
 * dashoffset of -1 per loop rolls the ring one puff clockwise with no seam. An outer ring
 * a stroke wider, in the ink colour, outlines the union; a third copy is the drop shadow.
 */
interface RimLook {
  /** How far the puffs reach past the element's padding box (the old ::before inset). */
  out: number
  /** Puff radius and spacing along the outline, in CSS px. */
  puff: number
  gap: number
  /** Outline radius; "pill" makes a stadium. */
  corner: number | "pill"
  ink: string
  weight: number
  fill: string
  drop: number
  dropInk: string
  /** Seconds for the ring to advance one puff. */
  loop: number
}
const RIM_TARGETS: readonly { selector: string; look: (narrow: boolean) => RimLook }[] = [
  {
    selector: ".bs-full .bs-band-first",
    look: narrow => narrow
      ? { out: 7, puff: 14, gap: 24, corner: 18, ink: "#ffe6ee", weight: 2.5, fill: "#1d1730", drop: 5, dropInk: "#0c0917", loop: 3 }
      : { out: 10, puff: 19, gap: 33, corner: 26, ink: "#ffe6ee", weight: 2.7, fill: "#1d1730", drop: 6, dropInk: "#0c0917", loop: 3.6 },
  },
  {
    selector: ".bs-full .bs-install-bar + .bs-command, .bs-full .bs-install-bar + .rd-slot .bs-command",
    look: () => ({ out: 6, puff: 8.5, gap: 14.5, corner: "pill", ink: "#ffe6ee", weight: 2.2, fill: "#221b38", drop: 4, dropInk: "#130b1c", loop: 2.2 }),
  },
]

const SVG_NS = "http://www.w3.org/2000/svg"

/** Clockwise rounded rectangle from the top-left straight; returns d and its length. */
function roundedOutline(x0: number, y0: number, x1: number, y1: number, r: number): { d: string; length: number } {
  const w = x1 - x0, h = y1 - y0
  r = Math.max(0, Math.min(r, w / 2, h / 2))
  const f = (n: number) => n.toFixed(2)
  const d = `M${f(x0 + r)} ${f(y0)}H${f(x1 - r)}A${f(r)} ${f(r)} 0 0 1 ${f(x1)} ${f(y0 + r)}V${f(y1 - r)}A${f(r)} ${f(r)} 0 0 1 ${f(x1 - r)} ${f(y1)}H${f(x0 + r)}A${f(r)} ${f(r)} 0 0 1 ${f(x0)} ${f(y1 - r)}V${f(y0 + r)}A${f(r)} ${f(r)} 0 0 1 ${f(x0 + r)} ${f(y0)}Z`
  return { d, length: 2 * (w - 2 * r) + 2 * (h - 2 * r) + 2 * Math.PI * r }
}

function mountRim(el: HTMLElement, look: (narrow: boolean) => RimLook): () => void {
  const svg = document.createElementNS(SVG_NS, "svg")
  svg.setAttribute("class", "hm-cloud-rim")
  svg.setAttribute("aria-hidden", "true")
  const layers = ["shadow", "ink", "fill"].map(role => {
    const g = document.createElementNS(SVG_NS, "g")
    const body = document.createElementNS(SVG_NS, "path")
    const puffs = document.createElementNS(SVG_NS, "path")
    puffs.setAttribute("class", "hm-rim-puffs")
    puffs.setAttribute("fill", "none")
    g.append(body, puffs)
    svg.appendChild(g)
    return { role, g, body, puffs }
  })
  let key = ""
  const fit = () => {
    const width = el.clientWidth, height = el.clientHeight
    const narrow = innerWidth <= 640
    const next = `${width}x${height}:${narrow}`
    if (!width || !height || next === key) return
    key = next
    const L = look(narrow)
    const reach = L.puff + L.weight
    const W = width + 2 * L.out, H = height + 2 * L.out
    const corner = L.corner === "pill" ? H / 2 : L.corner
    const { d, length } = roundedOutline(reach, reach, W - reach, H - reach, corner)
    const count = Math.max(6, Math.round(length / L.gap))
    svg.style.setProperty("--rim-out", String(L.out))
    svg.style.setProperty("--rim-loop", `${L.loop}s`)
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`)
    for (const { role, g, body, puffs } of layers) {
      const colour = role === "shadow" ? L.dropInk : role === "ink" ? L.ink : L.fill
      const grow = role === "fill" ? 0 : L.weight
      g.setAttribute("transform", role === "shadow" ? `translate(0 ${L.drop})` : "")
      for (const p of [body, puffs]) p.setAttribute("d", d)
      body.setAttribute("fill", colour)
      body.setAttribute("stroke", colour)
      body.setAttribute("stroke-width", String(2 * grow + 0.01))
      puffs.setAttribute("stroke", colour)
      puffs.setAttribute("stroke-width", String(2 * (L.puff + grow)))
      puffs.setAttribute("pathLength", String(count))
    }
  }
  el.classList.add("hm-rimmed")
  el.appendChild(svg)
  const sizes = new ResizeObserver(fit)
  sizes.observe(el)
  fit()
  return () => {
    sizes.disconnect()
    svg.remove()
    el.classList.remove("hm-rimmed")
  }
}

/** Follows the router like the lockup does: one rim per hero card and install capsule. */
function followCloudRims(): () => void {
  const rims = new Map<HTMLElement, { svg: Element | null; dispose: () => void }>()
  let frame = 0
  const sync = () => {
    frame = 0
    const want = new Map<HTMLElement, (typeof RIM_TARGETS)[number]>()
    for (const target of RIM_TARGETS) {
      for (const el of document.querySelectorAll<HTMLElement>(target.selector)) want.set(el, target)
    }
    for (const [el, rim] of rims) {
      if (!want.has(el) || !el.isConnected || !rim.svg?.isConnected) {
        rim.dispose()
        rims.delete(el)
      }
    }
    for (const [el, target] of want) {
      if (rims.has(el)) continue
      const dispose = mountRim(el, target.look)
      rims.set(el, { svg: el.querySelector(":scope > .hm-cloud-rim"), dispose })
    }
  }
  const schedule = () => { if (!frame) frame = requestAnimationFrame(sync) }
  sync()
  const observer = new MutationObserver(schedule)
  observer.observe(document.body, { childList: true, subtree: true })
  window.addEventListener("resize", schedule)
  return () => {
    observer.disconnect()
    window.removeEventListener("resize", schedule)
    if (frame) cancelAnimationFrame(frame)
    frame = 0
    for (const rim of rims.values()) rim.dispose()
    rims.clear()
  }
}

// Match the shader's 420ms smoothstep in both directions, including teardown.
function setSkyMode(on: boolean) {
  const sheet = document.querySelector(".blood-sheet")
  const from = sheet && getComputedStyle(sheet).backgroundColor
  if (on) document.documentElement.dataset.hemoMode = "1"
  else delete document.documentElement.dataset.hemoMode
  if (sheet && from && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    sheet.animate([{ backgroundColor: from }, {}], { duration: 420, easing: "cubic-bezier(.333,0,.667,1)" })
  }
}

export function activateHemoKawaiiMode(): void {
  if (typeof document === "undefined" || isHemoKawaiiActive()) return
  const fonts = hemoFonts()
  for (const face of fonts) document.fonts.add(face)
  const style = document.createElement("style")
  style.id = STYLE_ID
  style.textContent = HEMO_STYLE_CSS
  document.head.appendChild(style)
  setSkyMode(true)
  const stopFollowing = followLockup()
  const stopRims = followCloudRims()
  // One captive sticker sits on each live page's first card (hemoCaptives.ts).
  mountHemoCaptives()
  // A rapid second run can finish while this chunk is in flight. Only the style
  // that requested it can mount it; its successor owns a different context.
  let stopSky: (() => void) | undefined
  void import("./hemoCloudSky").then(({ mountCloudSky }) => {
    if (style.isConnected && isHemoKawaiiActive()) stopSky = mountCloudSky()
  }).catch(error => console.warn("Midnight sky unavailable", error))
  // The style owns this session, even if the lab reloads the module between runs.
  style.addEventListener("hemo:dispose", () => {
    stopSky?.()
    stopFollowing()
    stopRims()
    disposeHemoCaptives()
    lockupShown = false
    for (const face of fonts) document.fonts.delete(face)
  }, { once: true })
}

export function deactivateHemoKawaiiMode(): void {
  if (!isHemoKawaiiActive()) return
  const style = document.getElementById(STYLE_ID)
  style?.dispatchEvent(new Event("hemo:dispose"))
  setSkyMode(false)
  style?.remove()
}
