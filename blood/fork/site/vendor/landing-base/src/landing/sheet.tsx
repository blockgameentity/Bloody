/**
 * The printed sheet's shared material: the ink filter and the two layers of grain every page
 * sits under, the drop and the BLOOD lockup, and the kinetic energy that couples the sheet's
 * moving parts (a wave of bars stirs the hero's ink water), and the footer with its colophon.
 */

import { type CSSProperties, useSyncExternalStore } from "react"
import { isSfxMuted, subscribeSfx, toggleSfxMuted } from "./bloodSfx"
import { GROOVE_BPM } from "./grooveSynth"
import { BGREP_LAUNCH } from "./launchMode"

/* ------------------------------------------------------------------ one sheet, one ink medium */

// Anything that moves ink on the sheet (a benchmark tab flip, a wave of bars) adds an impulse
// here; the hero's ink water reads the decayed energy and lifts a little around the drop, so the
// page answers as one physical thing. No React state, no allocation.
const SHEET_TAU = 0.6 // s
let sheetE = 0
let sheetAt = 0

/** The sheet's kinetic energy in [0, 1], decaying with τ = 0.6 s. 0 at rest. */
export function getSheetKineticEnergy(): number {
  if (sheetE === 0 || typeof performance === "undefined") return 0
  const now = performance.now()
  sheetE *= Math.exp(-(now - sheetAt) / 1000 / SHEET_TAU)
  sheetAt = now
  if (sheetE < 1e-4) sheetE = 0
  return sheetE
}

/** Stir the sheet: energy saturates smoothly toward 1. */
export function addSheetKineticImpulse(amount: number): void {
  const e = getSheetKineticEnergy()
  sheetE = e + (1 - e) * Math.max(0, Math.min(1, amount))
  sheetAt = typeof performance === "undefined" ? 0 : performance.now()
}

/* ------------------------------------------------------------------ ink and grain */

/**
 * Printed, not rendered (blood-lang.org's own material): `#bs-ink` wobbles the edges of the
 * drop and the wordmark a pixel or two, fixed to the page, and two fixed layers of grain sit over everything,
 * specks of worn ink (multiply) and the tooth of the paper (screen). The router mounts it once,
 * around every page.
 */
/** The noise seeds of the four cuts of a stamp's edge. */
const STAMP_CUTS = [7, 19, 31, 43] as const

export function SheetInk() {
  return (
    <>
      <svg width={0} height={0} className="bs-ink-defs" aria-hidden="true">
        <filter id="bs-ink" x="-6%" y="-6%" width="112%" height="112%" colorInterpolationFilters="sRGB">
          <feTurbulence type="fractalNoise" baseFrequency="0.025 0.0325" numOctaves={2} seed={3} result="n" />
          <feDisplacementMap in="SourceGraphic" in2="n" scale={1.9} xChannelSelector="R" yChannelSelector="G" />
        </filter>
        {/* A stamp's edge (landing.css's .bs-stamp and .bs-mark): the same wobble cut for a block
            one line of type tall. It wears the crimson behind the type and never the type. Four
            cuts, so neighbouring stamps differ. */}
        {STAMP_CUTS.map((seed, i) => (
          <filter key={seed} id={`bs-stamp-ink${i ? `-${i + 1}` : ""}`} x="-12%" y="-25%" width="124%" height="150%" colorInterpolationFilters="sRGB">
            <feTurbulence type="fractalNoise" baseFrequency="0.055 0.085" numOctaves={2} seed={seed} result="n" />
            <feDisplacementMap in="SourceGraphic" in2="n" scale={3.4} xChannelSelector="R" yChannelSelector="G" />
          </filter>
        ))}
      </svg>
      <div className="bs-ink-grain" aria-hidden="true" />
      <div className="bs-ink-grain bs-ink-paper" aria-hidden="true" />
    </>
  )
}

/* ------------------------------------------------------------------ the drop and the lockup */

// The drop's ink box in its own units: a 158 bulb (centre 512, 590.02) under a 20 tip
// (centre 512, 317.48), so the ink runs from 297.48 to 748.02: 316 wide and 450.54 tall.
const DROP_W = 316
const DROP_H = 450.54
const DROP_BOX = `354 297.48 ${DROP_W} ${DROP_H}`
// blood-lang.org's drop: one solid shape, the two flanks tangent to the rounded tip and to the bulb.
const DROP_PATH = "M 494.75 307.36 A 20 20 0 0 1 529.25 307.36 L 648.24 510 A 158 158 0 1 1 375.76 510 Z"

/** The Blood drop, one solid shape, its box exactly its ink. Colored by `currentColor`. */
export function BloodDrop({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox={DROP_BOX} fill="currentColor" aria-hidden="true">
      <path d={DROP_PATH} />
    </svg>
  )
}

/**
 * The arrow after a link that leaves the page ("github", "bgrep details"). It is drawn, not set:
 * the face's own ↗ is tall and thin beside its letters. Its ink is as tall as a lowercase x and
 * stands on the baseline (landing.css sizes and seats it), in the link's colour.
 */
export function OutArrow() {
  return (
    <svg className="bs-out" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth={1.5} strokeLinecap="square" strokeLinejoin="miter" aria-hidden="true">
      <path d="M2.25 9.75 9.5 2.5" vectorEffect="non-scaling-stroke" />
      <path d="M4.25 2.25H9.75V7.75" vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

// Anton ink metrics at 404 px (canvas measureText): [advance, ink left, ink right]; cap height
// 347.19. Every word takes the horizontal stretch that sets BLOOD 1000 wide, so they share their
// letterforms, and each SVG box is exactly its ink: cap top to baseline, first stem to last. The
// public build carries only the six words of the shipped tools.
type Word = "BLOOD" | "GREP" | "CSV" | "TOKEN" | "DU" | "FD" | "JQ" | "AWK" | "TOML" | "DIFF" | "1BRC"
/** The words a tool page stamps beside BLOOD. */
export type StampWord = Exclude<Word, "BLOOD">
const ANTON: Partial<Record<Word, readonly [number, number, number]>> = BGREP_LAUNCH
  ? {
      BLOOD: [946.09, 15.39, 933.07],
      GREP: [745.47, 12.63, 738.96],
      FD: [360.4, 15.39, 347.38],
      DU: [390.59, 15.39, 379.34],
      JQ: [387.82, 7.5, 380.72],
      AWK: [668.93, 5.92, 672.48],
    }
  : {
      BLOOD: [946.09, 15.39, 933.07],
      GREP: [745.47, 12.63, 738.96],
      CSV: [567.53, 12.63, 562.8],
      TOKEN: [914.52, 3.95, 899.14],
      DU: [390.59, 15.39, 379.34],
      FD: [360.4, 15.39, 347.38],
      JQ: [387.82, 7.5, 380.72],
      AWK: [668.93, 5.92, 672.48],
      TOML: [818.26, 3.95, 813.92],
      DIFF: [613.1, 15.39, 606.2],
      "1BRC": [710.95, 4.93, 703.25],
    }
const STRETCH = 1000 / ANTON.BLOOD![0]
const CAP = 347.19
const metric = (word: Word) => ANTON[word] ?? ANTON.BLOOD!
const inkWidth = (word: Word) => (metric(word)[2] - metric(word)[1]) * STRETCH

function InkWord({ text }: { text: Word }) {
  const [adv, l] = metric(text)
  const w = inkWidth(text)
  return (
    <svg className="bs-lockup-word" viewBox={`${l * STRETCH} 0 ${w} ${CAP}`} style={{ aspectRatio: `${w} / ${CAP}` }} preserveAspectRatio="none" aria-hidden="true">
      <text x={0} y={CAP} textLength={adv * STRETCH} lengthAdjust="spacingAndGlyphs" fontSize={404} fill="currentColor">{text}</text>
    </svg>
  )
}

const STAMP_PAD_X = 52
const STAMP_PAD_Y = 34
const STAMP_H = CAP + STAMP_PAD_Y * 2
const stampWidth = (word: StampWord) => inkWidth(word) + STAMP_PAD_X * 2

/** A chop-stamp: one block of ink with the tool's word knocked out of it, so the paper shows through. */
function Stamp({ word }: { word: StampWord }) {
  const [adv, l] = metric(word)
  const w = stampWidth(word)
  const x = l * STRETCH - STAMP_PAD_X
  const mask = `bs-${word.toLowerCase()}-knockout`
  return (
    <svg
      className="bs-lockup-word bs-lockup-stamp"
      viewBox={`${x} ${-STAMP_PAD_Y} ${w} ${STAMP_H}`}
      style={{ aspectRatio: `${w} / ${STAMP_H}` }}
      preserveAspectRatio="none"
      role="img"
      aria-label={word}
    >
      <defs>
        <mask id={mask}>
          <rect x={x} y={-STAMP_PAD_Y} width={w} height={STAMP_H} fill="#fff" />
          <text x={0} y={CAP} textLength={adv * STRETCH} lengthAdjust="spacingAndGlyphs" fontSize={404} fill="#000">{word}</text>
        </mask>
      </defs>
      <rect x={x} y={-STAMP_PAD_Y} width={w} height={STAMP_H} rx={4} fill="currentColor" mask={`url(#${mask})`} />
    </svg>
  )
}

// The lockup's width in cap heights, from the same proportions landing.css gives its parts
// (.bs-lockup-drop, .bs-lockup-stamp), so a narrow screen can scale the whole lockup to fit.
const MARK_CAPS = DROP_W / DROP_H + 0.2 + inkWidth("BLOOD") / CAP
const stampCaps = (word: StampWord) => 0.24 + (stampWidth(word) / STAMP_H) * 1.19586

/**
 * The lockup every page hangs on its text edge: the drop, BLOOD, and on a tool page its stamp
 * (GREP, FD, DU, JQ, AWK, and more in dev), one ink. `--bs-cap` (landing.css) is BLOOD's cap height, and the drop
 * is exactly as tall: its tip on the cap line, its bulb on the baseline. The stamp's block stands
 * a pad taller than the caps it holds. With `href` BLOOD links home. The drop never does: it is
 * the one thing on the sheet to press. It dips under the press (landing.css), and where the ink
 * water lies behind the lockup (InkFieldBg, which watches for a press on .bs-lockup-drop) the
 * press pushes the water out from the drop.
 */
/** The repository and community links shared by the corner nav and the footer. */
const REPO_URL = "https://github.com/anomalyco/blood"
const DISCORD_URL = "https://discord.gg/blood-lang"

/**
 * Whisper-subtle top-right utility: on a subpage the blood drop back to "/", then a direct link
 * to the changelog, a hairline, and the sound toggle. Under the speaker sits the groove's tempo,
 * a dot and a number that show only while the arrow-key groove is playing (landing.css,
 * html[data-groove]).
 */
function SheetCorner({ homeHref }: { homeHref?: string }) {
  const muted = useSyncExternalStore(subscribeSfx, isSfxMuted, () => false)

  return (
    <div className="bs-corner">
      {homeHref && (
        <a className="bs-corner-btn bs-corner-drop" href={homeHref} aria-label="Back to Blood" title="blood-lang.org">
          <svg viewBox={DROP_BOX} width={11} height={15} fill="currentColor" aria-hidden="true">
            <path d={DROP_PATH} />
          </svg>
        </a>
      )}
      <a className="bs-corner-btn bs-corner-link" href="./changelog">changelog</a>
      <span className="bs-corner-rule" aria-hidden="true" />
      <button
        type="button"
        className="bs-corner-btn"
        data-muted={muted ? "" : undefined}
        aria-label={muted ? "Unmute sound effects" : "Mute sound effects"}
        aria-pressed={!muted}
        title={muted ? "Sound off (click to enable)" : "Sound on (click to mute)"}
        onClick={() => { toggleSfxMuted() }}
      >
        <svg viewBox="0 0 16 16" width={15} height={15} fill="none" stroke="currentColor" strokeWidth={1.35} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M2.5 6.2h2.6L8.5 3.4v9.2L5.1 9.8H2.5z" />
          {muted ? (
            <path d="M11 6.2l3 3.6M14 6.2l-3 3.6" />
          ) : (
            <>
              <path d="M10.8 5.9a2.8 2.8 0 0 1 0 4.2" />
              <path d="M12.7 4.2a5.2 5.2 0 0 1 0 7.6" />
            </>
          )}
        </svg>
      </button>
      <span className="bs-corner-groove" aria-hidden="true">{GROOVE_BPM}</span>
    </div>
  )
}

export function BloodLockup({ stamp, href }: { stamp?: StampWord; href?: string }) {
  const mark = <InkWord text="BLOOD" />
  const caps = MARK_CAPS + (stamp ? stampCaps(stamp) : 0)
  const style = { "--bs-lockup-caps": caps.toFixed(3) } as CSSProperties
  return (
    <>
      <SheetCorner homeHref={href} />
      {href ? (
        <a className="bs-lockup" data-linked="" href={href} aria-label="Back to Blood" title="blood-lang.org" style={style}>
          <BloodDrop className="bs-lockup-drop" />
          <span className="bs-lockup-mark" aria-hidden="true">{mark}</span>
          {stamp && <Stamp word={stamp} />}
        </a>
      ) : (
        <div className="bs-lockup" style={style}>
          <BloodDrop className="bs-lockup-drop" />
          <span className="bs-lockup-mark" role="img" aria-label="Blood">{mark}</span>
          {stamp && <Stamp word={stamp} />}
        </div>
      )}
    </>
  )
}

/* ------------------------------------------------------------------ the footer */

/**
 * The footer of every page: the signature, the copyright line, and under it the colophon, which
 * names the Blood module that drives the page's motion. The home page has nowhere to go back to.
 */
export function SheetFooter({ home: _home = false }: { home?: boolean }) {
  return (
    <footer className="bs-footer">
      <div className="bs-copyright">
        <a className="bs-sig-link" href="https://anoma.ly" aria-label="Anomaly">
          <span className="bs-sig-mark" aria-hidden="true" />
        </a>
        <p className="bs-colophon">
          ©2026 <a href="https://anoma.ly">anomaly</a> · <a href="./changelog">changelog</a> · <a href={REPO_URL} target="_blank" rel="noopener">github</a> · <a href={DISCORD_URL} target="_blank" rel="noopener">discord</a> · <a href="./llms.txt">llms.txt</a>
        </p>
      </div>
    </footer>
  )
}