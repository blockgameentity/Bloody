/**
 * The chart as the groove's rack. At full bloom (bloodGroove.ts, stage 2) a benchmark chart
 * stops being a table of measurements and becomes the kit's meters: six stems where the six
 * workloads were, their hit counts and levels turning on the same digit wheels, and the bars
 * (VoidBarsCanvas, `viz`) following the sound. It is a TabSpec like any other, so every word
 * sweeps in place on the way in, and the real rows sweep back the moment the music stops.
 *
 * The Requiem's stage (requiemStageFx.ts) also sings over it: from the lock-in to the return the
 * rows, the column heads and the caption turn into the Blood liturgy (`chantRack`), one rite per
 * act, louder every act. On the live pages that is the rack's words; in the audition lab (no
 * groove in bloom) it is the real chart's words, its bars and numbers untouched. Every line fits
 * its column (20 characters for a row, 9 for a narrow head, 45 for the caption), so nothing reflows.
 *
 * Run #2 (the anime encore) sings the same rites in the `idol` voice: HEMO-CHAN · IDOL MODE ·
 * SING IT LOUD from the first bar to the last chorus, and then, at the freeze, the rows wake up
 * (WAIT... · SOMETHING'S WRONG · WAKE UP · BLOOD RUNS DEEP) as the wipe takes the page back.
 */

import { useMemo, useSyncExternalStore } from "react"
import type { RowSpec, TabSpec } from "./BenchCharts"
import { type GrooveFrame, grooveFrame, grooveRestFrame, subscribeGroove } from "./bloodGroove"
import { GROOVE_BPM } from "./grooveSynth"

/* ------------------------------------------------------------------ the liturgy */

/** One act's words, in Requiem order: lock-in to the return. */
export type Rite = "lockin" | "awake" | "choir" | "storm" | "overdrive" | "apocalypse" | "hush"

interface Liturgy {
  /** Six rows, 20 characters at most (the label column is 20ch). */
  rows: readonly string[]
  /** workload, gain (14ch), blood (9ch), rival (9ch), and the head over the bar's rival end. */
  cols: readonly [string, string, string, string, string]
  /** The caption, 45 characters at most (null: the kit's own). */
  foot: string | null
}

const LITURGY: Record<Rite, Liturgy> = {
  // Bars 0..3: the kit, crisp. (On a live page the rack already prints the song's own stems.)
  lockin: {
    rows: ["kick", "sub", "snare", "synth", "hat", "ink"],
    cols: ["channel", "played", "level", "peak", "peak (100%)"],
    foot: null,
  },
  // Bars 4..7: the compiler wakes.
  awake: {
    rows: ["zero unsafe", "no gc", "proved bounds", "typed effects", "dropped once", "the store remembers"],
    cols: ["rite", "sworn", "blood", "unsafe", "unsafe (0%)"],
    foot: "the rite begins · zero unsafe · no gc",
  },
  // Bars 8..11: the choir sings it whole, the chant running down the rows two to a line of verse.
  choir: {
    rows: ["BLOOD FOR THE", "BLOOD GOD", "SKULLS FOR THE", "SKULL THRONE", "0 UNSAFE · 0 MERCY", "NO GARBAGE COLLECTOR"],
    cols: ["LITURGY", "SUNG", "BLOOD", "HERESY", "HERESY (0%)"],
    foot: "BLOOD FOR THE BLOOD GOD · 0 UNSAFE",
  },
  // Bars 12..13: the storm.
  storm: {
    rows: ["BLOOD FOR THE", "BLOOD GOD", "BORROW CHECKER WEEPS", "ALL MEMORY RECLAIMED", "FORGED IN SAFE BLOOD", "BLOOD IN · BLOOD OUT"],
    cols: ["THE CHANT", "OFFERED", "BLOOD", "MERCY", "MERCY (0%)"],
    foot: "SKULLS FOR THE SKULL THRONE · NO GC",
  },
  // Bars 14..15: overdrive.
  overdrive: {
    rows: ["BLOOD FOR THE", "BLOOD GOD", "EVERY VALUE DROPPED", "PROVED AT COMPILE", "0 UNSAFE·100% BLOOD", "NO GC · NO MERCY"],
    cols: ["THE CHANT", "OFFERED", "BLOOD", "MERCY", "MERCY (0%)"],
    foot: "BLOOD IN · BLOOD OUT · EVERY VALUE DROPPED",
  },
  // Bars 16..17: the apocalypse.
  apocalypse: {
    rows: ["BLOOD FOR THE", "BLOOD GOD", "SKULLS FOR THE", "SKULL THRONE", "BLOOD BLOOD BLOOD", "BLOOD BLOOD BLOOD!"],
    cols: ["BLOOD", "BLOOD", "BLOOD", "BLOOD", "BLOOD (100%)"],
    foot: "BLOOD FOR THE BLOOD GOD · BLOOD · BLOOD",
  },
  // Bars 18..19: the freeze and the return, in a whisper.
  hush: {
    rows: ["SILENCE IN THE NAVE", "HOLD YOUR BREATH", "ALL DROPS RETURN", "CONVERGENCE", "WAIT FOR IT...", "BLOOD"],
    cols: ["silence", "held", "breath", "nave", "nave (still)"],
    foot: "silence in the nave · hold your breath",
  },
}

/**
 * The encore's voice (Run #2): every rite a happier one, bars 0..17 an idol's stage, and the hush
 * (bars 18..19) the dark turn back to the serious sheet.
 */
const IDOL_COLS: Liturgy["cols"] = ["IDOL MODE", "CHEERS", "KAWAII", "SUGOI", "SUGOI (100%)"]
const IDOL_LITURGY: Record<Rite, Liturgy> = {
  lockin: {
    rows: ["HEMO-CHAN", "IDOL MODE", "SING IT LOUD", "SO CUTE ♥", "ZERO UNSAFE ♥", "♪ ON STAGE ♪"],
    cols: ["idol", "cheers", "kawaii", "sugoi", "sugoi (100%)"],
    foot: "♪ hemo-chan · idol mode · on stage ♪",
  },
  awake: {
    rows: ["READY? ♥", "HEMO-CHAN", "IDOL MODE", "SING IT LOUD", "SO CUTE ♥", "ZERO UNSAFE ♥"],
    cols: ["idol", "cheers", "kawaii", "sugoi", "sugoi (100%)"],
    foot: "ready, set... HEMO-CHAN! ♥ zero unsafe",
  },
  choir: {
    rows: ["HEMO-CHAN", "IDOL MODE", "SING IT LOUD", "SO CUTE ♥", "ZERO UNSAFE ♥", "BLOOD IS KAWAII ♥"],
    cols: IDOL_COLS,
    foot: "♥ HEMO-CHAN · IDOL MODE · SING IT LOUD ♥",
  },
  storm: {
    rows: ["GUITAR SOLO ★", "HEMO-CHAN", "SHRED IT CUTE", "IDOL MODE", "SO CUTE ♥", "ZERO UNSAFE ♥"],
    cols: IDOL_COLS,
    foot: "★ guitar solo · hemo-chan · so cute ★",
  },
  overdrive: {
    rows: ["KEY CHANGE ★", "HEMO-CHAN", "IDOL MODE", "SING IT LOUD", "SO CUTE ♥♥", "ZERO UNSAFE ♥"],
    cols: IDOL_COLS,
    foot: "★ KEY CHANGE · HEMO-CHAN · SING IT LOUD ★",
  },
  apocalypse: {
    rows: ["HEMO-CHAN!!", "IDOL MODE!!", "SING IT LOUD!!", "SO CUTE ♥♥♥", "ZERO UNSAFE ♥♥", "SUPREMACY ★"],
    cols: ["HEMO-CHAN", "CHEERS", "KAWAII", "SUGOI", "SUGOI (100%)"],
    foot: "♥ HEMO-CHAN SUPREMACY · ZERO UNSAFE ♥",
  },
  // Bars 18..19: the cheer dies, and the rows wake up.
  hush: {
    rows: ["WAIT...", "SOMETHING'S WRONG", "WAKE UP", "BLOOD RUNS DEEP", "IT WAS NEVER CUTE", "BLOOD"],
    cols: ["wait", "wrong", "wake", "deep", "deep (dark)"],
    foot: "wait... something's wrong · wake up",
  },
}

/** Which liturgy the stage sings: the Requiem's (Run #1) or the anime encore's idol stage (Run #2). */
export type ChantMode = "requiem" | "idol"
const LITURGIES: Record<ChantMode, Record<Rite, Liturgy>> = { requiem: LITURGY, idol: IDOL_LITURGY }

/** What the stage is singing: the rite, the song's tempo for the lock-in's last row, and in whose voice. */
interface Chant { rite: Rite; bpm: number; mode: ChantMode }
let chant: Chant | null = null
const chantWatchers = new Set<() => void>()
const subscribeChant = (fn: () => void) => { chantWatchers.add(fn); return () => { chantWatchers.delete(fn) } }
const chantNow = () => chant
const noChant = () => null

/**
 * Sing `rite` over every chart on the page in `mode`'s voice, or (null) give the charts their own
 * words back.
 */
export function chantRack(rite: Rite | null, bpm = GROOVE_BPM, mode: ChantMode = "requiem"): void {
  if ((rite ?? null) === (chant?.rite ?? null) && (!rite || (chant?.bpm === bpm && chant.mode === mode))) return
  chant = rite ? { rite, bpm, mode } : null
  for (const fn of chantWatchers) fn()
}

/* ------------------------------------------------------------------ the rack */

/** The rack's rows: the song's five stems over this bar, then the mix the page itself is. */
const bpmOf = (frame: GrooveFrame) => frame.bpm ?? GROOVE_BPM
const labels = (frame: GrooveFrame): readonly string[] => frame.rack ?? [
  ...frame.stems,
  `ink · ${bpmOf(frame)} bpm`,
]

function rackRows(frame: GrooveFrame, count: number, sung: readonly string[] | null): RowSpec[] {
  return (sung ?? labels(frame)).slice(0, count).map((label, i) => ({
    label,
    // The bars are driven by the live meters; this is only where they stand before the canvas is up.
    frac: Math.max(0.02, (frame.levels[i] ?? 0) / 100),
    gain: { n: frame.hits[i] ?? 0, d: 0, suffix: frame.rack ? (i === 4 ? " rung" : i === 5 ? " beats" : " sung") : i === 5 ? " bars" : " hits" },
    bloodVal: { n: frame.levels[i] ?? 0, d: 0, suffix: " %" },
    rivalVal: { n: frame.peaks[i] ?? 0, d: 0, suffix: " %" },
  }))
}

const colsOf = (c: Liturgy["cols"]) => ({ workloadCol: c[0], gainCol: c[1], bloodCol: c[2], rivalCol: c[3], rivalHead: c[4] })

/**
 * The rack to print in place of `base` while the groove is in full bloom, or `base` sung over
 * while the Requiem's stage chants with no groove in bloom (the audition lab); null otherwise.
 */
export function useGrooveRack(base: TabSpec, maxRows = 6): TabSpec | null {
  const frame = useSyncExternalStore(subscribeGroove, grooveFrame, grooveRestFrame)
  const sung = useSyncExternalStore(subscribeChant, chantNow, noChant)
  return useMemo(() => {
    const lit = sung ? LITURGIES[sung.mode][sung.rite] : null
    // The Requiem's lock-in prints the kit's own stems; the idol sings from the first bar.
    const kitOnly = sung?.rite === "lockin" && sung.mode === "requiem"
    if (frame.stage < 2) {
      if (!sung || !lit) return null
      // No rack: the real chart keeps its bars and its numbers, and sings.
      const rows = kitOnly ? [...lit.rows.slice(0, 5), `ink · ${sung.bpm} bpm`] : lit.rows
      return {
        ...base,
        ...colsOf(lit.cols),
        footLeft: lit.foot ?? `kick · sub · snare · ${sung.bpm} bpm`,
        rows: base.rows.map((row, i) => ({ ...row, label: rows[i % rows.length]! })),
      }
    }
    // The live rack: the song's own stems through the lock-in, the liturgy after it.
    const chanting = lit && !kitOnly ? lit : null
    return {
      ...base,
      ...colsOf(chanting?.cols ?? LITURGY.lockin.cols),
      footLeft: chanting?.foot ?? (frame.act ? `${frame.song} · ${frame.act} · ${bpmOf(frame)} bpm` : `${frame.song} · ${bpmOf(frame)} bpm`),
      rows: rackRows(frame, Math.min(6, maxRows), chanting?.rows ?? null),
    }
  }, [frame, sung, base, maxRows])
}