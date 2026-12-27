/**
 * Requiem Run #2: HEMO ANIME OP. 172 BPM, B♭ major / G minor, an original hyper anime-opening anthem
 * played only once the page is already in Hemo-chan Midnight Berry Kawaii Mode. It modulates up a
 * whole step to C major for the last chorus, and its Bar 20 wipe hands the visitor back the
 * dead-serious dark sheet (`requiemStageFx.ts`, encore).
 *
 *   bars -3..-1  leadin      8th   crisp glockenspiel hook + bouncy slap-bass pickups over hi-hat count-in & piano;
 *                                  bar -1 launches an explosive slap-bass octave slide + snare/tom anime fill
 *   bars  0..3   lockin      1x    iconic anime OP intro hook: overdriven guitar + chiptune + synth-brass unison
 *                                  over Royal Road (E♭maj7 → F7 → Dm7 → Gm7), syncopated slap-octave bass & runs
 *   bars  4..7   doubletime  2x    pre-chorus contrast → hyper build: bars 4–5 pull back to a deep half-time
 *                                  sub-drop + slap-bass + celesta/harp + clap groove (Cm7 → Dm7); bars 6–7 ignite
 *                                  palm-muted 16th guitar + 4-on-the-floor build → bar 7 beat 4 TOTAL BAND STOP
 *                                  with one sparkling bell-chord + snare flam + 2-note soaring vocal pickup
 *   bars  8..11  choir       1x    EUPHORIC ANIME CHORUS: monster sub + slap-octave bass on every 8th, soaring
 *                                  call-and-response vocal lead + parallel 3rd harmony + octave sparkle, wide
 *                                  power-chord wall, piano shimmer, brass answers & "la-ahh!" choir
 *   bars 12..13  rain        1x    SHOWSTOPPER BREAKDOWN SOLO: virtuosic syncopated slap-bass solo licks trading
 *                                  with blazing 32nd-note shooting-star synth arpeggios & brass; F♯dim7 → G7 ramp
 *   bars 14..17  rain        2x    SUPERNOVA C-MAJOR KEY-CHANGE FINAL CHORUS: double-kick + punk-anime 2-beat snare,
 *                                  booming sub drops, triumphant brass fanfare counter-melody, stereo harp cascades,
 *                                  soaring lead hitting high G6/C7, ending A♭ → B♭ + 8-tom avalanche
 *   bar  18      freeze      still THE DARK TURN: the band cuts dead; a music box rings the C-major cheer for
 *                                  one beat, then the tape stops, bending down a tritone into a sub-bass
 *                                  drone and a hummed tritone choir (D · G♯), a heartbeat under it
 *   bar  19      return      1x    THE DARK INHALE: a reverse-suck metallic riser, a broken music box falling
 *                                  through tritones a little off pitch, the drone sinking an octave
 *   bars 20..21  verdict     1/4x  THE DARK STINGER: a cathedral sub-boom, an iron bell and a low D Phrygian
 *                                  power chord, then a second, lower toll and a cold metallic tail
 *
 * Dual-layer chest-thumping anime bass engine:
 *   Layer 1 — Deep punchy pitch-gliding sub-bass (46–87 Hz sine + 2nd-harmonic warmth), sidechain-ducked
 *             crisply under every kick so the low-end hits huge and clean.
 *   Layer 2 — High-passed (>98 Hz) snarling slap-funk / picked J-rock bass with a 4 ms metallic string
 *             snap + resonant low-pass envelope sweeping 2400 Hz → 420 Hz on slapped/popped notes.
 * `site/wasm/requiem_seq.blood` is the primary lock-free Blood wasm32 AudioWorklet engine; this file
 * is its WebAudio fallback and mirrors it 1:1.
 */
import { sfxContext } from "./bloodSfx"
import { buildStudioDrumBank, type DrumVoiceId, layerFor, type StudioDrumBank, type StudioDrumConfig } from "./requiemDsp"
import type {
  BeatEvent,
  RequiemPhase,
  StemLevels,
  VariationCallbacks,
  VariationController,
  VariationId,
  VariationMeta,
} from "./requiemLabTypes"
import {
  type AnimeVariantIndex,
  canUseRequiemSeqWorklet,
  noteRequiemSeqFallback,
  prefetchRequiemSeqAssets,
  RequiemSeqWorkletSession,
  SEQ_TRACK,
  type SeqTrackId,
  warmRequiemSeqWorklet,
} from "./requiemSeqWasm"
import { stopAllVariations } from "./requiemVariations"
import { stopAllExtraVariations } from "./requiemVariationsExtra"

export type HemoAnimeOpId = "hemo-anime-op"
export const HEMO_ANIME_OP_ID: HemoAnimeOpId = "hemo-anime-op"

export type HemoAnimeVariantId =
  | "hemo-anime-op"
  | "hyper-grep-eurobeat"
  | "pixel-quest-chiptune"
  | "denpa-future-bass"
  | "neon-shibuya-kei"
  | "cyber-idol-trance"
  | "starlight-finale"

export interface HemoAnimeVariantMeta extends Omit<VariationMeta, "id"> {
  id: HemoAnimeVariantId
  variantIndex: AnimeVariantIndex
  transpose: number
  /** The stage's look this run borrows (the encore tints it pink and gold on top). */
  fxStyle: VariationId
}

export interface HemoAnimeOpMeta extends HemoAnimeVariantMeta {
  id: HemoAnimeOpId
}

export type HemoAnimeOpController<Id extends HemoAnimeVariantId = HemoAnimeOpId> = Omit<VariationController, "id"> & {
  readonly id: Id
  /** A held arrow: mysterious 3-bar lead-in from Bar -3 (~4.2 s build into Bar 0's explosive drop). */
  startHeld(): void
}

export const HEMO_ANIME_OP_META: HemoAnimeOpMeta = {
  id: HEMO_ANIME_OP_ID,
  variantIndex: 0,
  transpose: 0,
  fxStyle: "dies-irae",
  name: "Hemo Anime OP",
  bpm: 172,
  key: "E♭ → C Major",
  tagline: "Run #2 on /: a 172 BPM J-rock idol opening with a slowed rainy spotlight multi-formant vocoder solo, C-major supernova, and dark return.",
  grooveSummary: "Dual-layer sub + slap-funk J-rock bass · Royal Road unison hook · half-time sub-drop → rave build · ~82 BPM rainy vocoder solo · C-major supernova",
  choirName: "Pure-Blood multi-formant vocoder solo + \"La-ahh!\" key-change chorus",
  choirSummary: "Slowed ~82 BPM rainy spotlight vocoded ballad solo over E♭maj9 → F9sus4 → D7/F♯ → Gm11 → G7 before exploding up a whole step at bar 14.",
  pageFxSummary: "Idol stage: hearts, stars, slow rain spotlight at Bar 12, supernova at Bar 14; Bar 18 turns dark and Bar 20 wipes back to the serious sheet.",
  verdictTitle: "HEMO-CHAN SUPREMACY",
  verdictSub: "blood · very · good",
  grooveLabels: ["kick", "snare", "bass", "hats", "guitar + lead", "keys + bells"],
  choirLabels: ["kick", "snare", "bass", "hats", "vocoder + lead", "rain + choir"],
}

export const HEMO_ANIME_VARIANTS: readonly HemoAnimeVariantMeta[] = [
  HEMO_ANIME_OP_META,
  {
    ...HEMO_ANIME_OP_META,
    id: "hyper-grep-eurobeat",
    variantIndex: 1,
    transpose: -4,
    fxStyle: "iron-abbey",
    name: "Hyper Grep Eurobeat",
    bpm: 178,
    key: "F♯ → A♭ Major",
    tagline: "Run #2 on /bgrep: 178 BPM Initial-D / Touhou hyper-eurobeat with blazing synth-brass riffs, rolling octave bass, and a dramatic rainy vocoder solo.",
    grooveSummary: "Rolling 16th euro-octave bass · blazing synth-brass Para-Para riff · galloping hats · slowed ~82 BPM spotlight vocoder solo · A♭ supernova",
  },
  {
    ...HEMO_ANIME_OP_META,
    id: "pixel-quest-chiptune",
    variantIndex: 2,
    transpose: 4,
    fxStyle: "catacomb",
    name: "Pixel Quest Chiptune",
    bpm: 168,
    key: "D → E Major",
    tagline: "Run #2 on /bfd: 168 BPM 8-bit Famicom / Kirby hyper-chiptune with pulse duty-cycle arps, coin sparkles, and a tender chiptune-lullaby vocoder solo.",
    grooveSummary: "16th Famicom pulse arpeggiator · bouncy NES octave bass · coin glock twinkles · slowed star-fountain vocoder lullaby · E-major finale",
  },
  {
    ...HEMO_ANIME_OP_META,
    id: "denpa-future-bass",
    variantIndex: 3,
    transpose: -2,
    fxStyle: "dies-irae",
    name: "Denpa Future Bass",
    bpm: 162,
    key: "A♭ → B♭ Major",
    tagline: "Run #2 on /bdu: 162 BPM Kawaii Future Bass with huge sidechained supersaw chord wobbles, gliding 808 sub, koto plucks, and a dreamy vocoder rain solo.",
    grooveSummary: "Gliding 808 sub drops · sidechained supersaw maj9 chord wobbles · kalimba/koto plucks · dreamy hyperpop vocoder rain solo · B♭ supernova",
  },
  {
    ...HEMO_ANIME_OP_META,
    id: "neon-shibuya-kei",
    variantIndex: 4,
    transpose: 0,
    fxStyle: "catacomb",
    name: "Neon Shibuya-Kei",
    bpm: 156,
    key: "B♭ → C Major",
    tagline: "Run #2 on /bjq: 156 BPM funky Shibuya-kei jazz-anime groove with virtuosic slap-funk bass, Rhodes maj9 stabs, horn hits, and a French-house talkbox solo.",
    grooveSummary: "Virtuosic disco-jazz slap-funk bass · Rhodes & celesta maj9 stabs · punchy horn hits · silky Daft-Punk vocoder rain solo · C-major finale",
  },
  {
    ...HEMO_ANIME_OP_META,
    id: "cyber-idol-trance",
    variantIndex: 5,
    transpose: 3,
    fxStyle: "iron-abbey",
    name: "Cyber Idol Trance",
    bpm: 176,
    key: "C♯ → E♭ Major",
    tagline: "Run #2 on /bawk: 176 BPM uplifting hands-up cyber-idol trance with soaring supersaws, offbeat trance bass, gated pads, and an angelic vocoder solo.",
    grooveSummary: "Rolling offbeat trance bass · gated stereo trance pads & 16th plucks · soaring supersaw lead · angelic cathedral-trance vocoder solo · E♭ climax",
  },
  {
    ...HEMO_ANIME_OP_META,
    id: "starlight-finale",
    variantIndex: 6,
    transpose: -3,
    fxStyle: "dies-irae",
    name: "Starlight Finale",
    bpm: 166,
    key: "G → A Major",
    tagline: "Run #2 on /changelog: 166 BPM grand symphonic magical-girl finale with harp & glockenspiel cascades, brass fanfare, and a celestial vocoder ballad.",
    grooveSummary: "Symphonic double-kick & pedal bass · stereo harp & glockenspiel cascades · orchestral brass fanfare · sweeping celestial vocoder ballad · A-major climax",
  },
]

const ANIME_VARIANT_MAP = new Map<string, HemoAnimeVariantMeta>(HEMO_ANIME_VARIANTS.map(v => [v.id, v]))

export function isHemoAnimeVariantId(id: string): id is HemoAnimeVariantId {
  return ANIME_VARIANT_MAP.has(id)
}

export function getHemoAnimeVariantMeta(id: HemoAnimeVariantId): HemoAnimeVariantMeta {
  return ANIME_VARIANT_MAP.get(id) ?? HEMO_ANIME_OP_META
}
type Phase = Exclude<RequiemPhase, "idle">
type Gear = BeatEvent["gear"]

/* ================================================================== timeline */

const PHASE_START: Record<Phase, number> = {
  leadin: -3, lockin: 0, doubletime: 4, choir: 8, rain: 12, freeze: 18, return: 19, verdict: 20,
}
const END_BAR = 22
/** Where a held arrow's lead-in starts: full 3-bar mysterious ramp from Bar -3 (Blood: `HELD_LEAD_BAR`). */
const HELD_LEAD_BAR = -3
/** The Blood sequencer's track for the same song from `HELD_LEAD_BAR` (`TRACK_ANIME_OP_HELD` in requiem_seq.blood). */
const SEQ_TRACK_ANIME_OP_HELD = 2 as number as SeqTrackId
const TAIL_SECONDS = 9.5
const RELEASE_TAIL = 2.6
const LOOKAHEAD = 0.16
const TICK_MS = 25
const OVERDRIVE = 14
const APOCALYPSE = 16

function phaseOf(bar: number): Phase {
  if (bar < 0) return "leadin"
  if (bar < 4) return "lockin"
  if (bar < 8) return "doubletime"
  if (bar < 12) return "choir"
  if (bar < 18) return "rain"
  if (bar === 18) return "freeze"
  if (bar === 19) return "return"
  return "verdict"
}

function gearOf(phase: Phase, bar: number): Gear {
  switch (phase) {
    case "leadin": return "8th"
    case "lockin": return "1x"
    case "doubletime": return "2x"
    case "choir": return "1x"
    case "rain": return bar >= OVERDRIVE ? "2x" : "1x"
    case "freeze": return "still"
    case "return": return "1x"
    case "verdict": return "1/4x"
  }
}

const mtof = (m: number): number => 440 * Math.pow(2, (m - 69) / 12)

function rng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** X accent, x hit, o medium, - ghost. */
function velOf(c: string | undefined): number {
  switch (c) {
    case "X": return 1
    case "x": return 0.78
    case "o": return 0.55
    case "-": return 0.32
    default: return 0
  }
}

function disconnect(n: AudioNode): void {
  try { n.disconnect() } catch { /* already gone */ }
}

/* ================================================================== harmony */

/** A chord: the bass root, the pad/piano voicing, and the interval the guitar's power chord stacks. */
interface Chord { bass: number; tones: readonly number[]; fifth: number }
const ch = (bass: number, tones: readonly number[], fifth = 7): Chord => ({ bass, tones, fifth })

// B♭ major / G minor.
const EB_M7 = ch(39, [62, 67, 70, 75])
const F7 = ch(41, [63, 65, 69, 72])
const F_SUS = ch(41, [63, 65, 70, 72])
const D_M7 = ch(38, [62, 65, 69, 72])
const G_M7 = ch(43, [62, 65, 67, 70])
const C_M7 = ch(36, [60, 63, 67, 70])
const BB_M7 = ch(46, [62, 65, 69, 74])
const BB7 = ch(46, [62, 65, 68, 70])
const G7_PIVOT = ch(43, [62, 65, 67, 71])
// Lush Rainy Spotlight Vocoder Ballad Chords (Bars 12..13, voiced in warm choir/vocoder chest-middle register):
const EB_MAJ9 = ch(39, [58, 62, 65, 67])
const F9_SUS4 = ch(41, [60, 63, 65, 67])
const D7_FS = ch(42, [57, 60, 62, 66], 6)
const G_MIN11 = ch(43, [58, 60, 62, 65])
const EB_ON_G = ch(43, [58, 62, 65, 67])
const F_ADD9 = ch(41, [60, 65, 67, 69])
// Up a whole step: C major.
const F_M7 = ch(41, [65, 69, 72, 76])
const G7 = ch(43, [62, 65, 67, 71])
const E_M7 = ch(40, [62, 64, 67, 71])
const A_M7 = ch(45, [64, 67, 69, 72])
const D_M7_C = ch(38, [62, 65, 69, 72])
const C_MAJ9 = ch(36, [60, 64, 67, 71, 74])
const AB = ch(44, [60, 63, 68, 72])
const BB = ch(46, [62, 65, 70, 74])
// The dark turn: D Phrygian, a tritone under the C-major cheer (the ♭2 rubs on top).
const D_DARK = ch(38, [50, 53, 57, 62, 63])

/** Chords per bar (mirrors `chord_id_at` in `requiem_seq.blood` 1:1). */
const HARMONY: Record<number, readonly Chord[]> = {
  [-3]: [EB_M7], [-2]: [F_SUS, F7], [-1]: [G_M7],
  0: [EB_M7], 1: [F7], 2: [D_M7], 3: [G_M7],
  4: [C_M7], 5: [D_M7], 6: [EB_M7], 7: [F_SUS, F7],
  8: [EB_M7, F7], 9: [D_M7, G_M7], 10: [C_M7, F7], 11: [BB_M7, BB7],
  12: [EB_MAJ9, EB_MAJ9, F9_SUS4, D7_FS],
  13: [
    G_MIN11, G_MIN11, G_MIN11, G_MIN11,
    EB_ON_G, EB_ON_G, EB_ON_G, EB_ON_G,
    F9_SUS4, F9_SUS4, F_ADD9,
    G7_PIVOT, G7_PIVOT, G7_PIVOT, G7_PIVOT, G7_PIVOT,
  ],
  14: [F_M7, G7], 15: [E_M7, A_M7], 16: [D_M7_C, G7], 17: [C_MAJ9, C_MAJ9, AB, BB],
  18: [C_MAJ9], 19: [D_DARK], 20: [D_DARK], 21: [D_DARK],
}
function chordAt(bar: number, step: number): Chord {
  const row = HARMONY[bar] ?? HARMONY[0]!
  return row[Math.floor((step * row.length) / 16)]!
}
function transposeChord(c: Chord, tr: number, bar: number): Chord {
  if (tr === 0 || bar >= 19 || c === D_DARK) return c
  return { bass: c.bass + tr, fifth: c.fifth, tones: c.tones.map(t => t + tr) }
}
/** How many sixteenths the chord at `step` still holds within its bar. */
function spanOf(bar: number, step: number): number {
  const c = chordAt(bar, step)
  let n = 1
  while (step + n < 16 && chordAt(bar, step + n) === c) n++
  return n
}

/**
 * Dynamic step duration (`s16` in seconds) — mirrors `step_s16_at` in `requiem_seq.blood` 1:1!
 * Slows Bars 12..13 from 156..178 BPM down to an intimate ~81..84 BPM lush ballad (~5.58 s total)
 * and accelerates smoothly on Bar 13 steps 12..15 back into full BPM at Bar 14.0!
 */
function stepS16At(baseS16: number, bar: number, step: number): number {
  if (bar === 12) {
    if (step === 0) return 0.172
    if (step === 6 || step === 7 || step >= 14) return 0.188
    return 0.182
  }
  if (bar === 13) {
    if (step < 10) return 0.183
    if (step === 10) return 0.176
    if (step === 11) return 0.162
    const k = (step - 11) * 0.22
    return 0.162 + (baseS16 - 0.162) * k
  }
  return baseS16
}

function spanSecondsAt(baseS16: number, bar: number, step: number, len16: number): number {
  if (len16 <= 0) return 0
  if (bar < 11 || bar >= 14) return len16 * baseS16
  let acc = 0, b = bar, st = step, rem = len16
  while (rem > 0) {
    acc += stepS16At(baseS16, b, st)
    if (++st >= 16) { st = 0; b++ }
    rem--
  }
  return acc
}

/* ================================================================== the tune */

/** [step, midi, length in 16ths]. Velocity comes from where the note lands. */
type Note = readonly [number, number, number]

type BassMode = "pick" | "thumb" | "pop" | "ghost" | "slide"
interface BassEventSpec {
  readonly mode: BassMode
  readonly m0: number
  readonly m1: number
  readonly len16: number
  readonly vel: number
  readonly withSub: boolean
  readonly subLen16: number
  readonly subGlide: number
}

const bThumb = (m: number, len16: number, vel: number, subLen16: number): BassEventSpec =>
  ({ mode: "thumb", m0: m, m1: m, len16, vel, withSub: subLen16 > 0, subLen16, subGlide: 0.018 })
const bPop = (m: number, len16: number, vel: number): BassEventSpec =>
  ({ mode: "pop", m0: m, m1: m, len16, vel, withSub: false, subLen16: 0, subGlide: 0.018 })
const bPick = (m: number, len16: number, vel: number, subLen16: number): BassEventSpec =>
  ({ mode: "pick", m0: m, m1: m, len16, vel, withSub: subLen16 > 0, subLen16, subGlide: 0.016 })
const bGhost = (m: number, vel: number): BassEventSpec =>
  ({ mode: "ghost", m0: m, m1: m, len16: 1, vel, withSub: false, subLen16: 0, subGlide: 0.016 })
const bSlide = (m0: number, m1: number, len16: number, vel: number, subGlide: number): BassEventSpec =>
  ({ mode: "slide", m0, m1, len16, vel, withSub: true, subLen16: len16, subGlide })

function subMidiFor(midi: number): number {
  if (midi < 30) return midi
  let m = midi
  while (m > 41) m -= 12
  while (m < 30) m += 12
  return m
}

/** Mysterious sparkling pentatonic music-box/glockenspiel hook ascending across the 3-bar lead-in (-3..-1). */
const LEAD_IN_GLOCK = [
  82, 84, 86, 89, 91, 89, 86, 82,
  84, 86, 89, 91, 93, 91, 89, 86,
  86, 89, 91, 94, 96, 94, 91, 89,
] as const

/** Bars 0..3: iconic anime OP intro unison hook (guitar + chiptune + synth-brass over Royal Road). */
const INTRO_RIFF: readonly (readonly Note[])[] = [
  [[0, 82, 2], [2, 86, 1], [3, 87, 3], [6, 86, 1], [7, 82, 1], [8, 79, 2], [10, 82, 1], [11, 86, 2], [13, 87, 1], [14, 91, 2]],
  [[0, 89, 3], [3, 87, 1], [4, 86, 2], [6, 84, 2], [8, 77, 2], [10, 81, 1], [11, 84, 2], [13, 87, 1], [14, 86, 2]],
  [[0, 81, 2], [2, 84, 1], [3, 86, 3], [6, 84, 1], [7, 81, 1], [8, 77, 2], [10, 81, 1], [11, 84, 2], [13, 86, 1], [14, 89, 2]],
  [[0, 79, 1], [1, 81, 1], [2, 82, 1], [3, 86, 1], [4, 91, 3], [7, 89, 1], [8, 86, 2], [10, 87, 1], [11, 89, 2], [13, 91, 1], [14, 86, 2]],
]

/** Bars 4..7: pre-chorus contrast (4..5 intimate half-time climb) -> rave build (6..7) -> 2-note solo pickup! */
const PRE: readonly (readonly Note[])[] = [
  [[0, 79, 3], [3, 82, 3], [6, 79, 2], [8, 77, 2], [10, 75, 2], [12, 79, 4]],
  [[0, 81, 3], [3, 84, 3], [6, 81, 2], [8, 79, 2], [10, 77, 2], [12, 81, 4]],
  [[0, 82, 2], [2, 86, 2], [4, 87, 3], [7, 86, 1], [8, 84, 2], [10, 86, 2], [12, 87, 2], [14, 89, 2]],
  [[0, 89, 3], [3, 87, 1], [4, 86, 2], [6, 84, 2], [8, 86, 2], [10, 89, 2], [14, 84, 1], [15, 86, 1]],
]

/** Bars 8..11 (& +2 in Bars 14..16): euphoric singable anime chorus hook (call, response, octave leap, resolution). */
const HOOK: readonly (readonly Note[])[] = [
  [[0, 86, 3], [3, 84, 2], [5, 82, 1], [6, 79, 2], [8, 81, 2], [10, 84, 2], [12, 86, 2], [14, 89, 3]],
  [[2, 86, 1], [3, 84, 1], [4, 86, 2], [6, 81, 2], [8, 82, 3], [11, 79, 1], [12, 82, 1], [13, 84, 1], [14, 86, 2]],
  [[0, 87, 3], [3, 86, 2], [5, 84, 1], [6, 82, 2], [8, 77, 2], [10, 89, 4], [14, 87, 1], [15, 86, 1]],
  [[0, 86, 3], [3, 84, 1], [4, 82, 2], [6, 86, 4], [10, 84, 2], [12, 82, 2], [14, 84, 2]],
]
/** Bar 17 (written in B♭, played +2 in C major): climbs A♭ → B♭ to high G6/C7 (91/96) into the Bar 18 freeze! */
const HOOK_END: readonly Note[] = [
  [0, 86, 3], [3, 84, 1], [4, 82, 4], [8, 85, 2], [10, 87, 2], [12, 89, 2], [14, 94, 2],
]

type VocVowel = "ah" | "ee" | "oh" | "oo" | "eh" | "la"
interface VocNoteSpec {
  readonly step: number
  readonly midi: number
  readonly len16: number
  readonly vowel: VocVowel
  readonly vel: number
}

const RAIN_CELESTA_WALK = [0, 1, 2, 3, 2, 1, 3, 2, 0, 2, 1, 3, 4, 3, 2, 1] as const

/** 7 Bespoke Slowed-Down (~82 BPM, ~5.58 s) Rainy Spotlight Vocoder Singing Solos across Bars 12..13 (mirrors `rain_solo_note` in `requiem_seq.blood`). */
const RAIN_SOLO_BY_VARIANT: readonly (readonly [readonly VocNoteSpec[], readonly VocNoteSpec[]])[] = [
  // 0: 08 HEMO ANIME OP (/ — Porter Robinson *Shelter* / Studio Ghibli tender vocal ballad)
  [
    [
      { step: 0, midi: 82, len16: 3, vowel: "ah", vel: 0.90 },
      { step: 3, midi: 91, len16: 5, vowel: "oh", vel: 1.00 },
      { step: 8, midi: 89, len16: 2, vowel: "ee", vel: 0.92 },
      { step: 10, midi: 87, len16: 2, vowel: "oh", vel: 0.90 },
      { step: 12, midi: 87, len16: 1, vowel: "eh", vel: 0.88 },
      { step: 13, midi: 86, len16: 3, vowel: "ah", vel: 0.94 },
    ],
    [
      { step: 1, midi: 84, len16: 2, vowel: "ah", vel: 0.88 },
      { step: 3, midi: 86, len16: 1, vowel: "eh", vel: 0.90 },
      { step: 4, midi: 87, len16: 2, vowel: "ee", vel: 0.93 },
      { step: 6, midi: 91, len16: 2, vowel: "oh", vel: 0.96 },
      { step: 8, midi: 94, len16: 2, vowel: "ah", vel: 1.00 },
      { step: 10, midi: 93, len16: 1, vowel: "eh", vel: 0.96 },
      { step: 11, midi: 91, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
  // 1: 09 HYPER GREP EUROBEAT (/bgrep)
  [
    [
      { step: 0, midi: 86, len16: 2, vowel: "ah", vel: 0.92 },
      { step: 2, midi: 89, len16: 2, vowel: "ee", vel: 0.94 },
      { step: 4, midi: 91, len16: 4, vowel: "ah", vel: 1.00 },
      { step: 8, midi: 94, len16: 3, vowel: "oh", vel: 0.98 },
      { step: 11, midi: 91, len16: 1, vowel: "ee", vel: 0.90 },
      { step: 12, midi: 90, len16: 4, vowel: "ah", vel: 0.95 },
    ],
    [
      { step: 1, midi: 89, len16: 3, vowel: "oo", vel: 0.90 },
      { step: 4, midi: 91, len16: 2, vowel: "ee", vel: 0.93 },
      { step: 6, midi: 94, len16: 2, vowel: "ah", vel: 0.97 },
      { step: 8, midi: 96, len16: 2, vowel: "oh", vel: 1.00 },
      { step: 10, midi: 93, len16: 1, vowel: "eh", vel: 0.96 },
      { step: 11, midi: 95, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
  // 2: 10 PIXEL QUEST CHIPTUNE (/bfd)
  [
    [
      { step: 0, midi: 79, len16: 2, vowel: "ee", vel: 0.88 },
      { step: 2, midi: 82, len16: 2, vowel: "ah", vel: 0.91 },
      { step: 4, midi: 86, len16: 4, vowel: "oh", vel: 0.98 },
      { step: 8, midi: 84, len16: 2, vowel: "ee", vel: 0.92 },
      { step: 10, midi: 87, len16: 2, vowel: "oo", vel: 0.94 },
      { step: 12, midi: 86, len16: 4, vowel: "ah", vel: 0.93 },
    ],
    [
      { step: 0, midi: 82, len16: 2, vowel: "oo", vel: 0.88 },
      { step: 2, midi: 84, len16: 2, vowel: "ee", vel: 0.90 },
      { step: 4, midi: 86, len16: 2, vowel: "ah", vel: 0.93 },
      { step: 6, midi: 87, len16: 2, vowel: "oh", vel: 0.95 },
      { step: 8, midi: 89, len16: 3, vowel: "ah", vel: 0.99 },
      { step: 11, midi: 91, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
  // 3: 11 DENPA FUTURE BASS (/bdu)
  [
    [
      { step: 0, midi: 91, len16: 3, vowel: "ee", vel: 0.94 },
      { step: 3, midi: 89, len16: 3, vowel: "ah", vel: 0.96 },
      { step: 6, midi: 86, len16: 2, vowel: "oh", vel: 0.90 },
      { step: 8, midi: 87, len16: 4, vowel: "oo", vel: 0.95 },
      { step: 12, midi: 84, len16: 2, vowel: "ee", vel: 0.89 },
      { step: 14, midi: 86, len16: 2, vowel: "ah", vel: 0.92 },
    ],
    [
      { step: 1, midi: 82, len16: 3, vowel: "ah", vel: 0.89 },
      { step: 4, midi: 91, len16: 4, vowel: "oh", vel: 0.98 },
      { step: 8, midi: 93, len16: 2, vowel: "ee", vel: 0.97 },
      { step: 10, midi: 89, len16: 1, vowel: "eh", vel: 0.94 },
      { step: 11, midi: 91, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
  // 4: 12 NEON SHIBUYA-KEI (/bjq)
  [
    [
      { step: 1, midi: 86, len16: 3, vowel: "oh", vel: 0.92 },
      { step: 4, midi: 89, len16: 2, vowel: "ah", vel: 0.95 },
      { step: 6, midi: 87, len16: 2, vowel: "ee", vel: 0.91 },
      { step: 8, midi: 84, len16: 3, vowel: "oo", vel: 0.93 },
      { step: 11, midi: 82, len16: 2, vowel: "eh", vel: 0.89 },
      { step: 13, midi: 81, len16: 3, vowel: "ah", vel: 0.92 },
    ],
    [
      { step: 0, midi: 82, len16: 2, vowel: "oo", vel: 0.90 },
      { step: 2, midi: 84, len16: 2, vowel: "ee", vel: 0.92 },
      { step: 4, midi: 89, len16: 3, vowel: "ah", vel: 0.96 },
      { step: 7, midi: 87, len16: 1, vowel: "oh", vel: 0.91 },
      { step: 8, midi: 91, len16: 3, vowel: "ah", vel: 0.98 },
      { step: 11, midi: 95, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
  // 5: 13 CYBER IDOL TRANCE (/bawk)
  [
    [
      { step: 0, midi: 86, len16: 6, vowel: "ah", vel: 0.98 },
      { step: 6, midi: 89, len16: 2, vowel: "ee", vel: 0.94 },
      { step: 8, midi: 87, len16: 4, vowel: "oh", vel: 0.96 },
      { step: 12, midi: 86, len16: 4, vowel: "oo", vel: 0.93 },
    ],
    [
      { step: 0, midi: 84, len16: 4, vowel: "ah", vel: 0.92 },
      { step: 4, midi: 86, len16: 4, vowel: "ee", vel: 0.96 },
      { step: 8, midi: 89, len16: 3, vowel: "oh", vel: 0.99 },
      { step: 11, midi: 91, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
  // 6: 14 STARLIGHT FINALE (/changelog)
  [
    [
      { step: 0, midi: 82, len16: 2, vowel: "ah", vel: 0.90 },
      { step: 2, midi: 87, len16: 2, vowel: "oh", vel: 0.94 },
      { step: 4, midi: 94, len16: 4, vowel: "ah", vel: 1.00 },
      { step: 8, midi: 91, len16: 2, vowel: "ee", vel: 0.95 },
      { step: 10, midi: 89, len16: 2, vowel: "oh", vel: 0.92 },
      { step: 12, midi: 90, len16: 4, vowel: "ah", vel: 0.94 },
    ],
    [
      { step: 1, midi: 91, len16: 3, vowel: "oo", vel: 0.92 },
      { step: 4, midi: 89, len16: 2, vowel: "ee", vel: 0.94 },
      { step: 6, midi: 91, len16: 2, vowel: "ah", vel: 0.96 },
      { step: 8, midi: 96, len16: 3, vowel: "oh", vel: 1.00 },
      { step: 11, midi: 95, len16: 5, vowel: "la", vel: 1.00 },
    ],
  ],
]

function introRiffForVariant(v: AnimeVariantIndex, bar: number, step: number): readonly [number, number] | null {
  if (v === 1) {
    if (bar === 0 || bar === 2) {
      const off = bar === 2 ? -1 : 0
      const row: Record<number, readonly [number, number]> = {
        0: [86 + off, 2], 2: [87 + off, 1], 3: [86 + off, 1], 4: [82 + off, 2], 6: [86 + off, 2],
        8: [91 + off, 2], 10: [89 + off, 1], 11: [87 + off, 1], 12: [86 + off, 2], 14: [89 + off, 2],
      }
      return row[step] ?? null
    }
    if (bar === 1) {
      const row: Record<number, readonly [number, number]> = {
        0: [89, 2], 2: [91, 1], 3: [89, 1], 4: [87, 2], 6: [84, 2], 8: [86, 2], 10: [87, 2], 12: [89, 2], 14: [93, 2],
      }
      return row[step] ?? null
    }
  } else if (v === 2) {
    const even: Record<number, readonly [number, number]> = {
      0: [79, 2], 2: [82, 2], 4: [86, 2], 6: [91, 2], 8: [89, 2], 10: [86, 2], 12: [82, 2], 14: [86, 2],
    }
    const odd: Record<number, readonly [number, number]> = {
      0: [84, 2], 2: [87, 2], 4: [89, 3], 7: [86, 1], 8: [84, 2], 10: [82, 2], 12: [86, 2], 14: [89, 2],
    }
    return ((bar & 1) === 0 ? even : odd)[step] ?? null
  } else if (v === 3) {
    const row: Record<number, readonly [number, number]> = {
      0: [89, 3], 3: [91, 3], 6: [86, 3], 10: [87, 2], 12: [(bar & 1) === 0 ? 82 : 84, 2], 14: [bar === 3 ? 91 : 86, 2],
    }
    return row[step] ?? null
  } else if (v === 4) {
    const row: Record<number, readonly [number, number]> = {
      1: [86, 2], 3: [89, 3], 6: [87, 2], 9: [84, 2], 11: [86, 2], 14: [(bar & 1) === 0 ? 82 : 91, 2],
    }
    return row[step] ?? null
  } else if (v === 5) {
    const row: Record<number, readonly [number, number]> = {
      0: [86, 3], 3: [86, 3], 6: [87, 2], 8: [89, 3], 11: [86, 2], 13: [84, 1], 14: [bar === 3 ? 91 : 82, 2],
    }
    return row[step] ?? null
  } else if (v === 6) {
    const row: Record<number, readonly [number, number]> = {
      0: [82, 4], 4: [86, 2], 6: [89, 2], 8: [91, 4], 12: [(bar & 1) === 0 ? 89 : 93, 2], 14: [bar === 3 ? 94 : 86, 2],
    }
    return row[step] ?? null
  }
  const hit = INTRO_RIFF[bar]?.find(([ns]) => ns === step)
  return hit ? [hit[1], hit[2]] : null
}

function hookNotesForVariant(v: AnimeVariantIndex, idx: number): readonly Note[] {
  if (idx === 4 || v === 0) return idx === 4 ? HOOK_END : HOOK[idx]!
  if (v === 1) return [[0, 91, 2], [2, 89, 1], [3, 87, 1], [4, 86, 2], [6, 89, 2], [8, (idx & 1) === 0 ? 84 : 86, 2], [10, 87, 2], [12, 89, 2], [14, idx === 2 ? 94 : 91, 2]]
  if (v === 2) return [[0, 86, 2], [2, 89, 2], [4, 86, 2], [6, 82, 2], [8, 84, 2], [10, 86, 2], [12, idx === 2 ? 89 : 87, 2], [14, 86, 2]]
  if (v === 3) return [[0, 91, 3], [3, 89, 3], [6, 86, 2], [8, 84, 2], [10, 89, 3], [13, 87, 1], [14, 86, 2]]
  if (v === 4) return [[0, 89, 2], [3, 87, 2], [5, 86, 2], [8, 84, 3], [11, 86, 2], [14, (idx & 1) === 0 ? 91 : 89, 2]]
  if (v === 5) return [[0, 86, 3], [3, 87, 3], [6, 89, 2], [8, 91, 4], [12, 89, 2], [14, 86, 2]]
  return [[0, 86, 4], [4, 89, 2], [6, 91, 2], [8, idx === 2 ? 94 : 93, 4], [12, 91, 2], [14, 89, 2]]
}

/** Triumphant Brass Fanfare Counter-Melody in the C-Major Final Chorus (Bars 14..16). */
const FANFARE_COUNTER: Record<number, readonly Note[]> = {
  14: [[6, 76, 1], [7, 77, 1], [8, 79, 2], [14, 83, 2]],
  15: [[0, 84, 2], [6, 79, 2], [8, 81, 2], [12, 84, 2], [14, 88, 2]],
  16: [[6, 81, 2], [8, 83, 2], [12, 86, 2], [14, 91, 2]],
}

/* ================================================================== the dark turn (bars 18..21) */

/** 2^(-6/12): the tape stops a tritone down. */
const TRITONE_DOWN = Math.SQRT1_2
/** The tape-stop (s): the bend to the tritone, accelerating, then the grind to a halt. */
const TAPE_BEND_S = 0.34
const TAPE_HALT_S = 0.44
const TAPE_HALT = 0.36
/** Bar 18's cheer: the bright C-major chime & music-box chord shattered by the blood eclipse. */
const MUSIC_BOX = [72, 84, 88, 91, 96] as const
/** Chilling low metallic iron-vault plate modes locked shut on Bar 20.0. */
const LOCK_FREQS = [110, 163.4, 241.8, 358.2] as const
/** Bar 19's broken music box, falling: C7 down through tritones to F4, every note a little off. */
const DARK_BOX = [96, 95, 90, 89, 84, 83, 78, 77, 72, 71, 66, 65, 60, 59, 54, 53] as const
const DARK_BOX_CENTS = [-38, 22, -51, 35, -27, 48, -44, 19, -56, 31, -23, 52, -47, 27, -60, 40] as const
/** D1, D2, D3 and the tritone over D2 (G♯2). */
const D1 = 36.708, D2 = 73.416, D3 = 146.832, GS2 = 103.826
/** The iron bell: [ratio, level, decay s] of a bronze bell's partials (hum, prime, tierce, quint, nominal, clang). */
const IRON_BELL: readonly (readonly [number, number, number])[] = [
  [0.5, 0.55, 4.2], [1, 0.9, 3.0], [1.183, 0.55, 2.2], [1.506, 0.35, 1.7], [2, 0.42, 1.5],
  [2.514, 0.3, 0.95], [2.662, 0.26, 0.8], [3.011, 0.2, 0.6], [4.166, 0.12, 0.4],
]
/** Frequency multipliers of the tape bend, accelerating as the reels slow (exp(ln(tritone) · u²)). */
const TAPE_CURVE = Float32Array.from({ length: 33 }, (_, i) => Math.exp(Math.log(TRITONE_DOWN) * (i / 32) ** 2))

/** Stereo harp & pre-chorus celesta 16th walks over a chord. */
const ARP_WALK = [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 4, 3] as const
const CELESTA_WALK = [0, 2, 1, 3, 4, 3, 2, 1, 0, 3, 2, 4, 5, 4, 3, 2] as const

/** A harmony note a third-ish under `mel`: the nearest chord tone 3–5 semitones below, else a minor third. */
function harmonyUnder(mel: number, chord: Chord): number {
  for (const d of [3, 4, 5]) {
    const m = mel - d
    if (chord.tones.some(c => (c - m) % 12 === 0)) return m
  }
  return mel - 3
}

/* ================================================================== the band's patterns */

interface Kit { kick: string; snare: string; hat: string; ohat?: string; clap?: string; ride?: string }
function kitFor(bar: number): Kit | null {
  if (bar < 0 || bar >= 18) return null
  if (bar < 4) return {
    kick: bar === 3 ? "X..x..x.X.x.X.x." : "X..x..x.X.x...x.",
    snare: bar === 3 ? "....X..-....X.xX" : "....X..-....X...",
    hat: "x.o.x.o.x.o.x.o.",
    ohat: "......x.......x.",
  }
  if (bar < 6) return {
    kick: bar === 4 ? "X.....x...X....." : "X..x..X...X..x..",
    snare: bar === 4 ? "........X......." : "........X.....o.",
    hat: "x.o.x.o.x.o.x.oo",
    ohat: "..............x.",
    clap: "....o...X...o...",
  }
  if (bar === 6) return {
    kick: "X...X...X...X...", snare: "....X.......X.o.", hat: "xoxoxoxoxoxoxoxo", ohat: "..x...x...x...x.", clap: "....x.......x...",
  }
  if (bar === 7) return {
    kick: "X...X...X.X.....", snare: "X.x.X.x.Xxxx....", hat: "xoxoxoxoxoxo....", clap: "X...X...X.X.....",
  }
  if (bar < 11) return {
    kick: bar === 9 ? "X..x..x.X.x.X.x." : "X..x..x.X.x...x.",
    snare: "....X..-....X...",
    hat: "X.x.X.x.X.x.X.x.",
    ohat: "..x...x...x...x.",
    clap: "....X.......X...",
  }
  if (bar === 11) return {
    kick: "X..x..x.X.x.....", snare: "....X..-..x.....", hat: "X.x.X.x.X.x.....", ohat: "..x...x.........", clap: "....X...........",
  }
  if (bar === 12 || bar === 13) return null // Sudden intimate rainy spotlight hush — all drums drop out!
  if (bar === 15) return {
    kick: "X.x.X.x.X.x.X.xx", snare: "..X...X...X...XX", hat: "x.o.x.o.x.o.x...", clap: "....X.......X...", ride: "X...x...X...x...",
  }
  if (bar < 17) return {
    kick: bar === 16 ? "X.x.X.x.X.x.X.x." : "X..xX...X..xX.x.",
    snare: "..X...X...X...X.",
    hat: "x.o.x.o.x.o.x.o.",
    ohat: "......x.......x.",
    clap: "....X.......X...",
    ride: "X...x...X...x...",
  }
  return {
    kick: "X.x.X.x.X.X.X.X.", snare: "..X...X.........", hat: "x.o.x.o.........", clap: "....X...........", ride: "X...x...........",
  }
}

/** Authentic Japanese anime slap-funk / picked J-rock bass score across Bars -3..17 (mirrors `requiem_seq.blood`). */
function bassEventAt(bar: number, step: number, chord: Chord): BassEventSpec | null {
  const r = chord.bass, oct = r + 12, fifth = r + chord.fifth
  if (bar === -3) return null
  if (bar === -2) {
    if (step === 0) return bPick(41, 4, 0.44, 4)
    if (step === 4) return bPick(41, 4, 0.50, 4)
    if (step === 8) return bPick(41, 4, 0.58, 4)
    if (step === 12) return bPick(36, 1, 0.62, 1)
    if (step === 13) return bPick(38, 1, 0.66, 1)
    if (step === 14) return bPick(41, 1, 0.70, 1)
    if (step === 15) return bPop(42, 1, 0.76)
    return null
  }
  if (bar === -1) {
    if (step === 0) return bThumb(43, 2, 0.96, 4)
    if (step === 2) return bPop(55, 1, 0.94)
    if (step === 3) return bGhost(43, 0.60)
    if (step === 4) return bThumb(45, 2, 0.90, 2)
    if (step === 6) return bPop(50, 2, 0.94)
    if (step === 8) return bSlide(43, 55, 4, 0.96, 0.14)
    if (step === 12) return bSlide(58, 39, 4, 1.00, 0.18)
    return null
  }
  if (bar === 0) {
    if (step === 0) return bThumb(39, 2, 1.00, 4)
    if (step === 2) return bGhost(39, 0.62)
    if (step === 3) return bPop(51, 1, 0.95)
    if (step === 4) return bThumb(39, 2, 0.90, 4)
    if (step === 6) return bPop(51, 2, 0.94)
    if (step === 8) return bThumb(39, 2, 0.96, 4)
    if (step === 10) return bGhost(39, 0.58)
    if (step === 11) return bPop(51, 1, 0.92)
    if (step === 12) return bPop(46, 2, 0.88)
    if (step === 14) return bSlide(55, 43, 1, 0.92, 0.06)
    if (step === 15) return bPick(40, 1, 0.88, 1)
    return null
  }
  if (bar === 1) {
    if (step === 0) return bThumb(41, 2, 1.00, 4)
    if (step === 2) return bPop(53, 1, 0.94)
    if (step === 3) return bGhost(41, 0.60)
    if (step === 4) return bThumb(41, 2, 0.88, 4)
    if (step === 6) return bPop(48, 2, 0.90)
    if (step === 8) return bThumb(41, 2, 0.96, 4)
    if (step === 10) return bPop(51, 2, 0.95)
    if (step === 12) return bPick(41, 1, 0.88, 1)
    if (step === 13) return bPick(40, 1, 0.88, 1)
    if (step === 14) return bPop(51, 1, 0.92)
    if (step === 15) return bPick(37, 1, 0.92, 1)
    return null
  }
  if (bar === 2) {
    if (step === 0) return bThumb(38, 2, 1.00, 4)
    if (step === 2) return bGhost(38, 0.62)
    if (step === 3) return bPop(50, 1, 0.95)
    if (step === 4) return bThumb(38, 2, 0.90, 4)
    if (step === 6) return bPop(45, 2, 0.90)
    if (step === 8) return bThumb(38, 2, 0.96, 4)
    if (step === 10) return bPop(48, 2, 0.92)
    if (step === 12) return bThumb(38, 2, 0.88, 2)
    if (step === 14) return bPick(41, 1, 0.88, 1)
    if (step === 15) return bPop(42, 1, 0.94)
    return null
  }
  if (bar === 3) {
    if (step === 0) return bThumb(43, 2, 1.00, 4)
    if (step === 2) return bPop(55, 2, 0.96)
    if (step === 4) return bThumb(43, 2, 0.90, 4)
    if (step === 6) return bPop(50, 2, 0.92)
    if (step === 8) return bThumb(43, 1, 0.94, 2) // G -> Ab -> A -> Bb -> C -> D + octave dive!
    if (step === 9) return bPick(44, 1, 0.90, 1)
    if (step === 10) return bPick(45, 1, 0.94, 2)
    if (step === 11) return bPop(46, 1, 0.98)
    if (step === 12) return bPick(48, 1, 0.92, 1)
    if (step === 13) return bPop(50, 1, 0.96)
    if (step === 14) return bSlide(55, 36, 2, 1.00, 0.11)
    return null
  }
  if (bar === 4) {
    if (step === 0) return bThumb(36, 3, 0.96, 4)
    if (step === 3) return bPop(48, 1, 0.92)
    if (step === 5) return bGhost(36, 0.56)
    if (step === 6) return bPop(43, 1, 0.86)
    if (step === 10) return bThumb(36, 2, 0.90, 3)
    if (step === 12) return bPop(51, 2, 0.94)
    if (step === 14) return bSlide(36, 37, 2, 0.86, 0.08)
    return null
  }
  if (bar === 5) {
    if (step === 0) return bThumb(38, 3, 0.96, 4)
    if (step === 3) return bPop(50, 1, 0.92)
    if (step === 6) return bPop(48, 1, 0.88)
    if (step === 7) return bGhost(38, 0.54)
    if (step === 10) return bThumb(38, 2, 0.92, 2)
    if (step === 12) return bPick(36, 1, 0.86, 1)
    if (step === 13) return bPick(37, 1, 0.88, 1)
    if (step === 14) return bPick(38, 1, 0.92, 1)
    if (step === 15) return bPop(40, 1, 0.96)
    return null
  }
  if (bar === 6) {
    if (step === 0) return bThumb(39, 2, 1.00, 4)
    if (step === 2) return bPop(51, 2, 0.92)
    if (step === 4) return bThumb(39, 2, 0.96, 4)
    if (step === 6) return bPop(51, 2, 0.94)
    if (step === 8) return bPick(43, 1, 0.90, 2)
    if (step === 9) return bPop(55, 1, 0.88)
    if (step === 10) return bPick(44, 1, 0.92, 2)
    if (step === 11) return bPop(56, 1, 0.90)
    if (step === 12) return bPick(46, 1, 0.94, 2)
    if (step === 13) return bPick(48, 1, 0.94, 1)
    if (step === 14) return bPick(50, 1, 0.96, 1)
    if (step === 15) return bPop(51, 1, 0.98)
    return null
  }
  if (bar === 7) {
    if (step === 0) return bThumb(41, 2, 1.00, 4)
    if (step === 2) return bPop(53, 2, 0.94)
    if (step === 4) return bPick(43, 1, 0.92, 2)
    if (step === 5) return bPop(55, 1, 0.90)
    if (step === 6) return bPick(45, 1, 0.94, 2)
    if (step === 7) return bPop(57, 1, 0.92)
    if (step === 8) return bPick(46, 1, 0.95, 2)
    if (step === 9) return bPick(48, 1, 0.96, 1)
    if (step === 10) return bPick(50, 1, 0.98, 1)
    if (step === 11) return bPop(51, 1, 1.00)
    if (step === 12) return bThumb(41, 1, 1.00, 1) // Total band stop after step 12!
    return null
  }
  if (bar >= 8 && bar <= 11) {
    if (bar === 11 && step >= 12) return step === 12 ? bSlide(58, 39, 4, 1.00, 0.16) : null
    if (bar === 9 && step >= 12) {
      const w = 43 + (step - 12)
      return step === 15 ? bPop(w, 1, 1.00) : bPick(w, 1, 0.92 + 0.02 * (step - 12), 1)
    }
    if (step === 0) return bar === 8 ? bSlide(51, 39, 2, 1.00, 0.038) : bThumb(r, 2, 1.00, 4)
    if (step === 2) return bPop(oct, 1, 0.96)
    if (step === 3) return bGhost(r, 0.60)
    if (step === 4) return bThumb(r, 2, 0.92, 4)
    if (step === 6) return bPop(oct, 1, 0.95)
    if (step === 7) return bPick(fifth, 1, 0.84, 1)
    if (step === 8) return bThumb(r, 2, 1.00, 4)
    if (step === 10) return bPop(oct, 1, 0.96)
    if (step === 11) return bGhost(r, 0.60)
    if (step === 12) return bThumb(r, 2, 0.92, 2)
    if (step === 14) return bPop(bar === 8 ? 39 : bar === 10 ? 43 : oct, 1, 0.92)
    if (step === 15) return bPick(bar === 8 ? 37 : bar === 10 ? 45 : fifth, 1, 0.92, 1)
    return null
  }
  if (bar === 12) return null // Slap/picked bass drops out completely during the quiet rainy spotlight vocoder solo!
  if (bar === 13) {
    if (step === 10) return bPick(43, 1, 0.56, 2)
    if (step === 11) return bPick(47, 1, 0.68, 1)
    if (step === 12) return bPick(50, 1, 0.82, 2)
    if (step === 13) return bPop(53, 1, 0.92)
    if (step === 14) return bSlide(55, 41, 2, 1.00, 0.11)
    return null
  }
  if (bar >= 14 && bar <= 16) {
    if (bar === 15 && step >= 12) {
      const mw = [45, 43, 40, 39][step - 12]!
      return step === 14 ? bPop(mw + 12, 1, 0.96) : bPick(mw, 1, 0.95, 1)
    }
    if (bar === 16 && step >= 12) {
      const gw = [43, 45, 47, 50][step - 12]!
      return step === 15 ? bPop(gw, 1, 1.00) : bPick(gw, 1, 0.96, 1)
    }
    if (step === 0) return bThumb(r, 2, 1.00, 4)
    if (step === 2) return bPop(oct, 1, 0.98)
    if (step === 3) return bGhost(r, 0.64)
    if (step === 4) return bThumb(r, 1, 0.95, 3)
    if (step === 5) return bPop(oct, 1, 0.92)
    if (step === 6) return bPop(oct, 1, 0.98)
    if (step === 7) {
      const nextR = chordAt(bar, 8).bass
      return bPick(nextR > r ? nextR - 1 : nextR + 1, 1, 0.92, 1)
    }
    if (step === 8) return bThumb(r, 2, 1.00, 4)
    if (step === 10) return bPop(oct, 1, 0.98)
    if (step === 11) return bGhost(r, 0.64)
    if (step === 12) return bThumb(r, 2, 0.95, 2)
    if (step === 14) return bPop(oct, 1, 0.96)
    if (step === 15) return bPick(39, 1, 0.94, 1)
    return null
  }
  if (bar === 17) {
    if (step === 0) return bThumb(36, 2, 1.00, 4)
    if (step === 2) return bPop(48, 1, 0.98)
    if (step === 3) return bGhost(36, 0.64)
    if (step === 4) return bThumb(40, 2, 0.95, 2)
    if (step === 6) return bPop(55, 1, 0.96)
    if (step === 7) return bPick(43, 1, 0.94, 1)
    if (step === 8) return bThumb(44, 3, 1.00, 4)
    if (step === 11) return bPop(56, 1, 0.96)
    if (step === 12) return bThumb(46, 3, 1.00, 4)
    if (step === 15) return bPop(58, 1, 1.00)
    return null
  }
  return null
}

/** Rhythm guitar: X/x open hits, M/m palm-muted chugs, W/w the wide open wall. */
function guitarPat(bar: number): string | null {
  if (bar < 0 || bar >= 18) return null
  if (bar === 0 || bar === 2) return "X..X..X.m.X.m.X."
  if (bar === 1) return "X..X..m.X.m.X.XX"
  if (bar === 3) return "X.mmX.mmX.X.X.XX"
  if (bar < 6) return null // Half-time sub-drop pullback!
  if (bar === 6) return "MmmmMmmmMmmmMmmm"
  if (bar === 7) return "MmmmMmmmMmmm...."
  if (bar < 11) return "W.w.w.W.W.w.w.w."
  if (bar === 11) return "W.w.w.W.W.w....."
  if (bar === 12) return null
  if (bar === 13) return "..............mW"
  if (bar < 17) return "W.w.W.w.W.w.W.w."
  return "W.w.W.w........."
}

/** Piano comping. */
function pianoPat(bar: number): string | null {
  if (bar < 0 || bar >= 18) return null
  if (bar < 4) return "X..x..X...x.X..."
  if (bar < 6) return "x.......o......."
  if (bar === 6) return "X.x.X.x.X.x.X.x."
  if (bar === 7) return "X.x.X.x.X.X....."
  if (bar < 11) return "X..x..X.X..x.x.."
  if (bar === 11) return "X..x..X.X..x...."
  if (bar === 12) return "-.......-......."
  if (bar === 13) return "-...-.......o.x."
  if (bar < 17) return "X..x..X.X..x.x.."
  return "X..x..X........."
}

function kitForVariant(v: AnimeVariantIndex, bar: number): Kit | null {
  const main = (bar >= 0 && bar < 3) || (bar >= 8 && bar < 11) || bar === 14 || bar === 16
  if (!main || v === 0) return kitFor(bar)
  if (v === 1 || v === 5) return {
    kick: "X...X...X...X...", snare: "....X.......X...", hat: "xoxoxoxoxoxoxoxo", ohat: "..X...X...X...X.", clap: "....X.......X...",
    ride: bar >= 14 ? "X...x...X...x..." : undefined,
  }
  if (v === 2) return { kick: "X..x..X...x.X.o.", snare: "....X..-....X..o", hat: "x.x.x.x.x.x.x.x.", ohat: "......x.......x.", clap: "....o.......o..." }
  if (v === 3) return { kick: "X..X..X...X..x..", snare: "....X.......X...", hat: "x.x.xox.x.x.xoxo", ohat: "......x.......x.", clap: "....X..o....X.o." }
  if (v === 4) return { kick: "X..oX...X..oX.o.", snare: "..o.X..-..o.X..-", hat: "x.o.x.o.x.o.x.o.", ohat: "..x...x...x...x.", clap: "....x.......x..." }
  return { kick: "X..x..X.X.x.X.x.", snare: "....X.......X...", hat: "x.o.x.o.x.o.x.o.", ohat: "......x.......x.", clap: "....X.......X...", ride: "X.o.x.o.X.o.x.o." }
}

function bassEventForVariant(v: AnimeVariantIndex, bar: number, step: number, chord: Chord, tr: number): BassEventSpec | null {
  const main = (bar >= 0 && bar <= 2) || (bar === 3 && step < 8) || (bar >= 8 && bar <= 10) || (bar === 11 && step < 12) || (bar >= 14 && bar <= 16 && !(bar >= 15 && step >= 12))
  const r = chord.bass, oct = r + 12, fifth = r + chord.fifth
  if (main && v !== 0) {
    if (v === 1) return (step & 1) === 0 ? bPick(r, 1, (step & 3) === 0 ? 1 : 0.9, 2) : bPop(oct, 1, 0.92)
    if (v === 2) {
      const ph = step & 7
      return ph === 0 ? bPick(r, 2, 0.98, 4) : ph === 2 ? bPick(fifth, 2, 0.9, 2) : ph === 4 ? bPop(oct, 2, 0.94) : ph === 6 ? bPick(fifth, 2, 0.88, 2) : null
    }
    if (v === 3) {
      return step === 0 ? bThumb(r, 3, 1, 4) : step === 3 ? bThumb(r, 3, 0.95, 3) : step === 6 ? bPop(oct, 2, 0.92) : step === 8 ? bThumb(r, 2, 0.94, 3) : step === 10 ? bThumb(fifth, 2, 0.92, 2) : step === 12 ? bPop(oct, 2, 0.94) : step === 14 ? bSlide(oct, r, 2, 0.92, 0.06) : null
    }
    if (v === 4) {
      return step === 0 ? bThumb(r, 2, 1, 4) : step === 2 ? bGhost(r, 0.64) : step === 3 ? bPop(oct, 1, 0.96) : step === 5 ? bPick(fifth, 1, 0.88, 2) : step === 6 ? bPop(oct - 2, 2, 0.94) : step === 8 ? bThumb(r, 2, 0.98, 4) : step === 10 ? bPop(oct, 1, 0.95) : step === 11 ? bGhost(r, 0.62) : step === 12 ? bThumb(fifth, 2, 0.9, 2) : step === 14 ? bSlide(oct, r + 2, 2, 0.94, 0.055) : null
    }
    if (v === 5) {
      const bs = step & 3
      return bs === 0 ? bThumb(r, 1, 0.88, 2) : bs === 2 ? bPop(oct, 1, 0.96) : bs === 3 ? bPick(r, 1, 0.9, 1) : null
    }
    const bs = step & 3
    return bs === 0 ? bThumb(r, 2, 1, 4) : bs === 2 ? bPick(fifth, 1, 0.88, 1) : bs === 3 ? bPop(oct, 1, 0.92) : null
  }
  const raw = bassEventAt(bar, step, chordAt(bar, step))
  if (!raw || tr === 0) return raw
  return { ...raw, m0: raw.m0 + tr, m1: raw.m1 + tr }
}

function guitarPatForVariant(v: AnimeVariantIndex, bar: number): string | null {
  if ((bar >= 0 && bar < 4) || (bar >= 8 && bar < 11)) {
    if (v === 2 || v === 3) return null
    if (v === 4) return "..m...X...m..x.."
    if (v === 5) return "m.m.X.m.m.m.X.m."
  }
  return guitarPat(bar)
}

function pianoPatForVariant(v: AnimeVariantIndex, bar: number): string | null {
  if ((bar >= 0 && bar < 4) || (bar >= 8 && bar < 11)) {
    if (v === 3) return "X..X..X...X.X..."
    if (v === 4) return "X..x..X..x..X.x."
  }
  return pianoPat(bar)
}
/* ================================================================== shared audio assets */

const STEMS = 6
const KICK = 0, SNARE = 1, BASS = 2, HATS = 3, LEAD = 4, AIR = 5

const DRUM_CFG: StudioDrumConfig = { kickHz: 58.27, snareHz: 233.08, anvilHz: 466.16, taikoHz: 87.31 }
let drumBank: StudioDrumBank | null = null
function bank(): StudioDrumBank {
  drumBank ??= buildStudioDrumBank(null, DRUM_CFG)
  return drumBank
}

const BANK_LEVEL: Partial<Record<DrumVoiceId, number>> = {
  kick: 0.62, snare: 0.9, clap: 0.58, hatC: 1.15, hatO: 0.7, crash: 0.26, rim: 0.36, taiko: 0.5,
}
function velDb(id: DrumVoiceId, vel: number): number {
  const range = id === "hatC" || id === "hatO" ? 16 : 28
  const v = Math.max(0, Math.min(1, vel))
  return Math.pow(10, (-range * Math.pow(1 - v, 1.3)) / 20)
}

function curveOf(n: number, f: (x: number) => number): Float32Array<ArrayBuffer> {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) c[i] = f((i / (n - 1)) * 2 - 1)
  return c
}
/** The master's bounded curve: near unity below ~0.5, never above 0.86 at any input. */
const CEIL = 0.86
const MASTER_CURVE = curveOf(4096, x => (CEIL * Math.tanh(2.4 * x)) / Math.tanh(2.4))
const MASTER_PRE = 0.5
/** Warm grit for the bass and the solo's "guitar". */
const BASS_CURVE = curveOf(2048, x => Math.tanh(1.7 * (x + 0.12 * x * x)) / Math.tanh(1.7 * 1.12))
const GUITAR_CURVE = curveOf(2048, x => Math.tanh(3.2 * x) / Math.tanh(3.2))

const irCache = new WeakMap<BaseAudioContext, AudioBuffer>()
/** A tight, bright 1.3 s studio room: a few early reflections, then a stereo tail that darkens as it rings. */
function roomIR(ac: BaseAudioContext): AudioBuffer {
  const hit = irCache.get(ac)
  if (hit) return hit
  const sr = ac.sampleRate
  const n = Math.ceil(1.3 * sr)
  const pre = Math.floor(0.008 * sr)
  const buf = ac.createBuffer(2, n, sr)
  const r = rng(0x51ed)
  const early: readonly (readonly [number, number])[] = [[0.011, 0.5], [0.017, 0.38], [0.023, 0.3], [0.031, 0.24], [0.043, 0.18]]
  for (let c = 0; c < 2; c++) {
    const d = buf.getChannelData(c)
    let lp = 0
    for (let i = pre; i < n; i++) {
      const tt = (i - pre) / sr
      const env = Math.exp(-tt / 0.27) * Math.min(1, tt / 0.01)
      const cut = 0.7 * Math.exp(-tt / 0.5) + 0.08
      lp += (r() * 2 - 1 - lp) * cut
      d[i] = lp * env * 0.6
    }
    for (const [at, g] of early) {
      const i = Math.floor((at + (c ? 0.0023 : 0)) * sr)
      if (i < n) d[i]! += (c ? -g : g) * 1.4
    }
  }
  // Unit energy: the room returns about as much as it is sent, so the sends mean what they say.
  let e = 0
  for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) e += d[i]! * d[i]! }
  const k = 1 / Math.sqrt(e / 2 + 1e-12)
  for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) d[i]! *= k }
  irCache.set(ac, buf)
  return buf
}
const pulseCache = new WeakMap<BaseAudioContext, PeriodicWave>()
/** A soft 25% pulse (the chiptune voice), harmonics rolled off for silk. */
function pulseWave(ac: BaseAudioContext): PeriodicWave {
  const hit = pulseCache.get(ac)
  if (hit) return hit
  const N = 18
  const re = new Float32Array(N + 1), im = new Float32Array(N + 1)
  const d = 0.25
  for (let k = 1; k <= N; k++) {
    const roll = 1 / (1 + 0.03 * k * k)
    re[k] = ((2 / (k * Math.PI)) * Math.sin(2 * Math.PI * k * d)) * roll
    im[k] = ((2 / (k * Math.PI)) * (1 - Math.cos(2 * Math.PI * k * d))) * roll
  }
  const w = ac.createPeriodicWave(re, im)
  pulseCache.set(ac, w)
  return w
}

/* ================================================================== the engine */

interface HitRec { nodes: AudioNode[]; srcs: AudioScheduledSourceNode[] }
interface QueuedEvent { t: number; f: () => void }
interface BankVoice { src: AudioBufferSourceNode; g: GainNode; t: number }

const REV_LEVEL = 0.5
/** The arc: each act a little hotter than the last, the key change and the climax hottest. */
const sceneAt = (bar: number): number =>
  bar === -3 ? 0.54 : bar === -2 ? 0.62 : bar < 0 ? 0.67 : bar < 4 ? 0.83 : bar < 6 ? 0.62 : bar === 6 ? 0.84 : bar === 7 ? 0.9 : bar < 12 ? 1.03 : bar === 12 ? 0.88 : bar < OVERDRIVE ? 0.92 : bar < APOCALYPSE ? 1.12 : bar < 18 ? 1.18 : bar === 18 ? 0.78 : bar === 19 ? 0.86 : 1.1

/** Where a sung or played note lands sets its weight: downbeats strongest, long notes a touch louder. */
const noteVel = (step: number, len: number): number =>
  Math.min(1, (step % 4 === 0 ? 0.96 : step % 2 === 0 ? 0.88 : 0.8) + (len >= 3 ? 0.04 : 0))
const live = new Set<{ stop(): void }>()

class Engine {
  readonly ac: BaseAudioContext
  readonly variantMeta: HemoAnimeVariantMeta
  readonly baseS16: number
  s16: number
  barDur: number
  phase: RequiemPhase = "idle"
  dead = false
  readonly marks: { phase: RequiemPhase; bar: number; gear: Gear; t: number }[] = []

  private readonly cb: VariationCallbacks
  private readonly realtime: boolean
  private readonly solo: boolean
  private readonly onGone: () => void
  private readonly rand: () => number
  private readonly nodes: AudioNode[] = []
  private readonly hits = new Set<HitRec>()
  private readonly q: QueuedEvent[] = []
  private qi = 0

  private readonly out: GainNode
  private readonly dry: GainNode
  private readonly scene: GainNode
  private readonly mix: GainNode
  private readonly revIn: GainNode
  private readonly revOut: GainNode
  private readonly glass: GainNode
  private readonly echoIn: GainNode
  private readonly pump: GainNode
  private readonly subDuck: GainNode
  private readonly bassTopBus: GainNode
  private bassFlip = false
  /** The guitar amps (hard left, hard right, the lead's) and the lead synth's formant bus: hits only feed them. */
  private readonly ampL: GainNode
  private readonly ampR: GainNode
  private readonly ampLead: GainNode
  private readonly leadBus: GainNode
  private readonly stems: GainNode[] = []
  private readonly an: AnalyserNode[] = []
  private readonly aOut: AnalyserNode
  private readonly noise: AudioBuffer
  private readonly drums: StudioDrumBank
  private readonly rr = new Map<DrumVoiceId, number>()
  private lastKick: BankVoice | null = null
  private lastOpenHat: BankVoice | null = null
  private readonly hitCount = new Float64Array(STEMS)
  private readonly meterOut: StemLevels = { levels: [0, 0, 0, 0, 0, 0], hits: [0, 0, 0, 0, 0, 0], energy: 0 }
  private meterBuf: Float32Array<ArrayBuffer> | null = null

  private bar = 0
  private step = 0
  private nextTime = 0
  private running = false
  private releasing = false
  private schedPhase: Phase | null = null
  private schedGear: Gear | null = null
  private pendingJump: Phase | null = null
  private forcePhase = false
  private leadIdx = 0
  private manualLead = false
  private pendingLead = false
  private lastLeadMidi = 0
  private lastHarmMidi = 0
  private vocLastFreq = 0
  private interval: ReturnType<typeof setInterval> | null = null
  private raf = 0
  private timers: ReturnType<typeof setTimeout>[] = []

  constructor(
    ac: BaseAudioContext,
    cb: VariationCallbacks,
    realtime: boolean,
    solo: boolean,
    onGone: () => void,
    variantMeta: HemoAnimeVariantMeta = HEMO_ANIME_OP_META,
  ) {
    this.ac = ac
    this.variantMeta = variantMeta
    this.cb = cb
    this.realtime = realtime
    this.solo = solo
    this.onGone = onGone
    this.rand = rng(0x4e3a0168)
    this.baseS16 = 60 / variantMeta.bpm / 4
    this.s16 = this.baseS16
    this.barDur = this.baseS16 * 16
    this.drums = bank()

    const n = <T extends AudioNode>(node: T): T => { this.nodes.push(node); return node }
    const gain = (v: number): GainNode => { const g = n(ac.createGain()); g.gain.value = v; return g }
    const biq = (type: BiquadFilterType, f: number, q: number, db = 0): BiquadFilterNode => {
      const b = n(ac.createBiquadFilter())
      b.type = type
      b.frequency.value = f
      b.Q.value = q
      b.gain.value = db
      return b
    }

    // Master: clarity high-pass, the silk dip at 3 kHz, a roof, glue, the bounded curve.
    this.mix = gain(1)
    const hp = biq("highpass", 28, 0.7)
    const dip = biq("peaking", 2900, 0.6, -5.5)
    const shelf = biq("highshelf", 7500, 0.7, -2.5)
    const roof = biq("lowpass", 14000, 0.5)
    const comp = n(ac.createDynamicsCompressor())
    comp.threshold.value = -12
    comp.knee.value = 10
    comp.ratio.value = 2.5
    comp.attack.value = 0.005
    comp.release.value = 0.2
    const pre = gain(MASTER_PRE)
    const shaper = n(ac.createWaveShaper())
    shaper.curve = MASTER_CURVE
    shaper.oversample = "none"
    this.out = gain(1)
    this.aOut = n(ac.createAnalyser())
    this.aOut.fftSize = 256
    this.mix.connect(hp).connect(dip).connect(shelf).connect(roof).connect(comp).connect(pre).connect(shaper).connect(this.out)
    this.out.connect(ac.destination)
    this.out.connect(this.aOut)

    this.dry = gain(1)
    this.scene = gain(1)
    this.dry.connect(this.scene).connect(this.mix)
    for (let i = 0; i < STEMS; i++) {
      const s = gain(solo && i !== AIR ? 0 : 1)
      const a = n(ac.createAnalyser())
      a.fftSize = 256
      s.connect(a)
      s.connect(this.dry)
      this.stems.push(s)
      this.an.push(a)
    }

    // The pads/choir pump on the kick, and Layer-1 sub-bass sidechain-ducks crisply under every kick!
    this.pump = gain(1)
    this.pump.connect(this.stems[AIR]!)
    this.subDuck = gain(1)
    this.subDuck.connect(this.stems[BASS]!)

    // The room: music sends (cut dead at the freeze) and the glass's own (always rings).
    const conv = n(ac.createConvolver())
    conv.normalize = false
    conv.buffer = roomIR(ac)
    this.revIn = gain(1)
    const revHp = biq("highpass", 180, 0.7)
    const revLp = biq("lowpass", 5200, 0.5)
    this.revOut = gain(REV_LEVEL)
    this.revIn.connect(revHp).connect(conv).connect(revLp).connect(this.revOut).connect(this.mix)
    const conv2 = n(ac.createConvolver())
    conv2.normalize = false
    conv2.buffer = roomIR(ac)
    this.glass = gain(1)
    this.glass.connect(this.mix)
    const glassRev = gain(0.95)
    this.glass.connect(conv2).connect(glassRev).connect(this.mix)

    // A dotted-eighth ping-pong for the leads and the glock, dark and thin so it never clouds.
    this.echoIn = gain(1)
    const echoOut = gain(0.5)
    const dL = n(ac.createDelay(1.5)), dR = n(ac.createDelay(1.5))
    dL.delayTime.value = 3 * this.s16
    dR.delayTime.value = 3 * this.s16
    const eLp = biq("lowpass", 3000, 0.6)
    const eHp = biq("highpass", 380, 0.6)
    const fb = gain(0.36)
    const merge = n(ac.createChannelMerger(2))
    this.echoIn.connect(eHp).connect(eLp).connect(dL)
    dL.connect(merge, 0, 0)
    dL.connect(dR)
    dR.connect(merge, 0, 1)
    dR.connect(fb).connect(dL)
    merge.connect(echoOut).connect(this.dry)

    // The amps: a soft clip, then a cabinet (180 Hz – 3.4 kHz, a 420 Hz body, a 2.6 kHz scoop).
    const amp = (panAt: number, hpHz: number, out: number, rev: number): GainNode => {
      const input = gain(1.6)
      const sh = n(ac.createWaveShaper())
      sh.curve = GUITAR_CURVE
      sh.oversample = "2x"
      const o = gain(out)
      const pn = n(ac.createStereoPanner())
      pn.pan.value = panAt
      input.connect(sh).connect(biq("highpass", hpHz, 0.7)).connect(biq("peaking", 420, 0.9, 2.5))
        .connect(biq("lowpass", 3400, 0.7)).connect(biq("lowpass", 3400, 0.6)).connect(biq("peaking", 2600, 1.1, -6)).connect(o)
      o.connect(pn).connect(this.stems[LEAD]!)
      pn.connect(gain(rev)).connect(this.revIn)
      return input
    }
    this.ampL = amp(-0.8, 180, 0.095, 0.1)
    this.ampR = amp(0.8, 180, 0.095, 0.1)
    this.ampLead = amp(0.2, 220, 0.11, 0.14)
    this.ampLead.connect(gain(0.03)).connect(this.echoIn)
    // The lead synth's vocal formant lift and roof, shared by every note.
    this.leadBus = gain(1)
    const leadOut = biq("lowpass", 4000, 0.5)
    this.leadBus.connect(biq("peaking", 1150, 1.4, 4)).connect(leadOut).connect(this.stems[LEAD]!)
    leadOut.connect(gain(0.2)).connect(this.echoIn)
    leadOut.connect(gain(0.22)).connect(this.revIn)

    // Layer-2 Slap/Pick Bass Crossover (>98 Hz HP -> SansAmp grit -> 940 Hz +4.4 dB snarl -> 3150 Hz cab roof)
    this.bassTopBus = gain(1)
    const bassShaper = n(ac.createWaveShaper())
    bassShaper.curve = BASS_CURVE
    bassShaper.oversample = "2x"
    const bassTopOut = gain(0.76)
    this.bassTopBus
      .connect(biq("highpass", 98, 0.75))
      .connect(bassShaper)
      .connect(biq("peaking", 940, 1.1, 4.4))
      .connect(biq("lowpass", 3150, 0.65))
      .connect(bassTopOut)
      .connect(this.stems[BASS]!)
    bassTopOut.connect(gain(0.05)).connect(this.revIn)

    this.noise = ac.createBuffer(1, Math.ceil(ac.sampleRate * 2), ac.sampleRate)
    const nd = this.noise.getChannelData(0)
    const r = rng(0x2545f491)
    for (let i = 0; i < nd.length; i++) nd[i] = r() * 2 - 1
  }

  /* ---------------------------------------------------------------- transport */

  /** Play from `from`'s first bar, or (a held arrow) from `bar` inside the lead-in. */
  begin(from: Phase, bar = PHASE_START[from]): void {
    this.bar = bar
    this.step = 0
    // The glockenspiel picks up its line where the bar would have it (8 notes a bar).
    this.leadIdx = from === "leadin" ? Math.max(0, (bar - PHASE_START.leadin) * 8) : 0
    this.running = true
    this.nextTime = this.ac.currentTime + 0.08
    if (!this.realtime) return
    this.interval = setInterval(this.tick, TICK_MS)
    this.pumpFrames()
    this.tick()
  }

  runAll(): void { while (this.running) this.scheduleNext() }

  /** Offline: schedule everything that starts before `t`, as the live clock would with its lookahead. */
  runUntil(t: number): void { while (this.running && this.nextTime < t) this.scheduleNext() }

  jump(phase: Phase): void { if (!this.dead && this.running) this.pendingJump = phase }

  stepLead(): boolean {
    if (this.dead || !this.running || this.schedPhase !== "leadin") return false
    this.manualLead = true
    this.pendingLead = true
    return true
  }

  release(): void {
    if (this.dead || this.releasing) return
    this.releasing = true
    this.running = false
    this.stopClock()
    const t = this.ac.currentTime
    for (const p of [this.dry.gain, this.revOut.gain]) {
      p.cancelScheduledValues(t)
      p.setValueAtTime(p.value, t)
      p.setTargetAtTime(0, t, 0.22)
    }
    this.q.length = 0
    this.qi = 0
    this.setPhase("idle", this.bar, "still")
    this.later(RELEASE_TAIL, () => this.kill(false))
  }

  kill(silent: boolean): void {
    if (this.dead) return
    this.dead = true
    this.running = false
    this.stopClock()
    for (const id of this.timers) clearTimeout(id)
    this.timers.length = 0
    const t = this.ac.currentTime
    try {
      this.out.gain.cancelScheduledValues(t)
      this.out.gain.setValueAtTime(this.out.gain.value, t)
      this.out.gain.linearRampToValueAtTime(0, t + 0.03)
    } catch { /* context closed */ }
    const end = t + 0.05
    for (const h of this.hits) for (const s of h.srcs) { try { s.stop(end) } catch { /* stopped */ } }
    const wasIdle = this.phase === "idle"
    this.phase = "idle"
    const teardown = (): void => {
      for (const h of this.hits) for (const nd of h.nodes) disconnect(nd)
      this.hits.clear()
      for (const nd of this.nodes) disconnect(nd)
    }
    if (this.realtime) setTimeout(teardown, 120)
    this.onGone()
    if (!silent) {
      if (!wasIdle) this.cb.onPhase?.("idle", this.bar, "still")
      this.cb.onStop?.()
    }
  }

  meters(): StemLevels {
    const m = this.meterOut
    if (this.dead) {
      for (let i = 0; i < 6; i++) m.levels[i] = 0
      m.energy = 0
      return m
    }
    const buf = this.meterBuf ??= new Float32Array(256)
    for (let i = 0; i < 6; i++) {
      this.an[i]!.getFloatTimeDomainData(buf)
      let s = 0
      for (let k = 0; k < buf.length; k++) s += buf[k]! * buf[k]!
      const lvl = Math.min(1, Math.max(0, (10 * Math.log10(s / buf.length + 1e-12) + 48) / 42))
      m.levels[i] = Math.max(lvl, m.levels[i]! * 0.82)
      m.hits[i] = this.hitCount[i]!
    }
    this.aOut.getFloatTimeDomainData(buf)
    let s = 0
    for (let k = 0; k < buf.length; k++) s += buf[k]! * buf[k]!
    m.energy = Math.max(Math.min(1, Math.max(0, (10 * Math.log10(s / buf.length + 1e-12) + 36) / 30)), m.energy * 0.85)
    return m
  }

  private pumpFrames(): void {
    if (typeof requestAnimationFrame !== "function") return
    const frame = (): void => {
      if (this.dead) return
      this.raf = requestAnimationFrame(frame)
      this.drain()
    }
    this.raf = requestAnimationFrame(frame)
  }

  private stopClock(): void {
    if (this.interval !== null) { clearInterval(this.interval); this.interval = null }
    if (this.raf && typeof cancelAnimationFrame === "function") cancelAnimationFrame(this.raf)
    this.raf = 0
  }

  private later(seconds: number, f: () => void): void {
    if (!this.realtime) return
    this.timers.push(setTimeout(f, Math.max(0, seconds * 1000)))
  }

  private readonly tick = (): void => {
    if (this.dead) return
    if (this.running) {
      const now = this.ac.currentTime
      while (this.running && this.nextTime < now - 0.05) this.advance()
      while (this.running && this.nextTime < now + LOOKAHEAD) this.scheduleNext()
    }
    this.drain()
  }

  private drain(): void {
    const now = this.ac.currentTime + 0.004
    while (this.qi < this.q.length && this.q[this.qi]!.t <= now) this.q[this.qi++]!.f()
    if (this.qi > 512) { this.q.splice(0, this.qi); this.qi = 0 }
  }

  private emit(t: number, f: () => void): void { if (this.realtime) this.q.push({ t, f }) }

  private setPhase(p: RequiemPhase, bar: number, gear: Gear): void {
    this.phase = p
    this.cb.onPhase?.(p, bar, gear)
  }

  private advance(): void {
    const curS16 = stepS16At(this.baseS16, this.bar, this.step)
    this.nextTime += curS16
    if (++this.step === 16) { this.step = 0; this.bar++ }
  }

  private finish(t: number): void {
    this.marks.push({ phase: "idle", bar: this.bar, gear: "still", t: t + TAIL_SECONDS })
    this.running = false
    this.stopClock()
    if (!this.realtime) return
    this.pumpFrames()
    this.later(t - this.ac.currentTime + (this.solo ? RELEASE_TAIL : TAIL_SECONDS), () => this.kill(false))
  }

  private scheduleNext(): void {
    const t = this.nextTime
    if (this.pendingJump && this.step % 4 === 0) {
      const to = this.pendingJump
      this.pendingJump = null
      this.bar = PHASE_START[to]
      this.step = 0
      this.forcePhase = true
      this.vocLastFreq = 0
      for (const h of this.hits) for (const s of h.srcs) { try { s.stop(t + 0.03) } catch { /* stopped */ } }
      if (to === "leadin") { this.leadIdx = 0; this.manualLead = false; this.pendingLead = false }
    }
    const bar = this.bar, step = this.step
    if (bar >= END_BAR || (this.solo && bar >= 12)) { this.finish(t); return }
    this.s16 = stepS16At(this.baseS16, bar, step)
    this.barDur = spanSecondsAt(this.baseS16, bar, 0, 16)
    const phase = phaseOf(bar)
    const gear = gearOf(phase, bar)
    if (phase !== this.schedPhase || this.forcePhase) {
      this.schedPhase = phase
      this.schedGear = gear
      this.forcePhase = false
      if (phase === "freeze") {
        // The freeze-frame: the whole band and its room cut dead in 3 ms, every source stopped so nothing
        // bleeds back when the pickup reopens the bus; only the glass rings.
        this.dry.gain.setTargetAtTime(0, t, 0.003)
        this.revOut.gain.setTargetAtTime(0, t, 0.02)
        for (const h of this.hits) for (const s of h.srcs) { try { s.stop(t + 0.03) } catch { /* stopped */ } }
      } else {
        this.dry.gain.setTargetAtTime(1, t, phase === "verdict" ? 0.0015 : 0.005)
        this.revOut.gain.setTargetAtTime(REV_LEVEL, t, phase === "return" ? this.barDur / 4 : 0.02)
      }
      this.marks.push({ phase, bar, gear, t })
      this.emit(t, () => this.setPhase(phase, bar, gear))
    } else if (gear !== this.schedGear) {
      this.schedGear = gear
      this.marks.push({ phase, bar, gear, t })
      this.emit(t, () => this.setPhase(phase, bar, gear))
    }

    if (step === 0) {
      this.scene.gain.setTargetAtTime(sceneAt(bar), t, 0.02)
      if (bar === 12) this.revOut.gain.setTargetAtTime(REV_LEVEL * 1.32, t, 0.08)
      if (bar === 14) this.revOut.gain.setTargetAtTime(REV_LEVEL, t, 0.06)
    }
    const ev: BeatEvent = { phase, bar, step16: step, gear, kick: 0, snare: 0, sub: 0, hat: 0, choir: 0, bell: 0 }
    this.arrange(t, bar, step, phase, ev)
    this.emit(t, () => this.cb.onBeat?.(ev))
    this.advance()
  }

  /* ---------------------------------------------------------------- arrangement */

  private arrange(t: number, bar: number, step: number, phase: Phase, ev: BeatEvent): void {
    const s16 = this.s16, B = this.barDur
    const vId = this.variantMeta.variantIndex
    const tr = this.variantMeta.transpose
    const rawChord = chordAt(bar, step)
    const chord = transposeChord(rawChord, tr, bar)
    const changed = step === 0 || rawChord !== chordAt(bar, step - 1)
    const span = spanSecondsAt(this.baseS16, bar, step, spanOf(bar, step))
    const at = (pat: string | null | undefined): number => (pat ? velOf(pat[step]) : 0)

    /* ---- 1. Mysterious 3-bar lead-in (Bars -3..-1): whisper music-box -> pulsing sub & pad -> slap slide & anime fill ---- */
    if (phase === "leadin") {
      const barK = step / 15
      const progress = Math.min(1, (bar + 3 + step / 16) / 3)
      if (step % 2 === 0 && (!this.manualLead || this.pendingLead)) {
        this.pendingLead = false
        const idx = this.leadIdx++
        const midi = LEAD_IN_GLOCK[idx % LEAD_IN_GLOCK.length]! + tr
        const gVel = bar === -3 ? 0.36 + 0.16 * barK : bar === -2 ? 0.52 + 0.18 * barK : 0.72 + 0.18 * barK
        this.glock(t, midi, gVel, bar === -3 ? 0.48 : 0.35)
        if (vId === 2) this.chip(t, midi, gVel * 0.45, (step & 2) === 0 ? -0.35 : 0.35, s16 * 1.4)
        if (bar === -3 && (step === 0 || step === 8)) this.glock(t, Math.min(midi + 12, 100), 0.15 + 0.05 * barK, 0.52)
        ev.bell = Math.max(ev.bell, 0.18 + 0.42 * progress)
        this.emit(t, () => this.cb.onLeadStep?.(idx))
      }
      if (bar === -3) {
        if (step === 8) this.pad(t, chord, 0.1, 8 * s16, 0.08)
      } else if (bar === -2) {
        if (changed) this.pad(t, chord, step === 0 ? 0.26 : 0.35, span, step === 0 ? 0.2 : 0.36)
        if (step === 0) {
          this.chime(t, [75 + tr, 77 + tr, 82 + tr, 89 + tr], 0.24, false)
          this.kickHit(t, 0.36)
          ev.kick = 0.36
          ev.bell = Math.max(ev.bell, 0.3)
        }
        if (step === 4) this.riser(t, t + 12 * s16, 0.095, 340, 2200)
        if (step === 8) { this.kickHit(t, 0.46); ev.kick = 0.46 }
        const hv2 = at("x...o...x...o.x.")
        if (hv2) { this.drum("hatC", t, hv2 * (0.28 + 0.14 * barK), HATS); ev.hat = hv2 * 0.35 }
        const pv2 = at("X.......x.......")
        if (pv2) this.piano(t, [...chord.tones, chord.tones[0]! + 12], pv2 * (0.3 + 0.12 * barK), 3.2 * s16, 0, 0)
      } else {
        if (changed) this.pad(t, chord, 0.44, span, 0.48)
        const hv1 = at("xoxoxoxo........")
        if (hv1) { this.drum("hatC", t, hv1 * 0.76, HATS); ev.hat = hv1 * 0.6 }
        const pv1 = at("X..x..X.........")
        if (pv1) {
          this.piano(t, [...chord.tones, chord.tones[0]! + 12], pv1 * 0.84, step === 0 ? 3.5 * s16 : 1.6 * s16, 0, 0)
          if (step === 0 || step === 6) this.brass(t, chord, 0.72, 1.8 * s16, 0.65)
          ev.bell = Math.max(ev.bell, 0.38)
        }
        if (step === 0) { this.kickHit(t, 0.78); this.riser(t, t + B - s16, 0.22, 420, 4100); ev.kick = 0.78 }
        if (step === 6) { this.kickHit(t, 0.72); ev.kick = 0.72 }
        if (step >= 8) {
          const k = step - 8
          if (k < 2) { this.snareHit(t, 0.74 + 0.12 * k, k === 0); ev.snare = 0.8 }
          else {
            this.tom(t, [277, 247, 208, 175, 147, 117][k - 2]!, 0.76 + 0.04 * k)
            if (k >= 3) this.snareHit(t + s16 / 2, 0.72 + 0.04 * k, false)
            ev.snare = 0.76
          }
          if (k === 0 || k === 4 || k === 6) { this.kickHit(t, 0.82); ev.kick = 0.82 }
        }
      }
    }

    /* ---- 2. Section hits, Pre-Chorus Chimes, Bar 7 Beat-4 Total Stop, Bar 12 Hush, Bar 13 Pivot, Bar 17 Avalanche ---- */
    if (bar === 0 && step === 0) {
      this.drum("crash", t, 0.95, HATS)
      this.impact(t, 0.82, 115, 42)
      this.brass(t, chord, 0.88, 2.8 * s16, 0.65)
      ev.bell = 0.75; ev.sub = 1
    }
    if (bar === 2 && step === 0) this.drum("crash", t, 0.62, HATS)
    if (bar === 3 && step === 8) this.riser(t, t + 8 * s16, 0.18, 500, 4100)
    if (bar === 4 && step === 0) {
      this.impact(t, 0.48, 100, 42)
      this.chime(t, [72 + tr, 75 + tr, 79 + tr, 86 + tr], 0.46, false)
      ev.bell = 0.65; ev.sub = 0.95
    }
    if (bar === 5 && step === 0) { this.chime(t, [74 + tr, 77 + tr, 81 + tr, 88 + tr], 0.44, false); ev.bell = 0.55 }
    if (bar === 6 && step === 0) { this.drum("crash", t, 0.72, HATS); this.impact(t, 0.65, 110, 44) }
    if (bar === 7) {
      if (step === 0) this.riser(t, t + 12 * s16, 0.3, 380, 4600)
      if (step === 10 || step === 11) this.snareHit(t + s16 / 2, 0.78 + 0.1 * (step - 10), false)
      if (step === 12) {
        const f7t = transposeChord(F7, tr, 7)
        this.snareHit(t, 1, true)
        this.kickHit(t, 1)
        this.brass(t, f7t, 0.96, 1.05 * s16, 0.95)
        this.power(t, f7t, 1.05 * s16, 1, "open")
        this.chime(t, [77 + tr, 81 + tr, 84 + tr, 87 + tr], 0.72, false)
        this.glock(t, Math.min(93 + tr, 100), 0.65, 0.32)
        ev.snare = 1; ev.kick = 1; ev.bell = 0.95
      }
    }
    if ((bar === 8 || bar === 14 || bar === 16) && step === 0) {
      this.drum("crash", t, 1, HATS)
      this.impact(t, 1, 132, 40)
      this.chime(t, bar >= OVERDRIVE ? [79 + tr, 84 + tr, 88 + tr, 91 + tr] : [77 + tr, 82 + tr, 86 + tr, 89 + tr], 0.34, false)
      ev.bell = 1; ev.sub = 1; ev.kick = 1
    }
    if (bar === 12 && step === 0) {
      // Intimate hush & tempo slowdown (~82 BPM) at Bar 12.0: gentle cymbal wash + Ebmaj9 celesta bell + stereo cloud-rain!
      this.vocLastFreq = 0
      this.drum("crash", t, 0.18, HATS)
      this.chime(t, [74 + tr, 77 + tr, 79 + tr, 86 + tr], 0.23, false)
      this.cloudRain(t, spanSecondsAt(this.baseS16, 12, 0, 32))
      ev.bell = 0.35
    }
    if ((bar === 9 || bar === 10 || bar === 11 || bar === 15 || bar === 17) && step === 0) {
      this.drum("crash", t, 0.62, HATS); ev.bell = Math.max(ev.bell, 0.4)
    }
    if (bar === 11 && step >= 12) {
      this.tom(t, [233, 196, 165, 131][step - 12]!, 0.85)
      if (step === 12 || step === 14) this.kickHit(t, 0.84)
      if (step === 15) this.snareHit(t + s16 / 2, 0.88, false)
      ev.snare = Math.max(ev.snare, 0.7)
    }
    if (bar === 13) {
      const g7p = transposeChord(G7_PIVOT, tr, 13)
      if (step === 8) this.riser(t, t + spanSecondsAt(this.baseS16, 13, 8, 8), 0.32, 440, 5200)
      if (step === 11) {
        this.choir(t, g7p, 0.56, spanSecondsAt(this.baseS16, 13, 11, 5), false)
        this.tom(t, 196, 0.44)
      }
      if (step >= 12) {
        const rk = step - 12
        this.tom(t, [247, 208, 175, 147][rk]!, 0.78 + 0.055 * rk)
        this.brass(t, g7p, 0.68 + 0.08 * rk, 0.98 * s16, 0.9)
        if (step % 2 === 0) this.kickHit(t, 0.84 + 0.05 * rk)
        if (step >= 14) this.snareHit(t + s16 / 2, 0.94, false)
        ev.snare = 0.85; ev.bell = 0.68
      }
    }
    if (bar === 14 && step === 0) {
      this.vocLastFreq = 0
      this.drum("crash", t, 1, HATS)
      this.piano(t, [53, 57, 60, 64, 65, 69, 72, 76, 77, 81].map(m => m + tr), 0.85, 6 * s16, 0.012, 0)
    }
    if (bar === 16 && step === 0) this.riser(t, t + 2 * B - 4 * s16, 0.18, 300, 4400)
    if (bar === 17 && step >= 8) {
      this.tom(t, [262, 233, 208, 175, 156, 131, 117, 98][step - 8]!, 0.88 + 0.015 * (step - 8))
      if (step === 8 || step === 12) {
        this.snareHit(t, 1, true)
        this.drum("crash", t, 0.9, HATS)
        this.brass(t, chord, 1, 3.2 * s16, 1)
        this.power(t, chord, 3.6 * s16, 1, "wall")
        this.piano(t, [...chord.tones, chord.tones[0]! + 12], 0.92, 3 * s16, 0, 0)
        ev.bell = 0.95
      }
      if (step >= 14) this.snareHit(t + s16 / 2, 0.96, false)
      ev.snare = Math.max(ev.snare, 0.85)
    }

    /* ---- 3. Drums (Route-Specific Genre Grooves) ---- */
    const kit = kitForVariant(vId, bar)
    if (kit) {
      let v = at(kit.kick)
      if (v) { this.kickHit(t, v); ev.kick = Math.max(ev.kick, v) }
      v = at(kit.snare)
      if (v) { this.drum("snare", t, v, SNARE, 0.1); ev.snare = Math.max(ev.snare, v) }
      v = at(kit.clap)
      if (v) this.drum("clap", t, v * 0.74, SNARE, 0.12)
      v = at(kit.hat)
      if (v) { this.drum("hatC", t, v * 0.75, HATS); ev.hat = Math.max(ev.hat, v) }
      v = at(kit.ohat)
      if (v) { this.drum("hatO", t, v * 0.7, HATS); ev.hat = Math.max(ev.hat, v) }
      v = at(kit.ride)
      if (v) { this.drum("hatO", t, v * 0.56, HATS); ev.hat = Math.max(ev.hat, v) }
    }

    /* ---- 4. Dual-Layer Monster Sub + Slap-Funk / Genre Bass ---- */
    if (bar >= -3 && bar < 18) {
      const bSpec = bassEventForVariant(vId, bar, step, chord, tr)
      if (bSpec) {
        const scale = bar === -2 ? 0.66 : bar < 0 ? 0.80 : bar >= 12 && bar < OVERDRIVE ? 0.94 : bar >= 4 && bar < 6 ? 1.04 : 1
        this.bassSpec(t, bSpec, scale)
        if (bSpec.withSub || bSpec.mode === "pop") ev.sub = Math.max(ev.sub, 0.72 * bSpec.vel)
      }
    }

    /* ---- 5. Rhythm guitar ---- */
    const gc = guitarPatForVariant(vId, bar)?.[step]
    if (gc && gc !== ".") {
      const mode = gc === "W" || gc === "w" ? "wall" : gc === "X" || gc === "x" ? "open" : "mute"
      const len = mode === "mute" ? 1 * 0.8 : bar === 12 || bar === 13 ? 1.2 : 2 * 0.98
      this.power(t, chord, len * s16, gc === gc.toUpperCase() ? 1 : 0.78, mode)
    }

    /* ---- 6. Piano ---- */
    const pv = at(pianoPatForVariant(vId, bar))
    if (pv) {
      const shimmer = bar >= 8 || (bar === 6 && step >= 8) || bar === 7 || vId === 4
      const voicing = shimmer ? chord.tones.map(m => m + 12) : [...chord.tones, chord.tones[0]! + 12]
      const pVel = pv * (bar >= 12 && bar < OVERDRIVE ? 0.56 : shimmer ? 0.78 : 0.85)
      this.piano(t, voicing, pVel, (step % 8 === 0 ? 2.4 : 1.5) * s16, 0, 0)
      ev.bell = Math.max(ev.bell, 0.22 * pv)
    }

    /* ---- 7. Harmony beds: shimmer pad & "la-ahh!" formant choir ---- */
    if (changed && bar >= 0 && bar < 18 && !(bar === 7 && step >= 12)) {
      const bright = bar >= 12 && bar < OVERDRIVE ? 0.18 : bar >= 8 ? 1 : bar >= 6 ? 0.65 : bar >= 4 ? 0.25 : 0.15
      const pVel = bar >= 8 && bar < 12 ? 0.62 : bar >= OVERDRIVE ? 0.66 : bar >= 4 && bar < 6 ? 0.3 : bar >= 12 && bar < OVERDRIVE ? 0.16 : 0.44
      this.pad(t, chord, pVel, span, bright)
      if ((bar >= 8 && bar < 12) || bar >= OVERDRIVE) {
        this.choir(t, chord, bar >= APOCALYPSE ? 1 : bar >= OVERDRIVE ? 0.92 : 0.86, span, false)
        ev.choir = 1
      }
    }

    /* ---- 7b. Route-Specific Genre Accompaniment Signatures ---- */
    if ((phase === "lockin" || phase === "choir") && !(bar === 11 && step >= 12)) {
      if (vId === 2) {
        const arpT = chord.tones[step % chord.tones.length]! + ((step & 2) === 0 ? 12 : 24)
        this.chip(t, Math.min(arpT, 98), 0.56, (step & 1) === 0 ? -0.55 : 0.55, s16 * 0.72)
      } else if (vId === 3) {
        const wob = at("X..X..X...X.X...")
        if (wob) {
          this.brass(t, chord, wob * 0.68, 2.2 * s16, 0.82)
          this.pad(t, chord, wob * 0.48, 2.4 * s16, 0.92)
        }
        if ((step & 1) === 0) {
          const km = chord.tones[(step >> 1) % chord.tones.length]! + 24
          this.harp(t, Math.min(km, 96), 0.52, (step & 2) === 0 ? -0.48 : 0.48)
        }
      } else if (vId === 5) {
        const tm = chord.tones[ARP_WALK[step]! % chord.tones.length]! + 12
        this.harp(t, Math.min(tm, 96), (step & 1) === 1 ? 0.68 : 0.42, (step & 1) === 0 ? -0.62 : 0.62)
        if ((step & 3) === 2) this.pad(t, chord, 0.46, 1.8 * s16, 0.95)
      } else if (vId === 6) {
        const cw = CELESTA_WALK[step]!
        const sm = chord.tones[cw % chord.tones.length]! + 12 * (1 + Math.floor(cw / chord.tones.length))
        if ((step & 1) === 0) this.harp(t, Math.min(sm, 96), 0.56, -0.5)
        else this.glock(t, Math.min(sm, 98), 0.28, 0.24)
      }
    }

    /* ---- 8. Distinct Melodic Parts ---- */
    const sing = (notes: readonly Note[], shift: number, bright: number, harmony: boolean, octaveSparkle: boolean): void => {
      for (const [ns, nm, nl] of notes) {
        if (ns !== step) continue
        const midi = nm + shift
        const vel = noteVel(ns, nl)
        this.lead(t, midi, nl * s16 * 0.96, vel, bright, this.lastLeadMidi, 0.12)
        this.lastLeadMidi = midi
        if (harmony) {
          const h = harmonyUnder(midi, chord)
          this.lead(t, h, nl * s16 * 0.96, vel * 0.65, bright * 0.65, this.lastHarmMidi, -0.38)
          this.lastHarmMidi = h
        }
        if (octaveSparkle) {
          const spM = midi + 12 > 98 ? midi : midi + 12
          this.chip(t, spM, vel * 0.44, 0.34, nl * s16 * 0.88)
          if (nl >= 3) this.glock(t, spM, vel * 0.34, 0.28)
        }
      }
    }

    if (phase === "lockin") {
      const riffHit = introRiffForVariant(vId, bar, step)
      if (riffHit) {
        const [nmRaw, nl] = riffHit
        const nm = nmRaw + tr
        const vel = noteVel(step, nl)
        if (vId === 1) {
          this.brassHorn(t, nm, vel, nl * s16 * 0.94)
          this.lead(t, nm, nl * s16 * 0.92, vel * 0.86, 0.95, this.lastLeadMidi, 0.16)
          this.lastLeadMidi = nm
        } else if (vId === 2) {
          this.chip(t, nm, vel, -0.25, nl * s16 * 0.9)
          this.glock(t, Math.min(nm + 12, 99), vel * 0.36, 0.28)
        } else if (vId === 3 || vId === 5) {
          sing([[step, nmRaw, nl]], tr, 0.88, bar >= 2, vId === 3)
        } else if (vId === 4) {
          this.brassHorn(t, nm, vel * 0.88, nl * s16 * 0.9)
          this.glock(t, nm, vel * 0.44, 0.3)
        } else if (vId === 6) {
          sing([[step, nmRaw, nl]], tr, 0.82, true, false)
          this.brassHorn(t, nm, vel * 0.72, nl * s16 * 0.92)
        } else {
          this.guitar(t, nm, vel, nl * s16 * 0.94, nl >= 3)
          this.chip(t, nm, vel * 0.86, -0.28, nl * s16 * 0.86)
        }
        if (bar >= 2 && vId !== 3 && vId !== 5) this.chip(t, harmonyUnder(nm, chord), vel * 0.52, 0.32, nl * s16 * 0.84)
        if (step === 0 || step === 3 || step === 11 || step === 14 || (bar === 3 && step === 4)) {
          this.brass(t, chord, vel * 0.74, Math.min(nl, 2.2) * s16, 0.75)
        }
        ev.bell = Math.max(ev.bell, 0.28 * vel)
      }
      if ("..x...x...x...x."[step] === "x") this.glock(t, Math.min(chord.tones[(step >> 2) % chord.tones.length]! + 24, 99), 0.34, 0.25)
    }

    if (phase === "doubletime") {
      const preBright = bar === 7 && step >= 14 ? 0.95 : bar < 6 ? 0.36 : 0.66
      sing(PRE[bar - 4]!, tr, preBright, bar >= 6, bar === 7 && step >= 14)
      const tones = chord.tones
      if (bar < 6) {
        const cw = CELESTA_WALK[step]!
        const celM = tones[cw % tones.length]! + 12 * (1 + Math.floor(cw / tones.length))
        if (step % 2 === 0) this.glock(t, Math.min(celM, 98), 0.42, 0.32)
        else this.harp(t, Math.min(celM, 96), 0.58, (step & 2) === 0 ? -0.52 : 0.52)
        if (step % 4 === 0) ev.bell = Math.max(ev.bell, 0.34)
      } else {
        const climb = bar === 6 ? (step >= 8 ? step - 8 : -1) : (step < 12 ? step : -1)
        if (climb >= 0) {
          const n = tones.length
          const midi = tones[climb % n]! + 12 * (1 + Math.floor(climb / n))
          this.glock(t, Math.min(midi, 100), 0.32 + 0.032 * climb, 0.18)
          if (climb % 4 === 0) ev.bell = Math.max(ev.bell, 0.32)
        }
      }
    }

    if (phase === "choir") {
      const cIdx = bar - 8
      const peakSparkle = vId === 2 || (cIdx === 0 && step === 14) || (cIdx === 2 && step === 10) || (cIdx === 3 && step === 6)
      const hookRow = hookNotesForVariant(vId, cIdx)
      sing(hookRow, tr, 0.78, true, peakSparkle)
      if (vId === 1) {
        const hit = hookRow.find(([ns]) => ns === step)
        if (hit) this.brassHorn(t, hit[1] + tr, 0.72, hit[2] * s16 * 0.9)
      }
      const brPat = bar === 9 ? "X.x.....X......." : bar === 11 ? "X.....x.X......." : "X.......X.....x."
      const brV = at(brPat)
      if (brV) this.brass(t, chord, brV * 0.72, 1.8 * s16, 0.78)
      if (step === 0 || step === 8) { this.glock(t, Math.min(chord.tones[chord.tones.length - 1]! + 24, 99), 0.42, 0.3); ev.bell = Math.max(ev.bell, 0.42) }
    }

    if (phase === "rain") {
      if (bar < OVERDRIVE) {
        // Bars 12..13 (~82 BPM, ~5.58 s): HEMO-CHAN'S SLOWED RAINY SPOTLIGHT MULTI-FORMANT VOCODER SINGING SOLO!
        if (changed && !(bar === 13 && step >= 10)) {
          this.subVoice(t, subMidiFor(chord.bass), subMidiFor(chord.bass), span * 0.98, 0.3, 0.085)
          ev.sub = Math.max(ev.sub, 0.28)
        }
        const tones = chord.tones
        const rw = RAIN_CELESTA_WALK[step]!
        const celM = Math.min(tones[rw % tones.length]! + 12 * (1 + Math.floor(rw / tones.length)), 96)
        if (bar === 12 || step < 12) {
          if (step % 2 === 0) this.glock(t, celM, 0.25, 0.42)
          else this.harp(t, celM, 0.32, (step & 2) === 0 ? -0.46 : 0.46)
          if (step % 4 === 0) ev.bell = Math.max(ev.bell, 0.28)
        }
        const soloNotes = RAIN_SOLO_BY_VARIANT[vId]?.[bar - 12] ?? RAIN_SOLO_BY_VARIANT[0]![bar - 12]
        const vNote = soloNotes.find(n => n.step === step)
        if (vNote) {
          const isLaunch = bar === 13 && step >= 11
          const dur = spanSecondsAt(this.baseS16, bar, step, vNote.len16) * (isLaunch ? 1.01 : 0.98)
          this.vocoderNote(t, vNote, tr, chord, dur, isLaunch ? 1.28 : 1)
          if (vNote.midi >= 91) this.glock(t, Math.min(vNote.midi + tr, 98), isLaunch ? 0.3 : 0.18, 0.42)
        }
        ev.choir = bar === 13 && step >= 11 ? 1 : 0.85
      } else {
        const hIdx = bar === 17 ? 4 : bar - OVERDRIVE
        sing(hookNotesForVariant(vId, hIdx), tr + 2, 1, true, true)
        const fanfare = FANFARE_COUNTER[bar]
        if (fanfare) {
          for (const [fs, fm, fl] of fanfare) {
            if (fs === step) this.brassHorn(t, fm + tr, 0.92, fl * s16 * 0.95)
          }
        }
        if (!(bar === 17 && step >= 8)) {
          const tones = chord.tones
          const midi = Math.min(tones[ARP_WALK[step]! % tones.length]! + 12 * (1 + Math.floor(ARP_WALK[step]! / tones.length)), 98)
          this.harp(t, midi, step % 4 === 0 ? 0.92 : 0.68, step % 2 === 0 ? -0.54 : 0.54)
        }
        const stab = "X.....x.X.....x."[step]
        if (stab !== "." && !(bar === 17 && step >= 8)) {
          this.brass(t, chord, stab === "X" ? 0.88 : 0.74, 2 * s16, 0.9)
          ev.bell = Math.max(ev.bell, bar >= APOCALYPSE ? 0.64 : 0.48)
        }
      }
    }

    /* ---- Bar 18, the blood eclipse: glass-crack + tonic music-box dragged down into D Phrygian + 40 Hz sub-drop ---- */
    if (bar === 18 && step === 0) {
      this.bloodEclipse(t)
      this.musicBox(t, MUSIC_BOX.map(m => m + tr), 1, t + 2 * s16)
      ev.bell = 1; ev.sub = 0.85; ev.choir = 0.5
    }
    if (bar === 18 && step === 2) { this.abyss(t + 0.08, t + 14 * s16, t + 14 * s16 + B - s16 / 2); ev.sub = 0.7 }
    if (bar === 18 && (step === 8 || step === 11)) { this.darkBoom(t, step === 8 ? 0.22 : 0.15); ev.sub = 0.5 }

    /* ---- Bar 19, the dark inhale: a reverse-suck metallic riser, a broken music box falling ---- */
    if (bar === 19) {
      if (step === 0) { this.darkSuck(t, t + B - s16 / 2); ev.sub = 0.6 }
      const lift = step / 15
      this.glitchBox(t, DARK_BOX[step]!, DARK_BOX_CENTS[step]!, 0.55 + 0.35 * lift, step % 2 === 0 ? -0.45 : 0.45)
      if (step % 2 === 1) this.glitchBox(t + s16 / 2, DARK_BOX[step]!, -2 * DARK_BOX_CENTS[step]!, 0.4 + 0.3 * lift, step % 4 === 1 ? 0.7 : -0.7)
      ev.bell = 0.25 + 0.35 * lift
      if (step % 4 === 0 || step >= 12) { this.kickHit(t, 0.45 + 0.035 * step); ev.kick = 0.5 + 0.03 * step }
      if (step === 15) this.dry.gain.setTargetAtTime(0, t + s16 / 2, 0.002)
    }

    /* ---- Bars 20..21, the dark stinger: cathedral sub-boom, dual bronze iron bells, vault lock-shut & D Phrygian wall ---- */
    if (bar === 20 && step === 0) {
      this.drum("crash", t, 0.78, HATS)
      this.kickHit(t, 1)
      this.darkBoom(t, 1)
      this.ironBell(t, D3, 1)
      this.ironBell(t, D2, 0.8)
      this.vaultLock(t, 1)
      this.impact(t, 1, 145, 29)
      this.power(t, D_DARK, 0.85 * B, 0.82, "wall")
      this.brass(t, D_DARK, 0.8, 0.7 * B, 0.1)
      this.choir(t, D_DARK, 0.88, 1.5 * B, false)
      this.pad(t, D_DARK, 0.8, 2 * B, 0)
      this.bass(t, 26, 0.85 * B, 1)
      ev.kick = 1; ev.bell = 1; ev.sub = 1; ev.choir = 1
    }
    if (bar === 20 && (step === 6 || step === 10)) { this.glitchBox(t, step === 6 ? 84 : 78, step === 6 ? -45 : -70, 0.32, step === 6 ? 0.5 : -0.5); ev.bell = 0.3 }
    if (bar === 20 && (step === 12 || step === 14)) { this.tom(t, step === 12 ? 98 : 73, 0.95); this.kickHit(t, 0.8); ev.snare = 0.7; ev.kick = 0.8 }
    if (bar === 21 && step === 0) {
      this.drum("crash", t, 0.68, HATS)
      this.kickHit(t, 1)
      this.darkBoom(t, 0.84)
      this.ironBell(t, D2, 0.96)
      this.vaultLock(t, 0.72)
      this.power(t, D_DARK, 0.5, 1, "wall")
      this.brass(t, ch(38, [50, 57, 62]), 0.9, 0.45, 0.1)
      this.bass(t, 26, 0.65, 1)
      ev.kick = 1; ev.bell = 0.9; ev.sub = 1
    }
  }

  /* ---------------------------------------------------------------- plumbing */

  private own(nodes: AudioNode[], srcs: AudioScheduledSourceNode[], last: AudioScheduledSourceNode): void {
    const rec: HitRec = { nodes, srcs }
    this.hits.add(rec)
    last.onended = () => {
      if (!this.hits.delete(rec)) return
      for (const nd of nodes) disconnect(nd)
    }
  }
  private gn(v: number, list: AudioNode[]): GainNode { const g = this.ac.createGain(); g.gain.value = v; list.push(g); return g }
  private os(type: OscillatorType, f: number, list: AudioNode[], srcs: OscillatorNode[]): OscillatorNode {
    const o = this.ac.createOscillator()
    o.type = type
    o.frequency.value = f
    list.push(o)
    srcs.push(o)
    return o
  }
  private bq(type: BiquadFilterType, f: number, q: number, list: AudioNode[], db = 0): BiquadFilterNode {
    const b = this.ac.createBiquadFilter()
    b.type = type
    b.frequency.value = f
    b.Q.value = q
    b.gain.value = db
    list.push(b)
    return b
  }
  private pan(p: number, list: AudioNode[]): StereoPannerNode {
    const s = this.ac.createStereoPanner()
    s.pan.value = p
    list.push(s)
    return s
  }
  private send(from: AudioNode, to: AudioNode, amt: number, list: AudioNode[]): void {
    if (amt <= 0) return
    from.connect(this.gn(amt, list)).connect(to)
  }
  private noiseSrc(list: AudioNode[]): AudioBufferSourceNode {
    const s = this.ac.createBufferSource()
    s.buffer = this.noise
    s.loop = true
    list.push(s)
    return s
  }
  /** Start every oscillator at `t0`, stop at `t1`, and own the hit. */
  private run(nodes: AudioNode[], srcs: OscillatorNode[], t0: number, t1: number): void {
    for (const o of srcs) { o.start(t0); o.stop(t1) }
    this.own(nodes, srcs, srcs[0]!)
  }

  /* ---------------------------------------------------------------- drums */

  private kickHit(t: number, vel: number): void {
    this.drum("kick", t, vel, KICK)
    // Pads/choir pump and Layer-1 sub-bass sidechain-ducks crisply under every kick!
    const p = this.pump.gain
    p.setValueAtTime(0.5, t)
    p.setTargetAtTime(1, t + 0.012, 0.07)
    const sd = this.subDuck.gain
    sd.setValueAtTime(Math.max(0.18, 1 - 0.8 * vel), t)
    sd.setTargetAtTime(1, t + 0.008, 0.038)
  }

  private drum(id: DrumVoiceId, t: number, vel: number, stem: number, rev = 0): void {
    this.hitCount[stem]++
    if (this.playBank(id, t, vel, stem, rev)) return
    // The bank is still rendering (the first second on a cold page): a clean live stand-in.
    if (id === "kick") this.synthKick(t, vel)
    else if (id === "hatC" || id === "hatO") this.synthHat(t, vel, id === "hatO" ? 0.12 : 0.025)
    else if (id === "crash") this.synthHat(t, vel * 0.7, 1.1)
    else this.synthSnare(t, vel, stem)
  }

  private playBank(id: DrumVoiceId, t: number, vel: number, stem: number, rev: number): boolean {
    const layers = this.drums.voices[id]
    if (!layers) return false
    const set = layers[layerFor(id, vel)]
    if (!set || set.length === 0) return false
    const r = this.rr.get(id) ?? 0
    this.rr.set(id, r + 1)
    const at = Math.max(t, this.ac.currentTime)
    const nodes: AudioNode[] = []
    const src = this.ac.createBufferSource()
    src.buffer = set[r % set.length]!
    src.playbackRate.value = 1 + (this.rand() * 2 - 1) * (id === "kick" ? 0.002 : 0.006)
    nodes.push(src)
    const g = this.gn((BANK_LEVEL[id] ?? 0.5) * velDb(id, vel), nodes)
    src.connect(g).connect(this.stems[stem]!)
    this.send(g, this.revIn, rev, nodes)
    src.start(at)
    this.own(nodes, [src], src)
    const voice: BankVoice = { src, g, t: at }
    const choke = (prev: BankVoice | null, tau: number): void => {
      if (!prev || prev.t >= at) return
      prev.g.gain.setTargetAtTime(0, at, tau)
      try { prev.src.stop(at + tau * 12) } catch { /* stopped */ }
    }
    if (id === "kick") { choke(this.lastKick, 0.0005); this.lastKick = voice }
    else if (id === "hatC") choke(this.lastOpenHat, 0.0013)
    else if (id === "hatO") { choke(this.lastOpenHat, 0.0013); this.lastOpenHat = voice }
    return true
  }

  /** A snare, optionally with a flam's grace note 22 ms ahead. */
  private snareHit(t: number, vel: number, flam: boolean): void {
    if (flam) this.drum("snare", Math.max(this.ac.currentTime, t - 0.022), vel * 0.5, SNARE, 0.1)
    this.drum("snare", t, vel, SNARE, 0.12)
  }

  private synthKick(t: number, vel: number): void {
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const o = this.os("sine", 160, nodes, srcs)
    o.frequency.setValueAtTime(160, t)
    o.frequency.exponentialRampToValueAtTime(52, t + 0.08)
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(0.8 * vel, t + 0.003)
    g.gain.setTargetAtTime(0, t + 0.03, 0.09)
    o.connect(g).connect(this.stems[KICK]!)
    this.run(nodes, srcs, t, t + 0.6)
  }

  private synthSnare(t: number, vel: number, stem: number): void {
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const n = this.noiseSrc(nodes)
    const bp = this.bq("bandpass", 1700, 0.7, nodes)
    const lp = this.bq("lowpass", 5000, 0.5, nodes)
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0.42 * vel, t)
    g.gain.setTargetAtTime(0, t + 0.01, 0.06)
    n.connect(bp).connect(lp).connect(g).connect(this.stems[stem]!)
    const o = this.os("triangle", 233, nodes, srcs)
    o.frequency.setValueAtTime(260, t)
    o.frequency.exponentialRampToValueAtTime(200, t + 0.06)
    const og = this.gn(0, nodes)
    og.gain.setValueAtTime(0.35 * vel, t)
    og.gain.setTargetAtTime(0, t + 0.005, 0.05)
    o.connect(og).connect(this.stems[stem]!)
    n.start(t, this.rand() * 1.5)
    n.stop(t + 0.4)
    this.run(nodes, srcs, t, t + 0.4)
  }

  private synthHat(t: number, vel: number, tau: number): void {
    const nodes: AudioNode[] = []
    const n = this.noiseSrc(nodes)
    const hp = this.bq("highpass", 7200, 0.7, nodes)
    const lp = this.bq("lowpass", 11000, 0.5, nodes)
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0.12 * vel, t)
    g.gain.setTargetAtTime(0, t + 0.002, tau)
    n.connect(hp).connect(lp).connect(g).connect(this.stems[HATS]!)
    n.start(t, this.rand() * 1.5)
    n.stop(t + tau * 8)
    this.own(nodes, [n], n)
  }

  /** A clean tuned tom: a sine falling a fifth into its note, a triangle body. */
  private tom(t: number, hz: number, vel: number): void {
    this.hitCount[SNARE]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const o = this.os("sine", hz, nodes, srcs)
    o.frequency.setValueAtTime(hz * 1.5, t)
    o.frequency.exponentialRampToValueAtTime(hz, t + 0.05)
    const o2 = this.os("triangle", hz * 1.01, nodes, srcs)
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(0.5 * vel, t + 0.003)
    g.gain.setTargetAtTime(0, t + 0.02, 0.13)
    o.connect(g)
    o2.connect(this.gn(0.25, nodes)).connect(g)
    g.connect(this.stems[SNARE]!)
    this.send(g, this.revIn, 0.18, nodes)
    this.run(nodes, srcs, t, t + 0.9)
  }

  /* ---------------------------------------------------------------- pitched voices */

  /**
   * Dual-layer chest-thumping anime bass (WebAudio mirror of `requiem_seq.blood`):
   *   Layer 1 — Pitch-gliding sub-bass (46–87 Hz sine + 2nd harmonic warmth), sidechain-ducked on `subDuck`.
   *   Layer 2 — High-passed (>98 Hz) snarling slap-funk / picked J-rock bass with a 4 ms metallic fret-snap
   *             and resonant low-pass envelope sweeping 2400 Hz → 420 Hz on slapped/popped notes!
   */
  private bassSpec(t: number, spec: BassEventSpec, scale: number): void {
    this.hitCount[BASS]++
    const s16 = this.s16
    const vel = Math.max(0, Math.min(1, spec.vel * scale))
    const dur = spec.mode === "ghost"
      ? 0.036
      : spec.mode === "pop"
        ? Math.min(spec.len16, 1.65) * s16 * 0.88
        : Math.max(1, spec.len16) * s16 * 0.94

    // Layer 1: Deep punchy pitch-gliding sub-bass (46–87 Hz) routed through `subDuck`
    if (spec.withSub && spec.subLen16 > 0) {
      const subDur = spec.subLen16 * s16 * 0.96
      this.subVoice(t, subMidiFor(spec.m0), subMidiFor(spec.m1), subDur, vel, spec.subGlide)
    }

    // Layer 2: High-passed (>98 Hz) slap/pop/pick/slide top bass routed through `bassTopBus`
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const m0 = spec.m0 < 34 ? spec.m0 + 12 : spec.m0
    const m1 = spec.m1 < 34 ? spec.m1 + 12 : spec.m1
    const f0 = mtof(m0), f1 = mtof(m1)
    const end = t + Math.max(0.03, dur)

    const saw = this.os("sawtooth", f0, nodes, srcs)
    const sq = this.os("square", spec.mode === "pop" ? f0 : f0 / 2, nodes, srcs)
    if (spec.mode === "slide" && f0 !== f1) {
      saw.frequency.setValueAtTime(f0, t)
      saw.frequency.exponentialRampToValueAtTime(f1, end)
      sq.frequency.setValueAtTime(f0 / 2, t)
      sq.frequency.exponentialRampToValueAtTime(f1 / 2, end)
    } else if (spec.mode === "pop" || spec.mode === "thumb") {
      saw.frequency.setValueAtTime(f0 * 1.017, t)
      saw.frequency.exponentialRampToValueAtTime(f0, t + 0.012)
    }

    // 4 ms metallic string-against-fret snap transient!
    const snapHz = spec.mode === "pop" ? 2360 : spec.mode === "thumb" ? 1680 : spec.mode === "ghost" ? 1920 : 1420
    const snapLvl = spec.mode === "pop" ? 0.55 : spec.mode === "thumb" ? 0.4 : spec.mode === "ghost" ? 0.5 : 0.2
    const snapOsc = this.os("sine", snapHz, nodes, srcs)
    const snapG = this.gn(0, nodes)
    snapG.gain.setValueAtTime(snapLvl * vel, t)
    snapG.gain.setTargetAtTime(0, t + 0.001, 0.0038)

    const nSrc = this.noiseSrc(nodes)
    const nG = this.gn(0, nodes)
    nG.gain.setValueAtTime((spec.mode === "ghost" ? 0.45 : 0.25) * snapLvl * vel, t)
    nG.gain.setTargetAtTime(0, t + 0.001, spec.mode === "ghost" ? 0.008 : 0.0035)

    // Resonant lowpass envelope sweeping 2400 Hz -> 420 Hz on slapped/popped notes!
    const q = spec.mode === "pop" ? 2.2 : spec.mode === "thumb" ? 1.85 : 1.5
    const fPeak = spec.mode === "pop" ? 2400 + 260 * vel : spec.mode === "thumb" ? 2220 + 240 * vel : 1560 + 680 * vel
    const fRest = spec.mode === "pop" ? 420 : spec.mode === "thumb" ? 400 : 410 + 190 * vel
    const lp = this.bq("lowpass", fPeak, q, nodes)
    lp.frequency.setValueAtTime(fPeak, t)
    lp.frequency.setTargetAtTime(fRest, t + 0.003, spec.mode === "pop" ? 0.032 : 0.042)

    const vca = this.gn(0, nodes)
    const A = (spec.mode === "pop" ? 0.4 : spec.mode === "thumb" ? 0.35 : spec.mode === "ghost" ? 0.26 : 0.33) * vel
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.0022)
    if (spec.mode === "ghost") {
      vca.gain.setTargetAtTime(0, t + 0.004, 0.016)
    } else {
      vca.gain.setTargetAtTime(A * (spec.mode === "pop" ? 0.54 : 0.66), t + 0.012, spec.mode === "pop" ? 0.065 : 0.11)
      vca.gain.setTargetAtTime(0, Math.max(t + 0.01, end - 0.006), 0.014)
    }

    const panVal = spec.mode === "pop" ? ((this.bassFlip = !this.bassFlip) ? 0.11 : -0.11) : 0
    saw.connect(this.gn(spec.mode === "ghost" ? 0.15 : 0.75, nodes)).connect(lp)
    sq.connect(this.gn(spec.mode === "pop" ? 0.42 : 0.24, nodes)).connect(lp)
    snapOsc.connect(snapG).connect(lp)
    nSrc.connect(nG).connect(lp)
    lp.connect(vca).connect(this.pan(panVal, nodes)).connect(this.bassTopBus)

    nSrc.start(t, this.rand() * 1.5)
    nSrc.stop(end + 0.08)
    this.run(nodes, srcs, t, end + 0.1)
  }

  /** Layer 1 sub-bass voice (46–87 Hz sine + 2nd-harmonic warmth, pitch-gliding & sidechain-ducked). */
  private subVoice(t: number, sm0: number, sm1: number, dur: number, vel: number, glide: number): void {
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const f0 = mtof(sm0), f1 = mtof(sm1)
    const end = t + Math.max(0.04, dur)
    const s1 = this.os("sine", f0, nodes, srcs)
    const s2 = this.os("sine", f0 * 2, nodes, srcs)
    if (f0 !== f1) {
      const gEnd = Math.min(end, t + Math.max(0.02, glide))
      s1.frequency.setValueAtTime(f0, t)
      s1.frequency.exponentialRampToValueAtTime(f1, gEnd)
      s2.frequency.setValueAtTime(f0 * 2, t)
      s2.frequency.exponentialRampToValueAtTime(f1 * 2, gEnd)
    }
    const vca = this.gn(0, nodes)
    const A = 0.23 * vel
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.004)
    vca.gain.setTargetAtTime(0, Math.max(t + 0.01, end - 0.008), 0.02)
    s1.connect(vca)
    s2.connect(this.gn(0.22, nodes)).connect(vca)
    vca.connect(this.subDuck)
    this.run(nodes, srcs, t, end + 0.1)
  }

  /** Sustained dark-turn bass anchor (Layer 1 sub + Layer 2 growl). */
  private bass(t: number, midi: number, dur: number, vel: number): void {
    this.bassSpec(t, bPick(midi, Math.max(1, Math.round(dur / this.s16)), vel, Math.max(1, Math.round(dur / this.s16))), 1)
  }

  /**
   * Power-chord rhythm guitar: root, fifth and octave as slightly detuned saws, enveloped and fed into
   * the shared amps (`ampL`/`ampR`). `mute` chugs through a closing filter into both amps (centre);
   * `wall` plays a differently detuned stack into each side for the chorus's width.
   */
  private power(t: number, chord: Chord, dur: number, vel: number, mode: "mute" | "open" | "wall"): void {
    this.hitCount[LEAD]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    let root = chord.bass
    while (root < 40) root += 12
    while (root > 51) root -= 12
    const notes = [root, root + chord.fifth, root + 12]
    const end = t + Math.max(0.03, dur)
    const A = 0.36 * (mode === "mute" ? 0.8 + 0.2 * vel : 0.7 + 0.3 * vel)
    const sides = mode === "wall" ? [[this.ampL], [this.ampR]] : [[this.ampL, this.ampR]]
    sides.forEach((outs, si) => {
      const vca = this.gn(0, nodes)
      notes.forEach((m, i) => {
        const o = this.os("sawtooth", mtof(m), nodes, srcs)
        o.detune.value = (si === 0 ? -5 : 5) + (i - 1) * 3 + (this.rand() - 0.5) * 4
        o.connect(vca)
      })
      vca.gain.setValueAtTime(0, t)
      vca.gain.linearRampToValueAtTime(A, t + 0.003)
      if (mode === "mute") vca.gain.setTargetAtTime(0, t + 0.008, 0.028)
      else vca.gain.setTargetAtTime(A * 0.55, t + 0.02, 0.3)
      vca.gain.setTargetAtTime(0, end - 0.006, 0.02)
      let tail: AudioNode = vca
      if (mode === "mute") {
        const lp = this.bq("lowpass", 1400, 0.7, nodes)
        lp.frequency.setValueAtTime(1400, t)
        lp.frequency.setTargetAtTime(450, t + 0.004, 0.03)
        tail = vca.connect(lp)
      }
      for (const o of outs) tail.connect(o)
    })
    this.run(nodes, srcs, t, end + 0.1)
  }

  /**
   * The anime piano: per note a warm fundamental, a 2× and 3× partial that die fast (the hammer's
   * brightness), and a damper at the end. `roll` staggers the notes upward.
   */
  private piano(t: number, midis: readonly number[], vel: number, dur: number, roll: number, panAt: number): void {
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const A = (0.095 * vel) / Math.sqrt(midis.length)
    let last = t
    const bus = this.gn(1, nodes)
    const lp = this.bq("lowpass", 4200, 0.5, nodes)
    midis.forEach((m, i) => {
      const at = t + i * roll
      last = at
      const f = mtof(m)
      const tone = this.gn(0, nodes)
      const sustain = Math.max(0.25, 1.1 - (m - 48) * 0.02)
      tone.gain.setValueAtTime(0, at)
      tone.gain.linearRampToValueAtTime(A, at + 0.002)
      tone.gain.setTargetAtTime(A * 0.55, at + 0.01, 0.12)
      tone.gain.setTargetAtTime(0, at + 0.12, sustain)
      tone.gain.setTargetAtTime(0, Math.max(at + 0.02, t + dur), 0.05)
      for (const [mul, g, tau] of [[1, 1, 9], [2, 0.45, 0.22], [3, 0.22, 0.07]] as const) {
        const o = this.os("sine", f * mul, nodes, srcs)
        o.start(at)
        const pg = this.gn(g, nodes)
        if (tau < 9) pg.gain.setTargetAtTime(0, at + 0.004, tau)
        o.connect(pg).connect(tone)
      }
      tone.connect(this.pan(Math.max(-0.6, Math.min(0.6, panAt + (m - 66) * 0.025)), nodes)).connect(bus)
    })
    bus.connect(lp).connect(this.stems[AIR]!)
    this.send(lp, this.revIn, 0.2, nodes)
    const stop = Math.max(last, t + dur) + 0.35
    for (const o of srcs) o.stop(stop)
    this.own(nodes, srcs, srcs[0]!)
  }

  /**
   * The anime lead: a warm three-saw supersaw over a triangle an octave down, a resonant 2-pole
   * low-pass envelope, a vocal formant lift, a 35 ms scoop into every note (a glide from the last
   * note when it is close), and a 5.8 Hz vibrato that blooms on held notes.
   */
  private lead(t: number, midi: number, dur: number, vel: number, bright: number, from: number, panAt: number): void {
    this.hitCount[LEAD]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const f = mtof(midi)
    const saws = [-11, 0, 11].map(d => { const o = this.os("sawtooth", f, nodes, srcs); o.detune.value = d; return o })
    const body = this.os("triangle", f / 2, nodes, srcs)
    const leap = from > 0 ? Math.abs(midi - from) : 12
    const start = leap > 0 && leap <= 4 ? mtof(from) : mtof(midi - (leap >= 6 ? 2 : 1))
    const scoop = leap >= 6 ? 0.05 : 0.035
    for (const o of saws) {
      o.frequency.setValueAtTime(start, t)
      o.frequency.exponentialRampToValueAtTime(f, t + scoop)
    }
    body.frequency.setValueAtTime(start / 2, t)
    body.frequency.exponentialRampToValueAtTime(f / 2, t + scoop)
    if (dur > 0.2) {
      const lfo = this.os("sine", 5.8, nodes, srcs)
      const depth = this.gn(0, nodes)
      depth.gain.setValueAtTime(0, t + 0.12)
      depth.gain.linearRampToValueAtTime(f * 0.011, t + Math.min(dur, 0.42))
      lfo.connect(depth)
      for (const o of saws) depth.connect(o.frequency)
    }
    const lp = this.bq("lowpass", 2600, 2.4, nodes)
    lp.frequency.setValueAtTime(900, t)
    lp.frequency.linearRampToValueAtTime(2500 + 900 * bright, t + 0.014)
    lp.frequency.setTargetAtTime(1500 + 700 * bright, t + 0.03, 0.16)
    const vca = this.gn(0, nodes)
    const end = t + Math.max(0.05, dur)
    const A = 0.1 * vel
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.008)
    vca.gain.setTargetAtTime(A * 0.8, t + 0.04, 0.2)
    vca.gain.setTargetAtTime(0, end - 0.004, 0.03)
    for (const o of saws) o.connect(lp)
    body.connect(this.gn(0.45, nodes)).connect(lp)
    lp.connect(vca).connect(this.pan(panAt, nodes)).connect(this.leadBus)
    this.run(nodes, srcs, t, end + 0.3)
  }

  /**
   * Single-note overdriven lead guitar (the riff and the shred): three saws enveloped into the lead amp.
   * `bend` scoops a whole step up into the note and lets a vibrato bloom, like a held rock bend.
   */
  private guitar(t: number, midi: number, vel: number, dur: number, bend: boolean): void {
    this.hitCount[LEAD]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const f = mtof(midi)
    const vca = this.gn(0, nodes)
    const oscs = [-9, 0, 9].map(d => { const o = this.os("sawtooth", f, nodes, srcs); o.detune.value = d; o.connect(vca); return o })
    if (bend) {
      for (const o of oscs) {
        o.frequency.setValueAtTime(f * 0.891, t)
        o.frequency.setTargetAtTime(f, t + 0.01, 0.03)
      }
      const lfo = this.os("sine", 5.8, nodes, srcs)
      const depth = this.gn(0, nodes)
      depth.gain.setValueAtTime(0, t + 0.12)
      depth.gain.linearRampToValueAtTime(f * 0.012, t + Math.max(0.15, dur))
      lfo.connect(depth)
      for (const o of oscs) depth.connect(o.frequency)
    }
    const end = t + dur
    const A = 0.3 * (0.6 + 0.4 * vel)
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.004)
    vca.gain.setTargetAtTime(A * 0.6, t + 0.02, 0.1)
    vca.gain.setTargetAtTime(0, end - 0.004, 0.02)
    vca.connect(this.ampLead)
    this.run(nodes, srcs, t, end + 0.2)
  }

  /** The square-ish chiptune voice: a soft 25% pulse, plucked or held for `dur`, panned. */
  private chip(t: number, midi: number, vel: number, panAt: number, dur = 0): void {
    this.hitCount[LEAD]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const o = this.os("sine", mtof(midi), nodes, srcs)
    o.setPeriodicWave(pulseWave(this.ac))
    const lp = this.bq("lowpass", 2800, 0.6, nodes)
    const vca = this.gn(0, nodes)
    const A = 0.05 * vel
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.003)
    if (dur > 0) {
      vca.gain.setTargetAtTime(A * 0.7, t + 0.02, 0.08)
      vca.gain.setTargetAtTime(0, t + dur, 0.02)
    } else vca.gain.setTargetAtTime(0, t + 0.02, 0.05)
    o.connect(lp).connect(vca).connect(this.pan(panAt, nodes)).connect(this.stems[LEAD]!)
    this.send(vca, this.echoIn, 0.12, nodes)
    this.run(nodes, srcs, t, t + Math.max(0.35, dur + 0.2))
  }

  /** A plucked harp / koto: a triangle and a sine octave, a fast filtered pluck. */
  private harp(t: number, midi: number, vel: number, panAt: number): void {
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const f = mtof(midi)
    const a = this.os("triangle", f, nodes, srcs)
    const b = this.os("sine", f * 2, nodes, srcs)
    const lp = this.bq("lowpass", 3600, 0.7, nodes)
    lp.frequency.setValueAtTime(3600, t)
    lp.frequency.setTargetAtTime(1400, t + 0.005, 0.08)
    const vca = this.gn(0, nodes)
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(0.045 * vel, t + 0.002)
    vca.gain.setTargetAtTime(0, t + 0.006, 0.16)
    a.connect(lp)
    b.connect(this.gn(0.3, nodes)).connect(lp)
    lp.connect(vca).connect(this.pan(panAt, nodes)).connect(this.stems[AIR]!)
    this.send(vca, this.revIn, 0.22, nodes)
    this.run(nodes, srcs, t, t + 1.1)
  }

  /** A glockenspiel / music-box bell: FM with a harmonic modulator that dies fast, a long sine ring. */
  private glock(t: number, midi: number, vel: number, echo: number): void {
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const f = mtof(midi)
    const car = this.os("sine", f, nodes, srcs)
    const mod = this.os("sine", f * 2, nodes, srcs)
    const idx = this.gn(0, nodes)
    idx.gain.setValueAtTime(f * 1.1 * vel, t)
    idx.gain.setTargetAtTime(0, t + 0.004, 0.06)
    mod.connect(idx).connect(car.frequency)
    const lp = this.bq("lowpass", 4200, 0.5, nodes)
    const vca = this.gn(0, nodes)
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(0.075 * vel, t + 0.002)
    vca.gain.setTargetAtTime(0, t + 0.01, 0.32)
    car.connect(lp).connect(vca).connect(this.pan((this.rand() - 0.5) * 0.8, nodes)).connect(this.stems[AIR]!)
    this.send(vca, this.echoIn, echo, nodes)
    this.send(vca, this.revIn, 0.3, nodes)
    this.run(nodes, srcs, t, t + 1.9)
  }

  /** Crystalline chimes: each a bell with a long octave partial. `glass` rings on through the freeze. */
  private chime(t: number, midis: readonly number[], vel: number, glass: boolean): void {
    this.hitCount[AIR]++
    midis.forEach((m, i) => {
      const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
      const at = t + i * 0.028
      const f = mtof(m)
      const car = this.os("sine", f, nodes, srcs)
      const oct = this.os("sine", f * 2.003, nodes, srcs)
      const mod = this.os("sine", f * 3, nodes, srcs)
      const idx = this.gn(0, nodes)
      idx.gain.setValueAtTime(f * 0.7, at)
      idx.gain.setTargetAtTime(0, at + 0.003, 0.05)
      mod.connect(idx).connect(car.frequency)
      const vca = this.gn(0, nodes)
      const A = (0.07 * vel) / Math.sqrt(midis.length)
      vca.gain.setValueAtTime(0, at)
      vca.gain.linearRampToValueAtTime(A, at + 0.002)
      vca.gain.setTargetAtTime(0, at + 0.01, glass ? 1.1 : 0.6)
      const octG = this.gn(0, nodes)
      octG.gain.setValueAtTime(0.35, at)
      octG.gain.setTargetAtTime(0, at + 0.005, glass ? 0.45 : 0.25)
      const lp = this.bq("lowpass", 5600, 0.5, nodes)
      const p = this.pan((i / Math.max(1, midis.length - 1) - 0.5) * 0.9, nodes)
      car.connect(vca)
      oct.connect(octG).connect(vca)
      vca.connect(lp).connect(p)
      if (glass) p.connect(this.glass)
      else { p.connect(this.stems[AIR]!); this.send(p, this.revIn, 0.45, nodes) }
      this.run(nodes, srcs, at, at + (glass ? 6 : 3.4))
    })
  }

  /** The shimmer pad: per tone two saws ±11 cents spread wide, a soft low-pass, a triangle an octave up. */
  private pad(t: number, chord: Chord, vel: number, dur: number, bright: number): void {
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const lp = this.bq("lowpass", 1100 + 900 * bright, 0.4, nodes)
    const vca = this.gn(0, nodes)
    const end = t + dur
    const A = 0.022 * vel
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.06)
    vca.gain.setTargetAtTime(0, Math.max(t + 0.07, end - 0.03), 0.08)
    const left = this.pan(-0.55, nodes), right = this.pan(0.55, nodes), oct = this.gn(0.28, nodes)
    left.connect(lp)
    right.connect(lp)
    oct.connect(lp)
    for (const m of chord.tones) {
      const f = mtof(m)
      for (const [d, side] of [[-11, left], [11, right]] as const) {
        const o = this.os("sawtooth", f, nodes, srcs)
        o.detune.value = d
        o.connect(side)
      }
      this.os("triangle", f * 2, nodes, srcs).connect(oct)
    }
    lp.connect(vca).connect(this.pump)
    this.send(vca, this.revIn, 0.24, nodes)
    this.run(nodes, srcs, t, end + 0.6)
  }

  /**
   * The "la-ahh!" choir: per tone two vibrato saws through vowel formants that open from an "l"
   * (F1 360 Hz, F2 1.4 kHz) to a bright "ah" (F1 820, F2 1.2 kHz) on every attack. `glass` hangs
   * it on the freeze's own bus.
   */
  private choir(t: number, chord: Chord, vel: number, dur: number, glass: boolean): void {
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const sum = this.gn(1, nodes)
    const body = this.bq("lowpass", 3000, 0.5, nodes)
    for (const [f0, f1, q, g] of [[360, 820, 4.5, 1], [1400, 1180, 6, 0.6], [2600, 2700, 9, 0.06]] as const) {
      const bp = this.bq("bandpass", f1, q, nodes)
      bp.frequency.setValueAtTime(f0, t)
      bp.frequency.setTargetAtTime(f1, t + 0.02, 0.03)
      sum.connect(bp).connect(this.gn(g, nodes)).connect(body)
    }
    const lfo = this.os("sine", 5.2, nodes, srcs)
    for (const m of chord.tones) {
      const f = mtof(m + 12)
      for (const d of [-6, 7]) {
        const o = this.os("sawtooth", f, nodes, srcs)
        o.detune.value = d
        lfo.connect(this.gn(f * 0.005, nodes)).connect(o.frequency)
        o.connect(sum)
      }
    }
    const vca = this.gn(0, nodes)
    const end = t + dur
    const A = (0.26 * vel) / Math.sqrt(chord.tones.length)
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.05)
    vca.gain.setTargetAtTime(A * 0.8, t + 0.08, 0.25)
    vca.gain.setTargetAtTime(0, Math.max(t + 0.1, end - 0.04), glass ? 0.4 : 0.12)
    if (glass) body.connect(vca).connect(this.glass)
    else {
      body.connect(vca).connect(this.pump)
      this.send(vca, this.revIn, 0.36, nodes)
    }
    this.hitCount[AIR]++
    this.run(nodes, srcs, t, end + (glass ? 2.4 : 0.9))
  }

  /** Brass stabs: per tone two saws through a snapping low-pass. */
  private brass(t: number, chord: Chord, vel: number, dur: number, bright: number): void {
    this.hitCount[LEAD]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const lp = this.bq("lowpass", 500, 1, nodes)
    lp.frequency.setValueAtTime(500, t)
    lp.frequency.linearRampToValueAtTime(1800 + 700 * bright, t + 0.022)
    lp.frequency.setTargetAtTime(1000 + 400 * bright, t + 0.03, 0.12)
    const vca = this.gn(0, nodes)
    const end = t + dur
    const A = (0.1 * vel) / Math.sqrt(chord.tones.length)
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.01)
    vca.gain.setTargetAtTime(A * 0.6, t + 0.04, 0.12)
    vca.gain.setTargetAtTime(0, Math.max(t + 0.02, end - 0.01), 0.05)
    for (const m of chord.tones) {
      for (const d of [-5, 6]) {
        const o = this.os("sawtooth", mtof(m), nodes, srcs)
        o.detune.value = d
        o.connect(lp)
      }
    }
    lp.connect(vca).connect(this.stems[LEAD]!)
    this.send(vca, this.revIn, 0.2, nodes)
    this.run(nodes, srcs, t, end + 0.5)
  }

  /** Single-note triumphant brass horn for the C-Major final-chorus fanfare counter-melody! */
  private brassHorn(t: number, midi: number, vel: number, dur: number): void {
    this.brass(t, ch(midi - 12, [midi - 12, midi]), vel * 0.92, dur, 0.95)
  }

    /** A sub sweep under a section hit. */
  private impact(t: number, vel: number, f0: number, f1: number): void {
    this.hitCount[BASS]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const o = this.os("sine", f0, nodes, srcs)
    o.frequency.setValueAtTime(f0, t)
    o.frequency.exponentialRampToValueAtTime(f1, t + 0.5)
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(0.24 * vel, t + 0.006)
    g.gain.setTargetAtTime(0, t + 0.08, 0.2)
    o.connect(g).connect(this.stems[BASS]!)
    this.run(nodes, srcs, t, t + 1.3)
  }

  /** Air rising: filtered noise sweeping up, cut at the downbeat. */
  private riser(t0: number, t1: number, amp: number, fLo: number, fHi: number): void {
    const nodes: AudioNode[] = []
    const n = this.noiseSrc(nodes)
    const bp = this.bq("bandpass", fLo, 1.3, nodes)
    bp.frequency.setValueAtTime(fLo, t0)
    bp.frequency.exponentialRampToValueAtTime(fHi, t1)
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0, t0)
    g.gain.linearRampToValueAtTime(amp * 0.3, t1)
    g.gain.setTargetAtTime(0, t1, 0.012)
    n.connect(bp).connect(g).connect(this.stems[HATS]!)
    this.send(g, this.revIn, 0.25, nodes)
    n.start(t0, this.rand() * 1.5)
    n.stop(t1 + 0.2)
    this.own(nodes, [n], n)
  }

  /* ---------------------------------------------------------------- the dark turn's voices */

  /**
   * Bar 18's cheer: a music box (a sine and its 4th-partial tine) rings `midis` on the freeze's bus;
   * at `bendAt` the tape stops, the pitch bending a tritone down, accelerating, then grinding to a halt.
   */
  /** Bar 18.0 blood-eclipse sound effect: sharp crystalline glass-crack fracture + deep 40 Hz abyssal eclipse sub-drop. */
  private bloodEclipse(t: number): void {
    this.hitCount[AIR]++
    this.hitCount[BASS]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []

    // 1) Triple crystalline glass-crack splinters (0 ms, 24 ms, 56 ms)
    for (const [dt, amp, fc, panAt] of [[0, 0.36, 3650, -0.35], [0.024, 0.27, 6200, 0.48], [0.056, 0.2, 4800, -0.52]] as const) {
      const n = this.noiseSrc(nodes)
      const bp = this.bq("bandpass", fc, 2.8, nodes)
      const g = this.gn(0, nodes)
      g.gain.setValueAtTime(amp, t + dt)
      g.gain.setTargetAtTime(0, t + dt + 0.002, 0.01)
      const p = this.pan(panAt, nodes)
      n.connect(bp).connect(g).connect(p).connect(this.mix)
      this.send(p, this.glass, 0.42, nodes)
      n.start(t + dt, this.rand() * 1.4)
      n.stop(t + dt + 0.16)
    }

    // Dissonant tritone crystal shard ping (B7 3951 Hz + F8 5588 Hz)
    const sg = this.gn(0, nodes)
    sg.gain.setValueAtTime(0.14, t)
    sg.gain.setTargetAtTime(0, t + 0.002, 0.036)
    const shard1 = this.os("sine", 3951, nodes, srcs)
    const shard2 = this.os("sine", 5588, nodes, srcs)
    shard1.connect(sg)
    shard2.connect(this.gn(0.55, nodes)).connect(sg)
    sg.connect(this.mix)
    this.send(sg, this.glass, 0.45, nodes)

    // 2) Deep 40 Hz abyssal eclipse power-down sub-drop (158 Hz -> 39.5 Hz)
    const ts = t + 0.022
    const subG = this.gn(0, nodes)
    subG.gain.setValueAtTime(0, ts)
    subG.gain.linearRampToValueAtTime(1, ts + 0.008)
    subG.gain.setTargetAtTime(0, ts + 0.01, 0.18)
    for (const [mul, lvl] of [[1, 0.25], [2, 0.09]] as const) {
      const o = this.os("sine", 158 * mul, nodes, srcs)
      o.frequency.setValueAtTime(158 * mul, ts)
      o.frequency.exponentialRampToValueAtTime(39.5 * mul, ts + 0.36)
      o.connect(this.gn(lvl, nodes)).connect(subG)
    }
    subG.connect(this.mix)
    this.run(nodes, srcs, t, t + 0.9)
  }

  private musicBox(t: number, midis: readonly number[], vel: number, bendAt: number): void {
    this.hitCount[AIR]++
    const haltAt = bendAt + TAPE_BEND_S
    midis.forEach((m, i) => {
      const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
      const at = t + i * 0.012
      const f = mtof(m)
      const vca = this.gn(0, nodes)
      const A = (0.16 * vel * (i === 0 ? 0.85 : 1)) / Math.sqrt(midis.length)
      vca.gain.setValueAtTime(0, at)
      vca.gain.linearRampToValueAtTime(A, at + 0.002)
      vca.gain.setTargetAtTime(A * 0.55, at + 0.01, 0.5)
      vca.gain.setTargetAtTime(0, haltAt, 0.28)
      for (const [k, lvl, tau] of [[1, 1, 0], [4.02, 0.3, 0.12]] as const) {
        const o = this.os("sine", f * k, nodes, srcs)
        o.frequency.setValueCurveAtTime(TAPE_CURVE.map(r => f * k * r), bendAt, TAPE_BEND_S)
        o.frequency.exponentialRampToValueAtTime(f * k * TAPE_HALT, haltAt + TAPE_HALT_S)
        const og = this.gn(lvl, nodes)
        if (tau > 0) og.gain.setTargetAtTime(0, at + 0.004, tau)
        o.connect(og).connect(vca)
      }
      vca.connect(this.pan((i / Math.max(1, midis.length - 1) - 0.5) * 0.8, nodes)).connect(this.glass)
      this.run(nodes, srcs, at, haltAt + TAPE_HALT_S + 0.6)
    })
  }

  /**
   * The abyss: a D1/D2 sub with the tritone over it, and a hummed tritone choir (D3 · G♯3 · D4)
   * through a dark "mm" formant. Wakes at `t0`, sinks an octave and swells from `fallAt`, cut at `t1`.
   */
  private abyss(t0: number, fallAt: number, t1: number): void {
    this.hitCount[BASS]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const vca = this.gn(0, nodes)
    // A low hang through the freeze, then the inhale swells it, harder the nearer the slam.
    vca.gain.setValueAtTime(0, t0)
    vca.gain.linearRampToValueAtTime(0.3, t0 + 0.7)
    vca.gain.setValueCurveAtTime(Float32Array.from({ length: 17 }, (_, i) => 0.3 + 0.7 * (i / 16) ** 2), fallAt, Math.max(0.05, t1 - 0.04 - fallAt))
    vca.gain.linearRampToValueAtTime(0, t1 + 0.01)
    const sink = (o: OscillatorNode, f: number) => {
      o.frequency.setValueAtTime(f, fallAt)
      o.frequency.exponentialRampToValueAtTime(f * 0.5, t1)
    }
    const sub = this.gn(1, nodes)
    for (const [f, type, lvl] of [[D1, "sine", 0.3], [D2, "sine", 0.2], [GS2, "triangle", 0.07]] as const) {
      const o = this.os(type, f, nodes, srcs)
      sink(o, f)
      o.connect(this.gn(lvl, nodes)).connect(sub)
    }
    sub.connect(vca)
    const hum = this.gn(1, nodes)
    const lp = this.bq("lowpass", 620, 0.7, nodes)
    const mm = this.bq("peaking", 320, 1.2, nodes, 6)
    for (const f of [D3, GS2 * 2, D3 * 2]) {
      for (const d of [-9, 8]) {
        const o = this.os("sawtooth", f, nodes, srcs)
        o.detune.value = d
        sink(o, f)
        o.connect(hum)
      }
    }
    // A slow cathedral swell on the hum.
    const lfo = this.os("sine", 0.7, nodes, srcs)
    const hv = this.gn(0.03, nodes)
    lfo.connect(this.gn(0.012, nodes)).connect(hv.gain)
    hum.connect(lp).connect(mm).connect(hv).connect(vca)
    vca.connect(this.mix)
    this.send(hv, this.glass, 0.5, nodes)
    this.run(nodes, srcs, t0, t1 + 0.05)
  }

  /** Massive cathedral sub-boom (or dark heartbeat): fast seismic chest-slam 116 → 30 Hz and stone-impact thump. */
  private darkBoom(t: number, vel: number): void {
    this.hitCount[BASS]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const g = this.gn(0, nodes)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(0.58 * vel, t + 0.003)
    g.gain.setTargetAtTime(0, t + 0.14, 0.7 * vel + 0.08)
    for (const [f0, f1, lvl] of [[116, 30, 1], [232, 60, 0.34]] as const) {
      const o = this.os("sine", f0, nodes, srcs)
      o.frequency.setValueAtTime(f0, t)
      o.frequency.exponentialRampToValueAtTime(f1, t + 0.65)
      o.connect(this.gn(lvl, nodes)).connect(g)
    }
    g.connect(this.mix)
    const n = this.noiseSrc(nodes)
    const nlp = this.bq("lowpass", 165, 0.7, nodes)
    const ng = this.gn(0, nodes)
    ng.gain.setValueAtTime(0.44 * vel, t)
    ng.gain.setTargetAtTime(0, t + 0.005, 0.055)
    n.connect(nlp).connect(ng).connect(this.mix)
    n.start(t, this.rand() * 1.5)
    n.stop(t + 0.4)
    this.run(nodes, srcs, t, t + 3.5)
  }

  /** Bar 19's inhale: noise sucked up a band-pass (a reverse cymbal), ring-metal climbing with it, cut dead at `t1`. */
  private darkSuck(t0: number, t1: number): void {
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const out = this.gn(0.0001, nodes)
    out.gain.setValueAtTime(0.0001, t0)
    out.gain.exponentialRampToValueAtTime(1, t1)
    out.gain.setTargetAtTime(0, t1, 0.006)
    const n = this.noiseSrc(nodes)
    const bp = this.bq("bandpass", 300, 2, nodes)
    bp.frequency.setValueAtTime(300, t0)
    bp.frequency.exponentialRampToValueAtTime(5200, t1)
    n.connect(bp).connect(this.gn(0.34, nodes)).connect(out)
    const metal = this.bq("bandpass", 1800, 3, nodes)
    metal.frequency.setValueAtTime(900, t0)
    metal.frequency.exponentialRampToValueAtTime(3600, t1)
    for (const f of [317, 471, 683]) {
      const o = this.os("square", f, nodes, srcs)
      o.frequency.setValueAtTime(f, t0)
      o.frequency.exponentialRampToValueAtTime(f * 3, t1)
      o.connect(metal)
    }
    metal.connect(this.gn(0.05, nodes)).connect(out)
    out.connect(this.mix)
    this.send(out, this.glass, 0.3, nodes)
    n.start(t0, this.rand() * 1.5)
    n.stop(t1 + 0.1)
    this.run(nodes, srcs, t0, t1 + 0.1)
  }

  /** One note of the broken music box: `cents` off and sagging as it rings, on the freeze's bus. */
  private glitchBox(t: number, midi: number, cents: number, vel: number, panAt: number): void {
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const f = mtof(midi) * Math.pow(2, cents / 1200)
    const vca = this.gn(0, nodes)
    const A = 0.05 * vel
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.002)
    vca.gain.setTargetAtTime(0, t + 0.01, 0.32)
    for (const [k, lvl] of [[1, 1], [4.02, 0.25]] as const) {
      const o = this.os("sine", f * k, nodes, srcs)
      o.frequency.setValueAtTime(f * k, t)
      o.frequency.exponentialRampToValueAtTime(f * k * 0.94, t + 0.3)
      o.connect(this.gn(lvl, nodes)).connect(vca)
    }
    vca.connect(this.pan(panAt, nodes)).connect(this.glass)
    this.run(nodes, srcs, t, t + 1.4)
  }

  /** The iron bell: a bronze bell's inharmonic partials on `f0`, each ringing its own length, and the strike. */
  private ironBell(t: number, f0: number, vel: number): void {
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const sum = this.gn(1, nodes)
    for (const [ratio, lvl, decay] of IRON_BELL) {
      const o = this.os("sine", f0 * ratio, nodes, srcs)
      const g = this.gn(0, nodes)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(0.135 * vel * lvl, t + 0.002)
      g.gain.setTargetAtTime(0, t + 0.004, decay / 2.4)
      o.connect(g).connect(sum)
    }
    const lp = this.bq("lowpass", 6000, 0.5, nodes)
    sum.connect(lp).connect(this.mix)
    this.send(lp, this.glass, 0.65, nodes)
    const n = this.noiseSrc(nodes)
    const sbp = this.bq("bandpass", 2350, 1.5, nodes)
    const sg = this.gn(0, nodes)
    sg.gain.setValueAtTime(0.22 * vel, t)
    sg.gain.setTargetAtTime(0, t + 0.002, 0.015)
    n.connect(sbp).connect(sg).connect(this.mix)
    n.start(t, this.rand() * 1.5)
    n.stop(t + 0.2)
    this.run(nodes, srcs, t, t + 9)
  }

  /** Bar 20.0 dark return vault lock-shut resonance: double-stage iron gate slam + deadbolt clank + cold dark iron modes. */
  private vaultLock(t: number, vel: number): void {
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []

    // Double-stage metallic slam (0 ms) + deadbolt "KA-CHUNK" catch (68 ms)
    for (const [dt, amp, fc1, fc2] of [[0, 0.28 * vel, 860, 1780], [0.068, 0.25 * vel, 1180, 2150]] as const) {
      for (const fc of [fc1, fc2]) {
        const n = this.noiseSrc(nodes)
        const bp = this.bq("bandpass", fc, 3.0, nodes)
        const g = this.gn(0, nodes)
        g.gain.setValueAtTime(amp, t + dt)
        g.gain.setTargetAtTime(0, t + dt + 0.002, 0.015)
        n.connect(bp).connect(g).connect(this.mix)
        this.send(g, this.glass, 0.35, nodes)
        n.start(t + dt, this.rand() * 1.4)
        n.stop(t + dt + 0.16)
      }
      const bolt = this.os("sine", dt === 0 ? 220 : 185, nodes, srcs)
      bolt.frequency.setValueAtTime(dt === 0 ? 220 : 185, t + dt)
      bolt.frequency.exponentialRampToValueAtTime(dt === 0 ? 54 : 48, t + dt + 0.055)
      const bg = this.gn(0, nodes)
      bg.gain.setValueAtTime(0.18 * vel, t + dt)
      bg.gain.setTargetAtTime(0, t + dt + 0.003, 0.052)
      bolt.connect(bg).connect(this.mix)
    }

    // Cold dark inharmonic iron-vault plate modes (110.0, 163.4, 241.8, 358.2 Hz)
    const mod = this.os("sine", LOCK_FREQS[3], nodes, srcs)
    const modG = this.gn(0, nodes)
    modG.gain.setValueAtTime(95, t)
    modG.gain.setTargetAtTime(0, t + 0.004, 0.14)
    mod.connect(modG)

    const decays = [1.35, 1.1, 0.82, 0.58] as const
    const lvls = [1, 0.82, 0.65, 0.48] as const
    LOCK_FREQS.forEach((f, i) => {
      const o = this.os("sine", f, nodes, srcs)
      if (i < 3) modG.connect(o.frequency)
      const g = this.gn(0, nodes)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(0.095 * vel * lvls[i]!, t + 0.003)
      g.gain.setTargetAtTime(0, t + 0.006, decays[i]!)
      const p = this.pan(i % 2 === 0 ? -0.42 : 0.42, nodes)
      o.connect(g).connect(p).connect(this.mix)
      this.send(p, this.glass, 0.55, nodes)
    })

    this.run(nodes, srcs, t, t + 2.5)
  }

  /**
   * WebAudio mirror of `vocoder_step` in `site/wasm/requiem_seq.blood`:
   * Warm triangle-sine vocal core + 3.3 kHz silk-filtered detuned vocal saws + 4-voice vocoded harmony
   * chord bed (`root + 3rd + 5th + 9th`), 52 ms legato portamento glide, 180 ms delayed 5.5 Hz (±18c)
   * vibrato, and morphing 3-formant (`F1, F2, F3`) + breathy 6 kHz vocal air band!
   */
  private vocoderNote(t: number, spec: VocNoteSpec, tr: number, chord: Chord, dur: number, swell: number): void {
    this.hitCount[LEAD]++
    this.hitCount[AIR]++
    const nodes: AudioNode[] = [], srcs: OscillatorNode[] = []
    const fTarget = mtof(spec.midi + tr)
    const fStart = this.vocLastFreq > 0 ? this.vocLastFreq : fTarget * 0.972
    this.vocLastFreq = fTarget
    const end = t + Math.max(0.08, dur)

    const carrierBus = this.gn(1, nodes)
    const sawMix = this.gn(0.56, nodes)
    const silkLp = this.bq("lowpass", 3300, 0.7, nodes)
    sawMix.connect(silkLp).connect(carrierBus)

    // Delayed 5.5 Hz ±18 cents vibrato blooming smoothly after 180 ms
    const vibOsc = this.os("sine", 5.5, nodes, srcs)
    const vibGain = this.gn(0, nodes)
    if (dur > 0.2) {
      vibGain.gain.setValueAtTime(0, t)
      vibGain.gain.setValueAtTime(0, t + 0.18)
      vibGain.gain.linearRampToValueAtTime(fTarget * 0.0052, Math.min(end, t + 0.42))
    }
    vibOsc.connect(vibGain)

    // Warm triangle-sine vocal core (0.5x human soprano fundamental + 1x harmonic air)
    for (const [type, mult, lvl] of [["sine", 0.5, 0.34], ["triangle", 0.5, 0.28], ["triangle", 1, 0.15]] as const) {
      const o = this.os(type, fStart * mult, nodes, srcs)
      o.frequency.setValueAtTime(fStart * mult, t)
      o.frequency.setTargetAtTime(fTarget * mult, t, 0.052)
      vibGain.connect(o.frequency)
      o.connect(this.gn(lvl, nodes)).connect(carrierBus)
    }

    // Silk-filtered detuned vocal saws (0.5x soprano + 0.25x chest warmth)
    for (const [mult, cents, lvl] of [[0.5, -11, 0.28], [0.5, 0, 0.26], [0.5, 11, 0.28], [0.25, 0, 0.22]] as const) {
      const o = this.os("sawtooth", fStart * mult, nodes, srcs)
      o.detune.value = cents
      o.frequency.setValueAtTime(fStart * mult, t)
      o.frequency.setTargetAtTime(fTarget * mult, t, 0.052)
      vibGain.connect(o.frequency)
      o.connect(this.gn(lvl, nodes)).connect(sawMix)
    }

    // 4-voice lush vocoded harmony chord bed (`root + 3rd + 5th + 9th`) sitting softly underneath
    for (let i = 0; i < Math.min(4, chord.tones.length); i++) {
      const cf = mtof(chord.tones[i]!)
      const co = this.os(i % 2 === 0 ? "sawtooth" : "triangle", cf, nodes, srcs)
      co.detune.value = (i - 1.5) * 4
      co.connect(this.gn(0.085 * swell, nodes)).connect(sawMix)
    }

    // Female soprano singing vowel formant trajectories [F1_0, F1_1, F2_0, F2_1, F3]
    const vMap: Record<VocVowel, readonly [number, number, number, number, number]> = {
      ah: [580, 750, 1340, 1220, 2820],
      ee: [345, 420, 2240, 1980, 3020],
      oh: [440, 540, 930, 990, 2660],
      oo: [350, 410, 780, 870, 2540],
      eh: [535, 640, 1850, 1580, 2800],
      la: [380, 805, 1560, 1380, 2940],
    }
    const [f1a, f1b, f2a, f2b, f3] = vMap[spec.vowel]
    const formantSum = this.gn(1, nodes)

    for (const [fa, fb, q, gAmt] of [
      [f1a, f1b, 3.2, 0.85],
      [f2a, f2b, 3.6, 0.92],
      [f3, f3, 3.4, 0.44],
    ] as const) {
      const bp = this.bq("bandpass", fa, q, nodes)
      bp.frequency.setValueAtTime(fa, t)
      bp.frequency.setTargetAtTime(fb, t + 0.01, 0.065)
      carrierBus.connect(bp).connect(this.gn(gAmt, nodes)).connect(formantSum)
    }

    // Warm chest body + breathy 6 kHz vocal air whisper
    const chestLp = this.bq("lowpass", f1b, 0.8, nodes)
    carrierBus.connect(chestLp).connect(this.gn(0.18, nodes)).connect(formantSum)

    const breathSrc = this.noiseSrc(nodes)
    const airBp = this.bq("bandpass", 6050, 1.8, nodes)
    const airG = this.gn(0, nodes)
    airG.gain.setValueAtTime(0.055 * spec.vel, t)
    airG.gain.setTargetAtTime(0.012 * spec.vel, t + 0.01, 0.028)
    breathSrc.connect(airBp).connect(airG).connect(formantSum)

    const vca = this.gn(0, nodes)
    const peakGain = 0.24 * spec.vel * swell
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(peakGain, t + 0.028)
    vca.gain.setTargetAtTime(peakGain * 0.92, t + 0.05, 0.16)
    vca.gain.setTargetAtTime(0, end, 0.085)

    formantSum.connect(vca).connect(this.stems[LEAD]!)
    this.send(vca, this.revIn, 0.58, nodes)
    this.send(vca, this.echoIn, 0.17, nodes)

    breathSrc.start(t, this.rand() * 1.4)
    breathSrc.stop(end + 0.35)
    this.run(nodes, srcs, t, end + 0.38)
  }

  /** Soft filtered stereo cloud-rain ambience bed (1.9..3.7 kHz) across Bars 12..13. */
  private cloudRain(t0: number, dur: number): void {
    const nodes: AudioNode[] = []
    const t1 = t0 + Math.max(0.5, dur)
    for (const [fc, panAt] of [[2550, -0.55], [3150, 0.55]] as const) {
      const n = this.noiseSrc(nodes)
      const bp = this.bq("bandpass", fc, 1.1, nodes)
      const g = this.gn(0, nodes)
      g.gain.setValueAtTime(0, t0)
      g.gain.linearRampToValueAtTime(0.022, t0 + 0.14)
      g.gain.setValueAtTime(0.022, Math.max(t0 + 0.15, t1 - 0.18))
      g.gain.linearRampToValueAtTime(0, t1 + 0.08)
      const pn = this.pan(panAt, nodes)
      n.connect(bp).connect(g).connect(pn).connect(this.stems[AIR]!)
      this.send(pn, this.revIn, 0.44, nodes)
      n.start(t0, this.rand() * 1.5)
      n.stop(t1 + 0.12)
      this.own(nodes, [n], n)
    }
  }
}

/* ================================================================== controllers */

const ZERO_METERS: StemLevels = { levels: [0, 0, 0, 0, 0, 0], hits: [0, 0, 0, 0, 0, 0], energy: 0 }

function liveContext(): AudioContext | null {
  const ac = sfxContext()
  if (!ac) return null
  if (ac.state !== "running") void ac.resume().catch(() => {})
  return ac
}

type LiveSession = Engine | RequiemSeqWorkletSession

class Controller<Id extends HemoAnimeVariantId = HemoAnimeOpId> {
  readonly id: Id
  private readonly variantMeta: HemoAnimeVariantMeta
  private engine: LiveSession | null = null
  private readonly cb: VariationCallbacks
  private readonly handle = { stop: (): void => this.stop() }

  constructor(cb: VariationCallbacks, id: Id) {
    this.id = id
    this.variantMeta = getHemoAnimeVariantMeta(id)
    this.cb = cb
    if (typeof window !== "undefined") {
      prefetchRequiemSeqAssets()
      const ac = sfxContext()
      if (canUseRequiemSeqWorklet(ac)) {
        void warmRequiemSeqWorklet(ac).catch(() => { bank() })
      } else {
        bank()
      }
    }
  }

  private startFallback(ac: AudioContext, fromPhase: Phase, held: boolean): void {
    noteRequiemSeqFallback()
    bank()
    const fallback = new Engine(ac, this.cb, true, false, () => {
      if (this.engine === fallback) { this.engine = null; live.delete(this.handle) }
    }, this.variantMeta)
    this.engine = fallback
    live.add(this.handle)
    fallback.begin(fromPhase, held && fromPhase === "leadin" ? HELD_LEAD_BAR : PHASE_START[fromPhase])
  }

  start(fromPhase: Phase = "leadin"): void { this.launch(fromPhase, false) }

  startHeld(): void { this.launch("leadin", true) }

  private launch(fromPhase: Phase, held: boolean): void {
    const ac = liveContext()
    if (!ac) return
    for (const other of [...live]) if (other !== this.handle) other.stop()
    stopAllExtraVariations()
    stopAllVariations()
    this.engine?.kill(true)

    if (canUseRequiemSeqWorklet(ac)) {
      const session = new RequiemSeqWorkletSession(
        ac,
        held ? SEQ_TRACK_ANIME_OP_HELD : SEQ_TRACK.animeOp,
        this.cb,
        () => {
          if (this.engine === session) { this.engine = null; live.delete(this.handle) }
        },
        (resumePhase) => {
          if (this.engine === session || this.engine === null) {
            this.startFallback(ac, resumePhase, held)
          }
        },
        this.variantMeta.variantIndex,
      )
      this.engine = session
      live.add(this.handle)
      session.begin(fromPhase)
      return
    }

    this.startFallback(ac, fromPhase, held)
  }

  jumpTo(phase: Phase): void {
    const e = this.engine
    if (!e || e.dead || e.phase === "idle") { this.start(phase); return }
    e.jump(phase)
  }

  stepLeadIn(): boolean { return this.engine?.stepLead() ?? false }

  release(): void { this.engine?.release() }

  stop(): void {
    this.engine?.kill(false)
    this.engine = null
    live.delete(this.handle)
  }

  readMeters(): StemLevels { return this.engine ? this.engine.meters() : ZERO_METERS }

  getPhase(): RequiemPhase { return this.engine?.phase ?? "idle" }
}

export function createHemoAnimeOpController(cb?: VariationCallbacks): HemoAnimeOpController<HemoAnimeOpId>
export function createHemoAnimeOpController<Id extends HemoAnimeVariantId>(cb: VariationCallbacks, variantId: Id): HemoAnimeOpController<Id>
export function createHemoAnimeOpController<Id extends HemoAnimeVariantId = HemoAnimeOpId>(
  cb: VariationCallbacks = {},
  variantId?: Id,
): HemoAnimeOpController<Id> {
  return new Controller<Id>(cb, (variantId ?? HEMO_ANIME_OP_ID) as Id)
}

/** The lab's solo: the chorus's "la-ahh!" choir, pads, piano and bells alone (four bars), then the room. */
export function auditionHemoAnimeChoirSolo(): { stop: () => void; readMeters: () => StemLevels } {
  const ac = liveContext()
  if (!ac) return { stop: () => {}, readMeters: () => ZERO_METERS }
  for (const other of [...live]) other.stop()
  stopAllExtraVariations()
  stopAllVariations()
  let engine: LiveSession | null = null
  const handle = { stop: (): void => { engine?.kill(true); engine = null; live.delete(handle) } }

  const runFallback = (): void => {
    bank()
    const fb = new Engine(ac, {}, true, true, () => {
      if (engine === fb) live.delete(handle)
    })
    engine = fb
    live.add(handle)
    fb.begin("choir")
  }

  if (canUseRequiemSeqWorklet(ac)) {
    const ws = new RequiemSeqWorkletSession(
      ac,
      SEQ_TRACK.choirSolo,
      {},
      () => {
        if (engine === ws) live.delete(handle)
      },
      () => {
        if (engine === ws || engine === null) runFallback()
      },
    )
    engine = ws
    live.add(handle)
    ws.begin("choir")
  } else {
    runFallback()
  }

  return { stop: handle.stop, readMeters: () => engine?.meters() ?? ZERO_METERS }
}

export function stopAllHemoAnimeOp(): void {
  for (const c of [...live]) c.stop()
}

/**
 * Lab QA: render the whole OP offline at 48 kHz and report its levels act by act (peak, RMS, NaNs)
 * so the mix can be checked without speakers. Not used by the page itself.
 */
export async function renderHemoAnimeOpOffline(
  from: Phase = "leadin",
  variantId: HemoAnimeVariantId = HEMO_ANIME_OP_ID,
): Promise<{
  buffer: AudioBuffer
  peak: number
  rms: number
  nans: number
  acts: { act: string; rms: number; peak: number }[]
  renderMs: number
}> {
  await bank().ready
  const vMeta = getHemoAnimeVariantMeta(variantId)
  const s16 = 60 / vMeta.bpm / 4
  const totalSpanSec = spanSecondsAt(s16, PHASE_START[from], 0, (END_BAR - PHASE_START[from]) * 16)
  const seconds = totalSpanSec + 4
  const sr = 48000
  const oc = new OfflineAudioContext(2, Math.ceil(seconds * sr), sr)
  const engine = new Engine(oc, {}, false, false, () => {}, vMeta)
  engine.begin(from)
  // Schedule a quarter second at a time, like the live clock: Chrome runs every connected node that
  // has not started yet, so scheduling the whole song up front would cost far more than playing it.
  const slice = 0.25
  engine.runUntil(slice + LOOKAHEAD)
  for (let at = slice; at < seconds - slice; at += slice) {
    const now = at
    void oc.suspend(now).then(() => { engine.runUntil(now + slice + LOOKAHEAD); return oc.resume() })
  }
  const t0 = performance.now()
  const buffer = await oc.startRendering()
  const renderMs = performance.now() - t0
  const L = buffer.getChannelData(0), R = buffer.getChannelData(1)
  let peak = 0, sum = 0, nans = 0
  for (const d of [L, R]) {
    for (let i = 0; i < d.length; i++) {
      const x = d[i]!
      if (!Number.isFinite(x)) { nans++; continue }
      const a = Math.abs(x)
      if (a > peak) peak = a
      sum += x * x
    }
  }
  const at = (bar: number): number =>
    Math.floor((0.08 + spanSecondsAt(s16, PHASE_START[from], 0, Math.max(0, (bar - PHASE_START[from]) * 16))) * sr)
  const spans: readonly (readonly [string, number, number])[] = [
    ["leadin", -3, 0], ["lockin", 0, 4], ["2x", 4, 8], ["chorus", 8, 12], ["solo", 12, 14],
    ["keychange", 14, 16], ["climax", 16, 18], ["freeze", 18, 19], ["return", 19, 20], ["verdict", 20, 22],
  ]
  const acts: { act: string; rms: number; peak: number }[] = []
  for (const [act, b0, b1] of spans) {
    if (b1 <= PHASE_START[from]) continue
    const i0 = Math.max(0, at(Math.max(b0, PHASE_START[from]))), i1 = Math.min(L.length, at(b1))
    let s = 0, p = 0
    for (let i = i0; i < i1; i++) {
      const l = L[i]!, r = R[i]!
      if (Number.isFinite(l) && Number.isFinite(r)) { s += l * l + r * r; p = Math.max(p, Math.abs(l), Math.abs(r)) }
    }
    acts.push({ act, rms: Math.sqrt(s / Math.max(1, (i1 - i0) * 2)), peak: p })
  }
  return { buffer, peak, rms: Math.sqrt(sum / (buffer.length * 2)), nans, acts, renderMs }
}