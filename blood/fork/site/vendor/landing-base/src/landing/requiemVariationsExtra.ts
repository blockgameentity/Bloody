/**
 * Four more Requiem Audition Lab songs, pure Web Audio, no samples: an acid-techno 303 rave,
 * a dark-80s synthwave mass, a neuro drum & bass sub ritual, and INFINITE BLOOD, a hypnotic
 * 104 BPM dark midtempo electro mass after Kit's own "Infinite Lives" (2015). They run on the same
 * arrangement as the original three (`requiemVariations.ts`) and follow the same contract.
 * This module is a self-contained fork of that engine (none of its internals are exported), with
 * four new voices:
 *
 *   - the TB-303: one persistent saw through a steep resonant low-pass (Q 13 to 16 dB) whose
 *     corner drives two cascaded biquads from a single ConstantSource, an accent VCA with snappy
 *     per-step decay, portamento slides that never retrigger the envelope, an overdrive stage
 *     that bites in the 2x and the fury, and a dotted-eighth echo
 *   - supersaw pads: four detuned saws per chord tone on their own hard sidechain (-15 dB on
 *     every kick), as long swells or as power-chord stabs
 *   - a gated-reverb 80s snare, Simmons-style descending tom fills and a high octave arpeggiator
 *   - the neuro Reese: three detuned saws and a sine sub, clipped and then split into two band-pass
 *     formants and a roving notch that twist against each other on the beat grid
 *
 * INFINITE BLOOD opts into four more (`Song.studio`, `silky`, `padVoice`, `arpVoice`): drums
 * from requiemDsp.ts's pre-rendered studio bank, the zero-fatigue master measured from the drop of
 * "Infinite Lives" (a warm 40-85 Hz shelf, a 280-450 Hz mud scoop, a silk dip over 2-3.2 kHz, a
 * breath of 5 kHz air, a gentle roof above 8 kHz, a lower ceiling and no siren), a wide stereo
 * analog pad on its own bus (-3 dB at 2.8 kHz, nothing above 6.5 kHz), and a stereo chime / pluck
 * arpeggio with a ping-pong echo. Five more are its own: `Song.leadMorph`, a lead-in that starts as
 * the site's dark "reese sub" tab click, wakes slowly over 24 eighths into the pads, sub and chime,
 * and carries its motif on through the lock-in as a warm resonant pulse opening into the lead,
 * over a bar 0 drop with a sub boom; `Section.hook`, the spacious percussive synth lead of
 * "Infinite Lives" (punchy low stabs answered by long glowing high notes); `Song.freezeSolo`, the
 * soprano soaring on alone through bar 18's freeze; and `Song.shatter`, glass timed to the page's
 * GPU shatter (pre-cracks, the shatter, the tape rewind and its lock).
 *
 * The arrangement (bars counted from the lock-in, 16 sixteenths a bar):
 *
 *   bars -3..-1  leadin      8th   the opening motif, one note per eighth, filter opening toward bar 0
 *   bars  0..3   lockin      1x    the dance groove: sidechained kick, sub, the song's signature synth
 *   bars  4..7   doubletime  2x    riser and roll (or tom fill), impact, then the double-time surge
 *   bars  8..11  choir       1/2x  (or 1/4x) the slam: sub drop, bell toll, the monk choir overhead
 *   bars 12..13  rain        1/2x  the storm gathers under the full choir
 *   bars 14..15  rain        2x    fury: double time slams back in over the choir
 *   bars 16..17  rain        2x    overdrive: machine-gun kicks, cantors on top, siren, double bells
 *   bar  18      freeze      still dry bus cut dead on beat 1, only the 8.6 s stone nave rings
 *   bar  19      return      1x    the vacuum: reverse cymbal, reverse impact, rising sub, inhaling choir
 *   bars 20..21  verdict     1/4x  titanic boom, two bronze bells, the cathedral chord, the choir cadence
 *
 * The choir is rendered ahead on an OfflineAudioContext (cached per song) into a four-channel
 * buffer (low section L/R, high section L/R) and played locked to the bar grid through the live
 * stone-nave convolver, exactly as in the original three.
 *
 * Dev-only (:5295 `/requiem-lab`): excluded from `scripts/build-public-bgrep.ts`.
 */
import { sfxContext } from "./bloodSfx"
import { buildStudioDrumBank, type DrumVoiceId, layerFor, type StudioDrumBank, type StudioDrumConfig } from "./requiemDsp"
import { stopAllVariations } from "./requiemVariations"
import type {
  BeatEvent,
  RequiemPhase,
  StemLevels,
  VariationCallbacks,
  VariationController,
  VariationMeta,
} from "./requiemLabTypes"

export type ExtraVariationId = "acid-monastery" | "phantom-synth" | "sub-ritual" | "infinite-blood"

export interface ExtraVariationMeta extends Omit<VariationMeta, "id"> {
  id: ExtraVariationId
  /** Maps onto one of the 3 visual FX palettes ("iron-abbey" | "dies-irae" | "catacomb"). */
  fxStyle: "iron-abbey" | "dies-irae" | "catacomb"
}

type Phase = Exclude<RequiemPhase, "idle">
type Gear = BeatEvent["gear"]

/* ================================================================== timeline */

const PHASE_START: Record<Phase, number> = {
  leadin: -3,
  lockin: 0,
  doubletime: 4,
  choir: 8,
  rain: 12,
  freeze: 18,
  return: 19,
  verdict: 20,
}
const CHOIR_BAR = 8
const END_BAR = 22
/**
 * Seconds of nave after the last bar before a finished song tears down: long enough that the
 * page's 8 s verdict shatter heals back into the sheet before the audio graph goes.
 */
const TAIL_SECONDS = 9.5
const LOOKAHEAD = 0.16
const TICK_MS = 25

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

/** Pattern characters: X accent, x hit, o medium, - ghost, r a roll inside the sixteenth (hat triplets, kick and snare 32nds). */
function velOf(c: string | undefined): number {
  switch (c) {
    case "X": return 1
    case "x": return 0.78
    case "o": return 0.55
    case "r": return 0.6
    case "-": return 0.3
    default: return 0
  }
}

function disconnect(n: AudioNode): void {
  try { n.disconnect() } catch { /* already gone */ }
}

/* ================================================================== songs */

type SnareKind = "clap909" | "gated" | "amen" | "cavern"
interface SnareTone {
  body: number
  bodyTau: number
  /** How much of the tuned body sits under the noise (a 909 clap has almost none). */
  bodyAmt: number
  noiseTau: number
  hp: number
  lp: number
  ring: readonly number[]
  ringTau: number
  clap: boolean
  snap: number
  plate: number
  nave: number
  level: number
  /** Gated reverb: the noise is held open this long, then slammed shut (s). */
  gate?: number
}
const SNARES: Record<SnareKind, SnareTone> = {
  clap909: { body: 236, bodyTau: 0.025, bodyAmt: 0.3, noiseTau: 0.085, hp: 950, lp: 3400, ring: [], ringTau: 0.03, clap: true, snap: 0.35, plate: 0.4, nave: 0.07, level: 0.95 },
  gated: { body: 186, bodyTau: 0.08, bodyAmt: 1, noiseTau: 0.5, hp: 700, lp: 6500, ring: [228, 437], ringTau: 0.06, clap: false, snap: 0.8, plate: 0.16, nave: 0.07, level: 0.62, gate: 0.25 },
  amen: { body: 204, bodyTau: 0.06, bodyAmt: 1, noiseTau: 0.11, hp: 1500, lp: 7200, ring: [334, 1830], ringTau: 0.045, clap: false, snap: 0.95, plate: 0.3, nave: 0.05, level: 0.88 },
  cavern: { body: 182, bodyTau: 0.14, bodyAmt: 1, noiseTau: 0.3, hp: 1200, lp: 4500, ring: [296, 512, 873], ringTau: 0.12, clap: true, snap: 0.6, plate: 0.45, nave: 0.85, level: 1 },
}

interface KickTone { f0: number; f1: number; sweep: number; tau: number; click: number; drive: number }
interface BassTone {
  /** Detuned saw (Reese) level at full grit. */
  saw: number
  /** Pre-shaper drive: how much warm 2nd/3rd harmonic the sine sub grows. */
  drive: number
  /** Decay time constant while a note is held. */
  decay: number
  /** Low-pass on the harmonics: the part laptop speakers can actually play. */
  harmHz: number
  /** Drive into the Reese's shaper: how hard the detuned saws snarl. */
  reese: number
  /** Saw detunes in cents (two for a Moog/Reese pair, three for the neuro Reese). */
  detune?: readonly number[]
  /** Route the clipped saws through two moving band-pass formants and a roving notch. */
  neuro?: boolean
  /** Output trim for the whole bass voice (default 1). */
  level?: number
}
interface TbTone {
  wave: OscillatorType
  /** Filter corner with the knob shut (Hz); `open` 0..1.2 lifts it up to three octaves. */
  cut: number
  /** Envelope depth: how far each pluck throws the corner above it. */
  env: number
  /** Resonance in dB (an accent adds 3). */
  q: number
  level: number
  /** Dotted-eighth echo send. */
  echo: number
}

/** [sixteenth, midi, length in sixteenths, velocity?, glide-to midi?] */
type BassNote = readonly [number, number, number, number?, number?]
/** [sixteenth, midi, length in sixteenths, accent, slide in from the previous note] */
type TbStep = readonly [number, number, number, boolean, boolean]
/**
 * [sixteenth, midi, velocity, length in sixteenths?, glide in from midi?]: one note of the
 * percussive lead, a stab unless it is held 1.5 sixteenths or more.
 */
type HookStep = readonly [number, number, number, number?, number?]
type Pat = readonly string[]
interface Section {
  kick?: Pat
  snare?: Pat
  rim?: Pat
  hat?: Pat
  ohat?: Pat
  shaker?: Pat
  taiko?: Pat
  clang?: Pat
  lead?: Pat
  /** Descending electronic toms: each hit in a bar a quarter-octave under the last. */
  tom?: Pat
  bass?: readonly (readonly BassNote[])[]
  grit?: number
  /** Filter wobble period in sixteenths on every held bass note (the neuro Reese). */
  wobble?: number
  snareTone?: SnareKind
  /** One TB-303 bar per entry. */
  tb?: readonly (readonly TbStep[])[]
  /** The 303's filter knob for the section (it opens 0.07 more every bar). */
  tbOpen?: number
  /** Overdrive into the 303's shaper: 1 clean, 4+ screaming. */
  tbDrive?: number
  /** Pad hits; each holds the bar's chord until the next hit or the bar line. */
  pad?: Pat
  chords?: readonly (readonly number[])[]
  /** Sixteen arpeggio notes a bar (0 rests). */
  arp?: readonly (readonly number[])[]
  arpOpen?: number
  /** Stereo spread of the analog pads and the pluck arpeggio: 0 mono, 1 hard left and right. */
  width?: number
  /** The analog pads' climax: 0 warm, 1 a supersaw pair per tone and the filter opened. */
  padBright?: number
  /** The percussive lead's notes, one bar per entry. */
  hook?: readonly (readonly HookStep[])[]
  /** The percussive lead's climax: 0 a narrow chorus, 1 wider, brighter and struck harder. */
  hookBright?: number
  /** The percussive lead's send into its dotted-eighth ping-pong (default 0.3). */
  hookEcho?: number
}
/** Bars 12-13 are "rain", 14-15 "fury" (double time over the choir), 16-17 "apoc" (overdrive). */
type SectionKey = "lead" | "lock" | "dbl" | "choir" | "rain" | "fury" | "apoc"

interface Song {
  meta: ExtraVariationMeta
  kick: KickTone
  bass: BassTone
  tb?: TbTone
  snare: SnareKind
  /** The snare the transition rolls use (a gated snare would smear a 32nd roll). */
  rollSnare?: SnareKind
  rim: "metal" | "wood"
  /** The lead-in motif's voice. */
  lead: "acid" | "brass" | "growl" | "chime"
  motif: readonly number[]
  /** Per motif note: x plain, X accent, s slide in, S both (the 303 lead-in). */
  motifFx?: string
  /** What tumbles into bars 4 and 8: a snare roll, or 80s toms. */
  fill: "roll" | "toms"
  tomHz: number
  /** Closed and open hat decay (s). */
  hatTau: readonly [number, number]
  clangHz: number
  bellHz: number
  root: number
  chord: readonly number[]
  choirGear: Gear
  rainGear: Gear
  sections: Record<SectionKey, Section>
  choir: readonly Line[]
  /** Drums from requiemDsp's pre-rendered studio bank (tuned by this config) instead of the live kit. */
  studio?: StudioDrumConfig
  /** The zero-fatigue master and FX (see the header): for ears that harsh drums hurt. */
  silky?: boolean
  /** "analog": the wide stereo pad on its own bus; the default is the mono supersaw. */
  padVoice?: "supersaw" | "analog"
  /** "pluck": a stereo, ping-pong-echoed pluck; the default is the resonant saw arpeggiator. */
  arpVoice?: "saw" | "pluck"
  /** A sixteenth of dead air on the dry bus before bar 14's fury. */
  vacuum14?: boolean
  /**
   * The lead-in morph: its 24 eighths start as the site's dark "reese sub" tab click (a mono B1
   * thump under a 220 Hz low-pass, 60 ms) and bloom into the pads, sub and chime (see `morphCut`
   * and `morphBloom`), then a sixteenth of dead air before bar 0. The motif does not stop there:
   * `morphCarry` plays it on through the lock-in as a warm resonant pulse that opens toward the
   * glowing percussive lead, and bar 0 lands with a sub boom and a taiko under the first kick.
   */
  leadMorph?: boolean
  /**
   * The freeze solo: bar 18 cuts the dry bus as usual, but the choir keeps its own dry tap and its
   * own stone nave for that bar, so the soprano soars on alone through the frozen cathedral.
   */
  freezeSolo?: boolean
  /**
   * The verdict's glass, timed to the page's GPU shatter: crystalline pre-cracks accelerating
   * through bar 19's second half, a wide shatter fanning left to right on bar 20's downbeat, and
   * 4.6 s later the rewind (shards swelling backward to the centre, a tape-bending chord and the
   * master's tape filter closing 3.2 kHz to 180 Hz) ending on a muted glass lock click at 6.8 s.
   */
  shatter?: boolean
}

/** Sixteen sixteenths of bass from a note row and an accent row. */
function seq16(midis: readonly number[], accents: string): BassNote[] {
  return midis.map((m, i): BassNote => [i, m, 1, Math.max(0.45, velOf(accents[i]))])
}
/** The rolling 16th octave bass: root, octave, root, octave. */
function roll16(root: number, accents = "XoxoXoxoXoxoXoxo"): BassNote[] {
  return seq16(Array.from({ length: 16 }, (_, i) => (i % 2 ? root + 12 : root)), accents)
}
/**
 * One 303 bar from sixteen notes and sixteen flags: `.` rest, `x` note, `X` accent, `s` slide in,
 * `S` accented slide, `=` hold the previous note. A note before a slide is held into it (legato).
 */
function tb(notes: readonly number[], flags: string): TbStep[] {
  const out: TbStep[] = []
  for (let s = 0; s < 16; s++) {
    const f = flags[s] ?? "."
    if (f === "." || f === "=") continue
    let len = 1
    while (s + len < 16 && flags[s + len] === "=") len++
    const next = flags[s + len]
    if (next === "s" || next === "S") len += 0.15
    out.push([s, notes[s]!, len, f === "X" || f === "S", f === "s" || f === "S"])
  }
  return out
}

/** A smoothstep: 0 below `a`, 1 above `b`. */
function smooth(p: number, a: number, b: number): number {
  const x = Math.max(0, Math.min(1, (p - a) / (b - a)))
  return x * x * (3 - 2 * x)
}
/**
 * The lead-in morph's low-pass: the tab click's 220 Hz through the first third (eighths 0-6 stay
 * deep and restrained), 1.2 kHz by p 0.72, 2.6 kHz at bar 0.
 */
function morphCut(p: number): number {
  if (p <= MORPH_WAKE) return 220
  if (p <= MORPH_OPEN) return 220 * Math.pow(1200 / 220, (p - MORPH_WAKE) / (MORPH_OPEN - MORPH_WAKE))
  return 1200 * Math.pow(2600 / 1200, Math.min(1, (p - MORPH_OPEN) / (1 - MORPH_OPEN)))
}
/** How far the pads, the sub glide and the thump's tail have bloomed out of the click (0 until p 0.3). */
function morphBloom(p: number): number {
  return 0.8 * smooth(p, MORPH_WAKE, MORPH_OPEN) + 0.2 * smooth(p, MORPH_OPEN, 1)
}
/** Where the lead-in starts to wake (the click alone before it), and where the chime and the pulse rise. */
const MORPH_WAKE = 0.3
const MORPH_OPEN = 0.72
/** The lead-in's 24 eighths: an eighth's sixteenth index over 46 is its progress. */
const MORPH_SPAN = 46

/** A sixteen-step up-and-down arpeggio over four chord tones. */
function arp16(tones: readonly number[]): number[] {
  const order = [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 3]
  return order.map(k => tones[k]!)
}

/* ------------------------------------------------------------------ the choir score */

/* ------------------------------------------------------------------ the choir score */

/** `sa` and `so` are the soprano's open /a/ and luminous /o/. */
type Vowel = "u" | "o" | "a" | "m" | "blood" | "sa" | "so"
/** [beat offset inside the phrase, midi of the melody]. */
type Note = readonly [number, number]
interface Phrase {
  /** Beats from bar 8, beat 1. */
  at: number
  len: number
  v: Vowel
  n: readonly Note[]
  amp?: number
  /** Stop dead at the end (the freeze). */
  cut?: boolean
  /** Crescendo from nothing (the return). */
  swell?: boolean
  /** Crescendo through the second half of the phrase to this multiple of its level. */
  grow?: number
}
interface Part {
  /** Semitones from the melody: organum fifths and octaves, or chord tones. */
  off: number
  voices: number
  level: number
  /** 0 = the low section stem, 1 = the high section stem. */
  stem: 0 | 1
  width: number
}
interface Line {
  seed: number
  parts: readonly Part[]
  phrases: readonly Phrase[]
  /** Portamento time constant between melisma notes (s). */
  glide: number
  /** Vibrato depth in cents once it has bloomed. */
  vib: number
  /** Per-monk detune range in cents. */
  spread: readonly [number, number]
  breath: number
  solo?: boolean
  /** Vocal-tract scale: above 1 for tenors (shorter tracts, higher formants). */
  tract?: number
  /** Vibrato rate (Hz, default 4.8-5.4). */
  vibHz?: number
  /** Bloom the vibrato this long into every sustained pitch instead of 350 ms into the phrase. */
  vibAfter?: number
  /** A soprano: her first formant and tilt ride just over her fundamental, with a breathy air halo. */
  soprano?: boolean
}

function ph(at: number, len: number, v: Vowel, n: readonly Note[], o: { amp?: number; cut?: boolean; swell?: boolean; grow?: number } = {}): Phrase {
  return { at, len, v, n, ...o }
}

/** The soaring cantors: one section an octave and more over the organum, bars 14 to 17 only. */
function cantors(seed: number, phrases: readonly Phrase[], voices = 7): Line {
  return {
    seed, glide: 0.06, vib: 21, spread: [5, 13], breath: 0.05, tract: 1.12,
    parts: [{ off: 0, voices, level: 0.8, stem: 1, width: 0.95 }],
    phrases,
  }
}

/* ------------------------------------------------------------------ the choir scores */

const ACID_CHOIR: readonly Line[] = [
  {
    // Monastic unison in octaves: F#1 + F#2 + C#3, roaring BLOOD over the half-time acid.
    seed: 41, glide: 0.05, vib: 14, spread: [6, 16], breath: 0.06,
    parts: [
      { off: -12, voices: 9, level: 0.62, stem: 0, width: 0.3 },
      { off: 0, voices: 10, level: 0.95, stem: 0, width: 0.5 },
      { off: 7, voices: 9, level: 0.72, stem: 1, width: 0.75 },
    ],
    phrases: [
      ph(0, 7.6, "blood", [[0, 42], [4, 43], [6, 42]]),
      ph(8, 7.6, "u", [[0, 42], [2, 43], [3, 42], [4, 40], [5.5, 42]]),
      ph(16, 3.8, "a", [[0, 42], [1, 43], [2, 45], [3, 43]], { amp: 1.1 }),
      ph(20, 3.8, "blood", [[0, 42], [2, 40]], { amp: 1.15 }),
      ph(24, 7.6, "a", [[0, 45], [2, 43], [3, 45], [4, 47], [6, 45]], { amp: 1.2 }),
      ph(32, 3.6, "blood", [[0, 47], [2, 45]], { amp: 1.25 }),
      ph(36, 4, "blood", [[0, 42]], { amp: 1.3, cut: true }),
      ph(44, 4, "u", [[0, 37], [2, 40], [3, 42]], { amp: 1.1, swell: true }),
    ],
  },
  // The high-octave brothers: F#4 climbing to C#5 through the overdrive.
  cantors(43, [
    ph(24, 7.6, "a", [[0, 66], [2, 67], [3, 69], [5, 67], [6, 66]], { amp: 0.9 }),
    ph(32, 3.8, "a", [[0, 66], [1, 67], [2, 69], [3, 71]], { amp: 1.05 }),
    ph(36, 4, "blood", [[0, 73]], { amp: 1.2, cut: true }),
  ]),
  {
    // F# major at the verdict: the A# Picardy third over the octaves.
    seed: 42, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -24, voices: 6, level: 0.5, stem: 0, width: 0.25 },
      { off: -12, voices: 8, level: 0.85, stem: 0, width: 0.45 },
      { off: -5, voices: 7, level: 0.7, stem: 1, width: 0.6 },
      { off: 0, voices: 7, level: 0.75, stem: 1, width: 0.7 },
      { off: 4, voices: 7, level: 0.62, stem: 1, width: 0.85 },
      { off: 12, voices: 5, level: 0.42, stem: 1, width: 0.95 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 54]], { amp: 1.3 }), ph(52, 8, "o", [[0, 54]], { amp: 1.15 })],
  },
]

const PHANTOM_CHOIR: readonly Line[] = [
  {
    // The baritones: A Aeolian plainchant around A2, oktavists an octave under.
    seed: 51, glide: 0.05, vib: 13, spread: [6, 15], breath: 0.06,
    parts: [
      { off: 0, voices: 9, level: 0.95, stem: 0, width: 0.45 },
      { off: -12, voices: 5, level: 0.42, stem: 0, width: 0.2 },
    ],
    phrases: [
      ph(0, 7.6, "u", [[0, 45], [1.5, 48], [3, 47], [4, 45], [5, 43], [6, 45]]),
      ph(8, 3.8, "o", [[0, 48], [1, 50], [2, 48], [3, 47]]),
      ph(12, 3.8, "blood", [[0, 45]], { amp: 1.05 }),
      ph(16, 7.8, "a", [[0, 45], [1, 48], [2, 52], [3, 50], [4, 48], [5, 47], [6, 45]], { amp: 1.1 }),
      ph(24, 5.8, "a", [[0, 52], [1, 53], [2, 52], [3, 50], [4, 48], [5, 47]], { amp: 1.15 }),
      ph(30, 1.9, "blood", [[0, 45]], { amp: 1.2 }),
      ph(32, 3.8, "blood", [[0, 48], [2, 47]], { amp: 1.25 }),
      ph(36, 4, "blood", [[0, 45]], { amp: 1.3, cut: true }),
      ph(44, 4, "a", [[0, 40], [2, 45]], { swell: true }),
    ],
  },
  {
    // The high baritones weave against them, in organum a fourth below themselves.
    seed: 52, glide: 0.045, vib: 16, spread: [6, 17], breath: 0.05,
    parts: [
      { off: 0, voices: 8, level: 0.8, stem: 1, width: 0.75 },
      { off: -5, voices: 6, level: 0.5, stem: 1, width: 0.6 },
    ],
    phrases: [
      ph(4, 3.8, "u", [[0, 52], [1, 53], [2, 52], [3, 50]]),
      ph(8, 3.8, "a", [[0, 57], [1, 55], [2, 53], [3, 52]]),
      ph(12, 3.8, "blood", [[0, 52]]),
      ph(16, 7.8, "o", [[0, 52], [1, 55], [2, 57], [3, 55], [4, 53], [5, 52], [6, 52]], { amp: 1.05 }),
      ph(24, 5.8, "a", [[0, 57], [1, 59], [2, 60], [3, 59], [4, 57], [5, 56]], { amp: 1.1 }),
      ph(30, 1.9, "blood", [[0, 57]], { amp: 1.15 }),
      ph(32, 3.8, "blood", [[0, 60], [2, 59]], { amp: 1.2 }),
      ph(36, 4, "blood", [[0, 57]], { amp: 1.25, cut: true }),
      ph(44, 4, "u", [[0, 52], [2, 57]], { swell: true }),
    ],
  },
  // The cathedral's tenors: A4 up the scale to an E5 shout at the peak.
  cantors(53, [
    ph(24, 5.8, "a", [[0, 69], [1, 71], [2, 72], [3, 71], [4, 69], [5, 68]], { amp: 0.9 }),
    ph(30, 1.9, "blood", [[0, 69]]),
    ph(32, 3.8, "a", [[0, 72], [1, 74], [2, 72], [3, 74]], { amp: 1.05 }),
    ph(36, 4, "blood", [[0, 76]], { amp: 1.15, cut: true }),
  ]),
  {
    // A major at the verdict.
    seed: 54, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -24, voices: 5, level: 0.42, stem: 0, width: 0.2 },
      { off: -12, voices: 7, level: 0.85, stem: 0, width: 0.35 },
      { off: -5, voices: 6, level: 0.7, stem: 0, width: 0.5 },
      { off: 0, voices: 7, level: 0.8, stem: 1, width: 0.65 },
      { off: 4, voices: 5, level: 0.72, stem: 1, width: 0.8 },
      { off: 7, voices: 4, level: 0.62, stem: 1, width: 0.85 },
      { off: 12, voices: 4, level: 0.4, stem: 1, width: 0.95 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 57]], { amp: 1.3 }), ph(52, 8, "o", [[0, 57]], { amp: 1.15 })],
  },
]

const RITUAL_CHOIR: readonly Line[] = [
  {
    // The sub-cathedral drone: oktavists on E1 under E2 and a quiet B2, humming, never moving far.
    seed: 61, glide: 0.15, vib: 7, spread: [5, 12], breath: 0.04,
    parts: [
      { off: 0, voices: 9, level: 0.9, stem: 0, width: 0.4 },
      { off: -12, voices: 7, level: 0.6, stem: 0, width: 0.2 },
      { off: 7, voices: 5, level: 0.4, stem: 0, width: 0.55 },
    ],
    phrases: [
      ph(0, 7.7, "m", [[0, 40]], { amp: 0.85 }),
      ph(8, 7.7, "u", [[0, 40]], { amp: 0.9 }),
      ph(16, 7.8, "o", [[0, 40]]),
      ph(24, 7.8, "o", [[0, 40], [4, 41], [6, 40]], { amp: 1.05 }),
      ph(32, 8, "o", [[0, 40]], { amp: 1.1, cut: true }),
      ph(44, 4, "u", [[0, 40]], { swell: true }),
    ],
  },
  {
    // The cantor: one high voice, slow Phrygian melismas (E, F, G, F, E) floating over the slams.
    seed: 62, glide: 0.13, vib: 26, spread: [0, 3], breath: 0.07, solo: true, tract: 1.1,
    parts: [{ off: 0, voices: 1, level: 1.1, stem: 1, width: 0 }],
    phrases: [
      ph(1, 6.6, "a", [[0, 64], [1.5, 65], [2.5, 67], [3.5, 65], [5, 64]]),
      ph(8, 7.6, "o", [[0, 65], [1, 67], [2, 69], [3, 67], [4, 65], [5.5, 64]]),
      ph(16, 7.6, "a", [[0, 67], [1, 69], [2, 71], [3, 72], [4, 71], [5, 69], [6, 67]], { amp: 1.1 }),
    ],
  },
  {
    // Bars 14 to 17: the cantor climbs through the scale to the high E over the brotherhood.
    seed: 65, glide: 0.11, vib: 24, spread: [0, 3], breath: 0.06, solo: true, tract: 1.13,
    parts: [{ off: 0, voices: 1, level: 1.15, stem: 1, width: 0 }],
    phrases: [
      ph(24, 7.6, "a", [[0, 69], [1, 71], [1.5, 72], [2.5, 74], [3.5, 72], [4.5, 71], [5.5, 69], [6.5, 71]]),
      ph(32, 8, "a", [[0, 72], [1, 74], [2, 72], [3, 71], [4, 72], [5, 74], [6, 76], [7, 76]], { amp: 1.15, cut: true }),
    ],
  },
  {
    // The brotherhood: BLOOD in unison on E3 and E2.
    seed: 63, glide: 0.05, vib: 15, spread: [6, 16], breath: 0.05,
    parts: [
      { off: 0, voices: 9, level: 0.82, stem: 1, width: 0.7 },
      { off: -12, voices: 7, level: 0.6, stem: 0, width: 0.45 },
    ],
    phrases: [
      ph(12, 3.9, "blood", [[0, 52]]),
      ph(24, 5.8, "blood", [[0, 52], [3, 53], [4, 52]], { amp: 1.15 }),
      ph(30, 1.9, "blood", [[0, 50]], { amp: 1.1 }),
      ph(32, 3.8, "blood", [[0, 53], [2, 52]], { amp: 1.2 }),
      ph(36, 4, "blood", [[0, 52]], { amp: 1.3, cut: true }),
    ],
  },
  {
    // E major at the verdict.
    seed: 64, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -24, voices: 5, level: 0.45, stem: 0, width: 0.2 },
      { off: -12, voices: 7, level: 0.85, stem: 0, width: 0.35 },
      { off: -5, voices: 6, level: 0.7, stem: 0, width: 0.5 },
      { off: 0, voices: 7, level: 0.8, stem: 1, width: 0.65 },
      { off: 4, voices: 5, level: 0.7, stem: 1, width: 0.8 },
      { off: 7, voices: 4, level: 0.6, stem: 1, width: 0.85 },
      { off: 12, voices: 4, level: 0.4, stem: 1, width: 0.95 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 52]], { amp: 1.3 }), ph(52, 8, "o", [[0, 52]], { amp: 1.15 })],
  },
]

const INFINITE_CHOIR: readonly Line[] = [
  {
    // The sub oktavists: an unbroken hum on B1, B2 and a quiet F♯3, leaning on the Phrygian C.
    seed: 71, glide: 0.15, vib: 7, spread: [5, 12], breath: 0.04,
    parts: [
      { off: 0, voices: 9, level: 0.9, stem: 0, width: 0.45 },
      { off: -12, voices: 7, level: 0.62, stem: 0, width: 0.25 },
      { off: 7, voices: 5, level: 0.4, stem: 0, width: 0.6 },
    ],
    phrases: [
      ph(0, 7.7, "m", [[0, 47]], { amp: 0.85 }),
      ph(8, 7.7, "u", [[0, 47], [4, 48], [6, 47]], { amp: 0.9 }),
      ph(16, 7.8, "o", [[0, 47]]),
      ph(24, 7.8, "o", [[0, 47], [4, 48], [6, 47]], { amp: 1.05 }),
      ph(32, 8, "o", [[0, 47]], { amp: 1.1, cut: true }),
      ph(44, 4, "u", [[0, 47]], { swell: true }),
    ],
  },
  {
    // The solo cantor: slow B Phrygian melismas (F♯, G, B, A, F♯) floating in the synth ocean.
    seed: 72, glide: 0.13, vib: 26, spread: [0, 3], breath: 0.07, solo: true, tract: 1.1,
    parts: [{ off: 0, voices: 1, level: 1.1, stem: 1, width: 0 }],
    phrases: [
      ph(1, 6.6, "a", [[0, 66], [1.5, 67], [2.5, 71], [3.5, 69], [5, 66]]),
      ph(8, 7.6, "o", [[0, 67], [1, 69], [2, 71], [3, 72], [4, 71], [5.5, 66]]),
      ph(16, 7.6, "a", [[0, 71], [1, 72], [2, 74], [3, 76], [4, 74], [5, 72], [6, 71]], { amp: 1.1 }),
    ],
  },
  {
    // Bars 14 to 20: the soprano. She climbs F♯4, G4, B4, D5 to F♯5 through the overdrive, soars
    // on alone through the freeze (F♯5, G5, A5 to the high B5, 988 Hz) while every drum and synth
    // is dead, holds B5 and swells as the vacuum inhales (a C♯6 suspension falling back), then
    // crowns the B major verdict. Her vibrato (5.6 Hz) blooms 180 ms into every held pitch.
    seed: 75, glide: 0.09, vib: 30, vibHz: 5.6, vibAfter: 0.18, spread: [0, 2], breath: 0.05, solo: true, soprano: true,
    parts: [{ off: 0, voices: 1, level: 1.05, stem: 1, width: 0 }],
    phrases: [
      ph(24, 7.9, "sa", [[0, 66], [1.5, 67], [2.5, 66], [3, 67], [4, 71], [5.5, 69], [6.5, 71]]),
      ph(32, 8, "sa", [[0, 71], [1, 74], [2, 73], [2.5, 74], [4, 76], [5, 74], [5.5, 76], [6.5, 78]], { amp: 1.1 }),
      ph(40, 4, "sa", [[0, 78], [1, 79], [2, 81], [3, 83]], { amp: 1.2 }),
      ph(44, 4, "so", [[0, 83], [2, 85], [3, 83]], { amp: 1.15, grow: 1.3 }),
      ph(48, 7.5, "so", [[0, 83]], { amp: 1.25 }),
    ],
  },
  {
    // The brotherhood: BLOOD on B2 and B1 with the fifth above, answering the cantor.
    seed: 73, glide: 0.05, vib: 15, spread: [6, 16], breath: 0.05,
    parts: [
      { off: 0, voices: 9, level: 0.82, stem: 1, width: 0.75 },
      { off: -12, voices: 7, level: 0.6, stem: 0, width: 0.5 },
      { off: 7, voices: 6, level: 0.45, stem: 1, width: 0.85 },
    ],
    phrases: [
      ph(12, 3.9, "blood", [[0, 47]]),
      ph(24, 5.8, "blood", [[0, 47], [3, 48], [4, 47]], { amp: 1.15 }),
      ph(30, 1.9, "blood", [[0, 45]], { amp: 1.1 }),
      ph(32, 3.8, "blood", [[0, 48], [2, 47]], { amp: 1.2 }),
      ph(36, 4, "blood", [[0, 47]], { amp: 1.3, cut: true }),
    ],
  },
  {
    // B major at the verdict: the D♯ Picardy third over B1 to B4.
    seed: 74, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -24, voices: 5, level: 0.45, stem: 0, width: 0.2 },
      { off: -12, voices: 7, level: 0.85, stem: 0, width: 0.35 },
      { off: -5, voices: 6, level: 0.7, stem: 0, width: 0.5 },
      { off: 0, voices: 7, level: 0.8, stem: 1, width: 0.65 },
      { off: 4, voices: 5, level: 0.7, stem: 1, width: 0.8 },
      { off: 7, voices: 4, level: 0.6, stem: 1, width: 0.85 },
      { off: 12, voices: 4, level: 0.4, stem: 1, width: 0.95 },
      { off: 19, voices: 3, level: 0.26, stem: 1, width: 0.9 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 59]], { amp: 1.3 }), ph(52, 8, "o", [[0, 59]], { amp: 1.15 })],
  },
]

/* ------------------------------------------------------------------ the songs */

// 04 ACID MONASTERY: the 303 riffs (F# Phrygian: F# G A B C# D E).
const ACID_A = tb([42, 42, 54, 42, 0, 42, 45, 42, 43, 42, 54, 0, 42, 49, 47, 45], "xxXs.xxsXxX.xxss")
const ACID_B = tb([42, 0, 42, 54, 42, 0, 43, 42, 42, 45, 0, 42, 54, 52, 49, 43], "x.xXs.xsxx.xXsss")
const ACID_TURN = tb([42, 42, 54, 42, 43, 43, 55, 43, 45, 45, 57, 45, 49, 52, 54, 55], "xxXsxxXsxxXsxsss")
const ACID_D1 = tb([42, 54, 42, 43, 42, 54, 49, 42, 42, 54, 42, 45, 42, 57, 54, 49], "XxsxXxssXxsxXXss")
const ACID_D2 = tb([42, 54, 42, 43, 42, 54, 49, 42, 45, 57, 45, 47, 49, 61, 57, 54], "XxsxXxssXxsxXXss")
const ACID_C1 = tb([42, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 43, 0, 42, 0], "X=======x===x=s=")
const ACID_C2 = tb([42, 0, 0, 0, 0, 0, 45, 0, 43, 0, 0, 0, 54, 0, 49, 0], "X=====s=x===X=s=")
const ACID_R = tb([42, 0, 54, 0, 42, 0, 43, 0, 42, 0, 54, 0, 49, 0, 45, 0], "X=x=s=x=X=x=x=s=")
const ACID_A1 = tb([42, 54, 42, 54, 43, 55, 43, 55, 45, 57, 45, 57, 49, 61, 49, 61], "XxXxXxXxXxXxXxXx")
const ACID_A2 = tb([42, 54, 43, 55, 45, 57, 47, 59, 49, 61, 50, 62, 52, 64, 54, 66], "XXXXXXXXXXXXXXXX")
/** The techno offbeat sub: an eighth on every "and". */
const OFFBEAT: BassNote[] = [[2, 30, 2, 0.8], [6, 30, 2, 0.8], [10, 30, 2, 0.8], [14, 30, 2, 0.8]]
/** Double time: the sub on every odd sixteenth, between the eighth-note kicks. */
const ODD16 = (alt: number): BassNote[] => Array.from({ length: 8 }, (_, k): BassNote => [k * 2 + 1, k === 7 ? alt : 30, 1, 0.72])

const ACID_MONASTERY: Song = {
  meta: {
    id: "acid-monastery",
    fxStyle: "iron-abbey",
    name: "ACID MONASTERY",
    bpm: 138,
    key: "F♯ Phrygian",
    tagline: "A TB-303 warehouse rave in a cloister at 4 a.m.",
    grooveSummary:
      "The 303 walks its own riff in on eighths, filter opening toward bar 0, then a 909 kick pumps the offbeat sub while the acid line squelches, slides and accents in 16ths with crisp open hats and a sharp 909 clap, its filter opening wider every bar. Bar 4 detonates into 2x: eighth-note kicks, 16th hats and the 303 overdriven into a scream. Bar 8 drops to 1/2x with long sliding squelches under the monks. Bars 14 to 17 overdrive the acid all the way open into dead silence.",
    choirName: "Monastic Unison Octave Choir",
    choirSummary:
      "Twenty-eight monks in roaring unison octaves and a fifth (F♯1, F♯2, C♯3) chant BLOO-OOD and the Phrygian neume F♯, G, F♯, E, F♯ over the squelching half-time acid, while seven high brothers climb from F♯4 to C♯5 through the overdrive and an F♯ major chord closes it.",
    pageFxSummary:
      "Gunmetal scanlines strobe with the 909 kick, the 2x shift flashes acid-rust, the monks drop the page to candlelit stone, then the overdrive shakes the whole nave red.",
    verdictTitle: "ACID BAPTISM",
    verdictSub: "ZERO UNSAFE · COMPILED",
    grooveLabels: ["909 KICK", "SUB", "909 CLAP", "909 HATS", "TB-303", "ANVIL"],
    choirLabels: ["F♯ OCTAVES", "C♯ FIFTH", "NAVE", "909 KICK", "SUB", "BELL"],
  },
  kick: { f0: 215, f1: 47, sweep: 0.022, tau: 0.15, click: 0.55, drive: 1.6 },
  bass: { saw: 0, drive: 2.6, decay: 0.8, harmHz: 480, reese: 1 },
  tb: { wave: "sawtooth", cut: 150, env: 2.6, q: 13, level: 1.6, echo: 0.24 },
  snare: "clap909",
  rim: "metal",
  lead: "acid",
  motif: [42, 42, 54, 43, 42, 49, 45, 43],
  motifFx: "xxXsxxxs",
  fill: "roll",
  tomHz: 240,
  hatTau: [0.022, 0.16],
  clangHz: 370,
  bellHz: 185,
  root: 30,
  chord: [42, 49, 54, 58, 61],
  choirGear: "1/2x",
  rainGear: "1/2x",
  sections: {
    lead: { lead: ["x.x.x.x.x.x.x.x."], bass: [[[0, 30, 3, 0.36]], [[0, 30, 3, 0.42]], [[0, 30, 3, 0.48], [8, 30, 3, 0.4]]] },
    lock: {
      kick: ["X...X...X...X...", "X...X...X...X...", "X...X...X...X...", "X...X...X...X.o."],
      snare: ["....X.......X..."],
      hat: ["-o.o-o.o-o.o-o.o"],
      ohat: ["..x...x...x...x."],
      rim: ["...-.......-....", ".......-...-..-."],
      clang: ["................", "..............o."],
      tb: [ACID_A, ACID_B, ACID_A, ACID_TURN],
      tbOpen: 0.22,
      tbDrive: 1.2,
      bass: [OFFBEAT, OFFBEAT, OFFBEAT, [[2, 30, 2, 0.8], [6, 30, 2, 0.8], [10, 31, 2, 0.8], [14, 30, 2, 0.8]]],
    },
    dbl: {
      kick: ["X.x.X.x.X.x.X.x."],
      snare: ["..X...X...X...X."],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..x...x...x...x."],
      rim: [".-...-.-.-...-.-"],
      clang: ["..o...o...o...o.", "..o...o...o.o.o."],
      tb: [ACID_D1, ACID_D2],
      tbOpen: 0.62,
      tbDrive: 2.8,
      bass: [ODD16(30), ODD16(31)],
    },
    choir: {
      kick: ["X..............."],
      snare: ["........X......."],
      ohat: ["............-..."],
      tb: [ACID_C1, ACID_C2],
      tbOpen: 0.34,
      tbDrive: 2.1,
      bass: [[[0, 30, 16, 0.9]], [[0, 30, 16, 0.85]], [[0, 31, 8, 0.85], [8, 30, 8, 0.8]], [[0, 30, 12, 0.85], [12, 28, 4, 0.7]]],
      snareTone: "cavern",
    },
    rain: {
      kick: ["X.....x...x.....", "X.....x...X..o.."],
      snare: ["........X......."],
      taiko: ["x..-..-...-.-.x.", "x..-..-...-.-xx-"],
      hat: ["-.o.-.o.-.o.-.o."],
      tb: [ACID_R],
      tbOpen: 0.45,
      tbDrive: 2.2,
      bass: [[[0, 30, 4], [6, 30, 2], [8, 30, 4], [14, 31, 2]]],
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.x.X.x.X.x.X.x.", "X.x.X.x.X.x.X.xx"],
      snare: ["....X.......X...", "....X.......X.rr"],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..x...x...x...x."],
      rim: [".-x-.-x-.-x-.-x-"],
      taiko: ["x.......x.......", "x.......x...x.x."],
      tb: [ACID_D1, ACID_D2],
      tbOpen: 0.8,
      tbDrive: 3.8,
      bass: [ODD16(30), ODD16(31)],
    },
    apoc: {
      kick: ["X.xxX.xxX.xxX.xx", "XxxxXxxxXxxxXrrr"],
      snare: ["....X.......X.X.", "................"],
      hat: ["xxxxxxxxxxxxxxxx"],
      ohat: ["..x...x...x...x."],
      rim: ["-x-x-x-x-x-x-x-x"],
      clang: ["..o...o...o...o.", "o.o.o.o.o.o.o.o."],
      taiko: ["X...X...X...X...", "X...X...X...XxXx"],
      tb: [ACID_A1, ACID_A2],
      tbOpen: 0.95,
      tbDrive: 4.6,
      bass: [
        seq16([30, 42, 30, 42, 31, 43, 31, 43, 30, 42, 30, 42, 33, 45, 33, 45], "XxXxXxXxXxXxXxXx"),
        seq16([30, 42, 31, 43, 33, 45, 35, 47, 37, 49, 38, 50, 40, 52, 42, 54], "XxXxXxXxXxXxXXXX"),
      ],
      grit: 0.3,
    },
  },
  choir: ACID_CHOIR,
}

// 05 PHANTOM SYNTH: Am - F - Dm - E7, the Phrygian turn to B flat in the storm.
const AM = [45, 52, 57, 60, 64]
const FM = [41, 48, 53, 57, 60]
const DM = [38, 50, 53, 57, 62]
const E7 = [40, 52, 56, 59, 62]
const A5 = [45, 52, 57, 64]
const BB5 = [46, 53, 58, 65]
const ARP_AM = arp16([69, 72, 76, 81])
const ARP_F = arp16([65, 69, 72, 77])
const ARP_DM = arp16([62, 65, 69, 74])
const ARP_E7 = arp16([64, 68, 71, 74])
const ARP_BB = arp16([70, 74, 77, 82])
const ARP_A_HI = arp16([81, 84, 88, 93])
const ARP_BB_HI = arp16([82, 86, 89, 94])

const PHANTOM_SYNTH: Song = {
  meta: {
    id: "phantom-synth",
    fxStyle: "dies-irae",
    name: "PHANTOM SYNTH",
    bpm: 124,
    key: "A minor",
    tagline: "A dark-80s synthwave mass: Prophet brass, Moog bass and gated thunder.",
    grooveSummary:
      "A Prophet-brass stab walks the riff in on eighths, then a LinnDrum kick drives a relentless 16th-note octave Moog bass (A1, A2, A1, A2) under huge detuned supersaw chords (Am, F, Dm, E7) sidechained hard enough to breathe on every kick, with a massive gated-reverb snare. Descending electronic toms tumble into bar 4, where 2x unleashes double-time gated snares, power-chord stabs and a shredding high arpeggio. Bar 8 drops to 1/4x with brass swells under the chorus. Bars 14 to 17 turn Phrygian (A5 to B♭5) and scream into silence.",
    choirName: "Gothic Cathedral Baritone Chorus",
    choirSummary:
      "Two baritone sections weave solemn A Aeolian plainchant (A, C, B, A, G, A) against each other in organum, with oktavists underneath, over swelling sidechained synth brass. Seven tenors climb to an E5 shout at the peak, and the verdict blooms into A major.",
    pageFxSummary:
      "An ash-grey vignette breathes with the pumping pads, the gated snares flash the grid at 2x, the 1/4x brass swells crack the page like a bell, and the verdict stamps in liturgical red.",
    verdictTitle: "PHANTOM VERDICT",
    verdictSub: "ALL SYSTEMS CONFIRMED",
    grooveLabels: ["LINN KICK", "MOOG BASS", "GATED SNARE", "HATS", "SUPERSAW", "TOMS"],
    choirLabels: ["BARITONES", "HIGH CHORUS", "NAVE", "KICK", "MOOG", "BELL"],
  },
  kick: { f0: 165, f1: 52, sweep: 0.03, tau: 0.1, click: 0.38, drive: 1.5 },
  bass: { saw: 0.85, drive: 2, decay: 0.35, harmHz: 600, reese: 1.8, detune: [-6, 6] },
  snare: "gated",
  rollSnare: "amen",
  rim: "wood",
  lead: "brass",
  motif: [57, 57, 64, 57, 65, 64, 62, 59],
  fill: "toms",
  tomHz: 262,
  hatTau: [0.025, 0.13],
  clangHz: 440,
  bellHz: 110,
  root: 33,
  chord: [45, 52, 57, 61, 64],
  choirGear: "1/4x",
  rainGear: "1/2x",
  sections: {
    lead: { lead: ["x.x.x.x.x.x.x.x."], bass: [[[0, 33, 3, 0.36]], [[0, 33, 3, 0.42]], [[0, 33, 3, 0.48], [8, 33, 3, 0.4]]] },
    lock: {
      kick: ["X...X...X...X...", "X...X...X...X...", "X...X...X...X...", "X...X...X..."],
      snare: ["....X.......X...", "....X.......X...", "....X.......X...", "....X..........."],
      hat: ["o.x.o.x.o.x.o.x.", "o.x.o.x.o.x.o.xx"],
      ohat: ["..............x."],
      pad: ["X..............."],
      chords: [AM, FM, DM, E7],
      lead: ["x.....x.....x...", "x.....x...x.x..."],
      bass: [roll16(33), roll16(29), roll16(26), roll16(28)],
      grit: 0.55,
    },
    dbl: {
      kick: ["X.x.X.x.X.x.X.x."],
      snare: ["..X...X...X...X."],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["......x.......x."],
      pad: ["X..x..x...X..x.."],
      chords: [AM, FM, DM, E7],
      arp: [ARP_AM, ARP_F, ARP_DM, ARP_E7],
      arpOpen: 0.7,
      bass: [roll16(33), roll16(29), roll16(26), roll16(28)],
      grit: 0.85,
    },
    choir: {
      kick: ["X..............."],
      snare: ["................", "........X......."],
      hat: ["-...-...-...-..."],
      pad: ["X..............."],
      chords: [AM, AM, FM, E7],
      bass: [[[0, 33, 16, 0.9]], [[0, 33, 16, 0.85]], [[0, 29, 16, 0.85]], [[0, 28, 12, 0.85], [12, 28, 4, 0.7, 40]]],
      grit: 0.3,
      snareTone: "cavern",
    },
    rain: {
      kick: ["X.......X.......", "X.......X.....x."],
      snare: ["........X......."],
      taiko: ["x.....x...x.....", "x.....x...x.x.xx"],
      hat: ["x.x.x.x.x.x.x.x."],
      pad: ["X.......X......."],
      chords: [AM, [46, 53, 58, 62, 65]],
      bass: [
        [[0, 33, 2], [2, 45, 2], [4, 33, 2], [6, 45, 2], [8, 33, 2], [10, 45, 2], [12, 33, 2], [14, 45, 2]],
        [[0, 34, 2], [2, 46, 2], [4, 34, 2], [6, 46, 2], [8, 34, 2], [10, 46, 2], [12, 28, 2], [14, 40, 2]],
      ],
      grit: 0.6,
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.x.X.x.X.x.X.x.", "X.x.X.x.X.x.X.xx"],
      snare: ["..X...X...X...X.", "..X...X...X.X.X."],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..x...x...x...x."],
      pad: ["X..X..X.X..X..X."],
      chords: [A5, BB5],
      arp: [ARP_AM, ARP_BB],
      arpOpen: 0.85,
      taiko: ["x.......x.......", "x.......x...x.x."],
      bass: [roll16(33), roll16(34)],
      grit: 1,
    },
    apoc: {
      kick: ["X.xxX.xxX.xxX.xx", "XxxxXxxxXxxxXrrr"],
      snare: ["..X...X...X...X.", "................"],
      hat: ["xxxxxxxxxxxxxxxx"],
      ohat: ["..x...x...x...x."],
      pad: ["X.X.X.X.X.X.X.X."],
      chords: [A5, BB5],
      arp: [ARP_A_HI, ARP_BB_HI],
      arpOpen: 1,
      taiko: ["X...X...X...X...", "X...X...X...XxXx"],
      bass: [
        seq16([33, 45, 33, 45, 34, 46, 34, 46, 33, 45, 33, 45, 36, 48, 36, 48], "XxXxXxXxXxXxXxXx"),
        seq16([33, 45, 34, 46, 36, 48, 38, 50, 40, 52, 41, 53, 43, 55, 44, 56], "XxXxXxXxXxXxXXXX"),
      ],
      grit: 1.15,
    },
  },
  choir: PHANTOM_CHOIR,
}

// 06 SUB RITUAL: E Phrygian (E F G A B C D), the neuro Reese on E1.
const SUB_RITUAL: Song = {
  meta: {
    id: "sub-ritual",
    fxStyle: "catacomb",
    name: "SUB RITUAL",
    bpm: 140,
    key: "E Phrygian",
    tagline: "A dark neurofunk drum & bass rite under the crypt.",
    grooveSummary:
      "A low neuro growl walks the riff in on eighths, then a snapping two-step break locks in, the kick on 1 and the and of 3 and a crisp snare on 2 and 4, shuffled with 16th ghost snares and 32nd flams, over a filthy three-saw Reese whose formants twist and growl on the beat. Bar 4 detonates into 2x: a blistering jungle break and rapid modulated Reese stabs. Bar 8 drops to 1/2x with tectonic sub slams. Bars 14 to 17 bring the jungle back under the brotherhood, then a machine-gun overdrive into silence.",
    choirName: "Sub-Cathedral Oktavist Drone and High Cantor",
    choirSummary:
      "Twenty-four monks hum an unbroken drone on E1, E2 and B2 beneath one haunting high cantor gliding through slow Phrygian melismas (E, F, G, F, E); the brotherhood answers in unison on BLOOD while the cantor climbs to the high E, and an E major chord closes it.",
    pageFxSummary:
      "Sub-bass pressure bends the page, the jungle break flickers the code panes at 2x, the slams dim it to a single candle for the cantor, then the brotherhood floods it red.",
    verdictTitle: "BLOOD RITE",
    verdictSub: "SAFE TO THE METAL",
    grooveLabels: ["KICK", "NEURO REESE", "BREAKS", "SHAKERS", "GROWL", "CLANG"],
    choirLabels: ["OKTAVISTS", "CANTOR", "NAVE", "SLAM", "SUB", "BELL"],
  },
  kick: { f0: 192, f1: 50, sweep: 0.024, tau: 0.09, click: 0.6, drive: 1.8 },
  bass: { saw: 1, drive: 2.3, decay: 1.6, harmHz: 360, reese: 3.4, detune: [-19, 3, 22], neuro: true },
  snare: "amen",
  rim: "wood",
  lead: "growl",
  motif: [52, 53, 52, 47, 52, 55, 53, 52],
  fill: "roll",
  tomHz: 220,
  hatTau: [0.018, 0.1],
  clangHz: 330,
  bellHz: 164.81,
  root: 28,
  chord: [40, 47, 52, 56, 59],
  choirGear: "1/2x",
  rainGear: "1/2x",
  sections: {
    lead: { lead: ["x.x.x.x.x.x.x.x."], bass: [[[0, 28, 3, 0.36]], [[0, 28, 3, 0.42]], [[0, 28, 3, 0.48], [8, 28, 3, 0.4]]] },
    lock: {
      kick: ["X.........X.....", "X.........X..X.."],
      snare: ["....X..-.-..X..-", "....X.-..-..X.r-"],
      hat: ["x.x.x.x.x.x.x.x."],
      shaker: ["..-...-...-...-."],
      rim: ["..-.....-.....-.", "......-......-.."],
      clang: ["................", "..............o."],
      lead: ["x...........o...", "x.....o........."],
      bass: [
        [[0, 28, 6], [6, 28, 4], [10, 31, 6]],
        [[0, 28, 6], [6, 29, 4], [10, 26, 3, 0.85, 28], [13, 28, 3]],
      ],
      grit: 0.65,
      wobble: 2,
    },
    dbl: {
      kick: ["X.X.......XX....", "X.X.......X..X.."],
      snare: ["-.-.X.-X-X-.X-rX", "-.-.X.-X-X-.X.rr"],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["......x.......x."],
      shaker: ["o-o-o-o-o-o-o-o-"],
      bass: [
        [[0, 28, 2], [3, 28, 1], [4, 40, 2], [7, 28, 1], [8, 29, 2], [10, 28, 1], [11, 40, 2], [14, 31, 2]],
        [[0, 28, 2], [3, 28, 1], [4, 40, 2], [7, 28, 1], [8, 26, 2], [10, 38, 1], [11, 31, 2], [14, 29, 2]],
      ],
      grit: 0.95,
      wobble: 1,
    },
    choir: {
      kick: ["X..............."],
      taiko: ["........x.......", "........x.....-."],
      snare: ["........X......."],
      hat: ["-...-...-...-..."],
      bass: [[[0, 28, 16, 0.9]], [[0, 28, 8, 0.86], [8, 29, 8, 0.82]], [[0, 28, 16, 0.9]], [[0, 29, 8, 0.82], [8, 28, 8, 0.86]]],
      grit: 0.3,
      wobble: 4,
      snareTone: "cavern",
    },
    rain: {
      kick: ["X.........X.....", "X.........X...x."],
      snare: ["........X......."],
      taiko: ["x.......x..-.-..", "x.......x..-.xxx"],
      hat: ["..-...-...-...-."],
      shaker: ["-.-.-.-.-.-.-.-."],
      bass: [[[0, 28, 4], [4, 28, 4], [8, 29, 4], [12, 31, 4]], [[0, 28, 4], [4, 40, 4], [8, 29, 4], [12, 26, 4, 0.9, 28]]],
      grit: 0.8,
      wobble: 2,
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.X.......XX....", "X.X.......X..Xx."],
      snare: ["-.-.X.-X-X-.X-rX", "-.-.X.-X-X-.X.rr"],
      hat: ["xoxoxoxoxoxoxoxo"],
      shaker: ["o-o-o-o-o-o-o-o-"],
      taiko: ["X.......X.......", "X.......X...x.x."],
      bass: [
        [[0, 28, 2], [3, 28, 1], [4, 40, 2], [7, 28, 1], [8, 29, 2], [10, 28, 1], [11, 40, 2], [14, 31, 2]],
        [[0, 28, 2], [3, 28, 1], [4, 40, 2], [7, 28, 1], [8, 31, 2], [10, 29, 1], [11, 41, 2], [14, 28, 2, 0.95, 40]],
      ],
      grit: 1,
      wobble: 1,
    },
    apoc: {
      kick: ["X.xxX.xxX.xxX.xx", "XxxxXxxxXxxxXrrr"],
      snare: ["-.-.X.-X-X-rX-rX", "................"],
      hat: ["xxxxxxxxxxxxxxxx"],
      rim: ["-x-x-x-x-x-x-x-x"],
      shaker: ["oooooooooooooooo"],
      taiko: ["X...X...X...X...", "X.X.X.X.X.X.XxXx"],
      bass: [[[0, 28, 4], [4, 40, 4], [8, 29, 4], [12, 41, 4]], [[0, 31, 4], [4, 43, 4], [8, 33, 4], [12, 28, 4, 1, 40]]],
      grit: 1.2,
      wobble: 0.5,
    },
  },
  choir: RITUAL_CHOIR,
}

// 07 INFINITE BLOOD: B minor with the Phrygian C (B C♯/C D E F♯ G A), the sub on B1 (61.7 Hz).
const IB_BM = [47, 54, 59, 62, 66]
/** C major 7, the Phrygian II: C3 G3 B3 E4 G4. */
const IB_C = [48, 55, 59, 64, 67]
const IB_A = [45, 52, 57, 61, 64]
/** B minor with the dark G over it: B2 D3 F♯3 G3 B3, the pad colour of "Infinite Lives". */
const IB_BG = [47, 50, 54, 55, 59]
const ARP_IB_BM = arp16([59, 62, 66, 67])
const ARP_IB_C = arp16([60, 64, 67, 71])
const ARP_IB_A = arp16([57, 61, 64, 69])
const ARP_IB_BG = arp16([59, 62, 66, 71])
const ARP_IB_BM_HI = arp16([71, 74, 78, 79])
const ARP_IB_C_HI = arp16([72, 76, 79, 83])
/** An arpeggio on the eighths only (rests between). */
const eighths = (row: readonly number[]): number[] => row.map((m, i) => (i % 2 ? 0 : m))
/** The warm sub's syncopated push: the downbeat, the "a" of 1, the "and" of 2, beat 3's "e", the last "and". */
const ibPush = (root: number): BassNote[] => [[0, root, 3, 0.92], [3, root, 2, 0.6], [6, root, 3, 0.78], [10, root, 3, 0.85], [14, root, 2, 0.62]]
/** The double-time pulse: B1, C2, D2, B1, A1 on the eighths, each ducked by its kick. */
const IB_PULSE: BassNote[] = [35, 35, 36, 36, 38, 38, 35, 33].map((m, k): BassNote => [k * 2, m, 1.7, k % 2 ? 0.7 : 0.88])
/*
 * The percussive lead, after bars 144-148 s of "Infinite Lives": spacious, not busy. Punchy
 * mid-low stabs (D3, E♭3, B3) answered by long glowing high notes held 3 to 5 sixteenths, each
 * sliding in from a semitone above (E♭5 into D5, C5 into B4, B♭4 into A4) and singing with a
 * slow vibrato: D5 to B4 over B minor, B4 over C, the chromatic B4, B♭4, A4 descent into the slam.
 * [sixteenth, midi, velocity, held sixteenths, slide in from].
 */
const IB_LEAD_BM: readonly HookStep[] = [[0, 74, 1, 5, 75], [6, 50, 0.8], [9, 59, 0.7], [11, 71, 0.85, 4]]
const IB_LEAD_C: readonly HookStep[] = [[1, 59, 0.75], [3, 50, 0.8], [6, 71, 0.9, 5, 72], [12, 50, 0.7], [14, 51, 0.6]]
const IB_LEAD_BM2: readonly HookStep[] = [[0, 74, 1, 3, 75], [3, 71, 0.85, 3], [6, 50, 0.8], [9, 59, 0.7], [11, 70, 0.85, 4]]
/** Over A, B♭4 resolving down to A4, then two stabs (bar 7 falls silent from beat 4). */
const IB_LEAD_A: readonly HookStep[] = [[0, 69, 0.95, 5, 70], [6, 59, 0.7], [9, 50, 0.65]]
/** The fury: the same answer, with an extra stab and the high notes stepping D5, B4. */
const IB_FURY_BM: readonly HookStep[] = [[0, 74, 1, 5, 75], [6, 50, 0.85], [7, 62, 0.55], [9, 59, 0.75], [11, 74, 0.8, 2], [13, 71, 0.85, 3]]
const IB_FURY_C: readonly HookStep[] = [[0, 71, 0.95, 4, 72], [5, 50, 0.8], [7, 59, 0.7], [10, 69, 0.85, 4, 70], [14, 51, 0.6]]
/** Over B minor with the dark G: B♭4 rising back to B4 into the freeze. */
const IB_FURY_BG: readonly HookStep[] = [[0, 74, 1, 3, 75], [3, 71, 0.9, 3], [6, 50, 0.85], [9, 59, 0.8], [11, 71, 0.9, 5, 70]]
/** The breathing gap at the end of bar 9: a quiet D5 into B4 answering the cantor into the echo. */
const IB_LEAD_ANSWER: readonly HookStep[] = [[12, 74, 0.45, 2, 75], [14, 71, 0.45, 4]]

const INFINITE_BLOOD: Song = {
  meta: {
    id: "infinite-blood",
    fxStyle: "dies-irae",
    name: "INFINITE BLOOD",
    bpm: 104,
    key: "B Phrygian",
    tagline: "A hypnotic dark midtempo electro mass in the style of Infinite Lives: warm, wide and easy on the ears.",
    grooveSummary:
      "It opens on the site's own dark tab click, a muted B1 thump that stays deep for a whole bar, then slowly wakes into ultra-wide analog pads, a warm sub gliding B1 to C2 and a soft chime walking B, D, F♯, G, then a sixteenth of dead air. Bar 0 drops the floor out: a sub boom and a taiko under a round electro kick on every beat, a heavy warm sub pushing syncopated under B minor, C major 7, A and B minor with the dark G, a creamy snare and clap on 2 and 4 and silky 16th hats, while the lead-in's motif plays straight on, its chime turning into a warm resonant pulse that opens wider every bar. Bar 4 surges to 2x over an eighth-note B1, C2, D2, B1, A1 pulse and the shimmering arpeggio, and the pulse opens into the percussive synth lead of Infinite Lives: punchy D3 and B3 stabs answered by long glowing high notes sliding E♭5 into D5, down to B4, B♭4 and A4. Bar 8 drops to 1/2x under the choir. Bars 14 to 17 open the pads into a warm supersaw climax with the lead back wider and brighter, with no ice-pick anywhere.",
    choirName: "Sub Oktavist & Solo Cantor",
    choirSummary:
      "Twenty-one oktavists hum a drone on B1, B2 and F♯3 inside the wide synth ocean while one solo cantor floats slow B Phrygian melismas (F♯, G, B, A, F♯) over the half-time kicks. The brotherhood answers BLOOD while a soprano climbs F♯4, G4, B4, D5 to F♯5; when the freeze cuts everything dead she soars on alone through the frozen nave to the high B5, holds it as the vacuum inhales, and crowns the B major chord as the glass shatters.",
    pageFxSummary:
      "An ash-grey vignette breathes with the wide pads, the 2x surge pulses the grid, the half-time choir dims the page to a nave, then the warm climax floods it red.",
    verdictTitle: "INFINITE VERDICT",
    verdictSub: "ZERO UNSAFE · ZERO FATIGUE",
    grooveLabels: ["ELECTRO KICK", "ANALOG SUB", "SNARE + CLAP", "SILK HATS", "ANALOG PADS", "CHIME ARP"],
    choirLabels: ["OKTAVISTS", "CANTOR", "NAVE", "ELECTRO KICK", "SUB", "CHIME"],
  },
  kick: { f0: 170, f1: 47, sweep: 0.028, tau: 0.13, click: 0.25, drive: 1.3 },
  // A warm, heavy sub: the bass voice +5.7 dB over the first cut with more of its saturated 2nd
  // harmonic, about +3.5 dB of sub against the rest of the mix once the glue compressor has it.
  bass: { saw: 0, drive: 1.8, decay: 0.9, harmHz: 240, reese: 1, level: 1.15 },
  snare: "clap909",
  rollSnare: "amen",
  rim: "wood",
  lead: "chime",
  motif: [59, 62, 66, 67, 66, 62, 59, 54],
  fill: "roll",
  tomHz: 196,
  hatTau: [0.02, 0.12],
  clangHz: 370,
  bellHz: 246.94,
  root: 35,
  chord: [47, 54, 59, 63, 66],
  choirGear: "1/2x",
  rainGear: "1/2x",
  studio: { kickHz: 46.25, snareHz: 185, anvilHz: 370, taikoHz: 61.74 },
  silky: true,
  padVoice: "analog",
  arpVoice: "pluck",
  vacuum14: true,
  leadMorph: true,
  freezeSolo: true,
  shatter: true,
  sections: {
    lead: {
      lead: ["x.x.x.x.x.x.x.x."],
      // Nothing but the click for all of bar -3 (eighths 0-7), then the pads and sub bloom out of it.
      pad: ["................", "X...............", "X..............."],
      chords: [IB_BM, IB_C, IB_BG],
      width: 1,
      bass: [[], [[0, 35, 15, 0.065, 36]], [[0, 36, 8, 0.085, 35], [8, 35, 7, 0.095]]],
    },
    lock: {
      kick: ["X...X...X...X...", "X...X...X...X...", "X...X...X...X...", "X...X...X...X.o."],
      snare: ["....X.......X..."],
      hat: ["o-x-o-x-o-x-o-x-", "o-x-o-x-o-x-o-xo"],
      ohat: ["..............o."],
      // The lead-in motif plays straight on, eighth by eighth, opening into the lead (`morphCarry`).
      lead: ["x.x.x.x.x.x.x.x."],
      pad: ["X..............."],
      chords: [IB_BM, IB_C, IB_A, IB_BG],
      width: 0.4,
      bass: [ibPush(35), ibPush(36), ibPush(33), ibPush(35)],
    },
    dbl: {
      kick: ["X.o.X.o.X.o.X.o."],
      snare: ["....X.......X...", "....X.......X..-"],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..o...o...o...o."],
      rim: ["......-.......-."],
      pad: ["X.......X......."],
      chords: [IB_BM, IB_C, IB_BM, IB_A],
      width: 0.6,
      arp: [ARP_IB_BM, ARP_IB_C, ARP_IB_BM, ARP_IB_A],
      arpOpen: 0.5,
      bass: [IB_PULSE],
      hook: [IB_LEAD_BM, IB_LEAD_C, IB_LEAD_BM2, IB_LEAD_A],
      hookBright: 0.3,
      hookEcho: 0.4,
    },
    choir: {
      kick: ["X.........X.....", "X.........X...o."],
      snare: ["........X......."],
      hat: ["-...-...-...-..."],
      pad: ["X..............."],
      chords: [IB_BM, IB_C, IB_BM, IB_BG],
      width: 1,
      bass: [[[0, 35, 16, 0.9]], [[0, 36, 16, 0.85]], [[0, 35, 16, 0.9]], [[0, 35, 12, 0.85], [12, 33, 4, 0.7]]],
      snareTone: "cavern",
      hook: [[], IB_LEAD_ANSWER, [], []],
      hookEcho: 0.7,
    },
    rain: {
      kick: ["X.......X.......", "X.......X.....o."],
      snare: ["........X......."],
      taiko: ["x.....-...x.....", "x.....-...x.-.x-"],
      hat: ["-.o.-.o.-.o.-.o."],
      pad: ["X.......X......."],
      chords: [IB_BM, IB_C],
      width: 1,
      padBright: 0.4,
      arp: [eighths(ARP_IB_BM), eighths(ARP_IB_C)],
      arpOpen: 0.45,
      bass: [[[0, 35, 8], [8, 35, 8]], [[0, 36, 8], [8, 36, 6], [14, 35, 2]]],
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.o.X.o.X.o.X.o.", "X.o.X.o.X.o.X.oo"],
      snare: ["....X.......X...", "....X.......X.rr"],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..o...o...o...o."],
      pad: ["X.......X......."],
      chords: [IB_BM, IB_C],
      width: 1,
      padBright: 0.8,
      arp: [ARP_IB_BM_HI, ARP_IB_C_HI],
      arpOpen: 0.6,
      bass: [IB_PULSE],
      hook: [IB_FURY_BM, IB_FURY_C],
      hookBright: 0.7,
      hookEcho: 0.38,
    },
    apoc: {
      kick: ["X.o.X.o.X.o.X.o.", "X.o.X.o.X.ooXrrr"],
      snare: ["....X.......X...", "....X...X...X.X."],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..o...o...o...o."],
      taiko: ["x.......x.......", "x.......x...x.x."],
      pad: ["X...X...X...X..."],
      chords: [IB_BM, IB_BG],
      width: 1,
      padBright: 1,
      arp: [ARP_IB_BM_HI, ARP_IB_C_HI],
      arpOpen: 0.7,
      bass: [IB_PULSE],
      hook: [IB_FURY_BM, IB_FURY_BG],
      hookBright: 0.85,
      hookEcho: 0.4,
    },
  },
  choir: INFINITE_CHOIR,
}

const SONGS: Record<ExtraVariationId, Song> = {
  "acid-monastery": ACID_MONASTERY,
  "phantom-synth": PHANTOM_SYNTH,
  "sub-ritual": SUB_RITUAL,
  "infinite-blood": INFINITE_BLOOD,
}

export const EXTRA_VARIATIONS: readonly ExtraVariationMeta[] = [ACID_MONASTERY.meta, PHANTOM_SYNTH.meta, SUB_RITUAL.meta, INFINITE_BLOOD.meta]

export function getExtraVariationMeta(id: ExtraVariationId): ExtraVariationMeta {
  return SONGS[id].meta
}

/* ================================================================== the choir render */

/**
 * The choir renders at 16 kHz: its spectrum is shelved away above 2.6 kHz (velvet, not buzz),
 * so an 8 kHz Nyquist loses nothing and the render costs a third less. 22.05 kHz is the
 * fallback for engines that refuse low offline rates.
 */
const CHOIR_SR = 16000
const CHOIR_SR_FALLBACK = 22050
/** Pitch-curve resolution: fine enough for 5 Hz vibrato and 15 ms portamento. */
const CURVE_HZ = 200

interface VowelShape { f: readonly [number, number, number]; tilt: number }
/** Dark bass/baritone formants (Hz at tract scale 1) and the tilt low-pass under each. */
const VOWELS: Record<"u" | "o" | "a" | "m" | "b" | "l" | "aw" | "ah" | "d" | "sa" | "so", VowelShape> = {
  u: { f: [300, 700, 2400], tilt: 700 },
  o: { f: [440, 820, 2450], tilt: 800 },
  a: { f: [620, 1080, 2550], tilt: 980 },
  m: { f: [260, 900, 2200], tilt: 420 },
  b: { f: [300, 900, 2300], tilt: 230 },
  /** A dark, velvet /l/: low second formant, the tongue back. */
  l: { f: [340, 760, 2500], tilt: 520 },
  /** The cavernous /ɔː/ of BLOOD. */
  aw: { f: [460, 760, 2400], tilt: 760 },
  /** The /ɑː/ it opens into at the peak of a long BLOOD. */
  ah: { f: [580, 960, 2450], tilt: 920 },
  d: { f: [300, 1600, 2600], tilt: 760 },
  /** The soprano's open operatic /a/ (F1 rides her fundamental from about F♯5 up, see `Line.soprano`). */
  sa: { f: [850, 1650, 2950], tilt: 1300 },
  /** Her luminous /o/. */
  so: { f: [780, 1150, 2900], tilt: 1200 },
}

let glottalCoef: [Float32Array<ArrayBuffer>, Float32Array<ArrayBuffer>] | null = null

/** The differentiated Rosenberg-B glottal pulse as 40 harmonics, gently tilted past the 20th. */
function glottal(): [Float32Array<ArrayBuffer>, Float32Array<ArrayBuffer>] {
  if (glottalCoef) return glottalCoef
  const N = 2048, Tp = 0.4, Tn = 0.16, H = 40
  const d = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    const t = i / N
    if (t <= Tp) { const x = t / Tp; d[i] = (6 * x - 6 * x * x) / Tp }
    else if (t <= Tp + Tn) d[i] = (-2 * (t - Tp)) / (Tn * Tn)
  }
  const real = new Float32Array(H + 1)
  const imag = new Float32Array(H + 1)
  for (let k = 1; k <= H; k++) {
    let re = 0, im = 0
    const w = (2 * Math.PI * k) / N
    for (let i = 0; i < N; i++) { re += d[i]! * Math.cos(w * i); im += d[i]! * Math.sin(w * i) }
    const tilt = 1 / (1 + (k / 20) ** 2)
    real[k] = (2 / N) * re * tilt
    imag[k] = (2 / N) * im * tilt
  }
  glottalCoef = [real, imag]
  return glottalCoef
}

function whiteBuffer(ac: BaseAudioContext, seconds: number, seed: number): AudioBuffer {
  const len = Math.floor(ac.sampleRate * seconds)
  const buf = ac.createBuffer(1, len, ac.sampleRate)
  const data = buf.getChannelData(0)
  let x = seed | 1
  for (let i = 0; i < len; i++) {
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5
    data[i] = ((x >>> 0) / 0xffffffff) * 2 - 1
  }
  return buf
}

/**
 * Run a parameter's automation once per 128-frame block instead of per sample. A moving biquad
 * otherwise recomputes its coefficients (trig) every sample, and the choir has dozens of them;
 * at 16 kHz a block is 8 ms, still finer than any vowel glide or vibrato cycle.
 */
function kRate(p: AudioParam): void {
  try { p.automationRate = "k-rate" } catch { /* older engines: stay a-rate */ }
}

interface Bank { input: GainNode; tilt: BiquadFilterNode; f: BiquadFilterNode[]; scale: number }

/**
 * One mono vocal tract: tilt low-pass, chest, three peaking formants, a damping shelf, then its
 * place in the stereo nave. A third of a section shares each tract, so the graph stays small.
 */
function makeBank(oc: BaseAudioContext, scale: number, pan: number, dest: AudioNode, first: VowelShape): Bank {
  const input = oc.createGain()
  input.channelCount = 1
  input.channelCountMode = "explicit"
  const tilt = oc.createBiquadFilter()
  tilt.type = "lowpass"
  tilt.Q.value = 0.5
  tilt.frequency.value = first.tilt * scale
  const chest = oc.createBiquadFilter()
  chest.type = "peaking"
  chest.frequency.value = 160 * scale
  chest.Q.value = 0.9
  chest.gain.value = 4.5
  const gains = [12, 9, 7] as const
  const qs = [3.6, 7, 10] as const
  const f = [0, 1, 2].map(i => {
    const b = oc.createBiquadFilter()
    b.type = "peaking"
    b.frequency.value = first.f[i]! * scale
    b.Q.value = qs[i]!
    b.gain.value = gains[i]!
    return b
  })
  const shelf = oc.createBiquadFilter()
  shelf.type = "highshelf"
  shelf.frequency.value = 2600
  shelf.gain.value = -7
  kRate(tilt.frequency)
  for (const b of f) kRate(b.frequency)
  const place = oc.createStereoPanner()
  place.pan.value = pan
  input.connect(tilt).connect(chest).connect(f[0]!).connect(f[1]!).connect(f[2]!).connect(shelf).connect(place).connect(dest)
  return { input, tilt, f, scale }
}

function shapeAt(b: Bank, t: number, v: VowelShape, tau: number): void {
  const at = Math.max(0, t)
  for (let i = 0; i < 3; i++) b.f[i]!.frequency.setTargetAtTime(v.f[i]! * b.scale, at, tau)
  b.tilt.frequency.setTargetAtTime(v.tilt * b.scale, at, tau)
}

function vowelOf(v: Vowel): VowelShape {
  return v === "blood" ? VOWELS.aw : VOWELS[v]
}

function envelope(p: AudioParam, ph: Phrase, on: number, len: number, level: number, cutAt: number, r: () => number): void {
  const A = level * (ph.amp ?? 1)
  if (ph.v === "blood") {
    // /b/ murmur, the dark /l/ opening it, then a slow bloom to full voice on the /ɔː/ -> /ɑː/.
    p.setTargetAtTime(A * 0.34, on + 0.012, 0.022)
    p.setTargetAtTime(A * 0.86, on + 0.15, 0.1)
    if (len > 1.1) p.setTargetAtTime(A * 1.06, on + len * 0.32, len * 0.18)
    if (ph.cut) p.setTargetAtTime(0, cutAt, 0.006)
    else {
      const d = on + len - 0.13
      p.setTargetAtTime(A * 0.25, d, 0.03)
      p.setTargetAtTime(0, d + 0.07, 0.035)
    }
    return
  }
  if (ph.swell) {
    // The return's inhale: exponential from a whisper, sucked dead a 32nd before the verdict.
    p.setValueAtTime(Math.max(1e-4, A * 0.02), on)
    p.exponentialRampToValueAtTime(A * 1.4, on + len - 0.04)
    p.setTargetAtTime(0, on + len - 0.035, 0.006)
    return
  } else {
    p.setTargetAtTime(A * 0.85, on, 0.07 + r() * 0.07)
    p.setTargetAtTime(A, on + len * 0.3, len * 0.3)
    if (ph.grow) p.setTargetAtTime(A * ph.grow, on + len * 0.45, len * 0.22)
  }
  if (ph.cut) p.setTargetAtTime(0, cutAt, 0.006)
  else p.setTargetAtTime(0, on + len - 0.06, 0.11 + r() * 0.08)
}

/** Every monk of one line: voices, their tracts, their breath. */
function renderLine(oc: BaseAudioContext, line: Line, beat: number, stems: readonly AudioNode[], wave: PeriodicWave, noise: AudioBuffer, end: number): void {
  const r = rng(line.seed)
  const solo = line.solo === true
  const tract = line.tract ?? 1
  const scales = (solo ? [1] : [0.94, 1, 1.06]).map(s => s * tract)
  const phrases = [...line.phrases].sort((a, b) => a.at - b.at)
  if (phrases.length === 0) return
  const first = vowelOf(phrases[0]!.v)
  const banks = new Map<string, Bank>()
  // Three tracts per stem, spread left, centre, right across the section's width.
  const width = (stem: 0 | 1): number => Math.max(0, ...line.parts.filter(p => p.stem === stem).map(p => p.width))
  const bankFor = (stem: 0 | 1, si: number): Bank => {
    const key = `${stem}:${si}`
    let b = banks.get(key)
    if (!b) {
      const pan = solo ? 0 : (si === 0 ? -1 : si === 2 ? 1 : 0) * width(stem) * (0.7 + 0.3 * stem)
      b = makeBank(oc, scales[si]!, pan, stems[stem]!, first)
      banks.set(key, b)
    }
    return b
  }

  let vi = 0
  let total = 0
  for (const part of line.parts) {
    total += part.voices
    for (let k = 0; k < part.voices; k++, vi++) {
      const bank = bankFor(part.stem, solo ? 0 : vi % 3)
      const sign = r() < 0.5 ? -1 : 1
      const cents = solo ? (r() * 2 - 1) * line.spread[1] : sign * (line.spread[0] + r() * (line.spread[1] - line.spread[0]))
      const vibHz = line.vibHz !== undefined ? line.vibHz + (r() - 0.5) * 0.1 : 4.8 + r() * 0.6
      const vibDepth = line.vib * (0.75 + r() * 0.5)
      const a1 = 2.5 + r() * 3.5, f1 = 0.2 + r() * 0.4, p1 = r() * Math.PI * 2
      const a2 = 1.5 + r() * 2.5, f2 = 0.2 + r() * 0.4, p2 = r() * Math.PI * 2
      const level = (part.level * (0.82 + r() * 0.18)) / Math.sqrt(part.voices)

      const osc = oc.createOscillator()
      osc.setPeriodicWave(wave)
      kRate(osc.frequency)
      const g = oc.createGain()
      g.gain.value = 0
      osc.connect(g).connect(bank.input)

      const onsets: number[] = []
      /** [start time, log2 Hz target, glide time constant] per note, in order. */
      const moves: (readonly [number, number, number])[] = []
      let tStart = Infinity, tEnd = 0
      for (const p of phrases) {
        const stagger = solo ? 0 : r() * 0.045
        const on = p.at * beat + stagger
        const len = p.len * beat
        onsets.push(on)
        p.n.forEach(([o, m], i) => {
          const tn = on + o * beat
          moves.push([i === 0 ? tn - 0.03 : tn, Math.log2(mtof(m + part.off)), i === 0 ? 0.015 : line.glide])
        })
        envelope(g.gain, p, on, len, level, (p.at + p.len) * beat, r)
        tStart = Math.min(tStart, on)
        tEnd = Math.max(tEnd, on + len)
      }

      // The whole pitch line as one frequency curve, computed here rather than as audio-rate
      // detune (which costs the renderer an exp2 per sample per monk): the melody with its
      // portamento, the monk's own offset, two slow drifts, and a vibrato that blooms only after
      // 350 ms of sustain and is pulled back for a moment on every melisma note (or, with
      // `vibAfter`, blooms that long into every sustained pitch).
      const t0 = Math.max(0, tStart - 0.1)
      const t1 = Math.min(end - 0.05, tEnd + 0.9)
      const count = Math.max(2, Math.ceil((t1 - t0) * CURVE_HZ) + 1)
      const hz = new Float32Array(count)
      const dt = 1 / CURVE_HZ
      let oi = 0, mi = -1, vph = r() * Math.PI * 2, lastMove = -1
      let pitch = moves[0]![1], target = pitch, k = 1
      for (let i = 0; i < count; i++) {
        const t = t0 + i * dt
        while (oi + 1 < onsets.length && onsets[oi + 1]! <= t) oi++
        while (mi + 1 < moves.length && moves[mi + 1]![0] <= t) {
          mi++
          target = moves[mi]![1]
          k = 1 - Math.exp(-dt / moves[mi]![2])
          lastMove = moves[mi]![0]
        }
        pitch += (target - pitch) * k
        const since = t - onsets[oi]!
        const vibAfter = line.vibAfter
        const held = t - Math.max(onsets[oi]!, lastMove)
        const bloom = vibAfter !== undefined ? (held < vibAfter ? 0 : Math.min(1, (held - vibAfter) / 0.3))
          : since < 0.35 ? 0 : Math.min(1, (since - 0.35) / 0.7)
        const fresh = vibAfter !== undefined || lastMove < 0 ? 1 : Math.min(1, 0.35 + Math.max(0, t - lastMove) / 0.45)
        vph += 2 * Math.PI * (vibHz + 0.12 * Math.sin(t * 0.9 + p1)) * dt
        const c = cents + a1 * Math.sin(2 * Math.PI * f1 * t + p1) + a2 * Math.sin(2 * Math.PI * f2 * t + p2) + vibDepth * bloom * fresh * Math.sin(vph)
        hz[i] = Math.pow(2, pitch + c / 1200)
      }
      osc.frequency.setValueCurveAtTime(hz, t0, (count - 1) * dt)
      osc.start(t0)
      osc.stop(t1 + 0.02)
    }
  }

  // The tracts move together through each syllable (at the section's mean onset).
  for (const b of banks.values()) {
    for (const p of phrases) {
      const t = p.at * beat + 0.02
      const len = p.len * beat
      if (p.v === "blood") {
        // BLOO-OOD: lips, a dark /l/, a long cavernous /ɔː/ opening into /ɑː/ at the peak, /d/.
        const long = len > 1.1
        shapeAt(b, t - 0.03, VOWELS.b, 0.012)
        shapeAt(b, t + 0.04, VOWELS.l, 0.035)
        shapeAt(b, t + 0.17, VOWELS.aw, 0.12)
        if (long) shapeAt(b, t + len * 0.36, VOWELS.ah, len * 0.16)
        if (!p.cut) {
          if (long) shapeAt(b, t + len - 0.34, VOWELS.aw, 0.07)
          shapeAt(b, t + len - 0.15, VOWELS.d, 0.025)
        }
      } else {
        const v = VOWELS[p.v]
        shapeAt(b, t - 0.04, v, 0.05)
        if (line.soprano) {
          // High up, her first formant rides just over the fundamental and the tilt opens with it:
          // the pitch itself rings, pure and round, never a buzz of harmonics.
          for (const [o, m] of p.n) {
            const f0 = mtof(m)
            const tn = Math.max(0, (p.at + o) * beat)
            b.f[0]!.frequency.setTargetAtTime(Math.max(v.f[0], f0 * 1.08) * b.scale, tn, 0.04)
            b.tilt.frequency.setTargetAtTime(Math.max(v.tilt, f0 * 1.3) * b.scale, tn, 0.04)
          }
        }
      }
    }
  }

  // Breath: a soft aspirated onset, the /b/ puff, and the breathy /d/ release into the nave.
  if (line.breath > 0) {
    const src = oc.createBufferSource()
    src.buffer = noise
    src.loop = true
    const bp = oc.createBiquadFilter()
    bp.type = "bandpass"
    bp.frequency.value = 1400
    bp.Q.value = 0.8
    kRate(bp.frequency)
    const bg = oc.createGain()
    bg.gain.value = 0
    src.connect(bp).connect(bg).connect(stems[line.parts[0]!.stem]!)
    const B = line.breath * (solo ? 1 : Math.sqrt(total) / 3)
    for (const p of phrases) {
      const t = p.at * beat
      const len = p.len * beat
      if (p.v === "blood") {
        bp.frequency.setValueAtTime(420, Math.max(0, t - 0.035))
        bg.gain.setTargetAtTime(B * 0.9, Math.max(0, t - 0.025), 0.006)
        bg.gain.setTargetAtTime(0, t + 0.01, 0.015)
        if (!p.cut) {
          const td = t + len - 0.08
          bp.frequency.setValueAtTime(2700, td - 0.01)
          bg.gain.setTargetAtTime(B * 1.3, td, 0.012)
          bg.gain.setTargetAtTime(0, td + 0.05, 0.09)
        }
      } else {
        bp.frequency.setValueAtTime(1300, Math.max(0, t - 0.1))
        bg.gain.setTargetAtTime(B * 0.6, Math.max(0, t - 0.08), 0.02)
        bg.gain.setTargetAtTime(0, t + 0.02, 0.05)
        if (line.soprano) {
          // A soft air halo held under her whole phrase.
          bp.frequency.setValueAtTime(1800, t + 0.15)
          bg.gain.setTargetAtTime(B * 0.2, t + 0.15, 0.25)
          bg.gain.setTargetAtTime(0, t + len - 0.08, 0.06)
        }
      }
    }
    src.start(0)
    src.stop(end)
  }
}

function renderLines(lines: readonly Line[], bpm: number): Promise<AudioBuffer> {
  const beat = 60 / bpm
  let last = 0
  for (const l of lines) for (const p of l.phrases) last = Math.max(last, (p.at + p.len) * beat)
  const end = last + 1.6
  let oc: OfflineAudioContext
  try { oc = new OfflineAudioContext(4, Math.ceil(end * CHOIR_SR), CHOIR_SR) }
  catch { oc = new OfflineAudioContext(4, Math.ceil(end * CHOIR_SR_FALLBACK), CHOIR_SR_FALLBACK) }
  oc.destination.channelInterpretation = "discrete"
  const merger = oc.createChannelMerger(4)
  merger.connect(oc.destination)
  const stems = [0, 1].map(i => {
    const g = oc.createGain()
    const sp = oc.createChannelSplitter(2)
    g.connect(sp)
    sp.connect(merger, 0, i * 2)
    sp.connect(merger, 1, i * 2 + 1)
    return g
  })
  const [re, im] = glottal()
  const wave = oc.createPeriodicWave(re, im)
  const noise = whiteBuffer(oc, 2, 0x5bd1e995)
  for (const line of lines) renderLine(oc, line, beat, stems, wave, noise, end)
  return oc.startRendering().then(buf => {
    let peak = 0
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const d = buf.getChannelData(c)
      for (let i = 0; i < d.length; i++) { const a = Math.abs(d[i]!); if (a > peak) peak = a }
    }
    const k = peak > 1e-6 ? 0.72 / peak : 1
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const d = buf.getChannelData(c)
      for (let i = 0; i < d.length; i++) d[i]! *= k
    }
    return buf
  })
}

/** Act IV's phrases, then the first verdict BLOOD pulled in to close: about nine seconds. */
function soloLines(lines: readonly Line[]): Line[] {
  return lines
    .map(l => ({
      ...l,
      phrases: l.phrases.flatMap(p => (p.at < 16 ? [p] : p.at === 48 ? [{ ...p, at: 16, len: 4, cut: false }] : [])),
    }))
    .filter(l => l.phrases.length > 0)
}

const choirCache = new Map<string, Promise<AudioBuffer | null>>()
const choirMs = new Map<string, number>()

function choirBuffer(id: ExtraVariationId, which: "song" | "solo"): Promise<AudioBuffer | null> {
  const key = `${id}:${which}`
  const hit = choirCache.get(key)
  if (hit) return hit
  if (typeof OfflineAudioContext === "undefined") return Promise.resolve(null)
  const song = SONGS[id]
  const t0 = performance.now()
  const made = renderLines(which === "song" ? song.choir : soloLines(song.choir), song.meta.bpm)
    .then(buf => { choirMs.set(key, performance.now() - t0); return buf })
    .catch(() => { choirCache.delete(key); return null })
  choirCache.set(key, made)
  return made
}

/** Per sixteenth from bar 8: 1 on a sung onset, 0.8 on a melisma note, 0.5 while a phrase is held. */
function choirActivity(lines: readonly Line[]): Float32Array {
  const out = new Float32Array(16 * (END_BAR - CHOIR_BAR + 2))
  for (const l of lines) for (const p of l.phrases) {
    const s0 = Math.round(p.at * 4), s1 = Math.min(out.length, Math.round((p.at + p.len) * 4))
    for (let s = s0; s < s1; s++) out[s] = Math.max(out[s]!, s === s0 ? 1 : 0.5)
    for (const [o] of p.n) { const s = s0 + Math.round(o * 4); if (o > 0 && s < s1) out[s] = Math.max(out[s]!, 0.8) }
  }
  return out
}

/* ================================================================== stone and plate */

/**
 * A stereo room impulse: pre-delay, early reflections, then a diffuse tail in three bands, each
 * decaying at its own RT60. Energy-normalised so a convolver with it neither booms nor vanishes.
 */
function makeIR(ac: BaseAudioContext, o: { seconds: number; pre: number; rtLow: number; rtMid: number; rtHigh: number; lowHz: number; highHz: number; lowGain: number; seed: number }): AudioBuffer {
  const sr = ac.sampleRate
  const len = Math.floor(o.seconds * sr)
  const pre = Math.floor(o.pre * sr)
  const buf = ac.createBuffer(2, len, sr)
  const aL = 1 - Math.exp((-2 * Math.PI * o.lowHz) / sr)
  const aH = 1 - Math.exp((-2 * Math.PI * o.highHz) / sr)
  const dL = Math.exp(-6.9078 / (o.rtLow * sr))
  const dM = Math.exp(-6.9078 / (o.rtMid * sr))
  const dH = Math.exp(-6.9078 / (o.rtHigh * sr))
  const build = 0.085 * sr
  const fadeAt = len - Math.floor(0.4 * sr)
  const early: readonly (readonly [number, number, number])[] = [
    [0, 0.7, 0.4], [9.7, 0.45, 0.75], [15.3, 0.5, 0.25], [23.9, 0.35, 0.62], [31.1, 0.38, 0.4], [44.6, 0.26, 0.7], [58.2, 0.2, 0.3], [71.5, 0.15, 0.6],
  ]
  for (let c = 0; c < 2; c++) {
    const ch = buf.getChannelData(c)
    let x = (o.seed ^ (c ? 0x68e31da4 : 0x1b56c4e9)) | 1
    let lp1 = 0, lp2 = 0, eL = 1, eM = 1, eH = 1, energy = 0
    for (let i = pre; i < len; i++) {
      x ^= x << 13; x ^= x >>> 17; x ^= x << 5
      const w = ((x >>> 0) / 0xffffffff) * 2 - 1
      lp1 += aL * (w - lp1)
      lp2 += aH * (w - lp2)
      const k = i - pre
      const env = Math.min(1, k / build) * (i > fadeAt ? (len - i) / (len - fadeAt) : 1)
      ch[i] = (lp1 * o.lowGain * eL + (lp2 - lp1) * eM + (w - lp2) * 0.5 * eH) * env
      eL *= dL; eM *= dM; eH *= dH
    }
    for (const [ms, amp, pan] of early) {
      const i = pre + Math.floor((ms * sr) / 1000)
      if (i < len) ch[i]! += amp * (c ? pan : 1 - pan) * 0.12
    }
    for (let i = 0; i < len; i++) energy += ch[i]! * ch[i]!
    const k = energy > 0 ? 1 / Math.sqrt(energy) : 1
    for (let i = 0; i < len; i++) ch[i]! *= k
  }
  return buf
}

const naveIRs = new WeakMap<BaseAudioContext, AudioBuffer>()
const plateIRs = new WeakMap<BaseAudioContext, AudioBuffer>()
function naveIR(ac: BaseAudioContext): AudioBuffer {
  let b = naveIRs.get(ac)
  if (!b) {
    // 12th-century limestone: RT60 8.5 s below 600 Hz, damped smoothly above 2.5 kHz.
    b = makeIR(ac, { seconds: 8.6, pre: 0.038, rtLow: 8.5, rtMid: 5.6, rtHigh: 2.0, lowHz: 600, highHz: 2500, lowGain: 3.2, seed: 0x2f6b1d3 })
    naveIRs.set(ac, b)
  }
  return b
}
function plateIR(ac: BaseAudioContext): AudioBuffer {
  let b = plateIRs.get(ac)
  if (!b) {
    b = makeIR(ac, { seconds: 1.6, pre: 0.012, rtLow: 1.1, rtMid: 1.4, rtHigh: 0.9, lowHz: 400, highHz: 5000, lowGain: 1.2, seed: 0x7a3c9e1 })
    plateIRs.set(ac, b)
  }
  return b
}

/* ================================================================== the live engine */

const KICK = 0, SUB = 1, SNARE = 2, HAT = 3, LEAD = 4, FX = 5, CLOW = 6, CHIGH = 7, NAVE = 8
const STEM_LEVEL = [0.9, 0.82, 0.7, 0.55, 0.6, 0.6] as const
const GROOVE_ROWS = [KICK, SUB, SNARE, HAT, LEAD, FX] as const
const CHOIR_ROWS = [CLOW, CHIGH, NAVE, KICK, SUB, FX] as const
/** Dry-bus level per act; the rain rises again at bar 14 (fury) and through bars 16-17 (overdrive). */
const SCENE: Record<Phase, number> = { leadin: 0.6, lockin: 0.66, doubletime: 0.86, choir: 0.82, rain: 0.82, freeze: 1, return: 0.95, verdict: 1.05 }
const SCENE_FURY = 1.06
const SCENE_APOC = 1.22
/** The nave's return; at the freeze it drops with the dry cut so the void is a void, then swells back. */
const NAVE_LEVEL = 0.85
const NAVE_FROZEN = 0.2
const PLATE_LEVEL = 0.45

let meterScratch: Float32Array<ArrayBuffer> | null = null

/** The silk dip across 2-3.2 kHz, and how much deeper it goes through the overdrive (bars 16-17). */
const SILK_DIP_DB = -3.5
const SILK_OVERDRIVE_DB = -2
/** The freeze solo's own nave return (the main nave drops to `NAVE_FROZEN`). */
const FREEZE_NAVE = 1.1
/** The glass stays silky: a roof at 9 kHz and the pads' 2.8 kHz dip. */
const GLASS_ROOF_HZ = 9000
/** The rewind after bar 20's downbeat: the page's glass reverses at 4.6 s and locks at 6.8 s. */
const REWIND_AT = 4.6
const REWIND_LOCK = 6.8

/**
 * The zero-fatigue master for silky songs, measured from the drop of "Infinite Lives" (76-96 s): a
 * warm shelf under the 40-85 Hz sub, a clean 280-450 Hz scoop, the silk dip across 2-3.2 kHz, a
 * breath of 5 kHz air, then a gentle roof above 8 kHz so nothing reaches the 10-14 kHz fizz.
 * [type, Hz, Q, dB]; the shelves ignore Q.
 */
const SILK_EQ: readonly (readonly [BiquadFilterType, number, number, number])[] = [
  ["lowshelf", 85, 0.7, 0.5],
  ["peaking", 360, 0.9, -4.5],
  ["peaking", 2600, 0.75, SILK_DIP_DB],
  ["peaking", 5000, 1.4, 3],
  ["highshelf", 8200, 0.7, -2],
  ["lowpass", 12500, 0.6, 0],
]
/** The analog pads' bus: -3 dB at 2.8 kHz and a roof at 6.5 kHz, so the climax is euphoric, never piercing. */
const PAD_DIP_HZ = 2800
const PAD_ROOF_HZ = 6500
/** Where a silky song's noise sweeps stop rising (the dark songs open to 6.5-9 kHz). */
const SILK_SWEEP_HZ = 3800

/** Studio bank playback level per voice into its stem (the bank lands every hit at -1 dBFS). */
const BANK_LEVEL: Record<DrumVoiceId, number> = {
  kick: 0.72, kickFury: 0.66, kickApoc: 0.6, snare: 0.9, cavern: 0.85, clap: 0.8,
  hatC: 2.4, hatO: 1.6, crash: 0.45, anvil: 0.24, taiko: 0.6, rim: 0.4,
}
/** The dB velocity curve, gain_dB = -range (1 - vel)^1.3: 30 dB for the drums, 16 so 16th hats still dance. */
function velDb(id: DrumVoiceId, vel: number): number {
  const range = id === "hatC" || id === "hatO" ? 16 : 30
  const v = Math.max(0, Math.min(1, vel))
  return Math.pow(10, (-range * Math.pow(1 - v, 1.3)) / 20)
}
const studioBanks = new Map<string, StudioDrumBank>()
/** One progressively filled bank per drum tuning; its buffers are context-independent (live and offline share it). */
function studioBankFor(cfg: StudioDrumConfig): StudioDrumBank {
  const key = JSON.stringify(cfg)
  let b = studioBanks.get(key)
  if (!b) { b = buildStudioDrumBank(null, cfg); studioBanks.set(key, b) }
  return b
}
interface BankVoice { src: AudioBufferSourceNode; g: GainNode; t: number }

function shapeCurve(n: number, f: (x: number) => number): Float32Array<ArrayBuffer> {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) c[i] = f((i / (n - 1)) * 2 - 1)
  return c
}
/** The master's soft clip: unity gain for quiet signals (after the 0.5 pre-gain), round above. */
const MASTER_CURVE = shapeCurve(4096, x => Math.tanh(1.6 * x) / 0.8)
/** Asymmetric so the kick grows a 2nd harmonic for laptop speakers, as well as the 3rd. */
const KICK_CURVE = shapeCurve(2048, x => Math.tanh(2.2 * (x + 0.18 * x * x)) / Math.tanh(2.2 * 1.18))
/** Near-hard clip for the kick's nasty click and the siren. */
const HARD_CURVE = shapeCurve(1024, x => Math.tanh(6 * x) / Math.tanh(6))

/** `n` points of f(x) for x in 0..1, for setValueCurveAtTime. */
function curve(n: number, f: (x: number) => number): Float32Array<ArrayBuffer> {
  const c = new Float32Array(n)
  for (let i = 0; i < n; i++) c[i] = f(i / (n - 1))
  return c
}
/** Asymmetric: grows a 2nd harmonic (warmth) as well as the 3rd (bite). */
const SUB_CURVE = shapeCurve(2048, x => Math.tanh(1.8 * (x + 0.28 * x * x)) / Math.tanh(1.8 * 1.28))
/** The 303's overdrive: asymmetric, gentle at drive 1, a square-edged scream past 3. */
const ACID_CURVE = shapeCurve(2048, x => Math.tanh(2.4 * (x + 0.12 * x * x)) / Math.tanh(2.4 * 1.12))

interface TbVoice { osc: OscillatorNode; cut: AudioParam; lp: BiquadFilterNode; vca: GainNode; drive: GainNode; post: GainNode }

interface HitRec { nodes: AudioNode[]; srcs: AudioScheduledSourceNode[] }
interface QueuedEvent { t: number; f: () => void }

const live = new Set<{ stop(): void }>()
const solos = new Set<() => void>()

class Engine {
  readonly ac: BaseAudioContext
  readonly song: Song
  readonly s16: number
  readonly barDur: number
  phase: RequiemPhase = "idle"
  choirBuf: AudioBuffer | null = null
  dead = false

  private readonly cb: VariationCallbacks
  private readonly realtime: boolean
  private readonly onGone: () => void
  private readonly rand: () => number
  private readonly nodes: AudioNode[] = []
  private readonly persistent: AudioScheduledSourceNode[] = []
  private readonly hits = new Set<HitRec>()
  private readonly q: QueuedEvent[] = []
  private qi = 0

  private readonly out: GainNode
  private readonly mix: GainNode
  private readonly dry: GainNode
  private readonly scene: GainNode
  private readonly naveOut: GainNode
  private readonly plateOut: GainNode
  private readonly naveIn: GainNode
  private readonly plateIn: GainNode
  private readonly stems: GainNode[] = []
  private readonly an: AnalyserNode[] = []
  private readonly aOut: AnalyserNode
  private readonly kickBus: GainNode
  private readonly clickIn: GainNode
  private readonly duckG: GainNode
  /** The synths', storm's and choir's sidechain: -5.5 dB on every kick. */
  private readonly pumpG: GainNode
  private readonly carveLead: BiquadFilterNode
  private readonly carveSub: BiquadFilterNode
  /** Opens on bar 17's last beat so the climax itself is thrown into the nave before the cut. */
  private readonly dryToNave: GainNode
  /** Long one-shots (storm, siren, sweeps) to silence on a jump. */
  private readonly longKills = new Set<GainNode>()
  private readonly hatVCA: GainNode
  private readonly choirIn: ChannelSplitterNode
  private readonly bassOscs: OscillatorNode[]
  private readonly bassVCA: GainNode
  private readonly sawG: GainNode
  private readonly bassLP: BiquadFilterNode
  /** The neuro Reese's twisting formant pair and roving notch (null unless the song is neuro). */
  private readonly formA: BiquadFilterNode | null = null
  private readonly formB: BiquadFilterNode | null = null
  private readonly formNotch: BiquadFilterNode | null = null
  /** The TB-303 (null unless the song has one). */
  private readonly tb: TbVoice | null = null
  /** The supersaw pads' own hard sidechain: -15 dB on every kick. */
  private readonly padPump: GainNode
  private readonly noise: AudioBuffer
  private readonly activity: Float32Array
  private readonly hitCount = new Float64Array(9)
  private readonly meterOut: StemLevels = { levels: [0, 0, 0, 0, 0, 0], hits: [0, 0, 0, 0, 0, 0], energy: 0 }
  /** The studio drum bank (null unless the song sets `studio`); a voice not rendered yet falls back to the live kit. */
  private readonly bank: StudioDrumBank | null
  private readonly rr = new Map<DrumVoiceId, number>()
  private lastKick: BankVoice | null = null
  private lastOpenHat: BankVoice | null = null
  /** The analog pads' stereo bus (null unless `padVoice` is "analog"). */
  private readonly padBus: GainNode | null = null
  /** The chime and pluck bus with its ping-pong echo (null unless the song has them). */
  private readonly chimeBus: GainNode | null = null
  private arpIdx = 0
  /** The percussive lead's bus and its ping-pong's input (null unless a section has a hook). */
  private readonly leadBus: GainNode | null = null
  private readonly leadEcho: GainNode | null = null
  /** The silky master's 2.6 kHz dip, deepened through the overdrive (null unless silky). */
  private readonly silkDip: BiquadFilterNode | null = null
  /** The choir's freeze-only dry tap into its own nave (null unless `freezeSolo`). */
  private readonly freezeTap: GainNode | null = null
  /** The glass bus (past the tape filter) and the master tape filter and fade (null unless `shatter`). */
  private readonly glassBus: GainNode | null = null
  private readonly tapeLP: BiquadFilterNode | null = null
  private readonly tapeG: GainNode | null = null
  /** Every act and gear change as scheduled, on the audio clock (the offline QA reads it). */
  readonly marks: { phase: RequiemPhase; bar: number; gear: Gear; t: number }[] = []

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
  private choirVoice: { src: AudioBufferSourceNode; g: GainNode } | null = null
  private interval: ReturnType<typeof setInterval> | null = null
  private raf = 0
  private timers: ReturnType<typeof setTimeout>[] = []

  constructor(song: Song, ac: BaseAudioContext, cb: VariationCallbacks, realtime: boolean, onGone: () => void) {
    this.song = song
    this.ac = ac
    this.cb = cb
    this.realtime = realtime
    this.onGone = onGone
    this.rand = rng(0x9e3779b9 ^ song.meta.bpm)
    this.s16 = 60 / song.meta.bpm / 4
    this.barDur = this.s16 * 16
    this.noise = whiteBuffer(ac, 2, 0x2545f491)
    this.activity = choirActivity(song.choir)
    this.bank = song.studio ? studioBankFor(song.studio) : null

    const n = <T extends AudioNode>(node: T): T => { this.nodes.push(node); return node }
    const gain = (v: number): GainNode => { const g = n(ac.createGain()); g.gain.value = v; return g }
    const analyser = (): AnalyserNode => { const a = n(ac.createAnalyser()); a.fftSize = 256; return a }

    // Master: sub clarity high-pass, (the silk EQ), glue compression, warm soft clip.
    const silky = song.silky === true
    this.mix = gain(1)
    const hp = n(ac.createBiquadFilter())
    hp.type = "highpass"
    hp.frequency.value = 28
    hp.Q.value = 0.7
    const comp = n(ac.createDynamicsCompressor())
    // Silky: gentler tape glue that lets the transients through (a 15 ms attack), never a brickwall.
    comp.threshold.value = silky ? -14 : -12
    comp.knee.value = silky ? 12 : 10
    comp.ratio.value = silky ? 2 : 2.4
    comp.attack.value = silky ? 0.015 : 0.006
    comp.release.value = silky ? 0.25 : 0.2
    const pre = gain(0.5)
    const shaper = n(ac.createWaveShaper())
    shaper.curve = MASTER_CURVE
    shaper.oversample = "2x"
    // The shaper tops out at 1.152, so the silky ceiling is 0.81 (0.88 for the others).
    this.out = gain(silky ? 0.7 : 0.76)
    let head: AudioNode = hp
    if (song.shatter) {
      // The rewind's tape filter and fade sit on the whole mix; the glass joins after them.
      this.tapeLP = n(ac.createBiquadFilter())
      this.tapeLP.type = "lowpass"
      this.tapeLP.frequency.value = 20000
      this.tapeLP.Q.value = 0.6
      this.tapeG = gain(1)
      this.mix.connect(this.tapeLP).connect(this.tapeG).connect(hp)
    } else this.mix.connect(hp)
    if (silky) {
      for (const [type, hz, q, db] of SILK_EQ) {
        const f = n(ac.createBiquadFilter())
        f.type = type
        f.frequency.value = hz
        f.Q.value = q
        f.gain.value = db
        if (type === "peaking" && db === SILK_DIP_DB) this.silkDip = f
        head = head.connect(f)
      }
    }
    head.connect(comp).connect(pre).connect(shaper).connect(this.out).connect(ac.destination)
    this.aOut = analyser()
    this.out.connect(this.aOut)

    // The dry bus is what the freeze cuts; the nave and plate keep ringing. The scene gain stages
    // the arc so each act is louder than the last and the overdrive is the loudest thing in it.
    this.dry = gain(1)
    this.scene = gain(SCENE.leadin)
    this.dry.connect(this.scene).connect(this.mix)

    this.naveIn = gain(1)
    const naveHP = n(ac.createBiquadFilter())
    naveHP.type = "highpass"
    naveHP.frequency.value = 110
    const nave = n(ac.createConvolver())
    nave.normalize = false
    nave.buffer = naveIR(ac)
    const naveOut = gain(NAVE_LEVEL)
    this.naveOut = naveOut
    this.naveIn.connect(naveHP).connect(nave).connect(naveOut).connect(this.mix)

    this.plateIn = gain(1)
    const plate = n(ac.createConvolver())
    plate.normalize = false
    plate.buffer = plateIR(ac)
    const plateOut = gain(PLATE_LEVEL)
    this.plateOut = plateOut
    this.plateIn.connect(plate).connect(plateOut).connect(this.mix)

    // Sidechain: the sub and Reese duck deep under every kick, the synths and choir breathe.
    this.duckG = gain(1)
    this.duckG.connect(this.dry)
    this.pumpG = gain(1)
    this.pumpG.connect(this.dry)
    const carve = (): BiquadFilterNode => {
      const f = n(ac.createBiquadFilter())
      f.type = "peaking"
      f.frequency.value = 760
      f.Q.value = 0.7
      f.gain.value = 0
      return f
    }
    this.carveLead = carve()
    this.carveSub = carve()
    this.carveLead.connect(this.pumpG)
    this.carveSub.connect(this.duckG)
    for (let i = 0; i < 6; i++) {
      const g = gain(STEM_LEVEL[i]!)
      const a = analyser()
      g.connect(a)
      g.connect(i === SUB ? this.carveSub : i === LEAD ? this.carveLead : this.dry)
      this.stems.push(g)
      this.an.push(a)
    }
    this.dryToNave = gain(0)
    this.dry.connect(this.dryToNave).connect(this.naveIn)
    // Choir stems: low / high section from the four-channel render.
    this.choirIn = n(ac.createChannelSplitter(4))
    const lowM = n(ac.createChannelMerger(2))
    const highM = n(ac.createChannelMerger(2))
    this.choirIn.connect(lowM, 0, 0)
    this.choirIn.connect(lowM, 1, 1)
    this.choirIn.connect(highM, 2, 0)
    this.choirIn.connect(highM, 3, 1)
    const choirLow = gain(1)
    const choirHigh = gain(1)
    lowM.connect(choirLow)
    highM.connect(choirHigh)
    const aLow = analyser()
    const aHigh = analyser()
    choirLow.connect(aLow)
    choirHigh.connect(aHigh)
    // The monks sit up front: louder, a presence lift, and pumped with the synths.
    const choirSum = gain(0.76)
    choirLow.connect(choirSum)
    choirHigh.connect(choirSum)
    const presence = n(ac.createBiquadFilter())
    presence.type = "peaking"
    presence.frequency.value = 1000
    presence.Q.value = 0.9
    presence.gain.value = 2.5
    choirSum.connect(presence).connect(this.pumpG)
    const choirNave = gain(0.95)
    choirSum.connect(choirNave).connect(this.naveIn)
    if (song.freezeSolo) {
      // Shut until bar 18: then the choir (by then only the soprano) skips the dead dry bus and
      // rings in a nave of its own while the main nave drops to its frozen level.
      this.freezeTap = gain(0)
      const fzHP = n(ac.createBiquadFilter())
      fzHP.type = "highpass"
      fzHP.frequency.value = 160
      const fzNave = n(ac.createConvolver())
      fzNave.normalize = false
      fzNave.buffer = nave.buffer
      presence.connect(this.freezeTap).connect(this.mix)
      this.freezeTap.connect(fzHP).connect(fzNave).connect(gain(FREEZE_NAVE)).connect(this.mix)
    }
    const aNave = analyser()
    naveOut.connect(aNave)
    this.an.push(aLow, aHigh, aNave)

    // Kick saturation bus.
    this.kickBus = gain(song.kick.drive * 0.5)
    const ks = n(ac.createWaveShaper())
    ks.curve = KICK_CURVE
    ks.oversample = "2x"
    this.kickBus.connect(ks).connect(this.stems[KICK]!)
    // The click: noise and a wood blip clipped hard, kept above the body.
    this.clickIn = gain(2.4)
    const cs = n(ac.createWaveShaper())
    cs.curve = HARD_CURVE
    const cHP = n(ac.createBiquadFilter())
    cHP.type = "highpass"
    cHP.frequency.value = 1300
    const cOut = gain(0.32)
    this.clickIn.connect(cs).connect(cHP).connect(cOut).connect(this.stems[KICK]!)

    // Hats: six square oscillators at metallic ratios plus air, through one shared VCA.
    this.hatVCA = gain(0)
    const hatHP = n(ac.createBiquadFilter())
    hatHP.type = "highpass"
    hatHP.frequency.value = 7200
    hatHP.Q.value = 0.8
    const hatPeak = n(ac.createBiquadFilter())
    hatPeak.type = "peaking"
    hatPeak.frequency.value = 10500
    hatPeak.gain.value = 5
    const metal = gain(0.11)
    for (const hz of [263, 400, 421, 474, 587, 845]) {
      const o = n(ac.createOscillator())
      o.type = "square"
      o.frequency.value = hz * 1.3
      o.connect(metal)
      this.persistent.push(o)
    }
    const air = n(ac.createBufferSource())
    air.buffer = this.noise
    air.loop = true
    const airG = gain(0.45)
    air.connect(airG)
    this.persistent.push(air)
    metal.connect(hatHP)
    airG.connect(hatHP)
    hatHP.connect(hatPeak).connect(this.hatVCA).connect(this.stems[HAT]!)

    // The bass voice: a sine sub, its saturated harmonics, and an optional Reese pair, never stopped.
    const tone = song.bass
    const subOsc = n(ac.createOscillator())
    subOsc.type = "sine"
    const saws = (tone.detune ?? [-11, 11]).map(c => { const o = n(ac.createOscillator()); o.type = "sawtooth"; o.detune.value = c; return o })
    this.bassOscs = [subOsc, ...saws]
    for (const o of this.bassOscs) { o.frequency.value = mtof(song.root); this.persistent.push(o) }
    this.bassVCA = gain(0)
    const clean = gain(0.85)
    const drive = gain(tone.drive)
    const ss = n(ac.createWaveShaper())
    ss.curve = SUB_CURVE
    ss.oversample = "2x"
    const harmLP = n(ac.createBiquadFilter())
    harmLP.type = "lowpass"
    harmLP.frequency.value = tone.harmHz
    harmLP.Q.value = 0.7
    const harm = gain(0.42)
    subOsc.connect(clean).connect(this.bassVCA)
    subOsc.connect(drive).connect(ss).connect(harmLP).connect(harm).connect(this.bassVCA)
    this.sawG = gain(0)
    this.bassLP = n(ac.createBiquadFilter())
    this.bassLP.type = "lowpass"
    this.bassLP.frequency.value = 300
    this.bassLP.Q.value = 1.6
    const reeseShape = n(ac.createWaveShaper())
    reeseShape.curve = SUB_CURVE
    reeseShape.oversample = "2x"
    const reeseDrive = gain(tone.reese)
    const reeseOut = gain(0.62)
    for (const s of saws) s.connect(this.sawG)
    this.sawG.connect(this.bassLP).connect(reeseDrive).connect(reeseShape)
    if (tone.neuro) {
      // Neuro: the snarling saws split into two moving band-pass formants and a roving notch.
      const formant = (type: BiquadFilterType, hz: number, q: number): BiquadFilterNode => {
        const f = n(ac.createBiquadFilter())
        f.type = type
        f.frequency.value = hz
        f.Q.value = q
        return f
      }
      const fa = formant("bandpass", 420, 4.5)
      const fb = formant("bandpass", 1900, 5.5)
      const notch = formant("notch", 1100, 2.2)
      reeseShape.connect(fa).connect(gain(2.6)).connect(notch)
      reeseShape.connect(fb).connect(gain(2)).connect(notch)
      reeseShape.connect(gain(0.45)).connect(notch)
      notch.connect(reeseOut)
      this.formA = fa
      this.formB = fb
      this.formNotch = notch
    } else reeseShape.connect(reeseOut)
    reeseOut.connect(this.bassVCA)
    this.bassVCA.connect(gain(tone.level ?? 1)).connect(this.stems[SUB]!)

    this.padPump = gain(1)
    this.padPump.connect(this.stems[LEAD]!)
    if (song.padVoice === "analog") {
      const dip = n(ac.createBiquadFilter())
      dip.type = "peaking"
      dip.frequency.value = PAD_DIP_HZ
      dip.Q.value = 1
      dip.gain.value = -3
      const roof = n(ac.createBiquadFilter())
      roof.type = "lowpass"
      roof.frequency.value = PAD_ROOF_HZ
      roof.Q.value = 0.7
      this.padBus = gain(1)
      this.padBus.connect(dip).connect(roof).connect(this.padPump)
    }
    if (song.lead === "chime" || song.arpVoice === "pluck") {
      // The chimes ring on the FX row, with a dark dotted-eighth ping-pong (left, then right) and the plate.
      this.chimeBus = gain(1)
      this.chimeBus.connect(this.stems[FX]!)
      this.chimeBus.connect(gain(0.2)).connect(this.plateIn)
      this.chimeBus.connect(gain(0.12)).connect(this.naveIn)
      const eLP = n(ac.createBiquadFilter())
      eLP.type = "lowpass"
      eLP.frequency.value = 2200
      const eHP = n(ac.createBiquadFilter())
      eHP.type = "highpass"
      eHP.frequency.value = 280
      const dl = n(ac.createDelay(1.5))
      const dr = n(ac.createDelay(1.5))
      dl.delayTime.value = 3 * this.s16
      dr.delayTime.value = 3 * this.s16
      const pl = n(ac.createStereoPanner())
      const pr = n(ac.createStereoPanner())
      pl.pan.value = -0.7
      pr.pan.value = 0.7
      this.chimeBus.connect(gain(0.3)).connect(eLP).connect(eHP).connect(dl)
      dl.connect(pl).connect(this.stems[FX]!)
      dl.connect(gain(0.42)).connect(dr)
      dr.connect(pr).connect(this.stems[FX]!)
      dr.connect(gain(0.42)).connect(dl)
    }

    if (Object.values(song.sections).some(sec => sec.hook)) {
      // The percussive lead on its own bus, a touch of plate and a dark dotted-eighth ping-pong
      // (left, then right). On the chime row, which the choir acts do not carve: it has to sing
      // through the monks in the fury.
      this.leadBus = gain(1)
      this.leadBus.connect(this.stems[FX]!)
      this.leadBus.connect(gain(0.12)).connect(this.plateIn)
      this.leadEcho = gain(1)
      const eHP = n(ac.createBiquadFilter())
      eHP.type = "highpass"
      eHP.frequency.value = 320
      const eLP = n(ac.createBiquadFilter())
      eLP.type = "lowpass"
      eLP.frequency.value = 2400
      const dl = n(ac.createDelay(1.5))
      const dr = n(ac.createDelay(1.5))
      dl.delayTime.value = 3 * this.s16
      dr.delayTime.value = 3 * this.s16
      const pl = n(ac.createStereoPanner())
      const pr = n(ac.createStereoPanner())
      pl.pan.value = -0.85
      pr.pan.value = 0.85
      this.leadEcho.connect(eHP).connect(eLP).connect(dl)
      dl.connect(pl).connect(this.stems[FX]!)
      dl.connect(gain(0.42)).connect(dr)
      dr.connect(pr).connect(this.stems[FX]!)
      dr.connect(gain(0.42)).connect(dl)
    }

    if (song.shatter) {
      // Two poles of roof (24 dB an octave), so nothing of the glass reaches the 10-14 kHz fizz.
      const roof = n(ac.createBiquadFilter())
      roof.type = "lowpass"
      roof.frequency.value = GLASS_ROOF_HZ
      roof.Q.value = 0.6
      const roof2 = n(ac.createBiquadFilter())
      roof2.type = "lowpass"
      roof2.frequency.value = GLASS_ROOF_HZ
      roof2.Q.value = 0.6
      const dip = n(ac.createBiquadFilter())
      dip.type = "peaking"
      dip.frequency.value = PAD_DIP_HZ
      dip.Q.value = 1
      dip.gain.value = -3
      this.glassBus = gain(1)
      this.glassBus.connect(roof).connect(roof2).connect(dip).connect(hp)
      this.glassBus.connect(gain(0.22)).connect(this.plateIn)
      this.glassBus.connect(gain(0.14)).connect(this.naveIn)
    }

    // The 303: saw, a resonant low-pass and a gentle second pole whose corners share one
    // ConstantSource (a steep, squelching slope), the accent VCA, overdrive, a dotted-eighth echo.
    const T = song.tb
    if (T) {
      const osc = n(ac.createOscillator())
      osc.type = T.wave
      osc.frequency.value = mtof(song.motif[0] ?? song.root + 12)
      const cut = n(ac.createConstantSource())
      cut.offset.value = T.cut
      const lp = n(ac.createBiquadFilter())
      lp.type = "lowpass"
      lp.frequency.value = 0
      lp.Q.value = T.q
      const lp2 = n(ac.createBiquadFilter())
      lp2.type = "lowpass"
      lp2.frequency.value = 0
      lp2.Q.value = -3
      cut.connect(lp.frequency)
      cut.connect(lp2.frequency)
      const vca = gain(0)
      const drive = gain(0.3)
      const sh = n(ac.createWaveShaper())
      sh.curve = ACID_CURVE
      sh.oversample = "2x"
      const fizz = n(ac.createBiquadFilter())
      fizz.type = "lowpass"
      fizz.frequency.value = 6800
      const post = gain(1)
      const out = gain(T.level)
      osc.connect(lp).connect(lp2).connect(vca).connect(drive).connect(sh).connect(fizz).connect(post).connect(out).connect(this.stems[LEAD]!)
      const echo = n(ac.createDelay(1.5))
      echo.delayTime.value = 3 * this.s16
      const eLP = n(ac.createBiquadFilter())
      eLP.type = "lowpass"
      eLP.frequency.value = 1800
      const eHP = n(ac.createBiquadFilter())
      eHP.type = "highpass"
      eHP.frequency.value = 300
      out.connect(gain(T.echo)).connect(echo).connect(eLP).connect(eHP)
      eHP.connect(gain(0.34)).connect(echo)
      eHP.connect(gain(0.6)).connect(this.stems[LEAD]!)
      out.connect(gain(0.18)).connect(this.plateIn)
      this.persistent.push(osc, cut)
      this.tb = { osc, cut: cut.offset, lp, vca, drive, post }
    }

    const t = ac.currentTime
    for (const s of this.persistent) s.start(t)
  }

  /* ---------------------------------------------------------------- transport */

  begin(from: Phase): void {
    this.bar = PHASE_START[from]
    this.step = 0
    this.leadIdx = 0
    this.running = true
    this.nextTime = this.ac.currentTime + 0.08
    if (!this.realtime) return
    this.interval = setInterval(this.tick, TICK_MS)
    this.pumpFrames()
    this.tick()
  }

  /** Offline: schedule every step at once. */
  runAll(): void {
    while (this.running) this.scheduleNext()
  }

  jump(phase: Phase): void {
    if (!this.dead && this.running) this.pendingJump = phase
  }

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
    this.dry.gain.cancelScheduledValues(t)
    this.dry.gain.setValueAtTime(this.dry.gain.value, t)
    this.dry.gain.setTargetAtTime(0, t, 0.22)
    this.stopChoir(t, 0.25)
    this.q.length = 0
    this.qi = 0
    this.setPhase("idle", this.bar, "still")
    this.later(TAIL_SECONDS, () => this.kill(false))
  }

  /** Tear everything down. `silent` skips the callbacks (a restart replacing this engine). */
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
    for (const s of this.persistent) { try { s.stop(end) } catch { /* stopped */ } }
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
    meterScratch ??= new Float32Array(256)
    const buf = meterScratch
    const p = this.phase
    const choirSide = p === "choir" || p === "rain" || p === "freeze" || p === "return" || p === "verdict"
    const rows = choirSide ? CHOIR_ROWS : GROOVE_ROWS
    for (let i = 0; i < 6; i++) {
      const stem = rows[i]!
      this.an[stem]!.getFloatTimeDomainData(buf)
      let s = 0
      for (let k = 0; k < buf.length; k++) s += buf[k]! * buf[k]!
      // -48 dB RMS reads empty, -6 dB full: a meter that moves for ghost notes and still has room.
      const lvl = Math.min(1, Math.max(0, (10 * Math.log10(s / buf.length + 1e-12) + 48) / 42))
      m.levels[i] = Math.max(lvl, m.levels[i]! * 0.82)
      m.hits[i] = this.hitCount[stem]!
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
      this.pump()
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
      // A throttled tab fell behind: skip what is already past rather than pile it up.
      while (this.running && this.nextTime < now - 0.05) this.advance()
      while (this.running && this.nextTime < now + LOOKAHEAD) this.scheduleNext()
    }
    this.pump()
  }

  private pump(): void {
    const now = this.ac.currentTime + 0.004
    while (this.qi < this.q.length && this.q[this.qi]!.t <= now) this.q[this.qi++]!.f()
    if (this.qi > 512) { this.q.splice(0, this.qi); this.qi = 0 }
  }

  private emit(t: number, f: () => void): void {
    if (this.realtime) this.q.push({ t, f })
  }

  private setPhase(p: RequiemPhase, bar: number, gear: Gear): void {
    this.phase = p
    this.cb.onPhase?.(p, bar, gear)
  }

  private advance(): void {
    this.nextTime += this.s16
    if (++this.step === 16) { this.step = 0; this.bar++ }
  }

  private gearOf(phase: Phase, bar: number): Gear {
    switch (phase) {
      case "leadin": return "8th"
      case "lockin": return "1x"
      case "doubletime": return "2x"
      case "choir": return this.song.choirGear
      case "rain": return bar >= 14 ? "2x" : this.song.rainGear
      case "freeze": return "still"
      case "return": return "1x"
      case "verdict": return "1/4x"
    }
  }

  private scheduleNext(): void {
    const t = this.nextTime
    if (this.pendingJump && this.step % 4 === 0) {
      const to = this.pendingJump
      this.pendingJump = null
      this.bar = PHASE_START[to]
      this.step = 0
      this.forcePhase = true
      this.stopChoir(t, 0.06)
      this.bassVCA.gain.setTargetAtTime(0, t, 0.02)
      this.tb?.vca.gain.setTargetAtTime(0, t, 0.02)
      for (const k of this.longKills) k.gain.setTargetAtTime(0, t, 0.02)
      this.longKills.clear()
      this.dryToNave.gain.setTargetAtTime(0, t, 0.02)
      this.pumpG.gain.setTargetAtTime(1, t, 0.02)
      if (to === "leadin") { this.leadIdx = 0; this.manualLead = false; this.pendingLead = false }
    }
    const bar = this.bar, step = this.step
    if (bar >= END_BAR) { this.finish(t); return }
    const phase = phaseOf(bar)
    const gear = this.gearOf(phase, bar)
    if (phase !== this.schedPhase || this.forcePhase) {
      this.schedPhase = phase
      this.schedGear = gear
      this.forcePhase = false
      if (phase === "freeze") {
        // Dead silence: the dry bus cut in 3 ms. Only what is already in the nave rings on.
        this.dry.gain.setTargetAtTime(0, t, 0.0025)
        this.bassVCA.gain.setTargetAtTime(0, t, 0.004)
        this.tb?.vca.gain.setTargetAtTime(0, t, 0.004)
        this.dryToNave.gain.setTargetAtTime(0, t + 0.02, 0.01)
        this.naveOut.gain.setTargetAtTime(NAVE_FROZEN, t, 0.004)
        this.plateOut.gain.setTargetAtTime(0, t, 0.004)
        // The freeze solo: the soprano alone keeps singing, dry and in her own nave.
        this.freezeTap?.gain.setTargetAtTime(1, t, 0.004)
      } else {
        this.naveOut.gain.setTargetAtTime(NAVE_LEVEL, t, phase === "return" ? this.barDur / 3 : 0.02)
        this.plateOut.gain.setTargetAtTime(PLATE_LEVEL, t, 0.02)
        this.dry.gain.setTargetAtTime(1, t, phase === "verdict" ? 0.0015 : 0.005)
        this.freezeTap?.gain.setTargetAtTime(0, t, 0.006)
        this.silkDip?.gain.setTargetAtTime(SILK_DIP_DB, t, 0.05)
        if (phase !== "verdict") {
          // A jump out of the verdict's tail reopens the tape.
          for (const [p, v] of [[this.tapeLP?.frequency, 20000], [this.tapeG?.gain, 1]] as const) {
            if (!p) continue
            p.cancelScheduledValues(t)
            p.setValueAtTime(v, t)
          }
        }
      }
      this.scene.gain.setTargetAtTime(SCENE[phase], t, 0.03)
      // The choir acts carve the synths and Reese around 760 Hz for the monks.
      const carved = phase === "choir" || phase === "rain" || phase === "return" || phase === "verdict"
      this.carveLead.gain.setTargetAtTime(carved ? -6 : 0, t, 0.08)
      this.carveSub.gain.setTargetAtTime(carved ? -4.5 : 0, t, 0.08)
      this.marks.push({ phase, bar, gear, t })
      this.emit(t, () => this.setPhase(phase, bar, gear))
    } else if (gear !== this.schedGear) {
      // A gear change inside an act (the rain's fury at bar 14): same phase, new gear.
      this.schedGear = gear
      this.marks.push({ phase, bar, gear, t })
      this.emit(t, () => this.setPhase(phase, bar, gear))
    }

    const ev: BeatEvent = { phase, bar, step16: step, gear, kick: 0, snare: 0, sub: 0, hat: 0, choir: 0, bell: 0 }
    this.transitions(t, bar, step, ev)
    this.pattern(t, bar, step, phase, ev)

    if (bar >= CHOIR_BAR) {
      const idx = (bar - CHOIR_BAR) * 16 + step
      const c = this.activity[idx] ?? 0
      ev.choir = phase === "freeze" ? 0 : c
      if (c >= 1) { this.hitCount[CLOW]++; this.hitCount[CHIGH]++ }
      if (!this.choirVoice && this.choirBuf && !this.releasing) {
        const offset = idx * this.s16
        if (offset < this.choirBuf.duration - 0.5) this.startChoir(t, offset)
      }
    }
    this.emit(t, () => this.cb.onBeat?.(ev))
    this.advance()
  }

  private finish(t: number): void {
    this.marks.push({ phase: "idle", bar: this.bar, gear: "still", t: t + TAIL_SECONDS })
    this.running = false
    this.stopClock()
    if (!this.realtime) return
    // Keep delivering queued callbacks while the verdict rings, then tear down.
    this.pumpFrames()
    this.later(t - this.ac.currentTime + TAIL_SECONDS, () => this.kill(false))
  }

  /* ---------------------------------------------------------------- arrangement */

  private transitions(t: number, bar: number, step: number, ev: BeatEvent): void {
    const s = this.song, s16 = this.s16, B = this.barDur, root = s.root
    const roll = (v: number, dbl: boolean): void => {
      const kind = s.rollSnare ?? s.snare
      this.snare(t, v, kind)
      if (dbl) this.snare(t + s16 / 2, Math.min(1, v + 0.04), kind)
      ev.snare = Math.max(ev.snare, v)
    }

    // Lead-in into the lock (a morphing lead-in ends on a sixteenth of dead air; the nave breathes on).
    if (bar === -1 && step === 8) this.revCymbal(t, t + 8 * s16, 0.22)
    if (s.leadMorph && bar === -1 && step === 15) this.dry.gain.setTargetAtTime(0, t, 0.002)
    if (bar === 0 && step === 0) {
      this.crash(t, 0.55)
      this.impact(t, s.leadMorph ? 0.85 : 0.45)
      ev.bell = Math.max(ev.bell, 0.3)
      if (s.leadMorph) {
        // The floor drops out: a clean sub boom from B2 down to B1 and a taiko under the first kick.
        this.subDrop(t, 0.9, mtof(root + 12), mtof(root), 1.1)
        this.taiko(t, 0.75)
        ev.kick = 1; ev.sub = 1
      }
    }

    // Bar 3, beats 3-4: noise riser, a pitch sweep, a snare roll doubling to 32nds, then bar 4 detonates.
    if (bar === 3 && step === 8) { this.riser(t, t + 8 * s16, 0.5); this.sweepUp(t, t + 8 * s16, 0.15) }
    if (bar === 3 && step >= 8) {
      if (s.fill === "toms") {
        // An 80s tom fill tumbling down an octave and a half, the snare punching beats 3 and 4.
        this.tom(t, 0.55 + 0.06 * (step - 8), s.tomHz * Math.pow(2, -(step - 8) * 0.22))
        if (step % 4 === 0) roll(0.55 + 0.05 * (step - 8), false)
        ev.kick = Math.max(ev.kick, 0.5)
      } else roll(0.2 + 0.085 * (step - 8), step >= 12)
    }
    if (bar === 4 && step === 0) {
      this.kick(t, 1)
      this.impact(t, 1)
      this.crash(t, 1)
      this.clang(t, 1)
      this.taiko(t, 0.9)
      this.subDrop(t, 0.8, mtof(root + 12), mtof(root), 0.7)
      ev.kick = 1; ev.bell = Math.max(ev.bell, 0.8)
    }

    // Bar 7, beats 3-4: the floor falls away (sub drop, a bell toll, the reverse cymbal), then the slam.
    if (bar === 7 && step === 8) {
      this.revCymbal(t, t + 8 * s16, 0.5)
      this.subDrop(t, 0.95, mtof(root + 24), mtof(root - 5), 8 * s16)
      this.bell(t, 0.75, s.bellHz)
      ev.bell = Math.max(ev.bell, 0.75); ev.sub = 0.95
    }
    if (bar === 7 && step >= 8 && step < 12 && s.fill === "toms") {
      this.tom(t, 0.7 + 0.07 * (step - 8), s.tomHz * Math.pow(2, -(step - 8) * 0.3))
      ev.kick = Math.max(ev.kick, 0.6)
    }
    if (bar === 8 && step === 0) {
      this.kick(t, 1)
      this.impact(t, 1)
      this.taiko(t, 1)
      this.crash(t, 0.8)
      this.bell(t, 1, s.bellHz)
      this.subDrop(t, 1, mtof(root + 19), mtof(root), 1.6)
      ev.kick = 1; ev.bell = 1
    }
    if (bar === 10 && step === 0) { this.bell(t, 0.5, s.bellHz); ev.bell = 0.5 }

    // Bars 12-13: the storm gathers and keeps building to bar 17 beat 4.
    if (bar === 12 && step === 0) {
      this.crash(t, 0.7)
      this.bell(t, 0.8, s.bellHz)
      this.taiko(t, 0.8)
      this.impact(t, 0.7)
      this.storm(t, t + 6 * B, 0.42)
      ev.bell = 0.8
    }
    if (bar === 13 && step === 8) this.revCymbal(t, t + 8 * s16, 0.45)
    // Bar 14: double time slams back in on top of the choir.
    if (bar === 14 && step === 0) this.scene.gain.setTargetAtTime(SCENE_FURY, t, 0.01)
    if (bar === 16 && step === 0) this.scene.gain.setTargetAtTime(SCENE_APOC, t, B * 0.7)
    if (bar === 14 && step === 0) { this.crash(t, 0.95); this.impact(t, 0.9); this.clang(t, 0.9); ev.bell = Math.max(ev.bell, 0.7) }
    if (bar === 15 && step === 8) this.revCymbal(t, t + 8 * s16, 0.4)
    // The vacuum: the last sixteenth of bar 13 is dead air (the nave breathes on), then the fury slams.
    if (s.vacuum14 && bar === 13 && step === 15) this.dry.gain.setTargetAtTime(0, t, 0.002)
    if (s.vacuum14 && bar === 14 && step === 0) this.dry.gain.setTargetAtTime(1, t, 0.0015)

    // Bars 16-17: overdrive. Siren, rising sweep, two bronze bells hammering every beat.
    if (bar === 16 && step === 0) {
      this.crash(t, 1)
      this.impact(t, 0.95)
      this.riser(t, t + 2 * B, s.silky ? 0.45 : 0.7)
      // The overdrive is the loudest thing in the song, so the silk dip goes 2 dB deeper under it.
      this.silkDip?.gain.setTargetAtTime(SILK_DIP_DB + SILK_OVERDRIVE_DB, t, 0.05)
      // A silky climax soars on its pads and cantor instead of a clipped-saw siren.
      if (!s.silky) this.siren(t, t + 2 * B, 0.12)
      ev.bell = 1
    }
    if (bar === 17 && step === 0) this.sweepUp(t, t + B, 0.14)
    if ((bar === 16 || bar === 17) && step % 4 === 0) {
      const odd = (step / 4) % 2 === 1
      const v = 0.45 + (bar - 16) * 0.15 + step * 0.01
      this.bell(t, v, odd ? s.bellHz * 1.5 : s.bellHz, false, 0.3)
      ev.bell = Math.max(ev.bell, v)
    }
    if (bar === 17) roll((s.silky ? 0.38 : 0.45) + 0.035 * step, step >= 12)
    // The last beat is thrown into the nave so the freeze has a cathedral to ring in.
    if (bar === 17 && step === 12) this.dryToNave.gain.setTargetAtTime(0.3, t, 0.05)

    // Bar 19: the vacuum. Everything swells backward into one point, then a 32nd of nothing.
    if (bar === 19 && step === 0) {
      const end = t + B - s16 / 2
      this.revCymbal(t, end, 0.75)
      this.riser(t, end, 0.5)
      this.revImpact(t, end, 0.9)
      this.subRise(t, end)
    }
    if (bar === 19 && step >= 8) roll(0.2 + 0.09 * (step - 8), step >= 12)
    // The glass under stress: five micro-cracks accelerating into the shatter, wandering across.
    if (s.shatter && bar === 19 && step === 8) {
      const at = [0, 3.5, 5.5, 6.5, 7]
      at.forEach((k, i) => this.crack(t + k * s16, 0.4 + 0.1 * i, (i % 2 ? 0.55 : -0.55) * (1 - 0.15 * i)))
    }
    if (bar === 19 && step === 15) {
      this.dry.gain.setTargetAtTime(0, t + s16 / 2, 0.0015)
      this.bassVCA.gain.setTargetAtTime(0, t + s16 / 2, 0.002)
    }

    // Bar 20: the verdict. A titanic boom, two bronze bells, the cathedral chord.
    if (bar === 20 && step === 0) {
      this.kick(t, 1)
      this.impact(t, 1.15)
      this.taiko(t, 1)
      this.crash(t, 1)
      this.bell(t, 1, s.bellHz)
      this.bell(t, 0.85, s.bellHz / 2)
      this.bassNote(t, root, 2 * B, 0.95, 0.3)
      if (s.padVoice === "analog") this.analogPad(t, s.chord, 1, 2 * B, 1, 0.5)
      else this.pad(t, s.chord, 1, 2 * B)
      if (s.shatter) { this.shatter(t); this.rewind(t) }
      ev.kick = 1; ev.bell = 1; ev.sub = 0.95
    }
    if (bar === 21 && step === 0) { this.bell(t, 0.85, s.bellHz / 2); this.taiko(t, 0.5); ev.bell = 0.85 }
  }
  private pattern(t: number, bar: number, step: number, phase: Phase, ev: BeatEvent): void {
    const key: SectionKey | null =
      phase === "leadin" ? "lead"
      : phase === "lockin" ? "lock"
      : phase === "doubletime" ? "dbl"
      : phase === "choir" ? "choir"
      : phase === "rain" ? (bar >= 16 ? "apoc" : bar >= 14 ? "fury" : "rain")
      : null
    if (!key) return
    if (bar === 7 && step >= 12) return // a breath before the slam
    const sec = this.song.sections[key]
    const i = bar - (key === "apoc" ? 16 : key === "fury" ? 14 : PHASE_START[phase])
    const at = (p: Pat | undefined): string | undefined => (p ? p[i % p.length]![step] : undefined)
    const s16 = this.s16
    const dense = key === "fury" || key === "apoc"

    // Bars 4 and 8 open with their own kick in transitions(). In the overdrive only the quarter
    // kicks keep the full tail and the sidechain; the fills between them are tight machine-gun hits.
    const kc = at(sec.kick)
    let v = velOf(kc)
    if (v && !((bar === 4 || bar === 8) && step === 0)) {
      if (kc === "r") {
        this.kick(t, 0.72, 0.3, false)
        this.kick(t + s16 / 2, 0.82, 0.3, false)
      } else {
        const tight = dense && step % 4 !== 0 ? (key === "apoc" ? 0.36 : 0.6) : 1
        this.kick(t, v, tight, tight === 1 || (key === "fury" && step % 2 === 0))
      }
      ev.kick = Math.max(ev.kick, v)
    }

    const sc = at(sec.snare)
    v = velOf(sc)
    if (v) {
      const kind = sec.snareTone ?? this.song.snare
      this.snare(t, v, kind)
      if (sc === "r") this.snare(t + s16 / 2, Math.min(1, v + 0.1), kind)
      ev.snare = Math.max(ev.snare, v)
    }
    v = velOf(at(sec.rim))
    if (v) { this.rim(t, v); ev.snare = Math.max(ev.snare, v * 0.5) }
    v = velOf(at(sec.taiko))
    if (v) { this.taiko(t, v); ev.kick = Math.max(ev.kick, v) }
    v = velOf(at(sec.clang))
    if (v) { this.clang(t, v); ev.bell = Math.max(ev.bell, v * 0.4) }

    const hc = at(sec.hat)
    v = velOf(hc)
    if (hc === "r") { for (let k = 0; k < 3; k++) this.hat(t + (k * s16) / 3, 0.4 + 0.12 * k, false); ev.hat = 0.7 }
    else if (v) { this.hat(t, v, false); ev.hat = Math.max(ev.hat, v) }
    v = velOf(at(sec.ohat))
    if (v) { this.hat(t, v, true); ev.hat = Math.max(ev.hat, v) }
    v = velOf(at(sec.shaker))
    if (v) { this.shaker(t, v); ev.hat = Math.max(ev.hat, v * 0.7) }

    // Lead: the motif in order, one note per eighth at most; held arrows gate it in the lead-in.
    v = velOf(at(sec.lead))
    if (v && (phase !== "leadin" || !this.manualLead || this.pendingLead)) {
      this.pendingLead = false
      const progress = phase === "leadin" ? Math.min(1, (bar + 3 + step / 16) / 3) : 0.6
      const entry = phase === "leadin" ? smooth(progress, 0.06, 0.58) : 1
      const vel = phase === "leadin" ? (0.35 + 0.35 * progress) * entry : v * 0.55
      const idx = this.leadIdx++
      const midi = this.song.motif[idx % this.song.motif.length]!
      if (phase === "leadin" && this.song.leadMorph) this.morphStep(t, idx, midi)
      else if (phase === "lockin" && this.song.leadMorph) this.morphCarry(t, idx, midi, bar, step)
      else this.lead(t, idx, midi, vel, progress)
      this.emit(t, () => this.cb.onLeadStep?.(idx))
    }

    // The 303: its filter knob opens a little further every bar of a section.
    const acid = sec.tb ? sec.tb[i % sec.tb.length]! : undefined
    if (acid) {
      const open = (sec.tbOpen ?? 0.5) + 0.07 * i
      for (const st of acid) {
        if (st[0] !== step) continue
        this.tbNote(t, st[1], st[2] * s16, 1, st[3], st[4], open, sec.tbDrive ?? 1)
        ev.hat = Math.max(ev.hat, st[3] ? 0.6 : 0.35)
      }
    }

    // Supersaw pads: each hit holds the bar's chord until the next hit (or the bar line).
    const padRow = sec.pad ? sec.pad[i % sec.pad.length]! : undefined
    const chord = sec.chords ? sec.chords[i % sec.chords.length]! : undefined
    v = velOf(padRow?.[step])
    if (v && chord && padRow) {
      let k = step + 1
      while (k < 16 && padRow[k] === ".") k++
      const len = (k - step) * s16
      // The morphing lead-in's pads bloom along the lead-in's progress instead of swelling per hit.
      const pos = (bar - PHASE_START.leadin) * 16 + step
      const bloom = key === "lead" && this.song.leadMorph ? [pos / MORPH_SPAN, Math.min(1, (pos + k - step) / MORPH_SPAN)] as const : undefined
      if (this.song.padVoice === "analog") this.analogPad(t, chord, v, len, sec.width ?? 1, sec.padBright ?? 0, bloom)
      else this.synthPad(t, chord, v, len, len < 6 * s16)
    }
    // The percussive lead.
    const hookRow = sec.hook ? sec.hook[i % sec.hook.length]! : undefined
    if (hookRow) {
      for (const [hs, hm, hv, len, from] of hookRow) {
        if (hs === step) this.glowLead(t, hm, hv, len ?? 1, 1, sec.hookBright ?? 0, sec.hookEcho ?? 0.3, from)
      }
    }
    const arpRow = sec.arp ? sec.arp[i % sec.arp.length]! : undefined
    const an = arpRow?.[step]
    if (an) {
      const vel = step % 4 === 0 ? 1 : 0.7
      if (this.song.arpVoice === "pluck") this.pluck(t, an, vel, sec.arpOpen ?? 0.6, sec.width ?? 0.5)
      else this.arpNote(t, an, vel, sec.arpOpen ?? 0.6, dense)
    }

    // Toms: each hit in the bar a quarter-octave under the last.
    v = velOf(at(sec.tom))
    if (v && sec.tom) {
      const row = sec.tom[i % sec.tom.length]!
      let k = 0
      for (let s = 0; s < step; s++) if (row[s] !== ".") k++
      this.tom(t, v, this.song.tomHz * Math.pow(2, -k * 0.25))
      ev.kick = Math.max(ev.kick, v * 0.5)
    }
    const notes = sec.bass ? sec.bass[i % sec.bass.length]! : undefined
    if (notes) {
      const climb = phase === "rain" ? (bar - 12) * 0.06 : 0
      for (const nt of notes) {
        if (nt[0] !== step) continue
        const vel = nt[3] ?? 0.85
        // The morphing lead-in's sub swells out of the click's tail instead of striking.
        const swell = key === "lead" && this.song.leadMorph ? nt[2] * s16 * 0.3 : undefined
        this.bassNote(t, nt[1], nt[2] * s16, vel, (sec.grit ?? 0) + climb, nt[4], sec.wobble, swell)
        ev.sub = Math.max(ev.sub, vel)
      }
    }
  }

  /* ---------------------------------------------------------------- choir playback */

  private startChoir(t: number, offset: number): void {
    const buf = this.choirBuf
    if (!buf) return
    const src = this.ac.createBufferSource()
    src.buffer = buf
    const g = this.ac.createGain()
    src.connect(g).connect(this.choirIn)
    src.start(Math.max(t, this.ac.currentTime), Math.max(0, offset))
    this.own([src, g], [src])
    this.choirVoice = { src, g }
  }

  private stopChoir(t: number, tau: number): void {
    const v = this.choirVoice
    if (!v) return
    this.choirVoice = null
    const at = Math.max(t, this.ac.currentTime)
    v.g.gain.setTargetAtTime(0, at, tau)
    try { v.src.stop(at + tau * 6) } catch { /* stopped */ }
  }

  /* ---------------------------------------------------------------- instruments */

  /** Register a one-shot: its sources stop at `ends`, and the last to end disconnects every node. */
  private own(nodes: AudioNode[], srcs: AudioScheduledSourceNode[], ends?: number | readonly number[]): void {
    const rec: HitRec = { nodes, srcs }
    this.hits.add(rec)
    let left = srcs.length
    const done = (): void => {
      if (--left > 0) return
      this.hits.delete(rec)
      for (const nd of nodes) disconnect(nd)
    }
    srcs.forEach((s, i) => {
      s.onended = done
      if (ends !== undefined) s.stop(typeof ends === "number" ? ends : ends[i] ?? ends[ends.length - 1]!)
    })
  }

  private g(v = 0): GainNode { const n = this.ac.createGain(); n.gain.value = v; return n }
  private osc(type: OscillatorType, hz: number): OscillatorNode { const o = this.ac.createOscillator(); o.type = type; o.frequency.value = hz; return o }
  private biq(type: BiquadFilterType, hz: number, q = 0.7): BiquadFilterNode {
    const b = this.ac.createBiquadFilter()
    b.type = type
    b.frequency.value = hz
    b.Q.value = q
    return b
  }
  private noiseAt(t: number): AudioBufferSourceNode {
    const s = this.ac.createBufferSource()
    s.buffer = this.noise
    s.loop = true
    s.start(t, this.rand() * 1.8)
    return s
  }
  private send(from: AudioNode, to: AudioNode, amt: number, list: AudioNode[]): void {
    if (amt <= 0) return
    const s = this.g(amt)
    from.connect(s).connect(to)
    list.push(s)
  }
  private hit(stem: number): void { this.hitCount[stem]++ }

  /** The sidechain: the sub and Reese duck deep, the synths, storm and choir -5.5 dB (6 ms in, ~110 ms out), the pads -15 dB. */
  private duck(t: number, depth = 0.85): void {
    const d = this.duckG.gain
    d.setTargetAtTime(1 - depth, t, 0.002)
    d.setTargetAtTime(1, t + 0.045, 0.075)
    // A silky song breathes rather than slams: -3.5 dB on the choir and synths, -7.5 dB on the pads.
    const silky = this.song.silky === true
    const p = this.pumpG.gain
    p.setTargetAtTime(silky ? 0.67 : 0.53, t, 0.002)
    p.setTargetAtTime(1, t + 0.022, 0.038)
    const pp = this.padPump.gain
    pp.setTargetAtTime(silky ? 0.42 : 0.18, t, 0.003)
    pp.setTargetAtTime(1, t + 0.03, silky ? 0.11 : 0.09)
  }

  /**
   * Three layers: a 180 -> 42 Hz sine body through the asymmetric kick saturator, a triangle knock
   * an octave up that laptop speakers can play, and a hard-clipped noise-and-blip click.
   * `tight` shortens the tail for machine-gun fills; `duck` drives the sidechain.
   */
  private kick(t: number, vel: number, tight = 1, duck = true): void {
    if (this.playBank(tight <= 0.4 ? "kickApoc" : tight < 1 ? "kickFury" : "kick", t, vel, KICK)) {
      if (duck) this.duck(t)
      this.hit(KICK)
      return
    }
    const k = this.song.kick
    const tau = k.tau * tight
    const o = this.osc("sine", k.f0)
    o.frequency.setValueAtTime(k.f0, t)
    o.frequency.exponentialRampToValueAtTime(k.f1, t + k.sweep)
    o.frequency.exponentialRampToValueAtTime(k.f1 * 0.86, t + k.sweep + tau * 4)
    const a = this.g(0)
    a.gain.setValueAtTime(0, t)
    a.gain.linearRampToValueAtTime(vel, t + 0.0015)
    a.gain.setTargetAtTime(0, t + 0.012, tau)
    o.connect(a).connect(this.kickBus)
    o.start(t)
    const kn = this.osc("triangle", k.f0 * 1.4)
    kn.frequency.setValueAtTime(k.f0 * 1.4, t)
    kn.frequency.exponentialRampToValueAtTime(k.f1 * 2, t + 0.03)
    const kg = this.g(0)
    kg.gain.setValueAtTime(0, t)
    kg.gain.linearRampToValueAtTime(vel * 0.3, t + 0.001)
    kg.gain.setTargetAtTime(0, t + 0.004, 0.028 * Math.min(1, tight + 0.3))
    kn.connect(kg).connect(this.kickBus)
    kn.start(t)
    const n = this.noiseAt(t)
    const hp = this.biq("highpass", 2400, 0.8)
    const c = this.g(0)
    c.gain.setValueAtTime(vel * k.click, t)
    c.gain.setTargetAtTime(0, t + 0.001, 0.003)
    n.connect(hp).connect(c).connect(this.clickIn)
    const w = this.osc("triangle", 1250)
    const wg = this.g(0)
    wg.gain.setValueAtTime(vel * k.click * 0.6, t)
    wg.gain.setTargetAtTime(0, t + 0.001, 0.0045)
    w.connect(wg).connect(this.clickIn)
    w.start(t)
    this.own([o, a, kn, kg, n, hp, c, w, wg], [o, kn, n, w], [t + tau * 7 + 0.05, t + 0.2, t + 0.03, t + 0.03])
    if (duck) this.duck(t)
    this.hit(KICK)
  }

  private snare(t: number, vel: number, kind: SnareKind): void {
    // Studio: the cavern for half time, else the electro snare, layered with the clap for a 909 clap.
    const studio = kind === "cavern"
      ? this.playBank("cavern", t, vel, SNARE, { nave: 0.3, plate: 0.08 })
      : this.playBank("snare", t, vel, SNARE, { plate: 0.12 })
    if (studio) {
      if (kind === "clap909") this.playBank("clap", t + 0.004, vel, SNARE, { plate: 0.15 })
      this.hit(SNARE)
      return
    }
    const s = SNARES[kind]
    const nodes: AudioNode[] = []
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    const out = this.g(s.level)
    out.connect(this.stems[SNARE]!)
    nodes.push(out)
    if (s.gate) {
      // Gated reverb: a burst of dense noise held wide open, then slammed shut.
      out.gain.setValueAtTime(s.level, t)
      out.gain.setTargetAtTime(0, t + s.gate, 0.007)
    }
    this.send(out, this.plateIn, s.plate, nodes)
    this.send(out, this.naveIn, s.nave, nodes)

    const b = this.osc("triangle", s.body * 1.4)
    b.frequency.setValueAtTime(s.body * 1.4, t)
    b.frequency.exponentialRampToValueAtTime(s.body, t + 0.03)
    const bg = this.g(0)
    bg.gain.setValueAtTime(0, t)
    bg.gain.linearRampToValueAtTime(vel * 0.6 * s.bodyAmt, t + 0.001)
    bg.gain.setTargetAtTime(0, t + 0.004, s.bodyTau)
    b.connect(bg).connect(out)
    b.start(t)
    nodes.push(b, bg); srcs.push(b); ends.push(t + s.bodyTau * 7 + 0.02)

    const n = this.noiseAt(t)
    const hp = this.biq("highpass", s.hp, 0.7)
    const lp = this.biq("lowpass", s.lp, 0.7)
    const ng = this.g(0)
    if (s.clap) {
      for (const d of [0, 0.011, 0.023]) {
        ng.gain.setValueAtTime(vel * 0.8, t + d)
        ng.gain.setTargetAtTime(vel * 0.12, t + d + 0.001, 0.004)
      }
      ng.gain.setValueAtTime(vel * 0.7, t + 0.032)
      ng.gain.setTargetAtTime(0, t + 0.033, s.noiseTau)
    } else {
      ng.gain.setValueAtTime(0, t)
      ng.gain.linearRampToValueAtTime(vel * 0.8, t + 0.001)
      ng.gain.setTargetAtTime(0, t + 0.003, s.noiseTau)
    }
    n.connect(hp).connect(lp).connect(ng).connect(out)
    nodes.push(n, hp, lp, ng); srcs.push(n); ends.push(s.gate ? t + s.gate + 0.08 : t + 0.04 + s.noiseTau * 7)

    const sn = this.noiseAt(t)
    const shp = this.biq("highpass", 5200, 0.7)
    const sg = this.g(0)
    sg.gain.setValueAtTime(vel * s.snap, t)
    sg.gain.setTargetAtTime(0, t + 0.001, 0.006)
    sn.connect(shp).connect(sg).connect(out)
    nodes.push(sn, shp, sg); srcs.push(sn); ends.push(t + 0.05)

    for (const hz of s.ring) {
      const o = this.osc("sine", hz)
      const rg = this.g(0)
      rg.gain.setValueAtTime(vel * 0.07, t)
      rg.gain.setTargetAtTime(0, t + 0.002, s.ringTau)
      o.connect(rg).connect(out)
      o.start(t)
      nodes.push(o, rg); srcs.push(o); ends.push(t + s.ringTau * 7 + 0.02)
    }
    this.own(nodes, srcs, ends)
    this.hit(SNARE)
  }

  private rim(t: number, vel: number): void {
    if (this.playBank("rim", t, vel, SNARE, { plate: 0.2 })) { this.hit(SNARE); return }
    const metal = this.song.rim === "metal"
    const f = metal ? 1720 : 860
    const tau = metal ? 0.022 : 0.03
    const out = this.g(1)
    out.connect(this.stems[SNARE]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.plateIn, 0.25, nodes)
    const bp = this.biq("bandpass", f * 1.1, 2.5)
    const g = this.g(0)
    g.gain.setValueAtTime(vel * 0.55, t)
    g.gain.setTargetAtTime(0, t + 0.001, tau)
    bp.connect(g).connect(out)
    const o1 = this.osc("triangle", f)
    const o2 = this.osc("sine", f * (metal ? 2.31 : 1.47))
    o1.connect(bp)
    o2.connect(bp)
    o1.start(t)
    o2.start(t)
    const n = this.noiseAt(t)
    const hp = this.biq("highpass", 3000)
    const ng = this.g(0)
    ng.gain.setValueAtTime(vel * 0.22, t)
    ng.gain.setTargetAtTime(0, t + 0.001, 0.0025)
    n.connect(hp).connect(ng).connect(out)
    nodes.push(bp, g, o1, o2, n, hp, ng)
    this.own(nodes, [o1, o2, n], [t + tau * 8, t + tau * 8, t + 0.03])
    this.hit(SNARE)
  }

  private clang(t: number, vel: number): void {
    const out = this.g(1)
    out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    this.send(out, this.plateIn, 0.4, nodes)
    this.send(out, this.naveIn, 0.2, nodes)
    const parts = [[1, 0.35], [1.58, 0.25], [2.31, 0.18], [3.17, 0.12], [4.53, 0.08]] as const
    for (const [ratio, tau] of parts) {
      const o = this.osc("sine", this.song.clangHz * ratio)
      const g = this.g(0)
      g.gain.setValueAtTime(vel * 0.07, t)
      g.gain.setTargetAtTime(0, t + 0.001, tau)
      o.connect(g).connect(out)
      o.start(t)
      nodes.push(o, g); srcs.push(o); ends.push(t + tau * 7)
    }
    this.own(nodes, srcs, ends)
    this.hit(FX)
  }

  private hat(t: number, vel: number, open: boolean): void {
    if (this.playBank(open ? "hatO" : "hatC", t, vel, HAT)) { this.hit(HAT); return }
    const g = this.hatVCA.gain
    g.setTargetAtTime(vel, t, 0.0006)
    g.setTargetAtTime(0, t + 0.003, this.song.hatTau[open ? 1 : 0])
    this.hit(HAT)
  }

  private shaker(t: number, vel: number): void {
    const n = this.noiseAt(t)
    const bp = this.biq("bandpass", 6500, 1.2)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.5, t + 0.005)
    g.gain.setTargetAtTime(0, t + 0.006, 0.025)
    n.connect(bp).connect(g).connect(this.stems[HAT]!)
    this.own([n, bp, g], [n], t + 0.2)
    this.hit(HAT)
  }

  private taiko(t: number, vel: number): void {
    if (this.playBank("taiko", t, vel, KICK, { nave: 0.3 })) { this.duck(t, 0.9); this.hit(KICK); return }
    const out = this.g(1)
    out.connect(this.kickBus)
    const nodes: AudioNode[] = [out]
    this.send(out, this.naveIn, 0.4, nodes)
    const o = this.osc("sine", 98)
    o.frequency.setValueAtTime(98, t)
    o.frequency.exponentialRampToValueAtTime(52, t + 0.1)
    o.frequency.exponentialRampToValueAtTime(46, t + 1.2)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.95, t + 0.003)
    g.gain.setTargetAtTime(0, t + 0.01, 0.42)
    o.connect(g).connect(out)
    o.start(t)
    const n = this.noiseAt(t)
    const lp = this.biq("lowpass", 900)
    const ng = this.g(0)
    ng.gain.setValueAtTime(vel * 0.5, t)
    ng.gain.setTargetAtTime(0, t + 0.002, 0.045)
    n.connect(lp).connect(ng).connect(out)
    nodes.push(o, g, n, lp, ng)
    this.own(nodes, [o, n], [t + 3, t + 0.4])
    this.duck(t, 0.9)
    this.hit(KICK)
  }

  private crash(t: number, vel: number): void {
    if (this.playBank("crash", t, vel, FX, { nave: 0.25, plate: 0.1 })) { this.hit(FX); return }
    const out = this.g(1)
    out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.plateIn, 0.25, nodes)
    this.send(out, this.naveIn, 0.3, nodes)
    const n = this.noiseAt(t)
    const hp = this.biq("highpass", 3500)
    const pk = this.biq("peaking", 7200, 1.2)
    pk.gain.value = 4
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.5, t + 0.002)
    g.gain.setTargetAtTime(0, t + 0.004, 0.85)
    n.connect(hp).connect(pk).connect(g).connect(out)
    nodes.push(n, hp, pk, g)
    this.own(nodes, [n], t + 6)
    this.hit(FX)
  }

  /** A bronze bell: hum, strike, tierce, quint, nominal and the inharmonic upper partials. */
  private bell(t: number, vel: number, hz: number, wetOnly = false, decay = 1): void {
    const out = this.g(1)
    if (!wetOnly) out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    this.send(out, this.naveIn, wetOnly ? 1.1 : 0.55, nodes)
    const partials = [
      [0.5, 0.45, 9], [1, 1, 7], [1.0045, 0.6, 7], [1.19, 0.35, 4], [1.5, 0.3, 3.5],
      [2, 0.6, 3.2], [2.4, 0.4, 2.2], [3, 0.3, 1.6], [4.2, 0.22, 1.1], [5.4, 0.1, 0.6],
    ] as const
    for (const [ratio, amp, d0] of partials) {
      const dur = d0 * decay
      const o = this.osc("sine", hz * ratio)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(vel * amp * 0.13, t + 0.002)
      g.gain.setTargetAtTime(0, t + 0.003, dur / 5)
      o.connect(g).connect(out)
      o.start(t)
      nodes.push(o, g); srcs.push(o); ends.push(t + dur * 1.5)
    }
    const n = this.noiseAt(t)
    const bp = this.biq("bandpass", 2400, 1.5)
    const ng = this.g(0)
    ng.gain.setValueAtTime(vel * 0.15, t)
    ng.gain.setTargetAtTime(0, t + 0.001, 0.01)
    n.connect(bp).connect(ng).connect(out)
    nodes.push(n, bp, ng); srcs.push(n); ends.push(t + 0.1)
    this.own(nodes, srcs, ends)
    this.hit(FX)
  }

  private riser(t0: number, t1: number, vel: number): void {
    const out = this.g(1)
    out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.plateIn, 0.3, nodes)
    const n = this.noiseAt(t0)
    const bp = this.biq("bandpass", 350, 1.8)
    bp.frequency.setValueAtTime(350, t0)
    bp.frequency.exponentialRampToValueAtTime(this.song.silky ? SILK_SWEEP_HZ : 6500, t1)
    const g = this.g(0)
    g.gain.setValueAtTime(0.0001, t0)
    g.gain.exponentialRampToValueAtTime(vel * 0.5, t1)
    g.gain.setTargetAtTime(0, t1, 0.02)
    n.connect(bp).connect(g).connect(out)
    nodes.push(n, bp, g)
    this.own(nodes, [n], t1 + 0.2)
  }

  private revCymbal(t0: number, t1: number, vel: number): void {
    const out = this.g(1)
    out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.naveIn, 0.2, nodes)
    const n = this.noiseAt(t0)
    // Silky: a broad, softer 5 kHz breath instead of a 4.5 kHz-up hiss.
    const silky = this.song.silky === true
    const hp = silky ? this.biq("bandpass", 5000, 0.6) : this.biq("highpass", 4500)
    const g = this.g(0)
    g.gain.setValueAtTime(0.0001, t0)
    g.gain.exponentialRampToValueAtTime(vel * (silky ? 0.3 : 0.45), t1)
    g.gain.setTargetAtTime(0, t1, 0.004)
    n.connect(hp).connect(g).connect(out)
    nodes.push(n, hp, g)
    this.own(nodes, [n], t1 + 0.1)
  }

  /** A short boom an FX hit can share: the sine clean, plus its saturated 2nd/3rd harmonics. */
  private boomInto(src: AudioNode, dest: AudioNode, drive: number, harm: number, nodes: AudioNode[]): void {
    src.connect(dest)
    const dr = this.g(drive)
    const sh = this.ac.createWaveShaper()
    sh.curve = SUB_CURVE
    const lp = this.biq("lowpass", 480)
    const hg = this.g(harm)
    src.connect(dr).connect(sh).connect(lp).connect(hg).connect(dest)
    nodes.push(dr, sh, lp, hg)
  }

  /** A long one-shot's output, silenced if the song jumps away mid-gesture. */
  private longOut(dest: AudioNode, level = 1): GainNode {
    const out = this.g(level)
    out.connect(dest)
    this.longKills.add(out)
    return out
  }

  private subDrop(t: number, vel: number, fromHz: number, toHz: number, dur: number): void {
    const o = this.osc("sine", fromHz)
    o.frequency.setValueAtTime(fromHz, t)
    o.frequency.exponentialRampToValueAtTime(toHz, t + dur * 0.6)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.7, t + 0.004)
    g.gain.setTargetAtTime(0, t + 0.02, dur / 3)
    o.connect(g)
    const nodes: AudioNode[] = [o, g]
    this.boomInto(g, this.dry, 2, 0.4, nodes)
    o.start(t)
    this.own(nodes, [o], t + dur * 2.5)
    this.hit(SUB)
  }

  /** The impact: a 120 -> 30 Hz boom, saturated so it has weight on small speakers, and a closing noise thump. */
  private impact(t: number, vel: number): void {
    const out = this.g(1.3)
    out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.naveIn, 0.45, nodes)
    const o = this.osc("sine", 120)
    o.frequency.setValueAtTime(120, t)
    o.frequency.exponentialRampToValueAtTime(50, t + 0.07)
    o.frequency.exponentialRampToValueAtTime(30, t + 1.5)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.75, t + 0.003)
    g.gain.setTargetAtTime(0, t + 0.03, 0.5)
    o.connect(g)
    this.boomInto(g, out, 2.2, 0.5, nodes)
    o.start(t)
    const n = this.noiseAt(t)
    const top = this.song.silky ? 1400 : 2600
    const lp = this.biq("lowpass", top, 0.8)
    lp.frequency.setValueAtTime(top, t)
    lp.frequency.exponentialRampToValueAtTime(160, t + 0.6)
    const ng = this.g(0)
    ng.gain.setValueAtTime(vel * 0.55, t)
    ng.gain.setTargetAtTime(0, t + 0.004, 0.16)
    n.connect(lp).connect(ng).connect(out)
    nodes.push(o, g, n, lp, ng)
    this.own(nodes, [o, n], [t + 3.5, t + 1.2])
    this.hit(FX)
  }

  /** The return's vacuum: noise and a rising sub, both swelling exponentially into one point at \`t1\`. */
  private revImpact(t0: number, t1: number, vel: number): void {
    const dur = t1 - t0
    const out = this.longOut(this.stems[FX]!, 1.2)
    const nodes: AudioNode[] = [out]
    const n = this.noiseAt(t0)
    const lp = this.biq("lowpass", 150, 1.2)
    lp.frequency.setValueAtTime(150, t0)
    lp.frequency.exponentialRampToValueAtTime(this.song.silky ? SILK_SWEEP_HZ : 9000, t1)
    const ng = this.g(0)
    ng.gain.setValueCurveAtTime(curve(64, x => vel * 0.5 * x ** 3.2), t0, dur)
    ng.gain.setTargetAtTime(0, t1 + 0.0005, 0.002)
    n.connect(lp).connect(ng).connect(out)
    const o = this.osc("sine", 28)
    o.frequency.setValueAtTime(28, t0)
    o.frequency.exponentialRampToValueAtTime(mtof(this.song.root + 12), t1)
    const og = this.g(0)
    og.gain.setValueCurveAtTime(curve(64, x => vel * 0.5 * x ** 2.2), t0, dur)
    og.gain.setTargetAtTime(0, t1 + 0.0005, 0.003)
    o.connect(og)
    this.boomInto(og, out, 2, 0.4, nodes)
    o.start(t0)
    nodes.push(n, lp, ng, o, og)
    this.own(nodes, [n, o], t1 + 0.1)
    this.hit(FX)
  }

  /** The storm: white noise opening from a 240 Hz rumble to a 7.5 kHz hiss, cresting at \`t1\`. Pumped. */
  private storm(t0: number, t1: number, vel: number): void {
    const dur = t1 - t0
    const out = this.longOut(this.pumpG)
    const nodes: AudioNode[] = [out]
    this.send(out, this.naveIn, 0.12, nodes)
    const n = this.noiseAt(t0)
    const hp = this.biq("highpass", 110)
    const bp = this.biq("bandpass", 240, 0.75)
    bp.frequency.setValueAtTime(240, t0)
    bp.frequency.exponentialRampToValueAtTime(this.song.silky ? SILK_SWEEP_HZ : 7500, t1)
    const g = this.g(0)
    const v = vel * (this.song.silky ? 0.7 : 1)
    g.gain.setValueCurveAtTime(curve(128, x => v * (0.06 + 0.94 * x ** 2.6)), t0, dur)
    g.gain.setTargetAtTime(0, t1 + 0.0005, 0.003)
    n.connect(hp).connect(bp).connect(g).connect(out)
    nodes.push(n, hp, bp, g)
    this.own(nodes, [n], t1 + 0.1)
    this.hit(FX)
  }

  /** The overdrive siren: two clipped saws a minor second apart, wailing every beat and rising an octave. */
  private siren(t0: number, t1: number, vel: number): void {
    const dur = t1 - t0
    const out = this.longOut(this.stems[LEAD]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.plateIn, 0.2, nodes)
    this.send(out, this.naveIn, 0.1, nodes)
    const f = mtof(this.song.root + 36)
    const dr = this.g(2.5)
    const sh = this.ac.createWaveShaper()
    sh.curve = HARD_CURVE
    const bp = this.biq("bandpass", 900, 1.3)
    bp.frequency.setValueAtTime(900, t0)
    bp.frequency.exponentialRampToValueAtTime(4200, t1)
    const vca = this.g(0)
    vca.gain.setValueCurveAtTime(curve(64, x => vel * (0.15 + 0.85 * x ** 1.6)), t0, dur)
    vca.gain.setTargetAtTime(0, t1 + 0.0005, 0.003)
    dr.connect(sh).connect(bp).connect(vca).connect(out)
    nodes.push(dr, sh, bp, vca)
    const srcs: AudioScheduledSourceNode[] = []
    for (const off of [0, 106]) {
      const o = this.osc("sawtooth", f)
      o.detune.setValueCurveAtTime(curve(256, x => off + 1200 * x ** 1.5 + 160 * Math.sin(2 * Math.PI * 8 * x)), t0, dur)
      o.connect(dr)
      o.start(t0)
      srcs.push(o); nodes.push(o)
    }
    this.own(nodes, srcs, t1 + 0.05)
    this.hit(LEAD)
  }

  /** A rising pitch sweep: two detuned saws climbing two octaves through an opening filter. */
  private sweepUp(t0: number, t1: number, vel: number): void {
    const out = this.longOut(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.plateIn, 0.3, nodes)
    const root = this.song.root
    const lp = this.biq("lowpass", 300, 5)
    lp.frequency.setValueAtTime(300, t0)
    lp.frequency.exponentialRampToValueAtTime(this.song.silky ? SILK_SWEEP_HZ : 7000, t1)
    const vca = this.g(0)
    vca.gain.setValueAtTime(0.0005, t0)
    vca.gain.exponentialRampToValueAtTime(vel, t1)
    vca.gain.setTargetAtTime(0, t1, 0.004)
    lp.connect(vca).connect(out)
    nodes.push(lp, vca)
    const srcs: AudioScheduledSourceNode[] = []
    for (const c of [-12, 12]) {
      const o = this.osc("sawtooth", mtof(root + 24))
      o.detune.value = c
      o.frequency.setValueAtTime(mtof(root + 24), t0)
      o.frequency.exponentialRampToValueAtTime(mtof(root + 48), t1)
      o.connect(lp)
      o.start(t0)
      srcs.push(o); nodes.push(o)
    }
    this.own(nodes, srcs, t1 + 0.05)
  }
  /* ---------------------------------------------------------------- the new voices */

  /**
   * One TB-303 step. A plain note retriggers the accent VCA and throws the filter corner up
   * from `open`; a slide glides the pitch (about 60 ms) and holds the envelope, as a 303 does.
   */
  private tbNote(t: number, midi: number, dur: number, vel: number, accent: boolean, slide: boolean, open: number, drive: number): void {
    const v = this.tb, T = this.song.tb
    if (!v || !T) return
    const f = mtof(midi)
    if (slide) v.osc.frequency.setTargetAtTime(f, t, 0.028)
    else v.osc.frequency.setValueAtTime(f, t)
    v.drive.gain.setTargetAtTime(0.3 * drive, t, 0.01)
    v.post.gain.setTargetAtTime(1 / (0.7 + 0.3 * drive), t, 0.01)
    const g = v.vca.gain
    const lvl = (accent ? 1 : 0.62) * vel
    if (slide) {
      // Legato: cancel the previous note's release so the gate stays open through the glide.
      g.cancelScheduledValues(Math.max(t - 0.02, this.ac.currentTime))
      g.setTargetAtTime(lvl * 0.8, t, 0.02)
    } else {
      g.setTargetAtTime(lvl, t, 0.0015)
      g.setTargetAtTime(lvl * 0.5, t + 0.01, accent ? 0.2 : 0.13)
    }
    g.setTargetAtTime(0, t + Math.max(0.03, dur - 0.014), 0.007)
    const base = T.cut * Math.pow(2, 2.6 * open)
    const peak = Math.min(11000, base * (1.8 + T.env * (accent ? 1.7 : 1) * (0.5 + open)))
    if (slide) v.cut.setTargetAtTime(base * 1.25, t, 0.04)
    else {
      v.cut.setTargetAtTime(peak, t, 0.001)
      v.cut.setTargetAtTime(base, t + 0.004, accent ? 0.06 : 0.11)
    }
    v.lp.Q.setTargetAtTime(accent ? T.q + 3 : T.q, t, 0.005)
    this.hit(LEAD)
  }

  /**
   * Supersaw chord: four detuned saws per tone on the pads' own hard sidechain. A long hit
   * swells open; a short one is a brass stab that snaps shut.
   */
  private synthPad(t: number, chord: readonly number[], vel: number, dur: number, stab: boolean): void {
    const out = this.g(1)
    out.connect(this.padPump)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    this.send(out, this.plateIn, stab ? 0.3 : 0.18, nodes)
    this.send(out, this.naveIn, 0.1, nodes)
    const lp = this.biq("lowpass", 500, 2)
    if (stab) {
      lp.frequency.setValueAtTime(3600, t)
      lp.frequency.setTargetAtTime(1100, t + 0.005, 0.12)
    } else {
      lp.frequency.setValueAtTime(500, t)
      lp.frequency.setTargetAtTime(2600, t, dur * 0.25)
      lp.frequency.setTargetAtTime(900, t + dur * 0.6, dur * 0.3)
    }
    const vca = this.g(0)
    const A = vel * (stab ? 0.2 : 0.17)
    vca.gain.setValueAtTime(0, t)
    if (stab) {
      vca.gain.linearRampToValueAtTime(A, t + 0.004)
      vca.gain.setTargetAtTime(A * 0.55, t + 0.01, 0.15)
    } else vca.gain.setTargetAtTime(A, t, 0.06)
    const rel = t + Math.max(0.05, dur - 0.03)
    vca.gain.setTargetAtTime(0, rel, stab ? 0.03 : 0.08)
    lp.connect(vca).connect(out)
    nodes.push(lp, vca)
    for (const m of chord) {
      for (const c of [-15, -4, 7, 17]) {
        const o = this.osc("sawtooth", mtof(m))
        o.detune.value = c
        o.connect(lp)
        o.start(t)
        srcs.push(o); nodes.push(o)
      }
    }
    this.own(nodes, srcs, rel + (stab ? 0.25 : 0.6))
    this.hit(LEAD)
  }

  /** The arpeggiator: saw and square through a snapping resonant low-pass; `scream` adds the octave. */
  private arpNote(t: number, midi: number, vel: number, open: number, scream: boolean): void {
    const f = mtof(midi)
    const out = this.g(1)
    out.connect(this.stems[LEAD]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    this.send(out, this.plateIn, 0.22, nodes)
    this.send(out, this.naveIn, 0.06, nodes)
    const lp = this.biq("lowpass", 600 + 5000 * open, 8)
    lp.frequency.setValueAtTime(600 + 5000 * open, t)
    lp.frequency.setTargetAtTime(500 + 900 * open, t + 0.003, 0.07)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.2, t + 0.002)
    g.gain.setTargetAtTime(0, t + 0.004, 0.09)
    lp.connect(g).connect(out)
    nodes.push(lp, g)
    const voices: readonly (readonly [OscillatorType, number, number])[] = scream
      ? [["sawtooth", 1, 0], ["square", 1, 8], ["sawtooth", 2, -6]]
      : [["sawtooth", 1, 0], ["square", 1, 8]]
    for (const [type, mul, c] of voices) {
      const o = this.osc(type, f * mul)
      o.detune.value = c
      o.connect(lp)
      o.start(t)
      srcs.push(o); nodes.push(o)
    }
    this.own(nodes, srcs, t + 0.6)
    this.hit(LEAD)
  }

  /** An 80s electronic tom: a sine falling from a 1.8x "pew", a stick click, a breath of noise. */
  private tom(t: number, vel: number, hz: number): void {
    const out = this.g(1)
    out.connect(this.stems[FX]!)
    const nodes: AudioNode[] = [out]
    this.send(out, this.plateIn, 0.35, nodes)
    this.send(out, this.naveIn, 0.15, nodes)
    const o = this.osc("sine", hz * 1.8)
    o.frequency.setValueAtTime(hz * 1.8, t)
    o.frequency.exponentialRampToValueAtTime(hz, t + 0.09)
    o.frequency.exponentialRampToValueAtTime(hz * 0.85, t + 0.5)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.62, t + 0.002)
    g.gain.setTargetAtTime(0, t + 0.006, 0.17)
    o.connect(g).connect(out)
    o.start(t)
    const st = this.osc("triangle", hz * 2.7)
    const sg = this.g(0)
    sg.gain.setValueAtTime(vel * 0.18, t)
    sg.gain.setTargetAtTime(0, t + 0.001, 0.012)
    st.connect(sg).connect(out)
    st.start(t)
    const n = this.noiseAt(t)
    const lp = this.biq("lowpass", 3000)
    const ng = this.g(0)
    ng.gain.setValueAtTime(vel * 0.22, t)
    ng.gain.setTargetAtTime(0, t + 0.001, 0.03)
    n.connect(lp).connect(ng).connect(out)
    nodes.push(o, g, st, sg, n, lp, ng)
    this.own(nodes, [o, st, n], [t + 1.3, t + 0.1, t + 0.25])
    this.hit(FX)
  }

  /**
   * One studio bank hit: the velocity layer, the next round-robin, the dB velocity curve, +-0.6 %
   * rate jitter (+-0.2 % on the tuned kicks), optional plate and nave sends, and the chokes (a new
   * kick fades the last in 1.5 ms; a closed hat or a new open hat fades the ringing open hat).
   * False when the song has no bank or the voice is not rendered yet.
   */
  private playBank(id: DrumVoiceId, t: number, vel: number, stem: number, o: { nave?: number; plate?: number } = {}): boolean {
    const layers = this.bank?.voices[id]
    if (!layers) return false
    const set = layers[layerFor(id, vel)]!
    const r = this.rr.get(id) ?? 0
    this.rr.set(id, r + 1)
    const at = Math.max(t, this.ac.currentTime)
    const src = this.ac.createBufferSource()
    src.buffer = set[r % set.length]!
    const kick = id === "kick" || id === "kickFury" || id === "kickApoc"
    src.playbackRate.value = 1 + (this.rand() * 2 - 1) * (kick ? 0.002 : 0.006)
    const g = this.g(BANK_LEVEL[id] * velDb(id, vel))
    src.connect(g).connect(this.stems[stem]!)
    const nodes: AudioNode[] = [src, g]
    if (o.nave) this.send(g, this.naveIn, o.nave, nodes)
    if (o.plate) this.send(g, this.plateIn, o.plate, nodes)
    src.start(at)
    this.own(nodes, [src])
    const voice: BankVoice = { src, g, t: at }
    const choke = (prev: BankVoice | null, tau: number): void => {
      if (!prev || prev.t >= at) return
      prev.g.gain.setTargetAtTime(0, at, tau)
      try { prev.src.stop(at + tau * 12) } catch { /* already stopped */ }
    }
    if (kick) { choke(this.lastKick, 0.0005); this.lastKick = voice }
    else if (id === "hatC") choke(this.lastOpenHat, 0.0013)
    else if (id === "hatO") { choke(this.lastOpenHat, 0.0013); this.lastOpenHat = voice }
    return true
  }

  /**
   * The wide analog pad: per chord tone two saws a few cents apart, panned `width` left and right
   * and drifting against each other on one slow LFO (the chorus), a centred triangle body, and one
   * warm low-pass that swells open and settles. `bright` (the climax) adds a supersaw pair per tone
   * and opens the filter; the pad bus still dips 2.8 kHz and roofs it at 6.5 kHz. `bloom` (the
   * morphing lead-in's progress at the hit and at its end) replaces the swell: the level and the
   * low-pass glide along `morphBloom` and `morphCut` instead.
   */
  private analogPad(t: number, chord: readonly number[], vel: number, dur: number, width: number, bright: number, bloom?: readonly [number, number]): void {
    const bus = this.padBus
    if (!bus) return
    const out = this.g(1)
    out.connect(bus)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    this.send(out, this.plateIn, 0.14, nodes)
    this.send(out, this.naveIn, 0.08 + 0.1 * width, nodes)
    const lp = this.biq("lowpass", 420 + 300 * bright, 0.6)
    const top = 4500 + 1500 * bright
    const vca = this.g(0)
    const A = vel * 0.2 / (1 + 0.5 * bright)
    // Released a hair before the next chord and left to ring under its swell: no gap at the bar line.
    const rel = t + Math.max(0.08, dur - 0.02)
    vca.gain.setValueAtTime(0, t)
    if (bloom) {
      lp.frequency.setValueAtTime(morphCut(bloom[0]), t)
      lp.frequency.exponentialRampToValueAtTime(morphCut(bloom[1]), rel)
      vca.gain.linearRampToValueAtTime(A * morphBloom(bloom[0]), t + 0.06)
      vca.gain.linearRampToValueAtTime(A * morphBloom(bloom[1]), rel)
    } else {
      lp.frequency.setValueAtTime(420 + 300 * bright, t)
      lp.frequency.setTargetAtTime(top, t, Math.min(0.45, dur * 0.18))
      lp.frequency.setTargetAtTime(top * 0.6, t + dur * 0.55, dur * 0.3)
      vca.gain.setTargetAtTime(A, t, Math.min(0.22, dur * 0.1))
    }
    vca.gain.setTargetAtTime(0, rel, 0.2)
    lp.connect(vca).connect(out)
    const pl = this.ac.createStereoPanner()
    const pr = this.ac.createStereoPanner()
    pl.pan.value = -width
    pr.pan.value = width
    // The centred body thins as the pad widens, so a full-width pad is truly wide.
    const gl = this.g(1), gr = this.g(1), gc = this.g(0.25 + 0.35 * (1 - width))
    gl.connect(pl).connect(lp)
    gr.connect(pr).connect(lp)
    gc.connect(lp)
    const lfo = this.osc("sine", 0.27 + this.rand() * 0.12)
    const dl = this.g(5), dr = this.g(-5)
    lfo.connect(dl)
    lfo.connect(dr)
    lfo.start(t)
    srcs.push(lfo)
    nodes.push(lp, vca, pl, pr, gl, gr, gc, lfo, dl, dr)
    const saws: (readonly [number, GainNode, GainNode])[] = [[-7, gl, dl], [7, gr, dr]]
    if (bright > 0) saws.push([-17, gl, dr], [17, gr, dl])
    for (const m of chord) {
      const f = mtof(m)
      for (const [c, side, drift] of saws) {
        const o = this.osc("sawtooth", f)
        o.detune.value = c
        drift.connect(o.detune)
        o.connect(side)
        o.start(t)
        srcs.push(o); nodes.push(o)
      }
      const tri = this.osc("triangle", f)
      tri.connect(gc)
      tri.start(t)
      srcs.push(tri); nodes.push(tri)
    }
    this.own(nodes, srcs, rel + 1.4)
    this.hit(LEAD)
  }

  /** The pluck arpeggio: triangle and a soft saw through a closing low-pass, alternating left and right by `width`. */
  private pluck(t: number, midi: number, vel: number, open: number, width: number): void {
    const bus = this.chimeBus
    if (!bus) return
    const f = mtof(midi)
    const pan = this.ac.createStereoPanner()
    pan.pan.value = (this.arpIdx++ % 2 ? 1 : -1) * (0.2 + 0.45 * width)
    pan.connect(bus)
    const lp = this.biq("lowpass", 1800 + 3500 * open, 1.1)
    lp.frequency.setValueAtTime(1800 + 3500 * open, t)
    lp.frequency.setTargetAtTime(800 + 1200 * open, t + 0.004, 0.1)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(vel * 0.26, t + 0.003)
    g.gain.setTargetAtTime(0, t + 0.006, 0.17)
    lp.connect(g).connect(pan)
    const tri = this.osc("triangle", f)
    const saw = this.osc("sawtooth", f)
    saw.detune.value = 5
    const sg = this.g(0.3)
    tri.connect(lp)
    saw.connect(sg).connect(lp)
    tri.start(t)
    saw.start(t)
    this.own([pan, lp, g, tri, saw, sg], [tri, saw], t + 1.1)
    this.hit(FX)
  }

  /** The chime: a soft sine bell (hum, fundamental, octave, twelfth) placed left and right in turn, `open` widening it. */
  private chime(t: number, idx: number, midi: number, vel: number, open: number): void {
    const bus = this.chimeBus
    if (!bus) return
    const f = mtof(midi)
    const pan = this.ac.createStereoPanner()
    pan.pan.value = (idx % 2 ? 1 : -1) * (0.25 + 0.5 * open)
    pan.connect(bus)
    const nodes: AudioNode[] = [pan]
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    for (const [ratio, amp, tau] of [[0.5, 0.22, 0.6], [1, 1, 0.9], [2, 0.26, 0.35], [3, 0.08, 0.16]] as const) {
      const o = this.osc("sine", f * ratio)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(vel * amp * 0.22, t + 0.004)
      g.gain.setTargetAtTime(0, t + 0.006, tau)
      o.connect(g).connect(pan)
      o.start(t)
      nodes.push(o, g); srcs.push(o); ends.push(t + tau * 7)
    }
    this.own(nodes, srcs, ends)
    this.hit(FX)
  }

  /**
   * One eighth of the morphing lead-in (`Song.leadMorph`), progress `p` = idx / 23. Until p 0.3
   * (eighths 0-6, unhurried) it is the site's tab click: a mono B1 thump (sine and a reese saw
   * pair, a tiny pitch knock) under a 220 Hz low-pass, gone in 60 ms. Then the filter opens toward
   * 1.2 kHz, the tail stretches and the motif note sings through it; from p 0.6 the warm resonant
   * pulse of the lead rises under it, and from p 0.72 a soft stereo chime over it.
   */
  private morphStep(t: number, idx: number, midi: number): void {
    const p = Math.min(1, idx / 23)
    const bloom = morphBloom(p)
    const f = mtof(this.song.root + 12)
    const entry = smooth(p, 0.06, 0.56)
    const out = this.g(entry)
    out.connect(this.stems[SUB]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    this.send(out, this.plateIn, 0.16 * bloom, nodes)
    const lp = this.biq("lowpass", Math.min(1200, morphCut(p)), 0.9)
    const tau = 0.02 + 0.07 * smooth(p, MORPH_WAKE, MORPH_OPEN) + 0.03 * smooth(p, MORPH_OPEN, 1)
    const vca = this.g(0)
    vca.gain.setValueAtTime(0, t)
    // The thump hands its weight to the pads and the sub as they bloom.
    vca.gain.linearRampToValueAtTime(0.6 * (1 - 0.35 * bloom), t + 0.002)
    vca.gain.setTargetAtTime(0, t + 0.003, tau)
    lp.connect(vca).connect(out)
    nodes.push(lp, vca)
    // The click's weight sits on B2 (a ~120 Hz centroid) with B1 under it.
    for (const [type, mul, cents, lvl] of [["sine", 0.5, 0, 0.45], ["sine", 1, 0, 1], ["sawtooth", 1, -9, 0.7], ["sawtooth", 1, 9, 0.7]] as const) {
      const o = this.osc(type, f * mul)
      o.detune.value = cents
      o.frequency.setValueAtTime(f * mul * 1.6, t)
      o.frequency.exponentialRampToValueAtTime(f * mul, t + 0.008)
      const g = this.g(lvl)
      o.connect(g).connect(lp)
      o.start(t)
      srcs.push(o); nodes.push(o, g)
    }
    if (bloom > 0) {
      const tri = this.osc("triangle", mtof(midi))
      const tg = this.g(0.45 * bloom)
      tri.connect(tg).connect(lp)
      tri.start(t)
      srcs.push(tri); nodes.push(tri, tg)
    }
    this.own(nodes, srcs, t + tau * 8 + 0.02)
    this.hit(SUB)
    if (p >= 0.6) this.glowLead(t, midi, 0.3 * smooth(p, 0.6, 1), 1, 0, 0, 0.1)
    if (p >= MORPH_OPEN) this.chime(t, idx, midi, 0.15 + 0.4 * smooth(p, MORPH_OPEN, 1), p)
  }

  /**
   * The lead-in motif carried on through the lock-in (`Song.leadMorph`): the same notes on the
   * same eighths, `q` 0 at bar 0 to 1 at bar 4. The lead-in's chime fades over bar 0 and a bit of
   * bar 1 while the warm resonant pulse under it swells and opens toward the full glowing lead
   * that takes the melody at bar 4.
   */
  private morphCarry(t: number, idx: number, midi: number, bar: number, step: number): void {
    const q = Math.min(1, (bar * 16 + step) / 62)
    const accent = step % 4 === 0 ? 1 : 0.82
    this.glowLead(t, midi, (0.3 + 0.32 * q) * accent, 1, 0.12 + 0.68 * q, 0.3 * q, 0.12 + 0.2 * q)
    const fade = 1 - smooth(q, 0, 0.35)
    if (fade > 0.02) this.chime(t, idx, midi, 0.55 * fade, 1)
  }

  /**
   * One shard of glass (`Song.shatter`): a brittle tick (a millisecond of noise in a band around
   * `hz`) and the pane's ring (three inharmonic partials), at `pan`, roofed at 9 kHz. With `rev`
   * it plays backwards: the ring swells up over `rev` seconds into the tick at `t`.
   */
  private glass(t: number, vel: number, hz: number, pan: number, ring: number, rev = 0): void {
    const bus = this.glassBus
    if (!bus) return
    const p = this.ac.createStereoPanner()
    p.pan.value = Math.max(-1, Math.min(1, pan))
    p.connect(bus)
    const nodes: AudioNode[] = [p]
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    const nz = this.noiseAt(t)
    const bp = this.biq("bandpass", Math.min(7500, hz), 2.2)
    const ng = this.g(0)
    ng.gain.setValueAtTime(0, t)
    ng.gain.linearRampToValueAtTime(vel * 0.9, t + 0.0004)
    ng.gain.setTargetAtTime(0, t + 0.0006, 0.0011)
    nz.connect(bp).connect(ng).connect(p)
    srcs.push(nz); nodes.push(nz, bp, ng); ends.push(t + 0.02)
    for (const [ratio, amp] of [[1, 1], [1.53, 0.55], [2.31, 0.3]] as const) {
      const o = this.osc("sine", Math.min(8600, hz * ratio))
      const g = this.g(0)
      const A = vel * 0.11 * amp
      if (rev > 0) {
        g.gain.setValueAtTime(1e-4, t - rev)
        g.gain.exponentialRampToValueAtTime(A, t)
        g.gain.setTargetAtTime(0, t, 0.004)
        o.start(t - rev)
        ends.push(t + 0.03)
      } else {
        const tau = Math.max(0.004, ring * (1.15 - 0.3 * ratio))
        g.gain.setValueAtTime(0, t)
        g.gain.linearRampToValueAtTime(A, t + 0.001)
        g.gain.setTargetAtTime(0, t + 0.001, tau)
        o.start(t)
        ends.push(t + tau * 7 + 0.01)
      }
      o.connect(g).connect(p)
      srcs.push(o); nodes.push(o, g)
    }
    this.own(nodes, srcs, ends)
    this.hit(FX)
  }

  /** A stress micro-crack: a fissure of three shards running 15 ms across the pane. */
  private crack(t: number, vel: number, pan: number): void {
    const hz = 3200 + this.rand() * 3000
    this.glass(t, vel, hz, pan, 0.05)
    this.glass(t + 0.006, vel * 0.6, hz * 1.27, pan + 0.12, 0.03)
    this.glass(t + 0.015, vel * 0.4, hz * 0.83, pan + 0.2, 0.025)
  }

  /** The shatter on bar 20's downbeat: one broad break, then 28 shards fanning left to right over 350 ms. */
  private shatter(t: number): void {
    const bus = this.glassBus
    if (!bus) return
    const nz = this.noiseAt(t)
    const hp = this.biq("highpass", 900, 0.7)
    const lp = this.biq("lowpass", 6500, 0.7)
    const g = this.g(0)
    g.gain.setValueAtTime(0, t)
    g.gain.linearRampToValueAtTime(0.32, t + 0.001)
    g.gain.setTargetAtTime(0, t + 0.002, 0.03)
    nz.connect(hp).connect(lp).connect(g).connect(bus)
    this.own([nz, hp, lp, g], [nz], t + 0.3)
    for (let i = 0; i < 28; i++) {
      const x = i / 27
      const at = t + 0.35 * Math.pow(x, 1.35) + (i ? this.rand() * 0.008 : 0)
      const pan = -0.9 + 1.8 * x + (this.rand() - 0.5) * 0.3
      this.glass(at, 1.4 * (1 - 0.6 * x) * (0.6 + 0.4 * this.rand()), 2400 + this.rand() * 5000, pan, 0.06 + this.rand() * 0.2)
    }
  }

  /**
   * The rewind, as the page's glass reverses (from `REWIND_AT` after bar 20's downbeat): shards
   * swelling backward and converging on the centre, a B major chord bending down like a stopping
   * tape through a low-pass closing 3.2 kHz to 180 Hz, the master's tape filter closing with it,
   * and at `REWIND_LOCK` one muted glass click as the pane locks, then silence.
   */
  private rewind(t0: number): void {
    const bus = this.glassBus
    if (!bus) return
    const a = t0 + REWIND_AT, z = t0 + REWIND_LOCK
    const lp = this.tapeLP, tg = this.tapeG
    if (lp && tg) {
      lp.frequency.setValueAtTime(20000, a)
      lp.frequency.exponentialRampToValueAtTime(3200, a + 0.3)
      lp.frequency.exponentialRampToValueAtTime(180, z)
      tg.gain.setValueAtTime(1, z)
      tg.gain.setTargetAtTime(0, z, 0.1)
    }
    for (let i = 0; i < 16; i++) {
      const x = i / 15
      const end = a + 0.35 + (z - 0.05 - a - 0.35) * Math.pow(x, 0.8)
      this.glass(end, 0.3 + 0.25 * x, 6800 - 4000 * x + (this.rand() - 0.5) * 500, (i % 2 ? 1 : -1) * 0.9 * (1 - x), 0, 0.3 + 0.6 * this.rand())
    }
    const out = this.g(0)
    out.gain.setValueAtTime(0, a)
    out.gain.linearRampToValueAtTime(0.07, a + 0.4)
    out.gain.setTargetAtTime(0, z - 0.15, 0.06)
    const flp = this.biq("lowpass", 3200, 1.2)
    flp.frequency.setValueAtTime(3200, a)
    flp.frequency.exponentialRampToValueAtTime(180, z)
    flp.connect(out).connect(bus)
    const nodes: AudioNode[] = [out, flp]
    const srcs: AudioScheduledSourceNode[] = []
    for (const m of [47, 54, 59, 63, 66]) {
      for (const c of [-8, 8]) {
        const f = mtof(m)
        const o = this.osc("sawtooth", f)
        o.detune.value = c
        o.frequency.setValueAtTime(f, a + 0.25)
        o.frequency.exponentialRampToValueAtTime(f * 0.55, z)
        const pn = this.ac.createStereoPanner()
        pn.pan.value = c < 0 ? -0.5 : 0.5
        o.connect(pn).connect(flp)
        o.start(a)
        srcs.push(o); nodes.push(o, pn)
      }
    }
    this.own(nodes, srcs, z + 0.5)
    // The lock: a muted glass click with a soft thump under it.
    this.glass(z, 0.5, 1800, 0, 0.02)
    const th = this.osc("sine", 140)
    th.frequency.setValueAtTime(140, z)
    th.frequency.exponentialRampToValueAtTime(70, z + 0.04)
    const tgn = this.g(0)
    tgn.gain.setValueAtTime(0, z)
    tgn.gain.linearRampToValueAtTime(0.18, z + 0.002)
    tgn.gain.setTargetAtTime(0, z + 0.003, 0.018)
    th.connect(tgn).connect(bus)
    th.start(z)
    this.own([th, tgn], [th], z + 0.2)
  }

  /**
   * The percussive lead of "Infinite Lives": a warm detuned saw pair (a chorus spread wider by
   * `bright`) over a hollow square, a woody 3 ms knock, then a resonant low-pass (Q 2.6) snapping
   * from 3.6 kHz down to 780 Hz in 85 ms, a -2.5 dB dip at 2.8 kHz, and a send into the
   * dotted-eighth ping-pong. Under 1.5 sixteenths it is a punchy stab; held, it settles and sings
   * with a slow vibrato that blooms after 150 ms, `from` sliding it in from another note. `open`
   * is how far the strike throws the filter: 0 the lead-in's warm resonant pulse, 1 the full lead.
   */
  private glowLead(t: number, midi: number, vel: number, len: number, open: number, bright: number, echo: number, from?: number): void {
    const bus = this.leadBus, echoIn = this.leadEcho
    if (!bus || !echoIn || vel <= 0) return
    const f = mtof(midi)
    const held = len >= 1.5
    const nodes: AudioNode[] = []
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    const peak = 700 + 2900 * open + 400 * bright
    // A high held note keeps its fundamental and first overtone inside the settled filter.
    const floor = Math.max(780 * (0.85 + 0.3 * open), f * 1.6)
    const lp = this.biq("lowpass", peak, 2.2 + 0.4 * open)
    lp.frequency.setValueAtTime(peak, t)
    lp.frequency.exponentialRampToValueAtTime(Math.min(peak, floor), t + 0.085)
    const dip = this.biq("peaking", PAD_DIP_HZ, 1.1)
    dip.gain.value = -2.5
    const vca = this.g(0)
    const A = vel * 0.95 * (1 + 0.15 * bright)
    vca.gain.setValueAtTime(0, t)
    vca.gain.linearRampToValueAtTime(A, t + 0.003)
    const end = held ? t + len * this.s16 : t
    if (held) {
      vca.gain.setTargetAtTime(A * 0.55, t + 0.003, 0.08)
      vca.gain.setTargetAtTime(0, end, 0.08)
    } else vca.gain.setTargetAtTime(0, t + 0.003, 0.06 + 0.05 * open)
    const stop = end + 0.6
    lp.connect(dip).connect(vca).connect(bus)
    const send = this.g(echo)
    vca.connect(send).connect(echoIn)
    nodes.push(lp, dip, vca, send)
    // The slow vibrato on held notes, in cents.
    const vib = this.g(0)
    nodes.push(vib)
    if (held) {
      const lfo = this.osc("sine", 5.1 + this.rand() * 0.4)
      vib.gain.setValueAtTime(0, t + 0.15)
      vib.gain.linearRampToValueAtTime(11, t + 0.45)
      lfo.connect(vib)
      lfo.start(t)
      srcs.push(lfo); nodes.push(lfo); ends.push(stop)
    }
    const w = 0.15 + 0.4 * bright
    for (const [type, cents, pan, lvl] of [["sawtooth", -7, -w, 0.34], ["sawtooth", 7, w, 0.34], ["square", 0, 0, 0.22]] as const) {
      const o = this.osc(type, f)
      o.detune.value = cents
      if (from !== undefined) {
        o.frequency.setValueAtTime(mtof(from), t)
        o.frequency.exponentialRampToValueAtTime(f, t + 0.07)
      }
      vib.connect(o.detune)
      const g = this.g(lvl)
      const p = this.ac.createStereoPanner()
      p.pan.value = pan
      o.connect(g).connect(p).connect(lp)
      o.start(t)
      srcs.push(o); nodes.push(o, g, p); ends.push(stop)
    }
    // The woody knock: a 3 ms band of noise around the second harmonic, before the filter's roof.
    const nz = this.noiseAt(t)
    const bp = this.biq("bandpass", Math.min(1500, Math.max(700, f * 2)), 1.4)
    const kg = this.g(0)
    kg.gain.setValueAtTime(vel * (0.3 + 0.15 * open), t)
    kg.gain.setTargetAtTime(0, t + 0.0005, 0.0012)
    nz.connect(bp).connect(kg).connect(dip)
    srcs.push(nz); nodes.push(nz, bp, kg); ends.push(t + 0.03)
    this.own(nodes, srcs, ends)
    this.hit(FX)
  }

  /** The lead-in motif's voice: the 303 itself, a synthwave brass stab, a neuro growl, or a chime. */
  private lead(t: number, idx: number, midi: number, vel: number, open: number): void {
    const style = this.song.lead
    if (style === "chime") { this.chime(t, idx, midi, vel, open); return }
    if (style === "acid") {
      // The 303 walks its own riff in: same voice, same filter, so bar 0 picks it up mid-phrase.
      const fx = this.song.motifFx ?? ""
      const len = this.song.motif.length
      const mine = fx[idx % len] ?? "x"
      const next = fx[(idx + 1) % len] ?? "x"
      const legato = next === "s" || next === "S"
      this.tbNote(t, midi, this.s16 * (legato ? 2.15 : 1.3), vel * 1.05, mine === "X" || mine === "S", mine === "s" || mine === "S", 0.05 + 0.3 * open, 1)
      return
    }
    const f = mtof(midi)
    const out = this.g(1)
    out.connect(this.stems[LEAD]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    let end: number
    if (style === "brass") {
      // Prophet brass: three detuned saws, a soft octave and a square sub through a resonant sweep.
      this.send(out, this.plateIn, 0.32, nodes)
      this.send(out, this.naveIn, 0.12, nodes)
      const lp = this.biq("lowpass", 600 + 3000 * open, 4)
      lp.frequency.setValueAtTime(600 + 3000 * open, t)
      lp.frequency.setTargetAtTime(420 + 700 * open, t + 0.01, 0.22)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(vel * 0.21, t + 0.008)
      g.gain.setTargetAtTime(vel * 0.12, t + 0.02, 0.2)
      g.gain.setTargetAtTime(0, t + this.s16 * 3, 0.12)
      lp.connect(g).connect(out)
      nodes.push(lp, g)
      const parts: readonly (readonly [OscillatorType, number, number, number])[] = [
        ["sawtooth", 1, -11, 1], ["sawtooth", 1, 0, 1], ["sawtooth", 1, 12, 1], ["sawtooth", 2, 4, 0.45], ["square", 0.5, 0, 0.6],
      ]
      for (const [type, mul, c, lvl] of parts) {
        const o = this.osc(type, f * mul)
        o.detune.value = c
        const og = this.g(lvl)
        o.connect(og).connect(lp)
        o.start(t)
        srcs.push(o); nodes.push(o, og)
      }
      end = t + this.s16 * 3 + 1
    } else {
      // Neuro growl: detuned saws an octave down, clipped, then two band-pass formants twisting "yoi".
      this.send(out, this.plateIn, 0.2, nodes)
      const dr = this.g(2.2)
      const sh = this.ac.createWaveShaper()
      sh.curve = SUB_CURVE
      const fa = this.biq("bandpass", 380, 5)
      fa.frequency.setValueAtTime(380, t)
      fa.frequency.exponentialRampToValueAtTime(1300, t + 0.09)
      fa.frequency.exponentialRampToValueAtTime(450, t + 0.32)
      const fb = this.biq("bandpass", 2300, 6)
      fb.frequency.setValueAtTime(2300, t)
      fb.frequency.exponentialRampToValueAtTime(800, t + 0.12)
      fb.frequency.exponentialRampToValueAtTime(1700, t + 0.32)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(vel * 1.4, t + 0.004)
      g.gain.setTargetAtTime(vel * 0.85, t + 0.02, 0.12)
      g.gain.setTargetAtTime(0, t + 0.3, 0.04)
      dr.connect(sh)
      sh.connect(fa).connect(g)
      sh.connect(fb).connect(g)
      g.connect(out)
      for (const c of [-17, 15]) {
        const o = this.osc("sawtooth", f / 2)
        o.detune.value = c
        o.connect(dr)
        o.start(t)
        srcs.push(o); nodes.push(o)
      }
      const s = this.osc("sine", f / 4)
      const sg = this.g(0)
      sg.gain.setValueAtTime(0, t)
      sg.gain.linearRampToValueAtTime(vel * 0.3, t + 0.004)
      sg.gain.setTargetAtTime(0, t + 0.25, 0.05)
      s.connect(sg).connect(out)
      s.start(t)
      srcs.push(s)
      nodes.push(dr, sh, fa, fb, g, sg, s)
      end = t + 0.7
    }
    this.own(nodes, srcs, end)
    this.hit(LEAD)
  }
  /** The cathedral finale chord: detuned saws and a sine octave under a slowly closing filter. */
  private pad(t: number, chord: readonly number[], vel: number, dur: number): void {
    const out = this.g(1)
    out.connect(this.stems[LEAD]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    this.send(out, this.naveIn, 0.4, nodes)
    const lp = this.biq("lowpass", 1400, 0.8)
    lp.frequency.setTargetAtTime(700, t + 0.3, dur / 2)
    const vca = this.g(0)
    vca.gain.setValueAtTime(0, t)
    vca.gain.setTargetAtTime(vel * 0.07, t, 0.05)
    vca.gain.setTargetAtTime(0, t + dur, dur * 0.35)
    lp.connect(vca).connect(out)
    nodes.push(lp, vca)
    for (const m of chord) {
      for (const c of [-7, 7]) {
        const o = this.osc("sawtooth", mtof(m))
        o.detune.value = c
        o.connect(lp)
        o.start(t)
        srcs.push(o); nodes.push(o)
      }
      const s = this.osc("sine", mtof(m - 12))
      s.connect(lp)
      s.start(t)
      srcs.push(s); nodes.push(s)
    }
    this.own(nodes, srcs, t + dur * 3)
    this.hit(LEAD)
  }

  private bassNote(t: number, midi: number, dur: number, vel: number, grit: number, glideTo?: number, wobble?: number, swell?: number): void {
    const hz = mtof(midi)
    for (const o of this.bassOscs) {
      o.frequency.setValueAtTime(hz, t)
      if (glideTo !== undefined) {
        o.frequency.setValueAtTime(hz, t + dur * 0.4)
        o.frequency.exponentialRampToValueAtTime(mtof(glideTo), t + dur * 0.75)
      }
    }
    const tone = this.song.bass
    const v = this.bassVCA.gain
    v.setTargetAtTime(vel, t, swell ?? 0.0035)
    if (swell === undefined) v.setTargetAtTime(vel * 0.7, t + 0.03, tone.decay)
    v.setTargetAtTime(0, t + Math.max(0.04, dur - 0.01), 0.035)
    this.sawG.gain.setTargetAtTime(tone.saw * Math.min(1, grit), t, 0.005)
    const lp = this.bassLP
    if (wobble) {
      // The neuro wobble: the Reese filter slammed open and shut on the grid while the note holds.
      const per = wobble * this.s16
      const g = Math.min(1.2, grit)
      const lo = 130 + 160 * g, hi = 520 + 2200 * g
      lp.Q.setTargetAtTime(7, t, 0.01)
      for (let x = 0; x < dur - 0.01; x += per) {
        lp.frequency.setTargetAtTime(hi, t + x, per * 0.1)
        lp.frequency.setTargetAtTime(lo, t + x + per * 0.45, per * 0.16)
      }
      const fa = this.formA, fb = this.formB, fn = this.formNotch
      if (fa && fb && fn) {
        // The twist: the formants cross on every period, alternating "yoi" and "wah", the notch roving.
        for (let x = 0, k = 0; x < dur - 0.01; x += per, k++) {
          const yoi = k % 2 === 0
          fa.frequency.setTargetAtTime(yoi ? 1250 : 900, t + x, per * 0.12)
          fa.frequency.setTargetAtTime(320, t + x + per * 0.5, per * 0.18)
          fb.frequency.setTargetAtTime(yoi ? 750 : 1100, t + x, per * 0.12)
          fb.frequency.setTargetAtTime(yoi ? 2500 : 1900, t + x + per * 0.5, per * 0.18)
          fn.frequency.setTargetAtTime(yoi ? 1900 : 600, t + x, per * 0.2)
        }
      }
    } else {
      lp.Q.setTargetAtTime(1.6, t, 0.01)
      lp.frequency.setTargetAtTime(240 + 1100 * grit, t, 0.004)
      lp.frequency.setTargetAtTime(150 + 500 * grit, t + 0.02, 0.18)
    }
    this.hit(SUB)
  }

  /** The return: the bass voice rises an octave into the verdict's root. */
  private subRise(t0: number, t1: number): void {
    const root = mtof(this.song.root)
    for (const o of this.bassOscs) {
      o.frequency.setValueAtTime(root / 2, t0)
      o.frequency.exponentialRampToValueAtTime(root, t1)
    }
    this.bassVCA.gain.setTargetAtTime(0.5, t0, (t1 - t0) / 3)
    this.sawG.gain.setTargetAtTime(this.song.bass.saw * 0.3, t0, 0.05)
    this.bassLP.Q.setTargetAtTime(1.6, t0, 0.01)
    this.bassLP.frequency.setTargetAtTime(200, t0, 0.05)
    this.bassLP.frequency.setTargetAtTime(900, t0 + 0.1, (t1 - t0) / 2)
  }
}

/* ================================================================== controllers */

const ZERO_METERS: StemLevels = { levels: [0, 0, 0, 0, 0, 0], hits: [0, 0, 0, 0, 0, 0], energy: 0 }

/** The page's shared AudioContext, resumed inside the caller's gesture (Safari and Chrome). */
function liveContext(): AudioContext | null {
  const ac = sfxContext()
  if (!ac) return null
  if (ac.state !== "running") void ac.resume().catch(() => {})
  return ac
}

/** Silence everything else that could be playing: this module's songs and solos, and the original three. */
function silenceOthers(except?: { stop(): void }): void {
  for (const other of [...live]) if (other !== except) other.stop()
  for (const s of [...solos]) s()
  stopAllVariations()
}

class Controller {
  readonly id: ExtraVariationId
  private engine: Engine | null = null
  private readonly cb: VariationCallbacks
  private readonly handle = { stop: (): void => this.stop() }

  constructor(id: ExtraVariationId, cb: VariationCallbacks) {
    this.id = id
    this.cb = cb
    // Render the choir ahead so it is ready by bar 8 (or instantly on a jump), and the drum bank by bar 0.
    if (typeof window !== "undefined") {
      void choirBuffer(id, "song")
      const studio = SONGS[id].studio
      if (studio) studioBankFor(studio)
    }
  }

  start(fromPhase: Phase = "leadin"): void {
    const ac = liveContext()
    if (!ac) return
    silenceOthers(this.handle)
    this.engine?.kill(true)
    const engine = new Engine(SONGS[this.id], ac, this.cb, true, () => {
      if (this.engine === engine) { this.engine = null; live.delete(this.handle) }
    })
    this.engine = engine
    live.add(this.handle)
    void choirBuffer(this.id, "song").then(buf => { if (!engine.dead) engine.choirBuf = buf })
    engine.begin(fromPhase)
  }

  jumpTo(phase: Phase): void {
    const e = this.engine
    if (!e || e.dead || e.phase === "idle") { this.start(phase); return }
    e.jump(phase)
  }

  stepLeadIn(): boolean {
    return this.engine?.stepLead() ?? false
  }

  release(): void {
    this.engine?.release()
  }

  stop(): void {
    this.engine?.kill(false)
    this.engine = null
    live.delete(this.handle)
  }

  readMeters(): StemLevels {
    return this.engine ? this.engine.meters() : ZERO_METERS
  }

  getPhase(): RequiemPhase {
    return this.engine?.phase ?? "idle"
  }
}

export function createExtraVariationController(
  id: ExtraVariationId,
  cb: VariationCallbacks = {},
): Omit<VariationController, "id"> & { readonly id: ExtraVariationId } {
  return new Controller(id, cb)
}

/** Play the variation's choir alone (about nine seconds, then the nave tail). Returns stop(). */
export function auditionExtraChoirSolo(id: ExtraVariationId): () => void {
  const ac = liveContext()
  if (!ac) return () => {}
  silenceOthers()

  const nodes: AudioNode[] = []
  const n = <T extends AudioNode>(node: T): T => { nodes.push(node); return node }
  const out = n(ac.createGain())
  out.gain.value = 0.9
  const comp = n(ac.createDynamicsCompressor())
  comp.threshold.value = -12
  comp.ratio.value = 2.5
  comp.connect(out).connect(ac.destination)
  const split = n(ac.createChannelSplitter(4))
  const m = n(ac.createChannelMerger(2))
  split.connect(m, 0, 0)
  split.connect(m, 2, 0)
  split.connect(m, 1, 1)
  split.connect(m, 3, 1)
  const dry = n(ac.createGain())
  dry.gain.value = 0.55
  m.connect(dry).connect(comp)
  const send = n(ac.createGain())
  send.gain.value = 0.95
  const hp = n(ac.createBiquadFilter())
  hp.type = "highpass"
  hp.frequency.value = 110
  const conv = n(ac.createConvolver())
  conv.normalize = false
  conv.buffer = naveIR(ac)
  const wet = n(ac.createGain())
  wet.gain.value = 0.85
  m.connect(send).connect(hp).connect(conv).connect(wet).connect(comp)

  let stopped = false
  let src: AudioBufferSourceNode | null = null
  let timer: ReturnType<typeof setTimeout> | null = null
  const stop = (): void => {
    if (stopped) return
    stopped = true
    solos.delete(stop)
    if (timer !== null) clearTimeout(timer)
    const t = ac.currentTime
    out.gain.setTargetAtTime(0, t, 0.08)
    if (src) { try { src.stop(t + 0.5) } catch { /* stopped */ } }
    setTimeout(() => { if (src) disconnect(src); for (const nd of nodes) disconnect(nd) }, 700)
  }
  solos.add(stop)
  void choirBuffer(id, "solo").then(buf => {
    if (stopped) return
    if (!buf) { stop(); return }
    src = ac.createBufferSource()
    src.buffer = buf
    src.connect(split)
    src.start(ac.currentTime + 0.05)
    timer = setTimeout(stop, (buf.duration + 7.5) * 1000)
  })
  return stop
}

export function stopAllExtraVariations(): void {
  for (const c of [...live]) c.stop()
  for (const s of [...solos]) s()
}

/** Loudness of one act of an offline render, for checking the arc without speakers. */
export interface ActLevel { act: string; rms: number; peak: number }

/**
 * Lab QA: render a whole variation offline at 48 kHz and report its levels act by act, so the
 * mix and the loudness arc can be checked without speakers. Not used by the page itself.
 */
export async function renderExtraVariationOffline(id: ExtraVariationId, from: Phase = "leadin"): Promise<{
  buffer: AudioBuffer
  choir: AudioBuffer | null
  peak: number
  rms: number
  nans: number
  acts: ActLevel[]
  /** Every act and gear change on the score clock (seconds into the render); the last is the teardown. */
  marks: { phase: RequiemPhase; bar: number; gear: Gear; t: number }[]
  choirMs: number
  renderMs: number
}> {
  const song = SONGS[id]
  const choir = await choirBuffer(id, "song")
  if (song.studio) await studioBankFor(song.studio).ready
  const s16 = 60 / song.meta.bpm / 4
  const seconds = (END_BAR - PHASE_START[from]) * 16 * s16 + TAIL_SECONDS
  const sr = 48000
  const oc = new OfflineAudioContext(2, Math.ceil(seconds * sr), sr)
  const engine = new Engine(song, oc, {}, false, () => {})
  engine.choirBuf = choir
  engine.begin(from)
  engine.runAll()
  const t0 = performance.now()
  const buffer = await oc.startRendering()
  const renderMs = performance.now() - t0
  let peak = 0, sum = 0, nans = 0
  const L = buffer.getChannelData(0), R = buffer.getChannelData(1)
  for (const d of [L, R]) {
    for (let i = 0; i < d.length; i++) {
      const x = d[i]!
      if (!Number.isFinite(x)) { nans++; continue }
      const a = Math.abs(x)
      if (a > peak) peak = a
      sum += x * x
    }
  }
  // The engine starts 80 ms in; bar b begins (b - first bar) bars later.
  const barDur = 16 * s16
  const at = (bar: number): number => Math.floor((0.08 + (bar - PHASE_START[from]) * barDur) * sr)
  const spans: readonly (readonly [string, number, number])[] = [
    ["leadin", -3, 0], ["lockin", 0, 4], ["2x", 4, 8], ["choir", 8, 12], ["storm", 12, 14],
    ["fury", 14, 16], ["overdrive", 16, 18], ["freeze", 18, 19], ["return", 19, 20], ["verdict", 20, 22],
  ]
  const acts: ActLevel[] = []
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
  return {
    buffer, choir, peak, rms: Math.sqrt(sum / (buffer.length * 2)), nans, acts, marks: engine.marks,
    choirMs: choirMs.get(`${id}:song`) ?? 0, renderMs,
  }
}
