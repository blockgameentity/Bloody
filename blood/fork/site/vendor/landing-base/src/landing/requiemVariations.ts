/**
 * The Requiem Audition Lab's three songs: dark, dancefloor-weight Requiem variations with a
 * Gregorian monk choir, synthesized from nothing but Web Audio (no samples).
 *
 * The arrangement (bars counted from the lock-in, 16 sixteenths a bar):
 *
 *   bars -3..-1  leadin      8th   the opening motif, one note per eighth, filter opening toward bar 0
 *   bars  0..3   lockin      1x    the dance groove: sidechained kick, syncopated sub, hat pocket
 *   bars  4..7   doubletime  2x    impact at bar 4, then double-time kick, 16th percussion, bass surge
 *   bars  8..11  choir       1/2x  (or 1/4x) the slam: bell toll, cavern snare, monk choir overhead
 *   bars 12..13  rain        1/2x  the storm gathers: thunderous drums, rolling taiko, the full choir
 *   bars 14..15  rain        2x    fury: double-time drums slam back in over the choir, octave bass
 *   bars 16..17  rain        2x    overdrive: 16th/32nd kick fills, cantors on top, siren, double bells,
 *                                  a white-noise storm cresting on bar 17 beat 4
 *   bar  18      freeze      still dry bus cut dead on beat 1, only the 8.6 s stone nave rings
 *   bar  19      return      1x    the vacuum: reverse cymbal, reverse impact, rising sub, inhaling
 *                                  choir, all sucked dead a 32nd before the verdict
 *   bars 20..21  verdict     1/4x  titanic boom, two bronze bells, the Picardy chord, the choir cadence
 *
 * The mix pumps: every kick ducks the sub and Reese deep and the synths, storm and choir -5.5 dB
 * (6 ms attack, about 110 ms release). In the choir acts the synths and Reese are carved around
 * 750 Hz so the monks sit in the middle of the mix.
 *
 * The rhythm section runs live on the shared page AudioContext with a lookahead scheduler. The
 * choir is rendered ahead on an OfflineAudioContext (cached per song) into a four-channel buffer
 * (low section L/R, high section L/R) and played locked to the bar grid, through the same live
 * 8.6 s stone-nave convolver, so the freeze can cut it dry while the nave tail rings on.
 *
 * IRON ABBEY runs the studio engine (`Song.studio`), voiced after Justice's Cross: drums are
 * pre-rendered by requiemDsp.ts into a stereo 48 kHz bank (oversampled synthesis, a baked 15-25 %
 * FET smash and a tucked gated stone room, velocity layers x round robins) and played one buffer
 * per hit with kick and open-hat chokes, a dB velocity curve and a micro-timed groove into a
 * lightly glued drum bus. The kick leads; the bass splits at 120 Hz: a mono phase-continuous sine
 * sub (an S-curve duck, 140 ms in 1x, 68 ms in 2x) and a wide five-voice Super-Reese with a crunchy
 * 0.8-3.5 kHz slap (BBD chorus, bounded tube drive, a mid-only 780 Hz pocket while the monks sing)
 * that pumps -8 dB against every kick. The nave and plate are 8x8 Hadamard FDN impulse responses,
 * the choir renders at 48 kHz in parallel chunks with an air shelf, and the master is a tilt EQ, a
 * sub-120 Hz mono-maker carrying the width arc, light slow-attack glue, a 4x soft clipper and a
 * -0.8 dBFS ceiling. Four hard-vacuum cuts suck all air out right before the drops.
 *
 * The monks: every chord tone is sung by 6 to 10 voices. Each voice is a band-limited glottal
 * pulse with its own cents offset (6 to 18), slow drift (two 0.2 to 0.6 Hz wanders), a 4.8 to 5.4 Hz
 * vibrato that only blooms after 350 ms of sustain, and a 0 to 45 ms late onset. Voices share
 * cascaded vocal tracts in three formant scales (0.94 / 1.00 / 1.06): a steep spectral tilt
 * (a two-pole low-pass near 700 Hz on top of the glottal source's own roll-off), a chest
 * resonance, three peaking formants that glide between vowels (OOOH, OHH, AHH, a hum, and the
 * /b/ /l/ /ɔː/ /d/ of "BLOOD"), and a high shelf that keeps them velvet rather than buzz.
 */
import { sfxContext } from "./bloodSfx"
import {
  boundedAsymCurve,
  buildFdnReverbIRs,
  buildStudioDrumBank,
  ceilingCurve,
  CURVE_PRE,
  type DrumVoiceId,
  duckCurve,
  duckEnvelope,
  type FdnReverbIRs,
  kneeClipCurve,
  layerFor,
  renderReesePhrase,
  type StudioDrumBank,
} from "./requiemDsp"
import type {
  BeatEvent,
  RequiemPhase,
  StemLevels,
  VariationCallbacks,
  VariationController,
  VariationId,
  VariationMeta,
} from "./requiemLabTypes"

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
/** Seconds of nave after the last bar before a finished song tears down. */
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

type SnareKind = "industrial" | "trap" | "break" | "cavern"
interface SnareTone {
  body: number
  bodyTau: number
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
}
const SNARES: Record<SnareKind, SnareTone> = {
  industrial: { body: 205, bodyTau: 0.06, noiseTau: 0.11, hp: 1200, lp: 4500, ring: [338, 587, 1130], ringTau: 0.05, clap: true, snap: 0.5, plate: 0.34, nave: 0.06, level: 0.85 },
  trap: { body: 198, bodyTau: 0.05, noiseTau: 0.085, hp: 1800, lp: 4500, ring: [412, 1020], ringTau: 0.03, clap: true, snap: 0.75, plate: 0.24, nave: 0.05, level: 0.85 },
  break: { body: 188, bodyTau: 0.065, noiseTau: 0.1, hp: 1300, lp: 4200, ring: [312, 1650], ringTau: 0.04, clap: false, snap: 0.6, plate: 0.3, nave: 0.05, level: 0.82 },
  cavern: { body: 182, bodyTau: 0.14, noiseTau: 0.3, hp: 1200, lp: 4500, ring: [296, 512, 873], ringTau: 0.12, clap: true, snap: 0.6, plate: 0.45, nave: 0.85, level: 1 },
}

interface KickTone { f0: number; f1: number; sweep: number; tau: number; click: number; drive: number }
interface BassTone {
  /** Detuned saw (Reese) level at full grit. */
  saw: number
  /** Pre-shaper drive: how much warm 2nd/3rd harmonic the sine sub grows. */
  drive: number
  /** Decay time constant while a note is held (808s fall, Reeses hold). */
  decay: number
  /** Low-pass on the harmonics: the part laptop speakers can actually play. */
  harmHz: number
  /** Drive into the Reese's shaper: how hard the detuned saws snarl. */
  reese: number
}

/** [sixteenth, midi, length in sixteenths, velocity?, glide-to midi?] */
type BassNote = readonly [number, number, number, number?, number?]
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
  bass?: readonly (readonly BassNote[])[]
  grit?: number
  acid?: boolean
  /** Filter wobble period in sixteenths on every held bass note (the neuro Reese). */
  wobble?: number
  snareTone?: SnareKind
  /** Studio songs: the bass notes are pre-rendered ZDF-ladder Reese stabs (the call and response). */
  stab?: boolean
}
/** Bars 12-13 are "rain", 14-15 "fury" (double time over the choir), 16-17 "apoc" (overdrive). */
type SectionKey = "lead" | "lock" | "dbl" | "choir" | "rain" | "fury" | "apoc"

interface Song {
  meta: VariationMeta
  kick: KickTone
  bass: BassTone
  snare: SnareKind
  rim: "metal" | "wood"
  lead: "pluck" | "bell" | "pulse"
  motif: readonly number[]
  clangHz: number
  bellHz: number
  root: number
  chord: readonly number[]
  choirGear: Gear
  rainGear: Gear
  sections: Record<SectionKey, Section>
  choir: readonly Line[]
  /** The studio engine: pre-rendered drum bank, split sub / Reese buses, FDN reverbs, loud master. */
  studio?: boolean
}

/** Sixteen sixteenths of bass from a note row and an accent row. */
function seq16(midis: readonly number[], accents: string): BassNote[] {
  return midis.map((m, i): BassNote => [i, m, 1, Math.max(0.45, velOf(accents[i]))])
}
/** A galloping EBM bass: three sixteenths after every kick. */
function gallop(notes: readonly number[], accents = "-oxo-oxo-oxo-oxo"): BassNote[] {
  const out: BassNote[] = []
  for (let s = 0; s < 16; s++) if (s % 4 !== 0) out.push([s, notes[s] ?? notes[0]!, 1, Math.max(0.5, velOf(accents[s]))])
  return out
}

/* ------------------------------------------------------------------ the choir score */

type Vowel = "u" | "o" | "a" | "m" | "blood"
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
}

function ph(at: number, len: number, v: Vowel, n: readonly Note[], o: { amp?: number; cut?: boolean; swell?: boolean } = {}): Phrase {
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

const ABBEY_CHOIR: readonly Line[] = [
  {
    // The sub-cathedral drone: oktavists on G1 under G2 and a quiet D3, humming, never moving far.
    seed: 11, glide: 0.15, vib: 7, spread: [5, 12], breath: 0.04,
    parts: [
      { off: 0, voices: 8, level: 0.9, stem: 0, width: 0.4 },
      { off: -12, voices: 6, level: 0.62, stem: 0, width: 0.2 },
      { off: 7, voices: 4, level: 0.4, stem: 0, width: 0.55 },
    ],
    phrases: [
      // Half a beat under the cantor, so bar 8 beat 1 is one voice alone over the slam.
      ph(0.5, 7.2, "m", [[0, 43]], { amp: 0.7 }),
      ph(8, 7.7, "u", [[0, 43]], { amp: 0.9 }),
      ph(16, 7.8, "o", [[0, 43]]),
      ph(24, 7.8, "o", [[0, 43], [4, 44], [6, 43]], { amp: 1.05 }),
      ph(32, 8, "o", [[0, 43]], { amp: 1.1, cut: true }),
      ph(44, 4, "u", [[0, 43]], { swell: true }),
    ],
  },
  {
    // The cantor: one voice alone on the downbeat of bar 8, the Phrygian melisma G, A flat, B flat,
    // A flat, G, F, G, with brighter formants so it sings straight through the 760 Hz pocket.
    seed: 13, glide: 0.12, vib: 26, spread: [0, 3], breath: 0.08, solo: true, tract: 1.12,
    parts: [{ off: 0, voices: 1, level: 1.3, stem: 1, width: 0 }],
    phrases: [
      ph(0, 7.6, "a", [[0, 55], [1.5, 56], [2.5, 58], [3.5, 56], [4.5, 55], [5.5, 53], [6.5, 55]], { amp: 1.15 }),
      ph(12, 3.8, "o", [[0, 56], [1, 58], [2, 56], [3, 55]]),
      ph(16, 3.8, "a", [[0, 55], [1, 56], [2, 58], [3, 60]], { amp: 1.1 }),
    ],
  },
  {
    // Bars 14 to 17: the cantor an octave higher, climbing G4 to a D5 shout over the brotherhood.
    seed: 15, glide: 0.11, vib: 24, spread: [0, 3], breath: 0.06, solo: true, tract: 1.14,
    parts: [{ off: 0, voices: 1, level: 1.2, stem: 1, width: 0 }],
    phrases: [
      ph(24, 7.6, "a", [[0, 67], [1, 68], [1.5, 70], [2.5, 68], [3.5, 67], [4.5, 65], [5.5, 67], [6.5, 68]]),
      ph(32, 8, "a", [[0, 70], [1, 72], [2, 70], [3, 68], [4, 70], [5, 72], [6, 74], [7, 74]], { amp: 1.15, cut: true }),
    ],
  },
  {
    // The brotherhood answers: BLOO-OOD in unison on G3, G2 and the G1 oktavists.
    seed: 14, glide: 0.05, vib: 15, spread: [6, 16], breath: 0.05,
    parts: [
      { off: 0, voices: 8, level: 1.05, stem: 1, width: 0.7 },
      { off: -12, voices: 6, level: 0.8, stem: 0, width: 0.45 },
      { off: -24, voices: 4, level: 0.45, stem: 0, width: 0.25 },
    ],
    phrases: [
      ph(8, 3.9, "blood", [[0, 55]], { amp: 1.15 }),
      ph(20, 3.9, "blood", [[0, 55], [2, 53]], { amp: 1.1 }),
      ph(24, 5.8, "blood", [[0, 55], [3, 56], [4, 55]], { amp: 1.15 }),
      ph(30, 1.9, "blood", [[0, 53]], { amp: 1.1 }),
      ph(32, 3.8, "blood", [[0, 56], [2, 55]], { amp: 1.2 }),
      ph(36, 4, "blood", [[0, 55]], { amp: 1.3, cut: true }),
    ],
  },
  {
    // The verdict: G major, the Picardy third (B3) blooming over the open fifths, tenors on top.
    seed: 12, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -24, voices: 7, level: 0.5, stem: 0, width: 0.25 },
      { off: -12, voices: 8, level: 0.85, stem: 0, width: 0.45 },
      { off: -5, voices: 7, level: 0.7, stem: 1, width: 0.6 },
      { off: 0, voices: 7, level: 0.75, stem: 1, width: 0.7 },
      { off: 4, voices: 7, level: 0.62, stem: 1, width: 0.85 },
      { off: 12, voices: 5, level: 0.42, stem: 1, width: 0.95 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 55]], { amp: 1.3 }), ph(52, 8, "o", [[0, 55]], { amp: 1.15 })],
  },
]

const DIES_CHOIR: readonly Line[] = [
  {
    // Basso profondo: the Dies Irae an octave down, with oktavists under it.
    seed: 21, glide: 0.045, vib: 11, spread: [6, 14], breath: 0.06,
    parts: [
      { off: 0, voices: 10, level: 0.95, stem: 0, width: 0.4 },
      { off: -12, voices: 8, level: 0.46, stem: 0, width: 0.2 },
    ],
    phrases: [
      ph(0, 5.8, "u", [[0, 41], [1, 40], [2, 41], [3, 38], [4, 40], [5, 36]]),
      ph(6, 1.9, "blood", [[0, 38]]),
      ph(8, 7.8, "m", [[0, 38]], { amp: 0.55 }),
      ph(16, 7.8, "o", [[0, 41], [1, 40], [2, 41], [3, 38], [4, 40], [5, 36], [6, 38]], { amp: 1.1 }),
      ph(24, 5.8, "a", [[0, 45], [1, 43], [2, 41], [3, 43], [4, 40], [5, 38]], { amp: 1.15 }),
      ph(30, 1.9, "blood", [[0, 38]], { amp: 1.2 }),
      ph(32, 3.8, "blood", [[0, 41]], { amp: 1.25 }),
      ph(36, 4, "blood", [[0, 38]], { amp: 1.3, cut: true }),
      ph(44, 4, "a", [[0, 33], [2, 38]], { swell: true }),
    ],
  },
  {
    // The baritones answer high, in organum a fourth below themselves.
    seed: 22, glide: 0.04, vib: 17, spread: [6, 18], breath: 0.05,
    parts: [
      { off: 0, voices: 9, level: 0.8, stem: 1, width: 0.75 },
      { off: -5, voices: 7, level: 0.5, stem: 1, width: 0.6 },
    ],
    phrases: [
      ph(8, 2.9, "u", [[0, 53], [1, 52], [2, 53]]),
      ph(11, 2.9, "a", [[0, 50], [1, 52], [2, 48]]),
      ph(14, 1.9, "blood", [[0, 50]]),
      ph(16, 7.8, "o", [[0, 53], [1, 52], [2, 53], [3, 50], [4, 52], [5, 48], [6, 50]], { amp: 1.05 }),
      ph(24, 5.8, "a", [[0, 57], [1, 55], [2, 53], [3, 55], [4, 52], [5, 50]], { amp: 1.1 }),
      ph(30, 1.9, "blood", [[0, 50]], { amp: 1.15 }),
      ph(32, 3.8, "blood", [[0, 53]], { amp: 1.2 }),
      ph(36, 4, "blood", [[0, 50]], { amp: 1.25, cut: true }),
      ph(44, 4, "u", [[0, 45], [2, 50]], { swell: true }),
    ],
  },
  // The Dies Irae answer an octave over the baritones, rising to D5 at the peak.
  cantors(24, [
    ph(24, 5.8, "a", [[0, 69], [1, 67], [2, 65], [3, 67], [4, 64], [5, 62]], { amp: 0.9 }),
    ph(30, 1.9, "blood", [[0, 62]]),
    ph(32, 3.8, "a", [[0, 65], [1, 64], [2, 65], [3, 69]], { amp: 1.05 }),
    ph(36, 4, "blood", [[0, 74]], { amp: 1.2, cut: true }),
  ]),
  {
    // D major at the verdict.
    seed: 23, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -24, voices: 6, level: 0.42, stem: 0, width: 0.2 },
      { off: -12, voices: 8, level: 0.85, stem: 0, width: 0.35 },
      { off: -5, voices: 7, level: 0.7, stem: 0, width: 0.5 },
      { off: 0, voices: 8, level: 0.8, stem: 1, width: 0.65 },
      { off: 4, voices: 7, level: 0.72, stem: 1, width: 0.8 },
      { off: 7, voices: 7, level: 0.62, stem: 1, width: 0.85 },
      { off: 12, voices: 5, level: 0.4, stem: 1, width: 0.95 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 50]], { amp: 1.3 }), ph(52, 8, "o", [[0, 50]], { amp: 1.15 })],
  },
]

const CATACOMB_CHOIR: readonly Line[] = [
  {
    // The ison: C2 + G2, held, breathing only between phrases.
    seed: 31, glide: 0.15, vib: 7, spread: [5, 12], breath: 0.04,
    parts: [
      { off: 0, voices: 10, level: 0.9, stem: 0, width: 0.4 },
      { off: 7, voices: 8, level: 0.55, stem: 0, width: 0.55 },
    ],
    phrases: [
      ph(0, 7.7, "u", [[0, 36]], { amp: 0.85 }),
      ph(8, 7.7, "m", [[0, 36]], { amp: 0.9 }),
      ph(16, 7.8, "o", [[0, 36]]),
      ph(24, 7.8, "o", [[0, 36]], { amp: 1.05 }),
      ph(32, 8, "o", [[0, 36]], { amp: 1.1, cut: true }),
      ph(44, 4, "u", [[0, 36]], { swell: true }),
    ],
  },
  {
    // The cantor: one monk, long gliding melismas on the Phrygian second.
    seed: 32, glide: 0.13, vib: 26, spread: [0, 3], breath: 0.07, solo: true,
    parts: [{ off: 0, voices: 1, level: 1.1, stem: 1, width: 0 }],
    phrases: [
      ph(2, 5.6, "a", [[0, 48], [1.5, 49], [2.5, 51], [3.5, 49], [4.5, 48]]),
      ph(8, 3.8, "o", [[0, 49], [1, 51], [2, 49], [3, 48]]),
      ph(16, 7.6, "a", [[0, 51], [1, 53], [2, 55], [3, 53], [4, 51], [5, 49], [6, 48]], { amp: 1.1 }),
    ],
  },
  {
    // Bars 14 to 17: the cantor leaps an octave, melisma climbing C4 to C5 over the brotherhood.
    seed: 35, glide: 0.11, vib: 24, spread: [0, 3], breath: 0.06, solo: true, tract: 1.1,
    parts: [{ off: 0, voices: 1, level: 1.15, stem: 1, width: 0 }],
    phrases: [
      ph(24, 7.6, "a", [[0, 60], [1, 61], [1.5, 63], [2.5, 65], [3.5, 63], [4.5, 61], [5.5, 60], [6.5, 61]]),
      ph(32, 8, "a", [[0, 63], [1, 65], [2, 67], [3, 68], [4, 67], [5, 68], [6, 70], [7, 72]], { amp: 1.15, cut: true }),
    ],
  },
  {
    // The brotherhood joins in unison on BLOOD, oktavists a whole two octaves under.
    seed: 33, glide: 0.05, vib: 15, spread: [6, 16], breath: 0.05,
    parts: [
      { off: 0, voices: 10, level: 0.85, stem: 1, width: 0.7 },
      { off: -12, voices: 8, level: 0.62, stem: 0, width: 0.45 },
      { off: -24, voices: 6, level: 0.4, stem: 0, width: 0.25 },
    ],
    phrases: [
      ph(12, 3.9, "blood", [[0, 48]]),
      ph(24, 5.8, "blood", [[0, 48], [3, 49], [4, 48]], { amp: 1.15 }),
      ph(30, 1.9, "blood", [[0, 46]], { amp: 1.1 }),
      ph(32, 3.8, "blood", [[0, 49], [2, 48]], { amp: 1.2 }),
      ph(36, 4, "blood", [[0, 48]], { amp: 1.3, cut: true }),
    ],
  },
  {
    // C major at the verdict.
    seed: 34, glide: 0.05, vib: 14, spread: [6, 15], breath: 0.05,
    parts: [
      { off: -12, voices: 9, level: 0.9, stem: 0, width: 0.35 },
      { off: -5, voices: 7, level: 0.7, stem: 0, width: 0.5 },
      { off: 0, voices: 8, level: 0.8, stem: 1, width: 0.65 },
      { off: 4, voices: 7, level: 0.7, stem: 1, width: 0.8 },
      { off: 7, voices: 6, level: 0.6, stem: 1, width: 0.85 },
      { off: 12, voices: 5, level: 0.4, stem: 1, width: 0.95 },
    ],
    phrases: [ph(48, 4, "blood", [[0, 48]], { amp: 1.3 }), ph(52, 8, "o", [[0, 48]], { amp: 1.15 })],
  },
]
/* ------------------------------------------------------------------ the three songs */

const IRON_ABBEY: Song = {
  meta: {
    id: "iron-abbey",
    name: "IRON ABBEY",
    bpm: 128,
    key: "G Phrygian",
    tagline: "A Berlin warehouse EBM banger forged in a cloister.",
    grooveSummary:
      "An 8th-note lead-in that starts as the page's dark sub click and wakes into a snarling metallic Reese pluck, then a pumping four-on-the-floor warehouse kick over a galloping, snarling acid-Reese sub with iron-anvil offbeat clanks. Bar 4 detonates into 2x: kick on every eighth, 16th rims and a screaming acid surge. Bar 8 slams to 1/2x with a cavern snare. Bars 14 to 17 bring the double kick back under the brotherhood, then a 16th-note machine-gun overdrive into dead silence.",
    choirName: "Sub Oktavist and Solo Cantor",
    choirSummary:
      "Oktavists hum an unbroken drone on G1, G2 and D3 as one solo cantor enters alone on the half-time drop, gliding through the Phrygian melisma G, A flat, B flat, A flat, G, F, G; the dark brotherhood roars BLOOD back in an 8.6 s stone nave, the cantor soars an octave higher through the overdrive, and a G major chord closes it.",
    pageFxSummary:
      "Gunmetal scanlines lock to the kick at bar 0, the page strobes rust-red on the 2x shift, drops to candlelit stone for the solo cantor, then blood rain floods the nave and the overdrive shakes it apart.",
    verdictTitle: "BLOOD RUNS DEEP",
    verdictSub: "ZERO UNSAFE · COMPILED",
    grooveLabels: ["KICK", "ACID REESE", "CLAP", "HATS", "PLUCK", "ANVIL"],
    choirLabels: ["OKTAVISTS", "CANTOR", "NAVE", "KICK", "SUB", "BELL"],
  },
  kick: { f0: 182, f1: 42, sweep: 0.032, tau: 0.13, click: 0.42, drive: 1.9 },
  bass: { saw: 0.7, drive: 2.4, decay: 2, harmHz: 560, reese: 3.2 },
  snare: "industrial",
  rim: "metal",
  lead: "pluck",
  motif: [55, 56, 55, 53, 55, 62, 58, 56],
  clangHz: 311,
  bellHz: 196,
  root: 31,
  chord: [43, 50, 55, 59, 62],
  choirGear: "1/2x",
  rainGear: "1/2x",
  sections: {
    lead: { lead: ["x.x.x.x.x.x.x.x."], bass: [[[0, 31, 3, 0.36]], [[0, 31, 3, 0.42]], [[0, 31, 3, 0.48], [8, 31, 3, 0.4]]] },
    lock: {
      kick: ["X...X...X...X...", "X...X...X...X...", "X...X...X...X...", "X...X...X...X.o."],
      snare: ["....X.......X..."],
      rim: ["...o.......o..o.", "...o...o...o...."],
      hat: ["-o.o-o.o-o.o-o.o"],
      ohat: ["..x...x...x...x."],
      clang: ["..-...-...-...-.", "..-...-...-...o."],
      lead: ["x..o..x...o.x...", "x..o..x.....o..."],
      // Staccato French-electro funk: G1 <-> G2 octave jumps between the kicks, B flat and A flat
      // pickups, the F -> F sharp turnaround.
      bass: [
        gallop([31, 31, 43, 31, 31, 31, 43, 43, 31, 31, 43, 31, 31, 34, 43, 46]),
        gallop([31, 31, 43, 31, 31, 43, 31, 43, 31, 31, 43, 31, 31, 32, 44, 32]),
        gallop([31, 31, 43, 31, 31, 31, 43, 43, 31, 31, 43, 31, 31, 34, 43, 41]),
        gallop([31, 31, 43, 31, 31, 43, 31, 43, 31, 32, 44, 32, 31, 29, 41, 30]),
      ],
      grit: 0.75,
    },
    dbl: {
      kick: ["X.x.X.x.X.x.X.x."],
      snare: ["..X...X...X...X."],
      hat: ["oxoxoxoxoxoxoxox"],
      ohat: ["...............o", "................"],
      rim: ["...x..x....x.x..", ".x.x...x..x...x."],
      clang: ["..o...o...o...o.", "..o...o...o.o.o."],
      bass: [
        seq16([31, 31, 43, 31, 32, 31, 43, 31, 31, 31, 43, 31, 29, 31, 44, 43], "XoxoXoxoXoxoXoxx"),
        seq16([31, 31, 43, 31, 32, 31, 43, 31, 31, 43, 31, 46, 44, 43, 32, 31], "XoxoXoxoXoxXxoxo"),
      ],
      grit: 0.9,
      acid: true,
    },
    choir: {
      kick: ["X..............."],
      snare: ["........X......."],
      ohat: ["............-..."],
      // The liturgy's call and response: no drone under the oktavists and the cantor. The Reese only
      // answers in their breathing gaps, a savage Phrygian A flat 1 -> G1 stab.
      bass: [[], [[12, 32, 4, 0.95, 31]], [], [[10, 32, 6, 0.95, 31]]],
      grit: 0.95,
      stab: true,
      snareTone: "cavern",
    },
    rain: {
      kick: ["X.....x...x.....", "X.....x...X..o.."],
      snare: ["........X......."],
      taiko: ["x..-..-...-.-.x.", "x..-..-...-.-xx-"],
      hat: ["-.o.-.o.-.o.-.o."],
      rim: ["...-.......-...."],
      bass: [
        [[0, 31, 2], [2, 31, 2], [4, 43, 2], [6, 31, 2], [8, 31, 2], [10, 31, 2], [12, 43, 2], [14, 32, 2]],
        [[0, 31, 2], [2, 31, 2], [4, 43, 2], [6, 31, 2], [8, 32, 2], [10, 31, 2], [12, 29, 2], [14, 30, 2]],
      ],
      grit: 0.5,
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.x.X.x.X.x.X.x.", "X.x.X.x.X.x.X.xx"],
      snare: ["....X..o....X...", "....X..o....X.rr"],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["..x...x...x...x."],
      rim: [".-x-.-x-.-x-.-x-"],
      clang: ["..o...o...o...o."],
      taiko: ["x.......x.......", "x.......x...x.x."],
      bass: [
        seq16([31, 43, 31, 43, 32, 44, 31, 43, 31, 43, 31, 43, 29, 41, 30, 42], "XoxoXoxoXoxoXoxo"),
        seq16([31, 43, 31, 43, 32, 44, 31, 43, 34, 46, 32, 44, 31, 43, 32, 44], "XoxoXoxoXoxoXoxX"),
      ],
      grit: 1,
      acid: true,
    },
    apoc: {
      kick: ["X.xxX.xxX.xxX.xx", "XxxxXxxxXxxxXrrr"],
      snare: ["....X.......X.X.", "................"],
      hat: ["xxxxxxxxxxxxxxxx"],
      ohat: ["..x...x...x...x."],
      rim: ["-x-x-x-x-x-x-x-x"],
      clang: ["..o...o...o...o.", "o.o.o.o.o.o.o.o."],
      taiko: ["X...X...X...X...", "X...X...X...XxXx"],
      bass: [
        seq16([31, 43, 31, 43, 32, 44, 32, 44, 31, 43, 31, 43, 34, 46, 34, 46], "XxXxXxXxXxXxXxXx"),
        seq16([31, 43, 32, 44, 34, 46, 35, 47, 36, 48, 37, 49, 38, 50, 39, 51], "XxXxXxXxXxXxXXXX"),
      ],
      grit: 1.2,
      acid: true,
    },
  },
  choir: ABBEY_CHOIR,
  studio: true,
}

const DIES_IRAE: Song = {
  meta: {
    id: "dies-irae",
    name: "DIES IRAE",
    bpm: 134,
    key: "D minor (Dorian)",
    tagline: "A hypnotic Justice-grade dark-electro mass for the dancefloor.",
    grooveSummary:
      "The Dies Irae rings out as a venomous distorted saw-bell on 8ths, then a pumping four-on-the-floor kick drives a massive gliding 808 while the hook keeps chanting. Bar 4 shifts to 2x: razor 16th and triplet hats and 808 octave pulses. Bar 8 drops to 1/4x with colossal 808 slams. Bars 14 to 17 are a nuclear breakbeat and 808 climax under the full mass.",
    choirName: "Dies Irae Basso Profondo Mass",
    choirSummary:
      "A rumbling basso profondo section with oktavists sings the Dies Irae plainchant (F, E, F, D, E, C, D) on OOOH and BLOOD, answered by a haunting high baritone choir in organum and, through the climax, tenors soaring to D5 under a tolling D bell.",
    pageFxSummary:
      "An ash-grey vignette breathes with the 808, the hats flicker the grid at 2x, every quarter-time slam cracks the page like a bell, and the verdict stamps in liturgical red.",
    verdictTitle: "WRITTEN IN BLOOD",
    verdictSub: "ALL SYSTEMS CONFIRMED",
    grooveLabels: ["KICK", "808", "CLAP", "HATS", "SAW BELL", "IMPACT"],
    choirLabels: ["BASSO", "BARITONES", "NAVE", "SLAM", "808", "BELL"],
  },
  kick: { f0: 180, f1: 45, sweep: 0.028, tau: 0.1, click: 0.5, drive: 1.6 },
  bass: { saw: 0, drive: 2.9, decay: 0.55, harmHz: 420, reese: 1 },
  snare: "trap",
  rim: "metal",
  lead: "bell",
  motif: [65, 64, 65, 62, 64, 60, 62, 62],
  clangHz: 293,
  bellHz: 146.83,
  root: 26,
  chord: [38, 45, 50, 54, 57],
  choirGear: "1/4x",
  rainGear: "1/2x",
  sections: {
    lead: { lead: ["x.x.x.x.x.x.x.x."], bass: [[[0, 26, 3, 0.4]], [[0, 26, 3, 0.45]], [[0, 26, 3, 0.5], [8, 26, 3, 0.42]]] },
    lock: {
      kick: ["X...X...X...X...", "X...X...X...X..o"],
      snare: ["....X.......X..."],
      rim: ["..............x.", "......x.......x."],
      hat: ["-.x.-.x.-.x.-.x.", "-.x.-.x.-.x.-.rx"],
      lead: ["x..x..x...x.x...", "x..x..x...x.x.x."],
      bass: [
        [[2, 26, 2], [6, 38, 1, 0.7], [7, 26, 1, 0.6], [10, 26, 2], [14, 29, 2, 0.85, 26]],
        [[2, 26, 2], [6, 38, 1, 0.7], [7, 26, 1, 0.6], [10, 33, 2], [13, 31, 1, 0.6], [14, 24, 2, 0.85, 26]],
      ],
      grit: 0,
    },
    dbl: {
      kick: ["X.x.X.x.X.x.X.x.", "X.x.X.x.X.x.X.xx"],
      snare: ["..X...X...X...X."],
      hat: ["xorxxoxrxorxxorr"],
      rim: [".-...-.-.-...-.-"],
      bass: [
        [[0, 26, 2], [2, 38, 2], [4, 26, 2], [6, 38, 2], [8, 29, 2], [10, 41, 2], [12, 26, 2], [14, 38, 2]],
        [[0, 26, 2], [2, 38, 2], [4, 26, 2], [6, 38, 2], [8, 33, 2], [10, 45, 2], [12, 31, 2], [14, 43, 2]],
      ],
      grit: 0,
    },
    choir: {
      kick: ["X..............."],
      snare: ["................", "........X......."],
      hat: ["-...-...-...-..."],
      bass: [[[0, 26, 16, 0.95]], [[0, 26, 12, 0.9], [12, 26, 4, 0.7, 24]]],
      snareTone: "cavern",
    },
    rain: {
      kick: ["X.........X.....", "X......x..X....."],
      snare: ["........X......."],
      taiko: ["....-.......-.x.", "....-...-.-.x-x-"],
      hat: ["x.x.x.x.x.x.xrx.", "x.x.x.x.xrx.xrxr"],
      rim: ["..............-."],
      bass: [[[0, 26, 6], [6, 26, 4], [10, 29, 6]], [[0, 26, 6], [6, 33, 4, 0.85, 31], [10, 26, 6]]],
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.x.X.xxX.x.X.x.", "X.x.X.x.X.xxX.rr"],
      snare: ["....X..x....X...", "....X..x....X.rr"],
      hat: ["xorxxoxrxorxxorr"],
      ohat: ["......x.......x."],
      rim: [".-.-.-.-.-.-.-.-"],
      bass: [
        [[0, 26, 2], [2, 38, 2], [4, 26, 2], [6, 38, 2, 0.85, 36], [8, 29, 2], [10, 41, 2], [12, 24, 2], [14, 36, 2, 0.9, 38]],
        [[0, 26, 2], [2, 38, 2], [4, 26, 2], [6, 38, 2], [8, 33, 2], [10, 45, 2], [12, 31, 2, 0.9, 29], [14, 43, 2, 0.95, 38]],
      ],
      grit: 0,
    },
    apoc: {
      kick: ["X.xxX.xxX.xxX.xx", "XxxxXxxxXxxxXrrr"],
      snare: ["....X..r....X.rr", "................"],
      hat: ["xrxrxrxrxrxrxrxr", "rrrrrrrrrrrrrrrr"],
      ohat: ["..x...x...x...x."],
      rim: ["-x-x-x-x-x-x-x-x"],
      taiko: ["X.......X.......", "X...X...X...XxXx"],
      bass: [
        [[0, 26, 1], [1, 38, 1], [2, 26, 1], [3, 38, 1], [4, 29, 1], [5, 41, 1], [6, 29, 1], [7, 41, 1], [8, 31, 1], [9, 43, 1], [10, 31, 1], [11, 43, 1], [12, 33, 1], [13, 45, 1], [14, 33, 1], [15, 45, 1]],
        [[0, 26, 2], [2, 38, 2], [4, 29, 2], [6, 41, 2], [8, 31, 2], [10, 43, 2], [12, 33, 4, 1, 45]],
      ],
      grit: 0,
    },
  },
  choir: DIES_CHOIR,
}

const CATACOMB: Song = {
  meta: {
    id: "catacomb",
    name: "CATACOMB",
    bpm: 130,
    key: "C Phrygian",
    tagline: "A neuro-garage UK bassline monster under the crypt.",
    grooveSummary:
      "A subtle 8th-note sub-pulse lead-in, then a pumping four-to-the-floor kick with crispy 2-step rims, ghost snares and shuffled hats over a filthy, head-snapping Reese sub. Bar 4 shifts to 2x: a 2-step flurry and a 16th bass arp. Bar 8 drops to 1/4x with colossal taiko. Bars 14 to 17 unleash a wobbling Reese and a taiko barrage under the brotherhood.",
    choirName: "Byzantine Ison and Solo Cantor",
    choirSummary:
      "A deep unbroken ison of humming monks on C2 and G2 holds beneath one echoing cantor gliding through slow Phrygian melismas (C, D flat, E flat, D flat, C); the brotherhood joins in unison on BLOOD with oktavists two octaves down while the cantor leaps an octave into the climax.",
    pageFxSummary:
      "Sub-bass pressure bends the page, 2-step flurries flicker the code panes, the taiko booms dim everything to a single candle for the cantor, then the brotherhood floods it red.",
    verdictTitle: "BLOOD",
    verdictSub: "SAFE TO THE METAL",
    grooveLabels: ["KICK", "REESE", "2-STEP", "SHAKERS", "PULSE", "CLANG"],
    choirLabels: ["ISON", "CANTOR", "NAVE", "TAIKO", "SUB", "BELL"],
  },
  kick: { f0: 178, f1: 43, sweep: 0.034, tau: 0.11, click: 0.45, drive: 1.7 },
  bass: { saw: 0.5, drive: 2.1, decay: 1.2, harmHz: 380, reese: 2.8 },
  snare: "break",
  rim: "wood",
  lead: "pulse",
  motif: [48, 49, 51, 49, 48, 43, 44, 43],
  clangHz: 277,
  bellHz: 130.81,
  root: 36,
  chord: [36, 43, 48, 52, 55],
  choirGear: "1/4x",
  rainGear: "1/2x",
  sections: {
    lead: { lead: ["x.x.x.x.x.x.x.x."], bass: [[[0, 36, 3, 0.36]], [[0, 36, 3, 0.42]], [[0, 36, 3, 0.48], [8, 36, 3, 0.4]]] },
    lock: {
      kick: ["X...X...X...X...", "X...X...X...X..-"],
      snare: ["....X..-.-..X..-", "....X..-....X.-."],
      rim: ["...x..-....x.-..", "...x.-...x....-."],
      hat: ["..o.-..o..o.-..o"],
      shaker: ["-.-.-.-.-.-.-.-.", "-.-.-.-.-.-.-.--"],
      clang: ["................", "..............o."],
      lead: ["x...........o...", "x.....o........."],
      bass: [
        [[2, 36, 2], [5, 36, 1, 0.65], [6, 48, 2, 0.8], [10, 36, 2], [13, 39, 1, 0.65], [14, 36, 2]],
        [[2, 36, 2], [5, 36, 1, 0.65], [6, 48, 2, 0.8], [10, 32, 2, 0.85, 31], [13, 31, 1, 0.65], [14, 29, 2]],
      ],
      grit: 0.5,
    },
    dbl: {
      kick: ["X..x..x.X.x...x.", "X..x....X..x..xX"],
      snare: ["..X.-.X...X.-.X.", "..X...X.-.X.-.X-"],
      hat: ["xoxoxoxoxoxoxoxo"],
      ohat: ["...............x", ".......x........"],
      shaker: ["o-o-o-o-o-o-o-o-"],
      rim: [".-.x.-...-.x.-..", "...x.-.x...x...."],
      clang: ["................", ".............o.."],
      bass: [
        seq16([36, 48, 43, 48, 39, 48, 43, 48, 36, 48, 44, 48, 37, 49, 44, 49], "XoxoxoxoXoxoxoxo"),
        seq16([36, 48, 43, 48, 39, 48, 43, 48, 32, 44, 39, 44, 31, 43, 38, 43], "XoxoxoxoXoxoxoxx"),
      ],
      grit: 0.6,
    },
    choir: {
      kick: ["X..............."],
      taiko: ["X.......o.......", "X..............."],
      snare: ["................", "........X......."],
      bass: [[[0, 36, 16, 0.9]], [[0, 36, 16, 0.9]], [[0, 36, 16, 0.9]], [[0, 37, 8, 0.85], [8, 36, 8, 0.85]]],
      grit: 0.15,
      snareTone: "cavern",
    },
    rain: {
      kick: ["X.....x...x.....", "X.....x...x...-."],
      taiko: ["X.....X..-.-..o.", "X.....X..-.-.xox"],
      snare: ["........X......."],
      hat: ["..-...-...-...-."],
      rim: ["...-..-....-..-."],
      shaker: ["-.-.-.-.-.-.-.-."],
      bass: [
        [[0, 36, 4], [4, 36, 2], [6, 48, 2], [8, 37, 4], [12, 32, 4]],
        [[0, 36, 4], [4, 36, 2], [6, 48, 2], [8, 32, 4], [12, 31, 2], [14, 29, 2]],
      ],
      grit: 0.5,
      wobble: 2,
      snareTone: "cavern",
    },
    fury: {
      kick: ["X.x.X.x.X.x.X.x.", "X.x.X.x.X.x.X.xx"],
      snare: ["..X.-.X...X.-.X.", "..X.-.X.-.X.-.Xr"],
      hat: ["xoxoxoxoxoxoxoxo"],
      rim: [".-.x.-.x.-.x.-.x"],
      shaker: ["o-o-o-o-o-o-o-o-"],
      taiko: ["X.......X.......", "X.......X...x.x."],
      bass: [
        [[0, 36, 4], [4, 48, 2], [6, 36, 2], [8, 37, 4], [12, 32, 4]],
        [[0, 36, 4], [4, 48, 2], [6, 36, 2], [8, 31, 4], [12, 29, 4, 0.95, 36]],
      ],
      grit: 0.9,
      wobble: 1.5,
    },
    apoc: {
      kick: ["X.xxX.xxX.xxX.xx", "XxxxXxxxXxxxXrrr"],
      snare: ["..X.-.X...X.-.Xr", "................"],
      hat: ["xxxxxxxxxxxxxxxx"],
      rim: ["-x-x-x-x-x-x-x-x"],
      shaker: ["oooooooooooooooo"],
      taiko: ["X...X...X...X...", "X.X.X.X.X.X.XxXx"],
      bass: [
        [[0, 36, 8], [8, 32, 8]],
        [[0, 31, 8], [8, 36, 8, 1, 48]],
      ],
      grit: 1.1,
      wobble: 1,
    },
  },
  choir: CATACOMB_CHOIR,
}
const SONGS: Record<VariationId, Song> = { "iron-abbey": IRON_ABBEY, "dies-irae": DIES_IRAE, catacomb: CATACOMB }

export const VARIATIONS: readonly VariationMeta[] = [IRON_ABBEY.meta, DIES_IRAE.meta, CATACOMB.meta]

export function getVariationMeta(id: VariationId): VariationMeta {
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
/** Studio songs render the monks at 48 kHz: their consonants and the air shelf need the top octave. */
const STUDIO_CHOIR_SR = 48000
/** Pitch-curve resolution: fine enough for 5 Hz vibrato and 15 ms portamento. */
const CURVE_HZ = 200

interface VowelShape { f: readonly [number, number, number]; tilt: number }
/** Dark bass/baritone formants (Hz at tract scale 1) and the tilt low-pass under each. */
const VOWELS: Record<"u" | "o" | "a" | "m" | "b" | "l" | "aw" | "ah" | "d", VowelShape> = {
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
  }
  if (ph.cut) p.setTargetAtTime(0, cutAt, 0.006)
  else p.setTargetAtTime(0, on + len - 0.06, 0.11 + r() * 0.08)
}

/**
 * Every monk of one line: voices, their tracts, their breath. A parallel render passes `origin`
 * (seconds of the song before this context's time zero), `pick` (which monks this context sings;
 * every monk still draws from the line's random stream, so the performance is the same however the
 * line is split) and `breathOn` (the breath belongs to one chunk).
 */
function renderLine(oc: BaseAudioContext, line: Line, beat: number, stems: readonly AudioNode[], wave: PeriodicWave, noise: AudioBuffer, end: number, origin = 0, pick: ((vi: number) => boolean) | null = null, breathOn = true): void {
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
      const bank = !pick || pick(vi) ? bankFor(part.stem, solo ? 0 : vi % 3) : null
      const sign = r() < 0.5 ? -1 : 1
      const cents = solo ? (r() * 2 - 1) * line.spread[1] : sign * (line.spread[0] + r() * (line.spread[1] - line.spread[0]))
      const vibHz = 4.8 + r() * 0.6
      const vibDepth = line.vib * (0.75 + r() * 0.5)
      const a1 = 2.5 + r() * 3.5, f1 = 0.2 + r() * 0.4, p1 = r() * Math.PI * 2
      const a2 = 1.5 + r() * 2.5, f2 = 0.2 + r() * 0.4, p2 = r() * Math.PI * 2
      const level = (part.level * (0.82 + r() * 0.18)) / Math.sqrt(part.voices)

      const osc = oc.createOscillator()
      osc.setPeriodicWave(wave)
      kRate(osc.frequency)
      const g = oc.createGain()
      g.gain.value = 0
      if (bank) osc.connect(g).connect(bank.input)

      // Onsets, moves and the pitch curve are computed in song time (so a parallel chunk does the
      // same float arithmetic as a single render); only the scheduling below shifts by `origin`.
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
        envelope(g.gain, p, on - origin, len, level, (p.at + p.len) * beat - origin, r)
        tStart = Math.min(tStart, on)
        tEnd = Math.max(tEnd, on + len)
      }

      // The whole pitch line as one frequency curve, computed here rather than as audio-rate
      // detune (which costs the renderer an exp2 per sample per monk): the melody with its
      // portamento, the monk's own offset, two slow drifts, and a vibrato that blooms only after
      // 350 ms of sustain and is pulled back for a moment on every melisma note.
      const t0 = Math.max(0, tStart - 0.1)
      const t1 = Math.min(end + origin - 0.05, tEnd + 0.9)
      const count = Math.max(2, Math.ceil((t1 - t0) * CURVE_HZ) + 1)
      const hz = new Float32Array(count)
      const dt = 1 / CURVE_HZ
      let oi = 0, mi = -1, vph = r() * Math.PI * 2, lastMove = -1
      let pitch = moves[0]![1], target = pitch, k = 1
      if (!bank) continue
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
        const bloom = since < 0.35 ? 0 : Math.min(1, (since - 0.35) / 0.7)
        const fresh = lastMove < 0 ? 1 : Math.min(1, 0.35 + Math.max(0, t - lastMove) / 0.45)
        vph += 2 * Math.PI * (vibHz + 0.12 * Math.sin(t * 0.9 + p1)) * dt
        const c = cents + a1 * Math.sin(2 * Math.PI * f1 * t + p1) + a2 * Math.sin(2 * Math.PI * f2 * t + p2) + vibDepth * bloom * fresh * Math.sin(vph)
        hz[i] = Math.pow(2, pitch + c / 1200)
      }
      osc.frequency.setValueCurveAtTime(hz, t0 - origin, (count - 1) * dt)
      osc.start(t0 - origin)
      osc.stop(t1 + 0.02 - origin)
    }
  }

  // The tracts move together through each syllable (at the section's mean onset).
  for (const b of banks.values()) {
    for (const p of phrases) {
      const t = p.at * beat - origin + 0.02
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
        shapeAt(b, t - 0.04, VOWELS[p.v], 0.05)
      }
    }
  }

  // Breath: a soft aspirated onset, the /b/ puff, and the breathy /d/ release into the nave.
  if (breathOn && line.breath > 0) {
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
      const t = p.at * beat - origin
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
      }
    }
    src.start(0, origin % noise.duration)
    src.stop(end)
  }
}

/** Most monks one OfflineAudioContext sings: the line splits into chunks that render in parallel. */
const MONKS_PER_CHUNK = 14

/** The highest of `want` and the fallback that this engine accepts for an OfflineAudioContext. */
function choirRate(want: number): number {
  try { void new OfflineAudioContext(1, 1, want); return want }
  catch { return CHOIR_SR_FALLBACK }
}

/** One chunk of the choir: a four-channel (low L/R, high L/R) OfflineAudioContext of `seconds`. */
function renderChunk(line: Line, beat: number, sr: number, seconds: number, origin: number, pick: ((vi: number) => boolean) | null, breathOn: boolean): Promise<AudioBuffer> {
  const oc = new OfflineAudioContext(4, Math.max(1, Math.ceil(seconds * sr)), sr)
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
  renderLine(oc, line, beat, stems, wave, noise, seconds, origin, pick, breathOn)
  return oc.startRendering()
}

/**
 * The whole choir: every line split into chunks of at most 14 monks, each chunk its own
 * OfflineAudioContext spanning only its line's active window. Engines render offline contexts on
 * their own threads, so the chunks run in parallel (48 kHz in about the time one line took at
 * 16 kHz). Each chunk starts on a 128-frame boundary so k-rate automation lands where a single
 * render would put it; the chunks sum into one buffer, normalised to a 0.72 peak.
 */
function renderLines(lines: readonly Line[], bpm: number, sr = CHOIR_SR): Promise<AudioBuffer> {
  const beat = 60 / bpm
  let last = 0
  for (const l of lines) for (const p of l.phrases) last = Math.max(last, (p.at + p.len) * beat)
  const end = last + 1.6
  const rate = choirRate(sr)
  const total = Math.ceil(end * rate)
  const jobs: Promise<{ buf: AudioBuffer; at: number }>[] = []
  for (const line of lines) {
    if (line.phrases.length === 0) continue
    let first = Infinity, lineEnd = 0
    for (const p of line.phrases) { first = Math.min(first, p.at * beat); lineEnd = Math.max(lineEnd, (p.at + p.len) * beat) }
    // A quarter second of lead room covers the breath, the glide-in and the pitch curve's pre-roll.
    const at = Math.max(0, Math.floor(((first - 0.25) * rate) / 128) * 128)
    const origin = at / rate
    const seconds = Math.min(end, lineEnd + 1.6) - origin
    let voices = 0
    for (const part of line.parts) voices += part.voices
    const K = Math.max(1, Math.ceil(voices / MONKS_PER_CHUNK))
    for (let k = 0; k < K; k++) {
      const pick = K === 1 ? null : (vi: number): boolean => Math.floor((vi * K) / voices) === k
      jobs.push(renderChunk(line, beat, rate, seconds, origin, pick, k === 0).then(buf => ({ buf, at })))
    }
  }
  return Promise.all(jobs).then(parts => {
    const out = new Float32Array(4 * total)
    for (const { buf, at } of parts) {
      for (let c = 0; c < 4; c++) {
        const d = buf.getChannelData(c)
        const o = c * total + at
        const n = Math.min(d.length, total - at)
        for (let i = 0; i < n; i++) out[o + i]! += d[i]!
      }
    }
    let peak = 0
    for (let i = 0; i < out.length; i++) { const a = Math.abs(out[i]!); if (a > peak) peak = a }
    const k = peak > 1e-6 ? 0.72 / peak : 1
    const buf = new AudioBuffer({ numberOfChannels: 4, length: total, sampleRate: rate })
    for (let c = 0; c < 4; c++) {
      const ch = out.subarray(c * total, (c + 1) * total)
      for (let i = 0; i < total; i++) ch[i]! *= k
      buf.copyToChannel(ch, c)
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

function choirBuffer(id: VariationId, which: "song" | "solo"): Promise<AudioBuffer | null> {
  const key = `${id}:${which}`
  const hit = choirCache.get(key)
  if (hit) return hit
  if (typeof OfflineAudioContext === "undefined") return Promise.resolve(null)
  const song = SONGS[id]
  const t0 = performance.now()
  const made = renderLines(which === "song" ? song.choir : soloLines(song.choir), song.meta.bpm, song.studio ? STUDIO_CHOIR_SR : CHOIR_SR)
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

/* ================================================================== the studio assets */

/** IRON ABBEY's drum tunings: the G1 kick, a 205 Hz Linn-style snare head, the E flat 4 anvil, the D2 taiko. */
const STUDIO_DRUMS = { kickHz: 49, snareHz: 205, anvilHz: 311.1, taikoHz: 73.4 } as const

let studioBank: StudioDrumBank | null = null
const studioIRs = new Map<number, FdnReverbIRs>()
const duckEnvs = new Map<number, [AudioBuffer, AudioBuffer, AudioBuffer, AudioBuffer]>()
const stabBufs = new Map<string, AudioBuffer>()

/** The shared, progressively filled drum bank (kick and hats land first; the rest follow in about 0.3 s). */
function studioBankFor(ac: BaseAudioContext | null): StudioDrumBank {
  return (studioBank ??= buildStudioDrumBank(ac, STUDIO_DRUMS))
}

/** The FDN nave and plate at a context's rate (a convolver insists on a matching rate). */
function studioIRsFor(ac: BaseAudioContext | null, sr = ac?.sampleRate ?? 48000): FdnReverbIRs {
  let irs = studioIRs.get(sr)
  if (!irs) { irs = buildFdnReverbIRs(ac, sr); studioIRs.set(sr, irs) }
  return irs
}

function monoBuffer(ac: BaseAudioContext, data: Float32Array<ArrayBuffer>): AudioBuffer {
  const b = ac.createBuffer(1, data.length, ac.sampleRate)
  b.copyToChannel(data, 0)
  return b
}

/**
 * The sidechain shapes. The sub: a 68 ms S-curve in 2x (held 10 ms under the kick body, back well
 * before the next eighth), 140 ms in 1x and half time so the kick's tail and the sub never smear
 * into one 49 Hz wall. The French-house pump: 120 ms of elastic recovery in 1x and half time, 80 ms in 2x.
 */
function duckEnvsFor(ac: BaseAudioContext): [AudioBuffer, AudioBuffer, AudioBuffer, AudioBuffer] {
  let e = duckEnvs.get(ac.sampleRate)
  if (!e) {
    const sr = ac.sampleRate
    const a = new Float32Array(Math.ceil(0.07 * sr))
    const a1 = new Float32Array(Math.ceil(0.142 * sr))
    const b = new Float32Array(Math.ceil(0.122 * sr))
    const c = new Float32Array(Math.ceil(0.082 * sr))
    duckEnvelope(a, sr, 2, 10, 68)
    duckEnvelope(a1, sr, 2, 30, 140)
    duckEnvelope(b, sr, 2, 8, 120)
    duckEnvelope(c, sr, 1.5, 5, 80)
    e = [monoBuffer(ac, a), monoBuffer(ac, a1), monoBuffer(ac, b), monoBuffer(ac, c)]
    duckEnvs.set(sr, e)
  }
  return e
}

/** A pre-rendered ZDF-ladder Super-Reese stab (48 kHz stereo, context-independent), cached per note. */
function stabBuffer(ac: BaseAudioContext | null, midi: number, glideTo: number | undefined, dur: number, vel: number, grit: number): AudioBuffer {
  const key = `${midi}:${glideTo ?? "-"}:${dur.toFixed(4)}:${vel}:${grit}`
  let b = stabBufs.get(key)
  if (!b) {
    const sr = 48000
    const n = Math.ceil((dur + 0.06) * sr)
    const L = new Float32Array(n), R = new Float32Array(n)
    renderReesePhrase(L, R, n, [{ at: 0, dur, midi, vel, glideTo }], grit, 0x5eed + midi)
    b = typeof AudioBuffer === "function" ? new AudioBuffer({ numberOfChannels: 2, length: n, sampleRate: sr }) : ac!.createBuffer(2, n, sr)
    b.copyToChannel(L, 0)
    b.copyToChannel(R, 1)
    stabBufs.set(key, b)
  }
  return b
}

/** Start the studio bank, the 48 kHz FDN responses and the Reese stabs off the click path (a dev-lab page load). */
function prewarmStudio(song: Song): void {
  studioBankFor(null)
  if (typeof setTimeout !== "function") return
  setTimeout(() => {
    studioIRsFor(null, 48000)
    const s16 = 60 / song.meta.bpm / 4
    for (const sec of Object.values(song.sections)) {
      if (!sec.stab || !sec.bass) continue
      for (const bar of sec.bass) for (const nt of bar) stabBuffer(null, nt[1], nt[4], nt[2] * s16, nt[3] ?? 0.85, Math.min(1.2, sec.grit ?? 0))
    }
  }, 0)
}

/** Per-voice playback level into the stems (the bank lands every hit at -1 dBFS). */
const DRUM_LEVEL: Record<DrumVoiceId, number> = {
  kick: 1, kickFury: 0.92, kickApoc: 0.88, snare: 0.72, cavern: 0.92, clap: 0.72,
  hatC: 0.56, hatO: 0.6, crash: 0.5, anvil: 0.24, taiko: 0.78, rim: 0.34,
}
/** Velocity range (dB at vel 0): 30 for the drums; the hats keep 16 so their 16ths still dance. */
const VEL_RANGE: Record<DrumVoiceId, number> = {
  kick: 30, kickFury: 30, kickApoc: 30, snare: 30, cavern: 30, clap: 30,
  hatC: 16, hatO: 16, crash: 30, anvil: 30, taiko: 30, rim: 30,
}
const DRUM_SLOT: Record<DrumVoiceId, number> = {
  kick: 0, kickFury: 1, kickApoc: 2, snare: 3, cavern: 4, clap: 5, hatC: 6, hatO: 7, crash: 8, anvil: 9, taiko: 10, rim: 11,
}
/** The logarithmic velocity curve: gain_dB = -range (1 - vel)^1.3, so a 0.3 ghost sits about -19 dB at range 30. */
function velDb(vel: number, range = 30): number {
  const v = Math.max(0, Math.min(1, vel))
  return Math.pow(10, (-range * Math.pow(1 - v, 1.3)) / 20)
}
/** Fold a bass note down under 100 Hz for the mono sub (G2 at 98 Hz stays; A flat 2 drops to A flat 1). */
function subFold(hz: number): number {
  let f = hz
  while (f > 100) f /= 2
  return f
}

/** The stereo width arc on the master's side channel, per act. */
function widthOf(phase: Phase, bar: number): number {
  switch (phase) {
    case "leadin": return 0.15 + 0.2 * Math.max(0, Math.min(1, (bar + 3) / 3))
    case "lockin": return 0.45
    case "doubletime": return 0.8
    case "choir": return 0.95
    case "rain": return bar >= 14 ? 1.05 : 0.95
    case "freeze": return 1.05
    case "return": return 0
    case "verdict": return 1.15
  }
}
/** Studio dry-bus level per act (the master's clipper does the rest of the loudness). */
const STUDIO_SCENE: Record<Phase, number> = { leadin: 0.6, lockin: 0.84, doubletime: 1.1, choir: 1, rain: 0.95, freeze: 1, return: 0.95, verdict: 1.02 }
const STUDIO_SCENE_FURY = 1.12
const STUDIO_SCENE_APOC = 1
/** Drive into the master's 4x soft clipper (knee at -2.8 dBFS). */
const MASTER_DRIVE = 0.62
/** The studio's split-bass stem level (the other songs use STEM_LEVEL's 0.82): kick-led, like Justice. */
const STUDIO_BASS_LEVEL = 0.5
/** The studio kick stem's lift over STEM_LEVEL: the stomp leads the mix. */
const STUDIO_KICK_LIFT = 1.2

/* ================================================================== the live engine */

const KICK = 0, SUB = 1, SNARE = 2, HAT = 3, LEAD = 4, FX = 5, CLOW = 6, CHIGH = 7, NAVE = 8
const STEM_LEVEL = [0.9, 0.82, 0.7, 0.55, 0.6, 0.6] as const
const GROOVE_ROWS = [KICK, SUB, SNARE, HAT, LEAD, FX] as const
const CHOIR_ROWS = [CLOW, CHIGH, NAVE, KICK, SUB, FX] as const
/** Dry-bus level per act; the rain rises again at bar 14 (fury) and through bars 16-17 (overdrive). */
const SCENE: Record<Phase, number> = { leadin: 0.6, lockin: 0.66, doubletime: 0.86, choir: 0.82, rain: 0.82, freeze: 1, return: 0.95, verdict: 1.05 }
const SCENE_FURY = 1.06
/** The overdrive's straight sixteenth hat accents (studio). */
const HAT_ACCENT = [1, 0.7, 0.9, 0.72] as const
const SCENE_APOC = 1.22
/** The nave's return; at the freeze it drops with the dry cut so the void is a void, then swells back. */
const NAVE_LEVEL = 0.85
const NAVE_FROZEN = 0.2
const PLATE_LEVEL = 0.45

let meterScratch: Float32Array<ArrayBuffer> | null = null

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
/** The studio brass stab's drive: the bounded asymmetric curve, hot (g = 2). */
const BRASS_CURVE = boundedAsymCurve(4097, 2)
/** Asymmetric: grows a 2nd harmonic (warmth) as well as the 3rd (bite). */
const SUB_CURVE = shapeCurve(2048, x => Math.tanh(1.8 * (x + 0.28 * x * x)) / Math.tanh(1.8 * 1.28))

interface HitRec { nodes: AudioNode[]; srcs: AudioScheduledSourceNode[] }
/** One bank hit still ringing, so the next kick (or closed hat) can choke it. */
interface BankVoice { src: AudioBufferSourceNode; g: GainNode; t: number }
/** IRON ABBEY's studio graph. */
interface StudioRig {
  /** Every drum stem lands here: 12 ms glue, then a 4x pre-scaled soft clip. */
  drumBus: GainNode
  /** The master's side gain: the stereo width arc. */
  width: GainNode
  /** -5.5 dB at 780 Hz on the Reese's mid channel only, while the monks sing. */
  midCarve: BiquadFilterNode
  subOsc: OscillatorNode
  /** The Reese bus after its drive: the chorus input, where the pre-rendered stabs enter. */
  midPost: GainNode
  /** Sidechain sums: the sub's 68 ms S-curve, and the French-house pumps (Reese, synths, choir, nave). */
  subDuck: GainNode
  pumps: GainNode[]
  env68: AudioBuffer
  env140: AudioBuffer
  /** The pump's recovery: 120 ms in 1x and half time, 80 ms in 2x. */
  pump1x: AudioBuffer
  pump2x: AudioBuffer
  /** The Reese's crunch: an 800 Hz..3.5 kHz distorted slap layer with its own staccato gate. */
  biteVCA: GainNode
}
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
  private readonly noise: AudioBuffer
  private readonly activity: Float32Array
  private readonly hitCount = new Float64Array(9)
  private readonly meterOut: StemLevels = { levels: [0, 0, 0, 0, 0, 0], hits: [0, 0, 0, 0, 0, 0], energy: 0 }
  /** IRON ABBEY's studio graph (null for the other songs). */
  private readonly rig: StudioRig | null
  /** Everything dry except the choir: the hard-vacuum cuts choke this, so only the monks breathe. */
  private readonly vac: GainNode
  private readonly reeseVCA: GainNode | null
  /** The pre-rendered drum bank (studio songs); voices missing while it fills fall back to live synthesis. */
  bank: StudioDrumBank | null = null
  private lastKick: BankVoice | null = null
  private lastOpenHat: BankVoice | null = null
  private readonly rr = new Uint32Array(12)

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
    const studio = song.studio === true

    const n = <T extends AudioNode>(node: T): T => { this.nodes.push(node); return node }
    const gain = (v: number): GainNode => { const g = n(ac.createGain()); g.gain.value = v; return g }
    const mono = (v: number): GainNode => { const g = gain(v); g.channelCount = 1; g.channelCountMode = "explicit"; return g }
    const analyser = (): AnalyserNode => { const a = n(ac.createAnalyser()); a.fftSize = 256; return a }
    const biq = (type: BiquadFilterType, hz: number, q = 0.7071, db = 0): BiquadFilterNode => {
      const b = n(ac.createBiquadFilter())
      b.type = type
      b.frequency.value = hz
      b.Q.value = q
      b.gain.value = db
      return b
    }
    const shaper = (curve: Float32Array<ArrayBuffer>, os: OverSampleType): WaveShaperNode => {
      const w = n(ac.createWaveShaper())
      w.curve = curve
      w.oversample = os
      return w
    }
    /** Stereo -> mono mid (L + R) / 2 and side (L - R) / 2. */
    const msSplit = (src: AudioNode): { mid: GainNode; side: GainNode } => {
      const sp = n(ac.createChannelSplitter(2))
      src.connect(sp)
      const mid = mono(0.5), side = mono(0.5), inv = mono(-1)
      sp.connect(mid, 0)
      sp.connect(mid, 1)
      sp.connect(side, 0)
      sp.connect(inv, 1)
      inv.connect(side)
      return { mid, side }
    }
    /** Mono mid and side back to stereo: L = M + S, R = M - S. */
    const msJoin = (mid: AudioNode, side: AudioNode, dest: AudioNode): void => {
      const m = n(ac.createChannelMerger(2))
      const l = mono(1), r = mono(1), si = mono(-1)
      mid.connect(l)
      side.connect(l)
      mid.connect(r)
      side.connect(si).connect(r)
      l.connect(m, 0, 0)
      r.connect(m, 0, 1)
      m.connect(dest)
    }

    this.mix = gain(1)
    let width: GainNode | null = null
    if (studio) {
      // The commercial master: 30 Hz Butterworth high-pass, a tilt (+1.5 dB at 65 Hz, -1.5 dB at
      // 280 Hz, +1.8 dB at 3.5 kHz), a mono-maker under 120 Hz with the width arc on the sides,
      // light slow-attack glue (1.6:1 from -6 dB, 25 ms, 120 ms: about 1.5 dB, so transients
      // punch through), a 4x soft clipper from -2.8 dBFS, and a hard -0.8 dBFS ceiling with no
      // resampling filter to overshoot it.
      const hp = biq("highpass", 30)
      const low = biq("lowshelf", 65, 0.7071, 1.5)
      const mud = biq("peaking", 280, 0.8, -1.5)
      const air = biq("highshelf", 3500, 0.7071, 1.8)
      this.mix.connect(hp).connect(low).connect(mud).connect(air)
      const { mid, side } = msSplit(air)
      width = mono(widthOf("leadin", -3))
      // Three Butterworth sections at 140 Hz on the side: -17 dB by 100 Hz, so the low end is one point.
      side.connect(biq("highpass", 140)).connect(biq("highpass", 140)).connect(biq("highpass", 140)).connect(width)
      const glue = gain(1)
      msJoin(mid, width, glue)
      const comp = n(ac.createDynamicsCompressor())
      comp.threshold.value = -6
      comp.knee.value = 6
      comp.ratio.value = 1.6
      comp.attack.value = 0.025
      comp.release.value = 0.12
      const drive = gain(MASTER_DRIVE * CURVE_PRE)
      const clip = shaper(kneeClipCurve(4097, 0.724, 0.9), "4x")
      const ceiling = shaper(ceilingCurve(8193, 0.912), "none")
      this.out = gain(1)
      glue.connect(comp).connect(drive).connect(clip).connect(ceiling).connect(this.out).connect(ac.destination)
    } else {
      // Master: sub clarity high-pass, glue compression, warm soft clip.
      const hp = n(ac.createBiquadFilter())
      hp.type = "highpass"
      hp.frequency.value = 28
      hp.Q.value = 0.7
      const comp = n(ac.createDynamicsCompressor())
      comp.threshold.value = -12
      comp.knee.value = 10
      comp.ratio.value = 2.4
      comp.attack.value = 0.006
      comp.release.value = 0.2
      const pre = gain(0.5)
      const sh = n(ac.createWaveShaper())
      sh.curve = MASTER_CURVE
      sh.oversample = "2x"
      this.out = gain(0.76)
      this.mix.connect(hp).connect(comp).connect(pre).connect(sh).connect(this.out).connect(ac.destination)
    }
    this.aOut = analyser()
    this.out.connect(this.aOut)

    // The dry bus is what the freeze cuts; the nave and plate keep ringing. The scene gain stages
    // the arc so each act is louder than the last and the overdrive is the loudest thing in it.
    this.dry = gain(1)
    this.scene = gain(studio ? STUDIO_SCENE.leadin : SCENE.leadin)
    this.dry.connect(this.scene).connect(this.mix)
    this.vac = studio ? gain(1) : this.dry
    if (studio) this.vac.connect(this.dry)

    // Studio sidechain sums: each is a shaper turning summed duck envelopes into -depth on a gain.
    const duckSum = (target: AudioParam, depth: number): GainNode => {
      const sum = mono(1)
      sum.connect(shaper(duckCurve(1025, depth), "none")).connect(target)
      return sum
    }
    const pumps: GainNode[] = []

    const irs = studio ? studioIRsFor(ac) : null
    this.naveIn = gain(1)
    const naveHP = n(ac.createBiquadFilter())
    naveHP.type = "highpass"
    // The FDN nave has its 130 Hz high-pass and 320 Hz scoop baked in; this only guards rumble.
    naveHP.frequency.value = studio ? 40 : 110
    const nave = n(ac.createConvolver())
    nave.normalize = false
    nave.buffer = irs ? irs.nave : naveIR(ac)
    const naveOut = gain(NAVE_LEVEL)
    this.naveOut = naveOut
    if (studio) {
      const naveDuck = gain(1)
      pumps.push(duckSum(naveDuck.gain, 0.29))
      this.naveIn.connect(naveHP).connect(nave).connect(naveDuck).connect(naveOut).connect(this.mix)
    } else {
      this.naveIn.connect(naveHP).connect(nave).connect(naveOut).connect(this.mix)
    }

    this.plateIn = gain(1)
    const plate = n(ac.createConvolver())
    plate.normalize = false
    plate.buffer = irs ? irs.plate : plateIR(ac)
    const plateOut = gain(PLATE_LEVEL)
    this.plateOut = plateOut
    this.plateIn.connect(plate).connect(plateOut).connect(this.mix)

    // Sidechain: the sub and Reese duck deep under every kick, the synths and choir breathe.
    this.duckG = gain(1)
    this.duckG.connect(this.vac)
    this.pumpG = gain(1)
    this.pumpG.connect(this.vac)
    // The synths and stabs breathe -8 dB against every kick.
    if (studio) pumps.push(duckSum(this.pumpG.gain, 0.6))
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

    // The studio drum bus: light glue (2:1 from -8 dB, 22 ms attack: about 1.5 to 2 dB on the
    // body while the attacks sail through), then a 4x pre-scaled soft clip that only catches overs.
    let drumBus: GainNode | null = null
    if (studio) {
      drumBus = gain(1)
      const glue = n(ac.createDynamicsCompressor())
      glue.threshold.value = -8
      glue.knee.value = 8
      glue.ratio.value = 2
      glue.attack.value = 0.022
      glue.release.value = 0.15
      const pre = gain(CURVE_PRE)
      const clip = shaper(kneeClipCurve(4097, 0.86, 0.99), "4x")
      drumBus.connect(glue).connect(pre).connect(clip).connect(this.vac)
    }
    for (let i = 0; i < 6; i++) {
      // The studio is kick-led (Justice): the split bass sits under the stomp, not level with it.
      const g = gain(studio && i === SUB ? STUDIO_BASS_LEVEL : studio && i === KICK ? STEM_LEVEL[i]! * STUDIO_KICK_LIFT : STEM_LEVEL[i]!)
      const a = analyser()
      g.connect(a)
      if (drumBus && (i === KICK || i === SNARE || i === HAT || i === FX)) g.connect(drumBus)
      else if (studio && i === SUB) g.connect(this.vac)
      else g.connect(i === SUB ? this.carveSub : i === LEAD ? this.carveLead : this.dry)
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
    if (studio) {
      // Studio: a +2.5 dB consonant air shelf at 5.2 kHz, their own gentle pump, and straight onto
      // the dry bus past the vacuum cuts, so at bar 13 the raw choir breath is all that is left.
      const choirPump = gain(1)
      // The monks only lean -2.5 dB: they keep roaring over the stomp.
      pumps.push(duckSum(choirPump.gain, 0.25))
      choirSum.connect(presence).connect(biq("highshelf", 5200, 0.7071, 2.5)).connect(choirPump).connect(this.dry)
    } else {
      choirSum.connect(presence).connect(this.pumpG)
    }
    const choirNave = gain(0.95)
    choirSum.connect(choirNave).connect(this.naveIn)
    const aNave = analyser()
    naveOut.connect(aNave)
    this.an.push(aLow, aHigh, aNave)

    // Kick saturation bus (the live kick: every song but the studio's, and its fallback while the bank fills).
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

    // Hats: six square oscillators at metallic ratios plus air, through one shared VCA. (The studio
    // plays its 808 hats from the bank instead.)
    this.hatVCA = gain(0)
    if (!studio) {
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
    }

    const tone = song.bass
    if (studio) {
      // The 120 Hz split. Sub bus: one phase-continuous sine (folded under 100 Hz), a warm 2nd
      // harmonic, a 22 Hz DC blocker and a 24 dB/oct LR4 low-pass at 120 Hz, then the 68 ms
      // S-curve duck: 100 % mono, never clipped.
      const subOsc = n(ac.createOscillator())
      subOsc.type = "sine"
      subOsc.frequency.value = subFold(mtof(song.root))
      this.persistent.push(subOsc)
      this.bassVCA = gain(0)
      subOsc.connect(this.bassVCA)
      const subSum = gain(1)
      this.bassVCA.connect(gain(0.92)).connect(subSum)
      this.bassVCA.connect(gain(tone.drive * 0.55 * CURVE_PRE)).connect(shaper(boundedAsymCurve(2049, 1), "2x")).connect(biq("lowpass", 260)).connect(gain(0.24)).connect(subSum)
      const subDuck = gain(1)
      subSum.connect(biq("highpass", 22)).connect(biq("lowpass", 120)).connect(biq("lowpass", 120)).connect(subDuck).connect(this.stems[SUB]!)

      // Mid-bass bus: a five-voice detuned Super-Reese (centre, +-9 ct, +-22 ct, panned 0 / +-0.45
      // / +-0.9) through the acid/wobble low-pass, the bounded [-4, +4] asymmetric tube drive, a
      // quadrature BBD chorus, +2.5 dB at 2.2 kHz, the complementary LR4 high-pass at 120 Hz, then
      // mid/side so the 780 Hz choir pocket only touches the mid, and a shallow 42 ms pump.
      const det = [0, -9, 9, -22, 22], pans = [0, -0.45, 0.45, -0.9, 0.9]
      this.sawG = gain(0)
      const reese = det.map((c, i) => {
        const o = n(ac.createOscillator())
        o.type = "sawtooth"
        o.detune.value = c
        o.frequency.value = mtof(song.root)
        const p = n(ac.createStereoPanner())
        p.pan.value = pans[i]!
        o.connect(gain(i === 0 ? 0.5 : 0.42)).connect(p).connect(this.sawG)
        this.persistent.push(o)
        return o
      })
      this.bassOscs = [subOsc, ...reese]
      this.bassLP = n(ac.createBiquadFilter())
      this.bassLP.type = "lowpass"
      this.bassLP.frequency.value = 300
      this.bassLP.Q.value = 1.6
      this.reeseVCA = gain(0)
      const midPost = gain(1)
      this.sawG.connect(this.bassLP).connect(this.reeseVCA).connect(gain(tone.reese * 0.8 * CURVE_PRE)).connect(shaper(boundedAsymCurve(4097, 1), "4x")).connect(gain(0.5)).connect(midPost)
      // The French-electro bite: the raw saws high-passed at 700 Hz, slapped by their own staccato
      // gate, driven hard and kept to 800 Hz..3.5 kHz: the crunch you hear on every octave jump.
      const biteVCA = gain(0)
      this.sawG.connect(biq("highpass", 700)).connect(biteVCA).connect(gain(3.2 * CURVE_PRE)).connect(shaper(boundedAsymCurve(4097, 2.2), "4x")).connect(biq("highpass", 800)).connect(biq("lowpass", 3500, 0.8)).connect(gain(0.22)).connect(midPost)
      // The BBD chorus: two modulated delays 90 degrees apart (sine left, cosine right), darkened.
      const chorusOut = gain(1)
      midPost.connect(chorusOut)
      const sp = n(ac.createChannelSplitter(2))
      const mg = n(ac.createChannelMerger(2))
      midPost.connect(sp)
      const cosWave = ac.createPeriodicWave(new Float32Array([0, 1]), new Float32Array([0, 0]))
      for (let ch = 0; ch < 2; ch++) {
        const d = n(ac.createDelay(0.05))
        d.delayTime.value = ch ? 0.0081 : 0.0072
        const lfo = n(ac.createOscillator())
        if (ch) lfo.setPeriodicWave(cosWave)
        lfo.frequency.value = 0.47
        lfo.connect(gain(0.0017)).connect(d.delayTime)
        this.persistent.push(lfo)
        sp.connect(d, ch)
        d.connect(mg, 0, ch)
      }
      mg.connect(biq("lowpass", 6500)).connect(gain(0.4)).connect(chorusOut)
      const hpd = chorusOut.connect(biq("peaking", 2200, 0.9, 2.5)).connect(biq("highpass", 120)).connect(biq("highpass", 120))
      const ms = msSplit(hpd)
      const midCarve = biq("peaking", 780, 0.85, 0)
      ms.mid.connect(midCarve)
      const reesePump = gain(1)
      // The Reese pumps -8 dB: the elastic pocket that makes the stomp feel twice as heavy.
      pumps.unshift(duckSum(reesePump.gain, 0.6))
      msJoin(midCarve, ms.side, reesePump)
      reesePump.connect(this.stems[SUB]!)

      const [env68, env140, pump1x, pump2x] = duckEnvsFor(ac)
      this.rig = {
        drumBus: drumBus!, width: width!, midCarve, subOsc, midPost,
        subDuck: duckSum(subDuck.gain, 0.8), pumps, env68, env140, pump1x, pump2x, biteVCA,
      }
    } else {
      // The bass voice: a sine sub, its saturated harmonics, and an optional Reese pair, never stopped.
      const subOsc = n(ac.createOscillator())
      subOsc.type = "sine"
      const saws = [-11, 11].map(c => { const o = n(ac.createOscillator()); o.type = "sawtooth"; o.detune.value = c; return o })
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
      this.sawG.connect(this.bassLP).connect(reeseDrive).connect(reeseShape).connect(reeseOut).connect(this.bassVCA)
      this.bassVCA.connect(this.stems[SUB]!)
      this.reeseVCA = null
      this.rig = null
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
      this.bassGate(0, t, 0.02)
      this.rig?.biteVCA.gain.setTargetAtTime(0, t, 0.02)
      for (const k of this.longKills) k.gain.setTargetAtTime(0, t, 0.02)
      this.longKills.clear()
      this.dryToNave.gain.setTargetAtTime(0, t, 0.02)
      this.pumpG.gain.setTargetAtTime(1, t, 0.02)
      if (this.rig) {
        // A jump can land inside a vacuum cut: open everything back up.
        this.vac.gain.setTargetAtTime(1, t, 0.002)
        this.naveIn.gain.setTargetAtTime(1, t, 0.002)
        this.plateIn.gain.setTargetAtTime(1, t, 0.002)
      }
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
        this.bassGate(0, t, 0.004)
        this.dryToNave.gain.setTargetAtTime(0, t + 0.02, 0.01)
        this.naveOut.gain.setTargetAtTime(NAVE_FROZEN, t, 0.004)
        this.plateOut.gain.setTargetAtTime(0, t, 0.004)
      } else {
        this.naveOut.gain.setTargetAtTime(NAVE_LEVEL, t, phase === "return" ? this.barDur / 3 : 0.02)
        this.plateOut.gain.setTargetAtTime(PLATE_LEVEL, t, 0.02)
        this.dry.gain.setTargetAtTime(1, t, phase === "verdict" ? 0.0015 : 0.005)
      }
      this.scene.gain.setTargetAtTime(this.rig ? STUDIO_SCENE[phase] : SCENE[phase], t, 0.03)
      // The choir acts carve the synths and Reese around 760 Hz for the monks.
      const carved = phase === "choir" || phase === "rain" || phase === "return" || phase === "verdict"
      this.carveLead.gain.setTargetAtTime(carved ? -6 : 0, t, 0.08)
      this.carveSub.gain.setTargetAtTime(carved ? -4.5 : 0, t, 0.08)
      if (this.rig) {
        // The width arc: 15 -> 35 % through the lead-in, 45 % locked, 80 % at 2x, 95 % for the
        // choir and rain, 105 % in the overdrive, a 0 % mono singularity through the return, and
        // 115 % ultra-wide on the verdict.
        const w = this.rig.width.gain
        w.cancelScheduledValues(t)
        if (phase === "leadin") {
          w.setValueAtTime(widthOf("leadin", bar), t)
          w.linearRampToValueAtTime(0.35, t + -bar * this.barDur)
        } else if (phase === "return") w.setTargetAtTime(0, t, this.barDur / 4)
        else if (phase === "verdict") w.setValueAtTime(widthOf(phase, bar), t)
        else w.setTargetAtTime(widthOf(phase, bar), t, 0.03)
        if (!carved) this.rig.midCarve.gain.setTargetAtTime(0, t, 0.05)
      }
      this.emit(t, () => this.setPhase(phase, bar, gear))
    } else if (gear !== this.schedGear) {
      // A gear change inside an act (the rain's fury at bar 14): same phase, new gear.
      this.schedGear = gear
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
      // The dynamic choir pocket: -5.5 dB at 780 Hz on the Reese's mid only while a monk sings.
      if (this.rig) this.rig.midCarve.gain.setTargetAtTime(c > 0 && phase !== "freeze" ? -5.5 : 0, t, 0.03)
      if (!this.choirVoice && this.choirBuf && !this.releasing) {
        const offset = idx * this.s16
        if (offset < this.choirBuf.duration - 0.5) this.startChoir(t, offset)
      }
    }
    this.emit(t, () => this.cb.onBeat?.(ev))
    this.advance()
  }

  private finish(t: number): void {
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
      this.snare(t, v, s.snare)
      if (dbl) this.snare(t + s16 / 2, Math.min(1, v + 0.04), s.snare)
      ev.snare = Math.max(ev.snare, v)
    }

    // Lead-in into the lock.
    if (bar === -1 && step === 8) this.revCymbal(t, t + 8 * s16, 0.22)
    if (this.rig) {
      // The hard-vacuum dead-air cuts: the dry bus and every reverb send choked to nothing right
      // before a drop, so the drop lands out of a vacuum.
      if (bar === -1 && step === 15) this.vacuum(t, t + s16)
      // Bar 3: a rapid 32nd rim fill and a tape dive, then 1.5 sixteenths of nothing before the 2x.
      if (bar === 3 && step >= 12 && step <= 14) {
        const v = 0.62 + 0.11 * (step - 12)
        this.rim(t, v)
        this.rim(t + s16 / 2, Math.min(1, v + 0.06))
      }
      if (bar === 3 && step === 13) this.tapeDive(t, t + 1.5 * s16)
      if (bar === 3 && step === 14) this.vacuum(t + s16 / 2, t + 2 * s16)
      // Bar 7: one dry iron-gate latch clack, then two sixteenths of dead air before the choir slam.
      if (bar === 7 && step === 13) {
        this.playBank("rim", t, 1, FX, { level: 1.3 })
        this.playBank("anvil", t + 0.004, 0.5, FX, { level: 0.8, rate: 1.5 })
      }
      if (bar === 7 && step === 14) this.vacuum(t, t + 2 * s16)
      // Bar 13: 1.5 sixteenths of vacuum before the overdrive; only the raw choir breath is left.
      if (bar === 13 && step === 14) this.vacuum(t + s16 / 2, t + 2 * s16)
    }
    if (bar === 0 && step === 0) { this.crash(t, 0.55); this.impact(t, 0.45); ev.bell = Math.max(ev.bell, 0.3) }

    // Bar 3, beats 3-4: noise riser, a pitch sweep, a snare roll doubling to 32nds, then bar 4 detonates.
    if (bar === 3 && step === 8) { this.riser(t, t + 8 * s16, 0.5); this.sweepUp(t, t + 8 * s16, 0.15) }
    if (bar === 3 && step >= 8) roll(0.2 + 0.085 * (step - 8), step >= 12)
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
    if (bar === 14 && step === 0) {
      this.scene.gain.setTargetAtTime(this.rig ? STUDIO_SCENE_FURY : SCENE_FURY, t, 0.01)
      this.rig?.width.gain.setTargetAtTime(widthOf("rain", 14), t, 0.02)
    }
    if (bar === 16 && step === 0) this.scene.gain.setTargetAtTime(this.rig ? STUDIO_SCENE_APOC : SCENE_APOC, t, B * 0.7)
    if (bar === 14 && step === 0) { this.crash(t, 0.95); this.impact(t, 0.9); this.clang(t, 0.9); ev.bell = Math.max(ev.bell, 0.7) }
    if (bar === 15 && step === 8) this.revCymbal(t, t + 8 * s16, 0.4)

    // Bars 16-17: overdrive. Siren, rising sweep, two bronze bells hammering every beat.
    if (bar === 16 && step === 0) {
      this.crash(t, 1)
      this.impact(t, 0.95)
      this.riser(t, t + 2 * B, 0.7)
      this.siren(t, t + 2 * B, 0.12)
      ev.bell = 1
    }
    if (bar === 17 && step === 0) this.sweepUp(t, t + B, 0.14)
    if ((bar === 16 || bar === 17) && step % 4 === 0) {
      const odd = (step / 4) % 2 === 1
      const v = 0.45 + (bar - 16) * 0.15 + step * 0.01
      this.bell(t, v, odd ? s.bellHz * 1.5 : s.bellHz, false, 0.3)
      ev.bell = Math.max(ev.bell, v)
    }
    if (bar === 17) roll(0.45 + 0.035 * step, step >= 12)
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
    if (bar === 19 && step === 15) {
      this.dry.gain.setTargetAtTime(0, t + s16 / 2, 0.0015)
      this.bassGate(0, t + s16 / 2, 0.002)
    }

    // Bar 20: the verdict. A titanic boom, two bronze bells, the cathedral chord.
    if (bar === 20 && step === 0) {
      this.kick(t, 1)
      this.impact(t, 1.15)
      this.taiko(t, 1)
      this.crash(t, 1)
      this.bell(t, 1, s.bellHz)
      this.bell(t, 0.85, s.bellHz / 2)
      this.bassNote(t, root, 2 * B, 0.95, 0.3, false)
      this.pad(t, s.chord, 1, 2 * B)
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
    // The studio groove: ghost notes pushed 4 ms early, claps laid back 3 ms, odd-sixteenth hats
    // swung 53 % (+7 ms) in the lock-in and 2x, dead straight with accented 16ths in the overdrive.
    const studio = this.rig !== null
    const push = (vel: number): number => (studio && vel <= 0.3 ? -0.004 : 0)
    const kc = at(sec.kick)
    let v = velOf(kc)
    if (v && !((bar === 4 || bar === 8) && step === 0)) {
      if (kc === "r") {
        this.kick(t, 0.72, 0.3, false)
        this.kick(t + s16 / 2, 0.82, 0.3, false)
      } else {
        const tight = dense && step % 4 !== 0 ? (key === "apoc" ? 0.36 : 0.6) : 1
        this.kick(t + push(v), v, tight, tight === 1 || (key === "fury" && step % 2 === 0))
      }
      ev.kick = Math.max(ev.kick, v)
    }

    const sc = at(sec.snare)
    v = velOf(sc)
    if (v) {
      const kind = sec.snareTone ?? this.song.snare
      this.snare(t + push(v), v, kind)
      if (sc === "r") this.snare(t + s16 / 2, Math.min(1, v + 0.1), kind)
      // The 4-tap Haas clap rides the backbeats, 3 ms behind the snare.
      if (studio && kind !== "cavern" && v >= 0.78) this.clap(t + 0.003, v)
      ev.snare = Math.max(ev.snare, v)
    }
    v = velOf(at(sec.rim))
    if (v) { this.rim(t + push(v), v); ev.snare = Math.max(ev.snare, v * 0.5) }
    v = velOf(at(sec.taiko))
    if (v) { this.taiko(t, v); ev.kick = Math.max(ev.kick, v) }
    v = velOf(at(sec.clang))
    if (v) { this.clang(t, v); ev.bell = Math.max(ev.bell, v * 0.4) }

    const swing = studio && (phase === "lockin" || phase === "doubletime") && step % 2 === 1 ? 0.007 : 0
    const accent = studio && dense ? HAT_ACCENT[step % 4]! : 1
    const hc = at(sec.hat)
    v = velOf(hc)
    if (hc === "r") { for (let k = 0; k < 3; k++) this.hat(t + (k * s16) / 3, 0.4 + 0.12 * k, false); ev.hat = 0.7 }
    else if (v) { this.hat(t + swing + push(v), v * accent, false); ev.hat = Math.max(ev.hat, v) }
    v = velOf(at(sec.ohat))
    if (v) { this.hat(t + swing + push(v), v, true); ev.hat = Math.max(ev.hat, v) }
    v = velOf(at(sec.shaker))
    if (v) { this.shaker(t, v); ev.hat = Math.max(ev.hat, v * 0.7) }

    // Lead: the motif in order, one note per eighth at most; held arrows gate it in the lead-in.
    v = velOf(at(sec.lead))
    if (v && (phase !== "leadin" || !this.manualLead || this.pendingLead)) {
      this.pendingLead = false
      const progress = phase === "leadin" ? Math.min(1, (bar + 3 + step / 16) / 3) : 0.6
      const e = Math.max(0, Math.min(1, (progress - 0.06) / 0.52))
      const entry = phase === "leadin" ? e * e * (3 - 2 * e) : 1
      const vel = phase === "leadin" ? (0.35 + 0.35 * progress) * entry : v * 0.55
      const idx = this.leadIdx++
      // The lead-in wake: 0 on its first eighth, 1 on its 24th, so the voice lands on bar 0.
      const wake = phase === "leadin" ? Math.min(1, ((bar + 3) * 16 + step) / 2 / 23) : undefined
      this.lead(t, this.song.motif[idx % this.song.motif.length]!, vel, progress, wake)
      this.emit(t, () => this.cb.onLeadStep?.(idx))
    }

    const notes = sec.bass ? sec.bass[i % sec.bass.length]! : undefined
    if (notes) {
      const climb = phase === "rain" ? (bar - 12) * 0.06 : 0
      for (const nt of notes) {
        if (nt[0] !== step) continue
        // The studio's bar 3 ends in a tape dive instead of the gallop's last three notes.
        if (studio && bar === 3 && step >= 13) continue
        const vel = nt[3] ?? 0.85
        this.bassNote(t, nt[1], nt[2] * s16, vel, (sec.grit ?? 0) + climb, sec.acid === true, nt[4], sec.wobble, studio && sec.stab === true)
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

  /* ---------------------------------------------------------------- studio */

  /**
   * One pre-rendered bank hit: a BufferSource and a Gain into a stem, the velocity layer and the next
   * round-robin, the dB velocity curve, +-0.6 % rate jitter (+-0.2 % on the tuned kicks), optional
   * plate / nave sends, and the chokes (a new kick fades the last in 1.5 ms; a closed hat or a new
   * open hat fades the ringing open hat in 4 ms). False when the voice is not in the bank yet.
   */
  private playBank(id: DrumVoiceId, t: number, vel: number, stem: number, o: { level?: number; rate?: number; nave?: number; plate?: number } = {}): boolean {
    const layers = this.bank?.voices[id]
    if (!layers) return false
    const set = layers[layerFor(id, vel)]!
    const slot = DRUM_SLOT[id]
    const buf = set[this.rr[slot]! % set.length]!
    this.rr[slot]!++
    const at = Math.max(t, this.ac.currentTime)
    const src = this.ac.createBufferSource()
    src.buffer = buf
    const kick = id === "kick" || id === "kickFury" || id === "kickApoc"
    src.playbackRate.value = (o.rate ?? 1) * (1 + (this.rand() * 2 - 1) * (kick ? 0.002 : 0.006))
    const g = this.g(DRUM_LEVEL[id] * velDb(vel, VEL_RANGE[id]) * (o.level ?? 1))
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

  /** The studio sidechain: one 68 ms S-curve into the sub's duck, one elastic French-house pump into the rest. */
  private duckStudio(t: number, scale: number): void {
    const r = this.rig!
    const at = Math.max(t, this.ac.currentTime)
    const a = this.ac.createBufferSource()
    a.buffer = this.schedGear === "2x" ? r.env68 : r.env140
    const ga = this.g(scale)
    a.connect(ga).connect(r.subDuck)
    const b = this.ac.createBufferSource()
    b.buffer = this.schedGear === "2x" ? r.pump2x : r.pump1x
    const gb = this.g(Math.min(1, scale))
    b.connect(gb)
    for (const p of r.pumps) gb.connect(p)
    a.start(at)
    b.start(at)
    this.own([a, ga, b, gb], [a, b])
  }

  /** Both bass gates together (the studio's sub and Reese buses have one each). */
  private bassGate(v: number, t: number, tau: number): void {
    this.bassVCA.gain.setTargetAtTime(v, t, tau)
    this.reeseVCA?.gain.setTargetAtTime(v, t, tau)
  }

  /** A hard vacuum from t0 to t1: dry bus and every reverb send and return choked to nothing, then the drop. */
  private vacuum(t0: number, t1: number): void {
    // 2 ms in: hard, but soft enough that the chopped sub does not ring the master's 30 Hz high-pass.
    for (const p of [this.vac.gain, this.naveIn.gain, this.plateIn.gain]) {
      p.setTargetAtTime(0, t0, 0.002)
      p.setTargetAtTime(1, t1, 0.0006)
    }
    this.naveOut.gain.setTargetAtTime(0, t0, 0.004)
    this.plateOut.gain.setTargetAtTime(0, t0, 0.004)
    this.naveOut.gain.setTargetAtTime(NAVE_LEVEL, t1, 0.02)
    this.plateOut.gain.setTargetAtTime(PLATE_LEVEL, t1, 0.02)
  }

  /** Bar 3's tape dive: the Reese and sub thrown up to G2 then dragged down two octaves, the filter collapsing. */
  private tapeDive(t0: number, t1: number): void {
    this.rig?.biteVCA.gain.setTargetAtTime(0.8, t0, 0.003)
    this.rig?.biteVCA.gain.setTargetAtTime(0, t1 - 0.01, 0.006)
    const hz = mtof(this.song.root + 12)
    const sub = this.rig?.subOsc
    for (const o of this.bassOscs) {
      const f = o === sub ? subFold(hz) : hz
      o.frequency.setValueAtTime(f, t0)
      o.frequency.exponentialRampToValueAtTime(f / 4, t1)
    }
    this.bassGate(0.95, t0, 0.003)
    this.bassGate(0, t1 - 0.01, 0.006)
    this.sawG.gain.setTargetAtTime(this.song.bass.saw, t0, 0.003)
    this.bassLP.Q.setTargetAtTime(6, t0, 0.005)
    this.bassLP.frequency.setValueAtTime(3400, t0)
    this.bassLP.frequency.exponentialRampToValueAtTime(140, t1)
    this.hit(SUB)
  }

  private clap(t: number, vel: number): void {
    if (this.playBank("clap", t, vel, SNARE, { nave: 0.05 })) this.hit(SNARE)
  }

  /** The sidechain: the sub and Reese duck deep, the synths, storm and choir -5.5 dB (6 ms in, ~110 ms out). */
  private duck(t: number, depth = 0.85): void {
    if (this.rig) { this.duckStudio(t, depth / 0.85); return }
    const d = this.duckG.gain
    d.setTargetAtTime(1 - depth, t, 0.002)
    d.setTargetAtTime(1, t + 0.045, 0.075)
    const p = this.pumpG.gain
    p.setTargetAtTime(0.53, t, 0.002)
    p.setTargetAtTime(1, t + 0.022, 0.038)
  }

  /**
   * Three layers: a 180 -> 42 Hz sine body through the asymmetric kick saturator, a triangle knock
   * an octave up that laptop speakers can play, and a hard-clipped noise-and-blip click.
   * `tight` shortens the tail for machine-gun fills; `duck` drives the sidechain.
   */
  private kick(t: number, vel: number, tight = 1, duck = true): void {
    if (this.rig) {
      // The lock kick (0.28 s), the fury fill (0.11 s) or the overdrive's iron piston (0.055 s).
      const id: DrumVoiceId = tight >= 1 ? "kick" : tight >= 0.5 ? "kickFury" : "kickApoc"
      if (this.playBank(id, t, vel, KICK)) {
        // Every kick ducks the sub: fills at half depth (0.4), so even the pistons stay clean.
        this.duckStudio(t, duck ? 1 : 0.5)
        this.hit(KICK)
        return
      }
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
    if (this.rig) {
      const ok = kind === "cavern"
        ? this.playBank("cavern", t, vel, SNARE, { nave: 0.55, plate: 0.15 })
        : this.playBank("snare", t, vel, SNARE, { plate: 0.1, nave: 0.04 })
      if (ok) { this.hit(SNARE); return }
    }
    const s = SNARES[kind]
    const nodes: AudioNode[] = []
    const srcs: AudioScheduledSourceNode[] = []
    const ends: number[] = []
    const out = this.g(s.level)
    out.connect(this.stems[SNARE]!)
    nodes.push(out)
    this.send(out, this.plateIn, s.plate, nodes)
    this.send(out, this.naveIn, s.nave, nodes)

    const b = this.osc("triangle", s.body * 1.4)
    b.frequency.setValueAtTime(s.body * 1.4, t)
    b.frequency.exponentialRampToValueAtTime(s.body, t + 0.03)
    const bg = this.g(0)
    bg.gain.setValueAtTime(0, t)
    bg.gain.linearRampToValueAtTime(vel * 0.6, t + 0.001)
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
    nodes.push(n, hp, lp, ng); srcs.push(n); ends.push(t + 0.04 + s.noiseTau * 7)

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
    if (this.rig && this.playBank("rim", t, vel, SNARE, { plate: 0.15 })) { this.hit(SNARE); return }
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
    if (this.rig && this.playBank("anvil", t, vel, FX, { plate: 0.4, nave: 0.2 })) { this.hit(FX); return }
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
    if (this.rig) {
      if (this.playBank(open ? "hatO" : "hatC", t, vel, HAT, open ? { plate: 0.08 } : {})) this.hit(HAT)
      return
    }
    const g = this.hatVCA.gain
    g.setTargetAtTime(vel, t, 0.0006)
    g.setTargetAtTime(0, t + 0.003, open ? 0.12 : 0.02)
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
    if (this.rig && this.playBank("taiko", t, vel, KICK, { nave: 0.25 })) {
      this.duckStudio(t, 0.35)
      this.hit(KICK)
      return
    }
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
    if (this.rig && this.playBank("crash", t, vel, FX, { plate: 0.2, nave: 0.3 })) { this.hit(FX); return }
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
      if (this.rig) {
        // Studio bronze: every partial a doublet 1.2 Hz wide (+-0.6 Hz), so the bell beats as it rings.
        o.frequency.value = hz * ratio - 0.6
        const o2 = this.osc("sine", hz * ratio + 0.6)
        o2.connect(g)
        o2.start(t)
        nodes.push(o2); srcs.push(o2); ends.push(t + dur * 1.5)
      }
    }
    if (this.rig) {
      // A crisp 0.5 ms mallet strike.
      const m = this.noiseAt(t)
      const hp = this.biq("highpass", 3000)
      const mg = this.g(0)
      mg.gain.setValueAtTime(vel * 0.35, t)
      mg.gain.setTargetAtTime(0, t + 0.0002, 0.00017)
      m.connect(hp).connect(mg).connect(out)
      nodes.push(m, hp, mg); srcs.push(m); ends.push(t + 0.01)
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
    bp.frequency.exponentialRampToValueAtTime(6500, t1)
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
    const hp = this.biq("highpass", 4500)
    const g = this.g(0)
    g.gain.setValueAtTime(0.0001, t0)
    g.gain.exponentialRampToValueAtTime(vel * 0.45, t1)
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
    this.boomInto(g, this.vac, 2, 0.4, nodes)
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
    const lp = this.biq("lowpass", 2600, 0.8)
    lp.frequency.setValueAtTime(2600, t)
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
    lp.frequency.exponentialRampToValueAtTime(9000, t1)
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
    bp.frequency.exponentialRampToValueAtTime(7500, t1)
    const g = this.g(0)
    g.gain.setValueCurveAtTime(curve(128, x => vel * (0.06 + 0.94 * x ** 2.6)), t0, dur)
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
    lp.frequency.exponentialRampToValueAtTime(7000, t1)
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
  private lead(t: number, midi: number, vel: number, open: number, wake?: number): void {
    const f = mtof(midi)
    const out = this.g(1)
    out.connect(this.stems[LEAD]!)
    const nodes: AudioNode[] = [out]
    const srcs: AudioScheduledSourceNode[] = []
    let end = t + 1
    const style = this.song.lead
    if (style === "pluck" && wake !== undefined) {
      // The lead-in wake: the page's reese sub tab click slowly turning into the snarling pluck.
      // Up to a fifth of the way in it is that click (a dark sine thump under a 240 Hz low-pass,
      // gone in about 60 ms); from there the low-pass opens to 2.4 kHz, the detuned Reese saws and
      // their drive fade in, the decay stretches to 210 ms, and the sub swells into bar 0.
      const x = Math.max(0, Math.min(1, (wake - 0.2) / 0.8))
      const q = x * x * (3 - 2 * x)
      const decay = 0.062 + (0.21 - 0.062) * q
      const tau = decay / 2.3
      if (q > 0) {
        this.send(out, this.plateIn, 0.25 * q, nodes)
        this.send(out, this.naveIn, 0.1 * q, nodes)
      }
      const cut = 240 * Math.pow(10, q)
      const lp = this.biq("lowpass", cut, 0.7 + 4.3 * q)
      lp.frequency.setValueAtTime(cut, t)
      lp.frequency.setTargetAtTime(cut * (1 - 0.55 * q), t + 0.002, 0.09)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(1, t + 0.002)
      g.gain.setTargetAtTime(0, t + 0.004, tau)
      lp.connect(g).connect(out)
      // The thump: a sine an octave down with a 12 ms pitch drop, and the note itself, quietly.
      const sub = this.osc("sine", f / 2)
      sub.frequency.setValueAtTime(f * 0.62, t)
      sub.frequency.setTargetAtTime(f / 2, t, 0.012)
      const sg = this.g(0.4 + 0.14 * q)
      sub.connect(sg).connect(lp)
      const fun = this.osc("sine", f)
      const fg = this.g(0.13 * (1 - 0.6 * q))
      fun.connect(fg).connect(lp)
      // The Reese: two saws a few cents apart and a square, driven harder as they fade in.
      const a = this.osc("sawtooth", f)
      const b = this.osc("sawtooth", f)
      const c = this.osc("square", f)
      a.detune.value = -7 - 5 * q
      b.detune.value = 7 + 5 * q
      c.detune.value = -9
      const drive = this.g(1 + 2.4 * q)
      const sh = this.ac.createWaveShaper()
      sh.curve = SUB_CURVE
      const rg = this.g(0.24 * q)
      for (const o of [a, b, c]) o.connect(drive)
      drive.connect(sh).connect(rg).connect(lp)
      for (const o of [sub, fun, a, b, c]) { o.start(t); srcs.push(o) }
      nodes.push(lp, g, sub, sg, fun, fg, a, b, c, drive, sh, rg)
      // The pluck's clang partial arrives only in the last stretch, just before bar 0.
      const clang = Math.max(0, (q - 0.6) / 0.4)
      if (clang > 0) {
        const m = this.osc("sine", f * 3.51)
        const mg = this.g(0)
        mg.gain.setValueAtTime(vel * 0.05 * clang, t)
        mg.gain.setTargetAtTime(0, t + 0.001, 0.05)
        m.connect(mg).connect(out)
        m.start(t)
        srcs.push(m)
        nodes.push(m, mg)
      }
      end = t + 0.08 + decay * 3
    } else if (style === "pluck") {
      // Metallic pluck: saw and square through a resonant snapping low-pass, plus a clang partial.
      this.send(out, this.plateIn, 0.25, nodes)
      this.send(out, this.naveIn, 0.1, nodes)
      const lp = this.biq("lowpass", 400 + 3200 * open, 7)
      lp.frequency.setValueAtTime(400 + 3200 * open, t)
      lp.frequency.setTargetAtTime(250 + 700 * open, t + 0.002, 0.09)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(vel * 0.32, t + 0.002)
      g.gain.setTargetAtTime(0, t + 0.004, 0.16)
      const a = this.osc("sawtooth", f)
      const b = this.osc("square", f)
      b.detune.value = -9
      a.connect(lp)
      b.connect(lp)
      lp.connect(g).connect(out)
      const m = this.osc("sine", f * 3.51)
      const mg = this.g(0)
      mg.gain.setValueAtTime(vel * 0.05, t)
      mg.gain.setTargetAtTime(0, t + 0.001, 0.05)
      m.connect(mg).connect(out)
      for (const o of [a, b, m]) { o.start(t); srcs.push(o) }
      nodes.push(lp, g, a, b, m, mg)
      end = t + 1.2
      if (this.rig) {
        // Studio: a biting distorted brass/organ stab under the pluck: two saws +-8 ct and a square
        // an octave up, driven hard, kept to 0.9..3.5 kHz, staccato. It answers the kick and pumps.
        const dr = this.g(2.6 * CURVE_PRE)
        const sh = this.ac.createWaveShaper()
        sh.curve = BRASS_CURVE
        sh.oversample = "2x"
        const hp = this.biq("highpass", 900, 0.7)
        const lp2 = this.biq("lowpass", 3500, 0.9)
        const bg = this.g(0)
        bg.gain.setValueAtTime(0, t)
        bg.gain.linearRampToValueAtTime(vel * 0.3, t + 0.004)
        bg.gain.setTargetAtTime(vel * 0.12, t + 0.01, 0.05)
        bg.gain.setTargetAtTime(0, t + 0.14, 0.025)
        dr.connect(sh).connect(hp).connect(lp2).connect(bg).connect(out)
        const brass = [this.osc("sawtooth", f), this.osc("sawtooth", f), this.osc("square", f * 2)]
        brass[0]!.detune.value = -8
        brass[1]!.detune.value = 8
        for (const o of brass) { o.connect(dr); o.start(t); srcs.push(o) }
        nodes.push(dr, sh, hp, lp2, bg, ...brass)
      }
    } else if (style === "bell") {
      // Dark FM bell pluck: the Dies Irae hook.
      this.send(out, this.naveIn, 0.25, nodes)
      this.send(out, this.plateIn, 0.15, nodes)
      const car = this.osc("sine", f)
      const mod = this.osc("sine", f * 3.5)
      const idx = this.g(0)
      idx.gain.setValueAtTime(f * 2.2 * (0.4 + open), t)
      idx.gain.setTargetAtTime(f * 0.2, t + 0.002, 0.18)
      mod.connect(idx)
      idx.connect(car.frequency)
      const lp = this.biq("lowpass", 1200 + 3500 * open, 0.7)
      const g = this.g(0)
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(vel * 0.3, t + 0.003)
      g.gain.setTargetAtTime(0, t + 0.006, 0.5)
      car.connect(lp).connect(g).connect(out)
      const sub = this.osc("sine", f / 2)
      const sg = this.g(0)
      sg.gain.setValueAtTime(vel * 0.12, t)
      sg.gain.setTargetAtTime(0, t + 0.002, 0.3)
      sub.connect(sg).connect(out)
      // The venom: two detuned saws clipped hard and band-passed, riding the bell's strike.
      const sw = this.osc("sawtooth", f)
      const sw2 = this.osc("sawtooth", f)
      sw2.detune.value = 14
      const dr = this.g(3)
      const sh = this.ac.createWaveShaper()
      sh.curve = HARD_CURVE
      const bp = this.biq("bandpass", 1500 + 1800 * open, 1.1)
      const vg = this.g(0)
      vg.gain.setValueAtTime(0, t)
      vg.gain.linearRampToValueAtTime(vel * 0.11, t + 0.003)
      vg.gain.setTargetAtTime(0, t + 0.006, 0.22)
      sw.connect(dr)
      sw2.connect(dr)
      dr.connect(sh).connect(bp).connect(vg).connect(out)
      for (const o of [car, mod, sub, sw, sw2]) { o.start(t); srcs.push(o) }
      nodes.push(car, mod, idx, lp, g, sub, sg, sw, sw2, dr, sh, bp, vg)
      end = t + 3.2
    } else {
      // Sub-pulse: a sine an octave down, a filtered triangle at pitch, and a soft tick.
      this.send(out, this.plateIn, 0.15, nodes)
      const s = this.osc("sine", f / 2)
      const sg = this.g(0)
      sg.gain.setValueAtTime(0, t)
      sg.gain.linearRampToValueAtTime(vel * 0.55, t + 0.004)
      sg.gain.setTargetAtTime(0, t + 0.006, 0.2)
      s.connect(sg).connect(out)
      const tr = this.osc("triangle", f)
      const lp = this.biq("lowpass", 300 + 1800 * open, 1.2)
      const tg = this.g(0)
      tg.gain.setValueAtTime(0, t)
      tg.gain.linearRampToValueAtTime(vel * 0.22, t + 0.003)
      tg.gain.setTargetAtTime(0, t + 0.005, 0.12)
      tr.connect(lp).connect(tg).connect(out)
      const n = this.noiseAt(t)
      const bp = this.biq("bandpass", 1500, 1.5)
      const ng = this.g(0)
      ng.gain.setValueAtTime(vel * 0.08, t)
      ng.gain.setTargetAtTime(0, t + 0.001, 0.003)
      n.connect(bp).connect(ng).connect(out)
      s.start(t)
      tr.start(t)
      srcs.push(s, tr, n)
      nodes.push(s, sg, tr, lp, tg, n, bp, ng)
      end = t + 1.4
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

  private bassNote(t: number, midi: number, dur: number, vel: number, grit: number, acid: boolean, glideTo?: number, wobble?: number, stab = false): void {
    const hz = mtof(midi)
    const sub = this.rig?.subOsc
    for (const o of this.bassOscs) {
      // The studio sub folds under 100 Hz so the mono bus never carries a note above the split.
      const fold = o === sub ? subFold : (x: number): number => x
      o.frequency.setValueAtTime(fold(hz), t)
      if (glideTo !== undefined) {
        o.frequency.setValueAtTime(fold(hz), t + dur * 0.4)
        o.frequency.exponentialRampToValueAtTime(fold(mtof(glideTo)), t + dur * 0.75)
      }
    }
    const tone = this.song.bass
    const env = (p: AudioParam): void => {
      p.setTargetAtTime(vel, t, 0.0035)
      p.setTargetAtTime(vel * 0.7, t + 0.03, tone.decay)
      p.setTargetAtTime(0, t + Math.max(0.04, dur - 0.01), 0.035)
    }
    env(this.bassVCA.gain)
    if (this.rig && stab) {
      // The call and response: the sub follows the note, the live Reese stays shut, and a
      // pre-rendered ZDF-ladder Super-Reese stab answers into the wide mid bus.
      this.reeseVCA!.gain.setTargetAtTime(0, t, 0.004)
      const src = this.ac.createBufferSource()
      src.buffer = stabBuffer(this.ac, midi, glideTo, dur, vel, Math.min(1.2, grit))
      const g = this.g(1.15)
      src.connect(g).connect(this.rig.midPost)
      src.start(Math.max(t, this.ac.currentTime))
      this.own([src, g], [src])
      this.hit(SUB)
      return
    }
    if (this.reeseVCA) env(this.reeseVCA.gain)
    if (this.rig) {
      // The slap: an instant bite that falls to a quarter in 50 ms and shuts with the note.
      const b = this.rig.biteVCA.gain
      b.setTargetAtTime(vel, t, 0.0015)
      b.setTargetAtTime(vel * 0.25, t + 0.006, 0.05)
      b.setTargetAtTime(0, t + Math.max(0.03, dur - 0.015), 0.012)
    }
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
    } else if (acid) {
      lp.Q.setTargetAtTime(9, t, 0.01)
      lp.frequency.setTargetAtTime(320 + 2600 * vel * grit, t, 0.0015)
      lp.frequency.setTargetAtTime(170 + 260 * grit, t + 0.012, 0.06)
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
    const sub = this.rig?.subOsc
    for (const o of this.bassOscs) {
      // The studio sub rises from G0 into its locked G1; the Reese climbs the same octave.
      o.frequency.setValueAtTime(o === sub ? subFold(root) / 2 : root / 2, t0)
      o.frequency.exponentialRampToValueAtTime(o === sub ? subFold(root) : root, t1)
    }
    this.bassGate(0.5, t0, (t1 - t0) / 3)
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

class Controller implements VariationController {
  readonly id: VariationId
  private engine: Engine | null = null
  private readonly cb: VariationCallbacks
  private readonly handle = { stop: (): void => this.stop() }

  constructor(id: VariationId, cb: VariationCallbacks) {
    this.id = id
    this.cb = cb
    // Render the choir ahead so it is ready by bar 8 (or instantly on a jump), and start the
    // studio drum bank and FDN responses for IRON ABBEY.
    if (typeof window !== "undefined") {
      void choirBuffer(id, "song")
      if (SONGS[id].studio) prewarmStudio(SONGS[id])
    }
  }

  start(fromPhase: Phase = "leadin"): void {
    const ac = liveContext()
    if (!ac) return
    for (const other of [...live]) if (other !== this.handle) other.stop()
    for (const s of [...solos]) s()
    this.engine?.kill(true)
    const engine = new Engine(SONGS[this.id], ac, this.cb, true, () => {
      if (this.engine === engine) { this.engine = null; live.delete(this.handle) }
    })
    this.engine = engine
    live.add(this.handle)
    if (SONGS[this.id].studio) engine.bank = studioBankFor(ac)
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

export function createVariationController(id: VariationId, cb: VariationCallbacks = {}): VariationController {
  return new Controller(id, cb)
}

/** Play the variation's choir alone (about nine seconds, then the nave tail). Returns stop(). */
export function auditionChoirSolo(id: VariationId): () => void {
  const ac = liveContext()
  if (!ac) return () => {}
  for (const other of [...live]) other.stop()
  for (const s of [...solos]) s()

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
  conv.buffer = SONGS[id].studio ? studioIRsFor(ac).nave : naveIR(ac)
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

export function stopAllVariations(): void {
  for (const c of [...live]) c.stop()
  for (const s of [...solos]) s()
}

/**
 * Lab QA: render a whole variation offline at 48 kHz and report its levels, so the mix can be
 * checked without speakers. Not used by the page itself.
 */
export async function renderVariationOffline(id: VariationId, from: Phase = "leadin"): Promise<{ buffer: AudioBuffer; choir: AudioBuffer | null; peak: number; rms: number; choirMs: number; renderMs: number; bankMs?: number; bankFirstMs?: number; fdnMs?: number }> {
  const song = SONGS[id]
  const s16 = 60 / song.meta.bpm / 4
  const seconds = (END_BAR - PHASE_START[from]) * 16 * s16 + TAIL_SECONDS
  const sr = 48000
  // The choir renders on the audio thread while the drum bank and the FDN compute here.
  const choirP = choirBuffer(id, "song")
  const bank = song.studio ? studioBankFor(null) : null
  const irs = song.studio ? studioIRsFor(null, sr) : null
  if (bank) await bank.ready
  const choir = await choirP
  const oc = new OfflineAudioContext(2, Math.ceil(seconds * sr), sr)
  const engine = new Engine(song, oc, {}, false, () => {})
  engine.bank = bank
  engine.choirBuf = choir
  engine.begin(from)
  engine.runAll()
  const t0 = performance.now()
  const buffer = await oc.startRendering()
  const renderMs = performance.now() - t0
  let peak = 0, sum = 0
  for (let c = 0; c < 2; c++) {
    const d = buffer.getChannelData(c)
    for (let i = 0; i < d.length; i++) { const a = Math.abs(d[i]!); if (a > peak) peak = a; sum += d[i]! * d[i]! }
  }
  return {
    buffer, choir, peak, rms: Math.sqrt(sum / (buffer.length * 2)), choirMs: choirMs.get(`${id}:song`) ?? 0, renderMs,
    bankMs: bank?.computeMs, bankFirstMs: bank?.firstMs, fdnMs: irs?.ms,
  }
}

/**
 * Lab QA: time a cold-cache (but warm-JIT) studio startup: the drum bank, both FDN responses and
 * the choir, with the choir rendering on the audio thread while the bank and FDN compute here.
 */
export async function benchStudioStartup(id: VariationId = "iron-abbey"): Promise<{ bankMs: number; bankFirstMs: number; bankWallMs: number; fdnMs: number; choirMs: number; wallMs: number }> {
  const song = SONGS[id]
  const t0 = performance.now()
  let choirMs = 0
  const choirP = renderLines(song.choir, song.meta.bpm, song.studio ? STUDIO_CHOIR_SR : CHOIR_SR).then(b => { choirMs = performance.now() - t0; return b })
  const bank = buildStudioDrumBank(null, STUDIO_DRUMS)
  const irs = buildFdnReverbIRs(null, 48000)
  await Promise.all([bank.ready, choirP])
  return { bankMs: bank.computeMs, bankFirstMs: bank.firstMs, bankWallMs: bank.wallMs, fdnMs: irs.ms, choirMs, wallMs: performance.now() - t0 }
}