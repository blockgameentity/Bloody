/**
 * The instruments and the songs of the arrow-key groove (bloodGroove.ts), on plain Web Audio.
 *
 * The kit: a Reese lead and a Reese sub-bass voiced like the former `blood_sfx.wasm` "reese sub" (two
 * saws 14 cents either side of the note over a sine, a low-pass that snaps shut, a soft clip),
 * analog drums, a glass whisper, a dub chord, and one warm compressor that glues them. Every
 * stem passes its own analyser, so the page can meter the kick, the sub, the snare, the lead,
 * the hats and the whole mix as they sound.
 *
 * The songs, three of one eerie dark-analog family, each a function of the clock:
 *   spooky phrygian  100 BPM  G Phrygian, 58% swing: a 49 Hz heartbeat, gated G1/A♭1/F♯1 Reese
 *                             stabs around it, dry rimshots, muted ticks, a G4+A♭4 glass whisper.
 *   reese drive      122 BPM  D minor, i – VI – iv – V: four on the floor, a rolling Reese sub,
 *                             and a 32-step arpeggio.
 *   cavern dub       108 BPM  C Phrygian, half-time: heavy sub drops, metallic rims, and
 *                             low-passed minor-ninth stabs into a long echo.
 * Each song has a riff written in scale steps, one note per tab the reader steps.
 *
 * Nothing here knows about keys or the page, so a render on an OfflineAudioContext can be measured.
 */

/** The page's reference tempo: the sixteenth grid bloodGroove's clock runs on, whichever song plays. */
export const GROOVE_BPM = 122

/* ------------------------------------------------------------------ levels */

// Calibrated against the former reese-sub clicks (a tab was a 0.29 peak, a copy 0.42) by rendering
// each held song offline: one riff note peaks near 0.21, and full bloom stays under 0.4 (about
// -19 dBFS RMS) after the compressor, so nothing clips and nothing startles.
const MASTER_GAIN = 0.46
const LEAD_SOLO = 0.33
const LEAD_KIT = 0.17
const BASS = 0.27
const KICK = 0.74
const HAT = 0.075
const CLAP = 0.24
const SPARK = 0.042
const CRASH = 0.1

/** The metered stems, in the order the chart racks them: kick, sub, snare, lead, hats, the mix. */
export const STEM_COUNT = 6
const KICK_STEM = 0, SUB_STEM = 1, SNARE_STEM = 2, ARP_STEM = 3, HAT_STEM = 4, INK_STEM = 5
const METER_FFT = 1024

interface Master {
  input: AudioNode
  /** The whole mix as it leaves for the speakers. */
  tap: AnalyserNode
  noise: AudioBuffer
  clip: Float32Array<ArrayBuffer>
}
const masters = new WeakMap<BaseAudioContext, Master>()

/** One bus per context: every voice of the groove meets in a gentle compressor before the speakers. */
function master(ac: BaseAudioContext): Master {
  const hit = masters.get(ac)
  if (hit) return hit
  const comp = ac.createDynamicsCompressor()
  comp.threshold.value = -16
  comp.knee.value = 9
  comp.ratio.value = 3.5
  comp.attack.value = 0.004
  comp.release.value = 0.16
  const out = ac.createGain()
  out.gain.value = MASTER_GAIN
  comp.connect(out)
  out.connect(ac.destination)
  const tap = ac.createAnalyser()
  tap.fftSize = METER_FFT
  out.connect(tap)

  const len = Math.floor(ac.sampleRate * 1.5)
  const noise = ac.createBuffer(1, len, ac.sampleRate)
  const data = noise.getChannelData(0)
  let x = 0x2545f491
  for (let i = 0; i < len; i++) {
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5
    data[i] = ((x >>> 0) / 0xffffffff) * 2 - 1
  }
  // The former wasm bank's soft clip, as a curve: the Reese growls a little when both saws line up.
  const clip = new Float32Array(1025)
  for (let i = 0; i < clip.length; i++) clip[i] = Math.tanh((i / 512 - 1) * 1.65)

  const made: Master = { input: comp, tap, noise, clip }
  masters.set(ac, made)
  return made
}

/* ------------------------------------------------------------------ the Reese voice */

export interface ReeseNote {
  hz: number
  peak: number
  /** Seconds the note is held before it is let go. */
  gate: number
  cutPeak: number
  cutBase: number
  cutTau: number
  q: number
  release: number
  /** Start this many times the pitch and fall to it: a sub drop. */
  dropFrom?: number
}

/**
 * One monophonic Reese voice. Its oscillators never stop between notes, so the two saws keep
 * beating against each other across the line, and every envelope is an exponential approach from
 * wherever the last note left the level: no note can click.
 */
class Reese {
  readonly vca: GainNode
  private readonly oscs: OscillatorNode[]
  private readonly sub: OscillatorNode
  private readonly subGain: GainNode
  private readonly filter: BiquadFilterNode
  private fresh = true

  constructor(ac: BaseAudioContext, dest: AudioNode, private readonly subRatio: number, subLevel: number, clip: Float32Array<ArrayBuffer> | null) {
    const saws = ac.createGain()
    saws.gain.value = 0.42
    this.oscs = [-14, 14].map(cents => {
      const o = ac.createOscillator()
      o.type = "sawtooth"
      o.detune.value = cents
      o.connect(saws)
      return o
    })
    this.sub = ac.createOscillator()
    this.sub.type = "sine"
    this.subGain = ac.createGain()
    this.subGain.gain.value = subLevel
    this.sub.connect(this.subGain)
    this.filter = ac.createBiquadFilter()
    this.filter.type = "lowpass"
    this.filter.frequency.value = 200
    saws.connect(this.filter)
    this.subGain.connect(this.filter)
    this.vca = ac.createGain()
    this.vca.gain.value = 0
    if (clip) {
      const shaper = ac.createWaveShaper()
      shaper.curve = clip
      this.filter.connect(shaper)
      shaper.connect(this.vca)
    } else {
      this.filter.connect(this.vca)
    }
    this.vca.connect(dest)
    for (const o of this.oscs) o.start()
    this.sub.start()
  }

  note(t: number, n: ReeseNote): void {
    const pitch = (p: AudioParam, hz: number) => {
      if (n.dropFrom) {
        p.setValueAtTime(hz * n.dropFrom, t)
        p.setTargetAtTime(hz, t + 0.004, 0.032)
      } else if (this.fresh) {
        p.setValueAtTime(hz, t)
      } else {
        p.setTargetAtTime(hz, t, 0.004)
      }
    }
    for (const o of this.oscs) pitch(o.frequency, n.hz)
    pitch(this.sub.frequency, n.hz * this.subRatio)
    this.fresh = false
    this.filter.Q.setValueAtTime(n.q, t)
    this.filter.frequency.setTargetAtTime(n.cutPeak, t, 0.002)
    this.filter.frequency.setTargetAtTime(n.cutBase, t + 0.008, n.cutTau)
    this.vca.gain.setTargetAtTime(n.peak, t, 0.0025)
    this.vca.gain.setTargetAtTime(0, t + n.gate, n.release)
  }

  setSub(t: number, level: number): void {
    this.subGain.gain.setTargetAtTime(level, t, 0.02)
  }

  stop(t: number, done?: () => void): void {
    for (const o of this.oscs) o.stop(t)
    if (done) this.sub.onended = done
    this.sub.stop(t)
  }
}

/* ------------------------------------------------------------------ the kit */

/** How far the bloom has opened the filters, by sixteenths since it began: a two-bar sweep, then a slow tide. */
function brightness(since: number): number {
  if (since < 0) return 0
  if (since < 32) {
    const x = since / 32
    return x * x * (3 - 2 * x)
  }
  return 0.74 + 0.26 * Math.cos(((since - 32) / 64) * 2 * Math.PI)
}

/** A kick's pitch fall (Hz) and length (s). */
interface KickShape { from: number; mid: number; to: number; len: number; click: number }
const KICK_808: KickShape = { from: 168, mid: 54, to: 44, len: 0.3, click: 0.11 }
/** G1, slow and round: a heartbeat in a cinema. */
const KICK_HEART: KickShape = { from: 112, mid: 49, to: 46, len: 0.46, click: 0.035 }
const KICK_CAVERN: KickShape = { from: 150, mid: 47, to: 41, len: 0.5, click: 0.07 }

/**
 * One song's voices on their own bus, so letting go of it silences every one of them at once.
 * The song (below) decides what plays on each sixteenth; the kit only knows how each thing sounds.
 */
export class GrooveSynth {
  /** How many times each stem has sounded since this kit began. */
  readonly hits = new Uint32Array(STEM_COUNT)
  /** One sixteenth of this song, in seconds. */
  readonly s16: number
  private readonly m: Master
  private readonly bus: GainNode
  /** One bus per stem, each through its own analyser on the way to the session bus. */
  private readonly stems: GainNode[] = []
  private readonly taps: AnalyserNode[] = []
  private readonly scope = new Float32Array(METER_FFT)
  /** The bass and the lead duck under each kick and swell back: the pump. */
  private readonly pumps: GainNode[]
  private readonly send: GainNode
  private readonly lead: Reese
  private bass: Reese | null = null
  private leadStage = -1
  private released = false

  constructor(private readonly ac: BaseAudioContext, readonly song: Song) {
    this.s16 = 15 / song.bpm
    this.m = master(ac)
    this.bus = ac.createGain()
    this.bus.connect(this.m.input)
    for (let i = 0; i < INK_STEM; i++) {
      const stem = ac.createGain()
      const tap = ac.createAnalyser()
      tap.fftSize = METER_FFT
      stem.connect(this.bus)
      stem.connect(tap)
      this.stems.push(stem)
      this.taps.push(tap)
    }
    this.taps.push(this.m.tap)
    const subPump = ac.createGain()
    subPump.connect(this.stems[SUB_STEM]!)
    const arpPump = ac.createGain()
    arpPump.connect(this.stems[ARP_STEM]!)
    this.pumps = [subPump, arpPump]

    // A dotted-eighth echo: as open as the song keeps it before the bloom, wider after.
    this.send = ac.createGain()
    this.send.gain.value = song.echo[0]
    const delay = ac.createDelay(1)
    delay.delayTime.value = this.s16 * 3
    const damp = ac.createBiquadFilter()
    damp.type = "lowpass"
    damp.frequency.value = 2400
    const feedback = ac.createGain()
    feedback.gain.value = song.echo[2]
    const wet = ac.createGain()
    wet.gain.value = 0.55
    this.send.connect(delay)
    delay.connect(damp)
    damp.connect(feedback)
    feedback.connect(delay)
    damp.connect(wet)
    wet.connect(arpPump)

    this.lead = new Reese(ac, arpPump, 0.5, 0.55, null)
    this.lead.vca.connect(this.send)
  }

  /** Each stem's level right now, 0..1 of its full-bloom peak, read from the sound itself. */
  meters(out: Float32Array): void {
    for (let i = 0; i < STEM_COUNT; i++) {
      this.taps[i]!.getFloatTimeDomainData(this.scope)
      let peak = 0
      for (let j = 0; j < METER_FFT; j++) {
        const a = Math.abs(this.scope[j]!)
        if (a > peak) peak = a
      }
      out[i] = Math.min(1, (peak / this.song.full[i]!) ** 0.8)
    }
  }

  /**
   * One note of the riff, the reader's own: step `idx` of the song's riff over bar `bar`. Alone
   * (stage 0) it is the former reese-sub bank's dark pluck, and `lean` (0..1) opens it as a hold nears
   * the drop; in the kit it sits an octave up and resonates.
   */
  leadNote(t: number, idx: number, bar: number, stage: 0 | 1 | 2, sinceBloom: number, lean = 0): void {
    if (this.released) return
    this.hits[ARP_STEM]!++
    if (stage !== this.leadStage) {
      this.leadStage = stage
      this.lead.setSub(t, stage === 0 ? 0.55 : 0.26)
    }
    const hz = this.song.riffHz(idx, bar, stage === 0 ? 0 : 1)
    if (stage === 0) {
      this.lead.note(t, {
        hz, peak: LEAD_SOLO * (1 - 0.12 * lean), gate: 0.07 + 0.035 * lean,
        cutPeak: 1400 + 1500 * lean, cutBase: 215 + 90 * lean, cutTau: 0.034 + 0.012 * lean,
        q: 0.9 + 2.1 * lean, release: 0.04,
      })
      return
    }
    const b = stage === 2 ? brightness(sinceBloom) : 0
    const dark = this.song.leadDark
    this.lead.note(t, {
      hz, peak: LEAD_KIT * (1 - 0.18 * b), gate: 0.105,
      cutPeak: (1900 + 3100 * b) * dark, cutBase: (330 + 520 * b) * dark, cutTau: 0.05 + 0.014 * b,
      q: stage === 2 ? 4.6 + 2.6 * b : 3.2, release: 0.052,
    })
  }

  /** Everything the clock plays on one sixteenth: `n` counts from the bar line the kit locked on. */
  tick(t: number, n: number, stage: 1 | 2, sinceBloom: number, rising: boolean): void {
    if (this.released || n < 0) return
    const pos = n & 15
    // Swing: the sixteenth between two eighths arrives late.
    const at = pos & 1 ? t + (this.song.swing - 0.5) * 2 * this.s16 : t
    const b = stage === 2 ? brightness(sinceBloom) : 0
    if (stage === 2 && sinceBloom === 0) {
      this.send.gain.setTargetAtTime(this.song.echo[1], at, 0.04)
      this.crash(at)
    }
    this.song.tick(this, at, n, stage, b)
    // The second half of the bar before the bloom: a noise riser and a roll that crests on the bar line.
    if (rising) {
      this.riser(at, (pos - 8) / 8)
      if (pos > 12) this.clap(at, 0.3 + 0.16 * (pos - 12), true)
    }
  }

  /**
   * Cut the whole kit dead at `t` (the requiem's freeze: echo and tails with it), or bring it
   * back. A released kit stays released.
   */
  hush(t: number, on: boolean): void {
    if (this.released) return
    this.bus.gain.setTargetAtTime(on ? 0 : 1, Math.max(t, this.ac.currentTime), on ? 0.004 : 0.01)
  }

  /** Let the bus go at `t`; the voices stop once it is silent. */
  release(t: number, fade: number): void {
    if (this.released) return
    this.released = true
    const at = Math.max(t, this.ac.currentTime)
    this.bus.gain.setTargetAtTime(0, at, fade)
    const end = at + fade * 8 + 0.05
    this.bass?.stop(end)
    this.lead.stop(end, () => this.bus.disconnect())
  }

  /* ---- what a song can play ---- */

  /** The sub-bass: the same Reese as the lead, an octave under the page, soft-clipped. */
  sub(t: number, n: ReeseNote): void {
    this.bass ??= new Reese(this.ac, this.pumps[0]!, 1, 0.6, this.m.clip)
    this.hits[SUB_STEM]!++
    this.bass.note(t, n)
  }

  kick(t: number, level: number, shape: KickShape = KICK_808): void {
    const ac = this.ac
    const osc = ac.createOscillator()
    osc.type = "sine"
    osc.frequency.setValueAtTime(shape.from, t)
    osc.frequency.exponentialRampToValueAtTime(shape.mid, t + 0.075)
    osc.frequency.exponentialRampToValueAtTime(shape.to, t + shape.len)
    const g = ac.createGain()
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(KICK * level, t + 0.0025)
    g.gain.exponentialRampToValueAtTime(KICK * level * 0.5, t + shape.len * 0.3)
    g.gain.exponentialRampToValueAtTime(0.0001, t + shape.len)
    osc.connect(g)
    g.connect(this.stems[KICK_STEM]!)
    osc.start(t)
    osc.stop(t + shape.len + 0.02)
    this.hits[KICK_STEM]!++

    // The beater: a few milliseconds of bright noise.
    const click = this.noise(t, 0.012)
    const hp = ac.createBiquadFilter()
    hp.type = "highpass"
    hp.frequency.value = 1800
    const cg = ac.createGain()
    cg.gain.setValueAtTime(shape.click * level, t)
    cg.gain.exponentialRampToValueAtTime(0.0001, t + 0.011)
    click.connect(hp)
    hp.connect(cg)
    cg.connect(this.stems[KICK_STEM]!)

    const depth = 1 - 0.62 * Math.min(1, level)
    for (const pump of this.pumps) {
      pump.gain.setTargetAtTime(depth, t, 0.004)
      pump.gain.setTargetAtTime(1, t + 0.022, 0.078)
    }
  }

  hat(t: number, open: boolean, level: number): void {
    const ac = this.ac
    const seconds = open ? 0.19 : 0.05
    const src = this.noise(t, seconds)
    const hp = ac.createBiquadFilter()
    hp.type = "highpass"
    hp.frequency.value = open ? 6400 : 7600
    hp.Q.value = 0.8
    const g = ac.createGain()
    g.gain.setValueAtTime(HAT * level * (open ? 0.85 : 1), t)
    g.gain.exponentialRampToValueAtTime(0.0001, t + seconds - 0.004)
    src.connect(hp)
    hp.connect(g)
    g.connect(this.stems[HAT_STEM]!)
    this.hits[HAT_STEM]!++
  }

  /** A muted percussion tick: a damped wooden knock with a breath of noise. */
  knock(t: number, level: number): void {
    const ac = this.ac
    const osc = ac.createOscillator()
    osc.type = "sine"
    osc.frequency.setValueAtTime(980, t)
    osc.frequency.exponentialRampToValueAtTime(610, t + 0.03)
    const g = ac.createGain()
    g.gain.setValueAtTime(HAT * 1.05 * level, t)
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.04)
    osc.connect(g)
    g.connect(this.stems[HAT_STEM]!)
    osc.start(t)
    osc.stop(t + 0.05)
    const src = this.noise(t, 0.02)
    const bp = ac.createBiquadFilter()
    bp.type = "bandpass"
    bp.frequency.value = 3400
    bp.Q.value = 1.4
    const ng = ac.createGain()
    ng.gain.setValueAtTime(HAT * 0.7 * level, t)
    ng.gain.exponentialRampToValueAtTime(0.0001, t + 0.018)
    src.connect(bp)
    bp.connect(ng)
    ng.connect(this.stems[HAT_STEM]!)
    this.hits[HAT_STEM]!++
  }

  /** A clap over a short snare body; `tight` is one dry burst for rolls. */
  clap(t: number, level: number, tight: boolean): void {
    const ac = this.ac
    const seconds = tight ? 0.07 : 0.17
    const src = this.noise(t, seconds)
    const bp = ac.createBiquadFilter()
    bp.type = "bandpass"
    bp.frequency.value = tight ? 2100 : 1550
    bp.Q.value = 1.1
    const g = ac.createGain()
    const peak = CLAP * level
    if (tight) {
      g.gain.setValueAtTime(peak, t)
    } else {
      // Three hands, eleven milliseconds apart.
      g.gain.setValueAtTime(peak * 0.8, t)
      g.gain.exponentialRampToValueAtTime(peak * 0.16, t + 0.009)
      g.gain.setValueAtTime(peak * 0.9, t + 0.011)
      g.gain.exponentialRampToValueAtTime(peak * 0.18, t + 0.02)
      g.gain.setValueAtTime(peak, t + 0.022)
    }
    g.gain.exponentialRampToValueAtTime(0.0001, t + seconds - 0.004)
    src.connect(bp)
    bp.connect(g)
    g.connect(this.stems[SNARE_STEM]!)
    this.hits[SNARE_STEM]!++
    if (tight) return

    const body = ac.createOscillator()
    body.type = "triangle"
    body.frequency.setValueAtTime(205, t)
    body.frequency.exponentialRampToValueAtTime(150, t + 0.06)
    const bg = ac.createGain()
    bg.gain.setValueAtTime(peak * 0.42, t)
    bg.gain.exponentialRampToValueAtTime(0.0001, t + 0.075)
    body.connect(bg)
    bg.connect(this.stems[SNARE_STEM]!)
    body.start(t)
    body.stop(t + 0.08)
  }

  /** A rimshot: dry wood on the rim, or with `metal` two clashing square partials that ring a moment. */
  rim(t: number, level: number, metal: boolean): void {
    const ac = this.ac
    const g = ac.createGain()
    const len = metal ? 0.06 : 0.03
    g.gain.setValueAtTime(CLAP * 0.8 * level, t)
    g.gain.exponentialRampToValueAtTime(0.0001, t + len)
    const hp = ac.createBiquadFilter()
    hp.type = "highpass"
    hp.frequency.value = metal ? 620 : 330
    hp.connect(g)
    g.connect(this.stems[SNARE_STEM]!)
    for (const [type, hz, gain] of (metal
      ? [["square", 812, 0.3], ["square", 1217, 0.26], ["triangle", 1893, 0.22]]
      : [["triangle", 468, 0.7], ["square", 1740, 0.12]]) as [OscillatorType, number, number][]) {
      const o = ac.createOscillator()
      o.type = type
      o.frequency.setValueAtTime(hz, t)
      if (!metal) o.frequency.exponentialRampToValueAtTime(hz * 0.72, t + len)
      const og = ac.createGain()
      og.gain.value = gain
      o.connect(og)
      og.connect(hp)
      o.start(t)
      o.stop(t + len + 0.01)
    }
    const src = this.noise(t, 0.014)
    const ng = ac.createGain()
    ng.gain.setValueAtTime(0.5, t)
    ng.gain.exponentialRampToValueAtTime(0.001, t + 0.012)
    src.connect(ng)
    ng.connect(hp)
    this.hits[SNARE_STEM]!++
  }

  /** One bright ping between the riff's notes, into the echo. */
  sparkle(t: number, hz: number, level: number): void {
    const ac = this.ac
    const osc = ac.createOscillator()
    osc.type = "triangle"
    osc.frequency.setValueAtTime(hz, t)
    const g = ac.createGain()
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(SPARK * level, t + 0.003)
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.11)
    osc.connect(g)
    g.connect(this.stems[ARP_STEM]!)
    g.connect(this.send)
    osc.start(t)
    osc.stop(t + 0.12)
    this.hits[ARP_STEM]!++
  }

  /** The glass whisper: sines a semitone apart, swelling in and thinning out over `seconds`. */
  glass(t: number, hzs: readonly number[], level: number, seconds: number): void {
    const ac = this.ac
    const g = ac.createGain()
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(0.05 * level, t + Math.min(0.42, seconds * 0.3))
    g.gain.setTargetAtTime(0, t + seconds * 0.36, seconds * 0.2)
    g.connect(this.stems[ARP_STEM]!)
    g.connect(this.send)
    hzs.forEach((hz, i) => {
      const o = ac.createOscillator()
      o.type = "sine"
      o.frequency.value = hz
      const og = ac.createGain()
      og.gain.value = i < 2 ? 1 : 0.28
      o.connect(og)
      og.connect(g)
      o.start(t)
      o.stop(t + seconds * 1.5)
    })
    this.hits[ARP_STEM]!++
  }

  /** A dub stab: one chord of saws behind a low-pass that barely opens, mostly heard in its echo. */
  stab(t: number, hzs: readonly number[], level: number, b: number): void {
    const ac = this.ac
    const filter = ac.createBiquadFilter()
    filter.type = "lowpass"
    filter.Q.value = 2.4
    filter.frequency.setValueAtTime(520 + 1100 * b, t)
    filter.frequency.setTargetAtTime(170 + 120 * b, t + 0.008, 0.085)
    const g = ac.createGain()
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(0.085 * level, t + 0.005)
    g.gain.setTargetAtTime(0, t + 0.05, 0.09)
    filter.connect(g)
    g.connect(this.stems[ARP_STEM]!)
    const far = ac.createGain()
    far.gain.value = 1.7
    g.connect(far)
    far.connect(this.send)
    hzs.forEach((hz, i) => {
      const o = ac.createOscillator()
      o.type = "sawtooth"
      o.frequency.value = hz
      o.detune.value = i & 1 ? 7 : -7
      o.connect(filter)
      o.start(t)
      o.stop(t + 0.7)
    })
    this.hits[ARP_STEM]!++
  }

  private noise(t: number, seconds: number): AudioBufferSourceNode {
    const src = this.ac.createBufferSource()
    src.buffer = this.m.noise
    // A different cut of the noise for every hit, so no two hats are the same sample.
    const offset = (t * 7.31) % 1
    src.start(t, offset, seconds)
    return src
  }

  /** One sixteenth of the riser; `p` runs 0..1 across the half bar. */
  private riser(t: number, p: number): void {
    const ac = this.ac
    const len = this.s16
    const src = this.noise(t, len + 0.012)
    const bp = ac.createBiquadFilter()
    bp.type = "bandpass"
    bp.Q.value = 2.6
    bp.frequency.setValueAtTime(700 + 5200 * p * p, t)
    bp.frequency.linearRampToValueAtTime(700 + 5200 * (p + 0.125) ** 2, t + len)
    const g = ac.createGain()
    const a = 0.012 + 0.07 * p
    const z = 0.012 + 0.07 * (p + 0.125)
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(a, t + 0.008)
    g.gain.linearRampToValueAtTime(z, t + len)
    g.gain.linearRampToValueAtTime(0.0001, t + len + 0.01)
    src.connect(bp)
    bp.connect(g)
    g.connect(this.stems[HAT_STEM]!)
  }

  crash(t: number): void {
    const ac = this.ac
    const src = this.noise(t, 1.4)
    const hp = ac.createBiquadFilter()
    hp.type = "highpass"
    hp.frequency.value = 4600
    const g = ac.createGain()
    g.gain.setValueAtTime(CRASH, t)
    g.gain.setTargetAtTime(0, t + 0.01, 0.3)
    src.connect(hp)
    hp.connect(g)
    g.connect(this.stems[HAT_STEM]!)
  }
}

/** The way out: one last soft kick and a long, closing Reese on the song's tonic. */
export function grooveTail(ac: BaseAudioContext, at: number, song: Song): void {
  const m = master(ac)
  const t = Math.max(at, ac.currentTime)
  const hz = song.tonicHz
  const filter = ac.createBiquadFilter()
  filter.type = "lowpass"
  filter.Q.value = 1.3
  filter.frequency.setValueAtTime(560, t)
  filter.frequency.setTargetAtTime(96, t + 0.01, 0.24)
  const shaper = ac.createWaveShaper()
  shaper.curve = m.clip
  const g = ac.createGain()
  g.gain.setValueAtTime(0.0001, t)
  g.gain.linearRampToValueAtTime(BASS * 1.05, t + 0.006)
  g.gain.setTargetAtTime(0, t + 0.07, 0.3)
  filter.connect(shaper)
  shaper.connect(g)
  g.connect(m.input)
  const end = t + 1.9
  // The tonic under both saws, and a quiet fifth above so the last sound is a chord and not a thud.
  for (const [type, f, cents, level] of [
    ["sawtooth", hz, -14, 0.42], ["sawtooth", hz, 14, 0.42], ["sine", hz, 0, 0.6], ["triangle", hz * 3, 0, 0.1],
  ] as const) {
    const o = ac.createOscillator()
    o.type = type
    o.frequency.value = f
    o.detune.value = cents
    const og = ac.createGain()
    og.gain.value = level
    o.connect(og)
    og.connect(filter)
    o.start(t)
    o.stop(end)
  }
  const kick = ac.createOscillator()
  kick.type = "sine"
  kick.frequency.setValueAtTime(150, t)
  kick.frequency.exponentialRampToValueAtTime(48, t + 0.09)
  const kg = ac.createGain()
  kg.gain.setValueAtTime(0.0001, t)
  kg.gain.linearRampToValueAtTime(KICK * 0.62, t + 0.003)
  kg.gain.exponentialRampToValueAtTime(0.0001, t + 0.36)
  kick.connect(kg)
  kg.connect(m.input)
  kick.start(t)
  kick.stop(t + 0.38)
}

/* ------------------------------------------------------------------ the songs */

export interface Song {
  name: string
  bpm: number
  /** Where the sixteenth between two eighths falls: 0.5 is straight. */
  swing: number
  /** The closing note. */
  tonicHz: number
  /** The echo's send before the bloom and after it, and its feedback. */
  echo: readonly [number, number, number]
  /** The lead's filter, as a share of the brightest song's. */
  leadDark: number
  /** The peak each stem reaches at full bloom: a meter reads 1 there. */
  full: readonly number[]
  /** The rack's five stem names over bar `bar` (the sixth row is the mix). */
  stems(bar: number): readonly string[]
  /** The pitch of riff step `idx` over bar `bar`, `octave` octaves above the riff's own register. */
  riffHz(idx: number, bar: number, octave: number): number
  /** What the clock plays on sixteenth `n` (already swung to `t`); `b` is how far the bloom has opened. */
  tick(kit: GrooveSynth, t: number, n: number, stage: 1 | 2, b: number): void
}

const MINOR = [0, 2, 3, 5, 7, 8, 10] as const
const PHRYGIAN = [0, 1, 3, 5, 7, 8, 10] as const

/** The pitch `deg` scale steps above `rootHz`. */
function scaleHz(rootHz: number, scale: readonly number[], deg: number, octave = 0): number {
  const oct = Math.floor(deg / scale.length)
  return rootHz * 2 ** ((oct * 12 + scale[deg - oct * scale.length]!) / 12 + octave)
}

/* ---- 1 · spooky phrygian ---- */

const G1 = 49.0, AB1 = 51.91, FS1 = 46.25
/** G Phrygian from G2: the flat second does the haunting. */
const SPOOKY_RIFF = [0, 1, 0, 4, 6, 7, 8, 7, 0, 1, 0, 4, 3, 2, 1, 0] as const
/** The gated Reese stabs around the heartbeat, two bars: G1 leaning on A♭1, then on F♯1. */
const SPOOKY_STABS: readonly (readonly number[])[] = [
  [0, 0, G1, 0, 0, 0, G1, AB1, 0, 0, G1, 0, 0, 0, AB1, 0],
  [0, 0, G1, 0, 0, 0, G1, FS1, 0, 0, G1, 0, 0, FS1, G1, 0],
]
const SPOOKY_KNOCKS = [0.5, 0.82, 0.42, 0.9, 0.5, 0.78, 0.42, 1] as const
const GLASS = [392.0, 415.3, 784.0, 830.61] as const

const spooky: Song = {
  name: "spooky phrygian",
  bpm: 100,
  swing: 0.58,
  tonicHz: 98,
  echo: [0.1, 0.32, 0.42],
  leadDark: 0.62,
  full: [0.78, 0.27, 0.15, 0.2, 0.09, 0.36],
  stems: bar => ["heart kick · 49 hz", `reese stab · ${bar & 1 ? "f#1" : "ab1"}`, "rimshot · dry", "glass · g4+ab4", "ticks · 58% swing"],
  riffHz: (idx, _bar, octave) => scaleHz(98, PHRYGIAN, SPOOKY_RIFF[idx & 15]!, octave),
  tick(kit, t, n, stage, b) {
    const pos = n & 15
    const bar = n >> 4
    // lub-dub … lub-dub
    if (pos === 0 || pos === 8) kit.kick(t, pos === 0 ? 1 : 0.92, KICK_HEART)
    else if (pos === 3 || pos === 11) kit.kick(t, 0.58, KICK_HEART)

    const hz = SPOOKY_STABS[bar & 1]![pos]!
    if (hz) {
      kit.sub(t, {
        hz, peak: BASS, gate: kit.s16 * (hz === G1 ? 0.9 : 0.6),
        cutPeak: 520 + 1000 * b, cutBase: 140 + 200 * b, cutTau: 0.05, q: 2 + 4 * b, release: 0.022,
      })
    }

    if (pos === 4 || pos === 12) kit.rim(t, 1, false)
    else if (stage === 2 && (pos === 15 || (bar & 1 && pos === 10))) kit.rim(t, 0.55, false)

    if (stage === 1) {
      if (pos === 7 || pos === 15) kit.knock(t, 0.8)
      else if ((pos & 3) === 2) kit.knock(t, 0.45)
    } else if (pos & 1) {
      kit.knock(t, SPOOKY_KNOCKS[pos >> 1]!)
    } else if ((pos & 3) === 2) {
      kit.hat(t, false, 0.5)
    }

    // The whisper floats in once every two bars, and on every bar once the bloom is open.
    if (pos === 0 && (stage === 2 || (bar & 1) === 0)) kit.glass(t, GLASS, stage === 2 ? 0.7 + 0.3 * b : 0.5, kit.s16 * 15)
  },
}

/* ---- 2 · reese drive ---- */

const D3 = 146.83
/** i – VI – iv – V: each bar's root in scale steps from D, its sub-bass, and A major's raised C♯. */
const DRIVE_CHORDS = [
  { root: 0, bassHz: 73.42, raised: false, name: "dm", sub: "d2" },
  { root: -2, bassHz: 58.27, raised: false, name: "bb", sub: "bb1" },
  { root: -4, bassHz: 49.0, raised: false, name: "gm", sub: "g1" },
  { root: -3, bassHz: 55.0, raised: true, name: "a", sub: "a1" },
] as const
/** One bar of eighths per chord, in scale steps above the bar's root (chord tones only). */
const DRIVE_RIFF = [
  0, 4, 7, 4, 9, 7, 4, 7,
  0, 4, 7, 4, 9, 7, 11, 9,
  0, 4, 7, 4, 9, 7, 4, 7,
  7, 9, 11, 9, 7, 4, 2, 4,
] as const
const DRIVE_SPARKLE = [14, 11, 9, 11, 14, 16, 11, 9] as const
/** The sub per sixteenth: 1 the root, 2 its octave. Rolling eighths, then syncopated. */
const DRIVE_BASS = [
  [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0],
  [1, 0, 1, 1, 1, 0, 2, 0, 1, 0, 1, 1, 1, 0, 2, 1],
] as const

function driveHz(bar: number, step: number, octave: number): number {
  const chord = DRIVE_CHORDS[bar & 3]!
  const deg = chord.root + step
  const oct = Math.floor(deg / 7)
  let semis = oct * 12 + MINOR[deg - oct * 7]!
  if (chord.raised && ((semis % 12) + 12) % 12 === 10) semis += 1
  return D3 * 2 ** (semis / 12 + octave)
}

const drive: Song = {
  name: "reese drive",
  bpm: 122,
  swing: 0.5,
  tonicHz: 73.42,
  echo: [0, 0.3, 0.36],
  leadDark: 1,
  full: [0.78, 0.27, 0.155, 0.24, 0.095, 0.385],
  stems: bar => ["sub kick · 52 hz", `reese sub · ${DRIVE_CHORDS[bar & 3]!.sub}`, "snare · noise", `arp lead · ${DRIVE_CHORDS[bar & 3]!.name}`, "hi-hat · 16th"],
  riffHz: (idx, bar, octave) => driveHz(bar, DRIVE_RIFF[idx & 31]!, octave),
  tick(kit, t, n, stage, b) {
    const pos = n & 15
    const bar = n >> 4
    if ((pos & 3) === 0) kit.kick(t, pos === 0 ? 1 : 0.93)
    if (pos === 4 || pos === 12) kit.clap(t, stage === 2 ? 1 : 0.86, false)

    if (stage === 1) {
      if ((pos & 3) === 2) kit.hat(t, false, 1)
    } else if ((pos & 3) === 2) {
      kit.hat(t, true, 1)
    } else if (pos & 1) {
      kit.hat(t, false, (pos & 3) === 3 ? 0.7 : 0.5)
    }

    const pattern = DRIVE_BASS[stage - 1]!
    const hit = pattern[pos]!
    if (hit) {
      const short = pattern[(pos + 1) & 15] !== 0
      kit.sub(t, {
        hz: DRIVE_CHORDS[bar & 3]!.bassHz * hit, peak: BASS, gate: kit.s16 * (short ? 0.66 : 1.4),
        cutPeak: 430 + ((pos & 3) === 2 ? 90 : 0) + 1050 * b, cutBase: 150 + 230 * b, cutTau: 0.055,
        q: 1.4 + 4.2 * b, release: 0.028,
      })
    }

    if (stage === 2 && pos & 1) kit.sparkle(t, driveHz(bar, DRIVE_SPARKLE[pos >> 1]!, 1), 0.6 + 0.4 * b)
    // Every fourth bar turns around on a short roll.
    if (stage === 2 && (bar & 3) === 3 && pos >= 13) kit.clap(t, 0.24 + 0.12 * (pos - 13), true)
  },
}

/* ---- 3 · cavern dub ---- */

const C2 = 65.41, DB2 = 69.3, BB1 = 58.27
/** C Phrygian from C3, slow and low. */
const DUB_RIFF = [0, 4, 7, 4, 1, 4, 8, 7, 0, 4, 7, 4, 2, 1, 0, 4] as const
const CM9 = [130.81, 155.56, 196.0, 233.08, 293.66] as const
const DBMAJ7 = [138.59, 174.61, 207.65, 261.63] as const

const dub: Song = {
  name: "cavern dub",
  bpm: 108,
  swing: 0.5,
  tonicHz: 65.41,
  echo: [0.2, 0.42, 0.5],
  leadDark: 0.5,
  full: [0.78, 0.27, 0.15, 0.2, 0.08, 0.36],
  stems: bar => ["cavern kick · 47 hz", `sub drop · ${bar & 1 ? "db2" : "c2"}`, "rim · metal", `dub stab · ${(bar & 3) === 3 ? "dbmaj7" : "cm9"}`, "hats · half-time"],
  riffHz: (idx, _bar, octave) => scaleHz(130.81, PHRYGIAN, DUB_RIFF[idx & 15]!, octave),
  tick(kit, t, n, stage, b) {
    const pos = n & 15
    const bar = n >> 4
    // Half-time: one heavy kick on the bar, one late and off the beat.
    if (pos === 0) kit.kick(t, 1, KICK_CAVERN)
    else if (pos === 10) kit.kick(t, 0.84, KICK_CAVERN)
    else if (stage === 2 && bar & 1 && pos === 7) kit.kick(t, 0.5, KICK_CAVERN)

    // The sub falls onto each note from a fifth above and stays down.
    const drop = (hz: number, sixteenths: number) => kit.sub(t, {
      hz, peak: BASS * 1.08, gate: kit.s16 * sixteenths, dropFrom: 1.5,
      cutPeak: 330 + 640 * b, cutBase: 120 + 150 * b, cutTau: 0.09, q: 1.2 + 3 * b, release: 0.05,
    })
    if (pos === 0) drop(C2, 3.4)
    else if (pos === 10) drop(C2, 2.2)
    else if (bar & 1 && pos === 13) drop(DB2, 1.2)
    else if ((bar & 3) === 2 && pos === 14) drop(BB1, 1.3)

    // The backbeat lands on three, and metal answers around it.
    if (pos === 8) kit.rim(t, 1, true)
    else if (pos === 3 || pos === 11) kit.rim(t, pos === 3 ? 0.46 : 0.58, true)
    else if (stage === 2 && (pos === 14 || (bar & 1 && pos === 6))) kit.rim(t, 0.4, true)

    const chord = (bar & 3) === 3 ? DBMAJ7 : CM9
    if (pos === 2 && (stage === 2 || (bar & 1) === 0)) kit.stab(t, chord, stage === 2 ? 1 : 0.7, b)
    else if (stage === 2 && pos === 9) kit.stab(t, chord, 0.66, b)

    if (stage === 1) {
      if (pos === 4 || pos === 12) kit.hat(t, false, 0.6)
    } else if ((pos & 3) === 2) {
      kit.hat(t, pos === 14, 0.8)
    } else if (pos & 1) {
      kit.hat(t, false, 0.3)
    }
  },
}

export const SONGS: readonly Song[] = [spooky, drive, dub]