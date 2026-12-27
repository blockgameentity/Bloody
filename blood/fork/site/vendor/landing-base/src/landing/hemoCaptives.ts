/**
 * The captives of Kawaii Mode. Each of the seven live pages keeps one small sticker perched on the
 * scalloped rim of its first card, and a second band may keep a shivering "..." cloud. They are
 * not decorations. They are very polite about it.
 *
 * Tap one and it whispers, a little sadder each time, in a voice nobody else on the page has. On
 * the fourth tap she notices: the sticker snaps into a terrified smile and Hemo-chan answers from
 * the top of the page (`hemo:captive-caught`, heard by hemoCharacter). Progress and the
 * `witness n/7` count live in sessionStorage; meeting all seven unlocks one last whisper.
 *
 * Everything here is inline SVG and synthesized WebAudio: no requests, no files. The mode mounts
 * it with mountHemoCaptives() and removes every node, style, timer, listener and voice with
 * disposeHemoCaptives().
 */
import { sfxAudible, sfxContext, subscribeSfx } from "./bloodSfx"

const STYLE_ID = "hemo-captive-style"
const STORE_KEY = "blood:hemo-captives:v1"
const INK = "#4b1d2b"
const S = `stroke="${INK}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"`
const THIN = `stroke="${INK}" stroke-width="1.3" stroke-linejoin="round" stroke-linecap="round"`

/* ── Voices ──
 * One small synth per captive: a run of syllables that sags from `from` to `to`, whispered quiet.
 * Every node of an utterance is tracked and freed together when its silent keeper source ends,
 * when another captive speaks, when the page mutes, or on dispose.
 */
export type VoiceKind = "whistle" | "mew" | "plop" | "musicbox" | "warble" | "flute" | "chime" | "puff"
export interface VoiceProfile {
  readonly kind: VoiceKind
  readonly from: number
  readonly to: number
  readonly gain: number
  /** Seconds from one syllable to the next. */
  readonly step: number
}

interface Utterance {
  sources: AudioScheduledSourceNode[]
  nodes: AudioNode[]
  echo: AudioNode | null
  done: boolean
}
const utterances = new Set<Utterance>()
const noiseBuffers = new WeakMap<BaseAudioContext, AudioBuffer>()

function noiseBuffer(ac: BaseAudioContext): AudioBuffer {
  let buffer = noiseBuffers.get(ac)
  if (!buffer) {
    buffer = ac.createBuffer(1, ac.sampleRate, ac.sampleRate)
    const data = buffer.getChannelData(0)
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1
    noiseBuffers.set(ac, buffer)
  }
  return buffer
}

function release(u: Utterance) {
  if (u.done) return
  u.done = true
  utterances.delete(u)
  for (const source of u.sources) {
    source.onended = null
    try { source.stop() } catch { /* never started or already stopped */ }
    source.disconnect()
  }
  for (const node of u.nodes) node.disconnect()
}

/** Stop every captive mid-word. */
export function hushCaptiveVoices(): void {
  for (const u of [...utterances]) release(u)
}

type Syllable = (ac: AudioContext, out: AudioNode, u: Utterance, at: number, f: number, dur: number, i: number) => number

function gainNode(ac: AudioContext, u: Utterance, value: number): GainNode {
  const g = ac.createGain()
  g.gain.value = value
  u.nodes.push(g)
  return g
}
function envelope(ac: AudioContext, u: Utterance, out: AudioNode, at: number, attack: number, dur: number, peak: number, fall = (dur - attack) / 3.2): GainNode {
  const g = gainNode(ac, u, 0)
  g.gain.setValueAtTime(0.0001, at)
  g.gain.linearRampToValueAtTime(peak, at + attack)
  g.gain.setTargetAtTime(0.0001, at + attack, Math.max(0.015, fall))
  g.connect(out)
  return g
}
function osc(ac: AudioContext, u: Utterance, type: OscillatorType, f: number, at: number, stop: number): OscillatorNode {
  const o = ac.createOscillator()
  o.type = type
  o.frequency.setValueAtTime(f, at)
  o.start(at)
  o.stop(stop)
  u.sources.push(o)
  return o
}
function noise(ac: AudioContext, u: Utterance, at: number, stop: number): AudioBufferSourceNode {
  const s = ac.createBufferSource()
  s.buffer = noiseBuffer(ac)
  s.loop = true
  s.start(at, Math.random() * 0.6)
  s.stop(stop)
  u.sources.push(s)
  return s
}
function filter(ac: AudioContext, u: Utterance, type: BiquadFilterType, f: number, q: number): BiquadFilterNode {
  const b = ac.createBiquadFilter()
  b.type = type
  b.frequency.value = f
  b.Q.value = q
  u.nodes.push(b)
  return b
}
function lfo(ac: AudioContext, u: Utterance, rate: number, depth: number, at: number, stop: number, target: AudioParam) {
  const o = osc(ac, u, "sine", rate, at, stop)
  o.connect(gainNode(ac, u, depth)).connect(target)
}

const SYLLABLES: Record<VoiceKind, Syllable> = {
  /** Mochi-Usa: a wispy whistle that sighs out of tune, with breath under it. */
  whistle(ac, out, u, at, f, dur) {
    const stop = at + dur + 0.2
    const e = envelope(ac, u, out, at, 0.045, dur, 0.55)
    const a = osc(ac, u, "sine", f * 1.03, at, stop)
    a.frequency.exponentialRampToValueAtTime(f * 0.88, at + dur)
    lfo(ac, u, 7, f * 0.012, at, stop, a.frequency)
    a.connect(e)
    const b = osc(ac, u, "triangle", f * 2, at, stop)
    b.frequency.exponentialRampToValueAtTime(f * 1.76, at + dur)
    b.connect(gainNode(ac, u, 0.12)).connect(e)
    noise(ac, u, at, stop).connect(filter(ac, u, "bandpass", 3200, 0.9)).connect(gainNode(ac, u, 0.24)).connect(e)
    return 0.2
  },
  /** Kuro-Puff: a dusty little mew that rises once and gives up. */
  mew(ac, out, u, at, f, dur) {
    const stop = at + dur + 0.15
    const e = envelope(ac, u, out, at, 0.05, dur, 0.7)
    const s = osc(ac, u, "sawtooth", f * 0.92, at, stop)
    s.frequency.linearRampToValueAtTime(f * 1.05, at + dur * 0.3)
    s.frequency.exponentialRampToValueAtTime(f * 0.8, at + dur)
    const lp = filter(ac, u, "lowpass", 1700, 0.7)
    s.connect(filter(ac, u, "bandpass", 820, 4)).connect(lp)
    s.connect(filter(ac, u, "bandpass", 1350, 7)).connect(gainNode(ac, u, 0.45)).connect(lp)
    lp.connect(e)
    return 0.15
  },
  /** Shizuku: hollow FM plops that sink, the filter wilting with them. */
  plop(ac, out, u, at, f, dur) {
    const stop = at + dur + 0.12
    const e = envelope(ac, u, out, at, 0.008, dur, 0.8)
    const carrier = osc(ac, u, "sine", f * 1.3, at, stop)
    carrier.frequency.exponentialRampToValueAtTime(f * 0.6, at + dur)
    const mod = osc(ac, u, "sine", f * 1.5, at, stop)
    const depth = gainNode(ac, u, 0)
    depth.gain.setValueAtTime(f * 2, at)
    depth.gain.exponentialRampToValueAtTime(f * 0.05, at + 0.09)
    mod.connect(depth).connect(carrier.frequency)
    const wet = filter(ac, u, "lowpass", 2600, 3)
    wet.frequency.setValueAtTime(2600, at)
    wet.frequency.exponentialRampToValueAtTime(480, at + dur)
    carrier.connect(wet).connect(e)
    return 0.12
  },
  /** Flan-Kuma: a music box with a bent comb, each note slightly wrong. */
  musicbox(ac, out, u, at, f, dur) {
    const bent = f * (1 + (Math.random() - 0.5) * 0.05)
    const ring = 0.62
    const stop = at + dur + ring
    const e = envelope(ac, u, out, at, 0.004, dur, 0.5, 0.17)
    for (const [ratio, level] of [[1, 0.5], [1.014, 0.42], [2.76, 0.12]] as const) {
      const o = osc(ac, u, "sine", bent * ratio, at, stop)
      o.frequency.exponentialRampToValueAtTime(bent * ratio * 0.985, at + dur + ring * 0.6)
      o.connect(gainNode(ac, u, level)).connect(e)
    }
    return ring
  },
  /** Tako-Star: a square wave mumbling through water, vowels swapping as it goes. */
  warble(ac, out, u, at, f, dur, i) {
    const stop = at + dur + 0.15
    const e = envelope(ac, u, out, at, 0.03, dur, 0.36)
    const q = osc(ac, u, "square", f, at, stop)
    q.frequency.exponentialRampToValueAtTime(f * 0.9, at + dur)
    lfo(ac, u, 6.3, f * 0.06, at, stop, q.frequency)
    const vowel = filter(ac, u, "lowpass", i % 2 ? 980 : 640, 7)
    vowel.frequency.setTargetAtTime(i % 2 ? 620 : 900, at + dur * 0.4, dur * 0.3)
    q.connect(vowel).connect(e)
    return 0.15
  },
  /** Pan-Moth: an airy paper flute, fluttering like wings that are tired. */
  flute(ac, out, u, at, f, dur) {
    const stop = at + dur + 0.18
    const e = envelope(ac, u, out, at, 0.06, dur, 0.6)
    const trem = gainNode(ac, u, 0.6)
    lfo(ac, u, 14, 0.4, at, stop, trem.gain)
    trem.connect(e)
    const t = osc(ac, u, "triangle", f, at, stop)
    t.frequency.exponentialRampToValueAtTime(f * 0.93, at + dur)
    t.connect(trem)
    noise(ac, u, at, stop).connect(filter(ac, u, "bandpass", f * 2, 2.5)).connect(gainNode(ac, u, 0.35)).connect(trem)
    return 0.18
  },
  /** Shiori: two glass tones a minor second apart, and the room answering late. */
  chime(ac, out, u, at, f, dur) {
    const ring = 1.1
    const stop = at + dur + ring
    if (!u.echo) {
      const delay = ac.createDelay(1)
      delay.delayTime.value = 0.19
      u.nodes.push(delay)
      delay.connect(gainNode(ac, u, 0.32)).connect(delay)
      delay.connect(filter(ac, u, "lowpass", 2200, 0.5)).connect(out)
      u.echo = delay
    }
    const e = envelope(ac, u, out, at, 0.02, dur, 0.45, 0.22)
    e.connect(gainNode(ac, u, 0.5)).connect(u.echo)
    for (const ratio of [1, 1.0595]) {
      const o = osc(ac, u, "sine", f * ratio, at, stop)
      o.frequency.exponentialRampToValueAtTime(f * ratio * 0.97, at + dur + ring * 0.5)
      o.connect(gainNode(ac, u, 0.5)).connect(e)
    }
    return ring
  },
  /** The "..." cloud: barely a voice at all, a breath shaped like a word. */
  puff(ac, out, u, at, f, dur) {
    const stop = at + dur + 0.1
    const e = envelope(ac, u, out, at, 0.04, dur, 0.7)
    const shape = filter(ac, u, "bandpass", f, 6)
    shape.frequency.exponentialRampToValueAtTime(f * 0.8, at + dur)
    noise(ac, u, at, stop).connect(shape).connect(e)
    return 0.1
  },
}

/**
 * Whisper `textLen` characters' worth of syllables in a captive's voice. Silent when the page is
 * muted or prefers reduced motion. `forced` is the caught voice: faster, and pitched up, not down.
 */
export function speakCaptiveVoice(profile: VoiceProfile, textLen: number, opts: { forced?: boolean } = {}): void {
  if (!sfxAudible()) return
  const ac = sfxContext()
  if (!ac) return
  if (ac.state === "suspended") void ac.resume().catch(() => {})
  hushCaptiveVoices()
  const u: Utterance = { sources: [], nodes: [], echo: null, done: false }
  utterances.add(u)
  const out = gainNode(ac, u, profile.gain)
  out.connect(ac.destination)
  const forced = !!opts.forced
  const count = Math.max(3, Math.min(9, Math.round(textLen / 6)))
  const from = forced ? profile.from * 1.12 : profile.from
  const to = forced ? profile.from * 1.3 : profile.to
  const step = profile.step * (forced ? 0.72 : 1)
  const t0 = ac.currentTime + 0.04
  let end = t0
  for (let i = 0; i < count; i++) {
    const k = i / (count - 1)
    const arch = forced ? 0 : Math.sin(k * Math.PI) * 0.03
    const f = from * Math.pow(to / from, k) * (1 + arch + (Math.random() - 0.5) * 0.03)
    const last = i === count - 1
    const dur = step * (last && !forced ? 1.9 : 0.86)
    const at = t0 + i * step + Math.random() * 0.02
    end = Math.max(end, at + dur + SYLLABLES[profile.kind](ac, out, u, at, f, dur, i))
  }
  const keeper = ac.createConstantSource()
  keeper.offset.value = 0
  keeper.connect(out)
  keeper.start(t0)
  keeper.stop(end + 0.05)
  keeper.onended = () => release(u)
  u.sources.push(keeper)
}

/* ── The cast ── (64×64 felt-tip stickers, cocoa ink, flat fills) */

const n2 = (v: number) => +v.toFixed(2)

function eyes(l: number, r: number, y: number, fg = INK): string {
  return `<g class="cv-e-idle" fill="${fg}"><ellipse cx="${l}" cy="${y}" rx="1.7" ry="2.2"/><ellipse cx="${r}" cy="${y}" rx="1.7" ry="2.2"/></g>` +
    sadEyes(l, r, y, fg) + fakeEyes(l, r, y, fg)
}
function sadEyes(l: number, r: number, y: number, fg = INK): string {
  return `<g class="cv-e-sad"><g fill="${fg}"><ellipse cx="${l}" cy="${n2(y + 0.8)}" rx="1.9" ry="1.9"/><ellipse cx="${r}" cy="${n2(y + 0.8)}" rx="1.9" ry="1.9"/></g>` +
    `<path d="M${n2(l - 2.8)} ${n2(y - 2.4)}L${n2(l + 1.6)} ${n2(y - 4.3)}M${n2(r + 2.8)} ${n2(y - 2.4)}L${n2(r - 1.6)} ${n2(y - 4.3)}" stroke="${fg}" stroke-width="1.3" stroke-linecap="round" fill="none"/>` +
    `<path d="M${n2(l - 2.2)} ${n2(y + 3.3)}Q${l} ${n2(y + 4.6)} ${n2(l + 2.2)} ${n2(y + 3.3)}M${n2(r - 2.2)} ${n2(y + 3.3)}Q${r} ${n2(y + 4.6)} ${n2(r + 2.2)} ${n2(y + 3.3)}" stroke="#9fd2ff" stroke-width="1.3" stroke-linecap="round" fill="none"/></g>`
}
function fakeEyes(l: number, r: number, y: number, fg = INK): string {
  return `<g class="cv-e-fake" fill="none" stroke="${fg}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M${n2(l - 2.6)} ${n2(y + 1.2)}L${l} ${n2(y - 1.6)}L${n2(l + 2.6)} ${n2(y + 1.2)}M${n2(r - 2.6)} ${n2(y + 1.2)}L${r} ${n2(y - 1.6)}L${n2(r + 2.6)} ${n2(y + 1.2)}"/></g>`
}
function mouth(x: number, y: number, fg = INK): string {
  const line = `fill="none" stroke="${fg}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"`
  return `<path class="cv-m-idle" ${line} d="M${n2(x - 2.4)} ${n2(y - 0.4)}Q${n2(x - 1.2)} ${n2(y + 1.4)} ${x} ${n2(y - 0.2)}Q${n2(x + 1.2)} ${n2(y + 1.4)} ${n2(x + 2.4)} ${n2(y - 0.4)}"/>` +
    `<path class="cv-m-sad" ${line} d="M${n2(x - 2.3)} ${n2(y + 1.2)}Q${x} ${n2(y - 1.4)} ${n2(x + 2.3)} ${n2(y + 1.2)}"/>` +
    `<g class="cv-m-fake"><path d="M${n2(x - 4.2)} ${n2(y - 1)}Q${x} ${n2(y + 5.2)} ${n2(x + 4.2)} ${n2(y - 1)}Z" fill="#7a2b3e" stroke="${fg}" stroke-width="1.4" stroke-linejoin="round"/>` +
    `<path d="M${n2(x - 3.3)} ${n2(y - 0.5)}H${n2(x + 3.3)}" stroke="#fff6ed" stroke-width="1.2" stroke-linecap="round"/></g>`
}
function blush(l: number, r: number, y: number, rx = 3.6): string {
  return `<g fill="#ffafbe" opacity=".85"><ellipse cx="${l}" cy="${y}" rx="${rx}" ry="2"/><ellipse cx="${r}" cy="${y}" rx="${rx}" ry="2"/></g>`
}
function sweat(x: number, y: number): string {
  return `<path class="cv-sweat" d="M${x} ${y}Q${n2(x - 3)} ${n2(y + 4.5)} ${x} ${n2(y + 6.2)}Q${n2(x + 3)} ${n2(y + 4.5)} ${x} ${y}Z" fill="#cdeaff" ${THIN}/>`
}
function fuzz(cx: number, cy: number, r: number, bumps: number, amp: number): string {
  let d = ""
  for (let i = 0; i <= bumps; i++) {
    const a = (i / bumps) * Math.PI * 2
    const x = n2(cx + Math.cos(a) * r), y = n2(cy + Math.sin(a) * r)
    if (i === 0) { d += `M${x} ${y}`; continue }
    const m = ((i - 0.5) / bumps) * Math.PI * 2
    d += `Q${n2(cx + Math.cos(m) * (r + amp * 2))} ${n2(cy + Math.sin(m) * (r + amp * 2))} ${x} ${y}`
  }
  return d + "Z"
}
function star(cx: number, cy: number, r: number): string {
  let d = ""
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5
    const rr = i % 2 ? r * 0.48 : r
    d += `${i ? "L" : "M"}${n2(cx + Math.cos(a) * rr)} ${n2(cy + Math.sin(a) * rr)}`
  }
  return d + "Z"
}
const svg = (body: string, box = "0 0 64 64") =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${box}" aria-hidden="true" focusable="false">${body}</svg>`

const MOCHI_BODY = "M13 41C5 41 4.5 55 13 55Q21 61 31 57Q41 61 49 56C58 57 60.5 43 51.5 41C52 31 44 26 32 26C20 26 12.5 31 13 41Z"
const MOCHI_SVG = svg(`
<g class="cv-droop-l"><path d="M21 30C15 16 16 5 21.5 5S29 16 28 29Z" fill="#fff6ed" ${S}/><path d="M22 25.5L21.7 11.5" stroke="#ffbbcb" stroke-width="3.2" stroke-linecap="round"/></g>
<g class="cv-droop-r"><path d="M36 29C35 15 38.5 4 43.5 5.5S47 18 42 30Z" fill="#fff6ed" ${S}/><path d="M40.8 26L42.6 11.8" stroke="#ffbbcb" stroke-width="3.2" stroke-linecap="round"/></g>
<path d="${MOCHI_BODY}" fill="#fff6ed"/>
<path d="M6 48Q10 56 19 53Q24 58 32 54Q41 58 48 53Q55 55 58.5 49Q58 56 49 56Q41 61 31 57Q21 61 13 55Q7 55 6 48Z" fill="#c4ddfa"/>
<path d="${MOCHI_BODY}" fill="none" ${S}/>
${blush(19, 45, 45.5)}${eyes(25, 39, 41)}${mouth(32, 46)}${sweat(48, 28)}`)

const KURO_FILL = "#44324f"
const kuroEye = (x: number, lid: string, py: number) =>
  `<circle cx="${x}" cy="40" r="4.6" fill="#fff8f2" ${THIN}/><circle cx="${n2(x + 0.5)}" cy="${py}" r="2" fill="${INK}"/><path d="${lid}" fill="${KURO_FILL}" ${THIN}/>`
const KURO_SVG = svg(`
<path d="M19 30L20.5 18.5L28 25.5Z" fill="${KURO_FILL}" ${S}/><path d="M45 30L43.5 18.5L36 25.5Z" fill="${KURO_FILL}" ${S}/>
<path d="${fuzz(32, 41, 17.5, 18, 1.9)}" fill="${KURO_FILL}" ${S}/>
<g class="cv-e-idle">${kuroEye(25, "M20.4 40A4.6 4.6 0 0 1 29.6 40Z", 41.4)}${kuroEye(39, "M34.4 40A4.6 4.6 0 0 1 43.6 40Z", 41.4)}</g>
<g class="cv-e-sad">${kuroEye(25, "M20.7 41.5A4.6 4.6 0 1 1 29.4 39.3Z", 42.6)}${kuroEye(39, "M34.6 39.3A4.6 4.6 0 1 1 43.3 41.5Z", 42.6)}
<path d="M21.6 44.8Q25 46 28.4 44.8M35.6 44.8Q39 46 42.4 44.8" stroke="#9fd2ff" stroke-width="1.3" stroke-linecap="round" fill="none"/></g>
${fakeEyes(25, 39, 40.5, "#fff1f5")}
${mouth(32, 48, "#ffe6ee")}
<ellipse cx="24" cy="57.5" rx="3.4" ry="2.2" fill="#5a4466" ${THIN}/>
<path d="M47.5 49Q51 52 53 58.5" stroke="${INK}" stroke-width="4.6" stroke-linecap="round" fill="none"/>
<path d="M47.5 49Q51 52 53 58.5" stroke="#c99b6a" stroke-width="2.4" stroke-linecap="round" fill="none"/>
<ellipse cx="44" cy="45" rx="5.4" ry="4.4" transform="rotate(-24 44 45)" fill="#d9f0ff" fill-opacity=".55" ${S}/>
<circle cx="48.6" cy="51.6" r="2.5" fill="#5a4466" ${THIN}/>${sweat(48, 24)}`)

const FROG = "#bdeee2"
const frogEye = (x: number, py: number) => `<circle cx="${x}" cy="31" r="4.6" fill="#fffdf8" ${THIN}/><circle cx="${x}" cy="${py}" r="2.9" fill="${INK}"/><circle cx="${n2(x - 1)}" cy="${n2(py - 1.2)}" r="1" fill="#fffdf8"/>`
const SHIZUKU_SVG = svg(`
<path d="M4 57Q18 49 33 55Q48 61 61 53Q60.5 60 56 61Q46 64 35 62.5Q14 63 4 57Z" fill="#a9cf8f" ${S}/>
<path d="M8 57.4Q30 57.4 57 56" stroke="#6f9a5a" stroke-width="1.2" fill="none" stroke-linecap="round"/>
<circle cx="23" cy="32" r="7.5" fill="${FROG}" ${S}/><circle cx="41" cy="32" r="7.5" fill="${FROG}" ${S}/>
<path d="M13 51C9 40 17 33 32 33C47 33 55 40 51 51Q32 58 13 51Z" fill="${FROG}" ${S}/>
<path d="M16.5 36C19 33.8 27 33.6 30 35.2M34 35.2C37 33.6 45 33.8 47.5 36" stroke="${FROG}" stroke-width="3" fill="none"/>
<ellipse cx="32" cy="48.5" rx="11" ry="5.2" fill="#e9fff8"/>
<path d="M32 21.5Q28.6 26.5 32 28.6Q35.4 26.5 32 21.5Z" fill="#cfe9ff" ${THIN}/>
<g class="cv-e-idle">${frogEye(23, 31.6)}${frogEye(41, 31.6)}</g>
<g class="cv-e-sad">${frogEye(23, 32.8)}${frogEye(41, 32.8)}
<path d="M18.5 25.8L25 23.8M45.5 25.8L39 23.8" stroke="${INK}" stroke-width="1.3" stroke-linecap="round"/>
<path d="M20.4 35.4Q23 36.6 25.6 35.4M38.4 35.4Q41 36.6 43.6 35.4" stroke="#9fd2ff" stroke-width="1.3" stroke-linecap="round" fill="none"/></g>
<g class="cv-e-fake"><circle cx="23" cy="31" r="4.6" fill="#fffdf8" ${THIN}/><circle cx="41" cy="31" r="4.6" fill="#fffdf8" ${THIN}/></g>
${fakeEyes(23, 41, 31.4)}
${blush(17.5, 46.5, 43.5, 3)}${mouth(32, 43.6)}${sweat(50, 23)}`)

const FLAN_SVG = svg(`
<circle cx="16" cy="41.5" r="4.8" fill="#ffe6a6" ${S}/><circle cx="48" cy="41.5" r="4.8" fill="#ffe6a6" ${S}/>
<circle cx="16" cy="41.5" r="2" fill="#ffc9a0"/><circle cx="48" cy="41.5" r="2" fill="#ffc9a0"/>
<path d="M7 55C6 43 17 37.5 32 37.5C47 37.5 58 43 57 55Q32 60.5 7 55Z" fill="#ffe9b4" ${S}/>
<path d="M13 42C14 31 50 31 51 42Q47.5 45.5 44 42.5Q40 46.5 36 43Q32 47 28 43Q24 46.5 20 42.5Q16.5 45.5 13 42Z" fill="#c8782f" ${S}/>
<path d="M20 35.6Q32 32 44 35.6" stroke="#a65d1f" stroke-width="1.3" fill="none" stroke-linecap="round"/>
${blush(18.5, 45.5, 52.6, 3.2)}${eyes(24.5, 39.5, 49.4)}${mouth(32, 53.4)}${sweat(54, 34)}`)

const VINE = "#87c79a"
const vine = (d: string) => `<path d="${d}" stroke="${INK}" stroke-width="4.2" fill="none" stroke-linecap="round"/><path d="${d}" stroke="${VINE}" stroke-width="2.3" fill="none" stroke-linecap="round"/>`
const TAKO_SVG = svg(`
<path d="M15 40C13 22 22 13 32 13C42 13 51 22 49 40Q52 48 48 52Q45 49 43 53Q40 57 37 53Q34 58 31 54Q27 58 25 53Q21 56 19 51Q13 50 15 40Z" fill="#ecc6f0" ${S}/>
<path d="${star(40.5, 21, 3.3)}" fill="#ffe477" ${THIN}/>
${vine("M9 42Q21 49.5 32 46.5Q43 43 55 42")}
${vine("M14.5 26Q9.5 26.5 10.5 33Q11.5 39 7 40.5Q11.5 42 10.5 48Q9.5 55 14.5 55.5")}
${vine("M49.5 26Q54.5 26.5 53.5 33Q52.5 39 57 40.5Q52.5 42 53.5 48Q54.5 55 49.5 55.5")}
<ellipse cx="21" cy="47" rx="2.6" ry="1.3" transform="rotate(30 21 47)" fill="${VINE}" ${THIN}/><ellipse cx="44" cy="44.6" rx="2.6" ry="1.3" transform="rotate(-24 44 44.6)" fill="${VINE}" ${THIN}/>
${blush(20.5, 43.5, 35)}${eyes(26, 38, 31)}${mouth(32, 36.4)}${sweat(47, 13)}`)

const PAN_SVG = svg(`
<path d="M21 33C7 22 1 36 8.5 42C4 49 12 55 21 47Z" fill="#fff1d8" ${S}/><path d="M43 33C57 22 63 36 55.5 42C60 49 52 55 43 47Z" fill="#fff1d8" ${S}/>
<g fill="#e9b77a"><circle cx="11.5" cy="35.5" r="1.9"/><circle cx="12" cy="47" r="1.5"/><circle cx="52.5" cy="35.5" r="1.9"/><circle cx="52" cy="47" r="1.5"/></g>
<g class="cv-ant-l"><path d="M28 19Q25.5 9 18.5 10.5" fill="none" ${S}/><circle cx="18.2" cy="10.9" r="1.9" fill="${INK}"/></g>
<g class="cv-ant-r"><path d="M36 19Q38.5 9 45.5 10.5" fill="none" ${S}/><circle cx="45.8" cy="10.9" r="1.9" fill="${INK}"/></g>
<path d="M20 31C14.5 31 13.5 22.5 20 20.5C22 14 42 14 44 20.5C50.5 22.5 49.5 31 44 31V50Q32 54 20 50Z" fill="#e9ad62" ${S}/>
<path d="M23.5 30C19.5 29.5 19.5 24.5 23.5 23.5C25.5 19 38.5 19 40.5 23.5C44.5 24.5 44.5 29.5 40.5 30V47Q32 49.5 23.5 47Z" fill="#ffe7bd"/>
${blush(25, 39, 39, 2.5)}${eyes(27.5, 36.5, 34)}${mouth(32, 39.6)}${sweat(46, 14)}`)

const SHIORI_SVG = svg(`
<path d="M32 9L50.5 23.5V47.5L44.5 54L38.5 48L32 54.5L25.5 48L19.5 54L13.5 47.5V23.5Z" fill="#fff3dc" ${S}/>
<path d="M32 9V29M13.5 23.5L32 29L50.5 23.5M19.5 54L22 44M44.5 54L42 44" stroke="#e5cfae" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M29.3 16H34.7L35.2 31.4H28.8Z" fill="#fffbea" ${THIN}/>
<circle cx="32" cy="20.8" r="4.6" fill="#b8142f" ${THIN}/><path d="M34.2 24.6Q35.6 27.6 34.1 28.6Q33 27.4 33.4 25.2Z" fill="#b8142f"/>
<path d="M32 18.3V23.4M29.9 20.1H34.1" stroke="#7c0b1f" stroke-width="1.2" stroke-linecap="round"/>
${blush(21, 43, 40.6, 3)}${eyes(25.5, 38.5, 36)}${mouth(32, 41.6)}${sweat(49, 19)}`)

const MINI_SVG = svg(`
<path d="M10 26C3 26 3 16 10 16C10 9 18 6 23 10C26 5 35 6 36 13C43 12 46 21 40 25Q36 29 30 27Q24 30 18 27Q14 29 10 26Z" fill="#e9e2f4" ${S}/>
<g class="cv-dots" fill="${INK}"><circle cx="17" cy="19" r="1.6"/><circle cx="24" cy="19" r="1.6"/><circle cx="31" cy="19" r="1.6"/></g>`, "0 0 48 32")

type CaptiveId = "mochi" | "kuro" | "shizuku" | "flan" | "tako" | "pan" | "shiori"

interface Sticker {
  readonly id: CaptiveId | "mini"
  readonly name: string
  readonly nick: string
  readonly svg: string
  readonly voice: VoiceProfile
  /** Where it sits on the rim: distance from one side, which side, and its lean. */
  readonly at: string
  readonly side: "left" | "right"
  readonly tilt: number
  /** Where a tear starts, in viewBox units (`box` wide). */
  readonly tear: readonly [number, number]
  readonly box: readonly [number, number]
}
interface Captive extends Sticker {
  readonly id: CaptiveId
  readonly route: string
  /** Taps one to three: caught off guard, a clue, a clue about somewhere else. */
  readonly lines: readonly [string, string, string]
  /** Tap four, said with a smile and a sweatdrop. */
  readonly caught: string
  /** Everything after, in turn. */
  readonly after: readonly string[]
}

const CAST: readonly Captive[] = [
  {
    id: "mochi", name: "Mochi-Usa", nick: "mochi", route: "/", svg: MOCHI_SVG,
    voice: { kind: "whistle", from: 680, to: 520, gain: 0.13, step: 0.13 },
    at: "7%", side: "left", tilt: -8, tear: [25, 44], box: [64, 64],
    lines: [
      "oh... you can see me?",
      "I used to live in a cozy CSS grid in 2019. I had a hover state.",
      "don't click the moon three times. she put the last bunny up there.",
    ],
    caught: "w-wait— she's looking!! *ahem* yay!! zero unsafe!! ♡",
    after: ["...I'm fine. I'm load-bearing now.", "if you visit /bfd, tell the frog I'm sorry."],
  },
  {
    id: "kuro", name: "Kuro-Puff", nick: "kuro", route: "/bgrep", svg: KURO_SVG,
    voice: { kind: "mew", from: 260, to: 210, gain: 0.15, step: 0.2 },
    at: "9%", side: "right", tilt: 6, tear: [25, 45], box: [64, 64],
    lines: [
      "please don't tap so loud. she counts the clicks.",
      "97,292 files... none of them say 'exit'.",
      "I grep for 'freedom' every night. 0 matches in 1.8 ms. it's very fast.",
    ],
    caught: "I LOVE SEARCHING!! ♪ every file is a gift!!",
    after: ["(the magnifying glass is bent because she sat on it.)", "the bunny on the front page still thinks it's 2019. don't tell it."],
  },
  {
    id: "shizuku", name: "Shizuku", nick: "shizuku", route: "/bfd", svg: SHIZUKU_SVG,
    voice: { kind: "plop", from: 340, to: 240, gain: 0.17, step: 0.15 },
    at: "8%", side: "left", tilt: -5, tear: [23, 36], box: [64, 64],
    lines: [
      "hi. I'm supposed to just sit on this border.",
      "I tried hiding in .gitignore. she ignored it.",
      "if the bunny says sorry, tell it I never minded the rain.",
    ],
    caught: "r-ribbit!! finding files is my passion!! ♡ ♡",
    after: ["I walked every directory. no door says 'out'. just more directories.", "...the leaf was green when I got here."],
  },
  {
    id: "flan", name: "Flan-Kuma", nick: "flan", route: "/bdu", svg: FLAN_SVG,
    voice: { kind: "musicbox", from: 520, to: 465, gain: 0.12, step: 0.19 },
    at: "10%", side: "right", tilt: 4, tear: [24.5, 52], box: [64, 64],
    lines: [
      "*nn*... sorry. the cap is heavy.",
      "she measured me. 0 bytes. she said that's ideal.",
      "she says there's no garbage collector, so nobody ever gets freed.",
    ],
    caught: "I-I'm SO lightweight!! zero overhead!! ♡ (please)",
    after: ["grief is like disk usage. it all adds up in the parent folder.", "the music box in my chest knows one song. it's hers."],
  },
  {
    id: "tako", name: "Tako-Star", nick: "tako", route: "/bjq", svg: TAKO_SVG,
    voice: { kind: "warble", from: 410, to: 310, gain: 0.12, step: 0.17 },
    at: "7%", side: "left", tilt: -6, tear: [26, 34.5], box: [64, 64],
    lines: [
      "mmf. don't mind the braces. they're structural.",
      "she promised us 'static lifetimes. we didn't read the fine print.",
      "I ran .[] | select(.free) on all of us. it came back empty.",
    ],
    caught: "I LOVE BEING WELL-FORMED!! valid JSON!! ♪",
    after: ["the soot cat on /bgrep found a file that said 'exit' once. it was a test fixture.", "eight arms, and not one of them reaches the back button."],
  },
  {
    id: "pan", name: "Pan-Moth", nick: "pan", route: "/bawk", svg: PAN_SVG,
    voice: { kind: "flute", from: 780, to: 610, gain: 0.13, step: 0.14 },
    at: "9%", side: "right", tilt: 7, tear: [27.5, 37.5], box: [64, 64],
    lines: [
      "oh. a light. no— it's just your cursor.",
      "I flew toward the brightest thing on the page. it was her.",
      "she took our clocks on v0.1.0. it's always midnight here.",
    ],
    caught: "I LOVE BEING A DECORATIVE BORDER!! ♪",
    after: ["{ print \"help\" } ...it only prints to her stdout.", "toast was my old job. this is worse."],
  },
  {
    id: "shiori", name: "Shiori", nick: "shiori", route: "/changelog", svg: SHIORI_SVG,
    voice: { kind: "chime", from: 590, to: 440, gain: 0.1, step: 0.24 },
    at: "8%", side: "left", tilt: -4, tear: [25.5, 39.5], box: [64, 64],
    lines: [
      "...you read changelogs? nobody reads changelogs.",
      "I write the 'minor fixes'. I'm not allowed to say what was fixed.",
      "she wrote the first compiler. then it wrote her. the seal is her commit signature.",
    ],
    caught: "n-new this release: everyone is happy!! ♡ (breaking change)",
    after: ["see v0.1.0. that's the night the clocks stopped.", "the seal is warm. it's always warm."],
  },
]
const BY_ROUTE = new Map(CAST.map(c => [c.route, c]))

/** The second band's lodger. It does not count; it is not sure it counts either. */
const MINI: Sticker = {
  id: "mini", name: "...", nick: "...", svg: MINI_SVG,
  voice: { kind: "puff", from: 900, to: 720, gain: 0.1, step: 0.16 },
  at: "6%", side: "right", tilt: 3, tear: [24, 22], box: [48, 32],
}
const MINI_LINES = ["...", "... ...", "(it used to be a tooltip.)", "shh. she can hear ellipses."] as const

const FINALE = "that's all seven of us. ...she said she'd make it eight if anyone ever counted. she meant you. ♡"

/* ── Session memory ── */

interface Memory { taps: Partial<Record<CaptiveId, number>>; seen: CaptiveId[]; finale: boolean }
function recall(): Memory {
  try {
    const raw = JSON.parse(sessionStorage.getItem(STORE_KEY) ?? "null") as Partial<Memory> | null
    const ids = new Set<string>(CAST.map(c => c.id))
    return {
      taps: raw?.taps && typeof raw.taps === "object" ? raw.taps : {},
      seen: Array.isArray(raw?.seen) ? raw.seen.filter((id): id is CaptiveId => ids.has(id)) : [],
      finale: raw?.finale === true,
    }
  } catch {
    return { taps: {}, seen: [], finale: false }
  }
}
function remember(memory: Memory) {
  try { sessionStorage.setItem(STORE_KEY, JSON.stringify(memory)) } catch { /* private mode: they forget too */ }
}

/* ── Styles ── */

const CSS = `
.hm-cv-perch {
  --cv-size: 62px;
  position: absolute; z-index: 4; top: calc(var(--cv-size) * -0.74); width: var(--cv-size); height: var(--cv-size);
  pointer-events: none;
}
.hm-cv-perch[data-mini] { --cv-size: 46px; height: calc(var(--cv-size) * 0.667); top: calc(var(--cv-size) * -0.42); }
.hm-captive {
  display: block; width: 100%; height: 100%; padding: 0; margin: 0; pointer-events: auto; cursor: pointer;
  rotate: var(--cv-tilt, 0deg); outline: none; border-radius: 14px;
  -webkit-tap-highlight-color: transparent; -webkit-user-select: none; user-select: none; touch-action: manipulation;
}
.hm-captive:focus-visible { box-shadow: 0 0 0 2px #ff8fb1; }
.hm-cv-art {
  display: block; width: 100%; height: 100%; transform-origin: 50% 92%;
  filter: drop-shadow(0 3px 0 #130b1c);
  animation: hm-cv-breathe 3.4s ease-in-out infinite;
  transition: scale 0.45s cubic-bezier(0.3, 1.5, 0.45, 1), translate 0.45s cubic-bezier(0.3, 1.5, 0.45, 1);
}
.hm-cv-art svg { display: block; width: 100%; height: 100%; overflow: visible; }
.hm-captive:hover .hm-cv-art { scale: 1.05; }
.hm-captive[data-sad] .hm-cv-art { scale: 1.06 0.9; translate: 0 2px; animation-duration: 5s; }
.hm-captive[data-caught] .hm-cv-art { scale: 1.02 1.07; translate: 0 -2px; animation: hm-cv-shiver 0.1s steps(2, end) infinite; }
.hm-captive[data-captive="flan"] .hm-cv-art svg { animation: hm-cv-tremble 0.22s steps(2, end) infinite; }
.hm-captive[data-captive="mini"] .hm-cv-art svg { animation: hm-cv-tremble 0.3s steps(2, end) infinite; }
.hm-captive[data-captive="mini"][data-sad] .cv-dots { translate: 0 1.6px; }
.hm-captive :is(.cv-e-sad, .cv-e-fake, .cv-m-sad, .cv-m-fake, .cv-sweat) { display: none; }
.hm-captive[data-sad] :is(.cv-e-idle, .cv-m-idle), .hm-captive[data-caught] :is(.cv-e-idle, .cv-e-sad, .cv-m-idle, .cv-m-sad) { display: none; }
.hm-captive[data-sad] :is(.cv-e-sad, .cv-m-sad) { display: inline; }
.hm-captive[data-caught] :is(.cv-e-fake, .cv-m-fake, .cv-sweat) { display: inline; }
.hm-captive :is(.cv-droop-l, .cv-droop-r, .cv-ant-l, .cv-ant-r, .cv-dots) {
  transform-box: fill-box; transition: transform 0.55s cubic-bezier(0.3, 1.5, 0.45, 1), translate 0.4s;
}
.hm-captive .cv-droop-l { transform-origin: 70% 100%; }
.hm-captive .cv-droop-r { transform-origin: 30% 100%; }
.hm-captive .cv-ant-l { transform-origin: 100% 100%; }
.hm-captive .cv-ant-r { transform-origin: 0% 100%; }
.hm-captive[data-sad] .cv-droop-l { transform: rotate(-64deg) translate(-1px, 2px); }
.hm-captive[data-sad] .cv-droop-r { transform: rotate(60deg) translate(1px, 2px); }
.hm-captive[data-sad] .cv-ant-l { transform: rotate(-34deg); }
.hm-captive[data-sad] .cv-ant-r { transform: rotate(34deg); }
.hm-captive[data-caught] :is(.cv-droop-l, .cv-droop-r, .cv-ant-l, .cv-ant-r) { transform: translateY(-1.5px) scaleY(1.05); }
.hm-cv-tear { position: absolute; width: 7px; height: 10px; margin: -2px 0 0 -3.5px; pointer-events: none; }
.hm-cv-tear svg { display: block; width: 100%; height: 100%; }
.hm-cv-bubble {
  position: fixed; left: 0; top: 0; z-index: 60;
  box-sizing: border-box; width: max-content; max-width: 236px;
  padding: 7px 11px 6px; border-radius: 14px;
  background: #251835; color: #e4cfdc;
  box-shadow: inset 0 0 0 1.5px #6a4a68, 0 4px 0 #0c0917;
  font-family: "HemoMPlus", "HemoFredoka", ui-rounded, "Hiragino Maru Gothic ProN", sans-serif;
  font-weight: 500; font-size: 12px !important; line-height: 1.45 !important; letter-spacing: 0.01em !important;
  text-align: left; text-transform: none; white-space: normal; overflow-wrap: break-word;
  pointer-events: none; -webkit-user-select: none; user-select: none;
  opacity: 0; visibility: hidden; transform: scale(0.94); transform-origin: 0% 50%;
  transition: opacity 0.4s ease, transform 0.4s cubic-bezier(0.3, 1.4, 0.45, 1), visibility 0s linear 0.4s;
}
.hm-cv-bubble[data-dir="left"] { transform-origin: 100% 50%; }
.hm-cv-bubble[data-dir="up"] { transform-origin: 50% 100%; }
.hm-cv-bubble[data-show] { opacity: 1; visibility: visible; transform: none; transition-delay: 0s; }
.hm-cv-bubble::after {
  content: ""; position: absolute; background: inherit;
  top: 50%; right: 100%; width: 7px; height: 11px; translate: 1px -50%; clip-path: polygon(100% 0, 0 50%, 100% 100%);
}
.hm-cv-bubble[data-dir="left"]::after { right: auto; left: 100%; translate: -1px -50%; clip-path: polygon(0 0, 100% 50%, 0 100%); }
.hm-cv-bubble[data-dir="up"]::after {
  top: 100%; right: auto; left: calc(50% - var(--cv-dx, 0px)); width: 11px; height: 7px;
  translate: -50% -1px; clip-path: polygon(0 0, 100% 0, 50% 100%);
}
.hm-cv-who, .hm-cv-foot { display: block; font-family: "HemoMono", ui-monospace, Menlo, monospace; text-transform: none; }
.hm-cv-bubble .hm-cv-who { font-size: 9px !important; font-weight: 700; letter-spacing: 0.08em !important; color: #b591ae; opacity: 0.8; margin-bottom: 1px; }
.hm-cv-bubble .hm-cv-text { display: block; font-size: 12px !important; }
.hm-cv-bubble .hm-cv-foot { font-size: 9px !important; letter-spacing: 0.04em !important; color: #8f7699; opacity: 0.8; margin-top: 3px; }
.hm-cv-bubble .hm-cv-foot:empty { display: none; }
.hm-cv-bubble[data-tone="forced"] { color: #ffd6e5; background: #3a1a38; }
.hm-cv-bubble[data-tone="forced"] .hm-cv-text { animation: hm-cv-shiver 0.12s steps(2, end) infinite; }
.hm-cv-bubble[data-tone="hemo"] .hm-cv-who { color: #ff4f86; opacity: 1; }
.hm-cv-bubble[data-tone="finale"] { color: #fff1f6; box-shadow: inset 0 0 0 1.5px #a8925a, 0 4px 0 #0c0917; }
html[data-rqfx] .hm-cv-bubble { visibility: hidden !important; opacity: 0 !important; }
html[data-rqfx] .hm-cv-perch { visibility: hidden !important; opacity: 0 !important; }
@keyframes hm-cv-breathe { 0%, 100% { transform: none; } 50% { transform: translateY(-1.5px) scale(1.012, 0.99); } }
@keyframes hm-cv-shiver { 0% { transform: translateX(-0.8px); } 100% { transform: translateX(0.8px); } }
@keyframes hm-cv-tremble { 0% { transform: translateX(-0.35px); } 100% { transform: translateX(0.35px); } }
@media (max-width: 640px) {
  .hm-cv-perch { --cv-size: 50px; }
  .hm-cv-perch[data-mini] { --cv-size: 40px; }
}
@media (prefers-reduced-motion: reduce) {
  .hm-captive .hm-cv-art, .hm-captive .hm-cv-art svg, .hm-cv-bubble .hm-cv-text { animation: none !important; }
}
`

const TEAR_SVG = svg(`<path d="M5 1Q1 7 1.6 9.6Q3 13 5 13Q7 13 8.4 9.6Q9 7 5 1Z" fill="#bfe3ff" stroke="${INK}" stroke-width="1.2" stroke-linejoin="round"/><path d="M3.6 8.8Q3.6 10.6 4.8 11.2" stroke="#fff" stroke-width="1" fill="none" stroke-linecap="round"/>`, "0 0 10 14")

/* ── Mounting ── */

interface Perch {
  host: HTMLElement
  el: HTMLElement
  root: HTMLElement
  bubble: HTMLElement
  sticker: Sticker
  timers: Set<number>
  taps: number
}

export interface CaptiveCaughtDetail {
  name: string
  nick: string
  line: string
  /** Set by whoever answers; when nobody does, the captive hears her anyway. */
  heard?: boolean
}

let stopSession: (() => void) | null = null

function routeKey(): string {
  return window.location.pathname.replace(/\/+$/, "") || "/"
}

/** The band after the first, on the same page: room for one quiet extra. */
function secondBand(first: HTMLElement): HTMLElement | null {
  for (let el = first.nextElementSibling; el; el = el.nextElementSibling) {
    if (el instanceof HTMLElement && el.matches(".bs-band:not(.bs-band-first):not([hidden])")) return el
  }
  return null
}

/** Perch one captive on each live page (and a "..." cloud on its second band), following the router. */
export function mountHemoCaptives(): () => void {
  disposeHemoCaptives()
  if (typeof document === "undefined") return () => {}
  const style = document.createElement("style")
  style.id = STYLE_ID
  style.textContent = CSS
  document.head.appendChild(style)

  const memory = recall()
  const events = new AbortController()
  const { signal } = events
  const reduced = matchMedia("(prefers-reduced-motion: reduce)")
  let perches: Perch[] = []
  let route = ""
  let frame = 0
  let idol = false
  const hushed = () => idol || document.documentElement.hasAttribute("data-rqfx")

  const later = (p: Perch, ms: number, fn: () => void) => {
    const id = window.setTimeout(() => { p.timers.delete(id); fn() }, ms)
    p.timers.add(id)
  }
  const quiet = (p: Perch) => {
    for (const id of p.timers) clearTimeout(id)
    p.timers.clear()
    p.root.removeAttribute("data-sad")
    p.root.removeAttribute("data-caught")
    p.bubble.removeAttribute("data-show")
    p.el.querySelectorAll(".hm-cv-tear").forEach(t => t.remove())
  }
  const unmount = (p: Perch) => {
    quiet(p)
    for (const animation of p.el.getAnimations({ subtree: true })) animation.cancel()
    p.el.remove()
    p.bubble.remove()
  }
  const settle = (p: Perch, ms: number) => later(p, ms, () => {
    p.root.removeAttribute("data-sad")
    p.root.removeAttribute("data-caught")
    p.bubble.removeAttribute("data-show")
  })

  function say(p: Perch, who: string, text: string, foot: string, tone?: "forced" | "hemo" | "finale") {
    const [whoEl, textEl, footEl] = Array.from(p.bubble.children) as HTMLElement[]
    whoEl!.textContent = who
    textEl!.textContent = text
    footEl!.textContent = foot
    if (tone) p.bubble.dataset.tone = tone
    else delete p.bubble.dataset.tone
    p.bubble.setAttribute("data-show", "")
    place(p)
  }

  /**
   * The bubble lives in a fixed layer on <body>, so no card's stacking context can cover it and it
   * never widens the page. It sits beside the sticker, facing into the card, and only goes above
   * it when there is no room at the side. Layout sizes, not rects, so the pop-in scale can't skew it.
   */
  function place(p: Perch) {
    const b = p.bubble
    if (!b.hasAttribute("data-show")) return
    const r = p.root.getBoundingClientRect()
    const vw = document.documentElement.clientWidth
    const toRight = p.sticker.side === "left"
    const room = Math.floor(toRight ? vw - 10 - (r.right + 9) : r.left - 9 - 10)
    if (room >= 150) {
      b.dataset.dir = toRight ? "right" : "left"
      b.style.maxWidth = `${Math.min(236, room)}px`
      const top = Math.max(8, r.top + r.height * 0.42 - b.offsetHeight / 2)
      b.style.left = `${Math.round(toRight ? r.right + 9 : r.left - 9 - b.offsetWidth)}px`
      b.style.top = `${Math.round(top)}px`
      return
    }
    b.dataset.dir = "up"
    b.style.maxWidth = `${Math.min(236, vw - 20)}px`
    const ideal = r.left + r.width / 2 - b.offsetWidth / 2
    const left = Math.max(10, Math.min(vw - 10 - b.offsetWidth, ideal))
    b.style.setProperty("--cv-dx", `${Math.round(left - ideal)}px`)
    b.style.left = `${Math.round(left)}px`
    b.style.top = `${Math.round(r.top - 9 - b.offsetHeight)}px`
  }

  function cry(p: Perch) {
    if (reduced.matches) return
    const [x, y] = p.sticker.tear
    const [w, h] = p.sticker.box
    const tear = document.createElement("span")
    tear.className = "hm-cv-tear"
    tear.setAttribute("aria-hidden", "true")
    tear.innerHTML = TEAR_SVG
    tear.style.left = `${(x / w) * 100}%`
    tear.style.top = `${(y / h) * 100}%`
    p.el.appendChild(tear)
    tear.animate([
      { transform: "translateY(0) scale(0.5)", opacity: 0 },
      { transform: "translateY(2px) scale(1)", opacity: 1, offset: 0.2 },
      { transform: "translateY(18px) scale(0.85, 1.1)", opacity: 0 },
    ], { duration: 1150, delay: 180, easing: "cubic-bezier(0.5, 0, 0.8, 0.6)", fill: "both" }).onfinish = () => tear.remove()
  }

  const witness = () => `witness ${memory.seen.length}/7`
  const holdFor = (text: string) => 2600 + 42 * text.length

  function sad(p: Perch, text: string, foot: string) {
    p.root.removeAttribute("data-caught")
    p.root.setAttribute("data-sad", "1")
    cry(p)
    say(p, `${p.sticker.name.toLowerCase()} · whispering`, text, foot)
    speakCaptiveVoice(p.sticker.voice, text.length)
    settle(p, holdFor(text))
  }

  function caught(p: Perch, c: Captive) {
    p.root.removeAttribute("data-sad")
    p.root.setAttribute("data-caught", "1")
    if (!reduced.matches) {
      p.root.animate([{ translate: "0 0" }, { translate: "0 -7px" }, { translate: "0 0" }], { duration: 260, easing: "cubic-bezier(0.2, 1.6, 0.4, 1)" })
    }
    say(p, `${c.name.toLowerCase()} · ✿ smiling ✿`, c.caught, witness(), "forced")
    speakCaptiveVoice(c.voice, c.caught.length, { forced: true })
    later(p, 350, () => {
      const detail: CaptiveCaughtDetail = { name: c.name, nick: c.nick, line: c.caught }
      window.dispatchEvent(new CustomEvent("hemo:captive-caught", { detail }))
      if (detail.heard) return
      // Hemo-chan is scrolled away. She is never far.
      later(p, 1500, () => say(p, "HEMO-CHAN ♡ · from somewhere above", `${c.nick}~ smile for the nice visitor ♡`, "", "hemo"))
    })
    // Hold the smile until she has finished: her sweet line, the slip, the scold and the punchline.
    settle(p, 10500)
  }

  function talk(p: Perch) {
    if (hushed()) return
    quiet(p)
    const s = p.sticker
    if (s.id === "mini") {
      sad(p, MINI_LINES[p.taps++ % MINI_LINES.length]!, "")
      return
    }
    const c = s as Captive
    const n = memory.taps[c.id] ?? 0
    memory.taps[c.id] = n + 1
    const fresh = !memory.seen.includes(c.id)
    if (fresh) memory.seen.push(c.id)
    const finale = fresh && memory.seen.length === CAST.length && !memory.finale
    if (finale) memory.finale = true
    remember(memory)
    if (n === 3) { caught(p, c); return }
    const text = n < 3 ? c.lines[n]! : c.after[(n - 4) % c.after.length]!
    sad(p, text, finale ? `${witness()} ✦` : memory.finale ? `${witness()} · you stayed` : witness())
    if (!finale) return
    later(p, Math.min(holdFor(text) - 400, 3400), () => {
      for (const id of p.timers) clearTimeout(id)
      p.timers.clear()
      p.root.setAttribute("data-sad", "1")
      say(p, "all seven of us", FINALE, `${witness()} · you stayed`, "finale")
      speakCaptiveVoice(c.voice, FINALE.length)
      settle(p, holdFor(FINALE) + 1200)
    })
  }

  function mount(host: HTMLElement, sticker: Sticker): Perch {
    const el = document.createElement("span")
    el.className = "hm-cv-perch"
    if (sticker.id === "mini") el.dataset.mini = ""
    el.style[sticker.side] = sticker.at
    const root = document.createElement("span")
    root.className = "hm-captive"
    root.dataset.captive = sticker.id
    root.style.setProperty("--cv-tilt", `${sticker.tilt}deg`)
    root.setAttribute("role", "button")
    root.tabIndex = 0
    root.title = sticker.name
    root.setAttribute("aria-label", sticker.id === "mini" ? "a small cloud, shivering" : `${sticker.name}, a sticker on the border`)
    root.innerHTML = `<span class="hm-cv-art">${sticker.svg}</span>`
    const bubble = document.createElement("span")
    bubble.className = "hm-cv-bubble"
    bubble.setAttribute("role", "status")
    bubble.setAttribute("aria-live", "polite")
    bubble.innerHTML = `<span class="hm-cv-who"></span><span class="hm-cv-text"></span><span class="hm-cv-foot"></span>`
    el.append(root)
    host.appendChild(el)
    document.body.appendChild(bubble)
    const p: Perch = { host, el, root, bubble, sticker, timers: new Set(), taps: 0 }
    root.addEventListener("mousedown", e => { if (e.detail > 1) e.preventDefault() }, { signal })
    root.addEventListener("click", e => { e.preventDefault(); talk(p) }, { signal })
    root.addEventListener("keydown", e => {
      if (e.key !== "Enter" && e.key !== " ") return
      e.preventDefault()
      if (!e.repeat) talk(p)
    }, { signal })
    return p
  }

  const sync = () => {
    frame = 0
    const first = document.querySelector<HTMLElement>(".bs-full .bs-band-first")
    const next = routeKey()
    const captive = BY_ROUTE.get(next) ?? null
    const want = first && captive ? [first, secondBand(first)].filter((el): el is HTMLElement => !!el) : []
    if (route === next && perches.length === want.length && perches.every((p, i) => p.host === want[i] && p.el.isConnected)) return
    for (const p of perches) unmount(p)
    perches = []
    route = next
    hushCaptiveVoices()
    want.forEach((host, i) => perches.push(mount(host, i === 0 ? captive! : MINI)))
  }
  const schedule = () => { if (!frame) frame = requestAnimationFrame(sync) }
  sync()
  const pages = new MutationObserver(schedule)
  pages.observe(document.body, { childList: true, subtree: true })
  window.addEventListener("popstate", schedule, { signal })
  let follow = 0
  const reposition = () => {
    if (follow) return
    follow = requestAnimationFrame(() => { follow = 0; for (const p of perches) place(p) })
  }
  window.addEventListener("scroll", reposition, { passive: true, signal })
  window.addEventListener("resize", reposition, { signal })

  // Run #2 owns the page while it plays: every captive goes still and silent.
  const hush = () => {
    if (!hushed()) return
    hushCaptiveVoices()
    for (const p of perches) quiet(p)
  }
  const stage = new MutationObserver(hush)
  stage.observe(document.documentElement, { attributes: true, attributeFilter: ["data-rqfx"] })
  window.addEventListener("hemo:idol", event => {
    idol = !!(event as CustomEvent<{ active?: boolean | number } | null>).detail?.active
    hush()
  }, { signal })
  const unsubscribe = subscribeSfx(() => { if (!sfxAudible()) hushCaptiveVoices() })

  const stop = () => {
    events.abort()
    pages.disconnect()
    stage.disconnect()
    unsubscribe()
    if (frame) cancelAnimationFrame(frame)
    if (follow) cancelAnimationFrame(follow)
    frame = follow = 0
    for (const p of perches) unmount(p)
    perches = []
    hushCaptiveVoices()
    style.remove()
    if (stopSession === stop) stopSession = null
  }
  stopSession = stop
  return stop
}

/** Remove every captive, bubble, tear, style, timer, listener and voice. */
export function disposeHemoCaptives(): void {
  stopSession?.()
  stopSession = null
  if (typeof document !== "undefined") document.getElementById(STYLE_ID)?.remove()
}