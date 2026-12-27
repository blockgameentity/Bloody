// Shared filtered-noise and swept-sine Web Audio voice helpers.

/** A seeded LCG in [-1, 1), so OfflineAudioContext measurements are repeatable. */
function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2147483648 - 1 }
}

const noiseCaches = new WeakMap<BaseAudioContext, Map<string, AudioBuffer>>()

export function noiseBuffer(ac: BaseAudioContext, seconds: number, seed?: number): AudioBuffer {
  let map = noiseCaches.get(ac)
  if (!map) noiseCaches.set(ac, map = new Map())
  const key = `${seconds}:${seed ?? ""}`
  const hit = map.get(key)
  if (hit) return hit
  const buf = ac.createBuffer(1, Math.ceil(ac.sampleRate * seconds), ac.sampleRate)
  const data = buf.getChannelData(0)
  const next = seed === undefined ? () => Math.random() * 2 - 1 : lcg(seed)
  for (let i = 0; i < data.length; i++) data[i] = next()
  map.set(key, buf)
  return buf
}

export function panTo(ac: BaseAudioContext, pan: number, out: AudioNode, limit = 1, deadzone = 0): AudioNode {
  const clamped = Math.max(-limit, Math.min(limit, pan))
  if (Math.abs(clamped) < deadzone || typeof ac.createStereoPanner !== "function") return out
  const p = ac.createStereoPanner()
  p.pan.value = clamped
  p.connect(out)
  return p
}

export function swell(ac: BaseAudioContext, dest: AudioNode, t: number, peak: number, attack: number, length: number, linear = false): GainNode {
  const g = ac.createGain()
  g.gain.setValueAtTime(0.0001, t)
  if (linear) g.gain.linearRampToValueAtTime(peak, t + attack)
  else g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t + attack)
  g.gain.exponentialRampToValueAtTime(0.0001, t + length)
  g.connect(dest)
  return g
}

export function tone(ac: BaseAudioContext, out: AudioNode, t: number, from: number, to: number, length: number, pad = 0.008) {
  const o = ac.createOscillator()
  o.type = "sine"
  o.frequency.setValueAtTime(Math.max(40, from), t)
  o.frequency.exponentialRampToValueAtTime(Math.max(40, to), t + length)
  o.connect(out)
  o.start(t)
  o.stop(t + length + pad)
}

export function air(ac: BaseAudioContext, out: AudioNode, t: number, from: number, to: number, q: number, length: number, offset: number, buffer: AudioBuffer, pad = 0.008) {
  const src = ac.createBufferSource()
  const band = ac.createBiquadFilter()
  src.buffer = buffer
  band.type = "bandpass"
  band.Q.value = q
  band.frequency.setValueAtTime(Math.max(80, from), t)
  band.frequency.exponentialRampToValueAtTime(Math.max(80, to), t + length)
  src.connect(band).connect(out)
  src.start(t, offset, length + pad)
}

export function nextHeat(heat: number, last: number, now: number, decay: number, step: number): number {
  return Math.min(1, heat * Math.exp((last - now) / decay) + step)
}

/* ------------------------------------------------------------------ paper press */

/**
 * The page's plain UI sound: a soft paper press. Noise band-passed to roughly 450 to 1900 Hz with
 * a faint body, high-passed so nothing lands below 300 Hz, about 20 ms long. Copy presses and
 * lifts; the drop adds a small bubble. Each is rendered once, deterministically, at 48 kHz and
 * the browser resamples it to the device rate.
 */
export type Paper = "button" | "star" | "copy" | "drop"
const PAPER_RATE = 48000
const frames = (ms: number) => Math.round(ms * PAPER_RATE / 1000)

function biquad(x: Float32Array, type: "lp" | "hp" | "bp", hz: number, q: number): Float32Array {
  const w = 2 * Math.PI * hz / PAPER_RATE, c = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al
  const [b0, b1, b2] = type === "lp" ? [(1 - c) / 2, 1 - c, (1 - c) / 2] : type === "hp" ? [(1 + c) / 2, -(1 + c), (1 + c) / 2] : [al, 0, -al]
  const a1 = -2 * c / a0, a2 = (1 - al) / a0, n0 = b0 / a0, n1 = b1 / a0, n2 = b2 / a0
  const y = new Float32Array(x.length)
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0
  for (let i = 0; i < x.length; i++) {
    const v = n0 * x[i]! + n1 * x1 + n2 * x2 - a1 * y1 - a2 * y2
    x2 = x1; x1 = x[i]!; y2 = y1; y1 = v; y[i] = v
  }
  return y
}

/** Add a sine partial with a linear attack and exponential decay (ms), gliding by `glide`x. */
function sine(out: Float32Array, at: number, hz: number, amp: number, tau: number, atk: number, glide = 1, glideMs = 10) {
  const s0 = frames(at), a = Math.max(1, frames(atk)), k = 1000 / (tau * PAPER_RATE)
  let ph = 0
  for (let i = 0; s0 + i < out.length; i++) {
    const g = Math.exp(-i * k) * Math.min(1, i / a)
    if (g < 1e-5 && i > a) break
    ph += 2 * Math.PI * hz * Math.pow(glide, Math.min(1, i * 1000 / (glideMs * PAPER_RATE))) / PAPER_RATE
    out[s0 + i]! += amp * g * Math.sin(ph)
  }
}

/** Add a band-passed noise burst. */
function burst(out: Float32Array, amp: number, tau: number, atk: number, hz: number, q: number, len: number, seed: number) {
  const n = frames(len), next = lcg(seed), raw = new Float32Array(n), a = Math.max(1, frames(atk)), k = 1000 / (tau * PAPER_RATE)
  for (let i = 0; i < n; i++) raw[i] = next() * Math.exp(-i * k) * Math.min(1, i / a)
  const f = biquad(raw, "bp", hz, q)
  for (let i = 0; i < n && i < out.length; i++) out[i]! += amp * f[i]!
}

/** High-pass (4th-order Butterworth), fade the last `fade` ms to an exact zero, set the peak in dBFS. */
function finish(x: Float32Array, hp: number, peakDb: number, fade: number): Float32Array {
  const y = biquad(biquad(x, "hp", hp, 0.5412), "hp", hp, 1.3066), f = Math.min(y.length, frames(fade))
  for (let i = 0; i < f; i++) y[y.length - 1 - i]! *= i / f
  let peak = 0
  for (const v of y) peak = Math.max(peak, Math.abs(v))
  const g = peak > 0 ? Math.pow(10, peakDb / 20) / peak : 0
  for (let i = 0; i < y.length; i++) y[i]! *= g
  return y
}

function press(hz: number, peakDb: number, seed: number, len = 20): Float32Array {
  const y = new Float32Array(frames(len))
  burst(y, 1, 3.8, 1.4, hz, 0.75, len - 2, seed)
  sine(y, 0, hz * 0.82, 0.05, 3.5, 1)
  return finish(biquad(y, "lp", 1900, 0.7), 450, peakDb, 2)
}

/** A small bubble: a wet tick, then a resonance rising from 760 Hz as it closes. */
function plink(peakDb: number): Float32Array {
  const y = new Float32Array(frames(42))
  burst(y, 0.35, 0.6, 0.15, 3800, 1, 4, 9)
  sine(y, 1, 760, 1, 9, 0.8, 1.9, 16)
  sine(y, 1, 2280, 0.12, 4, 0.8, 1.6, 12)
  return finish(y, 420, peakDb, 6)
}

function layer(len: number, parts: [Float32Array, number][]): Float32Array {
  const y = new Float32Array(frames(len))
  for (const [x, at] of parts) { const s = frames(at); for (let i = 0; i < x.length && s + i < y.length; i++) y[s + i]! += x[i]! }
  return y
}

const PAPER_MAKE: Record<Paper, () => Float32Array> = {
  button: () => press(1000, -22, 5),
  star: () => press(1350, -23, 8),
  copy: () => layer(70, [[press(950, -21, 5), 0], [press(1500, -25, 6, 16), 46]]),
  // The drop is its own line so it can change on its own.
  drop: () => layer(44, [[press(700, -23, 11, 22), 0], [plink(-26), 2]]),
}
const paperPcm = new Map<Paper, Float32Array>()
const paperBuffers = new WeakMap<BaseAudioContext, Map<Paper, AudioBuffer>>()

function paperSamples(kind: Paper): Float32Array {
  let pcm = paperPcm.get(kind)
  if (!pcm) paperPcm.set(kind, pcm = PAPER_MAKE[kind]())
  return pcm
}

/** Play one paper press into any BaseAudioContext (live or offline). */
export function playPaper(ac: BaseAudioContext, kind: Paper, gain = 1, out: AudioNode = ac.destination): void {
  if (!(gain > 0.005)) return
  let map = paperBuffers.get(ac)
  if (!map) paperBuffers.set(ac, map = new Map())
  let buf = map.get(kind)
  if (!buf) {
    const pcm = paperSamples(kind)
    buf = ac.createBuffer(1, pcm.length, PAPER_RATE)
    buf.getChannelData(0).set(pcm)
    map.set(kind, buf)
  }
  const src = ac.createBufferSource()
  src.buffer = buf
  const g = Math.abs(gain - 1) > 0.001 ? ac.createGain() : null
  if (g) { g.gain.value = gain; src.connect(g).connect(out) } else src.connect(out)
  src.onended = () => { src.disconnect(); g?.disconnect() }
  src.start()
}
