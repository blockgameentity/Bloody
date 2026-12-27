// Playback wrapper for the native UI drum machine. Every voice is synthesized to
// interleaved stereo f32 samples by Blood (`BeatSound.blood`, using `pkg/audio`)
// inside the same WebAssembly module. This file only copies finished samples
// into cached AudioBuffers and schedules them through one shared gain bus.
import {sfxAudible, sfxContext, subscribeSfx} from "./bloodSfx"

export type BeatTrack = 0 | 1 | 2 | 3
const TICK_TRACK = 4

export interface BeatAudioExports {
  memory: WebAssembly.Memory
  blood_alloc: (size: number, align: number) => number
  blood_free: (ptr: number, size: number) => void
  beat_voice_frames: (track: number, step: number, kawaii: number, sampleRate: number) => number
  render_beat_voice: (track: number, step: number, kawaii: number, sampleRate: number, ptr: number, len: number) => number
}

export interface BeatVoiceOptions {
  gain?: number
  kawaii?: boolean
  at?: number
}

let wasm: BeatAudioExports | null = null
let scratchPtr = 0
let scratchFloats = 0
const cache = new WeakMap<BaseAudioContext, Map<string, AudioBuffer>>()

function freeScratch() {
  if (wasm && scratchPtr && scratchFloats > 0) {
    try { wasm.blood_free(scratchPtr, scratchFloats * 4) } catch {}
  }
  scratchPtr = 0
  scratchFloats = 0
}

/** Bind (or detach) the instantiated Wasm exports that render Blood audio voices. */
export function attachBeatAudio(exports: BeatAudioExports | null) {
  if (exports === wasm) return
  freeScratch()
  wasm = exports
}

function ensureScratch(needFloats: number): number {
  if (!wasm || needFloats <= 0) return 0
  if (needFloats <= scratchFloats && scratchPtr) return scratchPtr
  freeScratch()
  // Reserve at least the longest voice up front so later renders reuse one block without growing.
  const cap = Math.max(needFloats, 16384)
  const ptr = wasm.blood_alloc(cap * 4, 4) >>> 0
  if (!ptr) return 0
  scratchPtr = ptr
  scratchFloats = cap
  return ptr
}

function voiceStepKey(track: number, step: number): number {
  const s = ((step % 8) + 8) % 8
  if (track === 3) return s
  if (track === 2) return s & 1
  return 0
}

/** Returns a cached stereo AudioBuffer rendered lazily from Blood on first request. */
export function getBeatBuffer(ac: BaseAudioContext, track: number, step: number, kawaii: boolean): AudioBuffer | null {
  if (!wasm || typeof wasm.beat_voice_frames !== "function" || typeof wasm.render_beat_voice !== "function") return null
  const sr = Math.max(8000, Math.min(192000, Math.round(ac.sampleRate || 48000)))
  const s = voiceStepKey(track, step)
  const k = kawaii ? 1 : 0
  const key = `${track}:${s}:${k}:${sr}`
  let map = cache.get(ac)
  if (!map) cache.set(ac, map = new Map())
  const hit = map.get(key)
  if (hit) return hit

  const frames = wasm.beat_voice_frames(track, s, k, sr) >>> 0
  if (!frames) return null
  const need = frames * 2
  const ptr = ensureScratch(need)
  if (!ptr) return null
  const got = wasm.render_beat_voice(track, s, k, sr, ptr, need) >>> 0
  if (!got || got > frames) return null

  const interleaved = new Float32Array(wasm.memory.buffer, ptr, got * 2)
  const buf = ac.createBuffer(2, got, sr)
  const left = buf.getChannelData(0)
  const right = buf.getChannelData(1)
  for (let i = 0; i < got; i++) {
    left[i] = interleaved[i * 2]!
    right[i] = interleaved[i * 2 + 1]!
  }
  map.set(key, buf)
  return buf
}

function scheduleBuffer(
  ac: BaseAudioContext,
  track: number,
  step: number,
  opts: BeatVoiceOptions,
  out: AudioNode,
) {
  const loud = Math.max(0, Math.min(1, opts.gain ?? 1))
  if (loud < 0.01) return
  const buf = getBeatBuffer(ac, track, step, !!opts.kawaii)
  if (!buf) return
  const t = ac.currentTime + Math.max(0, opts.at ?? 0)
  const src = ac.createBufferSource()
  src.buffer = buf
  if (loud < 0.999) {
    const g = ac.createGain()
    g.gain.value = loud
    src.connect(g).connect(out)
  } else {
    src.connect(out)
  }
  src.start(t)
}

/** Play one Blood-rendered drum or bass voice into any BaseAudioContext (live or offline). */
export function renderBeatVoice(
  ac: BaseAudioContext,
  track: BeatTrack,
  step: number,
  opts: BeatVoiceOptions = {},
  out: AudioNode = ac.destination,
) {
  scheduleBuffer(ac, track, step, opts, out)
}

/** Play the Blood-rendered quiet mechanical toggle tick into any BaseAudioContext. */
export function renderBeatTick(
  ac: BaseAudioContext,
  opts: BeatVoiceOptions = {},
  out: AudioNode = ac.destination,
) {
  scheduleBuffer(ac, TICK_TRACK, 0, opts, out)
}

let bus: GainNode | undefined
// Counts silences, so a sound still waiting for the audio context is dropped.
let silenced = 0

export function silenceBeatSfx() {
  silenced++
  bus?.disconnect()
  bus = undefined
}

if (typeof window !== "undefined") {
  subscribeSfx(() => { if (!sfxAudible()) silenceBeatSfx() })
}

function getBus(ac: AudioContext): GainNode {
  if (!bus || bus.context !== ac) {
    bus?.disconnect()
    bus = ac.createGain()
    bus.connect(ac.destination)
  }
  return bus
}

/** Unlock the shared AudioContext inside a user tap/click/key handler. */
export function unlockBeatSfx(): boolean {
  if (!sfxAudible()) return false
  const ac = sfxContext()
  if (!ac) return false
  if (ac.state === "suspended") void ac.resume().catch(() => {})
  return true
}

function withRunning(fn: (ac: AudioContext, out: GainNode) => void) {
  if (typeof document === "undefined" || document.hidden || !sfxAudible()) return
  const ac = sfxContext()
  if (!ac) return
  if (ac.state === "running") {
    fn(ac, getBus(ac))
    return
  }
  const asked = performance.now(), before = silenced
  void ac.resume().then(() => {
    if (before === silenced && ac.state === "running" && !document.hidden && sfxAudible() && performance.now() - asked < 180) {
      fn(ac, getBus(ac))
    }
  }, () => {})
}

export function playBeatVoices(tracks: BeatTrack[], step: number, kawaii: boolean) {
  if (!tracks.length) return
  // Gently trim stacked hits so simultaneous voices stay no louder than before.
  const gain = tracks.length >= 4 ? 0.56 : tracks.length === 3 ? 0.58 : tracks.length === 2 ? 0.74 : 1
  withRunning((ac, out) => {
    for (const tr of tracks) renderBeatVoice(ac, tr, step, {gain, kawaii}, out)
  })
}

export function playBeatTick(kawaii: boolean) {
  withRunning((ac, out) => renderBeatTick(ac, {kawaii}, out))
}