import {afterAll, expect, test} from "bun:test"
import {cpSync, mkdtempSync, rmSync} from "node:fs"
import {tmpdir} from "node:os"
import {join} from "node:path"

// A stand-in browser, so the real playSfx path runs without making a sound.
type Source = {data: Float32Array, rate: number, gain: number}
const played: Source[] = [], oscs: number[] = [], fetched: string[] = [], events: string[] = []
let release: (() => void) | null = null
const param = (value = 0) => ({
  value,
  setValueAtTime(v: number) { this.value = v },
  linearRampToValueAtTime() {},
  exponentialRampToValueAtTime() {},
})
class FakeContext {
  static live: FakeContext | undefined
  state = "running"; sampleRate = 44100; currentTime = 0; destination = {}; hold = false
  constructor() { FakeContext.live = this }
  resume() {
    if (!this.hold) { this.state = "running"; return Promise.resolve() }
    return new Promise<void>(done => { release = () => { this.state = "running"; done() } })
  }
  createBuffer(_: number, length: number, rate: number) {
    const data = new Float32Array(length)
    return {data, rate, getChannelData: () => data}
  }
  createGain() { return {gain: param(1), connect: (n: unknown) => n, disconnect() {}} }
  createBiquadFilter() { return {type: "lowpass", frequency: param(), gain: param(), connect: (n: unknown) => n} }
  createDynamicsCompressor() {
    return {threshold: param(), knee: param(), ratio: param(), attack: param(), release: param(), connect: (n: unknown) => n}
  }
  createOscillator() {
    const frequency = param()
    return {type: "sine", frequency, onended: null, connect: (n: unknown) => n, disconnect() {},
      start: () => oscs.push(frequency.value), stop() {}}
  }
  createBufferSource() {
    let node: {gain: {value: number}} | null = null
    const source = {buffer: null as {data: Float32Array, rate: number} | null, onended: null, disconnect() {},
      connect: (n: {gain?: {value: number}}) => { if (n.gain) node = n as {gain: {value: number}}; return n },
      start: () => played.push({data: source.buffer!.data, rate: source.buffer!.rate, gain: node ? node.gain.value : 1})}
    return source
  }
}
const media = {matches: false}
let storedMute: string | null = null
let onLoad: (() => void) | null = null
let idleTimeout = 0, timerDelay = 0
const runIdle = (fn: () => void, opts?: {timeout?: number}) => { idleTimeout = opts?.timeout ?? 0; fn(); return 1 }
const win = {
  AudioContext: FakeContext,
  localStorage: {getItem: () => storedMute, setItem: (_: string, v: string) => { storedMute = v }},
  matchMedia: () => media,
  addEventListener: (ev: string, fn: () => void) => { events.push(ev); if (ev === "load") onLoad = fn },
  requestIdleCallback: runIdle as typeof runIdle | undefined,
  setTimeout: (fn: () => void, ms?: number) => { timerDelay = ms ?? 0; fn(); return 1 },
}
const doc = {
  readyState: "loading",
  documentElement: {dataset: {} as Record<string, string | undefined>},
  addEventListener: (ev: string) => { events.push(ev) },
  hidden: false,
}
const had = {window: "window" in globalThis, document: "document" in globalThis}
const saved = {window: globalThis.window, document: globalThis.document, fetch: globalThis.fetch}
Object.assign(globalThis, {
  window: win,
  document: doc,
  fetch: (url: string) => { fetched.push(String(url)); return Promise.resolve({ok: false}) },
})
// The build lays the vendored bloodSfx.ts next to SfxVoice.ts; do the same here.
// Each test imports a fresh copy via query string so module state never leaks under --randomize.
const dir = mkdtempSync(join(tmpdir(), "blood-sfx-"))
cpSync("vendor/landing-base/src/landing/bloodSfx.ts", join(dir, "bloodSfx.ts"))
cpSync("SfxVoice.ts", join(dir, "SfxVoice.ts"))
type SfxMod = {
  isSfxMuted(): boolean; sfxContext(): unknown; playSfx(kind: string, index?: number): void
  cuedRecently(ms?: number): boolean; hushTabSfx(ms?: number): void; setTabSfxGain(gain: number): void
  toggleSfxMuted(): boolean
}
let sfx: SfxMod
async function loadSfx(opts: {muted?: boolean, reduced?: boolean, readyState?: string, idle?: boolean} = {}) {
  FakeContext.live = undefined; release = null; onLoad = null; idleTimeout = 0; timerDelay = 0
  played.length = 0; oscs.length = 0; fetched.length = 0; events.length = 0
  storedMute = opts.muted ? "1" : null
  media.matches = opts.reduced ?? false
  doc.readyState = opts.readyState ?? "loading"
  doc.documentElement.dataset = {}
  win.requestIdleCallback = opts.idle === false ? undefined : runIdle
  sfx = await import(`${join(dir, "bloodSfx.ts")}?${crypto.randomUUID()}`) as SfxMod
  return sfx
}
afterAll(() => {
  rmSync(dir, {recursive: true, force: true})
  Object.assign(globalThis, {fetch: saved.fetch})
  for (const key of ["window", "document"] as const) {
    if (had[key]) Object.assign(globalThis, {[key]: saved[key]})
    else delete (globalThis as Record<string, unknown>)[key]
  }
})

// Each cue ignores repeats within 16 ms (of the clock's start, too), and the click window is 60 ms.
const after = (ms: number) => Bun.sleepSync(ms)
const live = () => (sfx.sfxContext(), FakeContext.live!)
const press = (kind: string) => { const n = played.length; sfx.playSfx(kind); return played.slice(n) }
const lowShare = (x: Float32Array, rate: number, below: number) => {
  // Parseval over an n-point DFT: the share of energy in the bins under `below` Hz.
  let n = 1; while (n < x.length) n <<= 1
  let total = 0, low = 0
  for (const v of x) total += v * v
  for (let k = 0; k * rate / n < below; k++) {
    let re = 0, im = 0
    for (let i = 0; i < x.length; i++) { const a = -2 * Math.PI * k * i / n; re += x[i]! * Math.cos(a); im += x[i]! * Math.sin(a) }
    low += (k ? 2 : 1) * (re * re + im * im) / n
  }
  return low / total
}

test("module load never fetches and warms the audio context on idle only while audible", async () => {
  await loadSfx()
  expect(fetched).toEqual([])
  expect(events).toEqual(["load"])
  expect(FakeContext.live).toBeUndefined()
  expect(onLoad).not.toBeNull()
  media.matches = true
  onLoad!()
  expect(FakeContext.live).toBeUndefined()
  media.matches = false
  onLoad!()
  expect(idleTimeout).toBe(2000)
  expect(FakeContext.live).toBeInstanceOf(FakeContext)
  expect(fetched).toEqual([])

  await loadSfx({muted: true, readyState: "complete"})
  expect(sfx.isSfxMuted()).toBe(true)
  expect(events).toEqual([])
  expect(idleTimeout).toBe(0)
  expect(timerDelay).toBe(0)
  expect(FakeContext.live).toBeUndefined()

  await loadSfx({reduced: true, readyState: "complete"})
  expect(events).toEqual([])
  expect(idleTimeout).toBe(0)
  expect(FakeContext.live).toBeUndefined()

  await loadSfx({readyState: "complete"})
  expect(events).toEqual([])
  expect(idleTimeout).toBe(2000)
  expect(FakeContext.live).toBeInstanceOf(FakeContext)

  await loadSfx({readyState: "complete", idle: false})
  expect(events).toEqual([])
  expect(idleTimeout).toBe(0)
  expect(timerDelay).toBe(600)
  expect(FakeContext.live).toBeInstanceOf(FakeContext)
})

test("each plain cue plays a quiet, short paper press with no sub, and never fetches", async () => {
  await loadSfx()
  after(20)
  // Quick plain presses in a row get quieter: the third is about 0.83 of the first.
  const want = {tab: [-22, 20, 1], tick: [-22, 20, 0.96], star: [-23, 20, 0.83], copy: [-21, 70, 1], drop: [-21.5, 44, 1]} as const
  const heard: Record<string, Float32Array> = {}
  for (const [kind, [peakDb, ms, gain]] of Object.entries(want)) {
    const out = press(kind)
    expect(out.length).toBe(1)
    expect(out[0]!.gain).toBeCloseTo(gain, 1)
    const {data, rate} = out[0]!
    heard[kind] = data
    expect(rate).toBe(48000)
    expect(data.length).toBe(ms * 48)
    expect(data.every(Number.isFinite)).toBe(true)
    expect(20 * Math.log10(Math.max(...Array.from(data, Math.abs)))).toBeCloseTo(peakDb, 0)
    expect(Math.abs(data[0]!)).toBeLessThan(1e-4)
    expect(data[data.length - 1]).toBe(0)
    expect(lowShare(data, rate, 300)).toBeLessThan(0.001)
  }
  expect(heard.tick).toBe(heard.tab!)
  expect(fetched).toEqual([])
  expect(sfx.cuedRecently()).toBe(true)
})

test("a hushed or faded groove step stays silent and still counts as the gesture's cue", async () => {
  await loadSfx()
  after(20)
  expect(sfx.cuedRecently()).toBe(false)
  sfx.hushTabSfx(90)
  expect(press("tab")).toEqual([])
  expect(sfx.cuedRecently()).toBe(true)
  after(100)
  sfx.setTabSfxGain(0)
  expect(press("tick")).toEqual([])
  expect(press("star")).toEqual([])
  sfx.setTabSfxGain(0.5)
  const faded = press("tab")[0]!.gain
  expect(faded).toBeGreaterThan(0.1)
  expect(faded).toBeLessThan(0.5)
  sfx.setTabSfxGain(1)
})

test("a press waiting on a suspended context plays once it resumes, unless the reader mutes or it goes stale", async () => {
  await loadSfx()
  const ac = live()
  const settle = async () => { release!(); await Promise.resolve(); await Promise.resolve() }
  const suspend = () => { ac.state = "suspended"; ac.hold = true; after(20); return played.length }

  let n = suspend()
  sfx.playSfx("copy")
  await settle()
  expect(played.length).toBe(n + 1)

  n = suspend()
  sfx.playSfx("copy")
  sfx.toggleSfxMuted()
  await settle()
  expect(played.length).toBe(n)
  after(20)
  expect(press("copy")).toEqual([])
  sfx.toggleSfxMuted()

  n = suspend()
  sfx.playSfx("drop")
  after(200)
  await settle()
  expect(played.length).toBe(n)
  ac.hold = false
})

test("pop is silent outside kawaii mode and plays the glockenspiel cue inside it", async () => {
  await loadSfx()
  after(20)
  expect(press("pop")).toEqual([])
  expect(oscs).toEqual([])
  expect(FakeContext.live).toBeUndefined()
  expect(sfx.cuedRecently()).toBe(false)

  doc.documentElement.dataset.hemoMode = "1"
  expect(press("pop")).toEqual([])
  expect(oscs.length).toBe(3)
  expect(oscs[0]).toBeCloseTo(1318.51, 2)
  expect(oscs[1]).toBeCloseTo(1318.51 * 2.76, 2)
  expect(oscs[2]).toBeCloseTo(1567.98, 2)
  expect(sfx.cuedRecently()).toBe(true)
  expect(fetched).toEqual([])
})
