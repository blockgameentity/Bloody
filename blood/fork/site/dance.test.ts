import {expect, test} from "bun:test"
import {createDanceClock, intensityForBar, REST_DANCE, type DanceInput} from "./dist/home-src/src/landing/Dance"

const base = (over: Partial<DanceInput> = {}): DanceInput => ({
  playing: false, bar: 0, step16: 0, bpm: 104, act: null,
  kick: 0, snareHit: 0, meters: null, kawaii: false, reduced: false,
  ...over,
})

test("returns frozen zero rest frame when idle or under reduced motion", () => {
  const c = createDanceClock()
  expect(c.step(100, base())).toBe(REST_DANCE)
  expect(c.active()).toBe(false)
  expect(c.step(116, base({ playing: true, bar: 12, kick: 1, reduced: true }))).toBe(REST_DANCE)
  expect(c.active()).toBe(false)
})

test("eases in and out continuously in position and velocity and returns to exact rest", () => {
  const c = createDanceClock()
  let prevA = 0
  for (let i = 0; i <= 40; i++) {
    const f = c.step(i * 16, base({ playing: true, bar: 2, bpm: 120, kick: i % 30 === 0 ? 1 : 0 }))
    expect(f.active).toBe(true)
    if (i > 0) expect(Math.abs(f.amount - prevA)).toBeLessThan(0.08)
    prevA = f.amount
  }
  expect(prevA).toBeGreaterThan(0.95)

  const midBeat = c.step(40 * 16, base({ playing: true, bar: 2, bpm: 120 })).beatPos
  const firstOut = c.step(41 * 16, base({ playing: false }))
  expect(firstOut.active).toBe(true)
  expect(Math.abs(firstOut.amount - prevA)).toBeLessThan(0.02)
  expect(firstOut.beatPos).toBeGreaterThan(midBeat)

  let settled = false
  let t = 41 * 16
  let lastA = firstOut.amount
  for (let i = 0; i < 160; i++) {
    t += 16
    const f = c.step(t, base({ playing: false }))
    expect(f.amount).toBeLessThanOrEqual(lastA + 1e-6)
    expect(Math.abs(f.amount - lastA)).toBeLessThan(0.08)
    lastA = f.amount
    if (f === REST_DANCE) { settled = true; break }
  }
  expect(settled).toBe(true)
  expect(c.active()).toBe(false)
})

test("intensity escalates from early lock-in to finale peak and pauses in freeze", () => {
  const early = intensityForBar(0, null)
  const mid = intensityForBar(5, "doubletime")
  const choir = intensityForBar(9, "choir")
  const peak = intensityForBar(16, "rain")
  const freeze = intensityForBar(18, "freeze")
  const ret = intensityForBar(19, "return")
  expect(early).toBeGreaterThan(0.15)
  expect(early).toBeLessThan(0.35)
  expect(mid).toBeGreaterThan(early)
  expect(choir).toBeGreaterThan(mid)
  expect(peak).toBeGreaterThan(choir)
  expect(peak).toBe(1)
  expect(freeze).toBeLessThan(0.35)
  expect(ret).toBe(1)
})

test("beat phase locks to the live clock and stays monotonic across updates", () => {
  const c = createDanceClock()
  let prev = -1
  for (let ms = 0; ms < 2500; ms += 16) {
    const beats = (ms / 1000) * (104 / 60)
    const bar = Math.floor(beats / 4)
    const step16 = Math.floor((beats % 4) * 4)
    const f = c.step(ms, base({ playing: true, bar, step16, bpm: 104 }))
    expect(f.beatPos).toBeGreaterThanOrEqual(prev)
    expect(f.phase).toBeGreaterThanOrEqual(0)
    expect(f.phase).toBeLessThan(1)
    expect(Math.abs(f.beatPos - beats)).toBeLessThan(0.18)
    prev = f.beatPos
  }
  const back = c.step(1000, base({ playing: true, bar: 0, step16: 0, bpm: 104 }))
  expect(back.beatPos).toBe(prev)
})
test("snaps immediately to rest when song stopped while unsampled offscreen", () => {
  const c = createDanceClock()
  for (let i = 0; i <= 30; i++) c.step(i * 16, base({ playing: true, bar: 4, bpm: 120 }))
  expect(c.active()).toBe(true)
  const f = c.step(30 * 16 + 2000, base({ playing: false }))
  expect(f).toBe(REST_DANCE)
  expect(c.active()).toBe(false)
})
test("maps CHOIR_ROWS meters without leaking NAVE or KICK into snare/hat/lead", () => {
  const c = createDanceClock()
  const meters = [0.9, 0.85, 0.95, 0.8, 0.4, 0.7] // [CLOW, CHIGH, NAVE, KICK, SUB, FX]
  const f = c.step(100, base({ playing: true, bar: 10, choir: true, meters }))
  expect(f.snare).toBe(0)
  expect(f.hat).toBe(0)
  expect(f.lead).toBe(0)
  expect(f.sub).toBeCloseTo(0.4 * f.amount, 6)
  // Transient snareHit still fires during choir phases.
  const hit = c.step(116, base({ playing: true, bar: 10, choir: true, meters, snareHit: 0.75 }))
  expect(hit.snare).toBeGreaterThan(0.5 * hit.amount)
  // Kawaii keeps its own [KICK, SNARE, BASS, HATS, LEAD, AIR] layout even if choir is passed.
  const k = createDanceClock().step(100, base({ playing: true, bar: 10, choir: true, kawaii: true, meters }))
  expect(k.snare).toBeCloseTo(0.85 * k.amount, 6)
  expect(k.sub).toBeCloseTo(0.95 * k.amount, 6)
  expect(k.hat).toBeCloseTo(0.8 * k.amount, 6)
})
test("reports stepped() false on non-advancing timestamps so snare hits are not dropped", () => {
  const c = createDanceClock()
  c.step(100, base({ playing: true }))
  expect(c.stepped()).toBe(true)
  let pendingSnare = 0.8
  const stale = c.step(95, base({ playing: true, snareHit: pendingSnare }))
  expect(c.stepped()).toBe(false)
  if (c.stepped()) pendingSnare = 0
  expect(stale.snare).toBe(0)
  expect(pendingSnare).toBe(0.8)
  const fresh = c.step(116, base({ playing: true, snareHit: pendingSnare }))
  expect(c.stepped()).toBe(true)
  expect(fresh.snare).toBeGreaterThan(0.5 * fresh.amount)
})
