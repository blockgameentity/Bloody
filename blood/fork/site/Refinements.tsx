import {useCallback, useLayoutEffect, useMemo, useRef, useState, type PointerEvent} from "react"
import {Try} from "./Try"
import {BloodStamp} from "./bloodUi"
import {disc, KAWAII, kawaiiFace, kawaiiHeart, kawaiiSparkle, noise, paper, seed, sq, tau, unit, type Ink} from "./Halftone"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"
import {Lines, Source} from "./NeoBloodCode"
import {reducedMotion} from "./inkSim"
import {advance} from "./Spring"
import {useDerived} from "./useDerived"
import {playSfx} from "./bloodSfx"
import {playStreamCue, unlockStreamSfx} from "./StreamSfx"
import examples from "./examples.json"
import "./Refinements.css"

const COUNT = 14
const numbers = Array.from({length: COUNT}, (_, i) => i)
const isMonth = (n: number) => n >= 1 && n <= 12
const source = examples.quarter.split("\n")

const RED_BASE = "#d61a34"
const RED_MID = "#f0243f"
const RED_PEAK = "#ff455b"
const RED_PIP = "#dc1f3a"
const HOT = "#ffffff"

const clamp = (x: number, lo: number, hi: number) => x < lo ? lo : x > hi ? hi : x
const smooth = (t: number) => { t = unit(t); return t * t * (3 - 2 * t) }

// Fixed grid-locked grain matching Vacuum.ts so the sliding red wipe swaps ink
// color without shifting or flickering a single halftone dot.
function grainAt(col: number, row: number) {
  let h = Math.imul(col, 73856093) ^ Math.imul(row, 19349663)
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b)
  return ((h >>> 0) / 4294967296 - 0.5) * 2
}

type Crater = {x: number, y: number, r: number, relief: number}
type MoonSpec = {
  lx: number, ly: number, lz: number
  ox: number, oy: number
  craters: Crater[]
}

// Twelve distinct lunar surfaces progressing from waxing crescent (1) through
// full (6, 7) to waning crescent (12), each carrying its own seeded craters.
const MOONS: MoonSpec[] = Array.from({length: 12}, (_, idx) => {
  const s = (idx - 5.5) / 5.5
  const phi = s * 0.65 * Math.PI
  const elev = 0.38
  const horiz = Math.cos(elev)
  const rand = seed(4157 + idx * 977)
  const ox = 7 + rand() * 80
  const oy = 11 + rand() * 80
  const craters: Crater[] = []
  for (let attempt = 0; attempt < 64 && craters.length < 7; attempt++) {
    const big = craters.length === 0
    const cr = big ? 0.16 + rand() * 0.065 : 0.06 + rand() ** 1.5 * 0.095
    const a = rand() * tau
    const dist = Math.sqrt(rand()) * (0.72 - cr)
    const cx = Math.cos(a) * dist
    const cy = Math.sin(a) * dist
    if (craters.some(p => Math.hypot(p.x - cx, p.y - cy) < (p.r + cr) * 1.25)) continue
    craters.push({x: cx, y: cy, r: cr, relief: big ? 0.72 : 0.38 + rand() * 0.32})
  }
  return {
    lx: -Math.sin(phi) * horiz,
    ly: -Math.sin(elev),
    lz: Math.cos(phi) * horiz,
    ox, oy, craters,
  }
})

function makeCanvas(w: number, h: number, scale: number) {
  const canvas = document.createElement("canvas")
  canvas.width = Math.max(1, Math.round(w * scale))
  canvas.height = Math.max(1, Math.round(h * scale))
  const c = canvas.getContext("2d")!
  c.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0)
  return {canvas, c}
}

function dot(c: Ink, x: number, y: number, pitch: number, tone: number, g: number, red: boolean) {
  if (tone <= 0.016) return
  const t = tone * (1 + 0.16 * g)
  if (t <= 0.016) return
  const size = pitch * Math.min(1.04, Math.sqrt(t))
  if (size <= 0.08) return
  c.fillStyle = red
    ? (t > 0.97 ? RED_PEAK : t > 0.68 ? RED_MID : RED_BASE)
    : (t > 0.92 ? HOT : paper)
  c.globalAlpha = Math.min(1, t * (red ? 2.7 : 2.5))
  c.fillRect(x - size * 0.5, y - size * 0.5, size, size)
}

function moonLight(spec: MoonSpec, nx: number, ny: number, radius: number) {
  const d2 = nx * nx + ny * ny
  if (d2 >= 1) return 0
  const nz = Math.sqrt(1 - d2)
  const ndotl = nx * spec.lx + ny * spec.ly + nz * spec.lz
  const lit = smooth((ndotl + 0.09) * 2.9)
  const diffuse = Math.pow(unit(ndotl + 0.06), 0.78)
  // Gentle limb darkening keeps the full moons (6, 7) sculptural rather than flat discs.
  const limb = 0.74 + 0.26 * Math.sqrt(nz)
  const rimLit = 0.22 * sq(1 - nz) * smooth((ndotl + 0.22) * 2.8)
  // Soft earthshine plus a whisper of dark-limb glint keeps crescents 1 and 12 solid next to empty 0 and 13.
  const earth = 0.13 + 0.065 * nz + 0.075 * smooth((0.28 - nz) * 3.8)
  const detail = smooth((radius - 8) / 10)
  const plain = Math.sin(nx * 5.2 + spec.ox) + Math.sin((ny + nx * 0.32) * 6.4 + spec.oy) + Math.sin((nx - ny) * 3.9 + spec.ox * 0.7)
  const maria = smooth(plain * 0.45 + (noise(nx * 2.2 + spec.ox, ny * 2.2 + spec.oy) - 0.5) * 1.35 + 0.15)
  const rock = (noise(nx * 6.5 + spec.ox * 1.7, ny * 6.5 + spec.oy * 1.7) - 0.5) * 0.22 * detail
  const albedo = 1 - 0.34 * maria * (0.45 + 0.55 * detail) + rock
  let base = (earth + (0.88 * diffuse * limb + rimLit) * lit) * albedo
  if (detail > 0.05) {
    // Multiplicative pit shading adapted from universe/light.blood so craters feel
    // carved in rock without punching jet-black holes into the face.
    const lh = Math.hypot(spec.lx, spec.ly) || 1
    const sx = spec.lx / lh, sy = spec.ly / lh
    const floorMin = earth * 0.58
    for (const p of spec.craters) {
      const dx = (nx - p.x) / p.r, dy = (ny - p.y) / p.r
      const cd = Math.hypot(dx, dy)
      if (cd > 1.3) continue
      const bowl = smooth((0.84 - cd) * 3.5 + 0.5)
      const rim = smooth((1.16 - cd) * 3.5 + 0.5) - bowl
      const wall = smooth(cd * 1.8)
      const slope = (dx * sx + dy * sy) / Math.max(0.32, cd)
      const floor = base * (1 - p.relief * 0.54 * bowl * (0.4 - slope * (0.36 + 0.44 * wall)))
      const lip = rim * (0.24 + 0.2 * slope) * p.relief * (0.28 + 0.72 * lit)
      const carved = Math.max(floorMin, floor + lip)
      base += (carved - base) * detail
    }
  }
  const edge = smooth((1 - d2) * radius * 0.52)
  return unit(base) * edge
}

function socketLight(dx: number, dy: number, er: number, pipLen: number, pitch: number, red: boolean) {
  const dist = Math.hypot(dx, dy)
  const band = Math.max(0.76, pitch * 0.6)
  const radial = Math.exp(-sq((dist - er) / band))
  // Use a multiple of 4 dashes centered on the cardinal axes so the ring stays
  // symmetrically circular with the 4 reticle pips at both 1x and 2x pixel density.
  const angle = Math.atan2(dy, dx) + Math.PI
  const dashes = er < 12 ? 8 : 12
  const phase = ((angle / tau * dashes + 0.29) % 1 + 1) % 1
  const dash = smooth(phase * 9) * smooth((0.58 - phase) * 9)
  let tone = radial * dash * (red ? 0.92 : 0.52)
  if (red) {
    // Tight crimson dust halo strictly on the dashed perimeter; interior stays pure empty void.
    tone = Math.max(tone, Math.exp(-sq((dist - er) / (band * 2.1))) * (0.1 + 0.14 * dash))
    // Four quiet cardinal reticle pips echoing the crater reticle in #meta.
    const ax = Math.abs(dx), ay = Math.abs(dy)
    const along = Math.max(ax, ay), across = Math.min(ax, ay)
    const gap = er < 12 ? 1.1 : 1.8
    if (along >= er + gap && along <= er + gap + pipLen && across <= band * 1.05) {
      tone = Math.max(tone, 0.88 * Math.exp(-sq(across / (band * 0.68))))
    }
  }
  return tone
}

type Plates = {
  w: number, h: number, scale: number, cw: number, cy: number, moonR: number, er: number, pipLen: number, pad: number, kawaii: boolean
  stars: HTMLCanvasElement
  white: HTMLCanvasElement
  red: HTMLCanvasElement
  wallL: HTMLCanvasElement
  wallR: HTMLCanvasElement
}

function bakeKawaiiPlates(w: number, h: number): Plates {
  const scale = Math.min(3, Math.max(2, Math.ceil(window.devicePixelRatio || 1)))
  const cw = w / COUNT
  const pad = clamp((cw - 24) / 560 + 0.03, 0.03, 0.095)
  const moonR = clamp(Math.min(cw * 0.352, (h - 24) * 0.39), 8.2, 22.8)
  const er = moonR * 0.86
  const pipLen = moonR < 13 ? 1.8 : clamp(er * 0.2, 2.8, 3.8)
  const cy = Math.round(h * 0.51)
  const stars = makeCanvas(w, h, scale)
  const white = makeCanvas(w, h, scale)
  const red = makeCanvas(w, h, scale)
  const wallL = makeCanvas(w, h, scale)
  const wallR = makeCanvas(w, h, scale)

  // Soft pastel sparkles & delicate dotted lavender ribbon behind months 1..12
  const sc = stars.c
  const rand = seed(7333)
  const cols = [KAWAII.gold, KAWAII.pinkSoft, KAWAII.cream, KAWAII.lav, KAWAII.sky] as const
  const starCount = Math.round(clamp(w * 0.075, 18, 62))
  for (let s = 0; s < starCount; s++) {
    const sx = rand() * w, sy = rand() * (h - 3)
    const slot = clamp(Math.floor(sx / cw), 0, COUNT - 1)
    if (Math.hypot(sx - (slot + 0.5) * cw, sy - cy) < moonR + 4) continue
    sc.globalAlpha = (0.35 + rand() * 0.55) * smooth(Math.min(sx, w - sx) / 14)
    if (s % 4 === 0) kawaiiSparkle(sc, sx, sy, 2.4 + rand() * 2.2, cols[s % cols.length]!)
    else { sc.fillStyle = cols[s % cols.length]!; disc(sc, sx, sy, 0.8 + rand() * 1.1) }
  }
  sc.globalAlpha = 0.32
  sc.strokeStyle = KAWAII.lav; sc.lineWidth = 1.6; sc.lineCap = "round"; sc.setLineDash([2.5, 5])
  sc.beginPath(); sc.moveTo(cw * 1.2, cy); sc.lineTo(cw * 12.8, cy); sc.stroke()
  sc.setLineDash([]); sc.globalAlpha = 1

  const drawMoon = (c: Ink, mx: number, idx: number, hot: boolean) => {
    const s = (idx - 5.5) / 5.5 // -1 waxing crescent .. 0 full .. +1 waning crescent
    const fullness = 1 - Math.abs(s) * 0.74
    c.save()
    c.translate(mx, cy)
    if (hot) {
      const hg = c.createRadialGradient(0, 0, moonR * 0.7, 0, 0, moonR * 1.28)
      hg.addColorStop(0, "rgba(255,94,144,0.48)"); hg.addColorStop(1, "rgba(255,94,144,0)")
      c.fillStyle = hg; disc(c, 0, 0, moonR * 1.28)
    }
    // Shadowed side of the lunar phase
    c.fillStyle = hot ? "#7b345e" : "#5e4682"
    disc(c, 0, 0, moonR)
    // Lit lunar phase terminator (clipped inside moon disc)
    c.save(); c.beginPath(); c.arc(0, 0, moonR, 0, tau); c.clip()
    const lg = c.createRadialGradient(-moonR * 0.25, -moonR * 0.3, 1, 0, 0, moonR * 1.1)
    if (hot) { lg.addColorStop(0, "#ffe0ec"); lg.addColorStop(0.55, KAWAII.pink); lg.addColorStop(1, KAWAII.pinkHot) }
    else { lg.addColorStop(0, "#fffdf2"); lg.addColorStop(0.6, KAWAII.gold); lg.addColorStop(1, "#f7c873") }
    c.fillStyle = lg
    const rightLit = s <= 0
    const rx = moonR * Math.abs(2 * fullness - 1)
    const crescent = fullness < 0.5
    c.save()
    if (!rightLit) c.scale(-1, 1)
    c.beginPath()
    c.arc(0, 0, moonR + 0.5, -Math.PI / 2, Math.PI / 2, false)
    c.ellipse(0, 0, Math.max(0.01, rx), moonR + 0.5, 0, Math.PI / 2, -Math.PI / 2, crescent)
    c.closePath(); c.fill()
    c.restore()
    // Soft gloss dot perched inside the lit limb
    c.fillStyle = "rgba(255,255,255,0.68)"
    const gx = (fullness > 0.62 ? 0.28 : 0.62) * (rightLit ? 1 : -1) * moonR
    disc(c, gx, -moonR * 0.3, Math.max(1.2, moonR * 0.14))
    c.restore()
    // Crisp cocoa-plum sticker outline
    c.strokeStyle = hot ? KAWAII.cream : KAWAII.cocoa
    c.lineWidth = Math.max(1.15, moonR * 0.11)
    c.beginPath(); c.arc(0, 0, moonR, 0, tau); c.stroke()
    if (hot) {
      c.strokeStyle = KAWAII.cocoa; c.lineWidth = 1.2
      c.beginPath(); c.arc(0, 0, moonR + 1.1, 0, tau); c.stroke()
    }
    // Cute tiny face on each moon when wide enough to read cleanly
    if (moonR >= 10.5) {
      const darkFace = !hot && fullness < 0.52
      const fx = darkFace ? (rightLit ? -0.16 : 0.16) * moonR : (fullness > 0.72 ? 0 : (rightLit ? 0.2 : -0.2) * moonR)
      const mood = hot ? "joy" : fullness > 0.72 ? "happy" : "sleepy"
      kawaiiFace(c, fx, moonR * 0.08, moonR * 0.52, mood, darkFace ? KAWAII.cream : KAWAII.cocoa, hot ? KAWAII.butter : darkFace ? KAWAII.pinkSoft : KAWAII.pinkHot, darkFace ? 0.62 : 0.58)
    }
    c.restore()
  }

  const drawSocket = (c: Ink, mx: number, hot: boolean) => {
    c.save(); c.translate(mx, cy)
    if (hot) {
      const hg = c.createRadialGradient(0, 0, er * 0.6, 0, 0, er * 1.4)
      hg.addColorStop(0, "rgba(255,94,144,0.34)"); hg.addColorStop(1, "rgba(255,94,144,0)")
      c.fillStyle = hg; disc(c, 0, 0, er * 1.4)
    }
    c.strokeStyle = hot ? KAWAII.pinkHot : "rgba(197,176,206,0.52)"
    c.lineWidth = hot ? 2.0 : 1.4; c.lineCap = "round"; c.setLineDash([3, 3.6])
    c.beginPath(); c.arc(0, 0, er, 0, tau); c.stroke()
    c.setLineDash([])
    if (hot && er >= 9) {
      for (let k = 0; k < 4; k++) {
        const a = (k * Math.PI) / 2
        kawaiiSparkle(c, Math.cos(a) * (er + pipLen + 1), Math.sin(a) * (er + pipLen + 1), 2.8, KAWAII.pinkSoft)
      }
      c.strokeStyle = KAWAII.pinkSoft; c.lineWidth = 1.7
      c.beginPath(); c.moveTo(-3.5, -3.5); c.lineTo(3.5, 3.5); c.moveTo(3.5, -3.5); c.lineTo(-3.5, 3.5); c.stroke()
    }
    c.restore()
  }

  for (let n = 0; n < COUNT; n++) {
    const mx = (n + 0.5) * cw
    if (isMonth(n)) { drawMoon(white.c, mx, n - 1, false); drawMoon(red.c, mx, n - 1, true) }
    else { drawSocket(white.c, mx, false); drawSocket(red.c, mx, true) }
  }
  const drawFence = (c: Ink, wx: number, hot: boolean) => {
    c.save(); c.strokeStyle = hot ? KAWAII.pinkHot : "rgba(197,176,206,0.34)"
    c.lineWidth = hot ? 2.0 : 1.2; c.lineCap = "round"; c.setLineDash([2, 4])
    c.beginPath(); c.moveTo(wx, cy - moonR * 1.05); c.lineTo(wx, cy + moonR * 1.12); c.stroke()
    c.setLineDash([])
    if (hot) kawaiiHeart(c, wx, cy - moonR * 1.12, 3.2, KAWAII.pinkHot, KAWAII.cocoa)
    c.restore()
  }
  drawFence(stars.c, cw, false); drawFence(stars.c, 13 * cw, false)
  drawFence(wallL.c, cw, true); drawFence(wallR.c, 13 * cw, true)
  return { w, h, scale, cw, cy, moonR, er, pipLen, pad, kawaii: true, stars: stars.canvas, white: white.canvas, red: red.canvas, wallL: wallL.canvas, wallR: wallR.canvas }
}

function bakePlates(w: number, h: number, kawaii = false): Plates {
  if (kawaii) return bakeKawaiiPlates(w, h)
  const scale = Math.min(3, Math.max(2, Math.ceil(window.devicePixelRatio || 1)))
  const cw = w / COUNT
  const pad = clamp((cw - 24) / 560 + 0.03, 0.03, 0.095)
  const moonR = clamp(Math.min(cw * 0.352, (h - 24) * 0.39), 8.2, 22.8)
  const er = moonR * 0.86
  const pipLen = moonR < 13 ? 1.8 : clamp(er * 0.2, 2.8, 3.8)
  const cy = Math.round(h * 0.51)
  const pitch = clamp(cw * 0.028, 1.14, 1.55)
  const maxJ = Math.floor(h / pitch), maxI = Math.floor(w / pitch)

  const stars = makeCanvas(w, h, scale)
  const white = makeCanvas(w, h, scale)
  const red = makeCanvas(w, h, scale)
  const wallL = makeCanvas(w, h, scale)
  const wallR = makeCanvas(w, h, scale)

  // Sparse stray stars and dust floating in deep space, kept outside every moon and empty socket.
  const rand = seed(7333)
  const starCount = Math.round(clamp(w * 0.115, 26, 98))
  stars.c.fillStyle = paper
  for (let s = 0; s < starCount; s++) {
    const sx = rand() * w, sy = rand() * (h - 3)
    const slot = clamp(Math.floor(sx / cw), 0, COUNT - 1)
    const mx = (slot + 0.5) * cw
    if (Math.hypot(sx - mx, sy - cy) < moonR + (w < 480 ? 2.8 : 5.2)) continue
    const edge = smooth(Math.min(sx, w - sx) / 16) * smooth(Math.min(sy, h - sy) / 11)
    const d = 0.65 + rand() ** 4.2 * 1.15
    stars.c.globalAlpha = (0.14 + rand() * 0.58) * edge
    stars.c.fillRect(sx - d * 0.5, sy - d * 0.5, d, d)
    if (d > 1.36 && w >= 500) {
      stars.c.globalAlpha *= 0.45
      stars.c.fillRect(sx - 3.2, sy - 0.3, 6.4, 0.6)
      stars.c.fillRect(sx - 0.3, sy - 3.2, 0.6, 6.4)
    }
  }
  stars.c.globalAlpha = 1

  const visit = (x0: number, y0: number, x1: number, y1: number, fn: (i: number, j: number, x: number, y: number) => void) => {
    const j0 = Math.max(0, Math.floor(y0 / pitch))
    const j1 = Math.min(maxJ, Math.ceil(y1 / pitch))
    for (let j = j0; j <= j1; j++) {
      const y = (j + 0.5) * pitch
      const stagger = (j & 1) * 0.5 * pitch
      const i0 = Math.max(0, Math.floor((x0 - stagger) / pitch))
      const i1 = Math.min(maxI, Math.ceil((x1 - stagger) / pitch))
      for (let i = i0; i <= i1; i++) fn(i, j, (i + 0.5) * pitch + stagger, y)
    }
  }

  // Whisper-faint halftone dust ribbon behind 1..12 only, evoking a shared orbital plane
  // without drawing a sharp wireframe line. Moons occlude it below.
  const bandH = Math.max(3.5, moonR * 0.34)
  visit(cw + 1, cy - bandH * 1.8, 13 * cw - 1, cy + bandH * 1.8, (i, j, x, y) => {
    if (x <= cw + 0.5 || x >= 13 * cw - 0.5) return
    const slot = clamp(Math.floor(x / cw), 1, 12)
    const mx = (slot + 0.5) * cw
    if (Math.hypot(x - mx, y - cy) < moonR - 0.5) return
    const g = grainAt(i, j)
    const endFade = smooth(Math.min(x - cw, 13 * cw - x) / Math.max(6, cw * 0.25))
    const vert = Math.exp(-sq((y - cy) / bandH))
    const mist = 0.5 + 0.5 * noise(x * 0.045, y * 0.14)
    const t = vert * endFade * mist * 0.115
    if (t > 0.022 && g > -0.15) dot(stars.c, x, y, pitch, t, g, false)
  })

  // Twelve lit halftone moons (1..12) and two faint dashed empty sockets (0, 13).
  const halo = Math.max(2.6, moonR * 0.22)
  for (let n = 0; n < COUNT; n++) {
    const mx = (n + 0.5) * cw
    if (isMonth(n)) {
      const spec = MOONS[n - 1]!
      const reach = moonR + halo
      visit(mx - reach, cy - reach, mx + reach, cy + reach, (i, j, x, y) => {
        const dx = x - mx, dy = y - cy
        const dist = Math.hypot(dx, dy)
        if (dist > reach) return
        const g = grainAt(i, j)
        const tone = moonLight(spec, dx / moonR, dy / moonR, moonR)
        if (tone > 0.016) {
          dot(white.c, x, y, pitch, tone * 0.9, g, false)
          // Preserve halftone dot texture in Blood red while keeping eclipsed crescents legible.
          dot(red.c, x, y, pitch, Math.min(0.99, tone * 0.99 + 0.05), g, true)
        }
        if (dist > moonR - 0.5 && dist <= reach) {
          const out = (dist - (moonR - 0.5)) / halo
          const angle = Math.atan2(dy, dx)
          const side = unit(Math.cos(angle) * spec.lx + Math.sin(angle) * spec.ly + 0.45)
          const glow = Math.exp(-sq(out * 2.15)) * (0.07 + 0.22 * side)
          if (glow > 0.022) dot(red.c, x, y, pitch, glow, g, true)
        }
      })
    } else {
      const reach = er + pipLen + (er < 12 ? 3.5 : 5.5)
      visit(mx - reach, cy - reach, mx + reach, cy + reach, (i, j, x, y) => {
        const dx = x - mx, dy = y - cy
        const g = grainAt(i, j)
        const wt = socketLight(dx, dy, er, pipLen, pitch, false)
        const rt = socketLight(dx, dy, er, pipLen, pitch, true)
        if (wt > 0.016) dot(white.c, x, y, pitch, wt, g, false)
        if (rt > 0.016) dot(red.c, x, y, pitch, rt, g, true)
      })
    }
  }

  // Delicate vertical halftone boundary hairlines between 0|1 and 12|13, fading softly
  // at both ends like the cancel/return markers in #concurrency (no box corners).
  const fenceTop = cy - moonR * 1.05
  const fenceBot = Math.min(h - 3, cy + moonR * 1.18)
  const drawWall = (wx: number, target: Ink, isRed: boolean) => {
    visit(wx - pitch * 1.0, fenceTop, wx + pitch * 1.0, fenceBot, (i, j, x, y) => {
      if (y < fenceTop || y > fenceBot) return
      const fade = smooth((y - fenceTop) / Math.max(7, moonR * 0.55))
        * smooth((fenceBot - y) / Math.max(7, moonR * 0.45))
      const core = Math.exp(-sq((x - wx) / (pitch * 0.48)))
      const cadence = (j & 1) === 0 ? 1 : (isRed ? 0.48 : 0.32)
      const t = core * fade * cadence * (isRed ? 0.8 : 0.32)
      if (t > 0.02) dot(target, x, y, pitch, t, grainAt(i, j), isRed)
    })
  }
  drawWall(cw, stars.c, false)
  drawWall(13 * cw, stars.c, false)
  drawWall(cw, wallL.c, true)
  drawWall(13 * cw, wallR.c, true)

  for (const p of [stars, white, red, wallL, wallR]) p.c.globalAlpha = 1
  return {
    w, h, scale, cw, cy, moonR, er, pipLen, pad, kawaii: false,
    stars: stars.canvas, white: white.canvas, red: red.canvas,
    wallL: wallL.canvas, wallR: wallR.canvas,
  }
}

function Numbers({value, select}: {value: number, select: (n: number) => void}) {
  const rowRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const markRef = useRef<HTMLDivElement>(null)
  const valueRef = useRef(value)
  valueRef.current = value

  const dragRef = useRef<{id: number, startX: number, moved: boolean, exact: number | null}>({
    id: -1, startX: 0, moved: false, exact: null,
  })
  const springRef = useRef({x: value, v: 0})
  const wakeRef = useRef<() => void>(() => {})
  const dancedRef = useRef(false)
  const platesRef = useRef<Plates | null>(null)

  const paint = useCallback((pos: number, now = performance.now()) => {
    const p = platesRef.current
    const pad = p ? p.pad : 0.08
    const mark = markRef.current
    if (mark) {
      const l = ((pos + pad) / COUNT) * 100
      const r = ((COUNT - 1 - pos + pad) / COUNT) * 100
      mark.style.clipPath = p?.kawaii ? `inset(0 ${r.toFixed(4)}% 0 ${l.toFixed(4)}% round 999px)` : `inset(0 ${r.toFixed(4)}% 0 ${l.toFixed(4)}%)`
    }
    const canvas = canvasRef.current
    if (!p || !canvas) return
    const ctx = canvas.getContext("2d")
    if (!ctx) return
    const {w, h, scale, cw, cy, moonR, er, pipLen} = p
    const bandL = (pos + pad) * cw
    const bandR = (pos + 1 - pad) * cw

    ctx.setTransform(scale, 0, 0, scale, 0, 0)
    ctx.clearRect(0, 0, w, h)
    ctx.drawImage(p.stars, 0, 0, w, h)

    const d = reducedMotion() ? REST_DANCE : sampleDance(now)
    dancedRef.current = d.active
    const drawStrip = (img: HTMLCanvasElement) => {
      if (!d.active) { ctx.drawImage(img, 0, 0, w, h); return }
      const dg = d.gain
      for (let n = 0; n < COUNT; n++) {
        const sx = n * cw * scale, sw = cw * scale
        const mx = (n + 0.5) * cw
        const valid = isMonth(n)
        const active = Math.max(0, 1 - Math.abs(pos - n))
        let dx = 0, dy = 0, rot = 0, sc = 1
        if (valid) {
          const wave = Math.sin(d.beatPos * Math.PI - n * 0.55)
          dy = wave * (2 + 7.5 * dg) - d.kick * (1.5 + 5 * dg + active * 6 * dg)
          rot = Math.cos(d.beatPos * Math.PI - n * 0.55) * (0.04 + 0.16 * dg)
          sc = 1 + d.kick * (0.04 + 0.14 * dg + active * 0.12 * dg)
        } else {
          dx = d.snare * Math.sin(d.beatPos * Math.PI * 2 + n * 1.7) * (1.6 + 4.2 * dg)
          rot = d.snare * d.parity * (0.06 + 0.14 * dg)
        }
        ctx.save()
        ctx.translate(mx + dx, cy + dy)
        if (rot) ctx.rotate(rot)
        if (sc !== 1) ctx.scale(sc, sc)
        ctx.drawImage(img, sx, 0, sw, h * scale, -cw * 0.5, -cy, cw, h)
        ctx.restore()
      }
    }

    ctx.save()
    ctx.beginPath()
    ctx.rect(0, 0, w, h)
    ctx.rect(bandL, 0, bandR - bandL, h)
    ctx.clip("evenodd")
    drawStrip(p.white)
    ctx.restore()

    ctx.save()
    ctx.beginPath()
    ctx.rect(bandL, 0, bandR - bandL, h)
    ctx.clip()
    drawStrip(p.red)
    ctx.restore()

    // Illuminate the crossed boundary fence when moving into 0 or 13.
    const outL = smooth((0.92 - pos) / 0.72)
    if (outL > 0.01) {
      ctx.globalAlpha = outL
      ctx.drawImage(p.wallL, 0, 0, w, h)
    }
    const outR = smooth((pos - 12.08) / 0.72)
    if (outR > 0.01) {
      ctx.globalAlpha = outR
      ctx.drawImage(p.wallR, 0, 0, w, h)
    }
    ctx.globalAlpha = 1

    // Crisp vertical vernier pip tying the active moon or empty socket to the sliding numeral ink.
    const cx = (pos + 0.5) * cw
    const out = Math.max(outL, outR)
    const moonPipTop = cy + moonR + 3.5
    const sockPipTop = cy + er + (er < 12 ? 1.1 : 1.8) + pipLen + 1.5
    const pipTop = moonPipTop + (sockPipTop - moonPipTop) * out
    if (h > pipTop) {
      ctx.fillStyle = p.kawaii ? KAWAII.pinkHot : RED_PIP
      ctx.fillRect(cx - 0.75, pipTop, 1.5, h - pipTop)
    }
  }, [])

  useLayoutEffect(() => {
    const stage = stageRef.current!, canvas = canvasRef.current!
    const reduced = matchMedia("(prefers-reduced-motion: reduce)")
    let raf = 0, last = 0, visible = true

    const currentGoal = () => dragRef.current.exact ?? valueRef.current
    const currentDuration = () => dragRef.current.exact !== null ? 0.085 : 0.3

    const isOnscreen = () => {
      if (visible) return true
      const r = stage.getBoundingClientRect()
      return r.bottom > 0 && r.top < window.innerHeight
    }

    const tick = (now: number) => {
      raf = 0
      if (document.hidden || !isOnscreen()) { last = 0; return }
      const goal = currentGoal()
      if (reduced.matches) {
        springRef.current = {x: goal, v: 0}
        last = 0
        paint(goal)
        return
      }
      const dt = last ? Math.max(0, Math.min(32, now - last)) / 1000 : 1 / 60
      last = Math.max(now, last)
      const next = advance(springRef.current.x, springRef.current.v, goal, dt, currentDuration())
      const d = sampleDance(now)
      if (!d.active && Math.abs(next.x - goal) < 0.0005 && Math.abs(next.v) < 0.006) {
        springRef.current = {x: goal, v: 0}
        last = 0
        paint(goal, now)
        return
      }
      springRef.current = next
      paint(next.x, now)
      raf = requestAnimationFrame(tick)
    }

    const wake = () => {
      const goal = currentGoal()
      if (reduced.matches) {
        cancelAnimationFrame(raf); raf = 0; last = 0
        springRef.current = {x: goal, v: 0}
        paint(goal)
        return
      }
      if (document.hidden || !isOnscreen()) return
      if (!sampleDance().active && Math.abs(springRef.current.x - goal) < 0.0005 && Math.abs(springRef.current.v) < 0.006) {
        if (dancedRef.current) paint(goal)
        return
      }
      if (!raf) {
        last = performance.now()
        raf = requestAnimationFrame(tick)
      }
    }
    wakeRef.current = wake

    const fit = () => {
      const w = Math.round(stage.clientWidth), h = Math.round(stage.clientHeight)
      if (!w || !h) return
      const scale = Math.min(3, Math.max(2, Math.ceil(window.devicePixelRatio || 1)))
      const cur = platesRef.current
      const kw = isKawaii()
      if (!cur || cur.w !== w || cur.h !== h || cur.scale !== scale || cur.kawaii !== kw) {
        const next = bakePlates(w, h, kw)
        platesRef.current = next
        canvas.width = Math.round(w * next.scale)
        canvas.height = Math.round(h * next.scale)
      }
      paint(springRef.current.x)
    }

    const ro = new ResizeObserver(fit)
    ro.observe(stage)
    const io = new IntersectionObserver(entries => {
      visible = !!entries.at(-1)?.isIntersecting
      if (!visible) { cancelAnimationFrame(raf); raf = 0; last = 0 }
      else {
        if (!platesRef.current || platesRef.current.kawaii !== isKawaii()) fit()
        else paint(springRef.current.x)
        const goal = currentGoal()
        if (sampleDance().active || Math.abs(springRef.current.x - goal) >= 0.0005 || Math.abs(springRef.current.v) >= 0.006) wake()
      }
    })
    io.observe(stage)

    const onVis = () => {
      if (document.hidden) { cancelAnimationFrame(raf); raf = 0; last = 0 }
      else wake()
    }
    const onMotion = () => { if (reduced.matches) wake() }
    const offDance = subscribeDance(wake)
    const offKawaii = subscribeKawaii(() => { if (visible) { fit(); wake() } else platesRef.current = null })
    document.addEventListener("visibilitychange", onVis)
    reduced.addEventListener("change", onMotion)
    window.addEventListener("resize", fit)
    fit()

    return () => {
      cancelAnimationFrame(raf)
      offDance()
      offKawaii()
      ro.disconnect()
      io.disconnect()
      document.removeEventListener("visibilitychange", onVis)
      reduced.removeEventListener("change", onMotion)
      window.removeEventListener("resize", fit)
    }
  }, [paint])

  useLayoutEffect(() => {
    if (dragRef.current.exact === null) wakeRef.current()
  }, [value])

  const slotAt = (x: number) => {
    const box = rowRef.current!.getBoundingClientRect()
    return clamp(Math.floor(((x - box.left) / box.width) * COUNT), 0, COUNT - 1)
  }
  const exactAt = (x: number) => {
    const box = rowRef.current!.getBoundingClientRect()
    return clamp(((x - box.left) / box.width) * COUNT - 0.5, 0, COUNT - 1)
  }
  const releaseDrag = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerId !== dragRef.current.id) return
    if (dragRef.current.exact !== null || dragRef.current.moved) {
      dragRef.current = {id: -1, startX: 0, moved: false, exact: null}
      delete rowRef.current?.dataset.dragging
      wakeRef.current()
    } else {
      dragRef.current.id = -1
    }
  }

  return <div className="months">
    <div ref={rowRef} className="month-row" role="slider" tabIndex={0} aria-label="Pick a number"
      aria-valuemin={0} aria-valuemax={13} aria-valuenow={value}
      aria-valuetext={`${value}, ${isMonth(value) ? "a Month" : "not a Month"}`}
      onPointerDown={e => {
        if (e.button || !e.isPrimary) return
        e.currentTarget.dataset.pointer = ""
        try { e.currentTarget.setPointerCapture(e.pointerId) } catch {}
        dragRef.current = {id: e.pointerId, startX: e.clientX, moved: false, exact: null}
        const n = slotAt(e.clientX)
        if (n !== valueRef.current) select(n)
        else wakeRef.current()
      }}
      onPointerMove={e => {
        const d = dragRef.current
        if (d.id !== e.pointerId) return
        if (!d.moved && Math.abs(e.clientX - d.startX) > 3) {
          d.moved = true
          e.currentTarget.dataset.dragging = ""
        }
        if (!d.moved) return
        const exact = exactAt(e.clientX)
        d.exact = exact
        const n = clamp(Math.round(exact), 0, COUNT - 1)
        if (n !== valueRef.current) select(n)
        wakeRef.current()
      }}
      onPointerUp={releaseDrag}
      onPointerCancel={releaseDrag}
      onLostPointerCapture={releaseDrag}
      onBlur={e => { delete e.currentTarget.dataset.pointer }}
      onKeyDown={e => {
        const keys: Record<string, number> = {
          Home: 0, End: 13,
          ArrowLeft: value - 1, ArrowDown: value - 1,
          ArrowRight: value + 1, ArrowUp: value + 1,
        }
        const next = keys[e.key]
        if (next === undefined) return
        delete e.currentTarget.dataset.pointer
        dragRef.current.exact = null
        e.preventDefault(); e.stopPropagation()
        select(clamp(next, 0, COUNT - 1))
      }}>
      <div ref={stageRef} className="month-stage" aria-hidden="true">
        <canvas ref={canvasRef} className="month-canvas"/>
      </div>
      <div className="month-nums">
        {numbers.map(n => <span key={n} data-out={!isMonth(n) || undefined}>{n}</span>)}
        <div ref={markRef} className="month-mark" aria-hidden="true">
          {numbers.map(n => <span key={n}>{n}</span>)}
        </div>
      </div>
    </div>
    <div className="month-names" aria-hidden="true"><span>no</span><span>valid months</span><span>no</span></div>
  </div>
}

export function Refinements() {
  const [value, set] = useState(13)
  const root = useRef<HTMLElement>(null)
  const current = useRef(value)
  current.current = value
  const select = useCallback((n: number) => {
    if (current.current === n) return
    current.current = n
    set(n)
    // Arrow keys still reach the slider after it scrolls away.
    const {top, bottom} = root.current!.getBoundingClientRect()
    if (bottom < 0 || top > innerHeight) return
    if (isMonth(n)) playSfx("tick")
    else { unlockStreamSfx(); playStreamCue("error", {}, true, true) }
  }, [])
  const api = useDerived("refinements")
  const ok = isMonth(value)
  const quarter = api?.month(value)
  const lines = useMemo(() => source.map((code, i) => ({
    id: `quarter-${i}`, code,
    mark: i === 0 && !ok ? value ? "self <= 12" : "self >= 1"
      : ok && quarter && code.includes(`"${quarter}"`) ? `"${quarter}"` : undefined,
  })), [ok, quarter, value])
  return <section id="refinements" className="bs-band" ref={root}>
    <div className="bs-rail">
      <h2>refinement types</h2>
      <p><code>where</code> limits the values a type accepts. the compiler rejects a literal outside the limit.</p>
      <p><code>.check</code> validates input at runtime.</p>
    </div>
    <div className="bs-body bs-explain">
      <Try act="drag the slider.">Month accepts 1 through 12.</Try>
      <Numbers value={value} select={select}/>
      <p className="month-result" role="status">
        <code>quarter({value})</code>
        {api === null ? <span>WebAssembly unavailable</span>
          : ok ? <span>returns <em>{quarter ? `"${quarter}"` : "…"}</em></span>
          : <BloodStamp>does not compile</BloodStamp>}
      </p>
      <Source><Lines lines={lines}/></Source>
    </div>
  </section>
}
