// All illustrations use the Moon's staggered screen. The light at each sample
// controls the side of a square of ink. Keep the sampling grid and grain fixed.
export const paper = "#edece7", black = "#0c0c0c"
export const tau = Math.PI * 2
export type Ink = CanvasRenderingContext2D
export const unit = (x: number) => Math.max(0, Math.min(1, x))
export const sq = (x: number) => x*x

// Midnight Cotton-Candy palette matching hemoKawaiiMode.ts.
export const KAWAII = {
  bg: "#1d1730",
  card: "#221b38",
  inset: "#161127",
  cocoa: "#2a1626",
  outline: "#3d2240",
  plum: "#3b2750",
  plumMid: "#5b3b6b",
  plumLine: "#705576",
  cream: "#fff3ec",
  butter: "#fff8e2",
  blush: "#f1d5e3",
  mute: "#c5b0ce",
  pink: "#ff93ae",
  pinkHot: "#ff5e90",
  pinkDeep: "#d94b7a",
  pinkSoft: "#ffc4d5",
  pinkPale: "#ffe6ee",
  peach: "#ffc9a8",
  gold: "#ffe6a3",
  goldDeep: "#f4b956",
  mint: "#9ff0d0",
  lav: "#cdb8ff",
  sky: "#a8e0ff",
} as const

export function kawaiiHeart(c: Ink, x: number, y: number, r: number, fill: string = KAWAII.pink, outline?: string, rot = 0) {
  if (r <= 0.1) return
  c.save()
  c.translate(x, y)
  if (rot) c.rotate(rot)
  c.beginPath()
  c.moveTo(0, r * 0.88)
  c.bezierCurveTo(-r * 1.15, r * 0.25, -r * 1.18, -r * 0.82, -r * 0.48, -r * 0.82)
  c.bezierCurveTo(-r * 0.16, -r * 0.82, 0, -r * 0.56, 0, -r * 0.36)
  c.bezierCurveTo(0, -r * 0.56, r * 0.16, -r * 0.82, r * 0.48, -r * 0.82)
  c.bezierCurveTo(r * 1.18, -r * 0.82, r * 1.15, r * 0.25, 0, r * 0.88)
  c.closePath()
  if (outline) {
    c.strokeStyle = outline
    c.lineWidth = Math.max(1, r * 0.32)
    c.lineJoin = "round"
    c.stroke()
  }
  c.fillStyle = fill
  c.fill()
  if (r >= 4) {
    c.strokeStyle = "rgba(255,248,242,0.78)"
    c.lineWidth = Math.max(0.8, r * 0.16)
    c.lineCap = "round"
    c.beginPath()
    c.arc(-r * 0.44, -r * 0.32, r * 0.24, Math.PI * 1.05, Math.PI * 1.65)
    c.stroke()
  }
  c.restore()
}

export function kawaiiSparkle(c: Ink, x: number, y: number, r: number, fill: string = KAWAII.gold, rot = 0) {
  if (r <= 0.15) return
  const w = r * 0.22
  c.save()
  c.translate(x, y)
  if (rot) c.rotate(rot)
  c.beginPath()
  c.moveTo(0, -r)
  c.quadraticCurveTo(w * 0.4, -w * 0.4, r * 0.86, 0)
  c.quadraticCurveTo(w * 0.4, w * 0.4, 0, r)
  c.quadraticCurveTo(-w * 0.4, w * 0.4, -r * 0.86, 0)
  c.quadraticCurveTo(-w * 0.4, -w * 0.4, 0, -r)
  c.closePath()
  c.fillStyle = fill
  c.fill()
  c.restore()
}

export type FaceMood = "sleepy" | "happy" | "joy" | "wink" | "surprised" | "sweet"

export function kawaiiFace(
  c: Ink,
  x: number,
  y: number,
  s: number,
  mood: FaceMood,
  ink: string = KAWAII.cocoa,
  blush: string = KAWAII.pink,
  blushAlpha = 0.62,
  eyeGlow = false,
) {
  c.save()
  c.translate(x, y)
  c.lineCap = "round"
  c.lineJoin = "round"

  // Rosy cheeks
  c.save()
  c.globalAlpha *= blushAlpha
  c.fillStyle = blush
  for (const side of [-1, 1]) {
    c.beginPath()
    c.ellipse(side * s * 0.56, s * 0.18, s * 0.22, s * 0.125, 0, 0, tau)
    c.fill()
  }
  c.restore()

  c.strokeStyle = ink
  c.fillStyle = ink
  const lw = Math.max(1.1, s * 0.115)
  c.lineWidth = lw

  const drawEye = (side: number) => {
    const ex = side * s * 0.36
    const ey = -s * 0.04
    if (mood === "sleepy") {
      c.beginPath()
      c.arc(ex, ey - s * 0.03, s * 0.145, Math.PI * 0.14, Math.PI * 0.86)
      c.stroke()
      // Tiny outer lash
      c.beginPath()
      c.moveTo(ex + side * s * 0.12, ey + s * 0.05)
      c.lineTo(ex + side * s * 0.18, ey + s * 0.09)
      c.stroke()
    } else if (mood === "joy" || (mood === "wink" && side === 1)) {
      c.beginPath()
      c.arc(ex, ey + s * 0.08, s * 0.145, Math.PI * 1.14, Math.PI * 1.86)
      c.stroke()
    } else {
      const er = s * (mood === "surprised" ? 0.105 : 0.125)
      c.beginPath()
      c.ellipse(ex, ey, er * 0.92, er * 1.08, 0, 0, tau)
      c.fill()
      if (!eyeGlow) {
        c.fillStyle = "#ffffff"
        c.beginPath()
        c.arc(ex - er * 0.32, ey - er * 0.36, er * 0.42, 0, tau)
        c.fill()
        if (s >= 10) {
          c.beginPath()
          c.arc(ex + er * 0.3, ey + er * 0.28, er * 0.2, 0, tau)
          c.fill()
        }
        c.fillStyle = ink
      }
    }
  }
  drawEye(-1)
  drawEye(1)

  // Mouth
  c.strokeStyle = ink
  c.fillStyle = ink
  c.lineWidth = Math.max(0.95, s * 0.095)
  if (mood === "surprised") {
    c.beginPath()
    c.ellipse(0, s * 0.2, s * 0.085, s * 0.105, 0, 0, tau)
    c.stroke()
  } else if (mood === "happy" || mood === "wink" || mood === "joy") {
    c.beginPath()
    c.arc(-s * 0.08, s * 0.14, s * 0.08, 0, Math.PI)
    c.moveTo(s * 0.16, s * 0.14)
    c.arc(s * 0.08, s * 0.14, s * 0.08, 0, Math.PI)
    c.stroke()
  } else {
    c.beginPath()
    c.arc(0, s * 0.12, s * 0.1, Math.PI * 0.18, Math.PI * 0.82)
    c.stroke()
  }
  c.restore()
}

export function kawaiiNote(c: Ink, x: number, y: number, r: number, fill: string = KAWAII.pinkSoft, rot = 0) {
  c.save()
  c.translate(x, y)
  if (rot) c.rotate(rot)
  c.fillStyle = fill
  c.strokeStyle = fill
  c.lineWidth = Math.max(1.2, r * 0.24)
  c.lineCap = "round"
  c.beginPath()
  c.ellipse(-r * 0.35, r * 0.55, r * 0.42, r * 0.3, -0.35, 0, tau)
  c.fill()
  c.beginPath()
  c.moveTo(0, r * 0.45)
  c.lineTo(0, -r * 0.78)
  c.quadraticCurveTo(r * 0.72, -r * 0.58, r * 0.62, -r * 0.05)
  c.stroke()
  c.restore()
}

export function seed(value: number) {
  return () => (value = Math.imul(value, 16807) >>> 0) / 4294967296
}

export function plate(w = 400, h = 244) {
  const canvas = document.createElement("canvas")
  canvas.width = 3*w
  canvas.height = 3*h
  const c = canvas.getContext("2d")!
  c.scale(3,3)
  c.fillStyle = paper
  return c
}

export function screen(c: Ink, rx: number, ry: number, light: (x:number,y:number)=>number, step=1.5) {
  const nx = Math.floor(rx/step), ny = Math.floor(ry/step)
  for (let j = -ny; j <= ny; j++) {
    const y = j*step
    for (let i = -nx; i <= nx; i++) {
      const x = (i + (j & 1)*.5)*step
      const d = step*Math.min(1.05,light(x,y))
      if (d > .065) c.fillRect(x-d/2, y-d/2, d, d)
    }
  }
}

export function disc(c: Ink, x: number, y: number, r: number) {
  c.beginPath()
  c.arc(x,y,r,0,tau)
  c.fill()
}

// Seeded value noise. A grain lives in the drawing, never in a frame clock.
const noiseGrid = Float32Array.from({length: 256*256}, seed(314159))
const sample = (x:number,y:number) => noiseGrid[(x&255) | ((y&255)<<8)]!
export function noise(x:number,y:number) {
  const i = Math.floor(x), j = Math.floor(y)
  x -= i
  y -= j
  const u = x*x*(3 - 2*x), v = y*y*(3 - 2*y)
  return ((1-u)*sample(i,j) + u*sample(i+1,j))*(1-v)
       + ((1-u)*sample(i,j+1) + u*sample(i+1,j+1))*v
}

// A small photographic point spread, with a fine diffraction cross.
export function starlight() {
  const c = plate(64,64)
  c.translate(32,32)
  c.fillStyle = black
  disc(c,0,0,7)
  c.fillStyle = paper
  const rand = seed(617)
  screen(c,30,30,(x,y)=>{
    const r = Math.sqrt(x*x+y*y)
    const ray = Math.min(Math.abs(x),Math.abs(y))
    const core = 1.9*Math.exp(-r/5.4)
    const halo = (.42+.52*rand())*Math.exp(-r/13)
    return (core + halo + 1.6*Math.exp(-ray*1.7-r/19))*unit((30-r)/16)
  },1.28)
  c.fillStyle = "#fff"
  for(let i=0;i<4;i++){
    c.rotate(tau/4)
    c.beginPath()
    c.moveTo(-1.35,0)
    c.lineTo(0,i%2?23:28)
    c.lineTo(1.35,0)
    c.fill()
  }
  disc(c,0,0,4.1)
  return c.canvas
}
