import {type Ink, black, disc, KAWAII, kawaiiFace, kawaiiHeart, kawaiiSparkle, paper, plate, screen, seed, tau, unit} from "./Halftone"
import {simClock} from "./inkSim"
import {scribble, type Pt} from "./Scribble"
import {advance} from "./Spring"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"

export type EffectMode = "prod" | "test" | "faults"
type Box = {left: number; top: number; width: number; height: number}

const RED = "#ef2441", MONO = '"OpenMono Kinky", "Open Mono", ui-monospace, monospace'
const ROUND = '"HemoFredoka", "HemoMPlus", ui-rounded, sans-serif'
const W = 146, H = 136, CLOCK = 62, HW = 61, HH = 65
const PX = -4, PY = -7, R = 50, VX = 40, VY = 44, ARM = 55
const TRACK = 37, SECOND = 25, PARK = R + 4
const smooth = (t: number) => { const x = unit(t); return x * x * (3 - 2 * x) }
const light = (x: number, y: number) => -.77 * x - .64 * y

function stroke(c: Ink, color: string, width: number) {
  c.strokeStyle = color; c.lineWidth = width; c.stroke()
}
function ring(c: Ink, x: number, y: number, r: number, color: string, width: number) {
  c.beginPath(); c.arc(x, y, r, 0, tau); stroke(c, color, width)
}
function line(c: Ink, x: number, y: number, u: number, v: number, color: string, width: number) {
  c.beginPath(); c.moveTo(x, y); c.lineTo(u, v); stroke(c, color, width)
}

function tile(w = W, h = H) {
  const c = plate(w * 1.5, h * 1.5)
  c.scale(1.5, 1.5); c.translate(w / 2, h / 2)
  return c
}
function shade(c: Ink, tone: (x: number, y: number) => number) {
  const random = seed(451)
  c.save(); c.clip(); c.fillStyle = black; c.fill(); c.fillStyle = paper
  const a = Math.PI / 9, co = Math.cos(a), si = Math.sin(a)
  c.rotate(a)
  screen(c, 90, 90, (x, y) => Math.sqrt(unit(tone(x * co - y * si, x * si + y * co))) * (.94 + .12 * random()), 10 / 9)
  c.restore()
}

function steel(normal: number, u: number) {
  const z = Math.sqrt(Math.max(0, 1 - u * u)), n = normal * u
  return .07 + .56 * unit(n + .56 * z) + .8 * unit(.85 * z + .53 * n) ** 12 + .27 * unit(-n) ** 6
}

function finish(c: Ink) {
  if (devicePixelRatio >= 2) return c.canvas
  const half = document.createElement("canvas")
  half.width = c.canvas.width / 2; half.height = c.canvas.height / 2
  half.getContext("2d")!.drawImage(c.canvas, 0, 0, half.width, half.height)
  return half
}

function dial(outline: boolean) {
  const c = tile()
  c.beginPath(); c.roundRect(59, -7, 11, 14, 2)
  c.fillStyle = black; c.fill(); stroke(c, "#aca9a1", .8)
  for (let y = -5; y <= 5; y += 2) line(c, 61, y, 69, y, y < 0 ? paper : "#827f78", outline ? .55 : 1.15)
  c.beginPath(); c.arc(0, 0, CLOCK, 0, tau)
  shade(c, (x, y) => {
    const d = Math.hypot(x, y), n = light(x, y) / (d || 1)
    if (d > 52) {
      if (outline) return .02 + .26 * unit(-n) * unit((d - 55) / 6)
      if (d > 60.7) return .19 + .68 * unit(n + .12)
      if (d > 59.8) return .045
      if (d > 53.4) return steel(n, (d - 56.6) / 3.2)
      return .05 + .59 * unit(-n)
    }
    if (outline) return .015 + .14 * smooth((d - 41) / 10) * unit(n)
    const sh = smooth((Math.hypot(x - 2.4, y - 2.1) - 46) / 5)
    return (.94 + light(x, y) * .003 - .045 * (d / 52) ** 2) * (1 - .72 * sh)
  })
  ring(c, 0, 0, 61.7, outline ? paper : "#b6b5ae", .72)
  if (!outline) ring(c, 0, 0, 59.5, "#dedbd1", .45)
  ring(c, 0, 0, 52.3, outline ? "#aaa8a3" : black, 1.15)
  ring(c, 0, 0, 50.7, outline ? "#6b6965" : "#575651", .55)
  const ink = outline ? paper : black
  for (let i = 1; i <= 60; i++) {
    c.rotate(tau / 60)
    const major = i % 5 === 0
    if (i === 60) {
      c.fillStyle = ink; c.fillRect(-2.4, -48, 1.7, 7); c.fillRect(.7, -48, 1.7, 7)
    } else line(c, 0, -48, 0, major ? -41 : -45.6, ink, major ? 1.9 : .82)
    if (outline && !major) line(c, 0, -58.5, 0, -56, "#a9a8a2", .65)
  }
  c.fillStyle = ink; c.textAlign = "center"; c.textBaseline = "middle"
  if (!outline) {
    c.font = `700 10.6px ${MONO}`
    c.fillText("12", 0, -33); c.fillText("3", 34, 1); c.fillText("6", 0, 34.5); c.fillText("9", -34, 1)
  }
  return finish(c)
}

function kawaiiDial(outline: boolean) {
  const c = tile()
  c.translate(0, 4)
  // Two tiny butter-gold alarm-clock feet
  for (const side of [-1, 1]) {
    c.save()
    c.translate(side * 28, 45)
    c.rotate(side * -0.45)
    c.beginPath(); c.roundRect(-6, -3, 12, 13, 5)
    c.fillStyle = outline ? "#3a2850" : KAWAII.gold; c.fill()
    stroke(c, outline ? KAWAII.lav : KAWAII.cocoa, 2.0)
    c.restore()
  }
  // Cute side butter-gold winding crown
  c.beginPath(); c.roundRect(47, -7, 10, 14, 4)
  c.fillStyle = outline ? "#3a2850" : KAWAII.gold; c.fill()
  stroke(c, outline ? KAWAII.lav : KAWAII.cocoa, 2.0)

  // Top hammer post & twin alarm bells comfortably inside the 146x136 tile
  line(c, 0, -47, 0, -56, outline ? KAWAII.lav : KAWAII.cocoa, 3.0)
  c.fillStyle = outline ? "#3a2850" : KAWAII.gold; disc(c, 0, -57, 4.2)
  ring(c, 0, -57, 4.2, outline ? KAWAII.lav : KAWAII.cocoa, 1.8)
  for (const side of [-1, 1]) {
    c.save()
    c.translate(side * 34, -39)
    c.rotate(side * 0.65)
    c.beginPath(); c.arc(0, 0, 13, Math.PI, 0); c.closePath()
    c.fillStyle = outline ? "#2f2144" : KAWAII.gold; c.fill()
    stroke(c, outline ? KAWAII.lav : KAWAII.cocoa, 2.2)
    if (!outline) {
      c.strokeStyle = "rgba(255,255,255,0.78)"; c.lineWidth = 2.0; c.lineCap = "round"
      c.beginPath(); c.arc(0, 0, 8.6, Math.PI * 1.18, Math.PI * 1.56); c.stroke()
    }
    c.restore()
  }

  // Plump strawberry-pink (or ghost lavender) outer case
  const r = 49
  c.beginPath(); c.arc(0, 0, r, 0, tau)
  if (outline) {
    c.fillStyle = "#261b3a"; c.fill()
    c.setLineDash([4, 3.5]); stroke(c, KAWAII.lav, 2.2); c.setLineDash([])
  } else {
    const bg = c.createRadialGradient(-18, -22, 6, 0, 0, r)
    bg.addColorStop(0, "#ffc4d5"); bg.addColorStop(.55, "#ff8fb1"); bg.addColorStop(1, "#e25884")
    c.fillStyle = bg; c.fill()
    stroke(c, KAWAII.cocoa, 2.8)
    c.strokeStyle = "rgba(255,250,248,0.68)"; c.lineWidth = 3.2; c.lineCap = "round"
    c.beginPath(); c.arc(0, 0, r - 4.2, Math.PI * 1.08, Math.PI * 1.48); c.stroke()
  }

  // Inner vanilla-cream dial face
  c.beginPath(); c.arc(0, 0, 40, 0, tau)
  if (outline) {
    c.fillStyle = "#1c142c"; c.fill()
    stroke(c, "rgba(205,184,255,0.45)", 1.5)
  } else {
    const fg = c.createRadialGradient(-10, -14, 4, 0, 0, 47)
    fg.addColorStop(0, "#fffdf8"); fg.addColorStop(.78, "#fff2ea"); fg.addColorStop(1, "#f7dbe6")
    c.fillStyle = fg; c.fill()
    stroke(c, KAWAII.cocoa, 2.0)
  }

  // Pastel candy-dot hour markers
  const dots = [KAWAII.pinkHot, KAWAII.gold, KAWAII.mint, KAWAII.sky, KAWAII.lav, KAWAII.peach] as const
  for (let i = 0; i < 12; i++) {
    const a = (i * tau) / 12 - Math.PI / 2
    const mx = Math.cos(a) * 33.5, my = Math.sin(a) * 33.5
    const card = i % 3 === 0
    if (outline) {
      c.fillStyle = card ? KAWAII.pinkSoft : "rgba(205,184,255,0.45)"
      disc(c, mx, my, card ? 2.4 : 1.3)
    } else if (i === 0) {
      kawaiiHeart(c, mx, my + 0.4, 3.6, KAWAII.pinkHot, KAWAII.cocoa)
    } else {
      c.fillStyle = dots[i % dots.length]!
      disc(c, mx, my, card ? 2.8 : 1.75)
      if (card) ring(c, mx, my, 2.8, KAWAII.cocoa, 0.9)
    }
  }
  return finish(c)
}

function drive(outline: boolean) {
  const c = tile()
  c.beginPath(); c.roundRect(-HW, -HH, HW * 2, HH * 2, 12)
  shade(c, (x, y) => {
    const dx = Math.max(0, Math.abs(x) - HW + 12), dy = Math.max(0, Math.abs(y) - HH + 12)
    const edge = 12 - Math.hypot(dx, dy), n = light(dx * Math.sign(x), dy * Math.sign(y)) / (12 - edge || 1)
    if (edge < 5) {
      if (outline) return .17 * unit(-n)
      if (edge < 1.2) return .28 + .62 * unit(n)
      return edge < 4.2 ? steel(n, (2.7 - edge) / 1.5) : .025
    }
    const r = Math.hypot(x - PX, y - PY)
    if (r < R + 2 || Math.hypot(x - VX, y - VY) < 11) return .01
    if (r < R + 5) return .02 + (outline ? .15 : .55) * unit(-light(x - PX, y - PY) / r)
    if (outline) return .014
    return (.22 + light(x, y) * .0018) * smooth((Math.hypot(x - PX - 2, y - PY - 3) - R) / 7)
  })
  stroke(c, outline ? paper : "#adaaa3", .85)
  c.beginPath(); c.roundRect(5 - HW, 5 - HH, HW * 2 - 10, HH * 2 - 10, 7); stroke(c, outline ? "#797771" : black, .86)
  for (const x of [-50, 50]) for (const y of [-54, 54]) {
    c.fillStyle = black; disc(c, x, y, 4.35)
    ring(c, x, y, 2.95, outline ? "#c4c1b9" : paper, outline ? .85 : 1.6)
    line(c, x - 1.5, y - .8, x + 1.5, y + .8, "#918e86", .95)
  }
  c.beginPath(); c.arc(PX, PY, R, 0, tau)
  shade(c, (x, y) => {
    x -= PX; y -= PY
    const r = Math.hypot(x, y), n = light(x, y) / (r || 1)
    if (r > R) return 0
    if (r > R - 2) return steel(n, r - R + 1)
    if (r < 5) return .02
    if (r < 14) return outline ? .02 : .2 + steel(n, (r - 9.5) / 4.5)
    const sheen = .105 + 1.14 * unit(n) ** 5 + .91 * unit(-n) ** 7 + .21 * (x / r) ** 4
    if (outline) return .002 + .022 * sheen
    return sheen * (.88 + .105 * Math.cos(3.6 * r) + .06 * Math.cos(7.1 * r)) * smooth((Math.hypot(x - 1.3, y - 2) - 14) / 4)
  })
  ring(c, PX, PY, R, outline ? paper : "#bdbbb5", .8)
  ring(c, PX, PY, R - 2, black, .9)
  ring(c, PX, PY, 14, outline ? "#bcbab4" : "#282722", 1)
  if (!outline) ring(c, PX, PY, 13, paper, .75)
  ring(c, PX, PY, 5, outline ? paper : "#dad8d2", .9)
  for (let r = 17; r < 47; r += 1.45) ring(c, PX, PY, r, outline ? "#edece722" : "#08080847", .32)
  if (outline) {
    c.setLineDash([.85, 2.3]); ring(c, PX, PY, R - 5, "#aca9a3", 1.4)
  }
  return finish(c)
}

function kawaiiDrive(outline: boolean) {
  const c = tile()
  // Cute rounded pastel lavender MiniDisc chassis
  c.beginPath(); c.roundRect(-HW + 3, -HH + 3, (HW - 3) * 2, (HH - 3) * 2, 18)
  if (outline) {
    c.fillStyle = "#241938"; c.fill()
    c.setLineDash([4.5, 3.5]); stroke(c, KAWAII.lav, 2.2); c.setLineDash([])
  } else {
    const cg = c.createLinearGradient(-HW, -HH, HW, HH)
    cg.addColorStop(0, "#e2d4ff"); cg.addColorStop(.52, "#c3a8f0"); cg.addColorStop(1, "#9b7bc9")
    c.fillStyle = cg; c.fill()
    stroke(c, KAWAII.cocoa, 2.8)
    // Glossy top rim
    c.strokeStyle = "rgba(255,250,255,0.68)"; c.lineWidth = 2.6; c.lineCap = "round"
    c.beginPath(); c.moveTo(-HW + 18, -HH + 7.5); c.lineTo(HW - 18, -HH + 7.5); c.stroke()
  }
  // Four cute corner butter-gold / pink heart-or-star screws
  for (const x of [-47, 47]) for (const y of [-51, 51]) {
    if (outline) {
      c.fillStyle = "rgba(205,184,255,0.45)"; disc(c, x, y, 2.6)
    } else {
      c.fillStyle = KAWAII.cocoa; disc(c, x, y, 4.2)
      c.fillStyle = (x * y > 0) ? KAWAII.gold : KAWAII.pinkSoft; disc(c, x, y, 2.8)
      c.fillStyle = "#fff"; disc(c, x - 0.8, y - 0.8, 0.85)
    }
  }
  // Iridescent pastel pearl platter
  c.beginPath(); c.arc(PX, PY, R - 2, 0, tau)
  if (outline) {
    c.fillStyle = "#191128"; c.fill()
    c.setLineDash([2.5, 3.5]); stroke(c, KAWAII.pinkSoft, 1.8); c.setLineDash([])
  } else {
    const pg = c.createLinearGradient(PX - R, PY - R, PX + R, PY + R)
    pg.addColorStop(0, "#fff8f4"); pg.addColorStop(.3, "#ffd6e6"); pg.addColorStop(.62, "#d8f0ff"); pg.addColorStop(1, "#fff0c4")
    c.fillStyle = pg; c.fill()
    stroke(c, KAWAII.cocoa, 2.2)
    // Soft rainbow groove rings
    for (let r = 18; r < R - 5; r += 4.5) ring(c, PX, PY, r, "rgba(180,120,175,0.22)", 0.7)
    // Diagonal iridescent sheen wedges
    c.save(); c.beginPath(); c.arc(PX, PY, R - 3, 0, tau); c.clip()
    c.fillStyle = "rgba(255,255,255,0.42)"
    c.beginPath(); c.moveTo(PX, PY); c.arc(PX, PY, R, -2.5, -1.9); c.closePath(); c.fill()
    c.beginPath(); c.moveTo(PX, PY); c.arc(PX, PY, R, 0.65, 1.15); c.closePath(); c.fill()
    c.restore()
    // Cute pastel center spindle hub
    c.fillStyle = KAWAII.pinkSoft; disc(c, PX, PY, 15)
    ring(c, PX, PY, 15, KAWAII.cocoa, 1.8)
    c.fillStyle = KAWAII.butter; disc(c, PX, PY, 11.5)
  }
  return finish(c)
}

function surface(c: Ink, plates: HTMLCanvasElement[], fill: number) {
  c.clearRect(-W / 2, -H / 2, W, H)
  if (fill > 0) c.drawImage(plates[0]!, -W / 2, -H / 2, W, H)
  if (fill >= 1) return
  if (fill > 0) {
    const y = 97 - 194 * fill, fade = c.createLinearGradient(0, y - 21, 6, y + 21)
    fade.addColorStop(0, "black"); fade.addColorStop(1, "transparent")
    c.globalCompositeOperation = "destination-out"; c.fillStyle = fade; c.fillRect(-W / 2, -H / 2, W, H)
    c.globalCompositeOperation = "destination-over"
  }
  c.drawImage(plates[1]!, -W / 2, -H / 2, W, H)
  c.globalCompositeOperation = "source-over"
}

function part(w: number, h: number, paint: (c: Ink) => void) {
  const face = tile(w, h), shadow = tile(w, h)
  paint(face)
  shadow.filter = "blur(4px)"
  shadow.drawImage(face.canvas, -w / 2, -h / 2, w, h)
  shadow.globalCompositeOperation = "source-in"; shadow.fillStyle = "#000"; shadow.fillRect(-w / 2, -h / 2, w, h)
  return (c: Ink, angle: number, lift: number, depth: number, length = 1) => {
    for (let i = 0; i < 2; i++) {
      c.save()
      if (!i) { c.translate(lift * .77, lift); c.globalAlpha = .42 * depth }
      c.rotate(angle); c.scale(length, 1); c.drawImage(i ? face.canvas : shadow.canvas, -w / 2, -h / 2, w, h)
      c.restore()
    }
  }
}

function hand(length: number, width: number) {
  return part(18, 100, c => {
    if (width) {
      const blade = new Path2D(`M0 -${length} L${width} -${length - 6} L${width * .8} 5 L0 7 L-${width * .8} 5 L-${width} -${length - 6} Z`)
      c.strokeStyle = paper; c.lineWidth = 1; c.stroke(blade)
      c.fillStyle = black; c.fill(blade)
      line(c, 0, -length + 5, 0, -8, paper, width * .6)
    } else {
      line(c, 0, -length, 0, 9, RED, 1.15)
      ring(c, 0, 10.2, 1.9, RED, 1.5)
    }
  })
}

function actuator() {
  return part(124, 28, c => {
    const lever = new Path2D("M0 -8 L38 -3.4 42 -1.6 53 -1.4 53 1.4 42 1.6 38 3.4 0 8 Z M12 -4 L12 4 35 0 Z")
    c.fillStyle = paper; c.fill(lever, "evenodd")
    c.lineWidth = 1; c.strokeStyle = black; c.stroke(lever)
    line(c, 9, 6.5, 38, 2.8, "#98968e", 1.4)
    c.fillStyle = black; c.fillRect(51, -2.5, 6.8, 5)
    ring(c, ARM, 0, 2.8, paper, .9)
  })
}

const pivotDistance = Math.hypot(PX - VX, PY - VY)
function armAngle(r: number) {
  return Math.atan2(PY - VY, PX - VX) + Math.acos((ARM * ARM + pivotDistance ** 2 - r * r) / (2 * ARM * pivotDistance))
}
function tipAngle(r: number) {
  const a = armAngle(r)
  return Math.atan2(VY + ARM * Math.sin(a) - PY, VX + ARM * Math.cos(a) - PX)
}

const still = matchMedia("(prefers-reduced-motion: reduce)")
function spring(initial: number, duration: number) {
  let x = initial, v = 0
  return {
    get x() { return x },
    step(target: number, dt: number, stop = false) {
      const next = advance(x, v, target, dt, duration)
      if (still.matches || stop || (Math.abs(next.x - target) < .001 && Math.abs(next.v) < .01)) {
        x = target; v = 0
      } else { x = next.x; v = next.v }
      return x
    },
  }
}

function cable(group: SVGGElement) {
  const [ghost, pen, spark] = group.querySelectorAll("path")
  const [origin, socket, plug] = group.querySelectorAll("circle")
  const point = (el: SVGCircleElement, [x, y]: Pt) => { el.setAttribute("cx", String(x)); el.setAttribute("cy", String(y)) }
  let pulse = 1
  return {
    route(end: Pt, route: Pt[], seedVal: number) {
      const curve = scribble(route, seedVal, 1)
      ghost!.setAttribute("d", curve.ghost); pen!.setAttribute("d", curve.d); spark!.setAttribute("d", curve.d)
      point(origin!, curve.start); point(socket!, end); point(plug!, curve.end)
    },
    send(delay: number) { if (pulse >= 1) pulse = -delay },
    busy: () => pulse < 1,
    move(dt: number) {
      if (pulse >= 1) return
      pulse = still.matches ? 1 : Math.min(1, pulse + dt / .26)
      spark!.setAttribute("opacity", String(Math.max(0, Math.sin(Math.PI * pulse))))
      spark!.setAttribute("stroke-dashoffset", String(.2 - pulse * 1.2))
    },
  }
}

function size(c: Ink, box: Box) {
  const dpr = Math.min(3, Math.max(2, devicePixelRatio || 1))
  const scale = Math.min(box.width / W, box.height / H)
  const w = c.canvas.width = Math.round(box.width * dpr), h = c.canvas.height = Math.round(box.height * dpr)
  c.setTransform(scale * dpr, 0, 0, scale * dpr, w / 2, h / 2)
  c.imageSmoothingQuality = "high"
  return scale
}

function time() {
  const now = new Date(), m = now.getMinutes() + now.getSeconds() / 60
  return [(now.getHours() % 12 + m / 60) / 12, m / 60, now.getSeconds() / 60]
}

export function createEffectsStage(watch: HTMLCanvasElement, disk: HTMLCanvasElement, svg: SVGSVGElement) {
  const clockFace = watch.getContext("2d")!, driveFace = disk.getContext("2d")!
  const dialPlates = [dial(false), dial(true)], drivePlates = [drive(false), drive(true)]
  let kDialPlates: HTMLCanvasElement[] | null = null
  let kDrivePlates: HTMLCanvasElement[] | null = null
  let kawaii = isKawaii()
  const hands = [hand(25, 2.65), hand(37, 1.9), hand(44, 0)], arm = actuator()
  const angles = time().map(t => spring(t, .23))
  const clockWire = cable(svg.children[0] as SVGGElement), diskWire = cable(svg.children[1] as SVGGElement)
  let routeDisk: (slack: number) => void = () => {}
  const ink = spring(1, .46), slack = spring(0, .28), radius = spring(PARK, .23), lift = spring(1, .15), speed = spring(0, .29)
  const first = spring(0, .18), failed = spring(0, .3)
  let mode: EffectMode = "prod", spin = 0, contact = 0, elapsed = 0, finished = 0
  let phase: "ready" | "seek" | "write" | "park" = "ready"
  let existing = 0, length = 0, partial = 0, start = 0, badStart = 0
  let lastSparkBeat = -1, wasDancing = false

  function applyTransform(el: HTMLCanvasElement, tx: number, ty: number, rotDeg: number, sx: number, sy: number) {
    const t = Math.abs(tx) > 0.02 || Math.abs(ty) > 0.02 || Math.abs(rotDeg) > 0.02 || Math.abs(sx - 1) > 0.001
      ? `translate3d(${tx.toFixed(2)}px,${ty.toFixed(2)}px,0) rotate(${rotDeg.toFixed(2)}deg) scale(${sx.toFixed(4)},${sy.toFixed(4)})`
      : ""
    if (el.style.transform !== t) el.style.transform = t
  }

  function clockDraw(d = REST_DANCE) {
    wasDancing = d.active
    const c = clockFace
    const dg = d.active ? d.gain : 0
    // Additive alarm-clock hop & tick rotation (returns strictly to "" at rest).
    if (d.active && !still.matches) {
      applyTransform(
        watch,
        d.sway * (1.2 + 4.5 * dg),
        -d.bounce * (2.5 + 10.5 * dg),
        d.sway * (2.8 + 12 * dg),
        1 + d.kick * (0.025 + 0.075 * dg),
        1 - d.kick * (0.02 + 0.055 * dg),
      )
    } else {
      applyTransform(watch, 0, 0, 0, 1, 1)
    }

    // Crisp beat-locked tick offset on the second hand, gentle nod on hour/minute hands.
    const secTick = d.active ? (Math.sin(d.phase * Math.PI) * 0.16 + d.kick * 0.34) * d.parity * dg : 0
    const minTick = d.active ? d.snare * d.parity * 0.14 * dg : 0
    const hrTick = d.active ? d.sway * 0.08 * dg : 0

    if (kawaii) {
      kDialPlates ??= [kawaiiDial(false), kawaiiDial(true)]
      surface(c, kDialPlates, ink.x)
      c.save(); c.translate(0, 4)
      // Cute face tucked on the dial face
      if (ink.x > 0.35) {
        c.save(); c.globalAlpha = smooth((ink.x - 0.35) / 0.45)
        const mood = !d.active ? "happy" : d.intensity > 0.6 && d.kick > 0.3 ? "joy" : d.intensity > 0.35 && d.parity < 0 ? "wink" : "happy"
        kawaiiFace(c, 0, 16, 15, mood, KAWAII.cocoa, KAWAII.pinkHot, 0.6)
        c.restore()
      }
      if (ink.x < .25) {
        c.save(); c.globalAlpha = smooth(1 - ink.x * 4)
        const pop = 1 + d.kick * 0.18 * dg
        c.scale(pop, pop)
        c.fillStyle = KAWAII.pinkSoft; c.strokeStyle = KAWAII.cocoa; c.lineWidth = 3
        c.textAlign = "center"; c.textBaseline = "middle"; c.font = `700 21px ${ROUND}`
        c.strokeText("0", 0, 18); c.fillText("0", 0, 18)
        c.restore()
      }
      // Chunky rounded cocoa hands + heart-tipped strawberry second hand
      const drawKHand = (ang: number, len: number, w: number, col: string, isSec: boolean) => {
        c.save(); c.rotate(ang); c.lineCap = "round"
        if (isSec) {
          line(c, 0, -len + 4, 0, 8, KAWAII.pinkHot, 1.9)
          kawaiiHeart(c, 0, -len + 2, 3.4, KAWAII.pinkHot, KAWAII.cocoa)
        } else {
          line(c, 0, -len, 0, 4.5, ink.x > 0.5 ? KAWAII.cocoa : KAWAII.cream, w)
          line(c, 0, -len + 2.5, 0, 2, col, w * 0.45)
        }
        c.restore()
      }
      drawKHand(angles[0]!.x * tau + hrTick, 17.5, 4.8, KAWAII.lav, false)
      drawKHand(angles[1]!.x * tau + minTick, 25, 3.7, KAWAII.pinkSoft, false)
      drawKHand(angles[2]!.x * tau + secTick, 30, 1.9, KAWAII.pinkHot, true)
      c.fillStyle = KAWAII.gold; disc(c, 0, 0, 3.8); ring(c, 0, 0, 3.8, KAWAII.cocoa, 1.4)
      c.restore()
      if (d.active && d.intensity > 0.32) {
        kawaiiSparkle(c, -56, -42, 5.5 * (0.6 + 0.5 * d.kick), KAWAII.gold)
        kawaiiSparkle(c, 58, 38, 4.8 * (0.6 + 0.5 * d.snare), KAWAII.pinkSoft)
      }
      return
    }

    surface(c, dialPlates, ink.x)
    if (ink.x < .2) {
      c.globalAlpha = smooth(1 - ink.x * 5); c.fillStyle = paper
      c.textAlign = "center"; c.textBaseline = "middle"; c.font = `700 22px ${MONO}`
      c.fillText("0", 0, 26); c.globalAlpha = 1
    }
    const adds = [hrTick, minTick, secTick]
    hands.forEach((draw, i) => draw(c, angles[i]!.x * tau + adds[i]!, 1.1 + .65 * i, ink.x))
    c.fillStyle = black; disc(c, 0, 0, 3.8); ring(c, 0, 0, 3.8, paper, .65)
    c.fillStyle = RED; disc(c, 0, 0, 2.2); c.fillStyle = paper; disc(c, -.35, -.35, .8)
  }

  function diskDraw(d = REST_DANCE) {
    const c = driveFace
    const dg = d.active ? d.gain : 0
    if (d.active && !still.matches) {
      applyTransform(
        disk,
        -d.sway * (1.0 + 3.8 * dg),
        -d.bounce * (2.0 + 8.5 * dg),
        -d.sway * (1.8 + 7.5 * dg),
        1 + d.kick * (0.02 + 0.06 * dg),
        1 - d.kick * (0.015 + 0.045 * dg),
      )
    } else {
      applyTransform(disk, 0, 0, 0, 1, 1)
    }
    // Additive DJ scratch / kick surge without mutating the real simulation `spin`.
    const spinDraw = spin + (d.active ? (d.sway * 0.42 + d.kick * 0.36) * dg : 0)
    const armAdd = d.active ? (d.snare * 0.16 - d.kick * 0.09) * dg : 0

    if (kawaii) {
      kDrivePlates ??= [kawaiiDrive(false), kawaiiDrive(true)]
      surface(c, kDrivePlates, ink.x)
      c.save(); c.translate(PX, PY)
      c.save(); c.rotate(spinDraw)
      for (let i = 0; i < 6; i++) {
        c.rotate(tau / 6)
        kawaiiSparkle(c, 0, 24, 2.8, i % 2 ? KAWAII.gold : KAWAII.pinkSoft)
      }
      c.beginPath(); c.arc(0, 0, R - 7, 0, .28); stroke(c, "rgba(255,94,144,0.55)", 2.2)
      c.restore()
      const track = (r: number, a: number, extent: number, alpha: number, color: string) => {
        if (!alpha || !extent) return
        c.globalAlpha = alpha; c.lineCap = "round"
        const tail = extent === tau ? 0 : a + spinDraw
        c.beginPath(); c.arc(0, 0, r, tail - extent, tail)
        stroke(c, KAWAII.cocoa, 5.4); stroke(c, color, 3.2)
      }
      track(TRACK, start, length, first.x, KAWAII.mint)
      track(SECOND, badStart, partial, failed.x, KAWAII.pinkHot)
      c.globalAlpha = 1
      if (ink.x > 0.35) {
        c.save(); c.globalAlpha = smooth((ink.x - 0.35) / 0.45)
        kawaiiFace(c, 0, 0.5, 11.5, d.active && d.snare > 0.35 ? "joy" : "sweet", KAWAII.cocoa, KAWAII.pinkHot, 0.65)
        c.restore()
      }
      c.restore()

      // Glossy butter-cream actuator arm with strawberry heart head
      c.save(); c.translate(VX, VY)
      const angle = armAngle(radius.x) + armAdd, reach = 1 - lift.x * .04
      c.save(); c.rotate(angle); c.scale(reach, 1); c.lineCap = "round"
      line(c, 0, 0, ARM, 0, KAWAII.cocoa, 8.8)
      line(c, 0, 0, ARM, 0, KAWAII.butter, 5.0)
      kawaiiHeart(c, ARM, 0, 4.6, KAWAII.pinkHot, KAWAII.cocoa)
      c.restore()
      c.fillStyle = KAWAII.pinkSoft; disc(c, 0, 0, 9.2); ring(c, 0, 0, 9.2, KAWAII.cocoa, 2.0)
      c.fillStyle = KAWAII.gold; disc(c, 0, 0, 4.5); ring(c, 0, 0, 4.5, KAWAII.cocoa, 1.3)
      c.restore()
      return
    }

    surface(c, drivePlates, ink.x)
    c.save(); c.translate(PX, PY)
    c.save(); c.rotate(spinDraw)
    for (let i = 0; i < 6; i++) {
      c.rotate(tau / 6)
      c.fillStyle = black; disc(c, 0, 9.5, 1.65); ring(c, 0, 9.5, 1.65, "#cccac4", .55)
    }
    c.beginPath(); c.arc(0, 0, R - 4, 0, .23); stroke(c, "#151515aa", 2.6); stroke(c, "#edece7cc", 1.3)
    c.beginPath(); c.arc(0, 0, R - 4, 2.3, 3.1); stroke(c, "#19191999", .9)
    c.restore()
    const track = (r: number, a: number, extent: number, alpha: number, color: string) => {
      if (!alpha || !extent) return
      c.globalAlpha = alpha; c.lineCap = "round"
      const tail = extent === tau ? 0 : a + spinDraw
      c.beginPath(); c.arc(0, 0, r, tail - extent, tail)
      stroke(c, "#09090aed", 5.2); stroke(c, color, 3)
    }
    track(TRACK, start, length, first.x, paper)
    track(SECOND, badStart, partial, failed.x, RED)
    c.restore()

    c.save(); c.translate(VX, VY)
    const angle = armAngle(radius.x) + armAdd, reach = 1 - lift.x * .04
    arm(c, angle, 1.6 + lift.x * 3.5, .5 + ink.x * .5, reach)
    c.fillStyle = black; disc(c, 0, 0, 9.4); ring(c, 0, 0, 8, paper, 1.25)
    ring(c, 0, 0, 5, "#a9a8a2", 1.4); c.fillStyle = paper; disc(c, 0, 0, 2.25)
    c.beginPath(); c.arc(0, 0, 6, 2.6, 5.1); stroke(c, paper, 1.2)
    c.rotate(angle); c.fillStyle = RED; c.globalAlpha = Math.max(1 - lift.x, d.active ? d.kick * dg : 0)
    disc(c, ARM * reach, 0, 2.1 + d.kick * dg * 1.1); c.restore()
  }

  function begin(next: EffectMode) {
    mode = next; phase = "seek"; elapsed = 0; existing = length
    clockWire.send(0); diskWire.send(.28)
    if (still.matches) tick(0)
    else clock.wake()
  }

  function tick(dt: number, now = performance.now()) {
    const real = mode === "prod", fault = mode === "faults", reduced = still.matches
    const d = reduced ? REST_DANCE : sampleDance(now)
    elapsed += dt
    if (reduced) {
      phase = "park"; length = tau; partial = 0; finished = elapsed - 1
    }
    const prev = ink.x
    ink.step(+real, dt)
    let changed = prev !== ink.x || d.active
    const turns = time()
    angles.forEach((s, i) => {
      const from = s.x, goal = real ? turns[i]! : 0
      const to = goal + Math.round(from - goal)
      if (s.step(to, dt) !== from) changed = true
    })
    if (d.active && !reduced) {
      const stride = d.intensity > 0.55 ? 1 : 2
      if (d.beat !== lastSparkBeat && d.beat % stride === 0) {
        lastSparkBeat = d.beat
        if ((d.beat & 1) === 0) clockWire.send(0)
        else diskWire.send(0)
      }
    } else {
      lastSparkBeat = -1
    }
    if (changed || reduced || wasDancing) clockDraw(d)

    const r = fault ? SECOND : TRACK, seeking = phase === "seek", writing = phase === "write"
    const parked = phase === "park", jammed = parked && fault, after = elapsed - finished
    const gap = slack.x
    if (slack.step(+jammed, dt) !== gap) routeDisk(slack.x)
    clockWire.move(dt); diskWire.move(dt)
    lift.step(+(phase === "ready" || (seeking && elapsed < .16) || (parked && after > .07)), dt)
    radius.step(seeking || writing || (parked && after < .15) ? r : PARK, dt)
    speed.step(seeking || writing ? 8.4 : real ? 1 : 0, dt)
    if (!jammed && !reduced) spin += speed.x * dt

    if (fault && seeking) length = existing + (tau - existing) * smooth(elapsed / .25)
    first.step(+(fault || writing || parked), dt)
    failed.step(+(fault && (writing || (parked && after < .28))), dt)
    if (seeking && elapsed >= .32) {
      contact = spin
      const a = tipAngle(r) - spin
      if (fault) { badStart = a; partial = 0 }
      else { start = a; length = 0 }
      phase = "write"
    }
    if (writing) {
      const limit = fault ? tau * .61 : tau, swept = Math.min(spin - contact, limit)
      if (fault) partial = swept
      else length = swept
      if (swept === limit) {
        if (fault) { spin = contact + limit; speed.step(0, 0, true) }
        phase = "park"; finished = elapsed
      }
    }
    diskDraw(d)
    return !reduced && (d.active || real || !parked || after < .85 || clockWire.busy() || diskWire.busy())
  }

  const clock = simClock(svg, tick)
  const offDance = subscribeDance(() => clock.wake())
  const offKawaii = subscribeKawaii(on => {
    kawaii = on
    const d = still.matches ? REST_DANCE : sampleDance()
    clockDraw(d); diskDraw(d)
    clock.wake()
  })
  const arrive = new IntersectionObserver(entries => {
    if (entries.some(e => e.intersectionRatio >= .4)) {
      arrive.disconnect()
      if (!still.matches && phase === "ready") begin(mode)
    }
  }, {threshold: .4})
  arrive.observe(disk)
  const onMotion = () => { if (still.matches) tick(0); else clock.wake() }
  still.addEventListener("change", onMotion)
  onMotion()
  return {
    layout(stage: Box, [ca, da]: [Pt, Pt], [cs, ds]: [Box, Box], narrow: boolean) {
      const scale = size(clockFace, cs), dsScale = size(driveFace, ds)
      svg.setAttribute("viewBox", `0 0 ${stage.width} ${stage.height}`)
      const jack = (box: Box, r: number): Pt => [box.left - stage.left + box.width / 2 - (narrow ? 0 : r), box.top - stage.top + box.height / 2 - (narrow ? r : 0)]
      const cp = jack(cs, CLOCK * scale), dp = jack(ds, (narrow ? HH : HW) * dsScale)
      const gut = Math.min(stage.width - 8, Math.max(da[0] + 24, cp[0] + 48))
      const dx = cp[0] - ca[0]
      clockWire.route(cp, narrow
        ? [ca, [ca[0] + 24, ca[1]], [gut, ca[1] - 2], [gut, ca[1] + 34], [gut, cp[1] - 28], [cp[0], cp[1] - 22], cp]
        : [ca, [ca[0] + dx * .64, ca[1]], [cp[0] - dx * .34, cp[1]], cp], 7)
      routeDisk = drop => {
        const [x, y] = [dp[0] + drop * (narrow ? 24 : -21), dp[1] + drop * (narrow ? -18 : 26)]
        diskWire.route(dp, narrow
          ? [da, [da[0] - 2, da[1] + 38], [x + 4, da[1] + 26 + drop * 34], [x, y]]
          : [da, [da[0] + (x - da[0]) * .6, da[1]], [x - (x - da[0]) * .35, y - 40 * drop], [x, y]], 19)
      }
      routeDisk(slack.x); const d = still.matches ? REST_DANCE : sampleDance(); clockDraw(d); diskDraw(d); if (d.active) clock.wake()
    },
    run: begin,
    refreshFonts() { dialPlates[0] = dial(false); const d = still.matches ? REST_DANCE : sampleDance(); clockDraw(d); if (d.active) clock.wake() },
    dispose() { arrive.disconnect(); offDance(); offKawaii(); clock.dispose(); still.removeEventListener("change", onMotion) },
  }
}
