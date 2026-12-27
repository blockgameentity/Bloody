import {disc, KAWAII, kawaiiFace, kawaiiHeart, kawaiiSparkle, seed, tau, unit, type Ink} from "./Halftone"
import {beacons, horizon, tilt, type AtlasMap} from "./Atlas"
import {anglePerChart, charts, radius as globeRadius, type Pose, type Pt} from "./Sky"
import type {DanceFrame} from "./Dance"

export const craters = [
  {name:"Herschel", x:164, y:99, r:23},
  {name:"Arthur", x:185, y:184, r:10},
  {name:"Merlin", x:265, y:140, r:8},
]

const random=seed(792)
const pits=[
  ...craters,
  ...Array.from({length:104},()=>({
    x:93+random()*214, y:15+random()*214, r:1+8*random()**3,
  })).filter(p=>Math.hypot(p.x-200,p.y-122)+p.r*1.2<101),
]
const relief=pits.map((_,i)=>i<3?1:.32+.63*random())
export const moons=[
  [318,29,8.5], [331,190,16], [84,220,9], [182,21,7], [37,125,6],
] as const

// Extra decorative craters for kawaii Mimas, keeping the face zone clean.
const softPits = pits.slice(3, 28).filter(p =>
  p.r >= 2.6 && Math.hypot(p.x - 216, p.y - 130) > 36 + p.r && Math.hypot(p.x - 200, p.y - 122) + p.r < 93,
)

// Screen bounds followed by four parameters for the light function.
export class Scene {
  length=0
  constructor(readonly data:Float32Array) {}
  add(kind:number,x:number,y:number,w:number,h:number,a:number,b=0,c=0,d=0) {
    if(x+w< -70 || y+h< -70 || x-w>470 || y-h>314) return
    const buf=this.data, i=this.length
    buf[i]=kind; buf[i+1]=x; buf[i+2]=y; buf[i+3]=w; buf[i+4]=h
    buf[i+5]=a; buf[i+6]=b; buf[i+7]=c; buf[i+8]=d
    this.length+=9
  }
  dot(x:number,y:number,r:number,power:number) {
    this.add(0,x,y,r,r,1/(r*r),power)
  }
  line(from:Pt,to:Pt,width:number,ink:number) {
    const x=(to.x-from.x)*.5,y=(to.y-from.y)*.5
    this.add(1,from.x+x,from.y+y,Math.abs(x)+3,Math.abs(y)+3,x,y,width,ink)
  }
  star(x:number,y:number,size:number,power:number) {
    if(power>0) this.add(7,x,y,30*size,30*size,size,power)
  }
}

export function moonPlacement(i:number, mx:number, my:number, r:number, t:number, x:number, y:number, s:number, dance?:Readonly<DanceFrame>) {
  let angle = (1 - t) * (mx < 200 ? .26 : -.26)
  let radMul = 1
  let hopY = 0
  let sizeMul = 1
  if (dance?.active) {
    const g = dance.gain
    angle += Math.sin(dance.beatPos * Math.PI * 0.5 + i * 1.45) * (0.08 + 0.34 * g)
    radMul += dance.kick * (0.06 + 0.22 * g) + Math.cos(dance.beatPos * Math.PI + i * 1.15) * (0.03 + 0.1 * g)
    hopY = -Math.abs(Math.sin(dance.beatPos * Math.PI + i * 0.92)) * (2.5 + 10.5 * g) * s
    sizeMul += dance.kick * (0.05 + 0.2 * g)
  }
  const c = s * radMul * Math.cos(angle), d = s * radMul * Math.sin(angle)
  return {
    x: x + (mx - 200) * c - (my - 122) * d,
    y: y + (mx - 200) * d + (my - 122) * c + hopY,
    r: r * s * t * sizeMul,
  }
}

export function system(scene:Scene,planet:Pose,moon:Pose,count:number,rings:number,dance?:Readonly<DanceFrame>) {
  const {x,y,scale:s}=planet
  scene.add(4,x,y,166*s,83*s,s,rings)
  moons.forEach(([mx,my,r],i)=>{
    const t=unit(count-i-1)
    if(!t) return
    const p=moonPlacement(i,mx,my,r,t,x,y,s,dance)
    scene.add(5,p.x,p.y,p.r,p.r,p.r)
  })
  const r=101*moon.scale
  scene.add(5,moon.x,moon.y,r,r,r)
  for(const [i,pit] of pits.entries()) {
    const size=pit.r*moon.scale
    if(size<=.5) continue
    scene.add(6,moon.x+(pit.x-200)*moon.scale,moon.y+(pit.y-122)*moon.scale,
      size*1.2+1,size*1.2+1,size,Number(pit.r>20),relief[i]!)
  }
}

const skies=[0,1,2,3].map(()=>Array.from({length:1100},()=>({
  x:random()*700-350, y:random()*490-245,
  depth:.37+random()*.63, size:.42+1.74*random()**5,
})))
export function field(scene:Scene,view:Pose[]) {
  skies.forEach((sky,i)=>{
    const {x,y,scale:s}=view[i]!
    if(s<.07) return
    for(const star of sky) {
      const z=1+(1/s-1)/star.depth
      if(z<=0) continue
      const a=200+((x-200)/s+star.x)/z, b=122+((y-122)/s+star.y)/z
      if(a< -50 || b< -40 || a>450 || b>284) continue
      const r=Math.min(2.65,star.size/z)
      if(r>.16) scene.dot(a,b,r+1,.8*unit((r-.16)/1.6))
    }
  })
}

const arms=Array.from({length:620},(_,j)=>{
  const r=.06+.99*random(),t=(r-.82)/(r+1.18)
  const angle=(j%2)*Math.PI-5.44*t*(1+t*t*(.333+.31*t*t))+(random()+random()-1)*.68
  const x=177*r*Math.cos(angle),y=64*r*Math.sin(angle)
  return Array.from({length:12},()=>{
    const u=x+12*(random()+random()-1), v=y+7*(random()+random()-1)
    return {x:.94*u+.342*v, y:.94*v-.342*u, r:.16+.86*random()**4}
  })
}).flat()
export type Star=Pt & {size:number}
export function galaxy(scene:Scene,p:Pose,stars:Star[],selected:number,dance?:Readonly<DanceFrame>) {
  const {x,y,scale:s}=p
  if(s<16) scene.add(3,x,y,191*s,96*s,s)
  if(s>.17) for(const star of arms) {
    const r=star.r*s
    if(r<=.18) continue
    const a=x+star.x*s,b=y+star.y*s
    if(a< -50 || b< -40 || a>450 || b>284) continue
    scene.dot(a,b,1+Math.min(1.8,r*.47),.78*unit((r-.18)*.47))
  }
  stars.forEach((star,i)=>{
    if(i===selected) return
    const a=x+(star.x-200)*s,b=y+(star.y-122)*s
    let mul = 1
    if (dance?.active) {
      const g = dance.gain
      mul += (dance.kick * 0.34 + Math.max(0, Math.sin(dance.beatPos * Math.PI + i * 1.25)) * 0.42 + dance.hat * 0.25) * g
    }
    scene.star(a,b,star.size*mul*Math.min(1,s**.68),unit(s*4))
  })
}

/* ── Kawaii cosmos (Midnight Cotton-Candy) ── */
const kRand = seed(4219)
const kColors = [KAWAII.cream, KAWAII.gold, KAWAII.pinkSoft, KAWAII.lav, KAWAII.sky] as const
const moonColors = [KAWAII.mint, KAWAII.sky, KAWAII.gold, KAWAII.lav, KAWAII.pinkSoft] as const
const kSkyStars = Array.from({length: 110}, (_, i) => ({
  x: -56 + kRand() * 512,
  y: -52 + kRand() * 348,
  r: 0.7 + kRand() ** 3.2 * 2.9,
  phase: kRand() * tau,
  speed: 0.8 + kRand() * 1.8,
  color: kColors[i % kColors.length]!,
  sparkle: kRand() > 0.74,
}))
const kGalaxyKnots = Array.from({length: 160}, (_, j) => {
  const r = 0.08 + 0.96 * kRand()
  const t = (r - 0.82) / (r + 1.18)
  const angle = (j % 2) * Math.PI - 5.2 * t * (1 + t * t * 0.38) + (kRand() + kRand() - 1) * 0.52
  return {
    x: 172 * r * Math.cos(angle) + (kRand() - 0.5) * 14,
    y: 62 * r * Math.sin(angle) + (kRand() - 0.5) * 9,
    r: 1.2 + kRand() ** 2.2 * 3.8,
    color: kColors[(j + (r > 0.55 ? 3 : 1)) % kColors.length]!,
    kind: j % 13 === 0 ? "heart" : j % 5 === 0 ? "sparkle" : "dot",
    phase: kRand() * tau,
  } as const
})
function drawKawaiiStar(c: Ink, x: number, y: number, r: number, color: string = KAWAII.gold, rot = 0) {
  const g = c.createRadialGradient(x, y, r * 0.08, x, y, r * 1.4)
  g.addColorStop(0, "rgba(255,248,226,0.9)")
  g.addColorStop(0.45, "rgba(255,196,213,0.34)")
  g.addColorStop(1, "rgba(255,147,174,0)")
  c.fillStyle = g
  disc(c, x, y, r * 1.4)
  kawaiiSparkle(c, x, y, r * 1.15, color, rot)
  kawaiiSparkle(c, x, y, r * 0.58, "#ffffff", rot)
}

function drawKawaiiGlobe(c: Ink, p: Pose, map: AtlasMap, diskScale: number, dance: Readonly<DanceFrame>, time: number, alpha: number) {
  const s = p.scale, r = globeRadius * s
  if (r < 6 || alpha <= 0.01) return
  const g = dance.active ? dance.gain : 0
  const rot = dance.active ? dance.sway * (0.04 + 0.14 * g) : 0
  const pulse = 1 + (dance.active ? dance.kick * (0.02 + 0.07 * g) : 0)
  const sr = r * pulse
  const project = (x: number, y: number) => {
    const q = tilt(x, y)
    return { x: s * pulse * q.x, y: s * pulse * q.y }
  }
  c.save()
  c.globalAlpha *= alpha
  c.translate(p.x, p.y)
  if (rot) c.rotate(rot)

  // Soft outer halo
  const halo = c.createRadialGradient(0, 0, sr * 0.85, 0, 0, sr * 1.24)
  halo.addColorStop(0, "rgba(205,184,255,0.22)")
  halo.addColorStop(1, "rgba(205,184,255,0)")
  c.fillStyle = halo
  disc(c, 0, 0, sr * 1.24)

  // Translucent dreamy lavender snowglobe
  const body = c.createRadialGradient(-sr * 0.28, -sr * 0.3, sr * 0.1, 0, 0, sr)
  body.addColorStop(0, "rgba(104,74,148,0.88)")
  body.addColorStop(0.58, "rgba(54,36,88,0.92)")
  body.addColorStop(1, "rgba(32,20,56,0.96)")
  c.fillStyle = body
  disc(c, 0, 0, sr)

  // Outer graduated pastel tick ring
  const detail = 1 / (s ** 0.54 * (1 + (s / 10) ** 4))
  if (s < 3.5) {
    c.save()
    c.rotate((dance.active ? dance.snare * dance.parity * 0.06 * g : 0) + time * 0.012)
    c.lineCap = "round"
    for (let j = 0; j < 72; j++) {
      const a = (j * tau) / 72
      const major = j % 6 === 0
      const len = major ? 9.5 : j % 3 === 0 ? 6.5 : 3.8
      c.strokeStyle = major ? KAWAII.gold : "rgba(241,213,227,0.48)"
      c.lineWidth = (major ? 1.55 : 0.85) * Math.min(1.4, s * pulse)
      c.beginPath()
      c.moveTo((sr + 3.2 * s) * Math.sin(a), (sr + 3.2 * s) * Math.cos(a))
      c.lineTo((sr + (3.2 + len) * s) * Math.sin(a), (sr + (3.2 + len) * s) * Math.cos(a))
      c.stroke()
    }
    c.restore()
  }

  // Grid lines clipped inside the globe
  c.save()
  c.beginPath(); c.arc(0, 0, sr, 0, tau); c.clip()
  c.strokeStyle = `rgba(218,198,255,${(0.32 * detail).toFixed(3)})`
  c.lineWidth = Math.max(0.6, 0.9 * Math.min(1.5, s))
  for (let i = 1; i < 6; i++) {
    const a = (i * tau) / 12, y = globeRadius * Math.cos(a), dx = globeRadius * Math.sin(a)
    const u = project(-dx, y), v = project(dx, y)
    c.beginPath(); c.moveTo(u.x, u.y); c.lineTo(v.x, v.y); c.stroke()
  }
  for (let i = 0; i < 12; i++) {
    const a = (i * tau) / 12 - map.angle
    if (Math.cos(a) < 0) continue
    const w = globeRadius * Math.sin(a)
    c.beginPath()
    for (let j = 0; j <= 32; j++) {
      const t = (j * tau) / 64, q = project(w * Math.sin(t), -globeRadius * Math.cos(t))
      if (j === 0) c.moveTo(q.x, q.y)
      else c.lineTo(q.x, q.y)
    }
    c.stroke()
  }
  // Glossy bubble highlight arc
  c.strokeStyle = "rgba(255,248,242,0.34)"
  c.lineWidth = Math.max(1.8, sr * 0.048)
  c.lineCap = "round"
  c.beginPath()
  c.arc(0, 0, sr * 0.86, Math.PI * 1.12, Math.PI * 1.56)
  c.stroke()
  c.restore()

  // Outline ring
  c.strokeStyle = KAWAII.cocoa
  c.lineWidth = Math.max(1.8, 3.6 * Math.min(1.4, s))
  c.beginPath(); c.arc(0, 0, sr, 0, tau); c.stroke()
  c.strokeStyle = KAWAII.pinkSoft
  c.lineWidth = Math.max(1, 1.5 * Math.min(1.4, s))
  c.beginPath(); c.arc(0, 0, sr, 0, tau); c.stroke()

  // Constellations
  const reach = 10.2 * s * pulse
  charts.forEach((chart, ci) => {
    const opacity = unit((Math.cos(map.angle - ci * anglePerChart) + 0.28) * 1.65)
    if (!opacity) return
    const pts = map.view[ci]!
    const mark = pts[beacons[ci]!]!
    c.save()
    c.globalAlpha *= opacity
    c.lineCap = "round"
    for (const path of chart.paths) {
      for (let j = 1; j < path.length; j++) {
        const a = pts[path[j - 1]!]!, b = pts[path[j]!]!
        if (a.z <= 0 && b.z <= 0) continue
        const u = horizon(a, b), v = horizon(b, a)
        const pu = project(u.x, u.y), pv = project(v.x, v.y)
        const st = unit(Math.max(a.z, b.z) / 16)
        c.strokeStyle = `rgba(255,147,174,${(0.32 * st).toFixed(2)})`
        c.lineWidth = 4.2 * Math.min(1.5, s)
        c.beginPath(); c.moveTo(pu.x, pu.y); c.lineTo(pv.x, pv.y); c.stroke()
        c.strokeStyle = `rgba(255,212,228,${(0.92 * st).toFixed(2)})`
        c.lineWidth = 1.8 * Math.min(1.5, s)
        c.beginPath(); c.moveTo(pu.x, pu.y); c.lineTo(pv.x, pv.y); c.stroke()
      }
    }
    if (mark.z > 0) {
      const q = project(mark.x, mark.y)
      c.strokeStyle = KAWAII.gold
      c.lineWidth = Math.max(1, 1.3 * Math.min(1.5, s))
      c.setLineDash([2.5, 2.5])
      c.beginPath(); c.arc(q.x, q.y, reach, 0, tau); c.stroke()
      c.setLineDash([])
    }
    pts.forEach((v, j) => {
      if (v.z <= 0) return
      const q = project(v.x, v.y)
      const shimmer = 1 + 0.14 * Math.sin(time * 2.8 + j * 1.4) + (dance.active ? dance.kick * 0.45 * g : 0)
      const sz = chart.dots[j]![2] * 7.2 * Math.min(1.6, s) * shimmer
      const fade = v === mark ? 1 / (1 + (diskScale * 12) ** 4) : 1
      if (fade > 0.05) {
        c.save()
        c.globalAlpha *= unit(v.z / 32) * fade
        drawKawaiiStar(c, q.x, q.y, sz, j % 2 ? KAWAII.gold : KAWAII.cream, (j * 0.3 + time * 0.3) * 0.25)
        c.restore()
      }
    })
    c.restore()
  })
  c.restore()
}

function drawKawaiiGalaxy(c: Ink, p: Pose, stars: Star[], selected: number, planetScale: number, dance: Readonly<DanceFrame>, time: number, alpha: number) {
  const s = p.scale
  if (s < 0.03 || s > 18 || alpha <= 0.01) return
  const g = dance.active ? dance.gain : 0
  const spin = -0.35 + (dance.active ? dance.sway * (0.05 + 0.18 * g) : 0)
  const pulse = 1 + (dance.active ? dance.kick * (0.03 + 0.1 * g) : 0)
  c.save()
  c.globalAlpha *= alpha
  c.translate(p.x, p.y)

  if (s < 14) {
    c.save()
    c.rotate(spin)
    c.scale(s * pulse, s * pulse)
    // Soft cotton-candy outer glow
    const outer = c.createRadialGradient(0, 0, 8, 0, 0, 185)
    outer.addColorStop(0, "rgba(255,243,236,0.52)")
    outer.addColorStop(0.28, "rgba(255,147,174,0.34)")
    outer.addColorStop(0.58, "rgba(205,184,255,0.22)")
    outer.addColorStop(1, "rgba(168,224,255,0)")
    c.fillStyle = outer
    c.beginPath(); c.ellipse(0, 0, 185, 76, 0, 0, tau); c.fill()

    // Two painted pastel spiral arms
    for (let arm = 0; arm < 2; arm++) {
      c.save()
      c.lineCap = "round"
      for (const [col, w, a] of [
        [arm === 0 ? KAWAII.lav : KAWAII.sky, 34, 0.22],
        [arm === 0 ? KAWAII.pink : KAWAII.peach, 18, 0.34],
        [KAWAII.cream, 7, 0.32],
      ] as const) {
        c.strokeStyle = col
        c.globalAlpha = alpha * a
        c.lineWidth = w
        c.beginPath()
        for (let i = 0; i <= 36; i++) {
          const u = i / 36
          const r = 0.08 + u * 0.92
          const t = (r - 0.82) / (r + 1.18)
          const ang = arm * Math.PI - 5.1 * t * (1 + t * t * 0.36)
          const gx = 166 * r * Math.cos(ang), gy = 58 * r * Math.sin(ang)
          if (i === 0) c.moveTo(gx, gy)
          else c.lineTo(gx, gy)
        }
        c.stroke()
      }
      c.restore()
    }

    // Sparkling knots, stars and tiny hearts along arms
    if (s > 0.22) {
      for (const k of kGalaxyKnots) {
        const tw = 0.55 + 0.45 * Math.sin(time * 2.4 + k.phase) + (dance.active ? dance.hat * 0.45 * g : 0)
        c.globalAlpha = alpha * unit(tw * 0.85) * unit((s - 0.22) * 3)
        if (k.kind === "heart") kawaiiHeart(c, k.x, k.y, k.r * 0.95, k.color)
        else if (k.kind === "sparkle") kawaiiSparkle(c, k.x, k.y, k.r * 1.45, k.color)
        else { c.fillStyle = k.color; disc(c, k.x, k.y, k.r * 0.72) }
      }
    }

    // Glowing cream-gold central core
    const core = c.createRadialGradient(0, 0, 2, 0, 0, 48)
    core.addColorStop(0, "rgba(255,252,244,0.98)")
    core.addColorStop(0.4, "rgba(255,230,163,0.72)")
    core.addColorStop(0.75, "rgba(255,196,213,0.28)")
    core.addColorStop(1, "rgba(255,196,213,0)")
    c.globalAlpha = alpha
    c.fillStyle = core
    c.beginPath(); c.ellipse(0, 0, 48, 25, 0, 0, tau); c.fill()
    c.restore()
  }

  // Draggable bright stars at exact data positions
  stars.forEach((star, i) => {
    if (i === selected && planetScale > 0.12) return
    const sx = (star.x - 200) * s, sy = (star.y - 122) * s
    const beatPop = dance.active
      ? (dance.kick * 0.36 + Math.max(0, Math.sin(dance.beatPos * Math.PI + i * 1.25)) * 0.42) * g
      : 0.1 * Math.sin(time * 2.2 + i)
    const sz = star.size * 15 * Math.min(1, s ** 0.68) * (1 + beatPop)
    const col = i === selected ? KAWAII.pinkSoft : kColors[i % kColors.length]!
    drawKawaiiStar(c, sx, sy, sz, col, (i * 0.4) * 0.15)
  })
  c.restore()
}

function drawSaturnRings(c: Ink, rScale: number, rings: number, front: boolean) {
  if (rings <= 0.01) return
  const start = front ? 0 : Math.PI
  const end = front ? Math.PI : tau
  c.save()
  c.scale(1, 0.347)
  const reach = 0.6 + 0.4 * rings
  const bands: [number, number, string][] = [
    [152 * reach, 11 * reach, "rgba(205,184,255,0.84)"],
    [140 * reach, 7 * reach, "rgba(255,147,174,0.88)"],
    [122 * reach, 16 * reach, "rgba(255,230,163,0.94)"],
    [104 * reach, 14 * reach, "rgba(255,204,218,0.88)"],
    [91 * reach, 7 * reach, "rgba(255,243,236,0.68)"],
  ]
  // Soft cocoa outer silhouette under ring
  c.save()
  c.strokeStyle = KAWAII.cocoa
  c.lineWidth = (74 * reach) * 0.96
  c.globalAlpha *= rings * 0.14
  c.beginPath(); c.arc(0, 0, 122 * reach, start, end); c.stroke()
  c.restore()
  c.globalAlpha *= rings

  for (const [rad, w, col] of bands) {
    c.strokeStyle = col
    c.lineWidth = w
    c.beginPath(); c.arc(0, 0, rad, start, end); c.stroke()
  }
  // Crisp outer cream-gold rim and cocoa border
  c.strokeStyle = KAWAII.cocoa
  c.lineWidth = Math.max(2.2, 3.2 / Math.max(0.4, rScale))
  c.beginPath(); c.arc(0, 0, 158 * reach, start, end); c.stroke()
  c.strokeStyle = KAWAII.cocoa
  c.lineWidth = Math.max(1.4, 2.0 / Math.max(0.4, rScale))
  c.beginPath(); c.arc(0, 0, 87 * reach, start, end); c.stroke()
  c.strokeStyle = KAWAII.cream
  c.lineWidth = Math.max(1.2, 2.0 / Math.max(0.4, rScale))
  c.beginPath(); c.arc(0, 0, 129 * reach, start, end); c.stroke()
  c.restore()
}

function drawKawaiiSaturn(c: Ink, p: Pose, count: number, rings: number, dance: Readonly<DanceFrame>, time: number, alpha: number) {
  const s = p.scale
  if (s < 0.02 || s > 8 || alpha <= 0.01) return
  const g = dance.active ? dance.gain : 0
  const bodyTilt = -0.3 + (dance.active ? dance.sway * (0.06 + 0.16 * g) : Math.sin(time * 1.1) * 0.02)
  const ringTilt = -0.32 + (dance.active ? (dance.snare * dance.parity * (0.1 + 0.28 * g) + dance.sway * (0.04 + 0.1 * g)) : Math.sin(time * 1.1 + 0.4) * 0.025)
  const sx = 1 + (dance.active ? dance.kick * (0.03 + 0.1 * g) : 0)
  const sy = 1 - (dance.active ? dance.kick * (0.02 + 0.07 * g) : 0)

  // Orbiting candy-pearl moons behind/around Saturn
  moons.forEach(([mx, my, mr], i) => {
    const t = unit(count - i - 1)
    if (!t) return
    const mp = moonPlacement(i, mx, my, mr, t, p.x, p.y, s, dance)
    if (mp.r < 1.2) return
    c.save()
    c.globalAlpha *= alpha
    const col = moonColors[i % moonColors.length]!
    const grad = c.createRadialGradient(mp.x - mp.r * 0.3, mp.y - mp.r * 0.3, mp.r * 0.1, mp.x, mp.y, mp.r)
    grad.addColorStop(0, KAWAII.butter)
    grad.addColorStop(0.55, col)
    grad.addColorStop(1, KAWAII.plumMid)
    c.fillStyle = grad
    disc(c, mp.x, mp.y, mp.r)
    c.strokeStyle = KAWAII.cocoa
    c.lineWidth = Math.max(1.2, mp.r * 0.14)
    c.beginPath(); c.arc(mp.x, mp.y, mp.r, 0, tau); c.stroke()
    c.fillStyle = "rgba(255,255,255,0.72)"
    disc(c, mp.x - mp.r * 0.34, mp.y - mp.r * 0.34, mp.r * 0.19)
    if (mp.r >= 5.5) {
      const mMood = dance.active && dance.intensity > 0.5 ? "joy" : i % 2 === 0 ? "happy" : "sleepy"
      kawaiiFace(c, mp.x, mp.y + mp.r * 0.06, mp.r * 0.72, mMood, KAWAII.cocoa, KAWAII.pinkHot, 0.55)
    }
    c.restore()
  })

  c.save()
  c.globalAlpha *= alpha
  c.translate(p.x, p.y)
  c.scale(s * sx, s * sy)

  // Soft warm glow behind Saturn
  const halo = c.createRadialGradient(0, 0, 52, 0, 0, 128)
  halo.addColorStop(0, "rgba(255,201,168,0.28)")
  halo.addColorStop(0.6, "rgba(255,147,174,0.12)")
  halo.addColorStop(1, "rgba(255,147,174,0)")
  c.fillStyle = halo
  disc(c, 0, 0, 128)

  // Back half of rings
  c.save()
  c.rotate(ringTilt)
  drawSaturnRings(c, s, rings, false)
  c.restore()

  // Saturn body
  const R = 73
  c.save()
  c.rotate(bodyTilt)
  const bg = c.createRadialGradient(-24, -26, 8, 0, 0, R)
  bg.addColorStop(0, "#fff8e8")
  bg.addColorStop(0.45, "#ffd4b8")
  bg.addColorStop(0.82, "#ff9eb8")
  bg.addColorStop(1, "#c87ba4")
  c.fillStyle = bg
  disc(c, 0, 0, R)

  // Pastel cloud stripes clipped inside Saturn
  c.save()
  c.beginPath(); c.arc(0, 0, R, 0, tau); c.clip()
  const stripes: [number, number, string][] = [
    [-46, 13, "rgba(255,230,163,0.62)"],
    [-28, 10, "rgba(255,180,204,0.52)"],
    [-12, 16, "rgba(255,246,232,0.55)"],
    [14, 14, "rgba(255,147,174,0.46)"],
    [34, 16, "rgba(205,184,255,0.44)"],
    [54, 14, "rgba(180,120,175,0.34)"],
  ]
  for (const [sy0, sh, col] of stripes) {
    c.fillStyle = col
    c.beginPath()
    c.ellipse(0, sy0, R * 1.15, sh, 0, 0, tau)
    c.fill()
  }
  // Glossy upper-left crescent highlight
  c.strokeStyle = "rgba(255,255,252,0.72)"
  c.lineWidth = 7.5
  c.lineCap = "round"
  c.beginPath(); c.arc(0, 0, R * 0.81, Math.PI * 1.12, Math.PI * 1.48); c.stroke()
  // Soft shadow cast by ring on lower belly
  if (rings > 0.1) {
    c.strokeStyle = `rgba(62,28,68,${(0.2 * rings).toFixed(2)})`
    c.lineWidth = 9
    c.beginPath(); c.ellipse(0, 12, 80, 18, ringTilt - bodyTilt, 0.1, Math.PI - 0.1); c.stroke()
  }
  c.restore()

  // Sticker outline
  c.strokeStyle = KAWAII.cocoa
  c.lineWidth = Math.max(2.2, 3.6 / Math.max(0.45, s))
  c.beginPath(); c.arc(0, 0, R, 0, tau); c.stroke()

  // Happy Saturn face (positioned above front ring sweep)
  if (s > 0.18) {
    const mood = !dance.active ? "happy"
      : dance.intensity > 0.62 && dance.kick > 0.35 ? "joy"
      : dance.intensity > 0.36 && dance.parity < 0 ? "wink"
      : "happy"
    kawaiiFace(c, 3, -9, 44, mood, KAWAII.cocoa, KAWAII.pinkHot, 0.58)
  }
  c.restore()

  // Front half of rings
  c.save()
  c.rotate(ringTilt)
  drawSaturnRings(c, s, rings, true)
  if (s > 0.35 && rings > 0.2) {
    const sp = 1 + (dance.active ? dance.snare * 0.55 * g : 0.15 * Math.sin(time * 3))
    kawaiiSparkle(c, -148 * (0.6 + 0.4 * rings), 4, 8.5 * sp, KAWAII.gold)
    kawaiiSparkle(c, 152 * (0.6 + 0.4 * rings), -5, 7 * sp, KAWAII.cream)
    if (dance.active && dance.intensity > 0.3) {
      kawaiiHeart(c, 124, -36 - dance.bounce * 12 * g, 6.5 * (0.7 + 0.4 * g), KAWAII.pink, KAWAII.cocoa, 0.18)
      kawaiiHeart(c, -126, -30 - dance.bounce * 10 * g, 5.5 * (0.7 + 0.4 * g), KAWAII.gold, KAWAII.cocoa, -0.22)
    }
  }
  c.restore()
  c.restore()
}

function drawKawaiiMoon(c: Ink, p: Pose, dance: Readonly<DanceFrame>, time: number, alpha: number) {
  const s = p.scale, R = 101
  if (s * R < 2.2 || s > 6 || alpha <= 0.01) return
  const g = dance.active ? dance.gain : 0
  const nod = dance.active ? (dance.sway * (0.05 + 0.15 * g) + dance.kick * dance.parity * (0.02 + 0.07 * g)) : 0
  const sx = 1 + (dance.active ? dance.kick * (0.025 + 0.085 * g) : 0)
  const sy = 1 - (dance.active ? dance.kick * (0.02 + 0.06 * g) : 0)

  c.save()
  c.globalAlpha *= alpha
  c.translate(p.x, p.y)
  c.rotate(nod)
  c.scale(s * sx, s * sy)

  // Soft dreamy halo
  const halo = c.createRadialGradient(0, 0, R * 0.8, 0, 0, R * 1.24)
  halo.addColorStop(0, "rgba(255,236,196,0.28)")
  halo.addColorStop(1, "rgba(255,196,213,0)")
  c.fillStyle = halo
  disc(c, 0, 0, R * 1.24)

  // Plump warm butter-cream to pearl-lavender sphere
  const grad = c.createRadialGradient(-30, -34, 10, 0, 0, R)
  grad.addColorStop(0, "#fffbf0")
  grad.addColorStop(0.55, "#fce7e8")
  grad.addColorStop(0.86, "#e4c2df")
  grad.addColorStop(1, "#be94c4")
  c.fillStyle = grad
  disc(c, 0, 0, R)

  // Craters at exact Herschel, Arthur, Merlin coordinates so leader lines stay accurate
  if (s > 0.25) {
    c.save()
    c.beginPath(); c.arc(0, 0, R, 0, tau); c.clip()
    const drawCrater = (cx: number, cy: number, cr: number, strong: boolean) => {
      const lx = cx - 200, ly = cy - 122
      c.fillStyle = strong ? "rgba(182,138,188,0.52)" : "rgba(196,158,200,0.34)"
      disc(c, lx, ly, cr)
      c.strokeStyle = strong ? "rgba(148,104,160,0.46)" : "rgba(156,118,166,0.24)"
      c.lineWidth = strong ? Math.max(1.4, cr * 0.1) : 1
      c.beginPath(); c.arc(lx, ly, cr * 0.88, Math.PI * 0.9, Math.PI * 1.78); c.stroke()
      c.strokeStyle = strong ? "rgba(255,250,242,0.72)" : "rgba(255,250,242,0.4)"
      c.beginPath(); c.arc(lx, ly, cr * 0.92, Math.PI * 0.05, Math.PI * 0.78); c.stroke()
    }
    for (const sp of softPits) drawCrater(sp.x, sp.y, sp.r, false)
    for (const cr of craters) drawCrater(cr.x, cr.y, cr.r, true)
    // Glossy cream crescent highlight
    c.strokeStyle = "rgba(255,255,255,0.78)"
    c.lineWidth = 8.5
    c.lineCap = "round"
    c.beginPath(); c.arc(0, 0, R * 0.85, Math.PI * 1.08, Math.PI * 1.44); c.stroke()
    c.restore()
  }

  // Soft cocoa-plum sticker outline
  c.strokeStyle = KAWAII.cocoa
  c.lineWidth = Math.max(2, 3.8 / Math.max(0.2, s))
  c.beginPath(); c.arc(0, 0, R, 0, tau); c.stroke()

  // Sleepy face (wakes into happy/joy on bigger beats!)
  if (s > 0.09) {
    const faceX = s > 0.35 ? 16 : 0
    const faceY = s > 0.35 ? 10 : 2
    const faceS = s > 0.35 ? 48 : 66
    const mood = !dance.active ? "sleepy"
      : dance.intensity > 0.65 && dance.kick > 0.25 ? "joy"
      : dance.intensity > 0.42 ? (dance.parity > 0 ? "happy" : "wink")
      : dance.kick > 0.55 ? "sweet"
      : "sleepy"
    kawaiiFace(c, faceX, faceY, faceS, mood, KAWAII.cocoa, KAWAII.pinkHot, 0.66)
  }

  // Sleepy zzz / dancing sparkles & hearts floating beside the Moon
  if (s > 0.45) {
    if (!dance.active || dance.intensity < 0.38) {
      c.save()
      c.font = '700 13px "HemoFredoka", "HemoMPlus", ui-rounded, sans-serif'
      c.fillStyle = KAWAII.gold
      c.strokeStyle = KAWAII.cocoa
      c.lineWidth = 3
      const drift = Math.sin(time * 1.4) * 3
      for (const [zx, zy, sc, a] of [[78, -68 + drift, 0.9, 0.85], [96, -86 - drift * 0.7, 0.68, 0.62]] as const) {
        c.save(); c.globalAlpha = a; c.translate(zx, zy); c.scale(sc, sc)
        c.strokeText("z", 0, 0); c.fillText("z", 0, 0)
        c.restore()
      }
      c.restore()
    }
    const sp = 1 + (dance.active ? dance.kick * 0.5 * g : 0.16 * Math.sin(time * 2.5))
    kawaiiSparkle(c, -86, -68, 8 * sp, KAWAII.gold)
    kawaiiSparkle(c, 92, 62, 7.5 * sp, KAWAII.pinkSoft)
    if (dance.active && dance.intensity > 0.3) {
      kawaiiHeart(c, 94, -56 - dance.bounce * 14 * g, 7.5 * (0.65 + 0.45 * g), KAWAII.pink, KAWAII.cocoa, 0.2)
      kawaiiHeart(c, -94, 52 - dance.bounce * 11 * g, 6.2 * (0.65 + 0.45 * g), KAWAII.sky, KAWAII.cocoa, -0.22)
    }
  }
  c.restore()
}

export function drawKawaiiCosmos(
  c: Ink,
  view: [Pose, Pose, Pose, Pose],
  map: AtlasMap,
  stars: Star[],
  selected: number,
  count: number,
  rings: number,
  visibleInner: boolean,
  dance: Readonly<DanceFrame>,
  time: number,
) {
  const [moon, planet, disk, chart] = view
  const g = dance.active ? dance.gain : 0

  // Soft pastel starfield across the 540x384 (-70..470, -70..314) plate
  for (const st of kSkyStars) {
    const edge = unit(Math.min(st.x + 68, 468 - st.x, st.y + 68, 312 - st.y) / 28)
    const tw = 0.45 + 0.55 * Math.sin(time * st.speed + st.phase) + (dance.active ? dance.hat * 0.45 * g : 0)
    c.globalAlpha = unit(tw * 0.85 * edge)
    const rr = st.r * (1 + (dance.active ? dance.kick * 0.3 * g : 0))
    if (st.sparkle) kawaiiSparkle(c, st.x, st.y, rr * 1.9, st.color)
    else { c.fillStyle = st.color; disc(c, st.x, st.y, rr) }
  }
  c.globalAlpha = 1

  const chartAlpha = unit(1 - (chart.scale - 1.25) / 1.35)
  if (chart.scale < 2.7) drawKawaiiGlobe(c, chart, map, disk.scale, dance, time, chartAlpha)
  if (visibleInner) {
    const diskAlpha = unit((disk.scale - 0.04) * 8) * unit(1 - (disk.scale - 2.2) / 2.6)
    drawKawaiiGalaxy(c, disk, stars, selected, planet.scale, dance, time, diskAlpha)
    const satAlpha = unit((planet.scale - 0.025) * 10) * unit(1 - (planet.scale - 2.0) / 2.6)
    drawKawaiiSaturn(c, planet, count, rings, dance, time, satAlpha)
    const moonAlpha = unit((moon.scale - 0.04) * 12)
    drawKawaiiMoon(c, moon, dance, time, moonAlpha)
  }
  c.globalAlpha = 1
}
