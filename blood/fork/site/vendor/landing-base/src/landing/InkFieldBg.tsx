/**
 * The hero's ink water (blood-lang.org's ink.js, scoped to the hero and without its word).
 *
 * A whisper of dark wine murk suspended in the sheet's own #0a0a0a ground: a few tall plumes and
 * silt that bloom in over fourteen seconds, then sink and drift slowly, lit only by the hero drop. The pointer drags the fluid it touches and a press pushes it
 * outward (a press on the drop pushes from the drop, harder, and sends one ring of wine out through the water), on ink.js's `FEEL.blood` viscous field: momentum diffuses and dies without overshoot,
 * and displaced ink creeps home. The field is a 48×48 grid stepped by Blood's
 * `blood_ink_field_step` when blood_motion.wasm exports it, and by the same math in JS until then.
 *
 * Where there is no ink the canvas paints exactly the page's ground, and its mask lets it thin
 * out before the hero ends, so there is no seam anywhere. Without WebGL2 nothing renders; under
 * prefers-reduced-motion one calm still frame is drawn and no frame loop runs; offscreen or in a
 * hidden tab it stops.
 */
import { useEffect, useRef } from "react"
import { BloodInkField, loadBloodMotion, type BloodMotion } from "./bloodMotion"
import { playSfx } from "./bloodSfx"
import { getSheetKineticEnergy } from "./sheet"

/** ink.js `FEEL.blood`. gain: fluid speed per unit hand speed; couple: 1/s to take the hand's speed;
 * radius/reach: U; visc, drag, relax: 1/s; kick: a press's peak outward speed (U/s); press: s. */
const FEEL = { gain: 0.08, couple: 9, radius: 0.1, visc: 9, drag: 2.2, relax: 0.5, kick: 0.16, reach: 0.18, press: 0.5 }
const GRID = 48
const FIELD_FLOATS = GRID * GRID * 4 // per cell: vx, vy (U/s), dx, dy (U), row-major from the top
const PRESS_SLOTS = 4
const PULSE_SLOTS = 6
const PULSE_SECONDS = 2.5
// ink.js's pace: a short wait, then the ink blooms out of the ground over fourteen seconds.
const EMERGE_DELAY = 0.4
const EMERGE_SECONDS = 14
const PIXEL_BUDGET = 1.1e6
/** Outward fluid impulse strength for clicks on the drop vs anywhere else in the hero. */
const DROP_KICK = 2.4
const HERO_KICK = 1.55

type PulseListener = (clientX: number, clientY: number, strength: number) => void
const pulseListeners = new Set<PulseListener>()

/** Inject a real viscous crimson-wine fluid bloom into the hero's InkFieldBg at viewport coords. */
export function pulseInkField(clientX: number, clientY: number, strength = 1.35): void {
  for (const fn of pulseListeners) fn(clientX, clientY, strength)
}



interface FieldStepper {
  state: Float32Array
  presses: Float32Array
  step(dt: number, view: [number, number], seg: number[], hand: number[], pressCount: number): void
  engine: "blood" | "js"
  dispose(): void
}

function jsField(): FieldStepper {
  const state = new Float32Array(FIELD_FLOATS)
  const prev = new Float32Array(FIELD_FLOATS)
  const presses = new Float32Array(PRESS_SLOTS * 4)
  const s4 = [0, 0, 0, 0]
  const acc = [0, 0, 0, 0]
  // Bilinear sample of prev at a fractional cell position, clamped to the edge.
  const sample = (x: number, y: number, out: number[]) => {
    x = Math.min(Math.max(x, 0), GRID - 1)
    y = Math.min(Math.max(y, 0), GRID - 1)
    const x0 = Math.floor(x), y0 = Math.floor(y)
    const x1 = Math.min(x0 + 1, GRID - 1), y1 = Math.min(y0 + 1, GRID - 1)
    const fx = x - x0, fy = y - y0
    const a = (y0 * GRID + x0) * 4, b = (y0 * GRID + x1) * 4, c = (y1 * GRID + x0) * 4, d = (y1 * GRID + x1) * 4
    for (let k = 0; k < 4; k++) {
      const top = prev[a + k]! + (prev[b + k]! - prev[a + k]!) * fx
      const bot = prev[c + k]! + (prev[d + k]! - prev[c + k]!) * fx
      out[k] = top + (bot - top) * fy
    }
  }
  return {
    state, presses, engine: "js",
    step(dt, [vw, vh], seg, hand, pressCount) {
      prev.set(state)
      const U = Math.min(vw, vh), cw = vw / GRID, ch = vh / GRID
      const visc = 1 - Math.exp(-dt * FEEL.visc), drag = Math.exp(-dt * FEEL.drag), relax = Math.exp(-dt * FEEL.relax)
      const abx = seg[2]! - seg[0]!, aby = seg[3]! - seg[1]!, ab2 = Math.max(abx * abx + aby * aby, 1e-4)
      for (let j = 0; j < GRID; j++) {
        for (let i = 0; i < GRID; i++) {
          const o = (j * GRID + i) * 4
          const px = (i + 0.5) * cw, py = (j + 0.5) * ch
          // Ride the flow back one step, then blur toward the neighbours.
          const bx = i - (prev[o]! * U / cw) * dt, by = j - (prev[o + 1]! * U / ch) * dt
          sample(bx, by, s4)
          acc[0] = acc[1] = acc[2] = acc[3] = 0
          for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
            sample(bx + dx, by + dy, acc4)
            for (let k = 0; k < 4; k++) acc[k]! += acc4[k]! * 0.25
          }
          let vx = (s4[0]! + (acc[0]! - s4[0]!) * visc) * drag
          let vy = (s4[1]! + (acc[1]! - s4[1]!) * visc) * drag
          let ddx = s4[2]! + (acc[2]! - s4[2]!) * visc * 0.5
          let ddy = s4[3]! + (acc[3]! - s4[3]!) * visc * 0.5
          // The hand drags what it touches toward its own speed, along the path it swept.
          if (hand[3]! > 0) {
            const apx = px - seg[0]!, apy = py - seg[1]!
            const tt = Math.min(Math.max((apx * abx + apy * aby) / ab2, 0), 1)
            const cx = (apx - abx * tt) / U, cy = (apy - aby * tt) / U
            const w = Math.exp(-(cx * cx + cy * cy) / (hand[2]! * hand[2]!)) * hand[3]!
            vx += (hand[0]! - vx) * w
            vy += (hand[1]! - vy) * w
          }
          // A press pushes outward, strongest a little way out from where it lands.
          for (let p = 0; p < pressCount; p++) {
            const q = p * 4
            const rx = (px - presses[q]!) / U, ry = (py - presses[q + 1]!) / U
            const r = Math.hypot(rx, ry), x = r / presses[q + 2]!
            const g = (x * Math.exp(-x * x) * 2.33 * presses[q + 3]!) / Math.max(r, 1e-4)
            vx += rx * g
            vy += ry * g
          }
          state[o] = vx
          state[o + 1] = vy
          state[o + 2] = (ddx + vx * dt) * relax
          state[o + 3] = (ddy + vy * dt) * relax
        }
      }
    },
    dispose() {},
  }
}
const acc4 = [0, 0, 0, 0]

function bloodField(motion: BloodMotion): FieldStepper {
  const ink = new BloodInkField(motion, GRID)
  const presses = new Float32Array(PRESS_SLOTS * 4)
  return {
    get state() { return ink.state32 },
    presses,
    engine: "blood",
    step(dt, [vw, vh], seg, hand, pressCount) {
      const px = hand[3]! > 0.001 ? seg[2]! / Math.max(vw, 1) : -1
      const py = hand[3]! > 0.001 ? seg[3]! / Math.max(vh, 1) : -1
      const pvx = hand[0]! / FEEL.gain
      const pvy = hand[1]! / FEEL.gain
      let kx = -1, ky = -1, ks = 0
      if (pressCount > 0) {
        const last = (pressCount - 1) * 4
        kx = presses[last]! / Math.max(vw, 1)
        ky = presses[last + 1]! / Math.max(vh, 1)
        ks = dt > 1e-5 ? presses[last + 3]! / (dt * FEEL.kick) : 0
      }
      ink.step(dt, px, py, pvx, pvy, kx, ky, ks)
    },
    dispose() { ink.dispose() },
  }
}

const VERTEX = `#version 300 es
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2. - 1., 0., 1.);
}`

const FRAGMENT = `#version 300 es
precision highp float;
uniform vec2 uRes;      // canvas px
uniform float uScale;   // canvas px per CSS px
uniform float uTime, uEmerge, uStir;
uniform vec4 uPulses[6]; // xy = CSS px origin, z = age in seconds (< 0 inactive), w = strength
uniform vec2 uDrop;      // CSS px, where the hero drop sits
uniform sampler2D uNoise, uField;
out vec4 o;

const vec3 BG = vec3(10. / 255.);            // the sheet's ground, #0a0a0a
const vec3 WINE = vec3(28., 7., 11.) / 255.; // ink.js's wine: barely there until the eye adjusts
const float UNIT = 900.;                     // CSS px per noise unit: ink.js's scale on a desktop screen
const float PULSE = 2.5;                     // seconds each click pulse takes to roll through the ink clouds

float fbm(vec2 p) {
  return texture(uNoise, p).r * .5
    + texture(uNoise, p * 2.07 + vec2(.31, .67)).g * .3
    + texture(uNoise, p * 4.13 + vec2(.83, .19)).b * .2;
}

void main() {
  vec2 view = uRes / uScale;
  vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y) / uScale;
  float U = min(view.x, view.y);
  float t = uTime;

  // The viscous field: zw is how far the ink here has been carried (U), xy how fast it moves.
  vec4 f = texture(uField, p / view);
  vec2 D = f.zw * U / (1. + length(f.zw) / .11);
  float crest = clamp(length(f.xy) / .28, 0., 1.) * .34;
  vec2 s = p / UNIT;
  // Printed: the murk's edges wobble a pixel or two, fixed to the page like #bs-ink on the type.
  vec2 wob = (vec2(texture(uNoise, s * 2.4).r, texture(uNoise, s * 2.4 + .5).g) - .5) * 3.8;

  // Stacking click & copy pulses anywhere in the hero: each wave physically warps/swirls the ink
  // plumes outward AND opens a lush organic fbm-fringed wine bloom right where the ink lands.
  vec2 pulseDisp = vec2(0.);
  float rawSwell = 0.;
  float dropBloom = 0.;
  for (int i = 0; i < 6; i++) {
    float age = uPulses[i].z;
    if (age < 0. || age >= PULSE) continue;
    float k = age / PULSE;
    vec2 dp = p - uPulses[i].xy;
    float dist = length(dp);
    vec2 dir = dp / max(dist, 1.0);
    float reach = (.015 + .66 * (1. - pow(1. - k, 2.0))) * UNIT;
    float band = (.09 + .18 * k) * UNIT;
    float warpN = (fbm(s * .85 + vec2(float(i) * .19, t * .018)) - .5) * 92.;
    float off = (dist + warpN - reach) / band;
    float w = exp(-off * off) * pow(1. - k, 1.35) * smoothstep(0., .08, k) * uPulses[i].w;
    vec2 tang = vec2(-dir.y, dir.x);
    pulseDisp += (dir * 54.0 + tang * (warpN * 0.24)) * w;
    rawSwell += w;
    // Localized organic ink-in-water drop right at the origin (strongest for COPIED strikes, w > 1).
    float bloomStr = max(0., uPulses[i].w - 0.95);
    if (bloomStr > 0.) {
      float rad = 36. + 175. * (1. - pow(1. - k, 2.4));
      float fringe = (fbm(s * 2.1 + vec2(float(i) * .37, -t * .025)) - .5) * 68.;
      float core = exp(-pow(max(0., dist + fringe) / rad, 2.0));
      dropBloom += core * smoothstep(0., .05, k) * pow(1. - k, 1.45) * bloomStr;
    }
  }
  // Soft saturation so rapid stacked clicks build luminous depth cleanly without clipping.
  float swell = 1. - exp(-rawSwell * 1.15);
  float bloom = 1. - exp(-dropBloom * 1.9);

  vec2 sq = (p - D - pulseDisp + wob) / UNIT;

  // Each region arrives on its own time (ink.js), then everything drifts on one slow flow.
  float a = clamp((texture(uNoise, s * .3 + vec2(.17, .53)).a * .75 + texture(uNoise, s * .7 + vec2(.6, .2)).r * .25 - .25) / .5, 0., 1.);
  float lc = smoothstep(a * .6, a * .6 + .4, uEmerge);
  vec2 flow = vec2(fbm(sq * .45 + vec2(t * .011, 0.)), fbm(sq * .45 + vec2(.5, .9) - vec2(0., t * .009))) - .5;

  // A few tall, soft plumes, the way ink sinks through still water, and silt in the water
  // between them. Large slow forms with swirled shores, never marbling.
  vec2 sp = sq * vec2(.3, .16);
  float m = texture(uNoise, sp + flow * .16 + vec2(t * .0009, -t * .0013)).r * .66
    + texture(uNoise, sp * 2.07 + flow * .22 + vec2(.31, .67 - t * .0021)).g * .26
    + texture(uNoise, sp * 4.13 + flow * .2 + vec2(.83, .19)).b * .08;
  // The drop is where the ink comes from: the water under and beside it is the most stained.
  vec2 sd = (p - uDrop - vec2(150., 190.)) / vec2(520., 430.);
  m += .17 * exp(-dot(sd, sd));
  float pool = smoothstep(.45, .75, m);
  float body = .8 + .2 * fbm(sq * 1.1 + flow * .4 + vec2(0., t * .004));
  float silt = .035 + .085 * smoothstep(.35, .8, fbm(sq * .35 + flow * .6 + vec2(-t * .003, t * .002)));
  float dens = (pool * body + silt) * pow(lc, .7);

  // The drop is the only light in the room; stirring the water or pulsing it lifts the clouds.
  vec2 rd = p - uDrop;
  float near = exp(-dot(rd, rd) / (.11 * UNIT * UNIT));
  float stir = clamp(length(D + pulseDisp * .5) / (.025 * U), 0., 1.);

  dens *= .62 + .58 * near + .34 * stir + crest * .5 + .2 * uStir * near + .68 * swell;
  dens = clamp(dens + crest * .05 + bloom * .58, 0., 1.);
  vec3 col = mix(BG, WINE, dens);
  // Subtle crimson warmth inside the fluid plumes and the organic COPIED ink bloom.
  col += vec3(28., 4., 8.) / 255. * swell * smoothstep(.05, .48, dens);
  col += vec3(72., 10., 20.) / 255. * bloom * (.35 + .65 * smoothstep(.08, .62, dens));

  float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))));
  col += (ign - .5) / 255. * smoothstep(0., .04, dens);
  o = vec4(col, 1.);
}`

// ink.js's seeded tileable value noise: four channels, every visit identical.
function noise(size: number, cells: number): Uint8Array {
  const out = new Uint8Array(size * size * 4)
  let seed = 0x9e3779b9
  const random = () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const ease = (t: number) => t * t * t * (t * (t * 6 - 15) + 10)
  for (let c = 0; c < 4; c++) {
    const lattice = Array.from({ length: cells * cells }, random)
    const at = (x: number, y: number) => lattice[(y % cells) * cells + (x % cells)]!
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const gx = (x / size) * cells, gy = (y / size) * cells
        const ix = Math.floor(gx), iy = Math.floor(gy)
        const fx = ease(gx - ix), fy = ease(gy - iy)
        const top = at(ix, iy) + (at(ix + 1, iy) - at(ix, iy)) * fx
        const bottom = at(ix, iy + 1) + (at(ix + 1, iy + 1) - at(ix, iy + 1)) * fx
        out[(y * size + x) * 4 + c] = Math.round((top + (bottom - top) * fy) * 255)
      }
    }
  }
  return out
}

/** Render as the first child of the hero header; it bleeds to the viewport's width behind it. */
export function InkFieldBg() {
  const boxRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const box = boxRef.current, canvas = canvasRef.current
    if (!box || !canvas) return
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: "low-power" })
    if (!gl) return
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches

    const link = () => {
      const prog = gl.createProgram()!
      for (const [type, src] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]] as const) {
        const sh = gl.createShader(type)!
        gl.shaderSource(sh, src)
        gl.compileShader(sh)
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? "ink shader")
        gl.attachShader(prog, sh)
        gl.deleteShader(sh)
      }
      gl.linkProgram(prog)
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? "ink link")
      return prog
    }
    let prog: WebGLProgram
    try { prog = link() } catch { return }
    gl.useProgram(prog)
    const u = (n: string) => gl.getUniformLocation(prog, n)
    const loc = { res: u("uRes"), scale: u("uScale"), time: u("uTime"), emerge: u("uEmerge"), stir: u("uStir"), drop: u("uDrop"), pulses: u("uPulses[0]") }

    const tex = (unit: number) => {
      const t = gl.createTexture()
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_2D, t)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      return t
    }
    const noiseTex = tex(0)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 128, 128, 0, gl.RGBA, gl.UNSIGNED_BYTE, noise(128, 8))
    const fieldTex = tex(1)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    let field: FieldStepper = jsField()
    const uploadField = () => {
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, fieldTex)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, GRID, GRID, 0, gl.RGBA, gl.FLOAT, field.state)
    }
    uploadField()
    gl.uniform1i(u("uNoise"), 0)
    gl.uniform1i(u("uField"), 1)

    // Hand off immediately to Blood's wasm32 viscous ink field solver (0 unsafe, 0 allocs).
    let disposed = false
    if (!reduce) {
      void loadBloodMotion().then(m => {
        if (disposed || typeof m.wasm.blood_ink_field_step !== "function") return
        const next = bloodField(m)
        next.state.set(field.state)
        field = next
        box.dataset.engine = "blood"
      }).catch(() => { /* the JS field keeps running */ })
    }

    // Layout: the box spans the viewport's width from the page top to the hero's bottom edge.
    const hero = box.parentElement!
    let cssW = 1, cssH = 1, scale = 1, drop: [number, number] = [0, 0]
    const fit = () => {
      // Static CSS top bleed covers header/sheet padding from SSR byte 0 (zero CLS on mount).
      cssW = Math.max(1, box.clientWidth)
      cssH = Math.max(1, box.clientHeight)
      const dpr = Math.min(devicePixelRatio || 1, 2)
      scale = Math.min(dpr * 0.5, Math.sqrt(PIXEL_BUDGET / (cssW * cssH)))
      const cw = Math.round(cssW * scale), ch = Math.round(cssH * scale)
      if (canvas.width !== cw) canvas.width = cw
      if (canvas.height !== ch) canvas.height = ch
      measureDrop()
    }
    const measureDrop = () => {
      const icon = hero.querySelector(".bs-lockup-drop")
      const b = box.getBoundingClientRect()
      if (!icon) { drop = [cssW / 2, cssH * 0.3]; return }
      const r = icon.getBoundingClientRect()
      drop = [r.left - b.left + r.width / 2, r.top - b.top + r.height * 0.62]
    }

    let clock = 0
    // Ring buffer of 6 simultaneous click pulses so rapid clicks stack & overlap naturally.
    const pulseRing: { x: number; y: number; at: number; strength: number }[] = Array.from(
      { length: PULSE_SLOTS },
      () => ({ x: 0, y: 0, at: -99, strength: 0 }),
    )
    let pulseCursor = 0
    const pulseUniform = new Float32Array(PULSE_SLOTS * 4)

    const draw = () => {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.useProgram(prog)
      gl.uniform2f(loc.res, canvas.width, canvas.height)
      gl.uniform1f(loc.scale, scale)
      gl.uniform1f(loc.time, clock)
      const x = reduce ? 1 : Math.min(Math.max((clock - EMERGE_DELAY) / EMERGE_SECONDS, 0), 1)
      gl.uniform1f(loc.emerge, 1 - (1 - x) ** 2.4)
      gl.uniform1f(loc.stir, getSheetKineticEnergy())
      gl.uniform2f(loc.drop, drop[0], drop[1])
      for (let i = 0; i < PULSE_SLOTS; i++) {
        const slot = pulseRing[i]!
        const age = slot.at < 0 ? -1 : clock - slot.at
        const active = age >= 0 && age < PULSE_SECONDS
        pulseUniform[i * 4] = slot.x
        pulseUniform[i * 4 + 1] = slot.y
        pulseUniform[i * 4 + 2] = active ? age : -1
        pulseUniform[i * 4 + 3] = active ? slot.strength : 0
      }
      gl.uniform4fv(loc.pulses, pulseUniform)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }

    fit()
    if (reduce) {
      clock = 40
      draw()
      canvas.dataset.shown = ""
      const ro = new ResizeObserver(() => { fit(); draw() })
      ro.observe(box)
      return () => { disposed = true; ro.disconnect() }
    }

    // The hand, in the box's CSS px, and ink.js's stir: touch exactly where the hand is, with
    // only its speed smoothed (60 ms) so one jumpy event can't kick the water.
    const pointer = { tx: 0, ty: 0, live: false, fresh: false, presence: 0 }
    const hand = { x: 0, y: 0, vx: 0, vy: 0 }
    const presses: { x: number; y: number; at: number; rate: number }[] = []
    const local = (e: PointerEvent): [number, number] => {
      const b = box.getBoundingClientRect()
      return [e.clientX - b.left, e.clientY - b.top]
    }
    const onMove = (e: PointerEvent) => {
      const [x, y] = local(e)
      if (!pointer.live) Object.assign(pointer, { live: true, fresh: true })
      pointer.tx = x
      pointer.ty = y
    }
    const emitPulse = (px: number, py: number, strength: number, kickScale: number) => {
      pulseRing[pulseCursor] = { x: px, y: py, at: clock, strength }
      pulseCursor = (pulseCursor + 1) % PULSE_SLOTS
      presses.push({ x: px, y: py, at: clock, rate: (FEEL.kick * kickScale * Math.PI) / (2 * FEEL.press) })
      if (presses.length > PRESS_SLOTS) presses.shift()
    }
    const onExternalPulse: PulseListener = (clientX, clientY, strength) => {
      const b = box.getBoundingClientRect()
      const px = clientX - b.left
      const py = clientY - b.top
      if (py < -40 || py > cssH + 80) return
      emitPulse(px, py, strength, DROP_KICK * Math.min(strength, 1.4))
    }
    pulseListeners.add(onExternalPulse)
    const onDown = (e: PointerEvent) => {
      const [x, y] = local(e)
      if (y < 0 || y > cssH) return
      // Copy clicks fire a centered high-craft fluid bloom from CopyHint right behind COPIED.
      if (e.target instanceof Element && e.target.closest(".bs-command")) return
      const onDrop = e.target instanceof Element && !!e.target.closest(".bs-lockup-drop")
      const [px, py] = onDrop ? drop : [x, y]
      emitPulse(px, py, onDrop ? 1.0 : 0.85, onDrop ? DROP_KICK : HERO_KICK)
      if (onDrop) playSfx("drop")
      Object.assign(pointer, { tx: x, ty: y, live: true, fresh: true })
    }
    const onLeave = () => { pointer.live = false }
    window.addEventListener("pointermove", onMove, { passive: true })
    window.addEventListener("pointerdown", onDown, { passive: true })
    document.documentElement.addEventListener("pointerleave", onLeave)

    const seg = [0, 0, 0, 0], handU = [0, 0, FEEL.radius, 0]
    const stir = (dt: number) => {
      pointer.presence += ((pointer.live ? 1 : 0) - pointer.presence) * (1 - Math.exp(-dt * 2.5))
      const U = Math.min(cssW, cssH)
      if (pointer.fresh) { Object.assign(hand, { x: pointer.tx, y: pointer.ty, vx: 0, vy: 0 }); pointer.fresh = false }
      const k = 1 - Math.exp(-dt / 0.06)
      hand.vx += ((pointer.tx - hand.x) / dt / U - hand.vx) * k
      hand.vy += ((pointer.ty - hand.y) / dt / U - hand.vy) * k
      const speed = Math.hypot(hand.vx, hand.vy), cap = Math.min(1, 3 / Math.max(speed, 1e-6))
      seg[0] = hand.x; seg[1] = hand.y; seg[2] = pointer.tx; seg[3] = pointer.ty
      hand.x = pointer.tx
      hand.y = pointer.ty
      handU[0] = hand.vx * cap * FEEL.gain
      handU[1] = hand.vy * cap * FEEL.gain
      handU[3] = pointer.presence * (1 - Math.exp(-dt * FEEL.couple))
      // Each press pushes on a half-sine for FEEL.press seconds.
      while (presses.length && clock - presses[0]!.at > FEEL.press) presses.shift()
      const buf = field.presses
      presses.forEach((p, i) => buf.set([p.x, p.y, FEEL.reach, p.rate * Math.sin((Math.PI * (clock - p.at)) / FEEL.press) * dt], i * 4))
      field.step(dt, [cssW, cssH], seg, handU, presses.length)
      uploadField()
    }

    let raf = 0, last = 0, visible = true
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      const dt = last ? Math.min(Math.max((now - last) / 1000, 0), 1 / 20) : 0
      last = now
      clock += dt
      if (dt > 0) stir(dt)
      if (clock < 2.5) measureDrop() // the drop's entrance may still be settling
      draw()
    }
    const run = () => {
      cancelAnimationFrame(raf)
      raf = 0
      last = 0
      if (visible && !document.hidden) raf = requestAnimationFrame(frame)
    }
    const io = new IntersectionObserver(e => { visible = e[0]?.isIntersecting ?? true; run() })
    io.observe(box)
    const ro = new ResizeObserver(() => { fit(); draw() })
    ro.observe(box)
    document.addEventListener("visibilitychange", run)
    draw()
    requestAnimationFrame(() => { canvas.dataset.shown = "" })
    run()

    return () => {
      disposed = true
      cancelAnimationFrame(raf)
      io.disconnect()
      ro.disconnect()
      document.removeEventListener("visibilitychange", run)
      pulseListeners.delete(onExternalPulse)
      window.removeEventListener("pointermove", onMove)
      window.removeEventListener("pointerdown", onDown)
      document.documentElement.removeEventListener("pointerleave", onLeave)
      field.dispose()
      gl.deleteTexture(noiseTex)
      gl.deleteTexture(fieldTex)
      gl.deleteProgram(prog)
    }
  }, [])

  return (
    <div ref={boxRef} className="ink-field" aria-hidden="true">
      <canvas ref={canvasRef} />
    </div>
  )
}