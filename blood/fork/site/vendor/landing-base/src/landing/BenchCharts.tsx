import { type CSSProperties, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { BloodRoll } from "./bloodDom"
import { BloodBarEngine, type SpringSpec, loadBloodMotion } from "./bloodMotion"
import { type ArrowKey, grooveBeat, grooveDetach, grooveKey, grooveMeters } from "./bloodGroove"
import { playSfx } from "./bloodSfx"
import { BloodMetricVal, BloodSlotRow, BloodTabSpot, BloodText, type MetricVal, setTravel, suggestTravel, useBloodPool, useTabStrip } from "./bloodUi"
import { SITE_MOTION } from "./rollModel"
import { glideTo, stopGlide } from "./glide"
import { useGrooveRack } from "./grooveRack"
import { OutArrow, addSheetKineticImpulse } from "./sheet"

export interface BarDatum {
  frac: number
  loss?: boolean
  rivalMark?: number
  muted?: boolean
}

export type NumVal = MetricVal

export interface RowSpec extends BarDatum {
  label: string
  gain: NumVal
  bloodVal: NumVal
  rivalVal: NumVal
}

export interface TabSpec {
  rivalTitle: string
  rivalCol: string
  /** The caption under the bars: one line of `FOOT_MAX` characters at most. The fine print goes in the page's limits. */
  footLeft: string
  detailLabel: string
  detailHref: string
  rows: RowSpec[]
  /** Column header over the blood values; defaults to the deck's `bloodName`. */
  bloodCol?: string
  /** Header over the rival end of the bar; defaults to "${rivalCol} (100%)". */
  rivalHead?: string
  /** Header over the row labels; defaults to "workload". */
  workloadCol?: string
  /** Header over the gains; defaults to "difference". */
  gainCol?: string
}

/** The longest a chart's caption may be, so it never reaches the link at its right. */
const FOOT_MAX = 45

const ROW_H = 46
const BAR_HALF_H = 6
const HOME_MAX_ROWS = 6
const STAGE_H = HOME_MAX_ROWS * ROW_H
const ROW_STAGGER = 0.018
const SHADER_MAX_ROWS = 44
/** The time constant of a shortening bar's wake: it has dried into the hatch about 330 ms after the bar stops. */
const WAKE_SECONDS = 0.11
/** The bars' critically damped k = 420 spring, as Blood writes it (omega = 2π / duration). */
export const BAR_SPRING: SpringSpec = { duration: (2 * Math.PI) / Math.sqrt(420), bounce: 0 }

const VS = `#version 300 es
in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }
`

// The caustic-void bars: light moving through the drop's crimson, printed with an interleaved-
// gradient dither one CSS px to the cell, over the sheet's own ground. The tip of a bar is laid
// solid and brightens while it moves, warmer still while it is laying fresh ink. A bar that
// shortens leaves a wake: the ink it has just left is still drying, densest at the tip, and thins
// through the same dither back into the hatch. What the rival still has left to run is that
// framed hatch. While the arrow-key groove plays (bloodGroove.ts), `beat` is its kick: the ink
// takes a little more light on every beat and lets it go.
const FS = `#version 300 es
precision highp float;
out vec4 color;
uniform vec2 resolution;
uniform float time, cell, dpr, rowH, halfH, beat, barCy;
uniform float uKawaii;
uniform int maxSlots;
uniform float fracs[${SHADER_MAX_ROWS}];
uniform float alphas[${SHADER_MAX_ROWS}];
uniform float lossMix[${SHADER_MAX_ROWS}];
uniform float mutedMix[${SHADER_MAX_ROWS}];
uniform float rivalMarks[${SHADER_MAX_ROWS}];
uniform float energies[${SHADER_MAX_ROWS}];
uniform float wakes[${SHADER_MAX_ROWS}];   // the fraction a shortening bar's ink still reaches
uniform float flows[${SHADER_MAX_ROWS}];   // -1..1: how fast the tip is moving, positive while it grows

const vec3 BG = vec3(10.0 / 255.0);                 // the sheet's ground, #0a0a0a
const vec3 RED = vec3(220.0, 31.0, 58.0) / 255.0;   // the drop's printed crimson, #dc1f3a
const vec3 WET = vec3(244.0, 104.0, 118.0) / 255.0; // the same ink catching light at a moving tip
const vec3 HATCH = vec3(0.135);
const vec3 FRAME = vec3(0.165);

float hash(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float noise(vec2 p){
  vec2 i=floor(p), f=fract(p), u=f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), u.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), u.x), u.y);
}
float fbm(vec2 p){
  float v=0.0, a=0.5;
  mat2 r=mat2(0.8, 0.6, -0.6, 0.8);
  for(int i=0;i<4;i++){ v+=a*noise(p); p=r*p*2.03+11.7; a*=0.5; }
  return v;
}
float ign(vec2 px){ return fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y)); }

float causticAt(vec2 css, float seed, float t) {
  vec2 p = vec2(css.x / 30.0, css.y / 14.0) + vec2(seed * 3.1, seed * 1.7);
  float w1 = sin(p.x * 2.1 - t * 1.1 + fbm(p + vec2(-t * 0.35, 0.0)) * 3.6);
  float w2 = sin(p.y * 2.8 + t * 0.85 + fbm(p * 1.2 + vec2(0.0, t * 0.25)) * 3.0);
  return pow(clamp(0.5 + 0.5 * (w1 * w2), 0.0, 1.0), 1.3);
}

void printInk() {
  vec2 px = gl_FragCoord.xy;
  float safeDpr = max(dpr, 0.05);
  float totalH = float(maxSlots) * rowH;
  float W = resolution.x / safeDpr;
  vec2 uv = vec2(px.x / max(resolution.x, 1.0), (resolution.y - px.y) / max(resolution.y, 1.0));
  vec2 css = vec2(uv.x * W, uv.y * totalH);

  int idx = int(floor(css.y / rowH));
  if (idx < 0 || idx >= maxSlots || idx >= ${SHADER_MAX_ROWS}) { color = vec4(BG, 1.0); return; }

  float alpha = alphas[idx];
  if (alpha < 0.01) { color = vec4(BG, 1.0); return; }

  float ly = css.y - (float(idx) * rowH + barCy);
  if (abs(ly) > halfH) { color = vec4(BG, 1.0); return; }

  float rightEdge = W - 1.0;
  if (css.x > rightEdge) { color = vec4(BG, 1.0); return; }

  float f = clamp(fracs[idx], 0.006, 1.0);
  float barEnd = max(3.0, f * rightEdge);
  float wakeEnd = max(barEnd, clamp(wakes[idx], 0.0, 1.0) * rightEdge);
  float ux = clamp(css.x / max(barEnd, 1.0), 0.0, 1.0);
  float thresh = ign(floor(px / cell));
  float t = time * 0.8;

  vec3 winCol = BG;
  if (css.x <= barEnd) {
    float e = clamp(energies[idx], 0.0, 1.0);
    float grow = e * clamp(flows[idx], 0.0, 1.0);
    float c = causticAt(vec2(css.x, ly), float(idx) + 5.0, t + e * 1.4);
    float tip = smoothstep(0.68, 1.0, ux) * (0.28 + e * 0.42 + grow * 0.22);
    float lit = clamp((0.44 + 0.60 * c + tip + e * 0.36 + beat * 0.24) * alpha, 0.0, 1.0);
    vec3 ink = mix(RED, WET, clamp(smoothstep(0.55, 1.0, ux) * clamp(e * 0.65 + grow * 0.3, 0.0, 1.0) + beat * 0.26, 0.0, 1.0));
    winCol = mix(BG, ink, step(thresh, lit));
  } else {
    float diag = mod(css.x + ly, 6.0);
    if (diag < 1.1) winCol = HATCH;
    if (abs(abs(ly) - (halfH - 0.4)) < 0.55 || css.x >= rightEdge - 0.8) winCol = FRAME;
    winCol = mix(BG, winCol, alpha);
    // The wake, printed over the hatch in the bar's own ink.
    float wakeLen = wakeEnd - barEnd;
    if (css.x <= wakeEnd && wakeLen > 0.5) {
      float dried = (css.x - barEnd) / wakeLen;
      float wet = pow(1.0 - dried, 1.5) * smoothstep(0.0, 26.0, wakeLen);
      float c = causticAt(vec2(css.x, ly), float(idx) + 5.0, t);
      if (wet * (0.36 + 0.62 * c) * alpha > thresh) winCol = RED;
    }
  }

  float diagL = mod(css.x + ly, 5.5);
  vec3 lossCol = diagL < 1.7 ? vec3(0.28) : vec3(0.09);
  if (abs(css.x - rightEdge * rivalMarks[idx]) < 0.9) lossCol = vec3(0.62);
  lossCol = mix(BG, lossCol, alpha);

  vec3 mutedCol = mix(BG, css.x <= barEnd ? vec3(0.215) : BG, alpha);

  vec3 col = mix(winCol, lossCol, lossMix[idx]);
  col = mix(col, mutedCol, mutedMix[idx]);

  color = vec4(col, 1.0);
}

// All distances below are CSS pixels, including the bevels. Fade the two finished
// materials, so neither the old hatch nor the dither leaks into the candy.
const vec3 BERRY = vec3(27., 18., 24.) / 255.;
const vec3 CREAM = vec3(1., .957, .837);
const vec3 ROSE = vec3(1., .72, .78);

float capsule(vec2 p, float width, float radius) {
  float r = min(width * .5, radius);
  return length(vec2(p.x - clamp(p.x, r, width - r), p.y)) - r;
}

// True plump Inigo Quilez heart SDF (soft curved cheeks & round lobes, crisp cleft!)
float heart(vec2 p) {
  p.x = abs(p.x);
  p.y += .38;
  if (p.y + p.x > 1.0) return sqrt(dot(p - vec2(.25, .75), p - vec2(.25, .75))) - sqrt(2.0) / 4.0;
  return sqrt(min(dot(p - vec2(0., 1.), p - vec2(0., 1.)), dot(p - .5 * max(p.x + p.y, 0.), p - .5 * max(p.x + p.y, 0.)))) * sign(p.x - p.y);
}

// High-craft anime diffraction 4-point sparkle: razor-sharp needle rays + warm glowing diamond core!
vec2 animeSparkle(vec2 p, float size, float aa) {
  vec2 q = abs(p);
  float s = max(size, .5);
  // Crisp concave star rays (horizontal & vertical needles pinching tightly toward center)
  float rayH = exp(-q.x * (2.6 / s)) * smoothstep(s * .28 + aa, 0., q.y);
  float rayV = exp(-q.y * (2.6 / s)) * smoothstep(s * .28 + aa, 0., q.x);
  float core = 1. - smoothstep(0., s * .24 + aa, length(q));
  float starShape = clamp(max(max(rayH, rayV) * .95, core * 1.15), 0., 1.);
  float halo = exp(-length(q) * (2.2 / s)) * .42;
  return vec2(starShape, halo);
}

vec4 jelly(vec2 p, float width, int i) {
  float r = halfH + 3.2;
  if (abs(p.y) > r + 5. || alphas[i] < .01) return vec4(0.);
  float aa = .66 / dpr;
  float end = max(3., clamp(fracs[i], .006, 1.) * width);
  float track = capsule(p, width, r + .65);
  float trackMask = 1. - smoothstep(-aa, aa, track);
  float d = capsule(p, end, r);
  float activeInk = (1. - lossMix[i]) * (1. - mutedMix[i]);
  float glowMask = activeInk * (1. - smoothstep(-1., 3.4, d));
  // Premultiplied transparent frosted-rose track + subtle active bar halo (zero rectangle seam!)
  float baseA = clamp(trackMask * .14 + glowMask * .24, 0., 1.);
  vec3 baseRgb = vec3(1., .74, .84) * (trackMask * .14) + vec3(.98, .32, .52) * (glowMask * .24);
  if (d < aa) {
    float y = p.y / r;
    float t = time * 1.9 + float(i) * 2.37;
    float stripe = .5 + .5 * sin(p.x * .025 - t * .53);
    vec3 ink = mix(vec3(232.,79.,122.), vec3(255.,143.,171.),
                   clamp(.48 - y * .54 + stripe * .21, 0., 1.)) / 255.;
    // Dark lip below, refracted pink at the rim and a softbox following the top curve.
    ink -= vec3(.11,.10,.075) * smoothstep(.22,.91,y);
    ink = mix(ink, ROSE, .52 * smoothstep(-2.5,-.8,d));
    ink = mix(ink, vec3(.75,.21,.36), .65 * smoothstep(-1.1,0.,d));
    float shine = 1. - smoothstep(.35,1.7,abs(d + 3.5));
    float cap = min(49., end * .43);
    float band = 1. - smoothstep(cap - 2.,cap + 1.,p.x);
    ink = mix(ink, vec3(1.,.93,.9), shine * smoothstep(.15,.5,-y) * (.14 + .10*stripe + .54*band));
    ink += vec3(.035,.08,.06) * (1. - smoothstep(.0,.19,abs(y - .5)));
    if (end > 34.) {
      vec2 bead = vec2(p.x - cap - 5., p.y + r - 3.5);
      ink = mix(ink, CREAM, .7 * (1. - smoothstep(1.,1.7,length(bead*vec2(.57,1.)))));
    }

    // Sweeping diagonal candy-prism sheen wave across the glossy jelly!
    float sweepPos = mod(t * 42. + float(i) * 53., width + 180.) - 90.;
    float diag = (p.x - sweepPos) + p.y * 1.8;
    float sheenWave = exp(-diag * diag / 340.) * .24 * smoothstep(.45, -.65, y);
    ink += vec3(1., .92, .96) * sheenWave;

    // High-craft anime diffraction sparkles (golden halo + crisp white-gold core + micro glitter!)
    float tw = .5 + .5 * sin(t * 1.55);
    vec2 spA = animeSparkle(p - vec2(14. + sin(t * .9) * 1.2, -.8), 4.2 + 2.4 * tw, aa) * smoothstep(28., 44., end);
    vec2 spB = animeSparkle(p - vec2(end - 26. + cos(t * .85) * 1.4, -1.1), 5.6 - 2.0 * tw, aa) * smoothstep(42., 58., end);
    float cellId = floor(p.x / 68.);
    float seed = hash(vec2(cellId + 1., float(i) + 1.));
    vec2 center = vec2(cellId * 68. + 34. + 14. * sin(t * .55 + seed * 6.28), (seed - .5) * 6.5 + 1.6 * cos(t * 1.1 + seed * 9.));
    float flare = pow(.5 + .5 * sin(t * 1.8 + seed * 21.), 1.5);
    vec2 spC = animeSparkle(p - center, 2.2 + 4.4 * flare, aa) * (.35 + .65 * flare)
               * smoothstep(14., 28., center.x) * smoothstep(26., 42., end - center.x);
    float starCore = clamp(spA.x + spB.x + spC.x, 0., 1.);
    float starHalo = clamp(spA.y + spB.y + spC.y, 0., 1.);
    // Delicate twinkling bokeh sugar-glitter specks inside the jelly
    float gCell = floor(p.x / 22.);
    float gSeed = hash(vec2(gCell * 3.7, float(i) * 7.1 + 2.));
    vec2 gPos = vec2(gCell * 22. + 6. + gSeed * 10., (fract(gSeed * 19.3) - .5) * (r * 1.15));
    float gTw = pow(.5 + .5 * sin(t * 2.6 + gSeed * 31.), 3.0);
    float glitter = (1. - smoothstep(.35, 1.35 + aa, length(p - gPos))) * gTw * .72 * smoothstep(22., 34., end - gPos.x);
    ink += vec3(1., .88, .66) * starHalo * .75;
    ink = mix(ink, vec3(1., .985, .93), clamp(starCore + glitter, 0., 1.));

    // Plump glossy enamel heart gem nestled inside the right bar tip (with soft shadow, gradient & specular dot!)
    if (end > 16.) {
      float hs = r * .76;
      vec2 h = vec2(p.x - (end - r - 1.5), -p.y + .35);
      float edge = heart(h / hs) * hs;
      float show = smoothstep(16., 26., end);
      // Soft berry shadow halo behind the enamel gem
      float hShadow = 1. - smoothstep(-aa, 1.8 + aa, heart((h - vec2(.5, -.7)) / hs) * hs);
      ink = mix(ink, vec3(.48, .10, .24), show * .52 * hShadow);
      // Crisp deep-rose outline rim
      float hRim = 1. - smoothstep(-aa, aa, edge - .75);
      ink = mix(ink, vec3(.68, .15, .32), show * .85 * hRim);
      // Glossy plump rose-to-pearl enamel fill
      float hFill = 1. - smoothstep(-aa, aa, edge);
      vec3 enamel = mix(vec3(1., .68, .78), vec3(1., .96, .93), clamp(.35 + h.y / (hs * 1.4), 0., 1.));
      // Tiny curved white specular catchlight on the upper-left heart lobe!
      float hSpec = 1. - smoothstep(.4, 1.55, length((h - vec2(-hs * .28, hs * .34)) * vec2(1.1, 1.4)));
      enamel = mix(enamel, vec3(1.), .88 * hSpec);
      ink = mix(ink, enamel, show * hFill);
    }
    ink += vec3(.05,.09,.08) * (beat + energies[i]);
    // A loss or a muted row keeps the jelly's whole form (lip, rim, gloss) in quiet frosted mauve,
    // never a flat cut-out, and leaves the win's heart, sparkles and sheen behind.
    vec3 dull = mix(vec3(.40,.26,.36), vec3(.64,.47,.58), clamp(.56 - y * .56, 0., 1.));
    dull -= vec3(.07,.06,.05) * smoothstep(.22,.91,y);
    dull = mix(dull, vec3(.33,.19,.28), .55 * smoothstep(-1.1,0.,d));
    dull = mix(dull, vec3(.93,.84,.9), .26 * shine * smoothstep(.15,.5,-y));
    ink = mix(dull, ink, activeInk);
    float barMask = 1. - smoothstep(-aa, aa, d);
    baseRgb = ink * barMask + baseRgb * (1. - barMask);
    baseA = barMask + baseA * (1. - barMask);
  }
  // A loss still marks the rival's measured position: a round-capped cream pin standing a little
  // proud of the bar on a soft drop shadow (no outline), so it reads as a finish line laid on the
  // jelly and never as a notch cut out of it, even right at its rounded end. Muted rows stay quiet.
  vec2 q = vec2(p.x - width * clamp(rivalMarks[i], 0., 1.), p.y);
  float h = r + .9;
  float pin = length(vec2(q.x, q.y - clamp(q.y, -h, h))) - 1.2;
  vec2 qs = q - vec2(.6, 1.1);
  float drop = (1. - smoothstep(-.9, .9, length(vec2(qs.x, qs.y - clamp(qs.y, -h, h))) - 1.2)) * .34 * lossMix[i];
  float core = (1. - smoothstep(-aa, aa, pin)) * lossMix[i];
  baseRgb = vec3(.1,.04,.09) * drop + baseRgb * (1. - drop);
  baseA = drop + baseA * (1. - drop);
  baseRgb = vec3(1.,.93,.95) * core + baseRgb * (1. - core);
  baseA = core + baseA * (1. - core);
  return vec4(baseRgb, baseA) * alphas[i];
}

void main() {
  if (uKawaii == 0.) { printInk(); return; }
  vec2 p = vec2(gl_FragCoord.x / dpr, (1. - gl_FragCoord.y / resolution.y) * float(maxSlots) * rowH);
  int i = clamp(int(floor(p.y / rowH)), 0, maxSlots - 1);
  p.y -= float(i) * rowH + barCy;
  vec4 candy = jelly(p, resolution.x / dpr - 1., i);
  if (uKawaii == 1.) { color = candy; return; }
  printInk();
  color = mix(color, candy, uKawaii);
}
`

/** The phone breakpoint at which a chart row splits into two lines: words above, a full-width bar below. */
const PHONE_ROWS = "(max-width: 640px)"

const subscribePhoneRows = (onChange: () => void) => {
  const mq = window.matchMedia(PHONE_ROWS)
  mq.addEventListener("change", onChange)
  return () => mq.removeEventListener("change", onChange)
}
const phoneRowsNow = () => window.matchMedia(PHONE_ROWS).matches

/** A chart row's geometry: its height, the bar's vertical centre within it, and the bar's half-height. */
export interface ChartRow {
  rowH: number
  barCy: number
  barHalfH: number
}

/**
 * The row geometry for a chart whose desktop rows are `base` px tall. At 640px and below each row
 * is two lines (label and gain over a full-width bar and its value), so the bar drops to the
 * second line; everywhere else it sits on the row's centre line, exactly as before.
 */
export function useChartRow(base: number): ChartRow {
  const phone = useSyncExternalStore(subscribePhoneRows, phoneRowsNow, () => false)
  return phone ? { rowH: 62, barCy: 46, barHalfH: 5 } : { rowH: base, barCy: base / 2, barHalfH: BAR_HALF_H }
}

/** How many bars a chart gives the groove's meters: one per stem. */
const VIZ_ROWS = 6

/**
 * The single-canvas WebGL2 caustic-void bar renderer shared by `/`, `/bgrep` and `/performance`.
 * With `viz` its first six bars stop following `rows` while the arrow-key groove is in full
 * bloom and follow the kit's live meters instead (bloodGroove's grooveMeters), in the same ink:
 * a bar that falls leaves its wake, and one that jumps catches the light. When the music stops
 * they spring back to `rows` from wherever the last beat left them.
 */
export function VoidBarsCanvas({
  rows,
  waveKey,
  rowH = ROW_H,
  barCy = rowH / 2,
  maxSlots = HOME_MAX_ROWS,
  barHalfH = 6.0,
  spring = BAR_SPRING,
  stagger = ROW_STAGGER,
  viz = false,
}: {
  rows: readonly BarDatum[]
  waveKey: string
  rowH?: number
  /** The bar's vertical centre within its row, in px; defaults to the row's middle. */
  barCy?: number
  maxSlots?: number
  barHalfH?: number
  spring?: SpringSpec
  stagger?: number
  viz?: boolean
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const targetRef = useRef<readonly BarDatum[]>(rows)
  targetRef.current = rows
  const vizRef = useRef(viz)
  vizRef.current = viz
  const springRef = useRef({ spring, stagger })
  springRef.current = { spring, stagger }
  const slotCount = Math.min(SHADER_MAX_ROWS, maxSlots)
  const waveAtRef = useRef<number>(0)
  const lastWaveKeyRef = useRef<string>(waveKey)
  if (lastWaveKeyRef.current !== waveKey) {
    lastWaveKeyRef.current = waveKey
    waveAtRef.current = typeof performance !== "undefined" ? performance.now() : 0
  }
  const [live, setLive] = useState(false)

  // A new wave of bars stirs the whole sheet (the hero's ink water lifts, then calms).
  const firstWaveRef = useRef(true)
  useEffect(() => {
    if (firstWaveRef.current) { firstWaveRef.current = false; return }
    addSheetKineticImpulse(0.55)
  }, [waveKey])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: true, powerPreference: "low-power" })
    if (!gl) return

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type)!
      gl.shaderSource(sh, src)
      gl.compileShader(sh)
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        gl.deleteShader(sh)
        throw new Error(gl.getShaderInfoLog(sh) || "shader error")
      }
      return sh
    }

    let prog: WebGLProgram | null = null
    let buf: WebGLBuffer | null = null
    try {
      const vs = compile(gl.VERTEX_SHADER, VS)
      const fs = compile(gl.FRAGMENT_SHADER, FS)
      prog = gl.createProgram()!
      gl.attachShader(prog, vs)
      gl.attachShader(prog, fs)
      gl.linkProgram(prog)
      gl.deleteShader(vs)
      gl.deleteShader(fs)
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return
      gl.useProgram(prog)
      buf = gl.createBuffer()
      gl.bindBuffer(gl.ARRAY_BUFFER, buf)
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
      const loc = gl.getAttribLocation(prog, "position")
      gl.enableVertexAttribArray(loc)
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0)
    } catch {
      return
    }

    const uRes = gl.getUniformLocation(prog, "resolution")
    const uTime = gl.getUniformLocation(prog, "time")
    const uCell = gl.getUniformLocation(prog, "cell")
    const uDpr = gl.getUniformLocation(prog, "dpr")
    const uRowH = gl.getUniformLocation(prog, "rowH")
    const uHalfH = gl.getUniformLocation(prog, "halfH")
    const uBarCy = gl.getUniformLocation(prog, "barCy")
    const uMaxSlots = gl.getUniformLocation(prog, "maxSlots")
    const uFracs = gl.getUniformLocation(prog, "fracs")
    const uAlphas = gl.getUniformLocation(prog, "alphas")
    const uLossMix = gl.getUniformLocation(prog, "lossMix")
    const uMutedMix = gl.getUniformLocation(prog, "mutedMix")
    const uRivalMarks = gl.getUniformLocation(prog, "rivalMarks")
    const uEnergies = gl.getUniformLocation(prog, "energies")
    const uWakes = gl.getUniformLocation(prog, "wakes")
    const uFlows = gl.getUniformLocation(prog, "flows")
    const uBeat = gl.getUniformLocation(prog, "beat")
    const uKawaii = gl.getUniformLocation(prog, "uKawaii")
    const inBerryMode = () => document.documentElement.dataset.hemoMode === "1"
    let berry = inBerryMode() ? 1 : 0

    const curFracs = new Float32Array(SHADER_MAX_ROWS)
    const velFracs = new Float32Array(SHADER_MAX_ROWS)
    const curAlphas = new Float32Array(SHADER_MAX_ROWS)
    const curLoss = new Float32Array(SHADER_MAX_ROWS)
    const curMuted = new Float32Array(SHADER_MAX_ROWS)
    const curMarks = new Float32Array(SHADER_MAX_ROWS).fill(0.5)
    const curEnergies = new Float32Array(SHADER_MAX_ROWS)
    const curWakes = new Float32Array(SHADER_MAX_ROWS)
    const curFlows = new Float32Array(SHADER_MAX_ROWS)
    /** Seconds until a row that has just faded in may leave a wake. */
    const newRow = new Float32Array(SHADER_MAX_ROWS)

    targetRef.current.forEach((r, i) => {
      if (i < SHADER_MAX_ROWS) {
        curFracs[i] = r.frac
        curWakes[i] = r.frac
        curAlphas[i] = 1
        curLoss[i] = r.loss ? 1 : 0
        curMuted[i] = r.muted ? 1 : 0
        curMarks[i] = r.rivalMark ?? 0.5
      }
    })

    // Blood takes over the stepping the moment blood_motion.wasm resolves, from wherever the JS
    // loop has the bars (position and velocity), so the hand-off is invisible.
    let engine: BloodBarEngine | null = null
    let engineRows: readonly BarDatum[] | null = null
    let disposed = false
    void loadBloodMotion().then(m => {
      if (disposed) return
      const e = new BloodBarEngine(m, slotCount)
      e.adopt({ fracs: curFracs, vels: velFracs, alphas: curAlphas, loss: curLoss, muted: curMuted, marks: curMarks, energies: curEnergies })
      engine = e
      canvas.dataset.engine = "blood"
    }).catch(() => { /* the JS loop keeps the bars moving */ })

    let curW = 1, curH = 1, curDpr = 1, curCell = 1
    const sync = () => {
      curDpr = Math.max(0.25, Math.min(devicePixelRatio || 1, 2))
      curW = Math.max(1, Math.round(canvas.clientWidth * curDpr))
      curH = Math.max(1, Math.round(canvas.clientHeight * curDpr))
      curCell = Math.max(1, Math.round(curDpr * 1.1))
      if (canvas.width !== curW || canvas.height !== curH) {
        canvas.width = curW
        canvas.height = curH
      }
    }

    // The wake's far end follows the tip from behind and closes on it in about a third of a
    // second. A bar that grows has none, and neither has a row that has only just appeared: it
    // starts short of its mark and has left no ink behind.
    const trail = (fracs: Float32Array, vels: Float32Array, alphas: Float32Array, dt: number) => {
      const close = 1 - Math.exp(-dt / WAKE_SECONDS)
      for (let i = 0; i < slotCount; i++) {
        const f = fracs[i]!
        newRow[i] = alphas[i]! < 0.6 ? 3 * WAKE_SECONDS : Math.max(0, newRow[i]! - dt)
        const w = curWakes[i]! + (f - curWakes[i]!) * close
        curWakes[i] = newRow[i]! === 0 && w - f > 0.0008 ? w : f
        curFlows[i] = Math.max(-1, Math.min(1, vels[i]! * 0.6))
      }
    }

    // The groove's meters as rows: the springs are aimed at them so every other property of a
    // bar (its fade, its energy) follows as usual, and then the bar is put on the meter itself,
    // quick to rise and a little slower to fall, with the speed that gives its tip and its wake.
    const vizTargets: BarDatum[] = Array.from({ length: Math.min(slotCount, VIZ_ROWS) }, () => ({ frac: 0.012 }))
    const vizShown = new Float32Array(VIZ_ROWS)
    let vizOn = false
    const follow = (fracs: Float32Array, vels: Float32Array, dt: number) => {
      for (let i = 0; i < vizTargets.length; i++) {
        const was = vizShown[i]!
        const goal = vizTargets[i]!.frac
        const next = was + (goal - was) * Math.min(1, dt * (goal > was ? 58 : 30))
        fracs[i] = next
        vels[i] = dt > 0 ? (next - was) / dt : 0
        vizShown[i] = next
      }
    }

    const draw = (t: number, dt: number) => {
      // The existing visible-only frame loop keeps the glints alive after springs settle.
      berry = inBerryMode() ? Math.min(1, berry + dt / 0.42) : Math.max(0, berry - dt / 0.42)
      const stepDt = Math.min(dt, 0.033)
      const meters = vizRef.current ? grooveMeters() : null
      if (meters) {
        for (let i = 0; i < vizTargets.length; i++) vizTargets[i]!.frac = 0.012 + 0.985 * meters[i]!
        if (!vizOn) vizShown.set((engine ? engine.fracs : curFracs).subarray(0, VIZ_ROWS))
      } else if (vizOn) {
        // Back to the measurements: each bar leaves from where the music left it, at rest.
        (engine ? engine.vels : velFracs).fill(0, 0, vizTargets.length)
      }
      vizOn = meters !== null
      const list = meters ? vizTargets : targetRef.current
      const n = Math.min(list.length, slotCount)
      const waveSec = waveAtRef.current > 0 ? (performance.now() - waveAtRef.current) / 1000 : 99
      if (engine) {
        if (engineRows !== list || meters) { engine.setTargets(meters ? list : list.slice(0, slotCount)); engineRows = list }
        engine.step(stepDt, waveSec, springRef.current.spring, springRef.current.stagger)
        if (meters) follow(engine.fracs, engine.vels, stepDt)
        trail(engine.fracs, engine.vels, engine.alphas, stepDt)
        upload(t, engine.fracs, engine.alphas, engine.loss, engine.muted, engine.marks, engine.energies)
        return
      }
      const k = 420, d = 40.99
      const blend = Math.min(1, stepDt * 22)

      for (let i = 0; i < slotCount; i++) {
        if (waveSec < i * ROW_STAGGER) continue
        const active = i < n
        const goalAlpha = active ? 1 : 0
        if (active && curAlphas[i]! < 0.05) {
          curFracs[i] = Math.min(curFracs[i]!, list[i]!.frac * 0.55)
          velFracs[i] = 0
        }
        curAlphas[i] = curAlphas[i]! + (goalAlpha - curAlphas[i]!) * Math.min(1, stepDt * 34)

        if (active) {
          const r = list[i]!
          const force = (r.frac - curFracs[i]!) * k - velFracs[i]! * d
          velFracs[i] = velFracs[i]! + force * stepDt
          curFracs[i] = Math.max(0.006, Math.min(1, curFracs[i]! + velFracs[i]! * stepDt))
          curLoss[i] = curLoss[i]! + ((r.loss ? 1 : 0) - curLoss[i]!) * blend
          curMuted[i] = curMuted[i]! + ((r.muted ? 1 : 0) - curMuted[i]!) * blend
          curMarks[i] = curMarks[i]! + ((r.rivalMark ?? 0.5) - curMarks[i]!) * blend
          const targetE = Math.min(1, Math.abs(velFracs[i]!) * 0.72 + Math.abs(r.frac - curFracs[i]!) * 1.1)
          const rate = targetE > curEnergies[i]! ? 26 : 8
          curEnergies[i] = curEnergies[i]! + (targetE - curEnergies[i]!) * Math.min(1, stepDt * rate)
        } else {
          curEnergies[i] = curEnergies[i]! * Math.max(0, 1 - stepDt * 14)
        }
      }

      if (meters) follow(curFracs, velFracs, stepDt)
      trail(curFracs, velFracs, curAlphas, stepDt)
      upload(t, curFracs, curAlphas, curLoss, curMuted, curMarks, curEnergies)
    }

    const upload = (t: number, fracs: Float32Array, alphas: Float32Array, loss: Float32Array, muted: Float32Array, marks: Float32Array, energies: Float32Array) => {
      gl.viewport(0, 0, curW, curH)
      gl.uniform2f(uRes, curW, curH)
      gl.uniform1f(uTime, t)
      gl.uniform1f(uCell, curCell)
      gl.uniform1f(uDpr, curDpr)
      gl.uniform1f(uRowH, rowH)
      gl.uniform1f(uHalfH, barHalfH)
      gl.uniform1f(uBarCy, barCy)
      gl.uniform1i(uMaxSlots, slotCount)
      gl.uniform1fv(uFracs, fracs)
      gl.uniform1fv(uAlphas, alphas)
      gl.uniform1fv(uLossMix, loss)
      gl.uniform1fv(uMutedMix, muted)
      gl.uniform1fv(uRivalMarks, marks)
      gl.uniform1fv(uEnergies, energies)
      gl.uniform1fv(uWakes, curWakes)
      gl.uniform1fv(uFlows, curFlows)
      gl.uniform1f(uBeat, grooveBeat())
      gl.uniform1f(uKawaii, berry * berry * (3 - 2 * berry))
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }

    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches
    sync()
    draw(1.5, 0)
    // Under reduced motion the canvas never goes live: the DOM bars below stay the truth, so a
    // tab change always shows its settled widths instead of a stale frame behind a hidden canvas.
    let handoffRaf = requestAnimationFrame(() => {
      handoffRaf = requestAnimationFrame(() => { if (!disposed && !reduced) setLive(true) })
    })

    const ro = new ResizeObserver(() => { sync(); draw(1.5, 0) })
    ro.observe(canvas)

    let visible = true
    const io = new IntersectionObserver(e => { visible = e[0]?.isIntersecting ?? true })
    io.observe(canvas)

    let raf = 0
    if (!reduced) {
      const t0 = performance.now()
      let last = t0
      const tick = (now: number) => {
        const dt = (now - last) / 1000
        last = now
        if (visible && !document.hidden) { sync(); draw((now - t0) / 1000, dt) }
        raf = requestAnimationFrame(tick)
      }
      raf = requestAnimationFrame(tick)
    }

    return () => {
      disposed = true
      engine?.dispose()
      engine = null
      cancelAnimationFrame(handoffRaf)
      cancelAnimationFrame(raf)
      ro.disconnect()
      io.disconnect()
      if (buf) gl.deleteBuffer(buf)
      if (prog) gl.deleteProgram(prog)
    }
  }, [rowH, barCy, slotCount, barHalfH])

  return (
    <div className="bs-canvas-layer" style={{ height: `${slotCount * rowH}px` }} aria-hidden="true">
      <canvas ref={canvasRef} style={{ opacity: live ? 1 : 0 }} />
      {!live && (
        <div
          className="bs-fallback-bars"
          style={{ gridTemplateRows: `repeat(${rows.length}, ${rowH}px)`, "--bar-cy": `${barCy}px`, "--bar-h": `${barHalfH * 2}px` } as CSSProperties}
        >
          {rows.map((r, i) => (
            <div key={i} className="bs-fb-row">
              <div className="bs-fb-wrap">
                <div className={`bs-fb-fill${r.loss ? " bs-fb-loss" : ""}`} style={{ width: `${(r.frac * 100).toFixed(3)}%` }} />
                {!r.loss && !r.muted && <div className="bs-fb-void" />}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

const DETAIL_SUFFIX = " details"

/** A quiet action at the end of the chart's subtitle, such as the live tab's "rerun ↻". */
export interface DeckAction {
  label: string
  shown: boolean
  busy?: boolean
  onClick: () => void
}

/**
 * The tabbed bar chart shared by `/` and the tool pages: a gliding white tab spotlight, one
 * VoidBarsCanvas behind `maxRows` rows of text, and ←/→ to step tabs. Every word that differs
 * between two tabs sweeps in place, every number turns on its digit wheels, and every tab has the
 * same height. While the arrow-key groove is in full bloom the deck prints its rack (grooveRack.ts)
 * in place of the tab: the kit's stems for rows, their live meters for bars.
 */
export function ChartDeck<Id extends string>({
  tabs,
  tab,
  active,
  onSelect,
  onStep,
  ariaLabel,
  action,
  bloodName = "blood",
  maxRows = HOME_MAX_ROWS,
}: {
  tabs: readonly (readonly [Id, string])[]
  tab: Id
  active: TabSpec
  onSelect: (id: Id) => void
  onStep: (delta: 1 | -1) => void
  ariaLabel: string
  action?: DeckAction
  bloodName?: string
  maxRows?: number
}) {
  const pool = useBloodPool()
  const row = useChartRow(ROW_H)
  const stageH = maxRows * row.rowH
  const current = tabs.findIndex(([id]) => id === tab)
  const prevIdxRef = useRef(current)
  const dirRef = useRef<1 | -1>(1)
  if (current !== prevIdxRef.current) {
    dirRef.current = current > prevIdxRef.current ? 1 : -1
    prevIdxRef.current = current
  }
  const dir = dirRef.current
  const rack = useGrooveRack(active, maxRows)
  const shown = rack ?? active
  // Rows leaving the stage keep their last text while they fade out.
  const lastSlotsRef = useRef<RowSpec[]>([...shown.rows])
  for (let i = 0; i < shown.rows.length; i++) lastSlotsRef.current[i] = shown.rows[i]!

  const rootRef = useRef<HTMLDivElement>(null)
  // A workload label wider than its cell (a phone's column) fades out at the cell's edge instead
  // of being cut mid-letter beside the gain (landing.css, .bs-lbl[data-cut]).
  useEffect(() => {
    const root = rootRef.current
    if (!root) return
    const mark = () => {
      for (const el of root.querySelectorAll<HTMLElement>(".bs-row-text > .bs-lbl")) el.toggleAttribute("data-cut", el.scrollWidth > el.clientWidth + 1)
    }
    mark()
    const ro = new ResizeObserver(mark)
    ro.observe(root)
    return () => ro.disconnect()
  }, [shown])
  const stepRef = useRef(onStep)
  stepRef.current = onStep
  useEffect(() => {
    const el = rootRef.current
    if (!el) return
    const step = (d: 1 | -1) => { dirRef.current = d; setTravel(d); stepRef.current(d) }
    deckSteps.set(el, step)
    return () => { deckSteps.delete(el) }
  }, [])

  // The action sits on the subtitle's last cells: the subtitle keeps them blank, so showing or
  // hiding it is one more sweep on the same right edge and nothing in the row moves. On a phone
  // the subtitle wraps, and the action simply follows its last word.
  const acting = !!action?.shown
  const stripRef = useTabStrip(current)
  if (import.meta.env.DEV && [...active.footLeft].length > FOOT_MAX && !active.footLeft.startsWith("error:")) {
    console.warn(`chart caption over ${FOOT_MAX} characters: "${active.footLeft}"`)
  }

  return (
    <div className="bs-charts" ref={rootRef}>
      <div className="bs-charts-head bs-charts-head-only">
        <div className="bs-chart-tabs" role="tablist" aria-label={ariaLabel} ref={stripRef}>
          {tabs.map(([id, label], i) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              data-current={tab === id ? "" : undefined}
              onClick={() => { suggestTravel(current, i); onSelect(id) }}
            >
              {label}
            </button>
          ))}
          <BloodTabSpot />
        </div>
      </div>

      <div className="bs-col-head">
        <span className="bs-ch-left">
          <BloodText text={shown.workloadCol ?? "workload"} />
        </span>
        <span className="bs-ch-bar">
          <span className="bs-ch-blood">{bloodName}</span>
          <span className="bs-ch-rival">
            <BloodText text={shown.rivalHead ?? `${shown.rivalCol} (100%)`} align="right" />
          </span>
        </span>
        <span className="bs-ch-right">
          <BloodText text={shown.gainCol ?? "difference"} align="right" />
        </span>
        <span className="bs-ch-right">
          <BloodText text={shown.bloodCol ?? bloodName} align="right" />
        </span>
        <span className="bs-ch-right">
          <BloodText text={shown.rivalCol} align="right" />
        </span>
      </div>

      <div className="bs-stage" style={{ height: stageH }}>
        <div className="bs-bar-anchor">
          <div />
          <VoidBarsCanvas rows={shown.rows} waveKey={tab} rowH={row.rowH} barCy={row.barCy} maxSlots={maxRows} barHalfH={row.barHalfH} spring={SITE_MOTION.bar} stagger={SITE_MOTION.stagger} viz={rack !== null} />
          <div />
          <div />
          <div />
        </div>

        <div className="bs-rows-layer" style={{ height: stageH }}>
          {Array.from({ length: maxRows }, (_, i) => {
            const visible = i < shown.rows.length
            const r = visible ? shown.rows[i]! : lastSlotsRef.current[i]
            if (!r) return null
            const delay = i * ROW_STAGGER
            return (
              <BloodSlotRow
                key={i}
                visible={visible}
                delay={delay}
                className="bs-row-text"
                style={{ height: row.rowH, top: i * row.rowH, pointerEvents: visible ? "auto" : "none" }}
                aria-hidden={!visible}
              >
                <BloodRoll pool={pool} value={r.label} dir={dir} motion={SITE_MOTION} delay={delay} className="bs-lbl" />
                <span aria-hidden="true" />
                <span className={`bs-cell-right ${r.loss || r.muted ? "bs-gain-muted" : "bs-gain"}`}>
                  <BloodMetricVal value={r.gain} />
                </span>
                <span className="bs-cell-right bs-val-blood">
                  <BloodMetricVal value={r.bloodVal} />
                </span>
                <span className="bs-cell-right bs-val-rival">
                  <BloodMetricVal value={r.rivalVal} />
                </span>
              </BloodSlotRow>
            )
          })}
        </div>
      </div>

      <div className="bs-foot">
        <span className="bs-foot-left">
          <BloodText text={shown.footLeft} />
        </span>
        <span className="bs-foot-right">
          {action && (
            <button
              type="button"
              className="bs-deck-action bs-meta-action"
              data-shown={acting ? "" : undefined}
              disabled={!acting || action.busy}
              aria-hidden={!acting}
              tabIndex={acting ? 0 : -1}
              onClick={action.onClick}
            >
              {action.label}
            </button>
          )}
          <a className="bs-foot-link bs-foot-detail" href={active.detailHref}>
          {active.detailLabel.endsWith(DETAIL_SUFFIX) ? (
            // Only the subject changes; "details" stays put beside it.
            <>
              <BloodText text={active.detailLabel.slice(0, -DETAIL_SUFFIX.length)} align="right" />
              <span>{DETAIL_SUFFIX}</span>
            </>
          ) : (
            <BloodText text={active.detailLabel} align="right" />
          )}
          {/* A link to another page ends in the arrow; one down this page says so in its label. */}
          {!active.detailHref.startsWith("#") && <OutArrow />}
        </a>
        </span>
      </div>
    </div>
  )
}
/* ------------------------------------------------------------------ keyboard: one router per page */

/** Every mounted ChartDeck's ←/→ stepper, keyed by its root element. */
const deckSteps = new Map<Element, (delta: 1 | -1) => void>()

const pageSections = (): HTMLElement[] =>
  [...document.querySelectorAll<HTMLElement>(".bs-wide-main > .bs-hero, .bs-wide-main > .bs-band")].filter(el => !el.hidden)

/** The section under a reading line: the last one whose top has passed it. */
function sectionAt(sections: HTMLElement[], line: number): number {
  let cur = 0
  for (let i = 0; i < sections.length; i++) if (sections[i]!.getBoundingClientRect().top <= line) cur = i
  return cur
}

/** Whether ←/→ has anything to step in a section: a chart deck, or a tab list of two or more. */
function hasTabs(section: HTMLElement): boolean {
  for (const el of deckSteps.keys()) if (section.contains(el)) return true
  const list = section.querySelector('[role="tablist"]')
  return !!list && list.querySelectorAll('[role="tab"]').length >= 2
}

function stepTabsIn(section: HTMLElement, delta: 1 | -1): boolean {
  for (const [el, step] of deckSteps) {
    if (!section.contains(el)) continue
    // Kawaii Mode plays the tab's own note, so ← → walks a scale; the dark sheet keeps its round-robin click.
    const note = document.documentElement.dataset.hemoMode === "1" ? deckTabAfter(el, delta) : undefined
    step(delta)
    playSfx("tab", note)
    return true
  }
  const list = section.querySelector('[role="tablist"]')
  const tabs = list ? [...list.querySelectorAll<HTMLElement>('[role="tab"]')] : []
  if (tabs.length < 2) return false
  const cur = Math.max(0, tabs.findIndex(t => t.getAttribute("aria-selected") === "true" || t.hasAttribute("data-current")))
  setTravel(delta)
  const nextIdx = (cur + delta + tabs.length) % tabs.length
  tabs[nextIdx]!.click()
  return true
}

/** The index a deck's selection lands on after one step (the deck wraps at either end). */
function deckTabAfter(deck: Element, delta: 1 | -1): number {
  const tabs = [...deck.querySelectorAll('.bs-chart-tabs [role="tab"]')]
  const cur = Math.max(0, tabs.findIndex(t => t.getAttribute("aria-selected") === "true"))
  return tabs.length ? (cur + delta + tabs.length) % tabs.length : 0
}

/** Pick the minimal scrollY that puts `el` comfortably on screen; returns null if already visible. */
function minimalScrollFor(el: HTMLElement, isFirst: boolean): number | null {
  const vh = window.innerHeight
  const rect = el.getBoundingClientRect()
  const pad = Math.min(48, Math.round(vh * 0.06))
  // Already comfortably inside the viewport -> don't yank the page!
  if (rect.top >= pad && rect.bottom <= vh - pad) return null
  const maxY = Math.max(0, document.documentElement.scrollHeight - vh)
  if (isFirst && rect.top < 0) return 0
  if (rect.height <= vh - pad * 2) {
    // Scroll just enough to bring the whole section cleanly onto the page.
    const next = rect.top < pad
      ? window.scrollY + rect.top - pad
      : window.scrollY + (rect.bottom - (vh - pad))
    return Math.max(0, Math.min(maxY, next))
  }
  // Section taller than viewport: align its top cleanly near the top margin.
  if (rect.top >= pad && rect.top <= vh * 0.32) return null
  return Math.max(0, Math.min(maxY, window.scrollY + rect.top - pad))
}

/**
 * ↑/↓ step cleanly between sections (with instant multi-tap, minimal Blood-spring scroll only when
 * needed, and a crisp left-rail selection indicator); ←/→ step the tabs of the section the reader
 * is in: the one selected with ↑/↓, else the one last clicked while it is still on screen, else
 * the benchmark chart. The stepping itself belongs to bloodGroove: a tap steps at once, and a
 * held or hammered key steps in time (eighths at 122 BPM) instead of at the OS's repeat rate.
 */
export function useSectionKeys(): void {
  const pool = useBloodPool()
  const poolRef = useRef(pool)
  poolRef.current = pool

  useEffect(() => {
    let activeIdx: number | null = null
    // The section the reader last clicked in. It takes ←/→ without ↑/↓ ever being pressed.
    let clicked: HTMLElement | null = null
    const markActive = (sections: HTMLElement[], idx: number | null) => {
      for (let i = 0; i < sections.length; i++) {
        if (i === idx) sections[i]!.setAttribute("data-kb-active", "true")
        else sections[i]!.removeAttribute("data-kb-active")
      }
    }

    // Default initial focus when pressing an arrow key: the benchmark chart band if visible, else reading line.
    const defaultSection = (sections: HTMLElement[]): number => {
      const firstBand = sections.findIndex(el => el.classList.contains("bs-band-first"))
      if (firstBand >= 0) {
        const r = sections[firstBand]!.getBoundingClientRect()
        if (r.top < window.innerHeight * 0.9 && r.bottom > 40) return firstBand
      }
      return sectionAt(sections, Math.min(window.innerHeight * 0.35, 280))
    }

    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return
      const target = e.target as HTMLElement | null
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return
      const vertical = e.key === "ArrowDown" || e.key === "ArrowUp"
      if (!vertical && e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
      const sections = pageSections()
      if (sections.length === 0) return

      if (vertical) {
        e.preventDefault()
        const delta = e.key === "ArrowDown" ? 1 : -1
        const base = activeIdx !== null ? activeIdx : defaultSection(sections)
        const next = activeIdx === null && delta === 1 && base > 0 && sections[base]!.getBoundingClientRect().top > window.innerHeight * 0.65
          ? base
          : Math.max(0, Math.min(sections.length - 1, base + delta))
        if (next !== activeIdx) playSfx("tick", next)
        activeIdx = next
        markActive(sections, activeIdx)
        const goal = minimalScrollFor(sections[activeIdx]!, activeIdx === 0)
        if (goal !== null) glideTo(poolRef.current, goal)
        return
      }

      const idx = tabSection(sections)
      if (idx < 0 || !hasTabs(sections[idx]!)) return
      e.preventDefault()
      grooveKey(e.key as ArrowKey, e.repeat, stepTabs)
    }

    // The section ←/→ steps: always resolve to an actual tab-bearing section so clicking or
    // scrolling onto prose/verify/hero never leaves arrow keys dead.
    const tabSection = (sections: HTMLElement[]): number => {
      if (activeIdx !== null && activeIdx < sections.length && hasTabs(sections[activeIdx]!)) return activeIdx
      if (clicked) {
        const at = sections.indexOf(clicked)
        const r = at >= 0 ? clicked.getBoundingClientRect() : null
        if (r && r.bottom > 40 && r.top < window.innerHeight - 40 && hasTabs(clicked)) return at
        clicked = null
      }
      const def = defaultSection(sections)
      if (def >= 0 && def < sections.length && hasTabs(sections[def]!)) return def
      const vh = window.innerHeight
      const aim = Math.min(vh * 0.35, 280)
      let bestVisible = -1
      let bestDist = Infinity
      let firstWithTabs = -1
      for (let i = 0; i < sections.length; i++) {
        const s = sections[i]!
        if (!hasTabs(s)) continue
        if (firstWithTabs < 0) firstWithTabs = i
        const r = s.getBoundingClientRect()
        if (r.bottom > 40 && r.top < vh - 40) {
          const d = r.top <= aim && r.bottom >= aim ? 0 : Math.min(Math.abs(r.top - aim), Math.abs(r.bottom - aim))
          if (d < bestDist) { bestDist = d; bestVisible = i }
        }
      }
      return bestVisible >= 0 ? bestVisible : firstWithTabs
    }

    // One step, whenever the groove's clock says so.
    const stepTabs = (delta: 1 | -1): boolean => {
      const sections = pageSections()
      if (sections.length === 0) return false
      const idx = tabSection(sections)
      if (!stepTabsIn(sections[idx]!, delta)) return false
      if (document.activeElement instanceof HTMLElement && document.activeElement.getAttribute("role") === "tab") {
        document.activeElement.blur()
      }
      activeIdx = idx
      markActive(sections, activeIdx)
      // Switching tabs never moves the page while you can see the chart you're switching.
      const r = sections[idx]!.getBoundingClientRect()
      if (r.bottom < 0 || r.top > window.innerHeight) {
        const goal = minimalScrollFor(sections[idx]!, idx === 0)
        if (goal !== null) glideTo(poolRef.current, goal)
      }
      return true
    }

    // A hand on the wheel or the screen takes the page back: keyboard mode ends.
    const onUserScroll = () => {
      stopGlide()
      if (activeIdx !== null) {
        activeIdx = null
        markActive(pageSections(), null)
      }
    }
    // A click ends keyboard mode's dimming, and the section it landed in takes the arrows.
    const onPointerDown = (e: PointerEvent) => {
      stopGlide()
      const target = e.target instanceof Element ? e.target : null
      const sec = target?.closest<HTMLElement>(".bs-wide-main > .bs-hero, .bs-wide-main > .bs-band") ?? null
      if (sec && hasTabs(sec)) clicked = sec
      if (activeIdx !== null) {
        activeIdx = null
        markActive(pageSections(), null)
      }
    }

    window.addEventListener("keydown", onKey)
    window.addEventListener("wheel", onUserScroll, { passive: true })
    window.addEventListener("touchstart", onUserScroll, { passive: true })
    window.addEventListener("pointerdown", onPointerDown, { passive: true })
    return () => {
      grooveDetach(stepTabs)
      stopGlide()
      markActive(pageSections(), null)
      window.removeEventListener("keydown", onKey)
      window.removeEventListener("wheel", onUserScroll)
      window.removeEventListener("touchstart", onUserScroll)
      window.removeEventListener("pointerdown", onPointerDown)
    }
  }, [])
}
