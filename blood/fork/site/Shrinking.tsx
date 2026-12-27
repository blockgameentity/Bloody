import {useEffect, useLayoutEffect, useRef, useState} from "react"
import {Try} from "./Try"
import {Tabs} from "./FeatureSections"
import {disc, KAWAII, kawaiiSparkle, paper, screen} from "./Halftone"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"
import {reducedMotion, simClock, useNarrowSim, type SimClock} from "./inkSim"
import {Lines, Source} from "./NeoBloodCode"
import {advance} from "./Spring"
import {playStreamCue, unlockStreamSfx} from "./StreamSfx"
import examples from "./examples.json"
import "./Shrinking.css"

type View = "found" | "smallest"
type Action = {verb: string, from?: number, to?: number, slot?: number}
type SwapRefs = {a: SVGElement | null, b: SVGElement | null}

type StepRefs = {group: SVGGElement | null, a: SVGElement | null, b: SVGElement | null}
type Layout = {
  narrow: boolean
  w: number
  h: number
  stub: number
  left: number
  right: number
  top: number
  bottom: number
  pitch: number
  shutterGap: number
  shutterThick: number
  lockLabelGap: number
  labelY1: number
  labelY2: number
  labelYNarrow: number
  valOffset: number
}

type Uniforms = {
  size: WebGLUniformLocation | null
  pitch: WebGLUniformLocation | null
  x: WebGLUniformLocation | null
  y: WebGLUniformLocation | null
  state: WebGLUniformLocation | null
  shutter: WebGLUniformLocation | null
  meta: WebGLUniformLocation | null
  dance: WebGLUniformLocation | null
}

type GlRenderer = {
  kind: "gl"
  gl: WebGL2RenderingContext
  program: WebGLProgram
  vao: WebGLVertexArrayObject | null
  u: Uniforms
  lost: boolean
}

type FallbackRenderer = {
  kind: "2d"
  ctx: CanvasRenderingContext2D
}

type Renderer = GlRenderer | FallbackRenderer | {kind: "none"}

const views: [View, string][] = [["found", "failure"], ["smallest", "minimal repro"]]

// From `blood test Shrinking.blood`: seed 5 fails on the sixth case with these
// eight actions, and ends as Deposit(1), Lock, Withdraw(1).
export const actions: Action[] = [
  {verb: "deposit", from: 71, to: 1, slot: 0},
  {verb: "withdraw", from: 197},
  {verb: "deposit", from: 33},
  {verb: "lock", slot: 1},
  {verb: "deposit", from: 99},
  {verb: "lock"},
  {verb: "deposit", from: 251},
  {verb: "withdraw", from: 23, to: 1, slot: 2},
]

const WIDE: Layout = {
  narrow: false, w: 880, h: 260, stub: 20, left: 40, right: 842,
  top: 66, bottom: 196, pitch: 1.68,
  shutterGap: 5.5, shutterThick: 13.0, lockLabelGap: 26,
  labelY1: 222, labelY2: 240, labelYNarrow: 222, valOffset: 13,
}
const SMALL: Layout = {
  narrow: true, w: 360, h: 220, stub: 8, left: 26, right: 331,
  top: 54, bottom: 166, pitch: 1.46,
  shutterGap: 4.4, shutterThick: 10.2, lockLabelGap: 21,
  labelY1: 188, labelY2: 204, labelYNarrow: 190, valOffset: 10.5,
}

const MORPH_DURATION = .36
const STILL_TIME = 2.41
const MAX_FOUND = 104
const SMALL_TOP = .88
const RED = "#f22c46"

const clamp = (x: number, lo = 0, hi = 1) => x < lo ? lo : x > hi ? hi : x
const smooth = (x: number) => { const t = clamp(x); return t * t * (3 - 2 * t) }
const mix = (a: number, b: number, t: number) => a + (b - a) * t
const shortAction = (a: Action) => a.verb === "lock" ? "lock" : `${a.verb === "deposit" ? "+" : "\u2212"}${a.from}`

// The original tapes for seeds 0–4. Positive amounts deposit, negative
// amounts withdraw, zero locks. Seed 2 draws no actions.
const passing = [
  [0, 236, 234, -60, -166],
  [94, -185, -165, 0, 0],
  [],
  [0, 0, -150],
  [95, 0, 225, 0, -201, 34, 0, 56],
].map(row => row.map((n): Action => n === 0 ? {verb: "lock"}
  : {verb: n > 0 ? "deposit" : "withdraw", from: Math.abs(n)}))

const histories = [...passing, actions].map(list => {
  let balance = 0, locked = false
  const steps = list.map((a, i) => {
    const prev = balance, wasLocked = locked
    const n = a.from ?? 0
    if (a.verb === "lock") locked = true
    else if (a.verb === "deposit") { if (!locked) balance += n }
    else if (balance >= n) balance -= n
    return {
      ...a, i, balance, kept: a.slot !== undefined,
      changed: balance !== prev || locked !== wasLocked,
      bad: wasLocked && balance < prev,
      compact: shortAction(a),
    }
  })
  return {steps, lock: list.findIndex(a => a.verb === "lock")}
})

const LAST = histories.length - 1
const MAX_STEPS = Math.max(...histories.map(h => h.steps.length))
const REVEAL = 2.94
const SHRINK = REVEAL + .82
type Playback = "idle" | "playing" | "paused" | "done"
function initial() {
  return {
    mode: "idle" as Playback, index: LAST, next: -1, elapsed: 0, rev: 1, opacity: 1,
    target: 0, spring: {x: 0, v: 0},
  }
}

// One clock for play, tab changes and interruption. A new history replaces
// the old at zero opacity. Only the final pair share actions and can morph.
function tick(s: ReturnType<typeof initial>, dt: number, still: boolean) {
  if (s.mode === "paused") {
    s.opacity = still ? 1 : Math.min(1, s.opacity + dt / .1)
    if (still) { s.rev = 1; s.spring = {x: s.target, v: 0} }
    return s.opacity < 1
  }
  const playing = s.mode === "playing"
  if (s.next >= 0) {
    s.opacity = still ? 0 : Math.max(0, s.opacity - dt / .11)
    if (s.opacity > 0) return true
    s.index = s.next
    s.next = -1
    s.elapsed = 0
    s.rev = s.mode === "idle" ? 1 : 0
    if (s.index < LAST) s.target = 0
    s.spring = {x: s.target, v: 0}
  }
  s.opacity = still ? 1 : Math.min(1, s.opacity + dt / .1)
  const last = s.index === LAST
  if (playing) {
    s.elapsed += dt
    // The empty tape gets a brief still. Slow down for the failing withdrawal.
    const span = still ? .91 : last ? REVEAL : histories[s.index]!.steps.length ? .44 : .23
    s.rev = still ? 1 : Math.max(s.rev, clamp(s.elapsed / span))
    if (!last && s.elapsed >= span + .09) s.next = s.index + 1
    if (last && s.elapsed >= (still ? 1.5 : SHRINK)) s.target = 1
  } else {
    s.rev = still ? 1 : Math.min(1, s.rev + dt / .24)
  }

  const a = s.spring
  if (a.x !== s.target || a.v !== 0) {
    const b = advance(a.x, a.v, s.target, dt, playing ? .54 : MORPH_DURATION)
    s.spring = still || (Math.abs(b.x - s.target) < .0005 && Math.abs(b.v) < .008)
      ? {x: s.target, v: 0} : b
  }
  if (playing && s.target === 1 && s.spring.x === 1) s.mode = "done"
  return s.mode === "playing" || s.rev < 1 || s.opacity < 1 || s.spring.x !== s.target || s.spring.v !== 0
}

const VERT = `#version 300 es
uniform vec2 uSize;
out vec2 vPos;
void main() {
  vec2 uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vPos = uv * uSize;
  gl_Position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
`

// Fixed staggered square halftone screen (same language as Vacuum.ts and Cosmos.ts).
// One upper-left light source sculpts the terraced balance monolith, the machined
// overhead lock shutter casts a directional shadow across the locked vault, and the
// illegal withdrawal opens a dark sheared void where crisp Blood-red grain falls out.
const FRAG = `#version 300 es
precision highp float;

uniform vec2 uSize;
uniform float uPitch;
uniform float uX[9];
uniform vec4 uY;       // y0, yLock, yBad, yBase
uniform vec4 uState;   // morph u, revealFrontX, lockDrop (0..1), time
uniform vec4 uShutter; // gap, thick, startX, rev (0..1)
uniform vec4 uMeta;    // narrow (0|1), badProg, endProg, lockX
uniform vec4 uDance;   // kawaii (0|1), kick, snare, gain

in vec2 vPos;
out vec4 fragColor;

float hash21(ivec2 p) {
  uvec2 q = uvec2(p + 16384);
  uint h = q.x * 73856093u ^ q.y * 19349663u;
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = h ^ (h >> 16u);
  return float(h) * (1.0 / 4294967296.0);
}

float hash31(ivec3 p) {
  uvec3 q = uvec3(p + 16384);
  uint h = q.x * 73856093u ^ q.y * 19349663u ^ q.z * 83492791u;
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = h ^ (h >> 16u);
  return float(h) * (1.0 / 4294967296.0);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  ivec2 ii = ivec2(i);
  float a = hash21(ii);
  float b = hash21(ii + ivec2(1, 0));
  float c = hash21(ii + ivec2(0, 1));
  float d = hash21(ii + ivec2(1, 1));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 r = mat2(0.82, 0.57, -0.57, 0.82);
  for (int i = 0; i < 3; i++) {
    v += a * vnoise(p);
    p = r * p * 2.03 + vec2(17.3, 9.1);
    a *= 0.5;
  }
  return v;
}

float bell(float x) { return exp(-x * x); }

float slabMask(float x, float a, float b, float feather) {
  float w = b - a;
  if (w <= 0.05) return 0.0;
  float f = min(feather, w * 0.45);
  return smoothstep(a - f * 0.5, a + f * 0.5, x) * (1.0 - smoothstep(b - f * 0.5, b + f * 0.5, x));
}

// Sparse, crisp falling grain particle + thin upward velocity tail (like Vacuum.ts gas, vertical).
float fallingGrain(vec2 p, float colW, float rowH, float fall, float speed, float seedId, float density, float sigmaX) {
  float fy = p.y - fall * speed;
  float fx = p.x / colW;
  int cx = int(floor(fx));
  float lx = fract(fx) - 0.5;
  float colOff = hash21(ivec2(cx, int(seedId * 31.0))) * rowH * 5.0;
  float sy = (fy + colOff) / rowH;
  int cy = int(floor(sy));
  float ly = fract(sy);
  float r = hash31(ivec3(cx, cy, int(seedId * 97.0)));
  if (r > density) return 0.0;
  float r2 = hash31(ivec3(cx + 13, cy - 7, int(seedId * 53.0)));
  float r3 = hash31(ivec3(cx - 5, cy + 19, int(seedId * 17.0)));
  float jitterX = (r2 - 0.5) * 0.62;
  float dx = abs(lx - jitterX) * colW;
  float horiz = exp(-(dx * dx) / (sigmaX * sigmaX));
  float headY = 0.68 + 0.24 * r3;
  float tailFrac = 0.16 + 0.30 * (r / max(density, 0.001));
  float fromHead = headY - ly;
  float tail = fromHead >= 0.0
    ? exp(-fromHead / tailFrac) * (1.0 - smoothstep(tailFrac * 1.3, tailFrac * 1.9, fromHead))
    : exp(fromHead * 22.0);
  float head = exp(-((ly - headY) * 14.0) * ((ly - headY) * 14.0));
  return horiz * (tail * 0.55 + head * 1.05) * (0.55 + 0.65 * r2);
}

// smoothstep is undefined when its edges meet, as they do on short cases.
float ramp(float a, float b, float x) { return a < b ? smoothstep(a, b, x) : step(b, x); }

void main() {
  float morph = clamp(uState.x, 0.0, 1.0);
  float frontX = uState.y;
  float lockDrop = clamp(uState.z, 0.0, 1.0);
  float t = uState.w;
  float shGap = uShutter.x;
  float shThick = uShutter.y;
  float startX = uShutter.z;
  float rev = clamp(uShutter.w, 0.0, 1.0);
  float narrow = uMeta.x;
  float badProg = clamp(uMeta.y, 0.0, 1.0);
  float endProg = clamp(uMeta.z, 0.0, 1.0);

  float leftX = uX[0];
  float rise2X = uX[2];
  float lockX = uMeta.w;
  float badX = uX[7];
  float rightX = uX[8];
  float plotW = max(1.0, rightX - leftX);

  float y0 = uY.x;
  float yLock = uY.y;
  float yBad = uY.z;
  float yBase = uY.w;

  // Fixed staggered square halftone cell in logical CSS px (never shifts during motion).
  vec2 xy = vPos / uPitch;
  float row = floor(xy.y + 0.5);
  float odd = mod(row, 2.0) * 0.5;
  vec2 p = xy - vec2(odd, 0.0);
  vec2 at = floor(p + 0.5);
  vec2 q = vec2((at.x + odd) * uPitch, row * uPitch);
  float cellGrain = hash21(ivec2(at) + ivec2(512, 256)) - 0.5;

  float edgeFade = smoothstep(0.0, 10.0, q.x) * (1.0 - smoothstep(uSize.x - 8.0, uSize.x, q.x))
                 * smoothstep(0.0, 8.0, q.y) * (1.0 - smoothstep(uSize.y - 6.0, uSize.y, q.y));

  // ---- Terraced heightfield (exact balance levels with crisp beveled transitions) ----
  float bevW = mix(1.25, 0.95, narrow);
  float s0 = smoothstep(leftX - bevW, leftX + bevW, q.x);
  float s2 = smoothstep(rise2X - bevW, rise2X + bevW, q.x);
  float s7 = smoothstep(badX - bevW * 0.85, badX + bevW * 0.85, q.x);

  float yPreBad = mix(mix(yBase, y0, s0), yLock, s2);
  float badReveal = smoothstep(badX + 2.0, badX + 18.0, frontX) * badProg;
  float yBadHere = mix(yLock, yBad, rev >= 0.999 ? 1.0 : badReveal);
  float yTarget = mix(yPreBad, yBadHere, s7);

  float rimMicro = (vnoise(vec2(q.x * 0.16, 3.7)) - 0.5) * 0.48;
  float revFront = rev >= 0.999 ? 1.0 : 1.0 - smoothstep(frontX - 24.0, frontX + 24.0, q.x);
  float ySurf = mix(yBase, yTarget, pow(revFront, 0.7)) + rimMicro * s0 * revFront;

  // Shutter descends into place when the reveal sweeps past lockX.
  float dropEase = 1.0 - pow(1.0 - lockDrop, 3.0);
  float shLift = (1.0 - dropEase) * mix(26.0, 18.0, narrow);
  float shBot = yLock - shGap - shLift;
  float shTop = shBot - shThick;

  // Kept slabs (0, 3, 7). Dropped columns dim smoothly and stay connected while squeezing out.
  float feather = mix(4.2, 2.8, narrow);
  float kept0 = slabMask(q.x, uX[0], uX[1], feather);
  float kept3 = slabMask(q.x, uX[3], uX[4], feather);
  float kept7 = slabMask(q.x, uX[7], uX[8], feather);
  float keptMask = clamp(kept0 + kept3 + kept7, 0.0, 1.0);
  float morphArc = 4.0 * morph * (1.0 - morph);
  // Peaks gently around u = 0.5 and stays strictly 0 at both endpoints; never pops to empty black.
  float dropDim = smoothstep(0.0, 0.42, morph) * (1.0 - smoothstep(0.78, 1.0, morph)) * (1.0 - keptMask);

  // Material coordinates slide smoothly with kept slabs under the fixed halftone screen.
  float refLock = mix(340.0, 140.0, narrow);
  float refBad = mix(742.0, 293.0, narrow);
  float matShift = mix(
    mix(0.0, (lockX - refLock) * 0.85, ramp(uX[1], lockX, q.x)),
    (badX - refBad) * 0.55,
    ramp(uX[6], badX, q.x)
  );
  float matX = q.x - (badX < rightX ? matShift : 0.0) * (0.4 + 0.6 * keptMask);

  float whiteTone = 0.0;
  float whiteHot = 0.0;
  float redTone = 0.0;
  float redHot = 0.0;
  float occlude = 0.0;

  // ---- 1. Sleek machined floor datum shelf ----
  float baseRev = rev >= 0.999 ? 1.0 : smoothstep(0.0, 0.32, rev);
  float floorSpan = smoothstep(startX - 4.0, startX + 2.0, q.x) * (1.0 - smoothstep(rightX - 2.0, rightX + 8.0, q.x));
  float dyFloor = q.y - yBase;
  if (floorSpan > 0.005 && dyFloor > -3.0 && dyFloor < 9.0 && baseRev > 0.005) {
    float rim = exp(-(dyFloor * dyFloor) / 1.15);
    float bed = dyFloor > 0.0 ? exp(-dyFloor / 3.0) * (0.18 + 0.36 * vnoise(vec2(q.x * 0.19, dyFloor * 0.45))) : 0.0;
    float flute = 0.78 + 0.22 * sin(q.x * 1.05);
    float stubLit = 1.0 - smoothstep(leftX - 3.0, leftX + 1.0, q.x);
    float shelf = (rim * mix(0.26, 0.46, stubLit) + bed * mix(0.14, 0.18, stubLit)) * flute;
    whiteTone += shelf * floorSpan * baseRev;
  }

  // ---- 2. Sculpted Balance Monolith (lit from upper-left) ----
  float inX = smoothstep(leftX - 1.0, leftX + 0.6, q.x) * (1.0 - smoothstep(rightX - 0.8, rightX + 1.0, q.x));
  float depth = q.y - ySurf;
  float spanH = max(0.0, yBase - ySurf);
  float inBody = smoothstep(-0.65, 0.75, depth) * (1.0 - smoothstep(yBase - 0.6, yBase + 0.8, q.y)) * inX;

  // Subtle luminous limb halo just above the sunlit top crest.
  if (inX > 0.01 && depth <= 0.0 && depth > -9.0 && spanH > 3.0 && revFront > 0.05) {
    float halo = exp(depth / 2.8) * 0.085 * (1.0 - 0.75 * s7);
    float shadowHalo = 1.0 - 0.78 * lockDrop * smoothstep(lockX - 2.0, lockX + 6.0, q.x);
    whiteTone += halo * shadowHalo * inX * revFront * (1.0 - dropDim * 0.65);
  }

  if (inBody > 0.005 && spanH > 1.2 && revFront > 0.01) {
    float fracD = clamp(depth / max(1.0, spanH), 0.0, 1.0);
    float distBot = max(0.0, yBase - q.y);

    // Rich directional lighting: bright sunlit upper-left falling smoothly into deep halftone shadow.
    float uSpan = clamp((q.x - leftX) / plotW, 0.0, 1.0);
    float horizGrad = 1.0 - 0.20 * uSpan;
    float vertFall = mix(0.68, 0.17, pow(fracD, 0.62));

    // Organic, gently sweeping mineral/lunar strata (echoing Saturn bands + Mimas mottling).
    float tilt = matX * 0.045;
    float nBroad = fbm(vec2(matX * 0.011, (depth + tilt) * 0.018)) - 0.5;
    float nMacro = fbm(vec2(matX * 0.024 + 5.2, (depth - tilt * 0.5) * 0.036)) - 0.5;
    float nMid = vnoise(vec2(matX * 0.068 + 11.0, depth * 0.095)) - 0.5;
    float nFine = vnoise(vec2(matX * 0.19, depth * 0.23)) - 0.5;
    float warp = nBroad * 22.0 + nMacro * 9.5 + nMid * 3.0;
    float band1 = 0.5 + 0.5 * sin((depth + tilt * 0.6 + warp) * 0.42);
    float band2 = 0.5 + 0.5 * sin((depth - tilt * 0.3 + warp * 0.65) * 1.15 + nMacro * 3.2);
    float body = vertFall * (0.66 + 0.28 * pow(band1, 1.45) + 0.14 * band2) * horizGrad;
    // Broad sculpted lunar tonal pools (breaks up flatness without harsh striping).
    body *= 1.0 + nBroad * 0.34;
    // Tactile mineral micro-relief (stronger in lit crust, softly muted in deep shadow).
    body += (nFine * 0.19 + nMid * 0.14) * (0.42 + 0.58 * (1.0 - fracD));
    // Subtle dark regolith depressions.
    float pit = smoothstep(0.28, 0.44, nMid * 0.7 + nFine * 0.5);
    body *= 1.0 - 0.20 * pit * (1.0 - fracD * 0.55);

    // Crisp beveled upper crown: razor-bright sunlit arris, dark chamfer groove, warm shoulder.
    float arris = exp(-(depth * depth) / 1.9);
    float groove = bell((depth - mix(3.2, 2.6, narrow)) / 1.15);
    float shoulder = bell((depth - mix(6.0, 4.9, narrow)) / 2.6);
    float crown = arris * 0.96 - groove * 0.28 * (1.0 - s7 * 0.55) + shoulder * 0.24;
    body += crown * mix(1.0, 0.62, s7);

    // Soft bottom contact taper & delicate bounce rim right above the floor shelf.
    float botFade = smoothstep(0.0, 6.0, distBot);
    float botRim = bell((distBot - 0.8) / 1.1);
    body = body * (0.58 + 0.42 * botFade) + botRim * 0.13;

    // Sculpted left-facing machined bevel on the main 0 -> 71/1 cliff riser.
    float dx0 = q.x - leftX;
    if (dx0 >= -0.8 && dx0 < 24.0) {
      float cArris = exp(-max(0.0, dx0) / 1.15);
      float cFacet = bell((dx0 - 2.6) / 2.8);
      float cWrap = exp(-max(0.0, dx0) / 13.0) * 0.16;
      float vertMask = 1.0 - smoothstep(yBase - 6.0, yBase + 0.5, q.y);
      body += (cArris * 0.58 + cFacet * 0.30 + cWrap) * vertMask;
    }

    // Sculpted left-facing bevel on the 71 -> 104 riser (melts smoothly away as y0 -> yLock).
    float rise2H = max(0.0, y0 - yLock);
    float rise2Amt = smoothstep(1.0, 14.0, rise2H) * (1.0 - morph * 0.55);
    float dx2 = q.x - rise2X;
    if (rise2Amt > 0.01 && dx2 >= -9.0 && dx2 < 20.0) {
      float inRiserY = smoothstep(yLock - 1.0, yLock + 2.5, q.y) * (1.0 - smoothstep(y0 - 3.0, y0 + 8.0, q.y));
      if (dx2 >= -0.8) {
        float cArris = exp(-max(0.0, dx2) / 1.15);
        float cFacet = bell((dx2 - 2.3) / 2.6);
        body += (cArris * 0.56 + cFacet * 0.28) * inRiserY * rise2Amt;
      } else {
        float fillet = exp(dx2 / 4.2) * smoothstep(y0 - 2.0, y0 + 8.0, q.y) * (1.0 - smoothstep(y0 + 18.0, yBase, q.y));
        body *= 1.0 - 0.26 * fillet * rise2Amt;
      }
    }

    // Delicate recessed vertical panel joints marking non-kept steps (fade out as they squeeze).
    float jointVis = 1.0 - smoothstep(0.10, 0.86, morph);
    if (jointVis > 0.01) {
      float jFade = (1.0 - fracD * 0.65) * jointVis;
      for (int k = 1; k <= 6; k++) {
        if (uX[k] == lockX || uX[k] == rightX) continue;
        float djk = q.x - uX[k];
        if (abs(djk) < 3.2) {
          float cut = bell(djk / 0.78);
          float lip = bell((djk - 1.25) / 0.85);
          body *= 1.0 - (k == 2 ? 0.12 : 0.28) * cut * jFade;
          body += 0.08 * lip * jFade * (1.0 - fracD * 0.45);
        }
      }
    }

    // Crisp directional shadow cast by the overhead lock shutter (finite-sun penumbra).
    float fallD = max(0.0, q.y - yLock);
    float shadowEdgeX = lockX + fallD * 0.105;
    float penumbra = 2.4 + fallD * 0.05;
    float inShadow = smoothstep(shadowEdgeX - penumbra * 0.55, shadowEdgeX + penumbra, q.x) * lockDrop;
    // Extra close-range umbra directly under the shutter underside lip.
    float underShutter = smoothstep(lockX - 1.0, lockX + 3.0, q.x) * (1.0 - smoothstep(shBot, shBot + 19.0, q.y)) * lockDrop;
    // Keep the shadowed strata rich and clearly legible (so 81 remaining still reads strongly!).
    float crestKeep = mix(0.51, 0.70, arris);
    body *= mix(1.0, mix(crestKeep, 0.86, uDance.x), inShadow);
    body *= 1.0 - mix(0.22, 0.10, uDance.x) * underShutter * (1.0 - arris * 0.72);

    // Subtle right-edge fade on the remaining 81 slab so it sits naturally in space.
    float rEdge = 1.0 - smoothstep(rightX - 5.0, rightX + 0.8, q.x);
    body *= mix(0.76, 1.0, rEdge);

    // Crisp vertical lock seam trench at lockX descending to the floor.
    float dLock = q.x - lockX;
    if (abs(dLock) < 4.5 && lockDrop > 0.01) {
      float trench = bell(dLock / 1.05);
      float rightLip = bell((dLock - 1.65) / 0.9);
      body *= 1.0 - 0.56 * trench * lockDrop;
      body += 0.14 * rightLip * lockDrop * (1.0 - fracD * 0.5);
    }

    // Restrained Blood-red rim reflection on the broken wall just left of badX.
    float dropH = max(0.0, yBadHere - yLock);
    float dropAmt = smoothstep(2.0, 10.0, dropH) * badProg;
    if (dropAmt > 0.01) {
      float dBadLeft = badX - q.x;
      if (dBadLeft >= -0.8 && dBadLeft < 11.0 && q.y >= yLock - 1.5 && q.y <= yBadHere + 6.0) {
        float yMask = smoothstep(yLock - 1.5, yLock + 2.5, q.y) * (1.0 - smoothstep(yBadHere - 2.0, yBadHere + 6.0, q.y));
        redTone += exp(-max(0.0, dBadLeft) / 3.4) * yMask * dropAmt * 0.36;
      }
      // Crisp Blood-red impact crest along the lowered 81 balance edge below the breach.
      if (s7 > 0.05 && depth >= -0.8 && depth < 10.0) {
        float xKeep = 1.0 - smoothstep(rightX - 2.5, rightX + 0.5, q.x);
        float impact = exp(-(depth * depth) / 1.9) * 0.92 + exp(-max(0.0, depth) / 5.2) * 0.22;
        redTone += impact * s7 * dropAmt * xKeep;
        redHot += exp(-(depth * depth) / 1.0) * s7 * dropAmt * xKeep * 0.38;
        body *= 1.0 - 0.62 * exp(-max(0.0, depth) / 2.2) * s7 * dropAmt;
      }
    }

    // Mid-morph drain: dropped columns stay visibly connected as dimmed, thinning strata
    // (never snapping to empty black gaps) while softly squeezing out to width 0.
    if (dropDim > 0.004) {
      float nDrain = vnoise(vec2(q.x * 0.22, (q.y - morph * 36.0) * 0.14));
      float thin = mix(0.32, 0.62, smoothstep(0.25, 0.78, nDrain));
      body *= mix(1.0, mix(thin, 0.52, arris), dropDim);
    }

    // Luminous formation wave on initial scroll reveal.
    float wave = rev < 0.995 ? exp(-((q.x - frontX) / 13.0) * ((q.x - frontX) / 13.0)) * 0.38 : 0.0;
    body += wave * (0.35 + 0.65 * arris);

    whiteTone = max(whiteTone, max(0.0, body) * inBody * revFront);
    whiteHot = max(whiteHot, (arris * (1.0 - 0.58 * inShadow) + exp(-max(0.0, dx0) / 0.9) * 0.48) * inBody * revFront * (1.0 - dropDim * 0.8));
    occlude = max(occlude, inBody * revFront * (1.0 - dropDim * 0.35));
  }

  // ---- 3. Subtle reversible halftone dust sifting beneath closing dropped seams ----
  if (morphArc > 0.02) {
    float dropCol = (1.0 - keptMask) * smoothstep(leftX, leftX + 2.0, q.x) * (1.0 - smoothstep(rightX - 2.0, rightX, q.x));
    if (dropCol > 0.02 && q.y > yBase - 6.0 && q.y < yBase + 13.0) {
      float dustY = smoothstep(yBase - 6.0, yBase + 1.0, q.y) * (1.0 - smoothstep(yBase + 2.0, yBase + 13.0, q.y));
      float gDust = fallingGrain(q, 3.6, 14.0, morph * 40.0, 1.0, 9.0, 0.28, 0.78);
      whiteTone += gDust * 0.32 * morphArc * dropCol * dustY;
    }
  }

  // ---- 4. Heavy Armored Overhead Lock Shutter (Vacuum.ts bulkhead steel) ----
  if (lockDrop > 0.01) {
    float shLeft = lockX - mix(4.2, 3.2, narrow);
    float shRight = rightX + 1.5;
    float inShX = smoothstep(shLeft - 0.8, shLeft + 0.7, q.x) * (1.0 - smoothstep(shRight - 0.8, shRight + 0.8, q.x));
    float inShY = smoothstep(shTop - 0.75, shTop + 0.65, q.y) * (1.0 - smoothstep(shBot - 0.65, shBot + 0.75, q.y));
    float inSh = inShX * inShY * dropEase;
    if (inSh > 0.005) {
      float v = q.y - shTop;
      float uBeam = clamp((q.x - shLeft) / max(1.0, shRight - shLeft), 0.0, 1.0);
      float steel = (0.30 + 0.44 * bell((v - shThick * 0.24) / (shThick * 0.21))) * (1.0 - 0.20 * uBeam);
      // Deep horizontal recessed channel along the armored rail.
      float chan = bell((v - shThick * 0.58) / (shThick * 0.14));
      steel *= 1.0 - 0.72 * chan;
      // Vertical bulkhead panel ribs anchored rigidly to lockX.
      float ribSpan = mix(56.0, 42.0, narrow);
      float ribPhase = abs(fract((q.x - lockX) / ribSpan + 0.5) - 0.5) * ribSpan;
      if (ribPhase < 1.05 && q.x > lockX + 10.0 && q.x < shRight - 6.0) steel *= 0.26;
      // Crisp bright top rim & subtle bounce-lit underside lip.
      float topLip = exp(-v / 1.15);
      float botLip = exp(-(shThick - v) / 1.15);
      steel = max(steel, topLip * 0.96);
      steel += botLip * 0.30;
      // Sunlit left leading chamfer + crisp machined right end-cap.
      float leftRim = exp(-max(0.0, q.x - shLeft) / 1.45);
      float rightCap = exp(-max(0.0, shRight - q.x) / 1.4);
      steel += leftRim * 0.46;
      if (shRight - q.x < 4.5) steel = mix(steel * 0.55, 0.48, rightCap);
      // Locking clasp shoulder & countersunk pin at lockX.
      float claspW = mix(8.2, 6.0, narrow);
      float dClasp = q.x - (lockX + mix(3.4, 2.3, narrow));
      if (abs(dClasp) < claspW) {
        steel = mix(steel, steel * 1.24 + 0.14, 1.0 - smoothstep(2.0, claspW, abs(dClasp)));
        float pinR = length(vec2(dClasp, v - shThick * 0.52));
        float pr = mix(2.9, 2.2, narrow);
        if (pinR < pr) steel = pinR < pr * 0.48 ? 1.0 : 0.04;
      }
      // Whisper of reflected Blood-red light kissing the shutter's underside over the breach.
      float breachBounce = smoothstep(badX - 4.0, badX + 12.0, q.x) * (1.0 - smoothstep(rightX - 18.0, rightX + 2.0, q.x)) * botLip * badProg;
      if (breachBounce > 0.01) {
        redTone = max(redTone, breachBounce * 0.22);
        steel *= 1.0 - 0.18 * breachBounce;
      }
      whiteTone = mix(whiteTone, steel, inSh);
      whiteHot = max(whiteHot, (topLip * 0.8 + leftRim * 0.35) * inSh);
      occlude = max(occlude, inSh);
    }

    // Vertical locking bolt tooth seating the shutter onto (lockX, yLock).
    float boltW = mix(2.4, 1.8, narrow);
    float inBoltX = 1.0 - smoothstep(boltW - 0.35, boltW + 0.7, abs(q.x - lockX));
    float inBoltY = smoothstep(shBot - 0.8, shBot + 0.5, q.y) * (1.0 - smoothstep(yLock - 0.5, yLock + 2.5, q.y));
    float inBolt = inBoltX * inBoltY * dropEase;
    if (inBolt > 0.005) {
      float bLit = 0.22 + 0.76 * bell((q.x - (lockX - 0.85)) / 1.1);
      whiteTone = mix(whiteTone, bLit, inBolt);
      occlude = max(occlude, inBolt);
    }

    if (inShX > 0.01 && q.y < shTop && q.y > shTop - 5.0) {
      whiteTone += 0.06 * exp((q.y - shTop) / 1.9) * inShX * dropEase;
    }
  }

  // ---- 5. Illegal Withdrawal: Dark Sheared Void with Sparse Falling Blood-Red Grain ----
  float dropH = max(0.0, yBad - yLock);
  if (dropH > 1.0 && badProg > 0.005) {
    float badRight = rev >= 0.999 ? rightX : mix(badX, rightX, badProg);
    float breachW = max(1.0, rightX - badX);
    float fracJit = (vnoise(vec2(q.y * 0.36, 12.4)) - 0.5) * 1.1;

    // Open-ended on the right (no closed box wall): grains pour down and fade into space.
    float inBreachX = smoothstep(badX + fracJit - 0.9, badX + fracJit + 1.2, q.x)
                    * (1.0 - smoothstep(badRight - 14.0, badRight + 10.0, q.x));
    float inBreachY = smoothstep(yLock - 0.8, yLock + 1.6, q.y)
                    * (1.0 - smoothstep(yBad - 1.2, yBad + 1.4, q.y));
    float inBreach = inBreachX * inBreachY * badProg;

    if (inBreach > 0.003) {
      float by = clamp((q.y - yLock) / max(1.0, dropH), 0.0, 1.0);
      float bx = clamp((q.x - badX) / breachW, 0.0, 1.0);

      // Keep the cavity predominantly airy near-black so individual falling grains pop cleanly.
      float topShelf = exp(-max(0.0, q.y - yLock) / 7.5);
      float leftGlow = exp(-max(0.0, q.x - badX) / 11.0);
      float botMist = exp(-max(0.0, yBad - q.y) / 6.0) * 0.14;
      float rightFade = 1.0 - smoothstep(0.66, 1.02, bx);
      float haze = (0.02 + 0.20 * topShelf + 0.18 * leftGlow + botMist) * (0.4 + 0.6 * rightFade);

      // Crumbling ragged underside of the sheared top fracture (grain breaking loose).
      float crumbleH = mix(15.0, 10.0, narrow) * clamp(dropH / 40.0, 0.5, 1.0);
      float crumble = (1.0 - smoothstep(0.0, crumbleH, q.y - yLock))
                    * pow(vnoise(vec2(q.x * 0.34, (q.y - t * 6.0) * 0.17)), 1.75);
      // Subtle grain sloughing inward off the sheared vertical cliff at badX.
      float cliffShed = exp(-max(0.0, q.x - badX) / mix(7.5, 5.5, narrow))
                      * pow(vnoise(vec2(q.x * 0.42, (q.y - t * 14.0) * 0.14)), 1.65) * 0.46;

      // Organic pour-stream envelope across x (clumps grains into natural pouring ribbons).
      float ribbon = 0.26 + 0.74 * pow(vnoise(vec2(q.x * mix(0.052, 0.088, narrow) + 3.1, 1.7)), 1.3);
      ribbon = mix(ribbon, 1.0, leftGlow * 0.7);
      // Slightly richer tear density near the top fracture, thinning gracefully as grains accelerate down.
      float topFeed = 1.0 + 0.48 * exp(-max(0.0, q.y - yLock) / mix(26.0, 18.0, narrow));

      // Three crisp, sparse vertical grain streams with legible upward motion tails.
      float cs = mix(1.0, 0.86, narrow);
      float g1 = fallingGrain(q, 5.4 * cs, 26.0, t, 18.0, 1.0, clamp((0.40 * ribbon + 0.08) * topFeed, 0.0, 0.85), 1.12 * cs);
      float g2 = fallingGrain(q + vec2(2.3, 9.1), 4.0 * cs, 19.5, t, 29.0, 2.0, clamp((0.30 * ribbon + 0.05) * topFeed, 0.0, 0.8), 0.96 * cs);
      float g3 = fallingGrain(q + vec2(1.1, -6.4), 7.0 * cs, 36.0, t, 42.0, 3.0, clamp(0.20 * ribbon * topFeed, 0.0, 0.7), 0.92 * cs);
      float vertEnv = mix(1.12, 0.58, by * 0.7);
      float grains = (g1 * 0.74 + g2 * 0.68 + g3 * 0.56) * vertEnv;

      float cavity = haze + crumble * 0.44 + cliffShed + grains;
      redTone = max(redTone, cavity * inBreach);
      redHot = max(redHot, clamp((grains - 0.56) * 0.5, 0.0, 0.42) * inBreach);
      occlude = max(occlude, smoothstep(0.05, 0.28, cavity) * inBreach * 0.9);
    }

    // Crisp sheared left vertical fracture rim at x = badX (from yLock to yBad).
    float dShearX = q.x - (badX + fracJit * 0.55);
    if (abs(dShearX) < 3.6 && q.y >= yLock - 1.2 && q.y <= yBad + 1.5) {
      float yS = smoothstep(yLock - 1.2, yLock + 0.8, q.y) * (1.0 - smoothstep(yBad - 0.8, yBad + 1.5, q.y));
      float tear = 0.76 + 0.32 * vnoise(vec2(q.y * 0.52, 7.1));
      float rim = exp(-(dShearX * dShearX) / 1.45) * tear * yS * badProg;
      redTone = max(redTone, rim * 1.04);
      redHot = max(redHot, rim * 0.42);
      occlude = max(occlude, rim);
    }

    // Delicate ragged top ghost fracture line at y = yLock (where balance should have stayed).
    float dTopS = q.y - yLock;
    if (abs(dTopS) < 2.6 && q.x >= badX - 0.8 && q.x <= badRight + 2.0) {
      float xS = smoothstep(badX - 0.8, badX + 2.0, q.x) * (1.0 - smoothstep(badRight - 12.0, badRight + 2.0, q.x));
      float tear = smoothstep(0.26, 0.68, vnoise(vec2(q.x * mix(0.28, 0.42, narrow), 19.3)));
      float speck = 0.55 + 0.45 * vnoise(vec2(q.x * 0.9, 4.7));
      float line = exp(-(dTopS * dTopS) / 1.15) * (0.22 + 0.78 * tear) * speck * xS * badProg;
      redTone = max(redTone, line * 0.84);
      redHot = max(redHot, line * 0.24);
    }

    // Crisp Blood-red bottom landing rim when yBad reaches yBase ("what matters"), plus sparse spilling motes.
    float emptyFloor = smoothstep(yBase - 14.0, yBase - 1.0, yBad);
    if (emptyFloor > 0.01 && q.x >= badX - 0.8 && q.x <= badRight + 3.0) {
      float dBotS = q.y - yBad;
      if (abs(dBotS) < 3.2) {
        float xS = smoothstep(badX - 0.8, badX + 2.0, q.x) * (1.0 - smoothstep(badRight - 2.0, badRight + 3.0, q.x));
        float rim = exp(-(dBotS * dBotS) / 1.4) * xS * badProg * emptyFloor;
        redTone = max(redTone, rim * 0.92);
        redHot = max(redHot, rim * 0.34);
        whiteTone *= 1.0 - 0.75 * rim;
      }
      if (q.y > yBase + 0.5 && q.y < yBase + 12.0) {
        float spillFade = (1.0 - smoothstep(yBase + 0.5, yBase + 12.0, q.y))
                        * smoothstep(badX + 2.0, badX + 14.0, q.x)
                        * (1.0 - smoothstep(badRight - 22.0, badRight - 2.0, q.x));
        float gSpill = fallingGrain(q + vec2(3.2, 0.0), 5.6, 22.0, t, 24.0, 5.0, 0.18, 0.78);
        redTone = max(redTone, gSpill * 0.52 * spillFade * badProg * emptyFloor);
      }
    }
  }

  // ---- Quantize onto crisp anti-aliased staggered square halftone screen ----
  whiteTone = clamp(whiteTone * edgeFade, 0.0, 1.3);
  redTone = clamp(redTone * edgeFade, 0.0, 1.25);

  vec2 aa = max(fwidth(xy), vec2(0.001));
  vec2 d = abs(p - at);
  float grainMul = 1.0 + 0.16 * cellGrain;

  float kw = uDance.x;
  float wLift = mix(whiteTone, pow(max(whiteTone, 0.0), 0.72) * 1.28, kw);
  float rLift = mix(redTone, pow(max(redTone, 0.0), 0.78) * 1.22, kw);
  float wSz = wLift > 0.014 ? min(1.08 + 0.18 * kw, sqrt(wLift * grainMul) * (1.0 + 0.18 * kw)) : 0.0;
  float rSz = rLift > 0.014 ? min(1.06 + 0.18 * kw, sqrt(rLift * grainMul) * (1.0 + 0.18 * kw)) : 0.0;

  vec2 wCov = clamp((0.5 * wSz - d) / aa + 0.5, vec2(0.0), min(vec2(1.0), vec2(wSz) / aa));
  vec2 rCov = clamp((0.5 * rSz - d) / aa + 0.5, vec2(0.0), min(vec2(1.0), vec2(rSz) / aa));
  float aaR = max(aa.x, aa.y);
  float dist = length(d);
  float wRound = clamp((0.58 * wSz - dist) / aaR + 0.5, 0.0, 1.0);
  float rRound = clamp((0.58 * rSz - dist) / aaR + 0.5, 0.0, 1.0);

  float wShape = mix(wCov.x * wCov.y, wRound, kw);
  float rShape = mix(rCov.x * rCov.y, rRound, kw);
  float wInk = mix(wShape, 1.0, smoothstep(0.97 - 0.14 * kw, 1.1, wSz)) * min(1.0, whiteTone * (3.0 + kw * 0.8));
  float rInk = mix(rShape, 1.0, smoothstep(0.98 - 0.14 * kw, 1.1, rSz)) * min(1.0, redTone * (3.0 + kw * 0.8));

  vec3 paperCol = mix(vec3(0.935, 0.927, 0.902), vec3(1.0, 0.996, 0.988), clamp(whiteHot, 0.0, 1.0));
  vec3 redCol = mix(vec3(0.92, 0.14, 0.24), vec3(1.0, 0.30, 0.38), clamp(redHot, 0.0, 1.0));
  if (kw > 0.01) {
    float vFrac = clamp((q.y - yLock) / max(1.0, yBase - yLock), 0.0, 1.0);
    float inLockBar = smoothstep(lockX - 4.0, lockX, q.x) * (1.0 - smoothstep(shBot - 1.5, shBot + 1.5, q.y)) * smoothstep(shTop - 2.0, shTop + 1.0, q.y) * lockDrop;
    float inLocked = smoothstep(lockX - 3.0, lockX + 3.0, q.x) * lockDrop;
    vec3 peachPink = mix(vec3(1.0, 0.88, 0.93), vec3(1.0, 0.76, 0.86), vFrac);
    vec3 lavSky = mix(vec3(0.84, 0.74, 1.0), vec3(0.68, 0.88, 1.0), vFrac * 0.85);
    vec3 parfait = mix(peachPink, lavSky, inLocked * 0.82);
    parfait = mix(parfait, vec3(1.0, 0.98, 0.92), clamp(whiteHot * 0.9 + 0.16 * smoothstep(0.7, 1.0, whiteTone), 0.0, 1.0));
    vec3 goldBar = mix(vec3(1.0, 0.82, 0.48), vec3(1.0, 0.96, 0.76), clamp(wLift * 0.75 + whiteHot * 0.45, 0.0, 1.0));
    vec3 kPaper = mix(parfait, goldBar, inLockBar);
    vec3 kRed = mix(vec3(1.0, 0.36, 0.60), vec3(1.0, 0.92, 0.66), clamp(redHot * 0.95 + (1.0 - smoothstep(0.0, 1.0, hash21(ivec2(at) + 77))) * 0.28, 0.0, 1.0));
    paperCol = mix(paperCol, kPaper, kw);
    redCol = mix(redCol, kRed, kw);
  }

  vec3 col = paperCol * wInk * (1.0 - rInk) + redCol * rInk;
  float alpha = clamp(wInk * (1.0 - rInk) + rInk, 0.0, 1.0);

  // ---- 6. Crisp Blood-red 4-point endpoint spark at (rightX, yBad) (Comet.ts idiom) ----
  if (endProg > 0.01) {
    vec2 sp = vPos - vec2(rightX, yBad);
    float sr = length(sp);
    if (sr < 12.0) {
      float u45 = abs(sp.x + sp.y) * 0.7071;
      float v45 = abs(sp.y - sp.x) * 0.7071;
      float ray = min(u45, v45);
      float arm = exp(-ray * 2.15) * exp(-sr / mix(5.4, 4.4, narrow));
      float core = exp(-(sr * sr) / mix(3.6, 2.7, narrow));
      float halo = exp(-sr / 4.8) * 0.22;
      float spBoost = 1.0 + uDance.y * 0.7 * uDance.w;
      float spark = clamp((arm * 0.9 + core * 1.15 + halo) * endProg * spBoost, 0.0, 1.0);
      vec3 darkSp = mix(vec3(0.98, 0.18, 0.29), vec3(1.0, 0.74, 0.78), clamp(core * 0.85, 0.0, 1.0));
      vec3 kSp = mix(vec3(1.0, 0.52, 0.70), vec3(1.0, 0.95, 0.76), clamp(core * 0.9 + 0.2, 0.0, 1.0));
      vec3 sparkCol = mix(darkSp, kSp, kw);
      col = col * (1.0 - spark) + sparkCol * spark;
      alpha = clamp(alpha + spark * (1.0 - alpha), 0.0, 1.0);
    }
  }

  // ---- 7. Sparse crisp stray stars in the dark void behind the monolith ----
  float skyEdge = smoothstep(0.0, 18.0, vPos.x) * (1.0 - smoothstep(uSize.x - 16.0, uSize.x, vPos.x))
                * smoothstep(0.0, 10.0, vPos.y) * (1.0 - smoothstep(yBase - 14.0, yBase + 14.0, vPos.y));
  if (skyEdge > 0.01 && occlude < 0.82 && baseRev > 0.01) {
    float cell = mix(36.0, 32.0, narrow);
    vec2 sc = floor(vPos / cell);
    ivec2 sci = ivec2(sc);
    float rKeep = hash21(sci + ivec2(301, 77));
    if (rKeep < 0.42) {
      float rx = 0.14 + 0.72 * hash21(sci + ivec2(19, 411));
      float ry = 0.14 + 0.72 * hash21(sci + ivec2(523, 83));
      float rSize = hash21(sci + ivec2(887, 13));
      float rPhase = hash21(sci + ivec2(41, 991)) * 6.28318;
      vec2 starPos = (sc + vec2(rx, ry)) * cell;
      vec2 ds = abs(vPos - starPos);
      float rad = mix(0.45, 0.38, narrow) + pow(rSize, 3.8) * mix(0.84, 0.58, narrow);
      float twinkle = 0.68 + 0.24 * sin(rPhase + t * (0.65 + rSize * 0.75));
      float sqDot = 1.0 - smoothstep(rad - 0.12, rad + 0.32, max(ds.x, ds.y));
      float cross = 0.0;
      if (rSize > 0.85) {
        float armLen = mix(4.6, 3.0, narrow);
        float cx = (1.0 - smoothstep(0.08, 0.52, ds.y)) * (1.0 - smoothstep(0.5, armLen, ds.x));
        float cy = (1.0 - smoothstep(0.08, 0.52, ds.x)) * (1.0 - smoothstep(0.5, armLen, ds.y));
        cross = max(cx, cy) * 0.54;
      }
      // Keep stars clear of the "locked" label and quiet inside the open red breach.
      float breachQuiet = 1.0 - 0.72 * smoothstep(badX - 4.0, badX + 8.0, vPos.x) * smoothstep(yLock - 2.0, yLock + 6.0, vPos.y) * badProg;
      float lockLblY = yLock - mix(26.0, 21.0, narrow) - 4.0;
      float lblQuiet = 1.0 - 0.92 * smoothstep(lockX - 2.0, lockX + 4.0, starPos.x)
                     * (1.0 - smoothstep(lockX + mix(58.0, 46.0, narrow), lockX + mix(68.0, 56.0, narrow), starPos.x))
                     * smoothstep(lockLblY - 12.0, lockLblY - 6.0, starPos.y)
                     * (1.0 - smoothstep(lockLblY + 6.0, lockLblY + 12.0, starPos.y));
      float sAlpha = clamp((sqDot + cross) * (0.34 + 0.54 * rSize) * twinkle * skyEdge * baseRev * (1.0 - occlude) * breachQuiet * lblQuiet, 0.0, 1.0);
      vec3 kStar = rSize > 0.66 ? vec3(1.0, 0.90, 0.64) : rSize > 0.33 ? vec3(1.0, 0.77, 0.84) : vec3(0.80, 0.72, 1.0);
      vec3 sCol = mix(vec3(0.95, 0.94, 0.91), kStar, kw);
      col = col + sCol * sAlpha * (1.0 - alpha);
      alpha = clamp(alpha + sAlpha * (1.0 - alpha), 0.0, 1.0);
    }
  }

  fragColor = vec4(col, alpha);
}
`

function compileShader(gl: WebGL2RenderingContext, type: number, src: string) {
  const sh = gl.createShader(type)
  if (!sh) return null
  gl.shaderSource(sh, src)
  gl.compileShader(sh)
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh)
    return null
  }
  return sh
}

function createGlRenderer(canvas: HTMLCanvasElement): GlRenderer | null {
  const gl = canvas.getContext("webgl2", {
    alpha: true,
    premultipliedAlpha: true,
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: "low-power",
    preserveDrawingBuffer: true,
  })
  if (!gl) return null
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT)
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG)
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs)
    if (fs) gl.deleteShader(fs)
    return null
  }
  const program = gl.createProgram()
  if (!program) {
    gl.deleteShader(vs)
    gl.deleteShader(fs)
    return null
  }
  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)
  gl.deleteShader(vs)
  gl.deleteShader(fs)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program)
    return null
  }
  const vao = gl.createVertexArray()
  return {
    kind: "gl",
    gl,
    program,
    vao,
    lost: false,
    u: {
      size: gl.getUniformLocation(program, "uSize"),
      pitch: gl.getUniformLocation(program, "uPitch"),
      x: gl.getUniformLocation(program, "uX"),
      y: gl.getUniformLocation(program, "uY"),
      state: gl.getUniformLocation(program, "uState"),
      shutter: gl.getUniformLocation(program, "uShutter"),
      meta: gl.getUniformLocation(program, "uMeta"),
      dance: gl.getUniformLocation(program, "uDance"),
    },
  }
}

// Lightweight staggered-halftone 2D fallback used only if WebGL2 is unavailable.
function paintFallback(
  c: CanvasRenderingContext2D,
  g: Layout,
  xb: Float32Array,
  frontX: number,
  lockX: number,
  y0: number,
  yLock: number,
  yBad: number,
  yBase: number,
  lockDrop: number,
  badProg: number,
  kawaii: boolean,
) {
  const sx = c.canvas.width / g.w, sy = c.canvas.height / g.h
  c.setTransform(sx, 0, 0, sy, 0, 0)
  c.clearRect(0, 0, g.w, g.h)
  const left = xb[0]!, rise2 = xb[2]!, badX = xb[7]!, right = xb[8]!
  const step = g.narrow ? 2.1 : 2.3
  const cellHash = (ox: number, oy: number, salt: number) => {
    let h = Math.imul(Math.round((ox / step) * 2) + 16384, 73856093) ^ Math.imul(Math.round(oy / step) + 16384, 19349663) ^ Math.imul(salt + 401, 83492791)
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b)
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296
  }
  c.fillStyle = kawaii ? KAWAII.pinkSoft : paper
  c.globalAlpha = .36
  c.fillRect(g.left - g.stub, yBase, g.right - g.left + g.stub, 1)
  c.globalAlpha = 1
  c.save()
  c.translate(g.w / 2, g.h / 2)
  screen(c, g.w / 2, g.h / 2, (ox, oy) => {
    const x = ox + g.w / 2, y = oy + g.h / 2
    if (x < left || x > right || y > yBase) return 0
    const yt = x < rise2 ? y0 : x < badX ? yLock : yBad
    if (y < yt) {
      if (lockDrop > .1 && x >= lockX - 2 && y >= yLock - g.shutterGap - g.shutterThick && y <= yLock - g.shutterGap) {
        return (.42 + .5 * Math.exp(-(y - (yLock - g.shutterGap - g.shutterThick)) / 2)) * lockDrop
      }
      return 0
    }
    if (x > frontX || yt >= yBase) return 0
    const d = y - yt, h = Math.max(1, yBase - yt)
    let tone = mix(.72, .18, Math.pow(d / h, .68)) + Math.exp(-d / 2) * .6 + (cellHash(ox, oy, 0) - .5) * .12
    if (x >= lockX) tone *= mix(1, .52, lockDrop)
    return clamp(tone)
  }, step)
  if (badProg > .05 && yBad > yLock + 1) {
    c.fillStyle = kawaii ? KAWAII.pinkHot : RED
    screen(c, g.w / 2, g.h / 2, (ox, oy) => {
      const x = ox + g.w / 2, y = oy + g.h / 2
      if (x < badX || x > Math.min(right, frontX) || y < yLock || y > yBad) return 0
      const edge = Math.exp(-(x - badX) / 4.5) + Math.exp(-(y - yLock) / 5.5) * .65
      const mote = cellHash(ox, oy, 1) > .72 ? cellHash(ox, oy, 2) * .6 : 0
      return clamp((edge + mote) * badProg)
    }, step)
  }
  c.restore()
  if (badProg > .5) {
    if (kawaii) kawaiiSparkle(c, right, yBad, g.narrow ? 6 : 8, KAWAII.gold)
    else { c.fillStyle = RED; disc(c, right, yBad, g.narrow ? 2.4 : 3) }
  }
}

function setVis(el: SVGElement | HTMLElement | null, alpha: number) {
  if (!el) return
  if (alpha <= .004) {
    el.style.opacity = "0"
    el.style.visibility = "hidden"
  } else {
    el.style.visibility = ""
    el.style.opacity = alpha >= .996 ? "1" : alpha.toFixed(3)
  }
}

const code = `${examples.vault}\n\n${examples.vaultTest}`.split("\n").map((line, i) => ({
  id: `vault-${i}`, code: line,
  mark: line.includes(".Withdraw(n)") ? ".Withdraw(n)" : line.includes("random.draw") ? "random.draw<Action>()" : undefined,
  note: line.includes(".Withdraw(n)") ? "missing lock check" : undefined,
  tone: "warn" as const,
}))

function snapshot(s: ReturnType<typeof initial>) {
  return {mode: s.mode, index: s.index, small: !!s.target,
    failure: s.index !== LAST || s.rev < .935 ? "" : s.spring.x < .5 ? "81 < 104" : "0 < 1"}
}

/** How many actions of the current case the reveal has reached. */
function printed(s: ReturnType<typeof initial>) {
  return Math.min(histories[s.index]!.steps.length, Math.ceil(s.rev * histories[s.index]!.steps.length))
}

export function Shrinking() {
  const sim = useRef(initial()).current
  const [ui, setUi] = useState(() => snapshot(sim))
  const [fallback, setFallback] = useState(false)
  const {mode, index, small, failure} = ui
  const shown = useRef(ui), armed = useRef(false), near = useRef(false)
  // The controls answer at once, even while the picture is offscreen and its clock sleeps.
  function sync() {
    const next = snapshot(sim), old = shown.current
    if (old.index === next.index && old.mode === next.mode && old.small === next.small && old.failure === next.failure) return false
    shown.current = next
    setUi(next)
    return old.index !== next.index
  }
  const {steps} = histories[index]!
  const narrow = useNarrowSim()
  const L = narrow ? SMALL : WIDE

  function show(view: View) {
    sim.mode = "idle"
    sim.next = sim.index === LAST ? -1 : LAST
    sim.target = Number(view === "smallest")
    sync()
    clockRef.current?.wake()
  }

  function toggle() {
    if (sim.mode === "playing") sim.mode = "paused"
    else {
      if (sim.mode !== "paused") sim.next = 0
      if (!reducedMotion()) { unlockStreamSfx(); armed.current = true }
      sim.mode = "playing"
    }
    sync()
    clockRef.current?.wake()
  }

  const stageRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const lockTextRef = useRef<SVGTextElement>(null)
  const zeroRef = useRef<SVGTextElement>(null)
  const val0Ref = useRef<SwapRefs>({a: null, b: null})
  const val0GroupRef = useRef<SVGGElement>(null)
  const val2Ref = useRef<SVGTextElement>(null)
  const valEndGroupRef = useRef<SVGGElement>(null)
  const valEndRef = useRef<SwapRefs>({a: null, b: null})
  const stepRefs = useRef<StepRefs[]>(Array.from({length: MAX_STEPS}, () => ({group: null, a: null, b: null})))
  const layoutRef = useRef(L)
  layoutRef.current = L
  const clockRef = useRef<SimClock | null>(null)
  const rendererRef = useRef<Renderer | null>(null)
  const boundsRef = useRef(new Float32Array(MAX_STEPS + 1))

  const paintRef = useRef<() => void>(() => {})
  paintRef.current = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const g = L
    const reduced = reducedMotion()
    const {steps, lock} = histories[sim.index]!
    const last = sim.index === LAST
    const rev = sim.rev
    const u = clamp(sim.spring.x)
    const open = 1 - u
    if (stageRef.current) stageRef.current.style.opacity = String(smooth(sim.opacity))

    // Kept steps stay at weight 1 while dropped steps squeeze smoothly to 0 along the same spring.
    const plotW = g.right - g.left
    const totalWeight = last ? 3 + 5 * open : steps.length
    const xb = boundsRef.current
    let cursorX = g.left
    for (let i = 0; i < steps.length; i++) {
      xb[i] = cursorX
      cursorX += (steps[i]!.kept ? 1 : open) / totalWeight * plotW
    }
    xb.fill(g.right, steps.length)

    const plotH = g.bottom - g.top
    const yAt = (h: number) => g.bottom - h * plotH
    const kawaii = isKawaii()
    const d = reduced ? REST_DANCE : sampleDance()
    const dg = d.active ? d.gain : 0
    const yBase = g.bottom
    const dy0 = d.active ? -(d.kick * 13 + Math.sin(d.beatPos * Math.PI) * 7.5) * dg : 0
    const dyLock = d.active ? -(d.snare * 15 + Math.sin(d.beatPos * Math.PI + 1.1) * 8.5) * dg : 0
    const dyBad = d.active ? -(d.kick * 9 + d.bounce * 4) * dg * (1 - u * 0.65) : 0
    // In all five passing tapes the balance stays at its first level.
    const first = steps[0]?.balance ?? 0
    const y0 = first ? Math.max(g.top - 18, yAt(mix(first / MAX_FOUND, SMALL_TOP, u)) + dy0) : yBase
    const yLock = last ? Math.max(g.top - 18, yAt(mix(1, SMALL_TOP, u)) + dyLock) : y0
    const yBad = last ? Math.min(yBase, yAt(mix(steps[7]!.balance / MAX_FOUND, 0, u)) + dyBad) : yLock
    const lift = (d.snare * (8 + 20 * dg) + d.bounce * 5.5 * dg)
    const shGap = g.shutterGap + Math.min(lift, yLock - g.lockLabelGap - 13)
    const lockX = xb[lock] ?? g.right
    const badX = xb[7]!
    const startX = g.left - g.stub

    const done = rev >= .9995
    const frontX = done ? g.right + 48 : mix(startX - 24, g.right + 42, rev + .17 * rev * (1 - rev))
    const lockDrop = lock < 0 ? 0 : done ? 1 : smooth((frontX - (lockX - 18)) / Math.max(48, plotW * .16))
    const badProg = !last ? 0 : done ? 1 : smooth((frontX - (badX - 10)) / Math.max(36, (g.right - badX) * .85))
    const endProg = !last ? 0 : done ? 1 : smooth((frontX - (g.right - 20)) / 36)
    const baseAlpha = done ? 1 : smooth(rev / .16)
    // Render staggered square halftone landscape via WebGL2 (zero per-frame allocations).
    let renderer = rendererRef.current
    // Compiling the shader takes a while. Wait until the reader is close.
    if (!renderer && near.current) {
      renderer = fallback ? null : createGlRenderer(canvas)
      if (!renderer) {
        const ctx = canvas.getContext("2d")
        if (ctx) renderer = {kind: "2d", ctx}
        else {
          renderer = {kind: "none"}
          if (!fallback) setFallback(true)
        }
      }
      rendererRef.current = renderer
    }
    if (renderer?.kind === "gl") {
      if (!renderer.lost && !renderer.gl.isContextLost()) {
        const {gl, program, vao, u: loc} = renderer
        gl.viewport(0, 0, canvas.width, canvas.height)
        gl.useProgram(program)
        if (vao) gl.bindVertexArray(vao)
        gl.uniform2f(loc.size, g.w, g.h)
        gl.uniform1f(loc.pitch, g.pitch)
        gl.uniform1fv(loc.x, xb)
        gl.uniform4f(loc.y, y0, yLock, yBad, yBase)
        const drift = last && sim.next < 0 && !reduced && (sim.mode === "playing" || sim.mode === "paused")
          ? Math.min(0, sim.elapsed - SHRINK) : 0
        gl.uniform4f(loc.state, u, frontX, lockDrop, STILL_TIME + drift + (d.active ? d.beatPos * dg : 0))
        gl.uniform4f(loc.shutter, shGap, g.shutterThick, startX, rev)
        gl.uniform4f(loc.meta, g.narrow ? 1 : 0, badProg, endProg, lockX)
        gl.uniform4f(loc.dance, kawaii ? 1 : 0, d.kick, d.snare, dg)
        gl.drawArrays(gl.TRIANGLES, 0, 3)
      }
    } else if (renderer?.kind === "2d") {
      paintFallback(renderer.ctx, g, xb, frontX, lockX, y0, yLock, yBad, yBase, lockDrop, badProg, kawaii)
    }

    // Synchronize SVG typography with zero React re-renders.
    // Disjoint crossing [0.48, 0.52] guarantees old and new text are never both legible.
    const oldV = reduced ? (u < .5 ? 1 : 0) : clamp((.48 - u) / .3)
    const newV = reduced ? (u < .5 ? 0 : 1) : clamp((u - .52) / .3)
    const dropV = reduced ? (u < .5 ? 1 : 0) : Math.pow(clamp(1 - u / .36), 1.35)

    setVis(zeroRef.current, baseAlpha * .92)
    if (zeroRef.current) zeroRef.current.style.transform = `translate3d(${(startX - (g.narrow ? 6 : 8)).toFixed(2)}px,${(yBase + 3.8).toFixed(2)}px,0)`

    const dropEase = 1 - Math.pow(1 - lockDrop, 3)
    const lockLabelLift = (1 - dropEase) * (g.narrow ? 8 : 11)
    setVis(lockTextRef.current, lockDrop)
    if (lockTextRef.current) {
      const shLiftExtra = shGap - g.shutterGap
      lockTextRef.current.style.transform = `translate3d(${(lockX + (g.narrow ? 6 : 10)).toFixed(2)}px,${Math.max(12, yLock - g.lockLabelGap - lockLabelLift - shLiftExtra).toFixed(2)}px,0)`
    }

    const cx0 = (xb[0]! + xb[1]!) * .5
    const rev0 = done ? 1 : smooth((frontX - xb[0]!) / 42)
    if (val0GroupRef.current) val0GroupRef.current.style.transform = `translate3d(${cx0.toFixed(2)}px,${(y0 - g.valOffset).toFixed(2)}px,0)`
    setVis(val0Ref.current.a, first ? oldV * rev0 : 0)
    setVis(val0Ref.current.b, newV * rev0)

    const rawCx2 = (xb[2]! + xb[3]!) * .5
    const cx2 = g.narrow ? Math.min(rawCx2, lockX - 20) : rawCx2
    const rev2 = done ? 1 : smooth((frontX - xb[2]! + 6) / 42)
    if (val2Ref.current) val2Ref.current.style.transform = `translate3d(${cx2.toFixed(2)}px,${(yLock - g.valOffset).toFixed(2)}px,0)`
    setVis(val2Ref.current, last ? dropV * rev2 : 0)

    if (valEndGroupRef.current) {
      valEndGroupRef.current.style.transform = `translate3d(${(g.right + (g.narrow ? 9 : 12)).toFixed(2)}px,${(yBad + 4.2).toFixed(2)}px,0)`
    }
    setVis(valEndRef.current.a, oldV * endProg)
    setVis(valEndRef.current.b, newV * endProg)

    for (let i = 0; i < steps.length; i++) {
      const step = steps[i]!
      const ref = stepRefs.current[i]!
      const a = xb[i]!, b = xb[i + 1]!, w = b - a
      const cx = (a + b) * .5
      const sRev = done ? 1
        : i === 0 ? rev0
        : step.bad ? badProg
        : smooth((frontX - a + w * .15) / Math.max(24, w * .65))
      if (ref.group) {
        ref.group.style.transform = `translate3d(${cx.toFixed(2)}px,0,0)`
        setVis(ref.group, step.kept ? sRev : dropV * sRev)
      }
      if (step.kept && step.from !== step.to) {
        setVis(ref.a, oldV)
        setVis(ref.b, newV)
      }
    }
  }

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const syncSize = () => {
      const g = layoutRef.current
      const cssW = canvas.clientWidth || g.w
      const cssH = canvas.clientHeight || g.h
      const scale = Math.min(3, Math.max(2, window.devicePixelRatio || 1))
      const bw = Math.min(3 * g.w, Math.max(1, Math.round(cssW * scale)))
      const bh = Math.min(3 * g.h, Math.max(1, Math.round(cssH * scale)))
      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw
        canvas.height = bh
        paintRef.current()
      }
    }
    const onContextLost = (e: Event) => {
      e.preventDefault()
      const r = rendererRef.current
      if (r && r.kind === "gl") r.lost = true
    }
    const onContextRestored = () => {
      const next = createGlRenderer(canvas)
      rendererRef.current = next ?? {kind: "none"}
      if (!next) setFallback(true)
      paintRef.current()
      clockRef.current?.wake()
    }
    if (!fallback) {
      canvas.addEventListener("webglcontextlost", onContextLost)
      canvas.addEventListener("webglcontextrestored", onContextRestored)
    }
    const ro = new ResizeObserver(syncSize)
    ro.observe(canvas)
    syncSize()
    paintRef.current()
    return () => {
      ro.disconnect()
      if (!fallback) {
        canvas.removeEventListener("webglcontextlost", onContextLost)
        canvas.removeEventListener("webglcontextrestored", onContextRestored)
      }
      const r = rendererRef.current
      if (r && r.kind === "gl" && !r.lost && !r.gl.isContextLost()) {
        if (r.vao) r.gl.deleteVertexArray(r.vao)
        r.gl.deleteProgram(r.program)
      }
      rendererRef.current = null
    }
  }, [fallback])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage) return
    const clock = simClock(stage, (dt, now) => {
      const before = {index: sim.index, printed: printed(sim), failed: !!shown.current.failure, target: sim.target}
      const active = tick(sim, dt, reducedMotion())
      if (sim.mode === "playing" && !reducedMotion()) {
        const cue = (kind: "print" | "feed" | "fail" | "strip", pitch = 1) => playStreamCue(kind, {pitch, pan: sim.rev * .3 - .15}, armed.current, true)
        const now = printed(sim)
        if (sim.index !== before.index) cue("feed")
        else if (now > before.printed) cue("print", {deposit: 1.08, withdraw: .94, lock: .8}[histories[sim.index]!.steps[now - 1]!.verb] ?? 1)
        if (!before.failed && snapshot(sim).failure) cue("fail", .8)
        if (sim.target > before.target) cue("strip")
      }
      // On a case boundary, paint in the layout effect with the new SVG labels.
      if (!sync()) paintRef.current()
      return active || sampleDance(now).active
    }, undefined, () => { armed.current = false })
    clockRef.current = clock
    const stillMq = matchMedia("(prefers-reduced-motion: reduce)")
    const onMotionChange = () => clock.wake()
    stillMq?.addEventListener("change", onMotionChange)

    const approach = new IntersectionObserver(entries => {
      if (!entries.at(-1)!.isIntersecting) return
      approach.disconnect()
      near.current = true
      paintRef.current()
    }, {rootMargin: "700px 0px"})
    approach.observe(stage)

    const offDance = subscribeDance(() => clock.wake())
    const offKawaii = subscribeKawaii(() => { paintRef.current(); clock.wake() })
    return () => {
      offDance()
      offKawaii()
      clock.dispose()
      clockRef.current = null
      approach.disconnect()
      stillMq?.removeEventListener("change", onMotionChange)
    }
  }, [])
  useLayoutEffect(() => { paintRef.current() }, [index, L])

  const lines = code.map(line => {
    const text = narrow ? line.code.replace(/^ +/, spaces => spaces.slice(spaces.length / 2)) : line.code
    if (!text.includes("assert")) return {...line, code: text}
    return {...line, code: text, note: `assertion_failed: ${failure || "81 < 104"}`,
      tone: failure ? "warn" as const : "fact" as const}
  })
  const description = failure
    ? failure === "0 < 1" ? "after a deposit of 1, the vault locks. a withdrawal reduces the balance to 0."
      : "on the eighth action, a withdrawal of 23 reduces the locked balance from 104 to 81."
    : steps.map(a => `${a.verb} ${a.from ?? ""}`.trim()).join(", ") || "no actions"

  return <section id="shrinking" className="bs-band">
    <div className="bs-rail">
      <h2>property tests</h2>
      <p>tests run on random inputs. on failure, the runner looks for a smaller input that still fails.</p>
    </div>
    <div className="bs-body bs-explain">
      <div className="bs-charts-head bs-charts-head-only demo-head">
        <Tabs items={views} value={small ? "smallest" : "found"} label="Failing test" onChange={show}/>
        <button type="button" className="sim-replay" onClick={toggle}>
          {mode === "playing" ? "pause" : mode === "done" ? "replay" : "play"}
        </button>
      </div>
      <Try act="press play.">a bank vault. a locked balance must never decrease.</Try>
      <div className="vault-case" role="status">case {index + 1}{index < LAST ? " passed" : failure ? " failed" : ""}</div>
      <div ref={stageRef} className="vault" data-narrow={narrow || undefined} role="img" aria-label={description}>
        <canvas key={fallback ? "2d" : "gl"} ref={canvasRef} width={L.w * 2} height={L.h * 2} aria-hidden="true"/>
        <svg viewBox={`0 0 ${L.w} ${L.h}`} aria-hidden="true">
          <text ref={zeroRef} className="vault-val vault-zero" textAnchor="end">0</text>
          <text ref={lockTextRef} className="vault-locked">locked</text>
          <g ref={val0GroupRef}>
            <text ref={el => { val0Ref.current.a = el }} className="vault-val" textAnchor="middle">{steps[0]?.balance}</text>
            <text ref={el => { val0Ref.current.b = el }} className="vault-val" textAnchor="middle">1</text>
          </g>
          <text ref={val2Ref} className="vault-val" textAnchor="middle">104</text>
          <g ref={valEndGroupRef}>
            <text ref={el => { valEndRef.current.a = el }} className="vault-val vault-bad" textAnchor="start">81</text>
            <text ref={el => { valEndRef.current.b = el }} className="vault-val vault-bad" textAnchor="start">0</text>
          </g>
          {!steps.length && <text className="vault-val" x={L.w / 2} y={L.bottom - L.valOffset} textAnchor="middle">0 actions</text>}
          {steps.map(step => {
            const ref = stepRefs.current[step.i]!
            const tone = step.bad ? "bad" : step.changed ? "act" : "idle"
            const swaps = step.kept && step.from !== step.to
            if (narrow) {
              return <g key={step.i} ref={el => { ref.group = el }} className="vault-step" data-tone={tone}>
                {swaps ? <>
                  <text ref={el => { ref.a = el }} className="vault-act" y={L.labelYNarrow} textAnchor="middle">{step.compact}</text>
                  <g ref={el => { ref.b = el }}>
                    <text className="vault-act" y={L.labelY1} textAnchor="middle">{step.verb}</text>
                    <text className="vault-act" y={L.labelY2} textAnchor="middle">{step.to}</text>
                  </g>
                </> : <text className="vault-act" y={L.labelYNarrow} textAnchor="middle">{step.compact}</text>}
              </g>
            }
            return <g key={step.i} ref={el => { ref.group = el }} className="vault-step" data-tone={tone}>
              <text className="vault-act" y={L.labelY1} textAnchor="middle">{step.verb}</text>
              {swaps ? <>
                <text ref={el => { ref.a = el }} className="vault-act" y={L.labelY2} textAnchor="middle">{step.from}</text>
                <text ref={el => { ref.b = el }} className="vault-act" y={L.labelY2} textAnchor="middle">{step.to}</text>
              </> : step.from !== undefined && <text className="vault-act" y={L.labelY2} textAnchor="middle">{step.from}</text>}
            </g>
          })}
        </svg>
      </div>
      <Source><Lines lines={lines}/></Source>
    </div>
  </section>
}
