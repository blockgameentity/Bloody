/**
 * The Requiem Lab's ink press (dev-only, `/requiem-lab`): one transparent full-viewport canvas that
 * prints the storm and Bar 20's three finales in the site's own material. WebGPU (WGSL) when the
 * browser has it, WebGL2 (GLSL ES 3.00) when it does not, and the two print the same picture:
 * every shader below is written once, in a strict subset of WGSL, and `toGlsl` lowers it.
 *
 * The material is the one InkFieldBg.tsx and BenchCharts.tsx already print with: the sheet's
 * #0a0a0a ground, two wines, one spot crimson and a bone-white for pinpoints, and nothing
 * between them. Every tone is a coverage that an ordered (Bayer 8×8) or interleaved-gradient
 * threshold turns into ink or no ink, one CSS px to the cell, so a gradient is always stipple
 * and never airbrush.
 *
 * A frame is two draws into the same pass: a full-screen field (`GpuScene`), then instanced marks
 * (rain needles, bullet-time droplets, motes, the runs of a lightning bolt, redaction bars). No
 * textures: noise is an integer hash, so both backends compute it bit for bit.
 *
 * The climax is one geometry and one light. Bar 19's return swallows the storm in waves, and every
 * wave that lands throbs the drop, flares its corona, closes two suction rings on it and jumps the
 * hairline cracks further out, a splinter web by the drop and the slabs' long runs beyond; bar
 * 20's shatter breaks the sheet along those same lines in two tiers (radial splinters thrown hard
 * round the point of impact, massive obsidian slabs tumbling apart in depth beyond a ragged seam)
 * under a bone shockwave with an arterial compression ring on its heels, crimson-to-bone fracture
 * rims and bevel glints off the white drop and glass dust in the gaps (no rays: the glass is the
 * picture), then pushes in while the pieces come home the way they went and the cracks knit; and
 * every finale ends by parting the dark sheet off the real page as ink (`inkWipe`), never by
 * fading it.
 *
 * The press's pixel is the ink's own cell: one CSS px, drawn at whole device pixels (`fit`), so on a
 * Retina screen it prints a quarter of the fragments and every halftone dot lands square.
 *
 * The device, pipelines and canvas are built once and kept; `mount` and `unmount` only add and
 * remove the canvas, so a stopped stage leaves the document as it found it. `?gpu=webgl2` forces
 * the fallback.
 */

export type GpuBackend = "webgpu" | "webgl2"
export type GpuScene = "storm" | "shatter" | "bloom" | "caustic"
export const GPU_SCENES: readonly GpuScene[] = ["storm", "shatter", "bloom", "caustic"]

/** Floats per instanced mark: tail x, y, head x, y (CSS px), width, kind, tone, seed. */
export const MARK_FLOATS = 8
export const MAX_MARKS = 4096
export const MARK_NEEDLE = 0
export const MARK_DOT = 1
export const MARK_REDACT = 2
export const MARK_DROPLET = 3
/** One straight run of a lightning bolt: `width` is its corona's whole footprint, `tone` its light (0..1), `seed` its core's width in CSS px. */
export const MARK_BOLT = 4
/** An ember, or a droplet whipped in by the return: a streak hot at the head (`tone` 0 crimson .. 1 white-hot), crimson stipple down its tail. */
export const MARK_EMBER = 5

export const MAX_RINGS = 8

/** Offsets into the uniform block (floats). Every field is a vec4. */
export const U = {
  /** canvas w, h (px), canvas px per CSS px, dither cell (CSS px). */
  res: 0,
  /** scene clock (s, stops in the freeze), wall clock (s), scroll x, y (CSS px). */
  clock: 4,
  /** The drop: bulb centre x, y (CSS px), bulb radius, bulb-to-tip distance (0: Run #2's idol sky, no hole, no halo). */
  drop: 8,
  /** kick, snare, sub, energy (0..1). */
  beat: 12,
  /** fog strength, fury (0..2), wind slant, the return's gulp (0..1: a wave of the storm has just landed in the drop). */
  storm: 16,
  /** flash (0..1), its origin x, y (CSS px), the return's suction ring closing on the drop (radius, CSS px; 0 for none). */
  light: 20,
  /** bullet time (0..1), return (0..1), snare cut (0..1), ink gain (1, falling to 0 on release). */
  phase: 24,
  /** Finale: seconds since the boom, growth (0..1), pulse (0..1), the dark sheet's cover (0..1). */
  fin: 28,
  /** The open side of the sheet as a unit vector x, y; reach (CSS px, the drop to the far corner); the finale's own fourth (seal, or wave phase). */
  fin2: 32,
  /** The climax: the drop's heat (0 crimson .. 1 bone), the tension cracks' run (0..1), the ink-mask wipe (0..1), how hard the corona crackles (0..1). */
  fx: 36,
  /** The shatter's camera and blast: the push-in about the drop (1 is none), the shockwave's radius (CSS px) and strength (0..1); and the climb, how far the song's crescendo has built (0..1, bar 4 to bar 18). */
  fx2: 40,
  /** Wavefronts: x, y, radius (CSS px), strength. */
  rings: 44,
} as const
export const UNIFORM_FLOATS = U.rings + MAX_RINGS * 4

export interface RequiemGpu {
  readonly backend: GpuBackend
  readonly canvas: HTMLCanvasElement
  /** Canvas px per CSS px. */
  readonly scale: number
  mount(): void
  unmount(): void
  /** Refit to the viewport; `quality` (0.5..1) scales the backing store on a slow machine. */
  resize(quality?: number): void
  /** One frame: the scene's field, then `marks` instanced marks from `marksBuf`. */
  draw(scene: GpuScene, uniforms: Float32Array, marksBuf: Float32Array, marks: number): void
}

/* ================================================================== the shaders (WGSL subset) */

/*
 * The subset `toGlsl` understands, and nothing else:
 *   fn name(a: T, b: T) -> R {          const NAME: T = expr;
 *   let x: T = expr;   var x: T = expr;   var x: T;        (always typed)
 *   f32 i32 u32 vec2f vec3f vec4f, float literals always with a point, no ternaries, no `%`,
 *   no matrices, no assignment to parameters or swizzles; atan2, dpdx, dpdy by their WGSL names.
 * Derivatives only at the top level of `scene`, before any branch (WGSL's uniformity rule).
 */

const BLOCK_FIELDS = "res clock drop beat storm light phase fin fin2 fx fx2".split(" ")

const COMMON = /* wgsl */ `
const BG: vec3f = vec3f(0.0392, 0.0392, 0.0392);
const WINE_D: vec3f = vec3f(0.1176, 0.0118, 0.0314);
const WINE: vec3f = vec3f(0.2392, 0.0235, 0.0627);
const RED: vec3f = vec3f(0.8627, 0.1216, 0.2275);
const BONE: vec3f = vec3f(0.9569, 0.9294, 0.8941);
const EMBER: vec3f = vec3f(0.97, 0.36, 0.25);
const TAU: f32 = 6.2831853;

fn hashu(p: vec2f) -> u32 {
  var n: u32 = (u32(i32(p.x)) * 1597334677u) ^ (u32(i32(p.y)) * 3812015801u);
  n = (n ^ (n >> 15u)) * 2246822519u;
  n = (n ^ (n >> 13u)) * 3266489917u;
  return n ^ (n >> 16u);
}
fn hash1(p: vec2f) -> f32 { return f32(hashu(p) >> 8u) * (1.0 / 16777216.0); }
fn hashg(p: vec2f) -> vec2f {
  let n: u32 = hashu(p);
  return vec2f(f32(n & 65535u), f32(n >> 16u)) * (2.0 / 65535.0) - 1.0;
}

// Value noise, 0..1: streaks, shimmer, paper fibre.
fn vn(p: vec2f) -> f32 {
  let i: vec2f = floor(p);
  let f: vec2f = p - i;
  let w: vec2f = f * f * (3.0 - 2.0 * f);
  let a: f32 = hash1(i);
  let b: f32 = hash1(i + vec2f(1.0, 0.0));
  let c: f32 = hash1(i + vec2f(0.0, 1.0));
  let d: f32 = hash1(i + vec2f(1.0, 1.0));
  return a + (b - a) * w.x + (c - a) * w.y + (a - b - c + d) * w.x * w.y;
}

// Gradient noise with its analytic gradient: (value about -1..1, d/dx, d/dy).
fn gnd(p: vec2f) -> vec3f {
  let i: vec2f = floor(p);
  let f: vec2f = p - i;
  let w: vec2f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let dw: vec2f = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let ga: vec2f = hashg(i);
  let gb: vec2f = hashg(i + vec2f(1.0, 0.0));
  let gc: vec2f = hashg(i + vec2f(0.0, 1.0));
  let gd: vec2f = hashg(i + vec2f(1.0, 1.0));
  let va: f32 = dot(ga, f);
  let vb: f32 = dot(gb, f - vec2f(1.0, 0.0));
  let vc: f32 = dot(gc, f - vec2f(0.0, 1.0));
  let vd: f32 = dot(gd, f - vec2f(1.0, 1.0));
  let k: f32 = va - vb - vc + vd;
  let v: f32 = va + w.x * (vb - va) + w.y * (vc - va) + w.x * w.y * k;
  let d: vec2f = ga + w.x * (gb - ga) + w.y * (gc - ga) + w.x * w.y * (ga - gb - gc + gd) + dw * (w.yx * k + vec2f(vb, vc) - va);
  return vec3f(v, d);
}
fn gn(p: vec2f) -> f32 {
  let i: vec2f = floor(p);
  let f: vec2f = p - i;
  let w: vec2f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let va: f32 = dot(hashg(i), f);
  let vb: f32 = dot(hashg(i + vec2f(1.0, 0.0)), f - vec2f(1.0, 0.0));
  let vc: f32 = dot(hashg(i + vec2f(0.0, 1.0)), f - vec2f(0.0, 1.0));
  let vd: f32 = dot(hashg(i + vec2f(1.0, 1.0)), f - vec2f(1.0, 1.0));
  return va + w.x * (vb - va) + w.y * (vc - va) + w.x * w.y * (va - vb - vc + vd);
}

// Five octaves, about 0..1 around 0.5.
fn fbm(p: vec2f) -> f32 {
  var q: vec2f = p;
  var a: f32 = 0.5;
  var s: f32 = 0.0;
  for (var i: i32 = 0; i < 5; i++) {
    s += a * gn(q);
    q = vec2f(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) * 2.03 + vec2f(11.7, 5.3);
    a *= 0.5;
  }
  return 0.5 + 0.95 * s;
}
// Three octaves with the gradient carried through each octave's turn: (value, d/dx, d/dy).
fn fbmd(p: vec2f) -> vec3f {
  var q: vec2f = p;
  var a: f32 = 0.5;
  var s: f32 = 0.0;
  var g: vec2f = vec2f(0.0);
  var j0: vec2f = vec2f(1.0, 0.0);
  var j1: vec2f = vec2f(0.0, 1.0);
  for (var i: i32 = 0; i < 3; i++) {
    let n: vec3f = gnd(q);
    s += a * n.x;
    g += a * vec2f(j0.x * n.y + j1.x * n.z, j0.y * n.y + j1.y * n.z);
    q = vec2f(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) * 2.03 + vec2f(11.7, 5.3);
    let t0: vec2f = 2.03 * (0.8 * j0 - 0.6 * j1);
    let t1: vec2f = 2.03 * (0.6 * j0 + 0.8 * j1);
    j0 = t0;
    j1 = t1;
    a *= 0.5;
  }
  return vec3f(s, g);
}

// The two screens: an 8×8 ordered matrix and the interleaved-gradient stipple BenchCharts prints with.
fn bayer2(a: vec2f) -> f32 { let b: vec2f = floor(a); return fract(b.x * 0.5 + b.y * b.y * 0.75); }
fn bayer4(a: vec2f) -> f32 { return bayer2(a * 0.5) * 0.25 + bayer2(a); }
fn bayer8(a: vec2f) -> f32 { return bayer4(a * 0.5) * 0.25 + bayer2(a); }
fn ign(c: vec2f) -> f32 { return fract(52.9829189 * fract(0.06711056 * c.x + 0.00583715 * c.y)); }
// Ink or no ink.
fn inkOn(cov: f32, th: f32) -> f32 { return step(th + 0.004, cov); }
fn lay(acc: vec4f, col: vec3f, k: f32) -> vec4f { return mix(acc, vec4f(col, 1.0), clamp(k, 0.0, 1.0)); }

// The drop's silhouette (a bulb and a tip), signed distance in CSS px from the bulb's centre.
fn sdDrop(q: vec2f) -> f32 {
  let r1: f32 = u.drop.z;
  let r2: f32 = 1.4;
  let h: f32 = max(u.drop.w, 1.0);
  let px: f32 = abs(q.x);
  let py: f32 = -q.y;
  let b: f32 = (r1 - r2) / h;
  let a: f32 = sqrt(max(1.0 - b * b, 0.0));
  let k: f32 = px * (-b) + py * a;
  if (k < 0.0) { return length(vec2f(px, py)) - r1; }
  if (k > a * h) { return length(vec2f(px, py - h)) - r2; }
  return px * a + py * b - r1;
}
// Cold, the drop is never painted: the page's own mark shows through a hole cut to its silhouette,
// with a hair of unlit sheet round it so no halo ever touches the mark.
fn dropJewel(acc: vec4f, rel: vec2f, sd: f32) -> vec4f {
  // drop.w = 0: Run #2's idol sky, where no mark stands on the sheet, so no hole is cut.
  if (u.drop.w < 0.5) { return acc; }
  let moat: f32 = (1.0 - smoothstep(1.2, 2.6, sd)) * step(0.5, acc.a);
  let o: vec4f = mix(acc, vec4f(BG * 0.6, 1.0), moat * step(dot(rel, rel), 90000.0));
  return o * smoothstep(-0.25, 1.0, sd);
}
// The drop's own colour at heat h: arterial crimson, a warm ember, bone. (requiemStageFx.ts keeps
// the same curve for the page's own mark.)
fn heatCol(h: f32) -> vec3f {
  return mix(mix(RED, EMBER, smoothstep(0.0, 0.5, h)), BONE, smoothstep(0.35, 1.0, h));
}
// Charged, the drop is printed as well as shown: its silhouette filled edge to edge with its
// heat's colour, hard to one canvas pixel, and off it a tight corona that crackles, bone stipple
// inside crimson, beyond the hair of unlit sheet. Cold (u.fx.x = 0) this prints nothing and the
// mark is the page's own again. Call it after the hole is cut.
fn dropHot(acc: vec4f, rel: vec2f, sd: f32, ig: f32, ig2: f32) -> vec4f {
  let h: f32 = u.fx.x;
  let er: vec2f = rel / max(length(rel), 1.0);
  let tick: f32 = floor(u.clock.y * 24.0);
  let spk: f32 = vn(er * 4.3 + vec2f(tick * 3.1, tick * 1.7));
  let calm: f32 = vn(er * 2.1 + vec2f(u.clock.y * 0.9, 3.0));
  let live: f32 = mix(calm, spk, u.fx.w);
  let gulp: f32 = u.storm.w;
  let len: f32 = (2.5 + 9.0 * h) * (0.35 + 1.9 * live * live) * (1.0 + 2.2 * gulp);
  let cor: f32 = exp(-max(sd - 2.0, 0.0) / len) * smoothstep(1.6, 2.8, sd) * smoothstep(0.0, 0.25, h);
  var o: vec4f = lay(acc, RED, inkOn(cor * (0.55 + 0.45 * h + 0.4 * gulp), ig2));
  o = lay(o, BONE, inkOn(cor * cor * smoothstep(0.3, 0.9, h) * (0.35 + 0.75 * live + 0.9 * gulp), ig));
  let aa: f32 = 0.55 / u.res.z;
  let body: f32 = (1.0 - smoothstep(-aa, aa, sd - 0.15)) * smoothstep(0.0, 0.08, h);
  return lay(o, heatCol(h), body);
}

// The way out of every finale, and never a fade: the dark sheet is ink, and it parts. A shoreline
// runs out from the drop, its radius bent by the curl of a slow potential into bays and fingers;
// behind it the sheet thins through the ordered screen to nothing, and for a moment the wet edge
// stands on the real page as a rim of wine and crimson stipple. u.fx.z is how far it has run.
fn inkWipe(acc: vec4f, rel: vec2f, by: f32, ig: f32, ig2: f32) -> vec4f {
  let k: f32 = u.fx.z;
  if (k <= 0.0) { return acc; }
  let t: f32 = u.fin.x;
  let s: vec2f = rel / 460.0;
  let c1: vec3f = fbmd(s * 1.15 + vec2f(2.3, t * 0.045));
  let s1: vec2f = s + 0.4 * vec2f(c1.z, -c1.y);
  let n: f32 = fbm(s1 * 1.6 + vec2f(7.1, 3.9));
  let lace: f32 = gn(rel / 46.0 + vec2f(5.0, t * 0.2)) + 0.5 * gn(rel / 17.0 + vec2f(1.0, 9.0));
  let d: f32 = length(rel) * (1.0 + 0.7 * (n - 0.5)) + 70.0 * (n - 0.5) + 9.0 * lace;
  let e: f32 = d - mix(-70.0, u.fin2.z * 1.45 + 220.0, k * k * (3.0 - 2.0 * k));
  // e > 0: the sheet still lies here. Behind the shore it thins over a margin as uneven as the shore.
  let wide: f32 = 34.0 + 70.0 * n;
  let body: f32 = smoothstep(-wide, 0.0, e);
  let keep: f32 = inkOn(body, by);
  let wet: f32 = step(-wide, e);
  let past: f32 = max(e, 0.0);
  let thin: f32 = 1.0 - body;
  var o: vec4f = acc * keep;
  // What ink is left at the edge is the dark wine, the wine, and crimson where it is thinnest.
  o = lay(o, WINE_D, keep * wet * inkOn(exp(-past / 30.0), by));
  o = lay(o, WINE, keep * wet * inkOn(exp(-past / 12.0) * (0.42 + 0.5 * thin), ig));
  o = lay(o, RED, keep * wet * inkOn(thin * 0.85 * (1.0 - step(0.0, e)) + 0.14 * exp(-past / 5.0), ig2));
  // The shoreline itself, one razor line; and a few flecks the ink leaves on the page as it goes.
  o = lay(o, RED, 1.0 - smoothstep(0.45, 1.15, abs(e)));
  let left: f32 = smoothstep(-wide - 110.0, -wide, e) * (1.0 - wet);
  return lay(o, RED, inkOn(left * 0.07, ig2));
}`

/* ------------------------------------------------------------------ the storm, the freeze, the return */

// (FRACTURE, further down, is compiled in ahead of this: the return's second half cracks the sheet.)

const STORM = /* wgsl */ `
fn scene(frag: vec2f) -> vec4f {
  let sc: f32 = u.res.z;
  let p: vec2f = frag / sc;
  let view: vec2f = u.res.xy / sc;
  let cell: vec2f = floor((p + u.clock.zw) / u.res.w);
  let by: f32 = bayer8(cell);
  let ig: f32 = ign(cell);
  let t: f32 = u.clock.x;
  let S: f32 = u.storm.x;
  let fury: f32 = u.storm.y;
  let wind: f32 = u.storm.z;
  let kick: f32 = u.beat.x;
  let gain: f32 = u.phase.w;
  let ret: f32 = u.phase.y;
  let heat: f32 = u.fx.x;
  let gulp: f32 = u.storm.w;
  let climb: f32 = u.fx2.w;

  let rel: vec2f = p - u.drop.xy;
  let r: f32 = length(rel);
  // Every wave of the storm the drop swallows swells it for a moment.
  let throb: f32 = 1.0 + 0.2 * gulp;
  let sd: f32 = sdDrop(rel / throb) * throb;

  // The return is a sink at the drop: the air itself is drawn in and turned as it goes, and
  // turned harder the further the bar has run, so the fog winds up as it is swallowed. First,
  // for a tenth of the bar, it gives: the vacuum takes hold and everything flinches outward.
  let recoil: f32 = sin(3.14159 * clamp(ret / 0.1, 0.0, 1.0)) * step(0.0001, ret);
  let pull: f32 = 1.0 + 2.6 * ret * ret - 0.05 * recoil;
  let turn: f32 = (1.5 + 0.9 * ret) * ret * exp(-r / 620.0);
  let cs: f32 = cos(turn);
  let sn: f32 = sin(turn);
  let ps: vec2f = u.drop.xy + vec2f(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs) * pull;
  let rout: f32 = mix(2600.0, 0.0, smoothstep(0.12, 0.98, ret));
  let held: f32 = 1.0 - smoothstep(rout * 0.55, rout + 1.0, r);

  // The fog: a slow bank of wine murk, billowed by its own curl, heaviest overhead.
  var q: vec2f = (ps + u.clock.zw * 0.35) / 640.0;
  q = q + vec2f(wind * 0.9 + 0.12, 0.2) * (t * 0.055);
  let w1: vec3f = fbmd(q * 1.1 + vec2f(0.0, t * 0.012));
  let qq: vec2f = q + 0.36 * vec2f(w1.z, -w1.y);
  let n: f32 = fbm(qq * 1.65);
  let overhead: f32 = 1.0 - smoothstep(0.0, view.y * 0.85, p.y);
  var d: f32 = smoothstep(0.43, 0.8, n + 0.11 * overhead - 0.03);
  d = d * S * (0.6 + 0.2 * fury) * held;

  var acc: vec4f = vec4f(0.0);
  acc = lay(acc, WINE_D, inkOn(d * 0.92, by));
  acc = lay(acc, WINE, inkOn(d * 0.46, by));

  // Far rain, as the veil it is at that distance: hair-thin streaks along the fall.
  let fall: vec2f = normalize(vec2f(wind, 1.0));
  let along: f32 = dot(ps, fall);
  let across: f32 = ps.x * fall.y - ps.y * fall.x;
  let v1: f32 = vn(vec2f(across * 0.52, (along - t * 1350.0) / 210.0));
  let v2: f32 = vn(vec2f(across * 0.31 + 40.0, (along - t * 900.0) / 150.0 + 7.0));
  let veil: f32 = (smoothstep(0.83, 0.98, v1) + 0.7 * smoothstep(0.86, 0.99, v2)) * S * S * (0.42 + 0.22 * fury) * held * step(0.72, S);
  acc = lay(acc, WINE, inkOn(veil, ig));

  // The darkroom flash: a backlight behind the weather. Thin cloud passes it, thick cloud
  // blocks it, so every billow is rimmed, and the veil of rain hangs lit in front of it.
  let fl: f32 = u.light.x;
  let fd: f32 = length((p - u.light.yz) * vec2f(1.0, 1.3));
  let L: f32 = fl * exp(-fd / (view.x * 0.46));
  let rim: f32 = smoothstep(0.02, 0.26, d) * (1.0 - smoothstep(0.26, 0.7, d));
  let lit: f32 = L * (0.035 + 0.8 * rim + 0.5 * veil + 0.05 * (1.0 - smoothstep(0.0, 0.5, d)));
  acc = lay(acc, RED, inkOn(lit * 0.8 + u.phase.z * 0.07, ig));
  // And at its origin the flash is a tight burst of its own: crimson, white-hot at the heart.
  let burst: f32 = fl * exp(-fd / (55.0 + 110.0 * fl));
  acc = lay(acc, RED, inkOn(burst * 1.2, fract(ig + 0.29)));
  acc = lay(acc, BONE, inkOn(burst * burst * 0.75, fract(ig + 0.71)));

  // Wavefronts off the drop: one razor line each, breaking into stipple as it runs out.
  let ig2: f32 = fract(ig + 0.417);
  for (var i: i32 = 0; i < ${MAX_RINGS}; i++) {
    let rg: vec4f = u.rings[i];
    let rr: f32 = length(p - rg.xy);
    let dr: f32 = abs(rr - rg.z);
    let lw: f32 = 1.0 + 1.6 * rg.w * rg.w;
    let line: f32 = (1.0 - smoothstep(0.3 * lw, lw, dr)) * inkOn(rg.w * 1.25, ig2);
    let wake: f32 = exp(-dr / (22.0 + 18.0 * rg.w)) * step(rr, rg.z) * (0.32 + 0.2 * climb) * rg.w;
    acc = lay(acc, RED, max(line, inkOn(wake, ig)) * step(0.004, rg.w));
    // a fresh, strong front is white-hot along its crest
    acc = lay(acc, BONE, (1.0 - smoothstep(0.2, 0.7, dr)) * inkOn((rg.w - 0.55) * 1.6, ig) * step(0.004, rg.w));
  }

  // The return's streamlines: log spirals into the drop, each a constant of the flow, so none
  // cross. Two families from the first beat, and a third, finer and crimson, as the drop charges.
  let lr: f32 = log(max(r, 1.0));
  let ath: f32 = atan2(rel.y, rel.x);
  let psi: f32 = ath + 1.12 * lr;
  let sd2: vec2f = vec2f(cos(psi), sin(psi));
  let n1: f32 = vn(sd2 * 13.0 + vec2f(3.7, 1.3));
  let n2: f32 = vn(sd2 * 31.0 + vec2f(9.1, 4.2));
  let n3: f32 = vn(sd2 * 57.0 + vec2f(1.9, 7.7));
  let wl: f32 = clamp(9.0 / max(r, 6.0), 0.004, 0.22);
  let f1: f32 = 1.0 - smoothstep(wl * 0.4, wl * 1.0, abs(n1 - 0.5));
  let f2: f32 = 1.0 - smoothstep(wl * 1.3, wl * 3.0, abs(n2 - 0.5));
  let f3: f32 = 1.0 - smoothstep(wl * 0.5, wl * 1.2, abs(n3 - 0.5));
  let dash: f32 = smoothstep(0.3, 0.62, vn(vec2f(n1 * 37.0 + n2 * 11.0, lr * 2.3 + ret * 7.5)));
  let dash3: f32 = smoothstep(0.35, 0.7, vn(vec2f(n3 * 53.0, lr * 3.1 + ret * 11.0)));
  let band: f32 = held * smoothstep(0.02, 0.2, ret) * (1.0 - smoothstep(0.93, 1.0, ret));
  let conv: f32 = 0.2 + 0.6 * exp(-r / 420.0);
  acc = lay(acc, WINE, f2 * inkOn(dash * band * conv * 1.3, ig2));
  acc = lay(acc, RED, f3 * inkOn(dash3 * band * conv * heat * 1.1, ig2));
  acc = lay(acc, RED, f1 * inkOn(dash * band * conv * 1.05, ig));
  acc = lay(acc, BONE, f1 * inkOn(dash * band * heat * exp(-r / 150.0) * 0.8, ig2));

  // The flow's own lattice. Log-polar space carries a grid whose two families of lines are log
  // spirals, one of them the streamlines; a pinpoint of mist rides every crossing, and the whole
  // grid slides down the streamlines into the drop, slowly, then as fast as the bar runs out.
  // The map is conformal, so the pinpoints close up and quicken exactly as a sink would have them.
  let flow: f32 = u.clock.y * 0.3 + ret * (2.0 + 9.0 * ret * ret);
  let lf: vec2f = fract(vec2f((65.0 * ath - 58.0 * lr) / TAU - flow, (58.0 * ath + 65.0 * lr) / TAU)) - 0.5;
  let cellPx: f32 = r / 13.864;
  let lane: f32 = smoothstep(0.4, 0.7, vn(sd2 * 5.0 + vec2f(6.1, 2.9)));
  let bead: f32 = (1.0 - smoothstep(0.45, 1.25, length(lf) * cellPx - 0.2 - 0.9 * lane)) * smoothstep(3.5, 8.0, cellPx) * band * lane;
  acc = lay(acc, WINE, bead);
  acc = lay(acc, RED, bead * inkOn(0.12 + 1.3 * exp(-r / 330.0), ig));
  acc = lay(acc, BONE, bead * inkOn(heat * exp(-r / 170.0) * 0.9, ig2));

  // And the mist goes in as rings: contours of the drop's own silhouette, a few on the sheet at
  // any moment, each closing on it faster the nearer it gets, broken wherever the mist is thin.
  let sdo: f32 = max(sd, 1.0);
  let rl: f32 = log(sdo) * 0.62 + ret * 3.4;
  let gap: f32 = smoothstep(0.3, 0.62, vn(sd2 * 9.0 + vec2f(floor(rl) * 7.0, 2.0)));
  let closing: f32 = (1.0 - smoothstep(0.35, 1.0, abs(fract(rl) - 0.5) * sdo / 0.62)) * band * gap;
  acc = lay(acc, WINE, closing * inkOn(0.7, ig2));
  acc = lay(acc, RED, closing * inkOn(0.15 + 1.1 * exp(-sdo / 170.0), ig));

  // The freeze: the finest of the mist hangs where it was, a few motes catching bone light.
  let hp: f32 = hash1(cell);
  let tw: f32 = 0.5 + 0.5 * sin(u.clock.y * (0.5 + 1.7 * hash1(cell + vec2f(7.0, 3.0))) + hp * 40.0);
  let mote: f32 = step(0.99925 - 0.0007 * d, hp) * u.phase.x * step(0.45, tw) * held;
  acc = lay(acc, BONE, mote);

  // The drop is the light: a stippled halo off its silhouette, never over it.
  // Wakes up smoothly with real energy/fog/kicks instead of popping in at t = 0.
  // drop.w = 0 is Run #2's idol sky (bars -3..17): no mark to light, so no halo and no hole.
  let jewel: f32 = step(0.5, u.drop.w);
  let awake: f32 = clamp(u.beat.w * 1.4 + u.storm.x * 0.9, 0.0, 1.0);
  let breath: f32 = 0.18 * awake + (0.52 + 0.4 * climb) * kick * (1.0 - ret) + 0.35 * fl + 0.45 * ret * ret + 0.35 * gulp;
  let halo: f32 = exp(-max(sd, 0.0) / (11.0 + (26.0 + 14.0 * climb) * kick * (1.0 - ret) + 26.0 * ret * ret + 16.0 * gulp)) * breath;
  acc = lay(acc, RED, inkOn(halo, ig2) * jewel);
  acc = lay(acc, BONE, inkOn(halo * halo * (0.25 * climb * kick + 0.5 * gulp) * heat, ig) * jewel);
  // The suction ring: as a wave lands, one razor contour closes on the drop, crimson, its crest
  // white-hot, broken where the mist is thin, and gone as it reaches the glass.
  let sr: f32 = u.light.w;
  if (sr > 0.5) {
    let sdr: f32 = abs(max(sd, 0.0) - sr);
    let brk: f32 = smoothstep(0.25, 0.55, vn(sd2 * 11.0 + vec2f(sr * 0.05, 4.0)));
    let rw: f32 = 1.0 + 2.0 * gulp;
    let ringLn: f32 = (1.0 - smoothstep(0.35 * rw, rw, sdr)) * brk * smoothstep(0.0, 30.0, sr);
    acc = lay(acc, RED, ringLn * inkOn(0.35 + gulp, ig2));
    acc = lay(acc, BONE, ringLn * inkOn(gulp * heat * exp(-sr / 140.0), ig));
    let trail: f32 = exp(-max(sd - sr, 0.0) / 26.0) * step(sr, max(sd, 0.0)) * 0.3 * gulp;
    acc = lay(acc, RED, inkOn(trail, ig));
    // and a second ring a beat behind it, wider and heavier: the compression slamming in after
    let sr2: f32 = sr * 1.75 + 26.0;
    let sdr2: f32 = abs(max(sd, 0.0) - sr2);
    let rw2: f32 = 1.4 + 3.2 * gulp;
    let ring2: f32 = (1.0 - smoothstep(0.35 * rw2, rw2, sdr2)) * smoothstep(0.2, 0.5, vn(sd2 * 7.0 + vec2f(sr * 0.03, 9.0)));
    acc = lay(acc, RED, ring2 * inkOn(0.25 + 0.8 * gulp, ig));
    acc = lay(acc, BONE, ring2 * inkOn((gulp - 0.4) * heat * 1.4, ig2));
    acc = lay(acc, WINE, inkOn(exp(-abs(max(sd, 0.0) - sr2 + 12.0) / 10.0) * 0.5 * gulp, by));
  }
  // The second half of the return: the sheet under all of it is glass, and it has begun to go.
  if (u.fx.y > 0.0) { acc = shHairlines(acc, rel, u.fx.y, ig, ig2); }
  acc = acc * mix(1.0, smoothstep(-0.25, 1.0, sd), jewel);
  return dropHot(acc, rel, sd, ig, ig2) * gain;
}`

/* ------------------------------------------------------------------ the marks */

const MARKS = /* wgsl */ `
fn mark(frag: vec2f, uv: vec4f, dim: vec4f, seed: f32) -> vec4f {
  let sc: f32 = u.res.z;
  let p: vec2f = frag / sc;
  let cell: vec2f = floor((p + u.clock.zw) / u.res.w);
  let ig: f32 = ign(cell);
  let len: f32 = dim.x;
  let w: f32 = dim.y;
  let kind: f32 = dim.z;
  let tone: f32 = dim.w;
  let s: f32 = uv.x;
  let d: f32 = uv.y;
  let gain: f32 = u.phase.w;
  let fd: f32 = length(p - u.light.yz);
  let L: f32 = u.light.x * exp(-fd / 900.0);
  var col: vec3f = RED;
  var a: f32 = 0.0;
  if (kind < 0.5) {
    // A rain needle: a hard head and a shutter's worth of tail that thins into stipple.
    let k: f32 = clamp(s / max(len, 0.001), 0.0, 1.0);
    let ds: f32 = s - clamp(s, 0.0, len);
    let dist: f32 = length(vec2f(ds, d));
    let line: f32 = 1.0 - smoothstep(w * 0.5 - 0.3, w * 0.5 + 0.4, dist);
    let head: f32 = step(len - 1.7, s);
    var cov: f32 = pow(k, 1.9);
    if (tone < 0.5) {
      // far: wine, and crimson only while the flash is behind it
      col = mix(WINE, RED, inkOn(L * 1.5, fract(ig + 0.37)));
      cov = cov * 0.95 + L * 0.4;
    } else if (tone < 1.5) {
      cov = cov * 0.72 + L * 0.3;
    } else {
      cov = cov * 1.05 + 0.06 + L * 0.3;
    }
    let near: f32 = step(0.5, tone);
    let on: f32 = max(inkOn(cov * gain, ig), head * near * step(0.3, gain));
    // The flash puts a bone catchlight on every head it reaches.
    col = mix(col, BONE, head * inkOn(L * 1.25, fract(ig + 0.61)));
    a = line * on;
  } else if (kind < 1.5) {
    // A mote: the choir's air, one pinpoint that smoulders; or a grain of the shatter's glass
    // dust (tone 1 is one that has caught the white drop: bone).
    let ds: f32 = s - clamp(s, 0.0, len);
    let dist: f32 = length(vec2f(ds, d));
    let dot1: f32 = 1.0 - smoothstep(w * 0.5 - 0.3, w * 0.5 + 0.4, dist);
    let cov: f32 = 0.55 + 0.45 * sin(u.clock.y * (2.0 + seed * 5.0) + seed * 40.0);
    col = mix(RED, BONE, step(0.5, tone));
    a = dot1 * inkOn(cov * gain, ig);
  } else if (kind < 2.5) {
    // A redaction: one dry-brush bar of letterpress crimson, ragged where the brush left the paper.
    let rag: f32 = (vn(vec2f(d * 0.9, seed * 91.0)) - 0.5) * 7.0;
    let lip: f32 = (vn(vec2f(s * 0.11, seed * 13.0)) - 0.5) * 1.8;
    let inside: f32 = step(rag * 0.4, s) * step(s, len - 2.0 + rag) * step(abs(d), w * 0.5 - 1.0 + lip);
    let bristle: f32 = vn(vec2f(s * 0.03 + seed * 7.0, d * 1.7));
    let dry: f32 = smoothstep(0.5, 0.95, s / max(len, 1.0));
    let cov: f32 = 1.0 - dry * 0.8 * step(0.42, bristle) - 0.3 * step(0.82, bristle);
    a = inside * inkOn(cov * gain, ig);
  } else if (kind < 3.5) {
    // Bullet time: the needle is a droplet. A bead of dark glass with a meniscus, the drop's
    // light refracted into a crimson crescent on its far wall, and one bone pinpoint facing it.
    let R: f32 = w * 0.5;
    let ds: f32 = s - clamp(s, 0.0, len);
    let v: vec2f = vec2f(ds, d);
    let dist: f32 = length(v);
    let body: f32 = 1.0 - smoothstep(R - 0.4, R + 0.3, dist);
    let lw: vec2f = normalize(u.drop.xy - p + vec2f(0.001, 0.0));
    let l: vec2f = vec2f(dot(lw, uv.zw), lw.y * uv.z - lw.x * uv.w);
    let q: vec2f = v / max(R, 0.01);
    let rho: f32 = dist / max(R, 0.01);
    // far (small) beads are plain wine glass; the nearer the bead, the more of the optics it resolves
    let big: f32 = smoothstep(1.3, 2.1, R);
    let cres: f32 = smoothstep(0.0, 0.14, length(q + l * 0.36) - 0.8) * (1.0 - smoothstep(0.86, 0.97, rho));
    let rim: f32 = smoothstep(0.78, 0.92, rho);
    let glint: f32 = 1.0 - smoothstep(0.0, 0.5 / max(R, 0.5), length(q - l * 0.45) - max(0.13, 0.42 / R));
    let echo: f32 = 1.0 - smoothstep(0.0, 0.4 / max(R, 0.5), length(q + l * 0.62) - 0.07);
    col = mix(WINE_D * 0.5, vec3f(0.012, 0.008, 0.009), big);
    col = mix(col, WINE, rim * (0.55 + 0.45 * big));
    col = mix(col, RED, cres * (0.35 + 0.65 * big));
    col = mix(col, mix(RED, BONE, 0.55), echo * big * cres);
    col = mix(col, BONE, glint * big);
    a = body * gain;
  } else if (kind < 4.5) {
    // Lightning: one run of a bolt. A bone core a hair or two wide, hard to the pixel, and off
    // it a tight plasma corona that is only stipple: bone flecks against the core, crimson to
    // the edge of its few px. As the light goes (the afterimage) the core falls to crimson and
    // then breaks up through the screen, so nothing ever glows.
    let ds: f32 = s - clamp(s, 0.0, len);
    let dist: f32 = length(vec2f(ds, d));
    let edge: f32 = dist - seed * 0.5;
    let core: f32 = (1.0 - smoothstep(-0.35, 0.35, edge)) * inkOn(min(tone * 2.4, 1.0), fract(ig + 0.23));
    let cor: f32 = exp(-max(edge, 0.0) / (w * 0.15)) * tone;
    let plasma: f32 = inkOn(cor * 0.85, ig) * step(0.0, edge);
    col = mix(RED, BONE, max(core * step(0.5, tone), plasma * inkOn(cor * cor * 0.7, fract(ig + 0.61))));
    a = max(core, plasma) * gain;
  } else {
    // An ember, or a droplet whipped into the drop: a hard streak, hot at the head and crimson
    // stipple down the tail. Its tone is its heat; a hot one takes a bone head and a bone core.
    let ds: f32 = s - clamp(s, 0.0, len);
    let dist: f32 = length(vec2f(ds, d));
    let k: f32 = clamp(s / max(len, 0.001), 0.0, 1.0);
    let line: f32 = 1.0 - smoothstep(w * 0.5 - 0.3, w * 0.5 + 0.35, dist);
    let cov: f32 = pow(k, 1.25) * (0.5 + 0.7 * tone) + 0.08;
    let hot: f32 = smoothstep(0.45, 1.0, k) * tone * (1.0 - smoothstep(w * 0.18, w * 0.5, dist));
    let headDot: f32 = 1.0 - smoothstep(w * 0.5 + 0.1, w * 0.5 + 0.8, length(vec2f(s - len, d)));
    col = mix(RED, BONE, inkOn(hot * 1.2, fract(ig + 0.61)));
    col = mix(col, BONE, headDot * step(0.5, tone));
    a = max(line * inkOn(cov * gain, ig), headDot * step(0.3, gain));
  }
  return vec4f(col * a, a);
}
`
/* ------------------------------------------------------------------ 02 · arterial bloom */

const BLOOM = /* wgsl */ `
// The plume at a point (CSS px from the drop): (density, the marbling's ring field, shore).
fn plume(rel: vec2f, t: f32, g: f32) -> vec3f {
  let reach: f32 = u.fin2.z;
  let r: f32 = length(rel);
  let grow: f32 = 0.14 + 0.86 * g;
  let s: vec2f = rel / (900.0 * grow);
  // Curl of a slow potential, twice: the ink folds the way it does in still water.
  let c1: vec3f = fbmd(s * 1.2 + vec2f(1.7, t * 0.04));
  let s1: vec2f = s + 0.34 * vec2f(c1.z, -c1.y);
  let c2: vec3f = fbmd(s1 * 2.8 + vec2f(-t * 0.055, 4.1));
  let s2: vec2f = s1 + 0.1 * vec2f(c2.z, -c2.y);
  let n: f32 = fbm(s2 * 1.85 + vec2f(3.3, 8.8));
  // It runs long into the open sheet, short behind the drop, in uneven fingers.
  let un: vec2f = rel / max(r, 1.0);
  let fwd: f32 = 0.5 + 0.5 * dot(un, u.fin2.xy);
  let finger: f32 = gn(un * 2.2 + vec2f(5.0, 2.0));
  let R: f32 = reach * g * (0.15 + 0.5 * pow(fwd, 1.7) + 0.16 * finger);
  let e: f32 = 1.0 - r / max(R, 1.0);
  let dens: f32 = smoothstep(0.0, 0.4, e * 1.1 + (n - 0.5) * 1.3 - 0.16) * smoothstep(-0.3, 0.06, e);
  return vec3f(dens, length(s2) * 6.6 + n * 1.7, e);
}

fn scene(frag: vec2f) -> vec4f {
  let sc: f32 = u.res.z;
  let p: vec2f = frag / sc;
  let cell: vec2f = floor(p / u.res.w);
  let by: f32 = bayer8(cell);
  let ig: f32 = ign(cell);
  let ig2: f32 = fract(ig + 0.417);
  let hp: f32 = hash1(cell);
  let t: f32 = u.fin.x;
  let g: f32 = u.fin.y;
  let pulse: f32 = u.fin.z;
  let cover: f32 = u.fin.w;
  let rel: vec2f = p - u.drop.xy;
  let r: f32 = length(rel);
  let toL: vec2f = -rel / max(r, 1.0);

  let a: vec3f = plume(rel, t, g);
  let b: vec3f = plume(rel + toL * 18.0, t, g);
  // The marbling: the folded ring field read as alternate rings of ink and water, and along one
  // shore of every ring a contour one CSS px wide wherever it runs.
  let cf: f32 = a.y;
  let cw: f32 = max(abs(dpdx(cf)) + abs(dpdy(cf)), 0.00001);
  let cdist: f32 = abs(fract(cf) - 0.5) / cw;
  let line: f32 = 1.0 - smoothstep(0.5 * sc - 0.5, 0.5 * sc + 0.6, cdist);
  let marb: f32 = smoothstep(-0.25, 0.25, sin(TAU * cf));

  let dens: f32 = a.x;
  // Lit strictly from the drop, and the drop's light does not carry: faces turned to it catch
  // it, the thin shore lets it through, and past a few hundred px the plume is wine and shadow.
  let face: f32 = clamp((a.x - b.x) * 3.4 + 0.4, 0.0, 1.0);
  let thin: f32 = smoothstep(0.0, 0.12, dens) * (1.0 - smoothstep(0.12, 0.5, dens));
  let att: f32 = exp(-r / (105.0 + 50.0 * pulse)) * (0.8 + 0.45 * pulse) + 0.06 * exp(-r / 560.0);
  let lit: f32 = min(dens * (0.2 + 0.8 * marb) * face * att * 1.5 + thin * att * 1.5, 0.7);
  let body: f32 = smoothstep(0.1, 0.45, dens);

  // The sheet goes dark under it, with the paper's own grain.
  let paper: vec3f = BG + (hp - 0.5) * 0.012;
  var acc: vec4f = vec4f(paper * cover, cover);
  let show: f32 = step(0.02, cover);
  acc = lay(acc, WINE_D, inkOn(dens * (0.7 + 0.65 * marb), by) * show);
  acc = lay(acc, WINE, inkOn(dens * (0.04 + 0.3 * face + 0.24 * marb) + 0.14 * thin, by) * show);
  // Crimson only as far as the drop's light, and never a flat field of it.
  acc = lay(acc, RED, inkOn(lit, ig) * show);
  acc = lay(acc, RED, inkOn(thin * (0.05 + 0.8 * att) * (0.4 + 0.6 * face), ig2) * show);
  // The contours: wine through the body, broken crimson on it, whole only near the light.
  acc = lay(acc, WINE, line * body * inkOn(0.9, ig2) * show);
  acc = lay(acc, RED, line * body * inkOn(0.13 + att * 2.4 * (0.3 + 0.7 * face), ig2) * show);
  acc = lay(acc, BONE, line * body * step(0.94, hp) * step(0.5, att * face));
  // Silt beyond the shore, lit only as far as the drop's light goes.
  let silt: f32 = step(0.9972 - 0.003 * smoothstep(-0.55, 0.0, a.z), hash1(cell + vec2f(31.0, 17.0))) * smoothstep(-0.7, -0.05, a.z) * show;
  acc = lay(acc, mix(WINE, RED, step(0.12, att)), silt * (1.0 - smoothstep(0.0, 0.2, dens)));

  // The drop: the page's own mark shows through, haloed.
  let sd: f32 = sdDrop(rel);
  let halo: f32 = exp(-max(sd, 0.0) / (9.0 + 16.0 * pulse)) * (0.45 + 0.35 * pulse) * show;
  acc = lay(acc, RED, inkOn(halo, ig2));
  return inkWipe(dropHot(dropJewel(acc, rel, sd), rel, sd, ig, ig2), rel, by, ig, ig2);
}
`

/* ------------------------------------------------------------------ 03 · crimson caustic */

const CAUSTIC = /* wgsl */ `
// One ring train off a source: how far it throws the light sideways at \`p\`, in CSS px. \`ph\` is
// the phase already run. The wavelength opens with distance, as it does on water, and the throw
// with it, so a ring gathers the light about as hard at the edge of the sheet as at the drop.
fn ripple(p: vec2f, c: vec2f, ph: f32, front: f32, amp: f32) -> vec2f {
  let dv: vec2f = p - c;
  let r: f32 = max(length(dv), 0.001);
  let a: f32 = TAU * 22.0 * log(1.0 + r / 700.0) - ph;
  let env: f32 = amp * (1.0 - smoothstep(front - 260.0, front, r)) / (1.0 + r / 640.0);
  return (dv / r) * (env * 2.0 * (700.0 + r) / 700.0 * cos(a));
}
// A sharp-crested swell: the surface creases along the zero line of a slow noise, and a crease
// is a lens. It throws the light on both its sides in toward itself, just hard enough to meet.
fn crease(p: vec2f, scale: f32, drift: vec2f) -> vec2f {
  let n: vec3f = fbmd(p / scale + drift);
  return n.yz * (-0.03 * scale * n.x / sqrt(n.x * n.x + 0.00044));
}
// The surface's whole throw at a point: two crossing sets of creases that are always there, and
// the drop's rings with their reflections off the sheet's two near edges running through them.
fn throwAt(p: vec2f, front: f32) -> vec2f {
  let t: f32 = u.fin.x;
  let ph: f32 = u.fin2.w;
  let c0: vec2f = u.drop.xy;
  var th: vec2f = crease(p, 310.0, vec2f(t * 0.06, -t * 0.045)) + crease(p, 175.0, vec2f(31.0 - t * 0.1, 17.0 + t * 0.08));
  th = th + ripple(p, c0, ph, front, 1.0 + 0.4 * u.fin.z);
  th = th + ripple(p, vec2f(c0.x, -c0.y), ph - 1.1, front, 0.5);
  th = th + ripple(p, vec2f(-c0.x, c0.y), ph - 2.3, front, 0.5);
  return th;
}

fn scene(frag: vec2f) -> vec4f {
  let sc: f32 = u.res.z;
  let p: vec2f = frag / sc;
  let cell: vec2f = floor(p / u.res.w);
  let by: f32 = bayer8(cell);
  let ig: f32 = ign(cell);
  let ig2: f32 = fract(ig + 0.417);
  let hp: f32 = hash1(cell);
  let g: f32 = u.fin.y;
  let pulse: f32 = u.fin.z;
  let cover: f32 = u.fin.w;
  let reach: f32 = u.fin2.z;
  let rel: vec2f = p - u.drop.xy;
  let r: f32 = length(rel);
  let front: f32 = reach * g * 1.12;

  // Refraction throws each ray sideways by the slope it meets. The Jacobian of where the light
  // lands says how much the surface gathers it; where it passes through zero the rays cross and
  // the light folds into a line, the caustic, drawn one CSS px wide wherever it runs.
  let t0: vec2f = throwAt(p, front);
  let jx: vec2f = vec2f(1.0, 0.0) + throwAt(p + vec2f(1.0, 0.0), front) - t0;
  let jy: vec2f = vec2f(0.0, 1.0) + throwAt(p + vec2f(0.0, 1.0), front) - t0;
  let J: f32 = jx.x * jy.y - jx.y * jy.x;
  let jw: f32 = max(abs(dpdx(J)) + abs(dpdy(J)), 0.000001);
  let fold: f32 = 1.0 - smoothstep(0.5 * sc - 0.4, 0.5 * sc + 0.6, abs(J) / jw);
  let I: f32 = 1.0 / (abs(J) + 0.06);
  // Inside a fold the sheet is lit twice over.
  let inside: f32 = step(J, 0.0);

  let wet: f32 = (1.0 - smoothstep(front - 300.0, front + 1.0, r)) * step(0.02, cover);
  let near: f32 = exp(-r / (170.0 + 70.0 * pulse)) * (0.8 + 0.4 * pulse);
  let mid: f32 = exp(-r / 620.0);
  let paper: vec3f = BG + (hp - 0.5) * 0.012;
  var acc: vec4f = vec4f(paper * cover, cover);
  // Darkfield. Where the light is merely gathered, a wine halftone; where it crowds by the drop,
  // a crimson stipple; where it folds, one razor line: wine far off, broken crimson nearer,
  // whole by the drop, and bone only at the brightest crossings there.
  acc = lay(acc, WINE_D, inkOn((0.06 + 0.85 * smoothstep(1.0, 2.2, I) + 0.3 * inside) * wet, by));
  acc = lay(acc, WINE, inkOn((smoothstep(1.4, 4.0, I) * (0.2 + 0.4 * mid) + inside * 0.2 * mid) * wet, by));
  acc = lay(acc, RED, inkOn(min((smoothstep(2.6, 8.0, I) + 0.25 * inside) * near * 0.6 + smoothstep(3.0, 9.0, I) * 0.12 * mid, 0.6) * wet, ig));
  acc = lay(acc, WINE, fold * wet);
  acc = lay(acc, RED, fold * wet * inkOn(0.2 + 0.4 * mid * mid + 1.2 * near, ig2));
  acc = lay(acc, BONE, fold * wet * step(0.72, hp) * step(0.42, near));

  let sd: f32 = sdDrop(rel);
  let halo: f32 = exp(-max(sd, 0.0) / (9.0 + 16.0 * pulse)) * (0.45 + 0.35 * pulse) * step(0.02, cover);
  acc = lay(acc, RED, inkOn(halo, ig2));
  return inkWipe(dropHot(dropJewel(acc, rel, sd), rel, sd, ig, ig2), rel, by, ig, ig2);
}
`

/* ------------------------------------------------------------------ the fracture */

const FRACTURE = /* wgsl */ `
// Fracture space is the log-polar plane about the drop, scaled so a cell is square on the
// sheet: x is the bearing (it wraps at the lattice's count), y the log of the radius. The map is
// conformal, so cells are splinters at the point of impact and slabs at the edge of the sheet,
// cracks meet at true angles, and the drop lies in the same direction (down y) from everywhere.
// Two lattices, one geometry: the slabs (SH_N bearings) that bar 19's tension cracks run along
// and bar 20 breaks into, and inside a ragged ring about the drop the splinters (SH_NS bearings,
// drawn out along the radius by SH_ST), the micro-fracture where the blow landed.
// A lattice is passed as \`lt\`: (bearings, radial stretch, how hard its pieces are thrown).
const SH_N: f32 = 12.0;
const SH_NS: f32 = 40.0;
const SH_ST: f32 = 0.5;
const SH_R0: f32 = 30.0;
const SH_SPLIT: f32 = 170.0;

fn shQ(rz: vec2f, n: f32, st: f32) -> vec2f {
  let kq: f32 = n / TAU;
  return vec2f(atan2(rz.y, rz.x) * kq + n * 0.5, log(max(length(rz), 2.0) / SH_R0) * kq * st);
}
// The ring where the splinters give way to the slabs, ragged, about the drop (CSS px).
fn shSplit(er: vec2f) -> f32 {
  return SH_SPLIT * (0.78 + 0.5 * vn(er * 2.3 + vec2f(3.1, 7.3)) + 0.12 * vn(er * 9.0 + vec2f(1.7, 2.9)));
}
fn shWrap(id: vec2f, n: f32) -> vec2f { return vec2f(id.x - n * floor(id.x / n), id.y); }
fn shRand(id: vec2f, k: f32, n: f32) -> f32 { return hash1(shWrap(id, n) + vec2f(k * 31.0 + n * 3.0, k * 57.0)); }
fn shSeed(id: vec2f, n: f32) -> vec2f {
  let h: vec2f = hashg(shWrap(id, n) + vec2f(17.0 + n, 43.0));
  return id + 0.5 + h * vec2f(0.37, 0.44);
}
// The sheet at rest: (distance to the nearest crack in cells, that crack's own draw 0..1, how
// nearly it runs along the radius, 0). It is the edge shOn finds while no piece has moved.
fn shCrack(q: vec2f, n: f32) -> vec4f {
  let c: vec2f = floor(q);
  var d1: f32 = 99.0;
  var d2: f32 = 99.0;
  var i1: vec2f = c;
  var i2: vec2f = c;
  var s1: vec2f = c;
  var s2: vec2f = c;
  for (var j: i32 = -1; j <= 1; j++) {
    for (var i: i32 = -1; i <= 1; i++) {
      let jd: vec2f = c + vec2f(f32(i), f32(j));
      let sd: vec2f = shSeed(jd, n);
      let dv: vec2f = sd - q;
      let dd: f32 = dot(dv, dv);
      if (dd < d1) { d2 = d1; s2 = s1; i2 = i1; d1 = dd; s1 = sd; i1 = jd; } else if (dd < d2) { d2 = dd; s2 = sd; i2 = jd; }
    }
  }
  let nb: vec2f = normalize(s2 - s1 + vec2f(0.00001, 0.0));
  let edge: f32 = dot(0.5 * (s1 + s2) - q, nb);
  return vec4f(edge, 0.5 * (shRand(i1, 20.0, n) + shRand(i2, 20.0, n)), abs(nb.x), 0.0);
}
// Tension cracks, before anything has moved: hairlines along the sheet's fracture lines, run out
// from the drop as far as \`crk\` (0..1) has let them. A crack does not creep, it jumps: each
// runs in its own starts, the radial ones lead, and the stretch that has just gone is bone. Near
// the drop they are the splinters' web, ringed off from the slabs' longer runs.
fn shHairlines(acc: vec4f, rel: vec2f, crk: f32, ig: f32, ig2: f32) -> vec4f {
  let r: f32 = max(length(rel), 2.0);
  let er: vec2f = rel / r;
  let rs: f32 = shSplit(er);
  let inner: f32 = step(r, rs);
  let n: f32 = mix(SH_N, SH_NS, inner);
  let st: f32 = mix(1.0, SH_ST, inner);
  let kq: f32 = n / TAU;
  let ck: vec4f = shCrack(shQ(rel, n, st), n);
  // a crack's width in px: the cell's own size along the crack's normal
  let px: f32 = r / kq * mix(1.0, 1.0 / st, 1.0 - ck.z);
  let ring: f32 = 1.0 - smoothstep(0.3, 0.85, abs(r - rs));
  let hairline: f32 = max(1.0 - smoothstep(0.3, 0.85, ck.x * px), ring * step(0.5, crk)) * smoothstep(20.0, 34.0, r);
  let g: f32 = crk * 9.0 + ck.y * 6.0;
  let gone: f32 = clamp((floor(g) - ck.y * 6.0 + 0.6) / 9.0, 0.0, 1.0);
  let snap: f32 = 1.0 - fract(g);
  let lead: f32 = 30.0 + u.fin2.z * 1.25 * pow(gone, 1.3) * (0.1 + 1.3 * ck.y) * (0.55 + 0.45 * ck.z);
  let cracked: f32 = hairline * step(r, lead) * step(0.001, crk);
  let tip: f32 = smoothstep(lead - 110.0, lead, r);
  let lit: f32 = exp(-r / 230.0);
  var o: vec4f = lay(acc, WINE, cracked * inkOn(0.8, ig2));
  o = lay(o, RED, cracked * inkOn(0.3 + 0.9 * lit + 0.5 * tip, ig));
  return lay(o, BONE, cracked * inkOn(max(tip * (0.3 + 0.7 * snap * snap), exp(-r / 380.0) * u.fx.x), ig2));
}`

/* ------------------------------------------------------------------ 01 · shatter */

const SHATTER = /* wgsl */ `
// A lattice for the shatter: (bearings, radial stretch, throw). The splinters are thrown hard.
// The two seeds nearest a point: (nearest id, second id).
fn shNear(q: vec2f, n: f32) -> vec4f {
  let c: vec2f = floor(q);
  var d1: f32 = 99.0;
  var d2: f32 = 99.0;
  var i1: vec2f = c;
  var i2: vec2f = c;
  for (var j: i32 = -1; j <= 1; j++) {
    for (var i: i32 = -1; i <= 1; i++) {
      let id: vec2f = c + vec2f(f32(i), f32(j));
      let dv: vec2f = shSeed(id, n) - q;
      let dd: f32 = dot(dv, dv);
      if (dd < d1) { d2 = d1; i2 = i1; d1 = dd; i1 = id; } else if (dd < d2) { d2 = dd; i2 = id; }
    }
  }
  return vec4f(i1, i2);
}
// How far piece \`id\` has come away (0..1): the crack reaches it, then it is thrown.
fn shSep(id: vec2f, lt: vec3f) -> f32 {
  let sy: f32 = shSeed(id, lt.x).y;
  let rr: f32 = SH_R0 * exp(sy * TAU / (lt.x * lt.y));
  let reached: f32 = smoothstep(0.0, 220.0, u.fin2.z * u.fin.y * 2.2 - rr + 180.0);
  return u.fin.y * reached * (0.4 + 0.6 * shRand(id, 5.0, lt.x));
}
// How near the eye piece \`id\` has tumbled, as its scale: most draw in on themselves as they
// come away (so there is dark between every two) and fall back, a few rear up toward the eye.
fn shDepth(id: vec2f, lt: vec3f) -> f32 {
  return 1.0 - shSep(id, lt) * (-0.06 + 0.3 * shRand(id, 14.0, lt.x));
}
// A point of the sheet carried back to where piece \`id\` lay before it moved: thrown out from the
// drop, slid, turned, and swollen or shrunk by how far it has tumbled toward the eye.
fn shRest(q: vec2f, id: vec2f, lt: vec3f) -> vec2f {
  let s: vec2f = shSeed(id, lt.x);
  let sep: f32 = shSep(id, lt);
  let off: vec2f = sep * lt.z * vec2f((shRand(id, 2.0, lt.x) - 0.5) * 0.24, 0.06 + 0.17 * shRand(id, 3.0, lt.x));
  let ang: f32 = sep * (shRand(id, 4.0, lt.x) - 0.5) * 0.52 * lt.z;
  let rel: vec2f = (q - s - off) / shDepth(id, lt);
  let cs: f32 = cos(ang);
  let sn: f32 = sin(ang);
  return s + vec2f(rel.x * cs + rel.y * sn, rel.y * cs - rel.x * sn);
}
// Is the point on piece \`id\`? (distance to its edge in cells, or -1; the edge's outward normal; 0)
fn shOn(q: vec2f, id: vec2f, lt: vec3f) -> vec4f {
  let qr: vec2f = shRest(q, id, lt);
  let c: vec2f = floor(qr);
  var d1: f32 = 99.0;
  var d2: f32 = 99.0;
  var i1: vec2f = c;
  var s1: vec2f = c;
  var s2: vec2f = c;
  for (var j: i32 = -1; j <= 1; j++) {
    for (var i: i32 = -1; i <= 1; i++) {
      let jd: vec2f = c + vec2f(f32(i), f32(j));
      let sd: vec2f = shSeed(jd, lt.x);
      let dv: vec2f = sd - qr;
      let dd: f32 = dot(dv, dv);
      if (dd < d1) { d2 = d1; s2 = s1; d1 = dd; s1 = sd; i1 = jd; } else if (dd < d2) { d2 = dd; s2 = sd; }
    }
  }
  let mine: f32 = step(length(i1 - id), 0.5);
  let nb: vec2f = normalize(s2 - s1 + vec2f(0.00001, 0.0));
  let edge: f32 = dot(0.5 * (s1 + s2) - qr, nb);
  return vec4f(mix(-1.0, edge, mine), nb, 0.0);
}
// One expanding ring as halftone: a razor crest and a band of ordered dots off it (0..1 coverage).
fn swBand(swd: f32, w: f32, shock: f32) -> f32 {
  return exp(-abs(swd) / w) * shock;
}

fn scene(frag: vec2f) -> vec4f {
  let sc: f32 = u.res.z;
  let p: vec2f = frag / sc;
  let cell: vec2f = floor(p / u.res.w);
  let by: f32 = bayer8(cell);
  let ig: f32 = ign(cell);
  let ig2: f32 = fract(ig + 0.417);
  let hp: f32 = hash1(cell);
  let t: f32 = u.fin.x;
  let pulse: f32 = u.fin.z;
  let cover: f32 = u.fin.w;
  let seal: f32 = u.fin2.w;
  let reach: f32 = u.fin2.z;
  let heat: f32 = u.fx.x;
  let zoom: f32 = u.fx2.x;
  let shockR: f32 = u.fx2.y;
  let shock: f32 = u.fx2.z;
  // The camera pushes in about the drop on the way out. The drop is the page's own mark and
  // never scales; the glass is seen through the push (rz, and r its length). The blast is two
  // rings running out through it: a bone shockwave, and on its heels an arterial compression
  // ring; each is a lens, and the sheet bulges away from the drop along both crests.
  let rel: vec2f = p - u.drop.xy;
  let r0: f32 = max(length(rel), 1.0);
  let swd: f32 = r0 - shockR;
  let trailR: f32 = max(shockR * 0.84 - 36.0, 0.0);
  let swd2: f32 = r0 - trailR;
  let shock2: f32 = shock * 0.9 * step(1.0, trailR);
  let lens: f32 = shock * 16.0 * exp(-swd * swd / 1600.0) - shock2 * 10.0 * exp(-swd2 * swd2 / 900.0);
  let rz: vec2f = rel * (1.0 - lens / r0) / zoom;
  let r: f32 = max(length(rz), 2.0);
  let er: vec2f = rz / r;
  let et: vec2f = vec2f(-er.y, er.x);

  // Two tiers: inside the ragged ring the splinters, outside it the slabs.
  let rs: f32 = shSplit(er);
  let inner: f32 = step(r, rs);
  let lt: vec3f = mix(vec3f(SH_N, 1.0, 1.0), vec3f(SH_NS, SH_ST, 2.8), inner);
  let kq: f32 = lt.x / TAU;
  let q: vec2f = shQ(rz, lt.x, lt.y);
  let pxCell: f32 = r * zoom / kq;

  // The cracks were there before the boom (bar 19's tension lines): the break runs out along
  // them in a fifth of a second.
  let front: f32 = reach * 1.1 * pow(min(1.0, t / 0.2), 0.62);
  let broken: f32 = step(r, front) * step(0.02, cover);
  // The way back: once the pieces are home the cracks knit shut, from the edge of the sheet in
  // to the drop, and what they leave is the whole sheet.
  let knit: f32 = smoothstep(0.0, 0.3, seal * 1.3 - 0.85 * (1.0 - min(r / reach, 1.0)));

  // Which piece is here: the two nearest seeds, and the two nearest where the pieces were thrown
  // from. Of those that cover the point, the one tumbled nearest the eye is in front.
  let nn: vec4f = shNear(q, lt.x);
  let nb: vec4f = shNear(q - vec2f(0.0, 0.14 * u.fin.y * lt.z), lt.x);
  var hit: vec4f = shOn(q, nn.xy, lt);
  var id: vec2f = nn.xy;
  var dep: f32 = mix(-9.0, shDepth(nn.xy, lt), step(0.0, hit.x));
  let h1: vec4f = shOn(q, nn.zw, lt);
  let e1: f32 = mix(-9.0, shDepth(nn.zw, lt), step(0.0, h1.x));
  if (e1 > dep || (dep < -1.0 && h1.x > hit.x)) { hit = h1; id = nn.zw; dep = e1; }
  let h2: vec4f = shOn(q, nb.xy, lt);
  let e2: f32 = mix(-9.0, shDepth(nb.xy, lt), step(0.0, h2.x));
  if (e2 > dep || (dep < -1.0 && h2.x > hit.x)) { hit = h2; id = nb.xy; dep = e2; }
  let h3: vec4f = shOn(q, nb.zw, lt);
  let e3: f32 = mix(-9.0, shDepth(nb.zw, lt), step(0.0, h3.x));
  if (e3 > dep || (dep < -1.0 && h3.x > hit.x)) { hit = h3; id = nb.zw; dep = e3; }
  let sep: f32 = shSep(id, lt);
  // A crack is never thinner than a hair; a knitted one is not there. A cell's px differ along
  // and across the radius on the stretched lattice, so the edge is measured along its own normal.
  var edgePx: f32 = hit.x * pxCell * length(vec2f(hit.y, hit.z / lt.y)) * max(dep, 0.5);
  var nq: vec2f = hit.yz;
  // The seam between the tiers is a crack too, and it opens as the pieces fly.
  let tierPx: f32 = (abs(r - rs) - 6.0 * u.fin.y) * zoom;
  if (tierPx < edgePx) { edgePx = tierPx; nq = vec2f(0.0, -sign(r - rs)); }
  let hair: f32 = 0.5 * (1.0 - knit);
  // At the point of impact there are no pieces, only powder with the light coming through it.
  let core: f32 = smoothstep(22.0, 40.0, r + (hp - 0.5) * 14.0);
  let onPlate: f32 = max(smoothstep(hair - 0.3, hair + 0.3, edgePx) * core, knit);

  // The light is behind the sheet, at the drop, and on the glass it does not carry far.
  let att: f32 = exp(-r / (190.0 + 90.0 * pulse)) * (0.8 + 0.5 * pulse);

  // A piece of volcanic glass, tumbling. Each leans its own way and turns as it flies, so each
  // takes the light differently from moment to moment: a tone, a slow gradient across it, and a
  // band of sheen that sweeps over the face as it turns.
  let loc: vec2f = shRest(q, id, lt) - shSeed(id, lt.x);
  let locS: vec2f = loc.x * et + loc.y * er;
  let spin: f32 = sep * (shRand(id, 16.0, lt.x) - 0.5) * 7.0 + sep * t * (shRand(id, 17.0, lt.x) - 0.5) * 1.6;
  let tang: f32 = shRand(id, 6.0, lt.x) * TAU + spin;
  let tilt: vec2f = vec2f(cos(tang), sin(tang));
  let facing: f32 = 0.5 - 0.5 * dot(tilt, er);
  let sweep: f32 = dot(locS, tilt);
  let grad: f32 = clamp(0.5 + sweep * 0.9, 0.0, 1.0);
  let s0: f32 = (shRand(id, 7.0, lt.x) - 0.5) * 0.55 + sin(spin * 1.3 + shRand(id, 18.0, lt.x) * TAU) * 0.55;
  let band: f32 = exp(-(sweep - s0) * (sweep - s0) / 0.011) * step(0.4, shRand(id, 8.0, lt.x));
  // the nearer the eye, the more of the drop's light a face throws back; the deeper, the darker
  let lift: f32 = clamp((dep - 0.84) * 6.5, 0.0, 1.0);
  let sunk: f32 = clamp((0.9 - dep) * 3.5, 0.0, 1.0);
  // Conchoidal ripples: the arcs a blow leaves in obsidian, struck from beyond the piece's edge.
  let cang: f32 = shRand(id, 9.0, lt.x) * TAU;
  let corner: vec2f = vec2f(cos(cang), sin(cang)) * (0.95 + 0.5 * shRand(id, 10.0, lt.x));
  let cd: f32 = length(loc - corner);
  let arcs: f32 = smoothstep(0.972, 1.0, sin(cd * (20.0 + 18.0 * shRand(id, 11.0, lt.x)))) * step(0.45, shRand(id, 12.0, lt.x)) * exp(-max(cd - 0.75, 0.0) * 3.2);
  // The edge: its outward normal on the sheet, against the light behind and a cold key above left.
  let ns: vec2f = nq.x * et + nq.y * er;
  let toward: f32 = -nq.y;
  let key: f32 = dot(ns, vec2f(-0.6, -0.8));
  let rimPx: f32 = edgePx - hair;
  let open: f32 = smoothstep(0.02, 0.25, sep) * (1.0 - knit);
  let rimW: f32 = 0.95 + 0.9 * open;
  let rimLine: f32 = (1.0 - smoothstep(0.55 * rimW, 1.15 * rimW, rimPx)) * (1.0 - knit);
  // a slab's thickness: a bevel set in from its edge, deeper the further it has tumbled
  let thick: f32 = 3.4 + 1.2 * open + 4.0 * open * (1.0 - inner) * abs(dep - 1.0) * 4.0;
  let bevel: f32 = (1.0 - smoothstep(0.5, 1.1, abs(rimPx - thick))) * open;
  let chamfer: f32 = (1.0 - smoothstep(1.2, thick - 0.4, rimPx)) * (1.0 - rimLine) * (1.0 - knit);
  // the drop's light along an edge that faces it, white-hot by the drop and crimson further out
  let rimHot: f32 = clamp(toward, 0.0, 1.0) * exp(-r / (260.0 + 160.0 * pulse)) * (0.6 + 0.6 * heat);
  // a glint: a short run of an edge that catches the white drop square on, struck as the piece turns
  let glintRun: f32 = smoothstep(0.62, 0.8, vn(vec2f(hit.x * 3.0 + shRand(id, 19.0, lt.x) * 40.0, spin * 1.7)));

  let paper: vec3f = BG + (hp - 0.5) * 0.012;
  var acc: vec4f = vec4f(paper * cover, cover);
  // Ahead of the break the sheet still shows only its tension lines.
  if (u.fx.y > 0.0) { acc = shHairlines(acc, rz, u.fx.y, ig, ig2); }
  // glass: black, faceted in the deep wine, a wine sheen, and crimson only where the drop's light reaches
  var pl: vec4f = vec4f(vec3f(0.017, 0.015, 0.016) + facing * 0.014 * (1.0 - 0.6 * sunk), 1.0);
  pl = lay(pl, WINE_D, inkOn(((0.12 + 0.62 * facing * facing) * (0.3 + 0.7 * grad) + 0.5 * band + 0.5 * arcs + 0.2 * lift) * (1.0 - 0.55 * sunk), by));
  pl = lay(pl, WINE, inkOn(band * (0.35 + 0.4 * facing) + arcs * 0.22 + (0.1 + 0.22 * lift) * smoothstep(0.55, 1.0, facing) * grad, by));
  pl = lay(pl, RED, inkOn(min(band * band * (att * 1.3 + 0.12 * lift), 0.62) + arcs * att * 0.6, ig));
  pl = lay(pl, BONE, inkOn(band * band * band * att * heat * 0.55 * lift, ig2));
  // the chamfer falls dark, and inside it the bevel takes one fine line of light
  pl = lay(pl, vec3f(0.006, 0.005, 0.005), chamfer * 0.75);
  pl = lay(pl, RED, bevel * step(0.05, toward + 0.3 * key) * inkOn(0.25 + 0.9 * rimHot + 0.3 * lift, ig2));
  pl = lay(pl, BONE, bevel * step(0.4, key) * step(0.35, shRand(id, 20.0, lt.x)) * inkOn(0.35 + 0.4 * lift, ig));
  // The fracture rim, razor-hard: wine round every piece that has come away, crimson where the
  // edge faces the drop, a bone core on it near the drop, and bone to the cold key.
  pl = lay(pl, WINE, rimLine * inkOn(0.45 + 0.55 * open, ig2));
  pl = lay(pl, RED, rimLine * step(0.05, toward) * inkOn(min(0.45 * open + toward * (att * 1.6 + 0.45), 0.97), ig2));
  pl = lay(pl, RED, rimLine * open * inkOn(0.5 + 0.5 * rimHot, ig));
  pl = lay(pl, BONE, rimLine * step(0.2, toward) * inkOn(min(rimHot * 1.6, 0.95), ig));
  pl = lay(pl, BONE, rimLine * smoothstep(0.5, 0.85, key) * step(0.4, shRand(id, 13.0, lt.x)) * inkOn(0.35 + 0.45 * shRand(id, 15.0, lt.x), ig));
  pl = lay(pl, BONE, max(rimLine, bevel) * glintRun * step(0.0, toward) * open * step(0.25, rimHot + 0.25 * lift));

  // the abyss between the pieces: black, with the drop's light coming up through it near the
  // drop, and that light is as white as the drop is hot
  var ab: vec4f = vec4f(0.004, 0.003, 0.003, 1.0);
  let mote: f32 = vn(vec2f(q.x * 5.0, 3.0)) * vn(vec2f(q.x * 13.0 + 7.0, q.y * 1.7));
  let glow: f32 = exp(-r / (38.0 + 30.0 * pulse)) * (0.75 + 0.3 * pulse) * (0.25 + 2.4 * mote);
  ab = lay(ab, WINE_D, inkOn(att * 1.5, by));
  ab = lay(ab, WINE, inkOn(att * 0.7, by));
  ab = lay(ab, RED, inkOn(min(glow, 0.7), ig));
  ab = lay(ab, BONE, inkOn(min(glow, 0.7) * heat * 0.5 * exp(-r / 60.0), ig2));
  ab = lay(ab, BONE, step(0.99, hp) * step(0.55, glow));
  // Glass dust hanging in the gaps, catching crimson, and here and there a molten grain, bone at
  // its heart, that drifts on the slow air; the knit draws it all back into the seams.
  let open2: f32 = step(0.1, sep) * step(r, front) * (1.0 - knit);
  let dustC: vec2f = floor((p + vec2f(3.0 * sin(t * 0.7), -t * 2.5)) / u.res.w);
  let dust: f32 = hash1(dustC + vec2f(13.0, 71.0));
  ab = lay(ab, RED, step(0.991, dust) * open2);
  ab = lay(ab, WINE, step(0.975, dust) * (1.0 - step(0.991, dust)) * open2);
  ab = lay(ab, BONE, step(0.9985, dust) * open2 * step(0.2, att + 0.3 * heat));

  var shard: vec4f = mix(ab, pl, onPlate);
  // A crack knits with a bead of light running in along it, crimson and a bone heart, and
  // behind the bead there is no piece and no seam, only the sheet.
  let seam: f32 = 1.0 - smoothstep(0.4, 1.15, edgePx);
  let weld: f32 = 4.0 * knit * (1.0 - knit);
  shard = mix(shard, vec4f(paper, 1.0), knit);
  shard = lay(shard, RED, seam * inkOn(weld * 0.95, ig));
  shard = lay(shard, BONE, seam * inkOn(weld * weld * 0.6, ig2));
  acc = mix(acc, shard, broken * min(1.0, cover * 1.2));

  // The shockwave: one crisp bone ring out of the drop, a halftone of bone dots running ahead of
  // it and crimson ones in its wake, white-hot while it is young.
  let swa: f32 = abs(swd);
  let swW: f32 = 1.2 + 2.8 * shock;
  let live1: f32 = step(0.02, shock);
  let crest: f32 = (1.0 - smoothstep(0.35 * swW, swW, swa)) * live1;
  acc = lay(acc, RED, crest * inkOn(0.5 + shock, ig2));
  acc = lay(acc, BONE, (1.0 - smoothstep(0.25 * swW, 0.75 * swW, swa)) * inkOn((shock - 0.2) * 2.0, ig) * live1);
  acc = lay(acc, BONE, inkOn(swBand(swd, 7.0 + 10.0 * shock, shock) * 0.55 * step(0.0, swd), by) * live1);
  acc = lay(acc, RED, inkOn(swBand(swd, 20.0 + 34.0 * shock, shock) * 0.6 * step(swd, 0.0), by) * live1);
  // And on its heels the compression: a heavier arterial ring, its own halftone band behind it.
  let live2: f32 = step(0.02, shock2);
  let swW2: f32 = 2.0 + 4.0 * shock2;
  let crest2: f32 = (1.0 - smoothstep(0.4 * swW2, swW2, abs(swd2))) * live2;
  acc = lay(acc, RED, crest2 * inkOn(0.45 + shock2, ig));
  acc = lay(acc, WINE, inkOn(swBand(swd2, 26.0 + 30.0 * shock2, shock2) * 0.9 * step(swd2, 0.0), by) * live2);
  acc = lay(acc, RED, inkOn(swBand(swd2 + 9.0, 7.0 + 8.0 * shock2, shock2) * 0.8 * step(swd2, 0.0), by) * live2);

  let sd: f32 = sdDrop(rel);
  // The blast at the heart: for a breath after the boom the drop is a white-hot point with a
  // crimson burst round it, tight, never a wash.
  let blast: f32 = exp(-max(sd, 0.0) / (10.0 + 46.0 * pulse)) * pulse * step(0.02, cover);
  let halo: f32 = exp(-max(sd, 0.0) / (8.0 + 12.0 * pulse)) * (0.4 + 0.3 * pulse) * step(0.02, cover);
  acc = lay(acc, RED, inkOn(max(halo, blast * 1.1), ig2));
  acc = lay(acc, BONE, inkOn(blast * blast * heat * 0.85, ig));
  return inkWipe(dropHot(dropJewel(acc, rel, sd), rel, sd, ig, ig2), rel, by, ig, ig2);
}`

const SCENE_SRC: Record<GpuScene, string> = { storm: FRACTURE + STORM, shatter: FRACTURE + SHATTER, bloom: BLOOM, caustic: CAUSTIC }

/* ================================================================== lowering to GLSL ES 3.00 */

function toGlsl(src: string): string {
  return src
    .replace(/fn (\w+)\(([^)]*)\)\s*(?:->\s*(\w+)\s*)?\{/g, (_m, name: string, args: string, ret?: string) => {
      const list = args.trim() === "" ? "" : args.split(",").map(a => {
        const [n, ty] = a.split(":").map(x => x.trim())
        return `${ty} ${n}`
      }).join(", ")
      return `${ret ?? "void"} ${name}(${list}) {`
    })
    .replace(/\b(?:let|var) (\w+): (\w+)/g, "$2 $1")
    .replace(/\bconst (\w+): (\w+)/g, "const $2 $1")
    .replace(/\bvec([234])f\b/g, "vec$1")
    .replace(/\bf32\b/g, "float")
    .replace(/\bi32\b/g, "int")
    .replace(/\bu32\b/g, "uint")
    .replace(/\batan2\b/g, "atan")
    .replace(/\bdpdx\b/g, "dFdx")
    .replace(/\bdpdy\b/g, "dFdy")
}

const WGSL_BLOCK = `
struct Block {
  ${BLOCK_FIELDS.map(f => `${f}: vec4f,`).join("\n  ")}
  rings: array<vec4f, ${MAX_RINGS}>,
}
@group(0) @binding(0) var<uniform> u: Block;
`
const GLSL_BLOCK = `#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform Block {
  ${BLOCK_FIELDS.map(f => `vec4 ${f};`).join("\n  ")}
  vec4 rings[${MAX_RINGS}];
} u;
`

const wgslField = (scene: GpuScene) => `${WGSL_BLOCK}${COMMON}${SCENE_SRC[scene]}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let q = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  return vec4f(q * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return scene(pos.xy); }
`
const WGSL_MARKS = `${WGSL_BLOCK}${COMMON}${MARKS}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec4f,
  @location(1) dim: vec4f,
  @location(2) seed: f32,
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) a: vec4f, @location(1) b: vec4f) -> VOut {
  let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u));
  let axis = a.zw - a.xy;
  let len = length(axis);
  var dir = vec2f(0.0, 1.0);
  if (len > 0.0001) { dir = axis / len; }
  let nor = vec2f(-dir.y, dir.x);
  let pad = b.x * 0.5 + 1.5;
  let s = mix(-pad, len + pad, corner.x);
  let d = mix(-pad, pad, corner.y);
  let css = a.xy + dir * s + nor * d;
  var o: VOut;
  o.pos = vec4f(css.x * u.res.z / u.res.x * 2.0 - 1.0, 1.0 - css.y * u.res.z / u.res.y * 2.0, 0.0, 1.0);
  o.uv = vec4f(s, d, dir);
  o.dim = vec4f(len, b.x, b.y, b.z);
  o.seed = b.w;
  return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4f { return mark(v.pos.xy, v.uv, v.dim, v.seed); }
`

const GLSL_FIELD_VS = `#version 300 es
void main() {
  vec2 q = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(q * 2.0 - 1.0, 0.0, 1.0);
}`
const glslField = (scene: GpuScene) => `${GLSL_BLOCK}${toGlsl(COMMON)}${toGlsl(SCENE_SRC[scene])}
out vec4 o;
void main() { o = scene(vec2(gl_FragCoord.x, u.res.y - gl_FragCoord.y)); }
`
const GLSL_MARKS_VS = `${GLSL_BLOCK}
layout(location = 0) in vec4 a;
layout(location = 1) in vec4 b;
out vec4 vUv;
out vec4 vDim;
out float vSeed;
void main() {
  vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
  vec2 axis = a.zw - a.xy;
  float len = length(axis);
  vec2 dir = len > 0.0001 ? axis / len : vec2(0.0, 1.0);
  vec2 nor = vec2(-dir.y, dir.x);
  float pad = b.x * 0.5 + 1.5;
  float s = mix(-pad, len + pad, corner.x);
  float d = mix(-pad, pad, corner.y);
  vec2 css = a.xy + dir * s + nor * d;
  gl_Position = vec4(css.x * u.res.z / u.res.x * 2.0 - 1.0, 1.0 - css.y * u.res.z / u.res.y * 2.0, 0.0, 1.0);
  vUv = vec4(s, d, dir);
  vDim = vec4(len, b.x, b.y, b.z);
  vSeed = b.w;
}`
const GLSL_MARKS_FS = `${GLSL_BLOCK}${toGlsl(COMMON)}${toGlsl(MARKS)}
in vec4 vUv;
in vec4 vDim;
in float vSeed;
out vec4 o;
void main() { o = mark(vec2(gl_FragCoord.x, u.res.y - gl_FragCoord.y), vUv, vDim, vSeed); }
`

/* ================================================================== the canvas */

/**
 * The most canvas px per CSS px. Every tone is a dither one CSS px to the cell, so past that the
 * press would only be printing each dot again: on a 2x Retina screen it prints at 1, a quarter of
 * the fragments, and the compositor blows each canvas px up into an exact 2x2 block of device px.
 */
const MAX_SCALE = 1.25

/**
 * Canvas px per CSS px for a screen of `dpr`: the device's own ratio up to MAX_SCALE, and past it
 * the device's ratio over a whole number, so every canvas px is a whole block of device px (2x
 * and 3x screens print at 1; 2.5x at 1.25) and the halftone lands square, never resampled.
 */
export function pressScale(dpr: number): number {
  const d = dpr > 0 ? dpr : 1
  if (d <= MAX_SCALE) return d
  // (A 1.5x screen has no whole ratio at or under the cap that keeps a cell a canvas px: cap it.)
  const s = d / Math.ceil(d / MAX_SCALE - 1e-6)
  return s >= 1 ? s : MAX_SCALE
}

function makeCanvas(): HTMLCanvasElement {
  const c = document.createElement("canvas")
  c.setAttribute("aria-hidden", "true")
  c.dataset.rqfxLayer = "gpu"
  // Pixelated: each canvas px is a whole block of device px, shown as the hard dot it is.
  c.style.cssText = "width:100vw;height:100vh;z-index:31;image-rendering:pixelated;"
  return c
}

/** Fit the backing store to the viewport; returns canvas px per CSS px. */
function fit(canvas: HTMLCanvasElement, quality: number): number {
  const scale = pressScale(window.devicePixelRatio || 1) * quality
  const w = Math.max(1, Math.round(window.innerWidth * scale))
  const h = Math.max(1, Math.round(window.innerHeight * scale))
  if (canvas.width !== w) canvas.width = w
  if (canvas.height !== h) canvas.height = h
  return scale
}

/* ------------------------------------------------------------------ WebGPU */

// WebGPU's flag constants, by value (lib.dom types the interfaces but not these globals).
const STAGE_VERTEX = 1, STAGE_FRAGMENT = 2
const BUFFER_COPY_DST = 8, BUFFER_VERTEX = 32, BUFFER_UNIFORM = 64

async function makeWebGpu(): Promise<RequiemGpu | null> {
  const gpu = typeof navigator !== "undefined" ? navigator.gpu : undefined
  if (!gpu) return null
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null)
  const device = adapter ? await adapter.requestDevice().catch(() => null) : null
  if (!device) return null
  const canvas = makeCanvas()
  const context = canvas.getContext("webgpu") as GPUCanvasContext | null
  if (!context) { device.destroy(); return null }
  const format = gpu.getPreferredCanvasFormat()
  context.configure({ device, format, alphaMode: "premultiplied" })

  // Any shader or pipeline the device rejects sends the whole press to WebGL2.
  device.pushErrorScope("validation")
  const layout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: STAGE_VERTEX | STAGE_FRAGMENT, buffer: { type: "uniform" } }],
  })
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const blend: GPUBlendState = {
    color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
  }
  const modules: GPUShaderModule[] = []
  const module = (code: string) => { const m = device.createShaderModule({ code }); modules.push(m); return m }
  const fields = {} as Record<GpuScene, GPURenderPipeline>
  for (const scene of GPU_SCENES) {
    const m = module(wgslField(scene))
    fields[scene] = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module: m, entryPoint: "vs" },
      fragment: { module: m, entryPoint: "fs", targets: [{ format, blend }] },
      primitive: { topology: "triangle-list" },
    })
  }
  const mm = module(WGSL_MARKS)
  const marksPipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: {
      module: mm, entryPoint: "vs",
      buffers: [{
        arrayStride: MARK_FLOATS * 4, stepMode: "instance",
        attributes: [{ shaderLocation: 0, offset: 0, format: "float32x4" }, { shaderLocation: 1, offset: 16, format: "float32x4" }],
      }],
    },
    fragment: { module: mm, entryPoint: "fs", targets: [{ format, blend }] },
    primitive: { topology: "triangle-strip" },
  })
  const infos = await Promise.all(modules.map(m => m.getCompilationInfo()))
  const scopeError = await device.popErrorScope()
  const errors = infos.flatMap(i => i.messages.filter(x => x.type === "error").map(x => `${x.lineNum}:${x.linePos} ${x.message}`))
  if (scopeError) errors.push(scopeError.message)
  if (errors.length > 0) {
    console.warn(`requiem gpu: WebGPU rejected the shaders, using WebGL2\n${errors.join("\n")}`)
    device.destroy()
    return null
  }

  const ubuf = device.createBuffer({ size: UNIFORM_FLOATS * 4, usage: BUFFER_UNIFORM | BUFFER_COPY_DST })
  const mbuf = device.createBuffer({ size: MAX_MARKS * MARK_FLOATS * 4, usage: BUFFER_VERTEX | BUFFER_COPY_DST })
  const bind = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: ubuf } }] })
  let lost = false
  void device.lost.then(() => { lost = true })
  let scale = fit(canvas, 1)

  return {
    backend: "webgpu",
    canvas,
    get scale() { return scale },
    mount() { if (!canvas.isConnected) document.body.appendChild(canvas) },
    unmount() { canvas.remove() },
    resize(quality = 1) { scale = fit(canvas, quality) },
    draw(scene, uniforms, marksBuf, marks) {
      if (lost) return
      const n = Math.min(marks, MAX_MARKS)
      device.queue.writeBuffer(ubuf, 0, uniforms.buffer, uniforms.byteOffset, UNIFORM_FLOATS * 4)
      if (n > 0) device.queue.writeBuffer(mbuf, 0, marksBuf.buffer, marksBuf.byteOffset, n * MARK_FLOATS * 4)
      const enc = device.createCommandEncoder()
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: context.getCurrentTexture().createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" }],
      })
      pass.setBindGroup(0, bind)
      pass.setPipeline(fields[scene])
      pass.draw(3)
      if (n > 0) {
        pass.setPipeline(marksPipeline)
        pass.setVertexBuffer(0, mbuf)
        pass.draw(4, n)
      }
      pass.end()
      device.queue.submit([enc.finish()])
    },
  }
}

/* ------------------------------------------------------------------ WebGL2 */

function makeWebGl2(): RequiemGpu | null {
  const canvas = makeCanvas()
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, powerPreference: "high-performance" })
  if (!gl) return null
  const link = (vs: string, fs: string, what: string): WebGLProgram | null => {
    const prog = gl.createProgram()
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const sh = gl.createShader(type)!
      gl.shaderSource(sh, src)
      gl.compileShader(sh)
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        console.warn(`requiem gpu: WebGL2 ${what} shader\n${gl.getShaderInfoLog(sh) ?? ""}`)
        return null
      }
      gl.attachShader(prog, sh)
      gl.deleteShader(sh)
    }
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.warn(`requiem gpu: WebGL2 ${what} link\n${gl.getProgramInfoLog(prog) ?? ""}`)
      return null
    }
    gl.uniformBlockBinding(prog, gl.getUniformBlockIndex(prog, "Block"), 0)
    return prog
  }
  const fields = {} as Record<GpuScene, WebGLProgram>
  for (const scene of GPU_SCENES) {
    const prog = link(GLSL_FIELD_VS, glslField(scene), scene)
    if (!prog) return null
    fields[scene] = prog
  }
  const marksProg = link(GLSL_MARKS_VS, GLSL_MARKS_FS, "marks")
  if (!marksProg) return null

  const ubo = gl.createBuffer()
  gl.bindBuffer(gl.UNIFORM_BUFFER, ubo)
  gl.bufferData(gl.UNIFORM_BUFFER, UNIFORM_FLOATS * 4, gl.DYNAMIC_DRAW)
  gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo)
  const fieldVao = gl.createVertexArray()
  const marksVao = gl.createVertexArray()
  const mbuf = gl.createBuffer()
  gl.bindVertexArray(marksVao)
  gl.bindBuffer(gl.ARRAY_BUFFER, mbuf)
  gl.bufferData(gl.ARRAY_BUFFER, MAX_MARKS * MARK_FLOATS * 4, gl.DYNAMIC_DRAW)
  for (let k = 0; k < 2; k++) {
    gl.enableVertexAttribArray(k)
    gl.vertexAttribPointer(k, 4, gl.FLOAT, false, MARK_FLOATS * 4, k * 16)
    gl.vertexAttribDivisor(k, 1)
  }
  gl.bindVertexArray(null)
  gl.disable(gl.DEPTH_TEST)
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
  gl.clearColor(0, 0, 0, 0)
  let scale = fit(canvas, 1)

  return {
    backend: "webgl2",
    canvas,
    get scale() { return scale },
    mount() { if (!canvas.isConnected) document.body.appendChild(canvas) },
    unmount() { canvas.remove() },
    resize(quality = 1) { scale = fit(canvas, quality) },
    draw(scene, uniforms, marksBuf, marks) {
      if (gl.isContextLost()) return
      const n = Math.min(marks, MAX_MARKS)
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.bindBuffer(gl.UNIFORM_BUFFER, ubo)
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, uniforms, 0, UNIFORM_FLOATS)
      gl.useProgram(fields[scene])
      gl.bindVertexArray(fieldVao)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      if (n > 0) {
        gl.useProgram(marksProg)
        gl.bindVertexArray(marksVao)
        gl.bindBuffer(gl.ARRAY_BUFFER, mbuf)
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, marksBuf, 0, n * MARK_FLOATS)
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n)
      }
      gl.bindVertexArray(null)
    },
  }
}

/* ================================================================== the press, built once */

let press: RequiemGpu | null = null
let building: Promise<RequiemGpu | null> | null = null

/** Build the press (once) ahead of the first bar; resolves to its backend, or null with no GPU at all. */
export function warmRequiemGpu(): Promise<RequiemGpu | null> {
  building ??= (async () => {
    const forced = typeof location !== "undefined" ? new URLSearchParams(location.search).get("gpu") : null
    const built = (forced === "webgl2" ? null : await makeWebGpu().catch(() => null)) ?? makeWebGl2()
    press = built
    return built
  })()
  return building
}

/** The press if it is built, else null (it may still be building: call `warmRequiemGpu`). */
export function requiemGpu(): RequiemGpu | null {
  return press
}