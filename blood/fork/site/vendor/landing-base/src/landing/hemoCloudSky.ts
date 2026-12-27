/**
 * Midnight cotton candy. Orthographic SDF impostors: march six sculptures into a small
 * normal/depth atlas once per context. Keep the light, view and atmosphere live. Moving
 * the camera then costs a few filtered reads per cloud pixel, not another volume march.
 *
 * The sky is also a stage. Run #2 (requiemStageFx.ts) drives it live through `hemo:sky`
 * (or `setHemoSkyDrive`): the moon breathes, swells to a supermoon and wears a prismatic
 * corona, the aurora wakes and throws rays, comets streak behind the clouds, and at bar 18 an
 * obsidian disc eclipses the moon while the clouds chill to storm-black and wine. At rest every
 * channel is zero (moonScale 1) and the sky is exactly the calm one.
 *
 * The moon's far side is a carved basalt furnace. The turn uncovers it,
 * the fire ignites the cloud banks, and the eclipse suspends the rain.
 * A hemo:moon-peek reveals the sculpture without summoning the storm.
 */

/** One frame of the sky's live drive. Every channel is eased here, so callers may jump. */
export interface HemoSkyDrive {
  /** 0 calm .. 1 supernova: concert moonlight on the clouds and the sky, faster drift. */
  intensity: number
  /** The moon's radius against its calm size (1 .. 3.4). */
  moonScale: number
  /** 0..1: the obsidian disc over the moon, the crimson corona, the storm-black clouds. */
  eclipse: number
  /** A beat's kick (0..1), taken as an impulse: the moon breathes and the moonlight pulses. */
  kickPulse: number
  /** The aurora's wake (0..~2.5): brighter ribbons, then prismatic rays and the halo. */
  auroraBoost: number
  /** How many comets streak behind the clouds (0..1, five lanes). */
  cometBoost: number
  /** How much faster the moon spins and the corona turns (0..~3). */
  spinBoost: number
  /** A phase offset for every prismatic colour (radians-ish, any value). */
  hueShift: number
  /** 0 the sweet face toward you .. 1 the moon turned all the way round, its evil face on you. */
  faceTurn: number
  /** 0..1: volcanic faults, solar prominences and firelight on the clouds. */
  firePower: number
  /** 0..1: how hot the throat and the hellish underlight burn. */
  rage: number
  /** 0..1: how hard the eyes blaze (they pulse on every kick). */
  eyeGlare: number
  /** The separation of the stone dental arches, and the hush before ignition. */
  jawOpen?: number
  /** Beam contact on the sheet, in viewport CSS pixels. */
  blastX?: number
  blastY?: number
  solo?: number
  /** Follow-spot axis, from the source to the pool in viewport CSS pixels. */
  spotX?: number
  spotY?: number
  poolX?: number
  poolY?: number
  /** Cloud weather: rain density, storm build, lightning envelope and channel seed. */
  rain?: number
  thunder?: number
  lightning?: number
  strike?: number
}

export const HEMO_SKY_EVENT = "hemo:sky"

const REST: Readonly<HemoSkyDrive> = {
  intensity: 0, moonScale: 1, eclipse: 0, kickPulse: 0, auroraBoost: 0, cometBoost: 0, spinBoost: 0, hueShift: 0,
  blastX: 0, blastY: 0,
  spotX: 0, spotY: 0, poolX: 0, poolY: 0,
  faceTurn: 0, firePower: 0, rage: 0, eyeGlare: 0, jawOpen: 0, solo: 0, rain: 0, thunder: 0, lightning: 0, strike: 0,
}

type DriveKey = keyof HemoSkyDrive
const DRIVE_KEYS = Object.keys(REST) as DriveKey[]
/** Where the live channels are heading (kickPulse is an impulse and never stored). */
const goal: HemoSkyDrive = { ...REST }
/** A kick that arrived since the last frame. */
let kickIn = 0

/** Drive the sky (a partial frame updates only the named channels; null puts it to rest). */
export function setHemoSkyDrive(drive: Partial<HemoSkyDrive> | null): void {
  if (!drive) {
    Object.assign(goal, REST)
    kickIn = 0
    return
  }
  for (const key of DRIVE_KEYS) {
    const v = drive[key]
    if (typeof v !== "number" || !Number.isFinite(v)) continue
    if (key === "kickPulse") kickIn = Math.max(kickIn, Math.min(1, Math.max(0, v)))
    else goal[key] = v
  }
}

/** Turn the moon round for a moment to show what is on its back (the moon's secret). */
export const HEMO_MOON_PEEK_EVENT = "hemo:moon-peek"
/** How long the peek takes, there and back (s). */
const PEEK_S = 2.2

/** The moon as last drawn, in client px (centre and radius); null while no sky is mounted. */
export interface HemoMoonRect { x: number; y: number; r: number }
declare global {
  interface Window { __hemoMoonPos?: HemoMoonRect | null }
}
let moonAt: HemoMoonRect | null = null

/** Where the moon is on screen right now, or null when there is no sky. */
export function getHemoMoonRect(): HemoMoonRect | null {
  return moonAt ? { ...moonAt } : null
}

/** Whether a client point lands on the moon (a touch generous at the limb). */
export function hitTestHemoMoon(clientX: number, clientY: number): boolean {
  if (!moonAt) return false
  return Math.hypot(clientX - moonAt.x, clientY - moonAt.y) <= moonAt.r * 1.08 + 4
}

/** The eased channels as drawn, plus the clocks they run. */
interface SkyState {
  intensity: number
  moonScale: number
  eclipse: number
  kick: number
  aurora: number
  comet: number
  spinBoost: number
  hue: number
  /** The moon's sway clock and the clouds' drift clock, both sped up by the drive. */
  spin: number
  drift: number
  /** The turn eases through a lag stage, so the moon starts and stops its swing with weight. */
  turnLag: number
  turnEase: number
  fireEase: number
  rageEase: number
  glareEase: number
  /** The peek's age (s), or -1. */
  peek: number
  /** As drawn: the eased drive or the peek, whichever is further on. */
  faceTurn: number
  fire: number
  rage: number
  jawOpen: number
  solo: number
  rain: number
  thunder: number
  fall: number
  frozen: boolean
  glare: number
}
const restState = (): SkyState => ({
  intensity: 0, moonScale: 1, eclipse: 0, kick: 0, aurora: 0, comet: 0, spinBoost: 0, hue: 0, spin: 0, drift: 0,
  jawOpen: 0, solo: 0, rain: 0, thunder: 0, fall: 0, frozen: false,
  turnLag: 0, turnEase: 0, fireEase: 0, rageEase: 0, glareEase: 0, peek: -1, faceTurn: 0, fire: 0, rage: 0, glare: 0,
})

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a)/(b - a)))
  return t*t*(3 - 2*t)
}

/**
 * The moon's yaw: a gentle sway that never shows the far side, then `turn` swings it round by π.
 * The turn leans early (0.35 is already ~87 degrees round), so a part turn shows an eye at the limb.
 */
function moonYaw(s: SkyState): number {
  const sway = .2*Math.sin(s.spin) + .07*Math.sin(s.spin*2.3 + 1.1)
  const turn = Math.min(1, Math.max(0, s.faceTurn))
  return sway*(1 - .78*turn) + (turn + .15*Math.sin(Math.PI*turn))*Math.PI
}
const vertex = `#version 300 es
uniform vec4 rect;
out vec2 uv;
void main() {
  uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  gl_Position = vec4((rect.xy + uv * rect.zw) * 2. - 1., 0., 1.);
}`

const fragment = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 result;
`

const sculpt = fragment + `
uniform highp sampler3D wisps;
uniform vec4 lobes[12];

float smin(float a, float b, float k) {
  float h = max(0., k - abs(a-b));
  return min(a,b) - h*h*(.25/k);
}

float field(vec3 p) {
  float d = 4.;
  for (int i=0; i<12; ++i) {
    vec4 l = lobes[i];
    d = smin(d, length(p-l.xyz) - l.w, i<6 ? .104 : .072);
  }
  // Three octaves of trilinear value noise, in object space. Keep the small
  // billows a fraction of the radius so the outline stays soft, not smoky.
  vec3 q = p * (6. / 32.);
  float f = texture(wisps, q).r + .43*texture(wisps, q*2.07).r + .18*texture(wisps, q*4.31).r;
  return d + (f - .805) * .023;
}

void main() {
  vec3 p = vec3((uv-.5) * vec2(2.,1.2), .68);
  // A tangent ray can skim one lobe before hitting the next one. Keep the
  // closest approach for sub-texel coverage even when we exhaust the steps.
  float nearest = 1., z = p.z;
  for (int i=0; i<48; ++i) {
    float d = field(p);
    if (d < nearest) { nearest = d; z = p.z; }
    if (d < .0006 || p.z < -.36) break;
    p.z -= d*.86;
  }
  if (nearest > .005) { result = vec4(0.); return; }
  p.z = z;
  float coverage = 1.-smoothstep(.0007,.005,nearest);
  vec2 e = vec2(.009,0.);
  vec3 n = normalize(vec3(
    field(p+e.xyy)-field(p-e.xyy),
    field(p+e.yxy)-field(p-e.yxy),
    field(p+e.yyx)-field(p-e.yyx)));
  result = vec4(n.xy*.5+.5, p.z+.34, 1.) * coverage;
}`

const atmosphere = fragment + `
uniform vec2 size;
uniform vec2 pixelSize;
uniform vec2 act; // jaw opening, solo
uniform vec2 impact;
uniform vec3 moon;
uniform float clock;
uniform float yaw;
// The live drive: intensity, moonScale, eclipse, kick; aurora, comets, spin, hue;
// the far side: faceTurn, firePower, rage, eyeGlare.
uniform vec4 uDrive;
uniform vec4 uFx;
uniform vec4 uEvil;

float hash(vec2 p) {
  vec3 v = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  v += dot(v, v.yzx+33.33);
  return fract((v.x+v.y)*v.z);
}

vec3 prism(float h) { return .5+.5*cos(6.2832*(h+vec3(0.,.33,.67))); }

// Up to five comets, one lane each: a lane fires every few seconds from a fresh spot in the
// upper sky, streaks down and across, and fades. The boost opens the lanes one by one.
vec3 comets(vec2 p, float boost, float t) {
  vec3 acc = vec3(0.);
  for (int i=0; i<5; ++i) {
    float k = float(i);
    float show = clamp(boost*5.-k, 0., 1.);
    if (show <= 0.) break;
    float period = 2.3 + .9*k;
    float s = t/period + k*.381;
    float cyc = floor(s);
    float age = fract(s)*period;
    float life = .95 + .3*hash(vec2(cyc, k+3.));
    if (age > life) continue;
    float s1 = hash(vec2(cyc, k*7.1+1.)), s2 = hash(vec2(k*3.3+2., cyc+1.7)), s3 = hash(vec2(cyc*1.3+.5, k+9.));
    vec2 start = vec2(size.x*(.22+.78*s1), size.y*(-.02+.28*s2));
    vec2 dir = normalize(vec2(-(.55+.7*s3), .3+.3*s1));
    vec2 d = p - (start + dir*mix(620.,1100.,s2)*age);
    float along = -dot(d, dir);
    float across = abs(d.x*dir.y - d.y*dir.x);
    float w = 1.1 + max(along,0.)*.010;
    float tail = smoothstep(-2.,5.,along)*exp(-max(along,0.)/(150.+260.*boost))*exp(-across*across/(w*w));
    float r2 = dot(d,d);
    float head = exp(-r2/7.) + .35*exp(-r2/90.);
    float fade = smoothstep(0.,.1,age)*(1.-smoothstep(life*.65,life,age));
    vec3 col = mix(vec3(1.,.86,.55), mix(vec3(1.,.56,.78), vec3(.62,.9,1.), s3), s1);
    acc += (col*tail*.9 + vec3(1.,.97,.94)*head*1.3)*fade*show;
  }
  return acc;
}

vec3 stars(vec2 p, float stepSize, float ray) {
  vec2 cell = floor(p/stepSize);
  float seed = hash(cell);
  vec2 q = (fract(p/stepSize)-.22-.56*vec2(hash(cell+5.4),hash(cell-7.1))) * stepSize;
  float r = length(q);
  if (r > 17. || seed < .31) return vec3(0.);
  float pulse = .77+.22*sin(clock*(1.2+seed)+seed*60.);
  vec2 a = sqrt(abs(q)*vec2(1.15,1.));
  float sparkle = 1.-smoothstep(1.95,2.52,(a.x+a.y)/(pulse*(.6+.78*seed)));
  float dotLight = 1.-smoothstep(.25*seed, .75+seed, r);
  float light = mix(dotLight*.75, sparkle+exp(-r*.23)*.28, ray);
  return mix(vec3(1.,.51,.71),vec3(1.,.85,.55),smoothstep(.38,.65,seed))*light*pulse;
}

// The strawberry moon is a real sphere: an analytic hit, a slow spin about a tilted axis,
// and a 3D heightfield (FBM maria, bowl-and-rim craters) whose finite-difference gradient
// bends the normal, so every crater carries a lit far wall and a recessed near wall.
float hash3(vec3 p) {
  p = fract(p*vec3(.1031,.1030,.0973));
  p += dot(p, p.yxz+33.33);
  return fract((p.x+p.y)*p.z);
}

float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f*f*f*(f*(f*6.-15.)+10.);
  return mix(mix(mix(hash3(i),hash3(i+vec3(1,0,0)),f.x),
                 mix(hash3(i+vec3(0,1,0)),hash3(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hash3(i+vec3(0,0,1)),hash3(i+vec3(1,0,1)),f.x),
                 mix(hash3(i+vec3(0,1,1)),hash3(i+1.),f.x),f.y),f.z);
}

// Maria: three octaves of low-frequency value noise, biased into broad soft seas.
float maria(vec3 o) {
  float f = noise3(o*1.7+3.1)*.56 + noise3(o*3.6-1.7)*.29 + noise3(o*7.9+.4)*.15;
  return smoothstep(.45,.7,f);
}

// A crater with a flat floor, a steep wall and a raised rim that fades into ejecta.
float bowl(float x) {
  return mix(-1.,0.,smoothstep(.12,1.,x)) + .42*exp(-(x-1.)*(x-1.)*17.) - .42*exp(-17.);
}

// One octave of scattered craters: a jittered 3D lattice, one candidate per cell.
// Returns height and fresh-ejecta brightness.
vec2 craters(vec3 o, float scale, float keep, float seed) {
  vec3 g = o*scale, id = floor(g), f = g-id;
  vec2 acc = vec2(0.);
  for (int z=-1; z<=1; ++z) for (int y=-1; y<=1; ++y) for (int x=-1; x<=1; ++x) {
    vec3 c = id+vec3(x,y,z);
    if (hash3(c+seed) > keep) continue;
    vec3 at = vec3(x,y,z) + .2 + .6*vec3(hash3(c+seed+11.),hash3(c+seed+23.),hash3(c+seed+37.));
    float size = .24 + .22*hash3(c+seed+51.);
    float d = length(f-at)/size;
    if (d > 2.2) continue;
    float age = hash3(c+seed+67.);
    acc += vec2(bowl(d)*size*(.55+.45*age), age*exp(-(d-1.)*(d-1.)*4.)*step(.6,age));
  }
  return acc/scale;
}

// Hand-placed landmarks so the spin always brings a recognisable face around.
const vec4 LANDMARKS[7] = vec4[7](
  vec4(-.32,-.34,.89,.25), vec4(.55,.23,.80,.15), vec4(-.12,.62,.78,.18),
  vec4(.82,-.42,.40,.21), vec4(-.85,.18,-.50,.23), vec4(.15,-.70,-.70,.17),
  vec4(.40,.30,-.87,.27));

vec2 surface3(vec3 o) {
  vec2 h = vec2(0.);
  for (int i=0; i<7; ++i) {
    vec4 l = LANDMARKS[i];
    float d = length(o-normalize(l.xyz))/l.w;
    h += vec2(bowl(min(d,3.))*l.w*.32, exp(-(d-1.)*(d-1.)*3.)*.6);
  }
  h += craters(o,3.1,.42,1.7)*vec2(.34,1.);
  h += craters(o,6.4,.22,9.3)*vec2(.26,.7);
  h.x += -.03*maria(o) + .0018*noise3(o*17.);
  return h;
}

// The moon's axial tilt toward the viewer (the craters' frame); the yaw turns the whole body.
const mat3 TILT = mat3(.928665,.370920,0., -.370920,.928665,0., 0.,0.,1.)
                * mat3(1.,0.,0., 0.,.975897,-.218230, 0.,.218230,.975897);

// The back has its own relief in body coordinates (y points up here). Keep the
// high-frequency stone in the same frame as the carving, even at quarter turn.
uniform highp sampler3D wisps;
float grain(vec3 p) { return textureLod(wisps,p/32.,0.).r; }
float turbulence(vec3 p) {
  return .52*grain(p)+.27*grain(p*2.07+6.)+.14*grain(p*4.27-3.)+.07*grain(p*8.8);
}
float sq(float x) { return x*x; }
float hill(vec2 p, vec2 radius) { p /= radius; return exp(-dot(p,p)); }

vec3 flame(float heat) {
  vec3 c = mix(vec3(.10,.016,.031),vec3(.66,.043,.094),smoothstep(.02,.29,heat));
  c = mix(c,vec3(1.,.27,0.),smoothstep(.26,.54,heat));
  c = mix(c,vec3(1.,.72,.012),smoothstep(.51,.79,heat));
  return mix(c,vec3(1.,.973,.84),smoothstep(.76,1.,heat));
}

// Difference of the two nearest fracture seeds. Break up the seams before
// cutting them into the rock; only some of the fault system is still molten.
float faults(vec2 p) {
  vec2 d = vec2(9.);
  for (int j=-1; j<=1; j++) for (int i=-1; i<=1; i++) {
    vec2 b = vec2(i,j), cell = floor(p)+b;
    vec2 v = b+.12+.76*vec2(hash(cell),hash(cell+13.7))-fract(p);
    float r = dot(v,v);
    d = vec2(min(d.x,r),min(d.y,max(d.x,r)));
  }
  return sqrt(d.y)-sqrt(d.x);
}

// The skull is one continuous height field. The hood rolls over the orbit,
// the cheek arches back under it, and a concave fold separates it from the jaw.
struct Carving { float h; float orbit; float hood; float jaw; float bite; float span; float pits; float gap; };
Carving carve(vec2 f) {
  vec2 m = vec2(abs(f.x),f.y);
  float x = m.x, y = m.y;
  vec2 e = m-vec2(.355,.113);
  float orbit = length(vec2(e.x,(e.y-.23*e.x)*1.26));
  float hood = y-(.068+.213*smoothstep(.095,.594,x)-.095*smoothstep(.51,.76,x));
  float brow = hill(vec2(x-.348,hood-.079),vec2(.31,.145));
  float h = .181*brow*smoothstep(-.031,.087,hood)
          + .052*hill(m-vec2(.295,.42),vec2(.355,.226))
          - .147*(1.-smoothstep(.116,.29,orbit))
          + .038*exp(-sq((orbit-.255)/.049));
  h += .067*hill(m-vec2(.081,.26),vec2(.064,.167))
     - .028*hill(m-vec2(0.,.36),vec2(.026,.138));
  float bridge = x/(.068+.038*(1.-smoothstep(-.16,.08,y)));
  h += .139*exp(-sq(bridge)-sq((y-.016)/.203))
     + .111*hill(m-vec2(0.,-.119),vec2(.117,.076))
     + .061*hill(m-vec2(.115,-.116),vec2(.061,.056));
  float pits = hill(vec2(x-.086,y+.153-.31*(x-.086)),vec2(.043,.023));
  h -= .075*pits;
  h += .084*hill(vec2(x-.567,y+.109-.42*(x-.567)),vec2(.196,.089))
     - .065*hill(m-vec2(.69,-.241),vec2(.133,.166));
  float fold = y+.146+.38*(x-.158)-.72*sq(x-.158);
  h += (.048*exp(-sq((fold+.042)/.054))-.032*exp(-sq(fold/.027)))*exp(-sq((x-.386)/.207));

  // Arch of the clenched bite. A broad, projecting lip curls around both rows.
  float u = x/.645;
  // Hinge at the corners. The upper teeth stay anchored to the skull;
  // the mandible pivots down and back, carrying its lip, chin and teeth.
  float hinge = smoothstep(.08,1.,act.x);
  float gap = .171*hinge*pow(max(0.,1.-u*u),.67);
  float bite = y+.406-.078*u*u+.036*pow(u,6.)+.76*gap;
  float span = .145-.022*u*u;
  float jaw = (pow(pow(u,3.5)+pow(abs(bite)/max(.055,span+gap),2.3),1./2.3)-1.)*.14;
  h += .073*exp(-sq((jaw-.038)/.051))-.104*(1.-smoothstep(-.027,.026,jaw))
     + .084*hill(m-vec2(.07,-.717-.155*hinge),vec2(.35,.117-.052*hinge))
     - .018*exp(-sq((jaw-.12)/.031))*smoothstep(.0,.32,-y);
  return Carving(h,orbit,hood,jaw,bite,span,pits,gap);
}

vec3 basalt(vec3 n, vec3 o, mat3 body, vec2 pixel) {
  float F = uEvil.y, K = uDrive.w;
  float fuel = .55+.32*F+.17*uEvil.z+.15*K;
  vec2 f = -o.xy;
  float stone = turbulence(o*8.3+3.);
  float sand = turbulence(o*51.);
  vec2 warp = vec2(stone,turbulence(o*11.-8.))-.5;
  f += .019*warp;
  Carving a = carve(f);
  float x = abs(f.x);
  float d = length(f);
  float orbit = (1.-smoothstep(.15,.267,a.orbit))*(1.-smoothstep(-.025,.035,a.hood));
  float lip = 1.-smoothstep(-.008,.009,a.jaw);
  float hard = 1.-max(lip,orbit);
  vec2 rock = f+.135*warp+.033*vec2(sand-.5,grain(o*67.)-.5);
  float seam = min(faults(rock*3.75+1.8),.017+faults(rock*8.6-3.5)*1.4);
  float exposed = smoothstep(.27,.87,d)*(.14+1.1*smoothstep(.33,.69,grain(o*5.7)))*hard;
  float split = exp(-seam*32.);
  vec2 terrain = surface3(TILT*o);
  float erosion = .018*(stone-.5)+.006*(sand-.5)+.0025*(grain(o*129.)-.5);
  float h = a.h + hard*(terrain.x*(.18+.54*smoothstep(.54,.85,d))-.009*split)+erosion*(.28+.48*hard);

  // Each rounded crown has its own bevels, wear and root. The lower arcade is
  // narrower and staggered. A negative distance is solid stone, never a decal.
  float lower = 1.-step(0.,a.bite);
  float row = f.x*(7.25+lower*.82)*(1.+.31*x*x)+lower*.37+.026*sin(f.x*29.);
  float id = hash(vec2(floor(row),lower+6.));
  float tx = fract(row)-.5;
  float ty = (abs(a.bite)-a.gap)/max(.061,a.span);
  float bevel = .013+.007*id;
  vec2 box = abs(vec2(tx*.119,(ty-.552)*.145))-vec2(.054,.073)+bevel;
  float edge = length(max(box,0.))+min(max(box.x,box.y),0.)-bevel+.006*(sand-.5);
  float tooth = 1.-smoothstep(-.003,.003,edge);
  float crown = .046*(1.-smoothstep(-.017,.007,edge))-.055*tx*tx-.023*sq(ty-.42);
  h += lip*mix(-.093,crown+.013*id,smoothstep(-.16,.02,ty));
  // Project the screen gradient back onto the tangent plane. One evaluation
  // resolves craters, tooth bevels and fine aggregate at the actual pixel pitch.
  vec3 slope = vec3(dFdx(h)/pixel.x,-dFdy(h)/pixel.y,0.);
  vec3 N = normalize(n-(slope-n*dot(slope,n))*.93);
  vec3 L = normalize(vec3(-.62,-.76,.48));
  vec3 l = body*L;
  vec2 ray = -(l-o*dot(l,o)).xy;
  float rise = dot(n,L);
  float block = max(carve(f+.078*ray).h-a.h-.078*rise,
                   (carve(f+.172*ray).h-a.h-.172*rise)*.65);
  float shadow = 1.-smoothstep(.002,.065,block);
  float cavity = (.31+.69*smoothstep(-.115,.045,h))*(1.-.85*a.pits)*(1.-.88*orbit);
  float key = max(0.,dot(N,L))*(.16+.84*shadow)*smoothstep(-.48,.31,rise);
  float bounce = max(0.,dot(N,normalize(vec3(.61,.76,.10))));
  float dust = clamp(.48*stone+.7*sand+.17*terrain.y,0.,1.);
  vec3 stoneCol = mix(vec3(.133,.021,.057),vec3(.414,.037,.086),dust);
  vec3 c = stoneCol*(.42+.54*dust)+vec3(.521,.176,.197)*key*(.36+.94*dust);
  c += vec3(.46,.077,.054)*sq(bounce)*fuel*(.24+.64*d);
  c *= cavity*(1.-.54*split);
  float glint = pow(max(0.,dot(N,normalize(L+vec3(0.,0.,1.)))),18.);
  c += vec3(.38,.26,.215)*glint*shadow*cavity;
  float rim = pow(1.-max(n.z,0.),2.);
  c += vec3(1.,.12,.054)*rim*(.18+1.06*stone)*fuel;
  c += vec3(1.,.228,.056)*max(0.,dot(N,normalize(vec3(n.xy,-.57))))*smoothstep(.64,1.,d)*fuel*.54;
  c.r = .76*min(1.,c.r)+.25*smoothstep(.72,1.55,c.r);

  float lava = exposed*(.85+.3*grain(o*9.+clock*.61))*fuel;
  c += vec3(1.,.016,.056)*exp(-seam*9.)*lava*.77;
  c += flame(.24+.62*lava)*lava*(1.-smoothstep(.002,.034,seam))*1.34;
  c += vec3(1.,.35,.123)*exp(-seam*99.)*lava*lava;

  // The source is behind the clench. Black mortar on the deep side, fire on
  // the bevel toward the gap, cool mineral faces, occluded again at the lip.
  float heat = fuel*(.66+.47*grain(o*9.+vec3(0.,clock,0.)));
  float back = (1.-smoothstep(0.,.62,abs(ty-.22)))*.36+.44+.12*id;
  vec3 furnace = flame(heat*back)*(.81+.24*heat);
  if (ty<0.) {
    float depth = exp(-sq(x/.32)-sq(a.bite/.16));
    vec3 vent = vec3(f*vec2(7.,10.)+vec2(0.,clock*5.),clock*.85);
    float magma = turbulence(vent+turbulence(vent*.73)*1.9);
    furnace = flame(.095+depth*.55+magma*.64+.09*K)*(.64+.61*depth);
  }
  float facing = max(0.,dot(N,normalize(vec3(-.38,-.7,.64))));
  vec3 ivory = vec3(.85,.63,.515)*(.34+.22*id+.55*facing)*(.56+.69*sand);
  ivory *= (.38+.62*smoothstep(.0,.026,-edge))*(1.-.53*smoothstep(.39,1.,ty));
  ivory += vec3(1.,.23,.045)*heat*(.47*exp(-abs(edge)*101.)+(.31+.47*act.x)*exp(-abs(ty)*5.));
  c = mix(c,mix(furnace,ivory,tooth)*(.26+.74*smoothstep(.0,.052,-a.jaw)),lip);
  c += vec3(1.,.16,.031)*exp(-abs(a.jaw)*16.)*heat*(.095+.19*max(0.,-N.y)+.31*act.x);

  // Black glass in the orbit, a hot limbal ring and a slit under the
  // overhanging hood. Keep the bloom in the stone, off the pupil.
  vec2 iris = vec2(x-.331,f.y-.087);
  float ir = length(iris);
  float opening = (1.-smoothstep(-.026,.008,a.hood))*(1.-smoothstep(.142,.216,a.orbit));
  float glare = (.76+.21*uEvil.w+.12*K)*(1.-.78*act.y);
  float fire = exp(-ir*8.)*glare;
  c += vec3(1.,.169,.014)*fire*(.39+1.4*max(0.,-N.y))*(1.-lip);
  c += vec3(1.,.46,.12)*exp(-sq((a.orbit-.213)/.012))*smoothstep(.03,.15,-a.hood)*.49*glare;
  vec3 glass = vec3(.037,.009,.014)+vec3(.97,.085,.006)*exp(-abs(ir-.1)*26.)*.65;
  vec3 eye = mix(vec3(1.,.76,.18),vec3(1.,.125,.018),smoothstep(.045,.103,ir));
  eye += vec3(.33,.28,.134)*exp(-sq((ir-.055)/.016));
  eye *= glare*(.8+.39*grain(vec3(normalize(iris+1e-6)*13.,ir*31.)));
  float pupil = length(iris/vec2(.021+.012*K,.064+.008*K));
  eye = mix(vec3(.054,.006,.006),eye,smoothstep(.83,1.1,pupil));
  eye += vec3(1.,.88,.55)*hill(iris-vec2(-.033*sign(f.x),.041),vec2(.014,.011));
  return mix(c,mix(glass,eye,1.-smoothstep(.091,.105,ir)),opening);
}

vec3 strawberry(vec2 p, float yaw) {
  float r2 = dot(p,p);
  vec3 n = normalize(vec3(p, sqrt(max(0.,1.-r2))));
  // View space → body space: the yaw about the screen's vertical (the sway, or the turn).
  float cs = cos(yaw), sn = sin(yaw);
  mat3 body = mat3(cs,0.,-sn, 0.,1.,0., sn,0.,cs);
  vec3 o = body*n;
  float back = 0.;
  vec3 lava = vec3(0.);
  if (uEvil.x>.001) {
    float turn = smoothstep(.52,.90,uEvil.x);
    back = smoothstep(-.13,.12,-o.z+.23*turn+.19*(grain(o*19.)-.5))*smoothstep(0.,.15,uEvil.x);
    if (back>0.) lava = basalt(n,o,body,pixelSize/moon.z)*(1.-.56*act.y);
    if (back>=1.) return lava;
  }
  vec3 t1 = normalize(vec3(1.,0.,0.)-n*n.x+vec3(0.,1e-4,0.));
  vec3 t2 = cross(n,t1);
  const float e = .011;
  vec2 h0 = surface3(TILT*o);
  float h1 = surface3(TILT*body*normalize(n+t1*e)).x;
  float h2 = surface3(TILT*body*normalize(n+t2*e)).x;
  vec3 bent = normalize(n - 1.7*((h1-h0.x)*t1 + (h2-h0.x)*t2)/e);

  vec3 L = normalize(vec3(-.76,-.44,.4));
  // Two marches toward the sun along the surface: deep bowls shade their sunward wall.
  vec3 toward = normalize(L - n*dot(L,n));
  float rise = clamp(dot(n,L),.06,.99);
  float slope = rise/sqrt(1.-rise*rise);
  float s1 = surface3(TILT*body*normalize(n+toward*.03)).x;
  float s2 = surface3(TILT*body*normalize(n+toward*.07)).x;
  float occl = max(s1-h0.x-.03*slope, (s2-h0.x-.07*slope)*.7);
  float shadow = 1.-smoothstep(0.,.012,occl);

  vec3 b = TILT*o;
  float m = maria(b);
  float cavity = smoothstep(-.035,.004,h0.x);
  float sun = dot(bent,L);
  // Lunar regolith barely darkens toward the limb: blend Lambert with Lommel-Seeliger.
  float mu0 = max(sun,0.), mu = max(n.z,.05);
  float diffuse = mix(mu0, 2.*mu0/(mu0+mu), .45);
  float terminator = smoothstep(-.2,.42,dot(n,L));
  float lit = clamp(diffuse*1.08,0.,1.)*mix(.58,1.,shadow)*terminator;

  vec3 velvet = vec3(.608,.345,.471);        // #9b5878
  vec3 cream = vec3(1.,.839,.886);           // #ffd6e2
  vec3 pearl = vec3(1.,.941,.953);           // #fff0f3
  // Highlands are pearl, maria a deeper strawberry, ejecta a touch brighter.
  vec3 ground = mix(mix(cream,pearl,.55+.45*h0.y), vec3(.95,.62,.74), m*.62);
  vec3 dusk = velvet*mix(.8,1.,cavity)*mix(1.,.88,m);
  vec3 c = mix(dusk, ground, smoothstep(0.,.9,lit));
  c = mix(c, pearl, smoothstep(.82,1.,lit)*.35*(1.-m));
  float fres = pow(1.-n.z,2.4);
  c += vec3(1.,.62,.78)*fres*(.2+.55*smoothstep(-.5,.8,dot(normalize(n.xy+1e-4),normalize(L.xy))));
  return mix(c,lava,back);
}

// A shell of incandescent gas. Project two different depths through a curling
// velocity field. Only gas coordinates advect; the solid limb is never warped.
vec3 corona(vec3 sky, vec2 q, float r, float F, float kick) {
  vec2 dir = q/r;
  float t = clock*.86;
  float altitude = r-1.;
  float up = .72-.35*dir.y;
  float z = altitude/(up*(.71+.35*F+.1*kick));
  vec3 p = vec3(dir*6.+vec2(0.,altitude*1.9),z*3.8-t*2.8);
  vec2 roll = vec2(turbulence(p*.71),turbulence(p.yzx*.96+3.))-.5;
  vec3 flow = p+vec3(roll*2.8,roll.y*1.2);
  float cloud = turbulence(flow);
  float strands = turbulence(flow*vec3(3.8,3.8,1.6)+vec3(0.,0.,-t*2.));
  float folds = 1.-abs(2.*strands-1.);
  float gas = 1.35*cloud+.64*strands+.3*folds-.72-z*1.27;
  float plume = gas+.38*exp(-z*13.)+.05*kick;
  float opacity = smoothstep(-.06,.33,plume);
  float limb = exp(-altitude*27.);
  vec3 dust = mix(vec3(.109,.037,.072),vec3(.67,.095,.026),cloud*cloud);
  sky += dust*exp(-z*2.85)*(.54+.7*cloud)*F;
  sky += vec3(1.,.13,.018)*(.37+.13*kick)*exp(-z*4.)*F;
  sky = mix(sky,flame(plume+.21*limb)+vec3(.19,.028,0.)*cloud,opacity*min(1.,F*1.65));
  return sky+vec3(1.,.48,.09)*limb*F*(.66+.34*folds);
}

// Lock the column to the same contact point as the foreground splash. Only
// the hot gas advects: neither the stone silhouette nor the aim can wander.
vec3 breath(vec3 c, vec2 q, float power, float kick) {
  float y = q.y-.405;
  vec2 end = (impact-moon.xy)/moon.z-vec2(0.,.405);
  float reach = max(1.,end.y);
  if (y<-.07 || y>reach+.45) return c;
  float run = max(y,0.), u = min(1.,run/reach);
  float t = clock*2.15;
  float x = q.x-end.x*u;
  float width = (.185+.49*sqrt(u)+.31*u*u)*(.95+.15*kick);
  if (abs(x)>width*2.35) return c;
  vec3 p = vec3(x/width*2.4,run*3.8-t*4.6,t*.63);
  vec2 curl = vec2(turbulence(p*.62),turbulence(p.yzx*.82+3.56))-.5;
  vec3 gas = p+vec3(curl*3.15,curl.x*1.8);
  float billow = turbulence(gas);
  float tongues = turbulence(gas*vec3(4.2,1.64,2.)+vec3(0.,-t,0.));
  float lateral = x/width+.94*curl.x;
  float density = 1.64*billow+.89*tongues-.71*lateral*lateral-.55;
  float gate = smoothstep(-.055,.085,y)*(1.-smoothstep(reach,reach+.44,y))*power;
  // White pressure core, gold striations, rolling blood-red shear layer.
  float jet = exp(-sq((x/width+curl.x*.61)*2.45));
  float shock = .5+.5*cos(17.*run-10.*t+7.*billow);
  float heat = density+.08*kick+jet*(.47+.21*shock)+.17*pow(u,6.);
  vec3 plasma = flame(heat)*vec3(1.,.48+.53*smoothstep(.51,.98,heat),1.);
  float haze = exp(-abs(lateral)*1.09)*(1.-smoothstep(1.68,2.33,abs(x)/width));
  return mix(c,plasma,gate*smoothstep(-.04,.39,density+.6*jet))
        +vec3(1.,.13,.017)*haze*gate*(.47+.46*jet);
}
void main() {
  // One isotropic stage space, including fractional CSS sizes and rounded DPR.
  vec2 p = gl_FragCoord.xy*pixelSize;
  p.y = size.y-p.y;
  float y = p.y;
  float narrow = 1.-smoothstep(620.,1050.,size.x);
  float horizon = mix(600.,760.,narrow);
  vec3 c = mix(vec3(20,17,38),vec3(30,24,56),smoothstep(0.,270.,y));
  c = mix(c,vec3(69,41,75),smoothstep(.36,.85,y/horizon));
  c = mix(c,vec3(138,86,120),smoothstep(.64,1.14,y/horizon));
  c = mix(c,vec3(232,156,184),smoothstep(.83,1.32,y/horizon));
  c = mix(c,vec3(91,78,135),smoothstep(.99,1.40,y/horizon))/255.;

  c = mix(c,vec3(.13,.10,.23),narrow*.54*smoothstep(400.,710.,y));

  float I = uDrive.x, E = uDrive.z, K = uDrive.w;
  float A = uFx.x, H = uFx.w;
  // The fire's reach: snuffed the instant the eclipse slams over it.
  float F = uEvil.y*(1.-E);
  // The concert: a rose-gold wash rising off the horizon, a breath of it on every kick.
  c += vec3(.15,.065,.09)*I*smoothstep(.15,1.1,y/horizon)*(1.+.9*K);
  float burn = smoothstep(.18,.82,F)*smoothstep(.32,.88,I);
  if (burn>0.) {
    vec3 vapor = vec3(p*vec2(.004,.009)+vec2(0.,clock*.26),clock*.12);
    float mist = turbulence(vapor+vec3(0.,grain(vapor*1.7)*1.44,0.));
    vec3 night = mix(vec3(.044,.026,.082),vec3(.22,.055,.081),smoothstep(.12,1.,y/horizon));
    night += vec3(.32,.073,.024)*mist*mist*(1.+.32*K);
    c = mix(c,night,burn);
  }
  c = mix(c,mix(vec3(.033,.036,.107),vec3(.134,.101,.271),smoothstep(.02,1.,y/horizon)),act.y);
  // The eclipse: the zenith drains to an ominous crimson void.
  vec3 abyss = mix(vec3(.012,0.,.004), vec3(.21,.012,.035), smoothstep(.25,1.25,y/horizon));
  c = mix(c, abyss, E*.94);

  // The two visible ends of the aurora dip behind the logo and the near clouds.
  float side = min(p.x,size.x-p.x);
  float rad = min(245.,size.x*.195);
  float arc = length(vec2(side-rad*.78, y-rad-mix(127.,54.,narrow))) - rad;
  float bow = (1.-smoothstep(.48,.97,abs(arc)/(rad*.24*(1.+.3*min(A,1.5))))) * (1.-smoothstep(.4,1.9+.6*min(A,1.),side/rad));
  vec3 ribbon = mix(vec3(.46,.31,1.),vec3(.18,.81,.94),smoothstep(-.19,-.04,arc/rad));
  ribbon = mix(ribbon,vec3(.96,.78,.35),smoothstep(-.04,.085,arc/rad));
  ribbon = mix(ribbon,vec3(1.,.32,.51),smoothstep(.085,.19,arc/rad));
  ribbon = mix(ribbon, prism(arc/rad*2.4 - clock*.12 + H), .4*clamp(A-.6,0.,1.));
  c += ribbon * bow * (1.-act.y) * .31 * mix(.52,1.,step(.5,uv.x)) * (1.+1.5*A) * (1.-E)*(1.-burn);
  float copy = smoothstep(158.,201.,y)*(1.-smoothstep(625.,795.,p.x));
  vec3 starlight = (stars(p,66.,0.) + stars(p+vec2(19.,59.),136.,1.)) * (1.-smoothstep(395.,630.,y))*(1.-copy*.94);
  c += mix(starlight*(1.+.5*I), starlight*vec3(.75,.08,.12), E)*(1.-.88*burn);

  vec2 q = (p-moon.xy)/moon.z;
  float r = length(q);
  float ang = atan(q.y,q.x);
  // Superimpositions behind the clouds: prismatic rays out of the moon and a 22-degree halo.
  float rays = smoothstep(.55,1.5,A)*(1.-E)*(1.-burn);
  if (rays > 0.) {
    float spokes = pow(.5+.5*sin(ang*9.+clock*(.25+.4*uFx.z)),6.) + .6*pow(.5+.5*sin(ang*14.-clock*.37+1.3),10.);
    float fall = exp(-max(r-1.,0.)*.12)*smoothstep(1.,1.7,r);
    vec3 ray = mix(prism(ang/6.2832 + r*.02 - clock*.05 + H), flame(.45+.4*spokes), .6*F);
    c += ray*spokes*fall*rays*(.2+.25*K+.25*F);
    c += prism(r*.25 - clock*.04 + H)*exp(-pow((r-3.1)/.22,2.))*rays*.24;
  }
  // Comets streak between the stars and the cloud sea.
  c += comets(p, uFx.y, clock)*(1.-copy*.6)*(1.-E)*(1.-burn);

  // Soft volumetric moonlight, a touch fuller on the sunward side: magenta-gold at the concert,
  // arterial crimson under the eclipse.
  float lean = 1.+.32*dot(q/max(r,.001),normalize(vec2(-.76,-.44)))*smoothstep(.9,1.6,r);
  vec3 glow = mix(vec3(1.,.47,.6), mix(vec3(1.,.5,.8), vec3(1.,.78,.45), .5+.5*sin(clock*.7+H)), .6*I);
  glow = mix(glow, vec3(1.,.36,.08), F*.8);
  glow = mix(glow, vec3(.95,.04,.11), E);
  c += glow*(.2*exp(-r*r*.33)+.5*exp(-abs(r-1.)*4.4))*lean*(1.+.7*I+.7*K)*(1.-.89*burn);
  // The supernova's corona: a blazing prismatic ring with turning streamers.
  float cor = smoothstep(.72,1.,I)*(1.-E)*(1.-burn);
  if (cor > 0. && r > .97) {
    float streak = .55+.45*sin(ang*22.+clock*(1.+uFx.z))*sin(ang*7.-clock*.6);
    float ring = exp(-(r-1.)*7.)*(.8+.6*streak) + .55*exp(-pow((r-1.2)/.05,2.));
    c += prism(ang/6.2832*2. + clock*.15 + H)*ring*cor*(.55+.6*K) + vec3(1.,.9,.7)*exp(-(r-1.)*14.)*cor*.6;
  }
  // The blood eclipse's corona: a burning crimson ring, flaring.
  if (E > 0. && r > .97) {
    float fl = .6+.4*sin(ang*17.+clock*.8)*sin(ang*5.-clock*.3);
    c += vec3(1.,.07,.12)*(exp(-(r-1.)*9.)*1.2 + exp(-(r-1.)*2.6)*.35*fl)*E*(1.+.3*fl);
    c += vec3(1.,.5,.38)*exp(-pow((r-1.)/.025,2.))*E*.7;
  }
  if (F>.002 && r>=1. && r<2.74) c = corona(c,q,r,F,K);
  float aa = .72*pixelSize.x/moon.z;
  if (r < 1.+aa) {
    vec3 mc = E>=1. ? vec3(0.) : strawberry(q,yaw)*(1.+(.22*I+.3*K*I)*(1.-clamp(uEvil.x,0.,1.)));
    mc = mix(mc, mc*vec3(.95,.16,.2), E);
    // The obsidian disc slides in off the upper right and sits dead on the moon.
    vec2 off = vec2(1.9,-.75)*(1.-E)*(1.-E);
    float dr = length(q-off);
    float disc = (1.-smoothstep(.985,1.008,dr))*step(.001,E);
    mc = mix(mc, vec3(.012,.004,.008)+vec3(.14,0.,.025)*pow(clamp(dr,0.,1.),9.), disc);
    c = mix(c,mc,1.-smoothstep(1.-aa,1.+aa,r));
  }
  float roar = E>0. ? 0. : smoothstep(.25,.58,act.x)*F*smoothstep(.83,.98,uEvil.x);
  if (roar>.001) c = breath(c,q,roar,K);
  // A little stationary dither keeps the long velvet gradient band-free.
  result = vec4(c+(hash(gl_FragCoord.xy)-.5)/255.,1.);
}`

// One small sky rectangle per rain shaft / lightning channel. Coordinates are
// shared with the cloud impostor and the moon, in CSS pixels at stage scale.
const weather = fragment + `
uniform vec4 rect;
uniform vec2 size;
uniform vec3 moon;
uniform vec4 air;     // rain, thunder, fire, freeze
uniform vec4 source;  // cloud centre, width, seed
uniform vec4 bolt;    // origin, flash, seed
uniform float fall;
uniform float solo;
uniform vec4 spot;

float hash(vec2 p) {
  vec3 v = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  v += dot(v, v.yzx+33.33);
  return fract((v.x+v.y)*v.z);
}

float jitter(float x, float k) {
  float i = floor(x);
  return mix(hash(vec2(i,k)),hash(vec2(i+1.,k)),fract(x))-.5;
}
float channel(float t, float seed) {
  return sin(3.14159*t)*(jitter(t*8.,seed)*.19+jitter(t*24.,seed+3.)*.084+
         jitter(t*57.,seed+7.)*.045+jitter(t*127.,seed+4.)*.021);
}
vec3 arc(vec2 p) {
  vec2 axis = source.xy-bolt.xy;
  float span = max(length(axis),1.);
  vec2 v = (p-bolt.xy)/span;
  float t = dot(v,axis)/span, y = dot(v,vec2(-axis.y,axis.x))/span;
  if (t<0. || t>1.) return vec3(0.);
  float dev = channel(t,bolt.w);
  float r = abs(y-dev)*span;
  float light = exp(-r*1.62)+.33*exp(-r*.38);
  for (int i=0; i<3; i++) {
    float k = float(i), a = .24+.192*k, b = (t-a)*3.8;
    if (b<=0. || b>=1.) continue;
    float fork = channel(a,bolt.w)+b*(i==1 ? -.24 : .19)+.47*channel(b,bolt.w+12.+k);
    light += exp(-abs(y-fork)*span*1.37)*(1.-b)*.88;
  }
  vec3 core = mix(vec3(.65,.85,1.),vec3(1.,.83,.43),air.z);
  vec3 haze = mix(vec3(.43,.16,1.),vec3(1.,.102,.015),air.z);
  return (core*light*1.74+haze*(.39*exp(-r*.15)+.16*exp(-r*.046)))*bolt.z*1.28;
}

vec3 rain(vec2 p, float scale) {
  vec2 q = p-source.xy;
  float wind = (.135+.166*air.y)*(1.-solo);
  q.x += wind*q.y;
  float cloud = 1.-smoothstep(.12,.365,abs(q.x)/source.z);
  float mist = cloud*smoothstep(.015,.103,q.y/source.z)*(1.-smoothstep(.33,1.,q.y/(123.+source.z)));
  if (mist<=0.) return vec3(0.);
  vec2 cell = vec2(8.4,74.)*scale;
  float lane = floor(q.x/cell.x);
  float speed = 139.+132.*scale+112.*hash(vec2(lane,source.w));
  vec2 g = vec2(q.x,q.y-fall*speed)/cell;
  float seed = hash(floor(g)+source.w);
  if (seed>.22+.66*air.x) return vec3(0.);
  vec2 d = (fract(g)-vec2(.22+.56*hash(floor(g)-8.),.38+.35*seed))*cell;
  float width = (.46+.48*seed)*scale;
  float len = mix(2.+air.y*(6.+15.*seed),3.7,solo)*scale;
  float streak = length(vec2(d.x/width,(d.y-clamp(d.y,-len,0.))/width));
  float shine = exp(-streak*streak)*(.21+.79*smoothstep(-len,0.,d.y));
  float head = length(d)/width;
  float spark = exp(-head*.63)+.45*exp(-head*.21);
  spark *= 1.+solo*1.6*pow(.5+.5*sin(11.*fall+seed*56.),6.);
  vec3 colour = mix(vec3(.44,.71,1.),vec3(1.,.52,.76),seed);
  colour = mix(colour,vec3(.76,.86,1.),solo);
  if (solo>.01 && spot.w>p.y) {
    float u = clamp((p.y-spot.y)/max(1.,spot.w-spot.y),0.,1.);
    float beam = abs(p.x-mix(spot.x,spot.z,u))/max(1.,abs(spot.x-spot.z)*u);
    float glint = solo*(1.-smoothstep(.4,.82,beam));
    colour = mix(colour,vec3(1.,.87,.57),glint);
    spark *= 1.+glint*2.1;
  }
  vec3 fire = mix(vec3(1.,.023,.036),vec3(1.,.58,.13),seed);
  vec3 c = mix(colour,fire,air.z)*shine+mix(colour,vec3(1.,.21,.017),air.z)*spark*.53;
  float bead = length(d/vec2(1.,1.38))/width;
  vec3 blood = vec3(.87,.027,.085)*exp(-bead*.7)+vec3(.64,.16,.17)*exp(-length(d+vec2(.4,.7))/.55);
  return mix(c,blood,air.w)*mist*(.43+.72*seed);
}

void main() {
  vec2 p = rect.xy+uv*rect.zw;
  p = vec2(p.x,1.-p.y)*size;
  float r = length(p-moon.xy)/moon.z;
  if (bolt.z>0.) {
    result = vec4(arc(p)*smoothstep(1.,1.052,r),0.);
  } else {
    float read = smoothstep(132.,240.,p.y)*(1.-smoothstep(580.,735.,p.x));
    float fade = smoothstep(1.08,1.43,r)*(1.-.86*read);
    result = vec4((rain(p,1.)+rain(p,.67)*air.y*.64)*air.x*fade,0.);
  }
}`

const illuminate = fragment + `
uniform vec3 moon;
uniform vec4 stormLight;
uniform sampler2D atlas;
uniform vec2 tile;
uniform vec2 view;
uniform vec3 light;
uniform vec3 shade;
uniform vec3 sun;
uniform float opacity;
uniform float bank;
uniform vec2 size;
uniform vec4 rect;
uniform vec4 uDrive;
uniform vec4 uFx;
uniform vec4 uEvil;
uniform float clock;

vec3 prism(float h) { return .5+.5*cos(6.2832*(h+vec3(0.,.33,.67))); }

vec4 surface(vec2 p) {
  return textureLod(atlas,(tile + clamp(p,.001,.999))/vec2(3.,2.),0.);
}
void main() {
  vec4 hit = surface(uv);
  if (hit.a < .001) discard;
  // Reproject by relief, so foreground lobes slide across the back row.
  float coverage = hit.a;
  vec2 at = uv - view * max(0.,hit.b-.42*hit.a);
  vec4 front = surface(at);
  hit = mix(hit,front,front.a);
  vec3 g = hit.rgb/max(hit.a,.0001);
  vec2 xy = g.xy*2.-1.;
  vec3 n = vec3(xy,sqrt(max(0.,1.-dot(xy,xy))));
  vec2 stepUV = light.xy * vec2(.5,.8333);
  // The adjacent puff screens the moon. A short warm diffusion length lets thin
  // edges transmit light, while deep creases keep their lavender occlusion.
  float nearZ = surface(at+stepUV*.104).b;
  float farZ = surface(at+stepUV*.27).b;
  float thickness = max(nearZ-g.b-.104*light.z,(farZ-g.b-.27*light.z)*.62);
  float trans = exp(-max(0.,thickness)*6.);
  float diffuse = dot(n,light);
  float height = smoothstep(.09,.84,uv.y);
  float lit = .10 + .35*height + .32*smoothstep(-.46,.94,diffuse) + .21*n.z;
  vec3 c = mix(shade,sun,lit*(.63+.37*trans));
  float rim = pow(max(0.,1.-n.z),1.3)*smoothstep(-.32,.92,diffuse);
  float scatter = smoothstep(.15,.96,diffuse)*trans;
  float I = uDrive.x, E = uDrive.z, K = uDrive.w;
  // Concert moonlight: rose-gold on the lit side, baby-cyan in the creases, pulsing on the kick.
  c += (vec3(.30,.15,.11)*lit + vec3(.02,.07,.11)*(1.-lit))*I*(.55+.9*K);
  c += vec3(.082,.053,.024)*scatter*(1.+2.*I);
  // The supernova strobes rainbow-gold across the bank on every kick.
  float strobe = smoothstep(.75,1.,I)*K;
  vec3 rimLight = mix(vec3(1.,.925,.87), vec3(.78,.95,1.), .45*I);
  rimLight = mix(rimLight, prism(uv.x*1.6+uv.y*.6+clock*.4+uFx.w), strobe*.75);
  c += prism(uv.x*1.3+clock*.3+uFx.w)*scatter*strobe*.35;
  c = mix(c,rimLight,rim*.85);
  // Light is inside the thunderhead. Deep lobes absorb it; the thin shoulders
  // transmit both the lightning and the furnace across the valley.
  float F = uEvil.y;
  float flash = stormLight.y;
  float flick = .91+.09*sin(clock*11.+uv.x*7.+rect.x*40.)*sin(clock*6.3-uv.y*7.);
  vec3 cold = mix(vec3(.078,.048,.146),vec3(.39,.29,.51),lit*trans);
  cold += vec3(.37,.27,.61)*scatter+vec3(.41,.69,.9)*rim;
  float through = exp(-1.86*max(0.,g.b-.29));
  float inner = exp(-dot(at-.5,at-.5)*9.)*(.19+1.82*through);
  float furnace = max(0.,diffuse)*trans;
  vec3 plume = mix(vec3(.065,.036,.123),vec3(.33,.129,.186),lit*trans);
  plume += vec3(.86,.083,.053)*(furnace+.22*height)*flick*(.74+.25*K);
  plume += vec3(1.,.51,.115)*(rim+scatter*scatter*.59)*flick;
  c = mix(c,cold,stormLight.x);
  c = mix(c,cold*.72+vec3(.34,.38,.54)*rim,stormLight.w);
  c = mix(c,plume,smoothstep(.0,.84,F)*max(I,.33));
  vec3 sheet = mix(vec3(.55,.76,1.),vec3(1.,.56,.42),smoothstep(.45,.93,uv.x));
  c += mix(sheet,vec3(1.,.44,.095),F)*flash*inner;
  c += vec3(.81,.18,.032)*stormLight.z*(.13+.64*furnace+rim)*flick;
  // The eclipse chills the cotton candy to storm-black and arterial wine, rimmed in crimson.
  vec3 storm = mix(vec3(.022,.01,.018), vec3(.27,.02,.065), clamp(lit*.85+scatter*.4,0.,1.));
  storm = mix(storm, vec3(.88,.05,.11), rim*.7);
  c = mix(c, storm, E);
  vec2 p = (rect.xy+uv*rect.zw)*size;
  float y = size.y-p.y;
  float reading = smoothstep(28.,106.,p.x)*(1.-smoothstep(660.,830.,p.x))*smoothstep(150.,220.,y);
  float narrow = 1.-smoothstep(630.,950.,size.x);
  reading = max(reading,narrow*smoothstep(65.,140.,y));
  float veil = 1.-reading*(1.-smoothstep(mix(445.,645.,narrow),mix(555.,825.,narrow),y))*.9;
  // Dissolve the skirts of the bank into the twilight, never a row of cutouts.
  float alpha = mix(1.,smoothstep(.24,.53,uv.y),bank);
  float clear = smoothstep(1.,1.34,length(vec2(p.x,y)-moon.xy)/moon.z);
  // The lower banks part in the path of the downjet.
  float jet = abs(p.x-moon.x+.15*(y-moon.y))/moon.z;
  clear *= 1.-stormLight.z*(1.-smoothstep(.57,1.46,jet))*smoothstep(moon.y,moon.y+moon.z,y);
  result = vec4(c,coverage*opacity*alpha*veil*clear);
}`

// The first six spheres give each cloud its own skyline. The rest pull the
// belly forward, staggered in z so the moon throws shadows between them.
const crowns = [
  [-.11, .146, .36, .26, .22],
  [ .11, .110, .34, .20, .31],
  [-.22, .084, .31, .23, .34],
  [ .03, .155, .385,.29, .28],
  [ .21, .133, .35, .31, .24],
  [-.05, .062, .305,.27, .23],
]

function sculpture(i: number) {
  const [x, y, r, left, right] = crowns[i]
  const tilt = Math.sin(7.8*i) * .052
  return new Float32Array([
    x, y, -.035, r,
    -.41, .035+tilt, -.07, left,
     .39, .056-tilt, -.05, right,
    -.69, -.094, -.01, .195+tilt*.5,
     .69, -.084, -.02, .206-tilt*.5,
     .01, -.134, -.05, .295,
    -.43, -.17, .04, .217+tilt,
     .43, -.16, .03, .23-tilt*.5,
     .05-x*.55, -.104, .205, .294+tilt*.4,
    -.276+x*.49, -.069+tilt, .178, .218,
     .345+x*.28, -.054, .171, .197+tilt*.6,
    -.58, -.112-tilt, .106, .164,
  ])
}

const tileWidth = 480, tileHeight = 288

function renderer(gl: WebGL2RenderingContext) {
  function program(source: string) {
    const p = gl.createProgram()!
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, source]] as const) {
      const shader = gl.createShader(type)!
      gl.shaderSource(shader, code)
      gl.compileShader(shader)
      gl.attachShader(p, shader)
      gl.deleteShader(shader)
    }
    gl.linkProgram(p)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const logs = gl.getAttachedShaders(p)?.map(s => gl.getShaderInfoLog(s))
      throw new Error(`Cloud shader: ${logs?.join("\n")} ${gl.getProgramInfoLog(p)}`)
    }
    return p
  }

  const bake = program(sculpt)
  const sky = program(atmosphere)
  const puff = program(illuminate)
  const storm = program(weather)
  const v = (name: string) => gl.getUniformLocation(storm,name)
  const solo = v("solo"), spot = v("spot"), act = gl.getUniformLocation(sky,"act")
  const stormRect = v("rect"), stormSize = v("size"), stormMoon = v("moon")
  const source = v("source"), bolt = v("bolt"), air = v("air"), fall = v("fall")
  const atlas = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, atlas)
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 3 * tileWidth, 2 * tileHeight)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  const target = gl.createFramebuffer()
  gl.bindFramebuffer(gl.FRAMEBUFFER, target)
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, atlas, 0)
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("Cloud atlas unavailable")

  const noise = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_3D, noise)
  let seed = 3556
  const data = new Uint8Array(32**3)
  for (let i=0; i<data.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    data[i] = seed >>> 24
  }
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, 32, 32, 32, 0, gl.RED, gl.UNSIGNED_BYTE, data)
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  gl.useProgram(bake)
  gl.uniform4f(gl.getUniformLocation(bake, "rect"), 0, 0, 1, 1)
  for (let i=0; i<crowns.length; i++) {
    gl.viewport(i % 3 * tileWidth, Math.floor(i/3) * tileHeight, tileWidth, tileHeight)
    gl.uniform4fv(gl.getUniformLocation(bake, "lobes"), sculpture(i))
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  gl.deleteFramebuffer(target)
  // Keep the trilinear volume bound for the rock and the advected corona.
  gl.deleteProgram(bake)

  const u = (name: string) => gl.getUniformLocation(puff, name)
  const rect = u("rect"), light = u("light"), view = u("view"), tile = u("tile")
  const shade = u("shade"), sun = u("sun"), opacity = u("opacity"), bank = u("bank"), size = u("size")
  const puffDrive = u("uDrive"), puffFx = u("uFx"), puffEvil = u("uEvil"), puffClock = u("clock")
  const stormLight = u("stormLight"), puffMoon = u("moon")
  const pixelSize = gl.getUniformLocation(sky,"pixelSize")
  const skySize = gl.getUniformLocation(sky, "size")
  const impact = gl.getUniformLocation(sky, "impact")
  const moon = gl.getUniformLocation(sky, "moon")
  const clock = gl.getUniformLocation(sky, "clock")
  const yaw = gl.getUniformLocation(sky, "yaw")
  const skyEvil = gl.getUniformLocation(sky, "uEvil")
  const skyDrive = gl.getUniformLocation(sky, "uDrive")
  const skyFx = gl.getUniformLocation(sky, "uFx")
  gl.useProgram(sky)
  gl.uniform4f(gl.getUniformLocation(sky, "rect"), 0, 0, 1, 1)
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)

  return (t: number, px: number, py: number, scroll: number, s: SkyState, bounds: DOMRect) => {
    const scale = Math.max(1, Math.min(bounds.width / 1280, 1.25))
    const w = bounds.width / scale, h = bounds.height / scale
    const mobile = w < 770
    const base0 = mobile ? 25 : 39
    // The supermoon grows down into the sky so it never leaves the top of the viewport.
    const radius = base0*s.moonScale*(1 + .055*s.kick*Math.min(1, s.intensity + .45))
    const stage = smoothstep(1.65,3,s.moonScale)
    const mx = Math.min(w-radius-6,w*(mobile ? .74 : .607+.112*stage)+px*3)
    const my = (mobile ? 48 : 94)+py*2-scroll*5 + (s.moonScale-1)*base0*.55 + stage*(mobile ? 23 : 51)
    moonAt = { x: bounds.left+mx*scale, y: bounds.top+my*scale, r: radius*scale }
    window.__hemoMoonPos = moonAt
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight)
    gl.disable(gl.BLEND)
    gl.useProgram(sky)
    gl.uniform2f(skySize, w, h)
    gl.uniform2f(pixelSize, w/gl.drawingBufferWidth, h/gl.drawingBufferHeight)
    gl.uniform3f(moon, mx, my, radius)
    gl.uniform1f(clock, t)
    gl.uniform1f(yaw, moonYaw(s))
    gl.uniform4f(skyDrive, s.intensity, s.moonScale, s.eclipse, s.kick)
    gl.uniform4f(skyFx, s.aurora, s.comet, s.spinBoost, s.hue)
    gl.uniform2f(act, s.jawOpen, s.solo)
    gl.uniform2f(impact, goal.blastX ? (goal.blastX-bounds.left)/scale : mx, goal.blastY ? (goal.blastY-bounds.top)/scale : my+radius*3.2)
    gl.uniform4f(skyEvil, s.faceTurn, s.fire, s.rage, s.glare)
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)

    gl.enable(gl.BLEND)
    gl.useProgram(puff)
    gl.uniform2f(size, w, h)
    gl.uniform3f(puffMoon, mx, my, radius)
    gl.uniform4f(puffDrive, s.intensity, s.moonScale, s.eclipse, s.kick)
    gl.uniform4f(puffFx, s.aurora, s.comet, s.spinBoost, s.hue)
    gl.uniform4f(puffEvil, s.faceTurn, s.fire*(1 - s.eclipse), s.rage, s.glare)
    gl.uniform1f(puffClock, t)
    // Every shower inherits its cloud's parallax, drift and projected width.
    // Freeze the weather clock (not the shader clock) under the eclipse.
    const swell = s.thunder
    const motion = s.intensity*(1-swell)+swell
    const sway = 14*(1 + 1.6*motion)*(1-.58*swell)
    const bob = 6*s.kick*s.intensity*(1-swell)
    const flash = s.frozen ? 0 : goal.lightning ?? 0
    const seed = goal.strike ?? 0
    if (s.rain>.001) {
      gl.useProgram(storm)
      gl.uniform2f(stormSize,w,h)
      gl.uniform3f(stormMoon,mx,my,radius)
      gl.uniform4f(air, s.rain, swell, s.frozen ? 0 : s.fire, s.frozen ? 1 : 0)
      gl.uniform1f(fall,s.fall)
      gl.uniform1f(solo,s.solo)
      if (s.solo > .01) {
        gl.uniform4f(spot, ((goal.spotX ?? 0) - bounds.left) / scale, ((goal.spotY ?? 0) - bounds.top) / scale,
          ((goal.poolX ?? 0) - bounds.left) / scale, ((goal.poolY ?? 0) - bounds.top) / scale)
      }
      gl.useProgram(puff)
    }
    function cloud(i: number, cx: number, cy: number, width: number, depth: number, strength: number, isBank = false) {
      const phase = s.drift*.13 + i*2.3 + cx*.01
      const x = cx + (px*11*(1-swell) + Math.sin(phase)*sway)*depth
      const y = cy + (py*7*(1-swell) + Math.sin(phase*.81)*4*(1+motion) - bob - scroll*37*(1-swell))*depth
      if (!isBank) width *= 1+.24*swell
      const height = width*.6
      if (y-height/2>h || y+height/2<0) return
      const strike = !isBank && (mobile ? i===1 : i===0 || (i===3 && seed%3!==1) || (i===1 && seed%3===1))
      if (!isBank && s.rain>.001) {
        gl.useProgram(storm)
        gl.blendFunc(gl.ONE,gl.ONE)
        const length = 123+width
        gl.uniform4f(source,x,y,width,i+depth)
        gl.uniform4f(bolt,0,0,0,0)
        gl.uniform4f(stormRect,(x-.4*width-length*.32)/w,1-(y+length)/h,(.8*width+length*.32)/w,length/h)
        gl.drawArrays(gl.TRIANGLE_STRIP,0,4)
        if (strike && flash>.025) {
          // Storm forks descend from the sky. At ignition they jump from
          // the nearest point on the limb straight into the lit cloud.
          const fiery = s.fire>.42
          const distance = Math.max(1,Math.hypot(x-mx,y-my))
          const ax = fiery ? mx+(x-mx)*radius/distance : x+width*.49
          const ay = fiery ? my+(y-my)*radius/distance : -24
          const pad = Math.hypot(ax-x,ay-y)*.32
          gl.uniform4f(bolt,ax,ay,flash,seed+i*19)
          gl.uniform4f(stormRect,(Math.min(x,ax)-pad)/w,1-(Math.max(y,ay)+pad)/h,
            (Math.abs(x-ax)+2*pad)/w,(Math.abs(y-ay)+2*pad)/h)
          gl.drawArrays(gl.TRIANGLE_STRIP,0,4)
        }
        gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA)
        gl.useProgram(puff)
      }
      gl.uniform4f(stormLight,swell,flash*(strike ? 1 : .17),s.jawOpen*s.fire*(1-s.eclipse),s.solo)
      const dx = (mx-x)*(.74+.26*swell), dy = Math.max(125,y-my+130)*(1-swell)+(y-my+24)*swell
      const dz = -60, len = Math.hypot(dx,dy,dz)
      gl.uniform3f(light, dx/len, dy/len, dz/len)
      gl.uniform2f(view, depth*px*.039, depth*(py-scroll)*.029)
      gl.uniform2f(tile, i%3, Math.floor(i/3))
      gl.uniform1f(opacity, strength)
      gl.uniform1f(bank, isBank ? 1 : 0)
      gl.uniform4f(rect, (x-width/2)/w, 1-(y+height/2)/h, width/w, height/h)
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
    }

    // Cool distant silhouettes, warm middle stratum, then the violet foreground.
    const base = mobile ? 645 : 507
    gl.uniform3f(shade, .28,.22,.42)
    gl.uniform3f(sun, .85,.68,.86)
    cloud(3, 4, base+12, 566, .23, .61, true)
    cloud(1, w-40, base+4, 558, .25, .52, true)
    cloud(4, w*.62, base+51, 405, .20, .56, true)
    gl.uniform3f(shade, .55,.32,.60)
    gl.uniform3f(sun, 1.,.72,.78)
    cloud(0, -28, base+50, 526, .54, .98, true)
    cloud(4, w-50, base+54, 546, .55, 1, true)
    gl.uniform3f(shade, .26,.22,.47)
    gl.uniform3f(sun, .79,.63,.86)
    cloud(2, 2, base+123, 677, .95, 1, true)
    cloud(3, w+27, base+126, 638, .98, 1, true)
    if (mobile) {
      cloud(1, w*.26, 43, 114, .45, .84)
      cloud(0, w*.93, 89, 103, .66, .73)
    } else {
      cloud(0, w*(.38-.193*s.solo), 74+4*swell-28*s.solo, 143, .64, .79)
      cloud(5, w*.477, 121+35*swell, 69, .32, .49)
      cloud(4, -9, 212, 176, .67, .88)
      cloud(2, w*(.988+.027*swell), 228+28*swell, 192, .84, .85)
      gl.uniform3f(shade, .445,.31,.59)
      gl.uniform3f(sun, 1.,.815,.843)
      cloud(3, w*(.719+.197*swell), 157-21*swell, 192, .96, .99)
      cloud(1, w*(.797+.062*swell), 301+58*swell, 162, .77, .95)
      gl.uniform3f(shade, .44,.51,.75)
      gl.uniform3f(sun, .97,.951,1.)
      cloud(4, w*(.89-.043*swell), 129-77*swell, 82, .53, .96)
    }
  }
}

/** Owned by the active mode, never by a route. A lost context rebuilds its atlas. */
export function mountCloudSky(): () => void {
  const canvas = document.createElement("canvas")
  canvas.id = "hemo-cloud-sky"
  canvas.style.cssText = "position:fixed;inset:0;width:100%;height:100%;pointer-events:none;display:block"
  canvas.setAttribute("aria-hidden", "true")
  const context = canvas.getContext("webgl2", { alpha: false, depth: false, antialias: false, powerPreference: "low-power" })
  if (!context) return () => {}
  const gl = context
  const motion = matchMedia("(prefers-reduced-motion: reduce)")
  const events = new AbortController()
  const { signal } = events
  let draw: ReturnType<typeof renderer>
  let frame = 0, last = 0, time = 0, x = 0, y = 0, tx = 0, ty = 0, scroll = 0
  // Every mount starts calm; whatever drove the last one is gone.
  setHemoSkyDrive(null)
  const sky = restState()
  /** Ease every channel toward its goal: the eclipse snaps in over 0.22 s and lets go slowly. */
  function ease(dt: number) {
    const to = (v: number, g: number, tau: number) => v + (g - v)*(1 - Math.exp(-dt/tau))
    sky.intensity = to(sky.intensity, goal.intensity, .35)
    sky.moonScale = to(sky.moonScale, goal.moonScale, goal.moonScale > sky.moonScale ? .4 : .7)
    const de = goal.eclipse - sky.eclipse
    sky.eclipse += Math.sign(de)*Math.min(Math.abs(de), dt/(de > 0 ? .22 : .8))
    sky.kick = Math.max(kickIn, sky.kick*Math.exp(-dt/.16))
    kickIn = 0
    sky.aurora = to(sky.aurora, goal.auroraBoost, .5)
    sky.comet = to(sky.comet, goal.cometBoost, .4)
    sky.spinBoost = to(sky.spinBoost, goal.spinBoost, .5)
    sky.hue = to(sky.hue, goal.hueShift, .2)
    sky.spin += dt*.1*(1 + 3*sky.spinBoost)
    if (!goal.eclipse) sky.jawOpen = to(sky.jawOpen, goal.jawOpen ?? 0, (goal.jawOpen ?? 0) > .25 ? .035 : .115)
    sky.solo = to(sky.solo,goal.solo ?? 0,.17)
    sky.frozen = goal.eclipse > .5
    if (sky.frozen && sky.rain === 0) {
      // The lab can jump straight to the freeze without a preceding rain bar.
      sky.rain = goal.rain ?? 0
      sky.thunder = goal.thunder ?? 0
    }
    if (!sky.frozen) {
      sky.rain = to(sky.rain,goal.rain ?? 0,.32)
      sky.thunder = to(sky.thunder,goal.thunder ?? 0,.49)
      if (sky.thunder > .999 && goal.thunder === 1) sky.thunder = 1
      sky.fall += dt*(.55+sky.thunder*.95)*(1-.77*sky.solo)
      sky.drift += dt*(1-.77*sky.solo)*(1 + 2.4*sky.intensity + 2.6*Math.max(0, sky.intensity - .75)*4 + 3.5*sky.fire)
    }
    // The turn goes through a lag stage: the moon starts its swing slowly and settles with weight.
    sky.turnLag = to(sky.turnLag, goal.faceTurn, .3)
    sky.turnEase = to(sky.turnEase, sky.turnLag, .28)
    sky.fireEase = to(sky.fireEase, goal.firePower, goal.firePower > sky.fireEase ? .25 : .35)
    sky.rageEase = to(sky.rageEase, goal.rage, .3)
    sky.glareEase = to(sky.glareEase, goal.eyeGlare, .15)
    // The peek: round to show the face, a flash of the eyes and a puff of fire, and innocently back.
    let turn = 0, puff = 0, flash = 0
    if (sky.peek >= 0) {
      sky.peek += dt
      const k = sky.peek/PEEK_S
      if (k >= 1) sky.peek = -1
      else {
        const there = smoothstep(0, .36, k), back = 1 - smoothstep(.6, 1, k)
        turn = .92*there*back
        flash = smoothstep(.3, .42, k)*(1 - smoothstep(.55, .68, k))
        puff = .45*flash
      }
    }
    sky.faceTurn = Math.max(sky.turnEase, turn)
    sky.fire = Math.max(sky.fireEase, puff)
    sky.rage = Math.max(sky.rageEase, .55*flash)
    sky.glare = Math.max(sky.glareEase, flash)
  }
  function peek() {
    if (motion.matches || (sky.peek >= 0 && sky.peek < PEEK_S*.7)) return
    sky.peek = 0
    if (!frame && !document.hidden && !gl.isContextLost()) frame = requestAnimationFrame(paint)
  }
  function stop() {
    cancelAnimationFrame(frame)
    frame = last = 0
  }
  function paint(now: number) {
    frame = 0
    if (document.hidden || gl.isContextLost()) return
    if (dpr !== window.devicePixelRatio) measure()
    if (!bounds.width || !bounds.height) return
    if (motion.matches) {
      draw(0, 0, 0, 0, restState(), bounds)
      return
    }
    const dt = last ? Math.max(0, Math.min(.06, (now-last)*.001)) : 0
    last = now
    time += dt
    const k = 1-Math.exp(-6*dt)
    x += (tx-x)*k
    y += (ty-y)*k
    scroll += (Math.tanh(window.scrollY/500)-scroll)*k
    ease(dt)
    draw(time, x, y, scroll, sky, bounds)
    frame = requestAnimationFrame(paint)
  }
  // A fixed canvas can change size without window.resize (scrollbars,
  // viewport chrome, zoom). Redraw before the new box can stretch an old frame.
  let bounds: DOMRect, dpr = 0
  const observer = new ResizeObserver(([entry]) => {
    if (!entry || !bounds || entry.contentRect.width !== bounds.width || entry.contentRect.height !== bounds.height) resize()
  })
  function measure() {
    bounds = canvas.getBoundingClientRect()
    dpr = window.devicePixelRatio || 1
    const ratio = Math.min(dpr, Math.sqrt(6_000_000 / Math.max(1,bounds.width*bounds.height)))
    const width = Math.max(1,Math.round(bounds.width*ratio))
    const height = Math.max(1,Math.round(bounds.height*ratio))
    if (canvas.width !== width) canvas.width = width
    if (canvas.height !== height) canvas.height = height
  }
  function resize() {
    stop()
    if (document.hidden || gl.isContextLost()) return
    if (!canvas.isConnected) document.body.prepend(canvas)
    measure()
    paint(performance.now())
  }
  function dispose() {
    observer.disconnect()
    events.abort()
    stop()
    setHemoSkyDrive(null)
    canvas.remove()
    moonAt = null
    window.__hemoMoonPos = null
    gl.getExtension("WEBGL_lose_context")?.loseContext()
  }
  function start() {
    try {
      draw = renderer(gl)
      observer.observe(canvas)
      resize()
    } catch (error) {
      console.warn("Midnight sky unavailable", error)
      dispose()
    }
  }
  canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); stop() }, { signal })
  canvas.addEventListener("webglcontextrestored", start, { signal })
  document.addEventListener("visibilitychange", resize, { signal })
  motion.addEventListener("change", resize, { signal })
  window.addEventListener("resize", resize, { signal })
  window.addEventListener(HEMO_SKY_EVENT, e => {
    setHemoSkyDrive((e as CustomEvent<Partial<HemoSkyDrive> | null>).detail ?? null)
  }, { signal })
  window.addEventListener(HEMO_MOON_PEEK_EVENT, peek, { signal })
  window.addEventListener("pointermove", e => {
    tx = e.clientX/innerWidth*2-1
    ty = 1-e.clientY/innerHeight*2
  }, { signal, passive: true })
  start()
  return dispose
}
