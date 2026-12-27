import { useSyncExternalStore } from "react"

/*
 * What the page's small simulations share: a WebGL2 layer that prints rectangles in the
 * charts' own ink (the drop's crimson through an interleaved-gradient dither, one CSS px to the
 * cell, on a clear ground), and a frame clock that stops when a run has settled, when its stage
 * leaves the screen and when the tab is hidden. Type is never drawn here: it is set in the DOM
 * above the layer, at the sheet's one size.
 */

/** A bar of caustic crimson, as the charts print it. level: density (2 is solid); energy: wet and bright. */
export const INK = 0
/** Flat diagonal hatching in a grey of `level`: what is idle, or still to run. */
export const HATCH = 1
/** One flat tone through the dither: energy 0 is paper white, 1 the drop's crimson. */
export const TONE = 2

const VERTEX = `#version 300 es
layout(location = 0) in vec2 aCorner;  // 0..1 across the rectangle, 0..1 down it
layout(location = 1) in vec4 aRect;    // x, y, w, h in CSS px
layout(location = 2) in vec4 aInk;     // kind, level, energy, seed
layout(location = 3) in float aSlide;  // px the hatching has moved along
uniform vec2 uView;                    // the layer in CSS px
out vec2 vCss;
out float vDown;
flat out vec4 vInk;
flat out float vSlide;
void main() {
  vec2 p = aRect.xy + aCorner * aRect.zw;
  vCss = p;
  vDown = (aCorner.y - 0.5) * aRect.w;
  vInk = aInk;
  vSlide = aSlide;
  gl_Position = vec4(p.x / uView.x * 2.0 - 1.0, 1.0 - p.y / uView.y * 2.0, 0.0, 1.0);
}`

// hash, noise, fbm, ign and causticAt are BenchCharts' bar shader's, so a bar here is the same ink.
const FRAGMENT = `#version 300 es
precision highp float;
in vec2 vCss;
in float vDown;
flat in vec4 vInk;
flat in float vSlide;
uniform float uTime, uCell;
out vec4 o;

const vec3 RED = vec3(220.0, 31.0, 58.0) / 255.0;   // #dc1f3a
const vec3 WET = vec3(244.0, 104.0, 118.0) / 255.0; // the same ink catching light
const vec3 PAPER = vec3(0.94);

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

void main() {
  float kind = vInk.x, level = vInk.y, e = vInk.z;
  float lit = level;
  vec3 ink = RED;
  if (kind < 0.5) {
    float c = causticAt(vec2(vCss.x, vDown), vInk.w + 5.0, uTime * 0.8 + e * 1.4);
    lit = (0.44 + 0.60 * c + e * 0.36) * level;
    ink = mix(RED, WET, clamp(e, 0.0, 1.0) * 0.65);
  } else if (kind < 1.5) {
    if (mod(vCss.x + vDown - vSlide, 6.0) >= 1.1) discard;
    o = vec4(vec3(level), 1.0);
    return;
  } else {
    ink = e > 0.5 ? RED : PAPER;
  }
  if (lit <= ign(floor(gl_FragCoord.xy / uCell))) discard;
  o = vec4(ink, 1.0);
}`

const STRIDE = 9

/** One canvas of ink. Queue rectangles in CSS px from the canvas's top left, then `draw`. */
export class InkLayer {
  private data = new Float32Array(STRIDE * 128)
  private count = 0
  private cssW = 1
  private cssH = 1
  private dpr = 1

  private constructor(
    private canvas: HTMLCanvasElement,
    private gl: WebGL2RenderingContext,
    private prog: WebGLProgram,
    private vao: WebGLVertexArrayObject,
    private corners: WebGLBuffer,
    private instances: WebGLBuffer,
  ) {}

  /** Null where there is no WebGL2: a simulation then shows its type alone. */
  static create(canvas: HTMLCanvasElement): InkLayer | null {
    const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, depth: false, stencil: false, powerPreference: "low-power" })
    if (!gl) return null
    const prog = gl.createProgram()
    for (const [type, src] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]] as const) {
      const sh = gl.createShader(type)!
      gl.shaderSource(sh, src)
      gl.compileShader(sh)
      gl.attachShader(prog, sh)
      gl.deleteShader(sh)
    }
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { gl.deleteProgram(prog); return null }
    const vao = gl.createVertexArray()
    gl.bindVertexArray(vao)
    const corners = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, corners)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
    const instances = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, instances)
    for (const [at, size, offset] of [[1, 4, 0], [2, 4, 16], [3, 1, 32]] as const) {
      gl.enableVertexAttribArray(at)
      gl.vertexAttribPointer(at, size, gl.FLOAT, false, STRIDE * 4, offset)
      gl.vertexAttribDivisor(at, 1)
    }
    gl.bindVertexArray(null)
    return new InkLayer(canvas, gl, prog, vao, corners, instances)
  }

  /** The layer's size in CSS px, as last drawn. */
  get width() { return this.cssW }
  get height() { return this.cssH }

  begin() { this.count = 0 }

  /** An upright rectangle of one kind of ink. `slide` moves hatching along, in px. */
  rect(x: number, y: number, w: number, h: number, kind: number, level: number, energy = 0, seed = 0, slide = 0) {
    if (w <= 0 || h <= 0) return
    if (this.count * STRIDE >= this.data.length) {
      const grown = new Float32Array(this.data.length * 2)
      grown.set(this.data)
      this.data = grown
    }
    this.data.set([x, y, w, h, kind, level, energy, seed, slide], this.count++ * STRIDE)
  }

  /** `time` moves the caustics. */
  draw(time: number) {
    const { gl, canvas } = this
    this.dpr = Math.min(devicePixelRatio || 1, 2)
    this.cssW = Math.max(1, canvas.clientWidth)
    this.cssH = Math.max(1, canvas.clientHeight)
    const w = Math.round(this.cssW * this.dpr), h = Math.round(this.cssH * this.dpr)
    if (canvas.width !== w) canvas.width = w
    if (canvas.height !== h) canvas.height = h
    gl.viewport(0, 0, w, h)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    if (!this.count) return
    gl.useProgram(this.prog)
    gl.uniform2f(gl.getUniformLocation(this.prog, "uView"), this.cssW, this.cssH)
    gl.uniform1f(gl.getUniformLocation(this.prog, "uTime"), time)
    gl.uniform1f(gl.getUniformLocation(this.prog, "uCell"), Math.max(1, Math.round(this.dpr * 1.1)))
    gl.bindVertexArray(this.vao)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instances)
    gl.bufferData(gl.ARRAY_BUFFER, this.data.subarray(0, this.count * STRIDE), gl.DYNAMIC_DRAW)
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count)
    gl.bindVertexArray(null)
  }

  dispose() {
    const { gl } = this
    gl.deleteBuffer(this.corners)
    gl.deleteBuffer(this.instances)
    gl.deleteVertexArray(this.vao)
    gl.deleteProgram(this.prog)
  }
}

export const reducedMotion = (): boolean => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches

/** A phone column (the sheet's 640px step): the diagrams switch to their stacked plans. */
const NARROW_QUERY = "(max-width: 640px)"
const subscribeNarrow = (change: () => void) => {
  const mq = matchMedia(NARROW_QUERY)
  mq.addEventListener("change", change)
  return () => mq.removeEventListener("change", change)
}
export const useNarrowSim = (): boolean =>
  useSyncExternalStore(subscribeNarrow, () => matchMedia(NARROW_QUERY).matches, () => false)

export interface SimClock {
  /** Ask for frames until `frame` says the run has settled. */
  wake(): void
  dispose(): void
}

/**
 * Calls `frame(dt, now)` on animation frames for as long as it returns true, the stage is on
 * screen and the tab is shown; a settled run costs nothing. `dt` is 0 on the first frame after a
 * pause, so a run that keeps its own time resumes where it stopped. `onArrive` fires once, the
 * first time two fifths of the stage are in view.
 */
export function simClock(stage: Element, frame: (dt: number, now: number) => boolean, onArrive?: () => void, onPause?: () => void): SimClock {
  let raf = 0, last = 0, want = false, visible = false, arrived = false
  const tick = (now: number) => {
    raf = 0
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 0
    last = now
    want = frame(dt, now)
    if (want && visible && !document.hidden) raf = requestAnimationFrame(tick)
    else last = 0
  }
  const run = () => {
    if (!raf && want && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(tick) }
  }
  const pause = () => { cancelAnimationFrame(raf); raf = 0; last = 0; onPause?.() }
  const io = new IntersectionObserver(entries => {
    const entry = entries[entries.length - 1]
    if (!entry) return
    visible = entry.isIntersecting
    if (!visible) { pause(); return }
    if (!arrived && entry.intersectionRatio >= 0.4) { arrived = true; onArrive?.() }
    run()
  }, { threshold: [0, 0.4] })
  io.observe(stage)
  const onShown = () => { if (document.hidden) pause(); else run() }
  document.addEventListener("visibilitychange", onShown)
  return {
    wake() { want = true; run() },
    dispose() {
      pause()
      io.disconnect()
      document.removeEventListener("visibilitychange", onShown)
    },
  }
}

/** Set an element's text through the text node React gave it, so React and a run never disagree on the node. */
export function setText(el: Element | null | undefined, text: string) {
  if (!el) return
  const node = el.firstChild
  if (node && node.nodeType === 3) { if (node.nodeValue !== text) node.nodeValue = text }
  else el.textContent = text
}

/** An element's box relative to its stage, in CSS px. */
export function boxIn(stage: Element, el: Element): { x: number; y: number; w: number; h: number } {
  const s = stage.getBoundingClientRect(), r = el.getBoundingClientRect()
  return { x: r.left - s.left, y: r.top - s.top, w: r.width, h: r.height }
}