import {useEffect, useRef} from "react"
import {Try} from "./Try"
import {instantiate} from "./ExhibitWasm"
import {NeoBloodCode} from "./NeoBloodCode"
import {isKawaii, sampleDance, subscribeKawaii} from "./Dance"
import {playSfx} from "./bloodSfx"
import examples from "./examples.json"
import "./Finale.css"

const lines = examples.flow.split("\n").map((code,i)=>({id:`flow-${i}`,code}))
const width = 896, height = 416
const columns = width/4, rows = height/4, size = columns*rows

type Liquid = {
  memory: WebAssembly.Memory
  blood_alloc(bytes:number, alignment:number):number
  airlock_particle_size():number
  airlock_grain_size():number
  airlock_seed(drops:number, count:number, grains:number, n:number, grid:number, cells:number):void
  airlock_grains(drops:number, count:number, grains:number, n:number, grid:number, cells:number, dt:number):void
  airlock_pour(drops:number, count:number):void
  airlock_splash(drops:number, count:number, x:number, y:number, force:number):void
  airlock_flow(drops:number, count:number, x:number, y:number, dx:number, dy:number, pull:number, time:number, dt:number):void
  airlock_surface(drops:number, count:number, field:number, length:number, rgba:number, bytes:number):void
}

// The film closes the silhouette between marks. Each square samples the
// same light once, at its moving center.
const lighting = `
uniform highp sampler2D surface;
uniform vec2 resolution;
uniform bool film, kawaii;
const vec3 paper = vec3(.97,.951,.912);

vec4 sampleAt(vec2 uv) {
  return texture(surface,uv+.5/vec2(textureSize(surface,0)));
}
float shine(vec3 r, vec3 center, vec3 spread) {
  vec3 d = (r-center)/spread;
  return exp(-dot(d,d));
}
vec4 light(vec3 normal) {
  vec3 raw = normal*255. - vec3(128.,128.,0.);
  vec3 n = dot(raw,raw) > 1e-6 ? normalize(raw) : vec3(0.,0.,1.);
  vec3 r = 2.*n*n.z - vec3(0,0,1);
  float sun = max(0.,dot(n,vec3(-.56,-.77,.30)));
  float rim = pow(1.-n.z,2.);
  float ruby = .43+.48*sun*sun+.45*pow(max(0.,dot(n.xy,vec2(.36,.91))),3.)+.31*rim;
  float spec = 1.28*shine(r,vec3(-.41,-.78,.47),vec3(.38,.109,.6))
             + .42*shine(r,vec3(-.46,-.76,.54),vec3(.68,.29,.82))
             + .91*shine(r,vec3(-.88,-.18,-.17),vec3(.095,.31,.70))
             + .64*shine(r,vec3(.62,.63,-.44),vec3(.31,.11,.65))
             + rim*sun*1.4;
  vec3 red = vec3(.97,.037,.114)*(.65+.35*ruby);
  if (kawaii) red = mix(vec3(1.,.28,.55),vec3(1.,.72,.84),.3+.7*sun)*(.8+.28*ruby) + vec3(.8,.72,1.)*rim*.46;
  return vec4(mix(red,paper,smoothstep(.07,1.,spec)),.1+.87*ruby+.42*spec);
}`

const vertex = `#version 300 es
${lighting}
layout(location=0) in vec3 grain;
layout(location=1) in vec2 velocity;
uniform vec3 retire;
flat out vec3 mark;
flat out vec2 stretch;
flat out vec4 ink;

void main() {
  if (film) {
    vec2 xy = vec2((gl_VertexID<<1)&2, gl_VertexID&2);
    gl_Position = vec4(2.*xy-1.,0,1);
    return;
  }
  vec2 uv = grain.xy / vec2(${width}.,${height}.);
  vec4 s = sampleAt(uv);
  float wet = smoothstep(.035,.32,s.a);
  if (wet <= 0.) {
    gl_Position = vec4(2.,2.,0.,1.);
    gl_PointSize = 0.;
    ink = vec4(0.);
    mark = vec3(0.);
    stretch = vec2(0.);
    return;
  }
  vec4 lit = light(s.rgb);
  // The grain's identity stays with it, even under a moving reflection.
  float id = float(gl_VertexID);
  vec3 p = fract(id*vec3(.1031,.1030,.0973));
  p += dot(p,p.yzx+33.33);
  float noise = fract((p.x+p.y)*p.z);
  float glint = smoothstep(.96,1.,noise);
  ink = vec4(mix(lit.rgb,paper,.15*glint),1.)*wet;
  // Deposit the same amount of ink per area when the sheet compresses.
  float pitch = resolution.x/${width}. * inversesqrt(max(grain.z, 1e-6));
  if (id>=retire.x) pitch *= smoothstep(0.,retire.z,retire.y-id);
  float side = pitch*clamp(lit.a+.46*(noise-.5)+.06*glint,.13,1.15);
  mark = vec3(uv*resolution,side);
  // Stretch along the current. A stationary mark is square.
  vec2 v = velocity;
  stretch = vec2(v.x*v.x-v.y*v.y,2.*v.x*v.y)*(.24/(12.+dot(v,v)));
  gl_Position = vec4(uv*vec2(2,-2)+vec2(-1,1),0,1);
  gl_PointSize = ceil(1.5*side)+2.;
}`

const fragment = `#version 300 es
precision highp float;
${lighting}
uniform float dustPitch;
flat in vec3 mark;
flat in vec2 stretch;
flat in vec4 ink;
out vec4 color;

float square(vec2 distance, float side) {
  vec2 a = clamp(.5*side-distance+.5, 0., min(1., side));
  return a.x*a.y;
}
// The stars are behind the liquid.
float dust(vec2 px, vec2 uv) {
  vec2 cell = floor(px/dustPitch);
  vec3 p = fract(cell.xyx*vec3(.1031,.1030,.0973));
  p += dot(p,p.yzx+33.33);
  vec2 edge = min(uv,1.-uv);
  float star = smoothstep(.995,1.,fract((p.x+p.y)*p.z))*smoothstep(0.,.1,min(edge.x,edge.y));
  vec2 d = abs(px-(cell+.5)*dustPitch);
  return square(d,dustPitch*star)*(.22+.65*fract(p.x*p.y));
}
void main() {
  vec2 px = vec2(gl_FragCoord.x,resolution.y-gl_FragCoord.y);
  if (!film) {
    vec2 d = px-mark.xy;
    d -= mat2(stretch.x,stretch.y,stretch.y,-stretch.x)*d;
    color = ink*(kawaii ? clamp(.58*mark.z-length(d)+.5,0.,min(1.,mark.z)) : square(abs(d),mark.z));
    return;
  }
  vec2 uv = px/resolution;
  vec4 s = sampleAt(uv);
  float wet = smoothstep(.035,.32,s.a);
  color = vec4(kawaii ? vec3(1.,.8,.73) : paper,1.)*dust(px,uv)*(1.-wet);
  if (wet<=0.) return;
  vec4 lit = light(s.rgb);
  float gloss = smoothstep(.735,1.16,lit.a);
  float fill = mix(min(1.,lit.a*lit.a),.012+.988*gloss*gloss,smoothstep(.19,.88,s.a));
  color += vec4(lit.rgb,1.)*(wet*fill);
}`

const UNAVAILABLE = "this simulation needs WebAssembly and WebGL2."

function plate(canvas:HTMLCanvasElement, marks:Float32Array, stride:number) {
  const gl = canvas.getContext("webgl2",{antialias:false,depth:false,stencil:false})
  if (!gl) throw Error("WebGL2 unavailable")
  const program = gl.createProgram()
  if (!program) throw Error("WebGL2 program unavailable")
  const shader = (type:number, source:string)=>{
    const s = gl.createShader(type)
    if (!s) { gl.deleteProgram(program); throw Error("WebGL2 shader unavailable") }
    gl.shaderSource(s,source)
    gl.compileShader(s)
    gl.attachShader(program,s)
    gl.deleteShader(s)
  }
  shader(gl.VERTEX_SHADER,vertex)
  shader(gl.FRAGMENT_SHADER,fragment)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) ?? "WebGL2 link failed"
    gl.deleteProgram(program)
    throw Error(log)
  }
  gl.useProgram(program)
  const texture = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D,texture)
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,columns,rows)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR)
  const buffer = gl.createBuffer()
  gl.bindBuffer(gl.ARRAY_BUFFER,buffer)
  gl.bufferData(gl.ARRAY_BUFFER,marks.byteLength,gl.DYNAMIC_DRAW)
  gl.vertexAttribPointer(0,3,gl.FLOAT,false,stride,0)
  gl.enableVertexAttribArray(0)
  gl.vertexAttribPointer(1,2,gl.FLOAT,false,stride,12)
  gl.enableVertexAttribArray(1)
  gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
  const resolution = gl.getUniformLocation(program,"resolution")
  const dustPitch = gl.getUniformLocation(program,"dustPitch")
  const film = gl.getUniformLocation(program,"film")
  const kawaii = gl.getUniformLocation(program,"kawaii")
  const retire = gl.getUniformLocation(program,"retire")
  return {
    resize(){
      const dpr = Math.min(2,devicePixelRatio)
      const w = Math.round(canvas.clientWidth*dpr), h = Math.round(canvas.clientHeight*dpr)
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w
        canvas.height = h
      }
      gl.viewport(0,0,canvas.width,canvas.height)
      gl.uniform2f(resolution,canvas.width,canvas.height)
      gl.uniform1f(dustPitch,Math.round(dpr*2))
    },
    print(data:Uint8Array, count:number, target:number, edge:number, fade:number){
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,columns,rows,gl.RGBA,gl.UNSIGNED_BYTE,data)
      gl.bufferSubData(gl.ARRAY_BUFFER,0,marks,0,count*stride/4)
      gl.uniform3f(retire,target,edge,fade)
      gl.uniform1i(kawaii,Number(isKawaii()))
      gl.uniform1i(film,1)
      gl.disable(gl.BLEND)
      gl.drawArrays(gl.TRIANGLES,0,3)
      gl.uniform1i(film,0)
      gl.enable(gl.BLEND)
      gl.drawArrays(gl.POINTS,0,count)
    },
    dispose(){
      gl.deleteBuffer(buffer)
      gl.deleteTexture(texture)
      gl.deleteProgram(program)
    },
  }
}

function exhibit(canvas:HTMLCanvasElement, stats:HTMLElement, wasm:Liquid) {
  const phone = canvas.clientWidth < 570
  const per = phone ? 2 : 5
  let count = phone ? 1024 : 2048
  const stride = wasm.airlock_grain_size()
  const drops = wasm.blood_alloc(wasm.airlock_particle_size()*count,16)
  const field = wasm.blood_alloc(size*12,16)
  const pixels = wasm.blood_alloc(size*4,16)
  const grains = wasm.blood_alloc(stride*per*count,16)
  const data = new Uint8Array(wasm.memory.buffer,pixels,4*size)
  const marks = new Float32Array(wasm.memory.buffer,grains,stride*per*count/4)
  let screen = plate(canvas,marks,stride)
  wasm.airlock_pour(drops,count)
  wasm.airlock_seed(drops,count,grains,count*per,field,3*size)
  const motion = matchMedia("(prefers-reduced-motion: reduce)")
  let visible = false, lost = false, frame = 0, last = 0, time = 0
  let x = width/2, y = height/2, dx = 0, dy = 0, held = false, pressed = 0
  let samples = 0, missed = 0, target = count, edge = count
  const fade = 32, HOLD = 200
  const number = new Intl.NumberFormat("en-US")
  // Replacing a child wakes page-wide DOM observers on every sample.
  const label = stats.firstChild!
  function caption() {
    label.nodeValue = `${number.format(count)} particles`
  }
  // The song stirs the pool. A real pointer hold wins.
  function hand(now:number) {
    const d = held ? null : sampleDance(now)
    if (!d?.active) return [x,y,dx,dy,Number(held && now-pressed>HOLD)] as const
    const g = d.gain, a = d.beatPos*Math.PI*.5
    return [
      width*(.5+.25*Math.sin(a)*g), height*(.5+.22*Math.cos(a*1.5)*g),
      Math.cos(a)*(10+28*d.kick)*g, (-Math.sin(a*1.5)*14-d.kick*32+d.snare*20)*g,
      d.kick>.45 ? .82*g : 0,
    ] as const
  }
  function draw(dt=0) {
    const start = performance.now()
    if (dt) {
      wasm.airlock_flow(drops,count,...hand(last),time,dt)
      wasm.airlock_grains(drops,count,grains,count*per,field,3*size,dt)
    }
    wasm.airlock_surface(drops,count,field,size*3,pixels,data.length)
    screen.print(data,count*per,target*per,edge*per,fade*per)
    return performance.now()-start
  }
  function animate(now:number) {
    const elapsed = last ? Math.max(0,now-last) : 1000/60
    last = Math.max(last,now)
    // Half speed at 60 Hz. Bound the step so a compressed pool stays
    // stable even before the particle budget catches up to a slow frame.
    const dt = Math.min(.7,elapsed*.033)
    edge = Math.max(target,edge-4)
    count = Math.min(count,edge)
    const duration = draw(dt)
    time += dt/60
    dx = dy = 0
    if (elapsed>20 || duration>10) missed++
    samples++
    if (samples===4 && !label.nodeValue?.trim()) caption()
    if (samples===30) {
      if (missed>7 && count===target) {
        // Fade the retiring particles for eight frames before removing them.
        target = Math.max(512,Math.floor(count*.75))
        edge = count+fade
      }
      caption()
      samples = missed = 0
    }
    frame = requestAnimationFrame(animate)
  }
  function sync() {
    cancelAnimationFrame(frame)
    last = 0
    canvas.tabIndex = motion.matches ? -1 : 0
    canvas.setAttribute("role",motion.matches ? "img" : "button")
    canvas.setAttribute("aria-label",motion.matches ? "fluid simulation." :
      "move the pointer or use the arrow keys to stir the fluid. click or press space to splash it. hold to pull it.")
    if (!visible || document.hidden || lost) { release(); return }
    screen.resize()
    if (motion.matches) { release(); draw(); caption() }
    else frame = requestAnimationFrame(animate)
  }
  function point(e:PointerEvent) {
    if (!e.isPrimary || motion.matches) return
    const box = canvas.getBoundingClientRect()
    if (!box.width || !box.height) return
    const u = (e.clientX-box.left)*width/box.width
    const v = (e.clientY-box.top)*height/box.height
    if (e.type==="pointermove") {
      dx = Math.max(-40,Math.min(40,dx+u-x))
      dy = Math.max(-40,Math.min(40,dy+v-y))
    }
    x = u
    y = v
  }
  function press(e:PointerEvent) {
    if (!e.isPrimary || motion.matches || e.button!==0) return
    point(e)
    canvas.setPointerCapture(e.pointerId)
    hold()
    if (e.pointerType!=="touch") splash()
  }
  // A finger may be starting a scroll, so a tap counts only when it lifts.
  function lift(e:PointerEvent) {
    if (e.pointerType==="touch" && held && performance.now()-pressed<HOLD) splash()
    release()
  }
  // A click splashes. Holding on pulls the fluid back.
  function hold() { held = true; pressed = performance.now() }
  function splash() {
    if (lost || !visible) return
    wasm.airlock_splash(drops,count,x,y,18)
    playSfx("drop")
  }
  function release() { held = false; dx = dy = 0 }
  function key(e:KeyboardEvent) {
    if (motion.matches || !visible) return
    if (e.key===" " || e.key==="Enter") {
      if (e.type==="keyup") held = false
      else if (!e.repeat) { hold(); splash() }
    }
    else if (e.type==="keydown" && e.key.startsWith("Arrow")) {
      dx = e.key==="ArrowLeft" ? -36 : e.key==="ArrowRight" ? 36 : 0
      dy = e.key==="ArrowUp" ? -36 : e.key==="ArrowDown" ? 36 : 0
      x = Math.max(0,Math.min(width,x+dx))
      y = Math.max(0,Math.min(height,y+dy))
    } else return
    e.preventDefault()
  }
  const io = new IntersectionObserver(([entry])=>{visible=!!entry?.isIntersecting;sync()})
  const ro = new ResizeObserver(sync)
  io.observe(canvas)
  ro.observe(canvas)
  const controller = new AbortController()
  const options = {signal:controller.signal}
  const recolor = subscribeKawaii(()=>{ if (visible && !lost && !document.hidden) draw() })
  motion.addEventListener("change",sync,options)
  document.addEventListener("visibilitychange",sync,options)
  window.addEventListener("blur",release,options)
  canvas.addEventListener("pointerenter",point,options)
  canvas.addEventListener("pointermove",point,options)
  canvas.addEventListener("pointerdown",press,options)
  canvas.addEventListener("pointerup",lift,options)
  canvas.addEventListener("pointercancel",release,options)
  canvas.addEventListener("lostpointercapture",release,options)
  canvas.addEventListener("blur",release,options)
  canvas.addEventListener("keydown",key,options)
  canvas.addEventListener("keyup",key,options)
  canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();lost=true;sync()},options)
  canvas.addEventListener("webglcontextrestored",()=>{
    try { screen=plate(canvas,marks,stride); lost=false; sync() }
    catch { lost=true; label.nodeValue=UNAVAILABLE }
  },options)
  return ()=> {
    controller.abort()
    recolor()
    cancelAnimationFrame(frame)
    io.disconnect()
    ro.disconnect()
    screen.dispose()
  }
}

export function Finale(){
  const canvas = useRef<HTMLCanvasElement>(null)
  const stats = useRef<HTMLParagraphElement>(null)
  useEffect(()=>{
    let live = true, stop:(()=>void)|undefined
    const prepare = new IntersectionObserver(([entry])=>{
      if (!entry?.isIntersecting) return
      prepare.disconnect()
      instantiate().then(({instance})=>{
        if (live) stop=exhibit(canvas.current!,stats.current!,instance.exports as unknown as Liquid)
      }).catch(()=>{
        if (live) stats.current!.textContent=UNAVAILABLE
      })
    },{rootMargin:"240px 0px"})
    prepare.observe(canvas.current!)
    return ()=>{live=false;prepare.disconnect();stop?.()}
  },[])
  return <section id="wasm" className="bs-band">
    <div className="bs-rail"><h2>WebAssembly</h2>
      <p>Blood compiles to WebAssembly, so it can run in a browser.</p>
    </div>
    <div className="bs-body bs-explain">
      <Try act="click to splash it, hold to pull it.">a fluid simulation written in Blood. WebGL2 draws it.</Try>
      <canvas className="liquid" ref={canvas}/>
      <p ref={stats} className="liquid-stats" aria-live="off">{"\u00a0"}</p>
      <NeoBloodCode lines={lines} rows={lines.length}/>
    </div>
  </section>
}
