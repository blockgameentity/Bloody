import {atlas, globe} from "./Atlas"
import {drawKawaiiCosmos, field, galaxy, Scene, system, type Star} from "./Planets"
import {flight, mimas, poses, stops, type Pose} from "./Sky"
import {seed, unit} from "./Halftone"
import {isDanceActive, isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"

function smooth(t:number) { t=unit(t); return t*t*(3-2*t) }

type Universe = {
  memory:WebAssembly.Memory
  blood_alloc:(bytes:number,alignment:number)=>number
  expose:(cells:number,n:number,grain:number,g:number,grid:number,m:number,scene:number,k:number,light:number,l:number,cx:number,cy:number,reach:number)=>void
}

function kernel() {
  const bytes=Uint8Array.from(atob(import.meta.env.UNIVERSE!),c=>c.charCodeAt(0))
  const wasm=new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports as Universe
  const n=360*256, m=257*257, capacity=9*12288
  const at=wasm.blood_alloc((n*6+m+capacity)*4,16)
  const buffer=wasm.memory.buffer
  const cells=new Float32Array(buffer,at,2*n)
  const grain=new Float32Array(buffer,at+2*n*4,2*n)
  const grid=new Float32Array(buffer,at+4*n*4,m)
  const scene=new Scene(new Float32Array(buffer,at+(4*n+m)*4,capacity))
  const random=seed(314159)
  for(let i=0;i<m;i++) {
    grid[i]=i%257===256 ? grid[i-256]! : i>=257*256 ? grid[i%257]! : random()-.5
  }
  for(let i=0;i<n;i++) {
    const row=Math.floor(i/360)
    const x=(i%360+.5*(row&1)-180)*1.5/242, y=(row-128)*1.5/151
    const edge=smooth((1-x**4-y**4)*1.27)
    grain[i]=edge
    grain[i+n]=(random()-.5)*.28
  }
  const light=at+(4*n+m+capacity)*4
  function expose(x=0,y=0,reach=0) {
    if(scene.length>capacity) throw new RangeError("universe: too many primitives")
    wasm.expose(at,2*n,grain.byteOffset,2*n,grid.byteOffset,m,scene.data.byteOffset,scene.length,
      light,2*n,(x+70)/1.5,(y+70)/1.5,reach)
    scene.length=0
  }
  return {cells,scene,expose}
}

const shader=`
@group(0) @binding(0) var<storage,read> cells:array<vec2f>;
struct Vertex { @builtin(position) pos:vec4f, @location(0) xy:vec2f }
@vertex fn vs(@builtin(vertex_index) i:u32)->Vertex {
  let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
  return Vertex(vec4f(uv*vec2f(2,-2)+vec2f(-1,1),0,1),uv*vec2f(360,256));
}
fn rowAt(p:vec2f,y:f32)->vec2f {
  let i=p.x-f32(u32(y)&1u)*.5;
  let start=u32(y)*360u+u32(i);
  return mix(cells[start],cells[start+1u],fract(i));
}
@fragment fn fs(v:Vertex)->@location(0) vec4f {
  let aa=fwidth(v.xy);
  if(any(v.xy<vec2f(1)) || any(v.xy>=vec2f(358,255))) { return vec4f(0); }
  let row=floor(v.xy.y+.5);
  let p=v.xy-vec2f(f32(u32(row)&1u)*.5,0);
  let at=floor(p+.5);
  let d=abs(p-at);
  let ink=cells[u32(row)*360u+u32(at.x)].x;
  let coverage=clamp((vec2f(.5*abs(ink))-d)/aa+.5,vec2f(0),min(vec2f(1),vec2f(abs(ink))/aa));
  let y=floor(p.y);
  let light=mix(rowAt(v.xy,y),rowAt(v.xy,y+1),fract(p.y));
  let red=smoothstep(.39,.62,-light.x);
  let dotInk=mix(coverage.x*coverage.y,1.,smoothstep(.96,1.,ink));
  let white=max(select(dotInk,0.,ink<0),clamp(light.y,0.,1.));
  return vec4f(1.,49./255.,71./255.,1.)*red*(1.-white)+vec4f(mix(vec3f(.94,.935,.915),vec3f(1),white),1)*white;
}`

async function webgpu(device:GPUDevice,canvas:HTMLCanvasElement,cells:Float32Array<ArrayBuffer>) {
  const context=canvas.getContext("webgpu") as GPUCanvasContext
  const format=navigator.gpu.getPreferredCanvasFormat()
  const module=device.createShaderModule({code:shader})
  const pipeline=await device.createRenderPipelineAsync({
    layout:"auto",vertex:{module,entryPoint:"vs"},
    fragment:{module,entryPoint:"fs",targets:[{format}]},
  })
  const STORAGE=0x80, COPY_DST=0x08
  const buffer=device.createBuffer({size:cells.byteLength,usage:STORAGE|COPY_DST})
  const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]})
  context.configure({device,format,alphaMode:"premultiplied"})
  return ()=>{
    device.queue.writeBuffer(buffer,0,cells)
    const cmd=device.createCommandEncoder()
    const pass=cmd.beginRenderPass({colorAttachments:[{
      view:context.getCurrentTexture().createView(),loadOp:"clear",storeOp:"store",
    }]})
    pass.setPipeline(pipeline); pass.setBindGroup(0,group); pass.draw(3); pass.end()
    device.queue.submit([cmd.finish()])
  }
}

function fallback(canvas:HTMLCanvasElement,cells:Float32Array<ArrayBuffer>) {
  const gl=canvas.getContext("webgl2",{antialias:false})
  if(!gl) {
    const ctx=canvas.getContext("2d")!
    return ()=>{
      ctx.setTransform(canvas.width/360,0,0,canvas.height/256,0,0)
      ctx.clearRect(0,0,360,256)
      cells.forEach((value,j)=>{
        if(j%2) return
        const i=j/2,n=value<0?value:Math.max(value,Math.min(1,cells[j+1]!))
        if(!n) return
        const row=Math.floor(i/360), size=Math.abs(n)
        ctx.fillStyle=n<0?"#ff3147":"#edece7"
        ctx.fillRect(i%360+(row&1)*.5-size/2,row-size/2,size,size)
      })
    }
  }
  const program=gl.createProgram()!
  function attach(type:number,code:string) {
    const s=gl!.createShader(type)!
    gl!.shaderSource(s,"#version 300 es\n"+code); gl!.compileShader(s)
    gl!.attachShader(program,s); gl!.deleteShader(s)
  }
  attach(gl.VERTEX_SHADER,`out vec2 xy;
    void main(){
      vec2 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      xy=uv*vec2(360,256);
      gl_Position=vec4(uv*vec2(2,-2)+vec2(-1,1),0,1);
    }`)
  attach(gl.FRAGMENT_SHADER,`precision highp float;
    uniform highp sampler2D cells;
    in vec2 xy;
    out vec4 color;
    vec2 rowAt(float y){
      float i=xy.x-mod(y,2.)*.5;
      ivec2 start=ivec2(i,y);
      return mix(texelFetch(cells,start,0).rg,texelFetch(cells,start+ivec2(1,0),0).rg,fract(i));
    }
    void main(){
      vec2 aa=fwidth(xy);
      if(any(lessThan(xy,vec2(1))) || any(greaterThanEqual(xy,vec2(358,255)))) { color=vec4(0);return; }
      float row=floor(xy.y+.5);
      vec2 p=xy-vec2(mod(row,2.)*.5,0);
      vec2 at=floor(p+.5);
      float ink=texelFetch(cells,ivec2(at),0).r;
      vec2 coverage=clamp((.5*abs(ink)-abs(p-at))/aa+.5,vec2(0),min(vec2(1),abs(ink)/aa));
      float y=floor(p.y);
      vec2 light=mix(rowAt(y),rowAt(y+1.),fract(p.y));
      float red=smoothstep(.39,.62,-light.x);
      float dotInk=mix(coverage.x*coverage.y,1.,smoothstep(.96,1.,ink));
      float white=max(ink<0.?0.:dotInk,clamp(light.y,0.,1.));
      color=vec4(1.,49./255.,71./255.,1.)*red*(1.-white)+vec4(mix(vec3(.94,.935,.915),vec3(1),white),1)*white;
    }`)
  gl.linkProgram(program); gl.useProgram(program)
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RG32F,360,256)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST)
  return ()=>{
    gl.viewport(0,0,canvas.width,canvas.height)
    gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,360,256,gl.RG,gl.FLOAT,cells)
    gl.drawArrays(gl.TRIANGLES,0,3)
  }
}

function screen(host:HTMLElement,cells:Float32Array<ArrayBuffer>,onResize?:()=>void) {
  const first=document.createElement("canvas")
  host.prepend(first)
  let canvas=first, draw=fallback(first,cells), alive=true
  let hidden=false, xform=""
  let gpu:GPUDevice|undefined
  function applyStyle(el:HTMLCanvasElement) {
    el.style.visibility = hidden ? "hidden" : ""
    el.style.transform = xform
  }
  function resize() {
    const w=Math.round(host.getBoundingClientRect().width*1.35*Math.min(3,devicePixelRatio))
    if(!w) return
    if(canvas.width!==w) {
      canvas.width=w; canvas.height=Math.round(w*256/360)
      if(!hidden) draw()
    }
    if(hidden) onResize?.()
  }
  const sizes=new ResizeObserver(resize)
  sizes.observe(host)
  window.addEventListener("resize",resize)
  function restore() { if(canvas===first) { draw=fallback(first,cells); if(!hidden) draw() } }
  first.addEventListener("webglcontextlost",e=>e.preventDefault())
  first.addEventListener("webglcontextrestored",restore)
  async function upgrade() {
    const adapter=await navigator.gpu?.requestAdapter()
    if(!adapter || !alive) return
    const device=await adapter.requestDevice()
    if(!alive) { device.destroy(); return }
    gpu=device
    const next=document.createElement("canvas")
    const render=await webgpu(device,next,cells)
    if(!alive) return
    next.width=canvas.width; next.height=canvas.height
    applyStyle(next)
    if(!hidden) render()
    canvas.replaceWith(next)
    canvas=next; draw=render
    device.lost.then(()=>{
      if(!alive) return
      first.width=canvas.width; first.height=canvas.height
      applyStyle(first)
      const lost=canvas
      canvas=first
      restore()
      lost.replaceWith(first)
    })
  }
  resize()
  void upgrade().catch(()=>gpu?.destroy())
  return {
    draw:()=>{ if(!hidden) draw() },
    setVisible(v:boolean) {
      hidden = !v
      applyStyle(canvas)
    },
    setTransform(t:string) {
      if (t === xform) return
      xform = t
      canvas.style.transform = t
    },
    stop() { alive=false; window.removeEventListener("resize",resize); sizes.disconnect(); gpu?.destroy(); canvas.remove() },
  }
}

export function cosmos(host:HTMLElement,initial:number) {
  function kawaiiSize() {
    const dpr = Math.min(2.5, Math.max(1.5, devicePixelRatio || 1))
    const cw = Math.max(1, Math.round(host.getBoundingClientRect().width * 1.35 * dpr))
    return [cw, Math.max(1, Math.round(cw * 384 / 540))] as const
  }
  const {cells,scene,expose}=kernel(), paper=screen(host,cells,() => {
    if (!kawaiiOn || frame) return
    const [cw, ch] = kawaiiSize()
    if (!kCanvas || kCanvas.width !== cw || kCanvas.height !== ch) ask()
  })
  const views:(HTMLElement|null)[]=[]
  const reduced=matchMedia("(prefers-reduced-motion: reduce)")
  let count=3,rings=1,stars:Star[]=[],selected=2,mapStep=0,mapIdx=0,map=atlas(0,0)
  let camera={x:stops[initial]!,v:0}, frame=0, dirty=false, alive=true
  let onscreen=true, wasDancing=false
  let kCanvas:HTMLCanvasElement|null=null
  let kCtx:CanvasRenderingContext2D|null=null
  let kawaiiOn=isKawaii()
  paper.setVisible(!kawaiiOn)

  function ensureKawaiiCanvas() {
    if (kCanvas) return kCanvas
    const el = document.createElement("canvas")
    el.className = "sky-kawaii"
    el.setAttribute("aria-hidden", "true")
    const first = host.firstChild
    if (first?.nextSibling) host.insertBefore(el, first.nextSibling)
    else host.appendChild(el)
    kCanvas = el
    kCtx = el.getContext("2d")
    return el
  }

  function needsLoop() {
    if (!alive || !onscreen || document.hidden || reduced.matches) return false
    return !!at || isDanceActive() || kawaiiOn
  }

  function wake() {
    if (!frame && needsLoop()) frame = requestAnimationFrame(tick)
    else if (alive && onscreen && !frame) ask()
  }

  function snapIfReduced() {
    if (!reduced.matches) return
    if (at || camera.x !== goal || camera.v) {
      camera = {x: goal, v: 0}
      at = undefined
      dirty = true
    }
  }
  const observer=new IntersectionObserver(entries=>{
    onscreen=entries.at(-1)!.isIntersecting
    cancelAnimationFrame(frame); frame=0
    if(!onscreen) return
    snapIfReduced()
    if(needsLoop()) frame=requestAnimationFrame(tick)
    else if(dirty || wasDancing) draw(performance.now())
  })
  observer.observe(host)
  const onVis = () => {
    if (document.hidden) { cancelAnimationFrame(frame); frame=0 }
    else { snapIfReduced(); wake() }
  }
  const onMotion = () => {
    if (reduced.matches) {
      cancelAnimationFrame(frame); frame=0
      snapIfReduced()
      if (onscreen) draw(performance.now())
      else dirty = true
    } else wake()
  }
  document.addEventListener("visibilitychange", onVis)
  reduced.addEventListener("change", onMotion)
  const offDance = subscribeDance(wake)
  const offKawaii = subscribeKawaii(on => {
    kawaiiOn = on
    paper.setVisible(!on)
    if (kCanvas) kCanvas.style.display = on ? "" : "none"
    if (on) paper.setTransform("")
    dirty = true
    if (onscreen) draw(performance.now())
    wake()
  })

  let goal=camera.x
  let at:((now:number)=>typeof camera)|undefined
  function draw(now = performance.now()) {
    dirty=false
    if(!alive || !stars.length) return
    const d = reduced.matches ? REST_DANCE : sampleDance(now)
    wasDancing = d.active
    const activeMap = d.active && !kawaiiOn
      ? atlas(mapStep + d.sway * (0.025 + 0.1 * d.gain), mapIdx)
      : d.active && kawaiiOn
        ? atlas(mapStep + d.sway * (0.03 + 0.12 * d.gain), mapIdx)
        : map
    const pins=[mimas,stars[selected]!,activeMap.anchor]
    const rawView=poses(camera.x,pins)
    const view:[Pose,Pose,Pose,Pose] = d.active ? [
      {...rawView[0]}, {...rawView[1]}, {...rawView[2]}, {...rawView[3]},
    ] : rawView

    let rotDeg = 0, sqX = 1, sqY = 1
    let nearest = 0
    if (d.active) {
      const g = d.gain
      nearest = stops.reduce((best,z,i)=>Math.abs(camera.x-z)<Math.abs(camera.x-stops[best]!)?i:best,0)
      const [moon, planet, disk, chart] = view
      // Per-body additive dance offsets (smoothly zero when amount returns to 0).
      moon.x += d.sway * (3 + 12 * g) * Math.min(1.2, moon.scale)
      moon.y -= d.bounce * (4 + 16 * g) * Math.min(1.2, moon.scale)
      planet.x += d.sway * (4 + 15 * g) * Math.min(1.2, planet.scale)
      planet.y -= d.bounce * (4.5 + 18 * g) * Math.min(1.2, planet.scale)
      disk.y -= d.bounce * (3 + 11 * g) * Math.min(1.2, disk.scale)
      chart.y -= d.bounce * (3 + 12 * g) * Math.min(1.2, chart.scale)
      if (!kawaiiOn) {
        if (nearest === 0) {
          rotDeg = d.sway * (2.4 + 9.5 * g) + d.kick * d.parity * (1.2 + 3.8 * g)
          sqX = 1 + d.kick * (0.02 + 0.065 * g)
          sqY = 1 - d.kick * (0.015 + 0.048 * g)
        } else if (nearest === 1) {
          rotDeg = d.snare * d.parity * (4.5 + 13 * g) + d.sway * (2 + 5.5 * g)
          sqX = 1 + d.kick * (0.025 + 0.075 * g)
          sqY = 1 - d.kick * (0.018 + 0.055 * g)
        } else if (nearest === 2) {
          rotDeg = d.sway * (2.5 + 10 * g)
          sqX = sqY = 1 + d.kick * (0.025 + 0.08 * g)
        } else {
          rotDeg = d.sway * (2 + 8.5 * g) + d.snare * d.parity * 2.5 * g
          sqX = sqY = 1 + d.kick * (0.02 + 0.065 * g)
        }
      } else if (nearest === 0) {
        rotDeg = (d.sway * (0.05 + 0.15 * g) + d.kick * d.parity * (0.02 + 0.07 * g)) * (180 / Math.PI)
        sqX = 1 + d.kick * (0.025 + 0.085 * g)
        sqY = 1 - d.kick * (0.02 + 0.06 * g)
      }
    }

    const [moon,planet,disk,chart]=view
    views.forEach((el,i)=>{
      if(!el) return
      const p=view[i]!
      const opacity=smooth(1-Math.abs(camera.x-stops[i]!)/.46)*smooth(1-Math.abs(camera.v)/8)
      el.style.opacity=String(opacity)
      el.style.visibility=opacity?"visible":"hidden"
      if(opacity) {
        const extra = d.active && ((!kawaiiOn && i === nearest) || (kawaiiOn && i === 0))
          ? ` rotate(${rotDeg.toFixed(2)}deg) scale(${sqX.toFixed(4)},${sqY.toFixed(4)})`
          : ""
        el.style.transform=`translate(${p.x/4}%,${p.y/2.44}%) scale(${p.scale})${extra} translate(-50%,-50%)`
      }
    })

    const visible=activeMap.beacon.z>0 || chart.scale>=2
    if (kawaiiOn) {
      const el = ensureKawaiiCanvas()
      el.style.display = ""
      const [cw, ch] = kawaiiSize()
      if (el.width !== cw || el.height !== ch) { el.width = cw; el.height = ch }
      if (kCtx) {
        kCtx.setTransform(cw / 540, 0, 0, ch / 384, (cw / 540) * 70, (ch / 384) * 70)
        kCtx.clearRect(-70, -70, 540, 384)
        drawKawaiiCosmos(kCtx, view, activeMap, stars, selected, count, rings, visible, d, reduced.matches ? 1.2 : now * 0.001)
      }
      return
    }

    paper.setTransform(
      d.active && (Math.abs(rotDeg) > 0.02 || Math.abs(sqX - 1) > 0.001)
        ? `rotate(${rotDeg.toFixed(2)}deg) scale(${sqX.toFixed(4)},${sqY.toFixed(4)})`
        : "",
    )
    if(chart.scale<48) globe(scene,chart,activeMap,disk.scale)
    field(scene,view)
    if(visible) {
      galaxy(scene,disk,stars,selected,d)
      system(scene,planet,moon,count,rings,d)
      scene.star(planet.x,planet.y,stars[selected]!.size*Math.min(1,disk.scale**.68),
        1/(1+(planet.scale*11)**4)*unit(disk.scale*4))
    }
    const reach=Math.min(.7,Math.abs(camera.v)*.011)
    if(reach>.006) {
      const k=stops.reduce((best,z,i)=>Math.abs(camera.x-z)<Math.abs(camera.x-stops[best]!)?i:best,0)
      const a=rawView[k]!, b=poses(camera.x+Math.sign(camera.v)*.01,pins)[k]!, ratio=b.scale/a.scale
      expose((b.x-ratio*a.x)/(1-ratio),(b.y-ratio*a.y)/(1-ratio),reach)
    } else expose()
    paper.draw()
  }
  function tick(now:number) {
    frame=0
    if(!alive || !onscreen || document.hidden) return
    if(at) {
      camera=at(now)
      if(camera.x===goal && !camera.v) at=undefined
    }
    draw(now)
    if(needsLoop()) frame=requestAnimationFrame(tick)
  }
  function inView() {
    if(!onscreen) {
      const {top,bottom}=host.getBoundingClientRect()
      onscreen=top<innerHeight && bottom>0
    }
    return onscreen
  }
  function ask() {
    if(!frame && (!dirty || !onscreen) && inView()) queueMicrotask(()=>draw(performance.now()))
    dirty=true
  }
  return {
    view(level:number,el:HTMLElement|null) { views[level]=el; ask() },
    orbit(n:number,band:number) { count=n; rings=band; ask() },
    columns(points:Star[],index:number) { stars=points; selected=index; ask() },
    turn(step:number,index:number) { mapStep=step; mapIdx=index; map=atlas(step,index); ask() },
    travel(level:number) {
      cancelAnimationFrame(frame); frame=0
      goal=stops[level]!
      const start=performance.now()
      if(at) camera=at(start)
      if(camera.x===goal && !camera.v) { at=undefined; wake(); return }
      if(reduced.matches) { camera={x:goal,v:0}; at=undefined; if(inView()) draw(start); else dirty=true; return }
      const path=flight(camera.x,camera.v,goal)
      let elapsed=0, last=start
      at=now=>{
        elapsed+=Math.min(32,Math.max(0,now-last))*.001
        last=Math.max(last,now)
        return path.sample(reduced.matches ? path.duration : elapsed)
      }
      if(!inView()) return
      if(reduced.matches) tick(start)
      else frame=requestAnimationFrame(tick)
    },
    stop() {
      alive=false; observer.disconnect()
      document.removeEventListener("visibilitychange", onVis)
      reduced.removeEventListener("change", onMotion)
      offDance(); offKawaii()
      cancelAnimationFrame(frame); paper.stop(); kCanvas?.remove()
    },
  }
}
export type Cosmos=ReturnType<typeof cosmos>
