import {memo, useEffect, useLayoutEffect, useMemo, useRef, useState} from "react"
import {cellsHtml, inkCells} from "../highlight"
import {Try} from "./Try"
import {BloodStamp} from "./bloodUi"
import {Tabs} from "./FeatureSections"
import {reducedMotion} from "./inkSim"
import {CodeRow, NeoBloodCode, Source, Syntax} from "./NeoBloodCode"
import {usePosition} from "./Travel"
import {disc, KAWAII, kawaiiHeart, kawaiiSparkle, noise, paper, plate, screen, seed, sq, tau, unit, type Ink} from "./Halftone"
import {isDanceActive, isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii, type DanceFrame} from "./Dance"
import {cubicCurve, drawComet, failStar, InkBatch, sampleCurve, smooth01, winStar} from "./Comet"
import examples from "./examples.json"
import "./Borrowing.css"

export const Code = memo(function Code({source, mark}: {source:string, mark?:string}) {
  const lines = source.split("\n").map((code,i)=>({code,id:`code-${i}`,mark:mark && code.includes(mark) ? mark : undefined}))
  return <NeoBloodCode rows={lines.length} lines={lines}/>
})
export const Rust = memo(function Rust({source, mark}: {source:string, mark?:string}) {
  return <pre className="rust-example">{source.split("\n").map((line,i)=>{
    const cells=inkCells(line,"rust").map((cell,j)=>/^'a\b/.test(line.slice(j)) || /^'a\b/.test(line.slice(j-1)) ? {...cell,cls:"rust-life"} : cell)
    const at=mark ? line.indexOf(mark) : -1
    const end=at>=0 ? at+mark!.length : -1
    const ink=(a:number,b?:number)=><span dangerouslySetInnerHTML={{__html:cellsHtml(cells.slice(a,b))}}/>
    const seg=(a:number,b=line.length)=>{
      if (at<0 || end<=a || at>=b) return ink(a,b)
      const lo=Math.max(a,at), hi=Math.min(b,end)
      return <>{lo>a && ink(a,lo)}<mark>{line.slice(lo,hi)}</mark>{hi<b && ink(hi,b)}</>
    }
    const tail=line.indexOf("-> &'a")
    if (tail>=0) return <span key={i}>{seg(0,tail)}<span className="loan-tail">{seg(tail)}</span>{"\n"}</span>
    return <span key={i}>{seg(0)}{"\n"}</span>
  })}</pre>
})

const [signature, test, close] = examples.loan.split("\n")
const first = test!.indexOf("{ x }"), second = test!.indexOf("{ y }")
const distance = second - first

// Both returns share a single highlight. It narrows to an underline as it
// travels beneath "else", in time with the two strings passing each other.
function LoanCode({position}: {position:number}) {
  // Ease into the stroke so the highlight stays put during a light press.
  const p = smooth01(position)
  const crossing = smooth01(8*p*(1-p))
  return <Source>
    <CodeRow><Syntax code={signature!}/></CodeRow>
    <CodeRow>
      <Syntax code={test!.slice(0,first)}/>
      <span className="loan-returns">
        <span className="source-ink" style={{transform:`translate3d(${p*distance}ch,${crossing*.56}em,0) scaleY(${1-.88*crossing})`}}/>
        <span data-lit={p<.08||undefined}>{test!.slice(first,first+5)}</span>
        <Syntax code={test!.slice(first+5,second)}/>
        <span data-lit={p>.92||undefined}>{test!.slice(second)}</span>
      </span>
    </CodeRow>
    <CodeRow><Syntax code={close!}/></CodeRow>
  </Source>
}

// Light the bytes from the upper left. Keep each grain's displacement so a
// reversal puts the very same grain back on the surface.
const KAWAII_ORBS = [
  ["#ffe4ee", "#ff93ae", "#d85582"],
  ["#fff0e2", "#ffc9a8", "#e28c64"],
  ["#fff8dc", "#ffe6a3", "#dfa946"],
  ["#e2fcf1", "#9ff0d0", "#4bb892"],
  ["#e4f5ff", "#a8e0ff", "#5c9ed6"],
  ["#f3ecff", "#cdb8ff", "#886cc9"],
  ["#ffeaf2", "#ffb8ce", "#d46c92"],
  ["#fff4e0", "#ffd9a8", "#d69454"],
] as const

function kawaiiByte(index:number, r:number) {
  const size = Math.ceil(r + 4), c = plate(size * 2, size * 2)
  const rand = seed(2731 + index * 751)
  const [hi, mid, lo] = KAWAII_ORBS[index % KAWAII_ORBS.length]!
  c.translate(size, size)
  const g = c.createRadialGradient(-r * 0.3, -r * 0.34, r * 0.08, 0, 0, r)
  g.addColorStop(0, hi); g.addColorStop(0.58, mid); g.addColorStop(1, lo)
  c.fillStyle = g; disc(c, 0, 0, r)
  // Glossy curved cream catchlight
  c.strokeStyle = "rgba(255,255,255,0.78)"; c.lineWidth = Math.max(2, r * 0.14); c.lineCap = "round"
  c.beginPath(); c.arc(0, 0, r * 0.78, Math.PI * 1.12, Math.PI * 1.48); c.stroke()
  // Soft rosy cheeks flanking the letter (center kept bright & clean for contrast)
  c.fillStyle = "rgba(255,94,144,0.34)"
  for (const s of [-1, 1]) {
    c.beginPath(); c.ellipse(s * r * 0.48, r * 0.3, r * 0.18, r * 0.1, 0, 0, tau); c.fill()
  }
  c.strokeStyle = KAWAII.cocoa; c.lineWidth = Math.max(1.8, r * 0.1)
  c.beginPath(); c.arc(0, 0, r, 0, tau); c.stroke()
  const motes = Array.from({length: 22}, (_, i) => ({
    ax: (rand() - 0.5) * r * 1.4, ay: (rand() - 0.5) * r * 1.4,
    sz: 2 + rand() * 3.2, drift: 0.4 + rand() * 1.3, tilt: (rand() - 0.5) * 2, heart: i % 4 === 0,
  }))
  return (ink:Ink, x:number, y:number, gone:number, rot = 0, sc = 1) => {
    if (!gone) {
      ink.save(); ink.translate(x, y)
      if (rot) ink.rotate(rot)
      if (sc !== 1) ink.scale(sc, sc)
      ink.drawImage(c.canvas, -size, -size, size * 2, size * 2)
      ink.restore()
      return
    }
    for (const m of motes) {
      const a = 1 - gone * 0.85
      if (a <= 0.04) continue
      const dx = m.ax - r * (0.95 * gone + gone * m.drift * 1.1)
      const dy = m.ay + r * gone * m.drift * (m.tilt - 0.3)
      ink.save(); ink.globalAlpha *= a
      if (m.heart) kawaiiHeart(ink, x + dx, y + dy, m.sz * (1 - 0.4 * gone), mid)
      else { ink.fillStyle = mid; disc(ink, x + dx, y + dy, m.sz * 0.7 * (1 - 0.4 * gone)) }
      ink.restore()
    }
  }
}

function byte(index:number, r:number) {
  const size = Math.ceil(r+2), c = plate(size*2,size*2)
  const rand = seed(2731+index*751)
  const dots: number[] = []
  const step = r<22 ? 1.3 : 1.65
  c.translate(size,size)
  screen(c,r+1,r+1,(x,y)=>{
    const u=x/r, v=y/r, d=sq(u)+sq(v)
    if (d>1) return 0
    const z=Math.sqrt(1-d), sun=unit(-.55*u-.8*v+.18*z)
    const grain=.52*noise(index*41+x/6,y/6)+.48*rand()
    const ridge=noise(index*73+u*3,v*4+1.5*z)
    const face=.12+(.65+ridge*.5)*sun+.55*Math.exp(-z*5)
    const shine=face*(.46+1.18*grain)*(.38+.62*smooth01(d*2.7))
    const side=step*Math.min(1.05,shine)
    if (side>.065) dots.push(x,y,side,rand()**2,(rand()-.5)*2)
    return shine
  },step)
  return (ink:Ink, x:number, y:number, gone:number, rot = 0, sc = 1)=>{
    if (!gone) {
      if (rot || sc !== 1) {
        ink.save(); ink.translate(x, y); if (rot) ink.rotate(rot); if (sc !== 1) ink.scale(sc, sc)
        ink.drawImage(c.canvas, -size, -size, size * 2, size * 2); ink.restore()
      } else ink.drawImage(c.canvas,x-size,y-size,size*2,size*2)
      return
    }
    ink.fillStyle=paper
    for (let i=0; i<dots.length; i+=5) {
      const drift=gone*dots[i+3]!, side=dots[i+2]!*(1-.6*gone)
      const dx=dots[i]!-r*(1.08*gone+drift*1.65), dy=dots[i+1]!+r*drift*(dots[i+4]!-.37)
      ink.fillRect(x+dx-side/2,y+dy-side/2,side,side)
    }
  }
}

function engrave(w:number,h:number,kawaii:boolean) {
  const sky=plate(w,h), rand=seed(7523), batch=new InkBatch()
  const kCols=[KAWAII.gold,KAWAII.pinkSoft,KAWAII.cream,KAWAII.lav,KAWAII.sky] as const
  for(let i=0;i<w*(kawaii?.1:.22);i++) {
    const x=rand()*w*.75, y=rand()*h, d=.6+rand()**4*1.45
    sky.globalAlpha=(.26+.58*rand())*unit(Math.min(x,y,w-x,h-y)/30)
    if (kawaii && i % 5 === 0) kawaiiSparkle(sky,x,y,d*2.4,kCols[i%kCols.length]!)
    else { sky.fillStyle=kawaii?kCols[i%kCols.length]!:paper; if (kawaii) disc(sky,x,y,d*.9); else sky.fillRect(x,y,d,d) }
  }
  sky.globalAlpha=1
  const pitch=w*.091, radius=pitch*.435
  const bytes=Array.from({length:8},(_,i)=>kawaii?kawaiiByte(i,radius):byte(i,radius))
  const hopAt=(d:Readonly<DanceFrame>, i:number, phaseOff:number, damp:number)=>{
    if (!d.active || damp <= 0.001) return {dy:0, rot:0, sc:1}
    const g=d.gain*damp
    const s=Math.sin(d.beatPos*Math.PI-i*.72+phaseOff)
    const hop=Math.max(0,s)
    return {
      dy:-(hop*hop)*(3.5+Math.min(18,h*.11)*g)-d.kick*(1.5+5*g)*hop,
      rot:s*(.04+.16*g),
      sc:1+d.kick*(.04+.13*g)*(.35+.65*hop),
    }
  }
  return (c:Ink, p:number, q:number, d:Readonly<DanceFrame>=REST_DANCE, spans?:(HTMLSpanElement|null)[]) => {
    const mid=h/2, y=h*row(p)
    c.clearRect(0,0,w,h)
    c.drawImage(sky.canvas,0,0,w,h)
    c.globalAlpha=behind(p)
    for(let i=0;i<3;i++) {
      const m=hopAt(d,i,1.6,.65)
      bytes[i+5]!(c,w*.138+i*pitch,h-y+m.dy,0,m.rot,m.sc)
      const sp=spans?.[i]
      if (sp) sp.style.transform=d.active? `translate3d(0,${m.dy.toFixed(2)}px,0) rotate(${(m.rot*57.3).toFixed(2)}deg) scale(${m.sc.toFixed(4)})` : ""
    }
    c.globalAlpha=1
    let lastDy=0
    for(let i=0;i<5;i++) {
      const gone=breakup(i,q)
      const m=hopAt(d,i,0,1-gone)
      if (i===4) lastDy=m.dy
      bytes[i]!(c,w*.138+i*pitch,y+m.dy,gone,m.rot,m.sc)
      const sp=spans?.[3+i]
      if (sp) sp.style.transform=d.active? `translate3d(0,${m.dy.toFixed(2)}px,0) rotate(${(m.rot*57.3).toFixed(2)}deg) scale(${m.sc.toFixed(4)})` : ""
    }
    const tip=w*.552, end=w*.728, tipY=y+lastDy
    const dg=d.active?d.gain:0
    const whip1=d.active?Math.sin(d.barPhase*tau)*(7+Math.min(28,h*.17)*dg)+d.snare*d.parity*(5+14*dg):0
    const whip2=d.active?Math.sin(d.barPhase*tau-1.15)*(9+Math.min(32,h*.2)*dg):0
    const curve=cubicCurve([[end,mid],[end-w*.09,mid+whip1],[tip+w*.09,tipY+whip2],[tip,tipY]])
    const scale=(.58+.65*unit(w/850))*(1+d.kick*.2*dg)
    drawComet(batch,curve,{s0:0,s1:curve.len,seed:22,tint:1,scale,tailLen:w*.22,whiteHead:(10+12*d.kick*dg)*(1-q)})
    batch.flush(c,kawaii)
    if (kawaii) {
      const sm={x:0,y:0,tx:1,ty:0}
      for (let k=0;k<3;k++) {
        const u=d.active?((.2+k*.28+d.barPhase*.5)%1):(.25+k*.25)
        sampleCurve(curve,curve.len*u,sm)
        const sz=(3.2+d.kick*2.8*dg)*(k===1?1.15:.85)
        if (k===1) kawaiiHeart(c,sm.x,sm.y-5,sz,KAWAII.pinkSoft,KAWAII.cocoa,.15)
        else kawaiiSparkle(c,sm.x,sm.y+4,sz*1.3,KAWAII.gold)
      }
    }
    const r=scale*(20+4*q)*(1+d.kick*(.15+.38*dg))
    const spin=d.active?d.sway*(.15+.55*dg):0
    c.save(); c.translate(tip,tipY); if (spin) c.rotate(spin)
    c.globalAlpha=1-q
    c.drawImage(winStar(kawaii),-r,-r,r*2,r*2)
    c.globalAlpha=q
    c.drawImage(failStar(kawaii),-r,-r,r*2,r*2)
    c.restore()
    c.globalAlpha=1
  }
}

// Exchange texts while the spring is moving fastest, before it turns on a rapid second click.
const before = (q:number) => smooth01(1.5-5*q)
const after = (q:number) => smooth01(4*q-1.2)
const argumentInk = (p:number) => smooth01(Math.abs(1-2*p)*3)
const row = (p:number) => .275+.45*p
// The three-byte string slips out of sight behind the five-byte one.
const behind = (p:number) => .73*smooth01((Math.abs(1-2*p)-.13)*1.95)
// Break the owner into dust starting at the byte nearest the view.
const breakup = (i:number,q:number) => smooth01(q*1.35-.286*(4-i))

function Loan({p,q,visible}: {p:number, q:number, visible:boolean}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const spans = useRef<(HTMLSpanElement|null)[]>([])
  const pq = useRef({p, q})
  pq.current = {p, q}
  const danced = useRef(false)
  const [kawaii, setKawaii] = useState(isKawaii)
  const [[w,h],size] = useState<[number,number]>([0,0])
  const paint=useMemo(()=>visible && w>0 && h>0 ? engrave(w,h,kawaii) : null,[visible,w,h,kawaii])
  useEffect(()=>subscribeKawaii(setKawaii),[])
  useLayoutEffect(()=>{
    const observer = new ResizeObserver(([entry])=>{
      const rect = entry!.contentRect
      size([Math.round(rect.width),Math.round(rect.height)])
    })
    observer.observe(canvas.current!)
    return ()=>observer.disconnect()
  },[])
  useLayoutEffect(()=>{
    if (!paint) return
    const d = reducedMotion() ? REST_DANCE : sampleDance()
    danced.current = d.active
    const c=canvas.current?.getContext("2d")
    if (!c) return
    c.setTransform(2,0,0,2,0,0)
    paint(c,p,q,d,spans.current)
  },[paint,p,q])
  useEffect(()=>{
    if (!paint || !visible) return
    let raf = 0
    const draw = (d: Readonly<DanceFrame>) => {
      danced.current = d.active
      const c = canvas.current?.getContext("2d")
      if (c) { c.setTransform(2,0,0,2,0,0); paint(c,pq.current.p,pq.current.q,d,spans.current) }
    }
    const tick = (now: number) => {
      raf = 0
      if (document.hidden) return
      if (reducedMotion()) { if (danced.current) draw(REST_DANCE); return }
      const d = sampleDance(now)
      draw(d)
      if (d.active) raf = requestAnimationFrame(tick)
    }
    const wake = () => {
      if (document.hidden) return
      if (reducedMotion() || !isDanceActive()) {
        cancelAnimationFrame(raf); raf = 0
        if (danced.current) draw(REST_DANCE)
        return
      }
      if (!raf) raf = requestAnimationFrame(tick)
    }
    const off = subscribeDance(wake)
    const onVis = () => { if (document.hidden) { cancelAnimationFrame(raf); raf = 0 } else wake() }
    document.addEventListener("visibilitychange", onVis)
    wake()
    return () => { off(); document.removeEventListener("visibilitychange", onVis); cancelAnimationFrame(raf) }
  },[paint,visible])
  return <span className="loan-art" aria-hidden="true">
    <canvas ref={canvas} width={2*w} height={2*h}/>
    {["x","y"].map((label,i)=><span key={label} className="loan-slot" style={{top:`${100*row(i)}%`}}>{label}</span>)}
    {["sun","orbit"].map((word,i)=>
      <span key={word} className="loan-string" style={{top:`${100*row(i?p:1-p)}%`,opacity:i?1:behind(p)}}>
        {Array.from(word,(letter,j)=><span key={j} ref={el=>{spans.current[i*3+j]=el}} style={{opacity:i?1-breakup(j,q):1,display:"inline-block"}}>{letter}</span>)}
      </span>)}
    <span className="loan-info" style={{opacity:before(q)}}>
      <span>view of <b style={{opacity:argumentInk(p)}}>{p<.5?"x":"y"}</b></span>
      <small>5 bytes<br/>no copy</small>
    </span>
    <span className="loan-info" style={{opacity:after(q)}}>
      <span>best</span><small>would dangle</small>
    </span>
  </span>
}

const choices:[string,string][] = [["borrow","borrow"],["move","move too soon"]]

function Caller({p}: {p:number}) {
  return <div>
    <Source>
      <CodeRow><Syntax code={'let name = "orbit"'}/></CodeRow>
      <CodeRow>
        <Syntax code="let best = longer("/>
        <span style={{opacity:argumentInk(p)}}><Syntax code={p<.5?'name, "sun"':'"sun", name'}/></span>
        <Syntax code=")"/>
      </CodeRow>
      <CodeRow><Syntax code="let _ = move name" mark="let _ = move name"/></CodeRow>
      <CodeRow><Syntax code="assert best.len() == 5"/></CodeRow>
    </Source>
    <p className="loan-error" role="status"><strong>error:</strong> cannot mutate or move `name` while view `best` borrows it</p>
  </div>
}

export function Borrowing() {
  const [mode,select] = useState("borrow")
  const [flip,swap] = useState(false)
  const [held,hold] = useState(false)
  const [visible,show] = useState(false)
  const root=useRef<HTMLElement>(null), map=useRef<HTMLButtonElement>(null)
  useLayoutEffect(()=>{
    const observer=new IntersectionObserver(([entry])=>show(entry!.isIntersecting))
    observer.observe(root.current!)
    return ()=>observer.disconnect()
  },[])
  const press = held && !reducedMotion() ? .055 : 0
  const p = usePosition(flip ? 1-press : press,!visible,.31)
  const late = mode==="move"
  const q = usePosition(Number(late),!visible,.31)
  const letGo = () => hold(false)
  const result = late ? "Moving the longer string would invalidate the view." : `the view borrows ${flip?"y":"x"} without copying its five bytes.`
  return <section id="borrowing" className="bs-band" ref={root}>
    <div className="bs-rail">
      <h2>no lifetime annotations</h2>
      <p>the compiler checks that a borrowed view can’t outlive the value it borrows.</p>
    </div>
    <div className="bs-body bs-explain">
      <div className="bs-charts-head bs-charts-head-only demo-head">
        <Tabs items={choices} value={mode} label="Borrow checking" onChange={select}/>
        <span className="sim-replay loan-swap" aria-hidden="true" onClick={()=>map.current?.click()}>swap ↕</span>
      </div>
      <Try act="swap the inputs.">longer returns a view of the longer string.</Try>
      <button type="button" className="loan-map" ref={map}
        aria-label={`Swap inputs. x is ${flip?"sun":"orbit"}, y is ${flip?"orbit":"sun"}. ${result}`}
        onPointerDown={e=>hold(!e.button)} onPointerUp={letGo} onPointerCancel={letGo} onPointerLeave={letGo}
        onKeyDown={e=>{if (e.key===" ") hold(true)}} onKeyUp={letGo} onBlur={letGo}
        onClick={()=>{letGo();swap(f=>!f)}}>
        <Loan p={p} q={q} visible={visible}/>
      </button>
      <div className="loan-examples">
        <h3><BloodStamp>Blood</BloodStamp></h3>
        <div className="ink-scene loan-compare" aria-hidden={late} inert={late} style={{opacity:before(q),transform:`translateX(${-14*q}px)`}}>
          <LoanCode position={p}/>
          <h3><span>RUST</span></h3>
          <Rust source={examples.rustLoan}/>
        </div>
        <div className="ink-scene loan-caller" aria-hidden={!late} inert={!late} style={{opacity:after(q),transform:`translateX(${14*(1-q)}px)`}}>
          <Caller p={p}/>
        </div>
      </div>
    </div>
  </section>
}
