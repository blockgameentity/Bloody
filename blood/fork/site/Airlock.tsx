import {Try} from "./Try"
import {useTravel} from "./Travel"
import type {Frame} from "./Vacuum"
import {airlockSound} from "./AirlockSound"
import {Chamber} from "./Chamber"
import "./Airlock.css"
import {instantiate} from "./ExhibitWasm"
import {useEffect,useMemo,useRef,useState} from "react"
import {BloodStamp} from "./bloodUi"
import {Tabs} from "./FeatureSections"
import {NeoBloodCode} from "./NeoBloodCode"
import examples from "./examples.json"

type Result={states:number,race:Frame[],safe:Frame[]}
async function check():Promise<Result>{
  const {instance}=await instantiate()
  const wasm=instance.exports as unknown as {
    memory:WebAssembly.Memory,blood_alloc:(n:number,align:number)=>number,
    airlock_check:(ptr:number,len:number,locked:number)=>number
  }
  const p=wasm.blood_alloc(64,16)
  const n=wasm.airlock_check(p,16,0)
  if(!n||n>16)throw Error("missing witness")
  const trace=Array.from(new Uint32Array(wasm.memory.buffer,p,n))
  const states=wasm.airlock_check(p,16,1)
  const decode=(bits:number)=>[0,...trace].map(v=>({
    inner:(v>>bits)&3,outer:(v>>(bits+2))&3,blocked:bits!==0&&!!(v&256)
  }))
  const race=decode(0),safe=decode(4)
  const breach=(s:Frame)=>s.inner===2&&s.outer===2
  if(!states||!breach(race[n]!)||safe.some(breach)||!safe[n]?.blocked)throw Error("inconsistent replay")
  return {states,race,safe}
}

const policies: ["race"|"safe",string][] = [["race","bug"],["safe","fixed"]]
const pending:Frame[] = [{inner:0,outer:0,blocked:false}]
function event(frame:Frame,prev?:Frame) {
  if (!prev) return {verb:"start",door:"",caption:"both doors start closed."}
  const door = frame.blocked ? (frame.inner===2?"outer":"inner") : frame.inner!==prev.inner ? "inner" : "outer"
  const other = door==="inner" ? "outer" : "inner"
  if(frame.blocked) return {verb:"block",door,caption:`the interlock keeps the ${door} door closed.`}
  if(frame[door]===1) return {verb:"ask",door,caption:frame[other]===1
    ? `the controller has cleared both doors to open.`
    : `the ${other} door is closed, so the ${door} door can open.`}
  return {verb:"open",door,caption:frame[other]===2
    ? `both checks ran before either door opened.`
    : `the ${door} door opens. the ${other} door still has clearance.`}
}

const STOP = 28
function Moves({frames,step,go,scrub,drag}:{
  frames:Frame[],step:number,go:(i:number)=>void,scrub:number|null,drag:(n:number|null)=>void
}){
  const track=useRef<HTMLDivElement>(null)
  const mark=useRef<HTMLSpanElement>(null)
  const start=useRef(0)
  useTravel(scrub??step,p=>{mark.current!.style.transform=`scaleX(${p/(frames.length-1||1)})`},scrub!==null,.3)
  const point=(x:number)=>{
    const r=track.current!.getBoundingClientRect()
    if(r.width<=STOP) return 0
    return Math.max(0,Math.min(1,(x-r.left-STOP/2)/(r.width-STOP)))*(frames.length-1)
  }
  return <div className="air-steps" ref={track} role="group" aria-label="Replay steps"
    onPointerDown={e=>{
      if(!e.isPrimary||e.button) return
      start.current=e.clientX
      e.currentTarget.setPointerCapture(e.pointerId)
      go(Math.round(point(e.clientX)))
    }}
    onPointerMove={e=>{
      if(!e.currentTarget.hasPointerCapture(e.pointerId))return
      if(scrub===null&&Math.abs(e.clientX-start.current)<4)return
      const n=point(e.clientX)
      drag(n);go(Math.round(n))
    }}
    onLostPointerCapture={()=>drag(null)}
    onKeyDown={e=>{
      const k:Record<string,number>={ArrowLeft:step-1,ArrowRight:step+1,Home:0,End:frames.length-1}
      if(k[e.key]===undefined)return
      e.stopPropagation()
      e.preventDefault()
      const next=Math.max(0,Math.min(frames.length-1,k[e.key]!))
      go(next)
      track.current!.querySelectorAll("button")[next]?.focus({preventScroll:true})
    }}>
    <span ref={mark} aria-hidden="true" className="air-progress"/>
    {frames.map((frame,i)=>{
      const {verb,door}=event(frame,frames[i-1])
      return <button type="button" key={i} aria-current={i===step?"step":undefined} tabIndex={i===step?0:-1}
        data-past={i<step||undefined} onClick={()=>go(i)} aria-label={`step ${i}: ${verb} ${door}`}/>
    })}
  </div>
}

export function Verification() {
  const root = useRef<HTMLDivElement>(null)
  const sound=useMemo(airlockSound,[])
  const [onscreen,view] = useState(false)
  const [result,setResult] = useState<Result|null>()
  const [mode,select] = useState<"race"|"safe">("race")
  const [position,seek] = useState<number|null>(null)
  const [scrub,drag] = useState<number|null>(null)
  const [playing,play] = useState(false)
  useEffect(()=>{
    let active = true, visible = false
    check().then(r=>{ if(active)setResult(r) },()=>{ if(active)setResult(null) })
    const update = ()=>view(visible&&!document.hidden)
    const io = new IntersectionObserver(([entry])=>{ visible=!!entry?.isIntersecting; update() })
    document.addEventListener("visibilitychange",update)
    io.observe(root.current!)
    return ()=>{active=false;io.disconnect();document.removeEventListener("visibilitychange",update)}
  },[])
  const frames = result?.[mode] ?? pending
  const end = frames.length-1
  const step = position ?? end, done = step===end
  useEffect(()=>{
    if (!playing || !onscreen || done) return
    const id = setTimeout(()=>{
      seek(step+1)
      if (step+1===end) play(false)
    }, step===0?850:step===2?1550:1250)
    return ()=>clearTimeout(id)
  },[step,playing,end,done,onscreen])
  const {verb,door,caption}=event(frames[step]!,frames[step-1])
  const go=(n:number)=>{sound.arm();play(false);seek(n)}
  const states = ["false","true"]
  const lines = examples.lockTest.replace("interlock: true","interlock: "+(mode==="safe")).split("\n").map((code,i)=>({
    id:`test-${i}`,code,mark:code.includes("interlock:") ? String(mode==="safe") : undefined, choices:states
  }))
  return <section id="verify" className="bs-band">
    <div className="bs-rail">
      <h2>model checking</h2>
      <p>the checker explores the states a model can reach. if a rule breaks, it shows the shortest path there.</p>
    </div>
    <div className="bs-body bs-explain">
      <div className="bs-charts-head bs-charts-head-only">
        <Tabs items={policies} value={mode} label="Airlock controller" onChange={m=>{
          if(m===mode)return
          sound.arm();play(false);select(m)
        }}/>
        <button type="button" className="sim-replay" disabled={!result} onClick={()=>{
          sound.arm()
          if(done){seek(0);play(true)}else play(!playing)
        }}>{done?"replay":playing?"pause":"play"}</button>
      </div>
      <Try act="compare the two versions.">an airlock. its doors must never both be open.</Try>
      <div ref={root} className="air-demo">
        <div style={{visibility:result?"visible":"hidden"}}>
          <Chamber sound={sound} frames={frames} step={step} scrub={scrub}/>
          <Moves frames={frames} step={step} go={go} scrub={scrub} drag={drag}/>
          <div className="air-caption" role="status">
            <BloodStamp>{!done?`${verb} ${door}`.trim():mode==="safe"?"blocked":"both open"}</BloodStamp>
            {" "}{!done?caption:mode==="race"
              ? `${caption} both doors open in ${end} steps.`
              : `${caption} none of the ${result?.states} states has both doors open.`}
          </div>
        </div>
        {!result && <div className="air-pending" role="status">{result===null?"checker unavailable":"checking…"}</div>}
      </div>
      <NeoBloodCode lines={lines} rows={6}/>
    </div>
  </section>
}
