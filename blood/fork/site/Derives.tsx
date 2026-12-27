import {Children, type ReactNode, memo, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent} from "react"
import {Try} from "./Try"
import {Chart, Level, levels, Saturn, Sight, SkyContext, useSky} from "./Astronomy"
import {cosmos, type Cosmos} from "./Cosmos"
import {craters} from "./Planets"
import {charts, pitch, position, px, py} from "./Sky"
import type {Derived} from "./Derived"
import {Tabs} from "./FeatureSections"
import {BloodNumber} from "./bloodUi"
import {Lines, Roll, Source} from "./NeoBloodCode"
import {useTravel} from "./Travel"
import {useDerived} from "./useDerived"
import {whoosh} from "./Click"
import source from "./derive.json"
import "./Derives.css"

type Example = keyof typeof source
type Demo = {api: Derived}
const tabs: [Example, string][] = [
  ["json", "JSON"], ["cli", "CLI"], ["soa", "SoA"], ["http", "HTTP"],
]
const descriptions = {
  json: ["a moon observation as JSON.", "click a crater to add or remove its name."],
  cli: ["a command with two flags.", "change the moons or the rings."],
  soa: ["stars stored as x and y columns.", "drag a star."],
  http: ["a URL for each star chart. spaces become %20.", "drag the globe."],
}
const activate = (e: KeyboardEvent, action: () => void) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); action() }
}

const brightness = [.8, .95, 1.1, .88, .7]
const hold = (n:number, max:number) => Math.max(0, Math.min(max, n))
function Columns({api}: Demo) {
  const sky = useSky()
  const [stars, setStars] = useState([[21,109], [64,25], [84,73], [190,22], [235,105]])
  const [index, pick] = useState(2)
  const [drag, setDrag] = useState(false)
  const grip = useRef({x:0,y:0,scale:1})
  // A star follows the pointer exactly. Its record holds the nearest u8.
  const points = useMemo(() => stars.map(([x,y]) => position(x!,y!)), [stars])
  const columns = useMemo(() => api.pack(points), [api,points])
  const [x,y] = points[index]!, [sx,sy] = stars[index]!
  const values = useRef<HTMLDivElement>(null)
  // Ink and the dark numerals it reveals share the same subpixel edge.
  useTravel(index, column=>{
    values.current!.style.setProperty("--column",String(column))
  })
  useLayoutEffect(() => sky.columns(stars.map(([a,b],i)=>({
    x:px(a!),y:py(b!),size:brightness[i]!,
  })),index),[sky,stars,index])
  const move = (i:number, x:number, y:number) =>
    setStars(old => old.map((p,j) => i===j ? [hold(x,255),hold(y,137)] : p))

  return <>
    <Level at={levels.galaxy}>
      {stars.map(([a,b],i) => <button type="button" key={i} className="draggable-star"
        style={{left:`${px(a!)/4}%`, top:`${100*py(b!)/244}%`}}
        aria-label={`Star ${i}, x ${points[i]![0]}, y ${points[i]![1]}`} aria-pressed={i===index} onClick={() => pick(i)}
        onPointerDown={e => {
          if (e.button || !e.isPrimary) return
          const scale = 400/(e.currentTarget.parentElement!.getBoundingClientRect().width*pitch)
          grip.current = {scale, x:e.clientX*scale-a!, y:e.clientY*scale+b!}
          e.currentTarget.setPointerCapture(e.pointerId)
          pick(i)
        }}
        onPointerMove={e => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
          const g = grip.current
          setDrag(true)
          move(i, e.clientX*g.scale-g.x, g.y-e.clientY*g.scale)
        }}
        onLostPointerCapture={() => setDrag(false)}
        onKeyDown={e => {
          if (!e.key.startsWith("Arrow")) return
          e.preventDefault()
          e.stopPropagation()
          pick(i)
          const d=e.shiftKey?10:1
          move(i,points[i]![0]+d*(Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft")),
            points[i]![1]+d*(Number(e.key==="ArrowUp")-Number(e.key==="ArrowDown")))
        }}/>)}
      <svg viewBox="0 0 400 244" className="star-sight" aria-hidden="true">
        <g className="guides" opacity={drag?1:0} stroke="#ff4157" strokeWidth="1" strokeDasharray="2 4">
          <path d={`M${px(sx!)} 231V${py(sy!)+27}M13 ${py(sy!)}H${px(sx!)-27}`}/>
        </g>
        <Sight x={px(sx!)} y={py(sy!)} direct={drag} center/>
      </svg>
    </Level>
    <div className="readout">
      <div className="star-record" role="status" aria-label={`Star { x: ${x}, y: ${y} }`}>
        Star {"{ "}x: <strong><Roll index={index}>{Array.from(columns[0]!,String)}</Roll></strong>, y: <strong><Roll index={index}>{Array.from(columns[1]!,String)}</Roll></strong>{" }"}
      </div>
      <div className="star-storage">
        <div>stars.x</div><div>stars.y</div>
        <div className="star-values" ref={values}>
          {points.map((_,i) => <button key={i} type="button" onClick={() => pick(i)}
            style={{"--edge":`calc((var(--column) - ${i}) * 100%)`} as CSSProperties}
            aria-label={`Star ${i}: x ${columns[0]![i]}, y ${columns[1]![i]}`} aria-pressed={index === i}>
            {columns.map((c,j) => <span key={j} data-value={c[i]}>{c[i]}</span>)}
          </button>)}
        </div>
      </div>
    </div>
  </>
}

function Observation({api}: Demo) {
  const [i, pick] = useState(0)
  const [present, show] = useState(true)
  const current = craters[i]!
  const text = api.record(present ? current.name : "")
  const values = useMemo(() => craters.map(c => {
    const property = api.record(c.name).split(",")[1]!
    return property.slice(property.indexOf(":")+1,-1)
  }), [api])
  const target = text.slice(1,-1).split(",")[0]!
  const field = useRef<HTMLDivElement>(null)
  const close = useRef<HTMLDivElement>(null)
  const comma = useRef<HTMLSpanElement>(null)
  useTravel(Number(present), y => {
    close.current!.style.transform = `translate3d(0,${y*100}%,0)`
  })
  useTravel(Number(present), a => {
    const el = field.current!
    el.style.visibility = a === 0 ? "hidden" : ""
    el.style.opacity = String(a)
    comma.current!.style.opacity = String(a)
    comma.current!.style.visibility = a ? "" : "hidden"
  }, false, .25, true)
  return <>
    <Level at={levels.moon}>
      <svg viewBox="0 0 400 244" role="group" aria-label="Craters on Mimas">
        {craters.map(({name,x,y},j) => {
          const selected = i === j && present
          const choose = () => { pick(j); show(!selected) }
          const right = j === 2, edge = right ? 396 : 5
          const ty = [56,181,183][j]!
          const leader = `M${[89,70,331][j]} ${ty}H${right ? 295 : 122}L${x} ${y}`
          return <g key={name} tabIndex={0} role="button" className="crater" aria-label={name}
            aria-pressed={selected} onClick={choose} onKeyDown={e => activate(e, choose)}>
            <path d={leader} stroke="#0c0c0c" strokeWidth="3.5" fill="none"/>
            <path d={leader} stroke="currentColor" strokeWidth="1.5" fill="none"/>
            <path d={leader} stroke="transparent" strokeWidth="44" fill="none"/>
            <text x={edge} y={ty+5} fill="currentColor" textAnchor={right ? "end" : "start"}>{name}</text>
            <rect x={right ? 290 : 0} y={ty-23} width="110" height="46" fill="transparent"/>
            <circle cx={x} cy={y} r="24" fill="transparent"/>
            <circle cx={x} cy={y} r="5" stroke="#0c0c0c" strokeWidth="2" fill="currentColor"/>
          </g>
        })}
        <Sight x={current.x} y={current.y} visible={present}/>
      </svg>
    </Level>
    <div className="readout">
      <div className="moon-input">crater: <button onClick={() => show(!present)} aria-label={present ? "Omit crater" : "Include crater"}>
        <Roll index={present ? 0 : 1}>
          <span>.Some(&quot;<Roll index={i}>{craters.map(c=>`${c.name}")`)}</Roll></span>
          <span>.None</span>
        </Roll>
      </button></div>
      <div className="observed-json" aria-label={text} role="status">
        {"{"}
        <div className="json-field">{target.replace(":", ": ")}<span ref={comma} aria-hidden={!present}>,</span></div>
        <div className="json-tail">
          <div ref={field} className="json-field new-property" aria-hidden={!present} inert={!present}>
            &quot;crater&quot;: <Roll index={i}>{values}</Roll>
          </div>
          <div ref={close}>{"}"}</div>
        </div>
      </div>
    </div>
  </>
}

function Stepper({label, value, set, min = 0, max}: {label: string, value: number, set: (n: number)=>void, min?: number, max: number}) {
  return <span className="derive-step">
    <button aria-label={`Fewer ${label}`} disabled={value<=min} onClick={() => set(value-1)}>−</button>
    <strong><BloodNumber n={value}/></strong>
    <button aria-label={`More ${label}`} disabled={value>=max} onClick={() => set(value+1)}>+</button>
  </span>
}

function OrbitCommand({n, flag}: {n:number, flag:boolean}) {
  const option = useRef<HTMLSpanElement>(null)
  const rings = useRef<HTMLSpanElement>(null)
  useTravel(Number(n>1), t => {
    rings.current!.style.transform = `translate3d(${t*5}ch,0,0)`
  }, false, .37)
  useTravel(Number(n>1), a => {
    option.current!.style.opacity = String(a*a)
    option.current!.style.visibility = a ? "" : "hidden"
  }, false, .25, true)
  useTravel(Number(flag), a => {
    rings.current!.style.opacity = String(a)
    rings.current!.style.visibility = a ? "" : "hidden"
  }, false, .25, true)
  return <div className="orbit-command" role="status">
    $ orbit<span ref={option} aria-hidden={n===1}> -n <strong><BloodNumber n={n}/></strong></span>
    <span ref={rings} aria-hidden={!flag}> --rings</span>
  </div>
}
function Command({api}: Demo) {
  const [n, count] = useState(3)
  const [flag, enable] = useState(true)
  const {moons, rings} = api.flags(n === 1 ? 0 : n, flag)
  return <>
    <Saturn count={moons} rings={rings}/>
    <div className="readout">
      <OrbitCommand n={n} flag={flag}/>
      <div className="argument">moons<Stepper label="moons" min={1} max={6} value={moons} set={count}/></div>
      <div className="argument">rings<button className="toggle-flag" aria-label="Rings" aria-pressed={rings} onClick={() => enable(!flag)}><Roll index={Number(rings)}>{["false","true"]}</Roll></button></div>
    </div>
  </>
}

function Route({api}: Demo) {
  const [index, select] = useState(0)
  const urls = useMemo(() => charts.map(c => api.link(c.name)), [api])
  return <>
    <Chart index={index} select={select}/>
    <div className="readout">
      <div className="chart-names" role="group" aria-label="Chart name">
        {charts.map((c,i) => <button key={c.name} aria-pressed={i===index} onClick={()=>select(i)}>{c.name}</button>)}
      </div>
      <div className="chart-call">url.chart(&quot;<Roll index={index}>{charts.map(c=>`${c.name}")`)}</Roll></div>
      <div role="status" aria-label={urls[index]} className="chart-url">
        /charts/<Roll index={index}>{urls.map(url=><span key={url}>
          {url.slice("/charts/".length).split(/(%[0-9A-F]{2})/g).map((s,i)=> i%2 ? <strong key={i}>{s}</strong> : s)}
        </span>)}</Roll>
      </div>
    </div>
  </>
}

const demos = {json: memo(Observation), cli: memo(Command), soa: memo(Columns), http: memo(Route)}
// Keep all inputs mounted and reserve the tallest page. Only one layer
// ever has ink, even if the destination changes again during the handoff.
function Pages({index,children,className="ink-pages"}: {
  index:number,children:ReactNode,className?:string
}) {
  const [shown,setShown]=useState(index)
  const ref=useRef<HTMLDivElement>(null)
  const entering=shown===index
  useTravel(Number(entering), value=>{
    const ink=Math.max(0,(value-.04)/.96)
    ref.current!.style.opacity=String(ink)
    if(!entering && !ink) setShown(index)
  },false,entering ? .15 : .09)
  return <div ref={ref} className={className}>
    {Children.map(children,(node,i)=><div className="ink-scene" inert={i!==shown}
      aria-hidden={i!==shown} style={{visibility:i===shown?"visible":"hidden"}}>{node}</div>)}
  </div>
}

const snippets=tabs.map(([key])=>{
  const lines=source[key].split("\n").map((code,i)=>({
    id:String(i),code,mark:i===0 ? /([\w.]+)\)$/.exec(code)?.[1] : undefined,
  }))
  return <Lines key={key} lines={lines}/>
})
function DeriveCode({index}: {index:number}) {
  return <Source><Pages index={index}>{snippets}</Pages></Source>
}
// One camera for all four. The tabs run from near to far.
function Universe({index, api}: {index:number, api:Derived}) {
  const host = useRef<HTMLDivElement>(null)
  const [sky, open] = useState<Cosmos | null>(null)
  useLayoutEffect(() => {
    const view = cosmos(host.current!,index)
    open(view)
    return () => view.stop()
  }, [])
  const context = useMemo(() => sky && {sky, host:host.current!, level:index}, [sky,index])
  return <>
    <div ref={host} className="sky-paper"/>
    {context && <SkyContext value={context}>
      <Camera level={index}/>
      <Pages index={index} className="derive-readouts">
        {tabs.map(([id]) => { const Demo = demos[id]; return <Demo key={id} api={api}/> })}
      </Pages>
    </SkyContext>}
  </>
}
function Camera({level}: {level:number}) {
  const sky = useSky()
  useLayoutEffect(()=>sky.travel(level),[sky,level])
  return null
}
export function Derives() {
  const [current, choose] = useState<Example>(() => {
    const name = new URLSearchParams(location.search).get("derive")
    return tabs.find(([id]) => id === name)?.[0] ?? "json"
  })
  const api = useDerived("meta")
  const index = tabs.findIndex(([id]) => id === current)
  return <section id="meta" className="bs-band">
    <div className="bs-rail">
      <h2>metaprogramming</h2>
      <p><code>@derive</code> calls a Blood function to generate code at compile time.</p>
    </div>
    <div className="bs-body bs-explain">
      <div className="bs-charts-head bs-charts-head-only">
        <Tabs items={tabs} value={current} label="Metaprogramming examples"
          onChange={next=>{whoosh(tabs.findIndex(([id])=>id===next)-index); choose(next)}}/>
      </div>
      <Pages className="ink-pages derive-explanation" index={index}>
        {tabs.map(([id]) => <Try key={id} act={descriptions[id][1]}>{descriptions[id][0]}</Try>)}
      </Pages>
      <div className="derive-examples">
        {api ? <Universe index={index} api={api}/> : <>
          <div className="sky-paper" aria-hidden="true"/>
          <p role="status">{api === null ? "WebAssembly unavailable" : "loading…"}</p>
        </>}
      </div>
      <DeriveCode index={index}/>
    </div>
  </section>
}