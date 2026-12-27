import {createContext, useContext, useLayoutEffect, useRef, useState, type ReactNode} from "react"
import {createPortal} from "react-dom"
import type {Cosmos} from "./Cosmos"
import {usePosition, useTravel} from "./Travel"
import {charts, nearestTurn, settleGlobe, wrap} from "./Sky"

export const levels = {moon:0, planet:1, galaxy:2, globe:3} as const
export const SkyContext = createContext<{sky:Cosmos, host:HTMLElement, level:number} | null>(null)
export const useSky = () => useContext(SkyContext)!.sky

// Handles and labels belong to one level and move with the camera.
export function Level({at, children}: {at:number, children:ReactNode}) {
  const {sky, host, level} = useContext(SkyContext)!
  const ref = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    sky.view(at, ref.current)
    return () => sky.view(at, null)
  }, [sky, at])
  return createPortal(<div ref={ref} className="sky-level" inert={level!==at} aria-hidden={level!==at}>{children}</div>, host)
}

// Keep the center mark, ticks and rings on one transform. Dragging changes
// the coordinate frame immediately, even halfway through a selection.
export function Sight({x,y,visible=true,direct=false,center=false}: {
  x:number,y:number,visible?:boolean,direct?:boolean,center?:boolean
}) {
  const ref = useRef<SVGGElement>(null)
  const pos = useRef({x,y})
  function place(axis: "x"|"y", n:number) {
    pos.current[axis]=n
    ref.current!.setAttribute("transform",`translate(${pos.current.x} ${pos.current.y})`)
  }
  const follow = direct ? "follow" : false
  useTravel(x,n=>place("x",n),follow)
  useTravel(y,n=>place("y",n),follow)
  useTravel(Number(visible),n=>ref.current!.setAttribute("opacity",String(n)),false,.25,true)
  return <g ref={ref} pointerEvents="none" fill="none">
    {["#0c0c0c","var(--bs-red)"].map((color,i)=><g key={color} stroke={color} strokeWidth={i ? 2 : 4}>
      <circle r="18"/>
      <path d="M-24 0h11m26 0h11M0-24v11m0 26v11"/>
    </g>)}
    {center && <circle r="3.3" fill="var(--bs-red)"/>}
  </g>
}

export function Saturn({count,rings}: {count:number,rings:boolean}) {
  const sky=useSky()
  const n=usePosition(count), band=usePosition(Number(rings))
  useLayoutEffect(()=>sky.orbit(n,band),[sky,n,band])
  return null
}

export function Chart({index, select}: {index:number, select:(i:number)=>void}) {
  const sky = useSky()
  const position = useRef(index)
  const grip = useRef({id:-1, start:0, x:0, span:1, time:0, last:0, speed:0})
  const [drag,setDrag] = useState<number|null>(null)
  const motion = useTravel(drag ?? nearestTurn(position.current,index), step=>{
    position.current=step
    sky.turn(step,index)
  },drag!==null,.45)

  function release(id:number, now:number, cancelled=false) {
    const g = grip.current
    if (g.id!==id) return
    g.id=-1
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches
    const speed = cancelled || reduced ? 0 : g.speed*Math.max(0,1-(now-g.time)/105)
    const {target,velocity}=settleGlobe(position.current,speed,position.current-g.start)
    // The release continues at the pointer's velocity, even across longitude 0.
    motion.current.v=velocity
    setDrag(null)
    select(wrap(target))
  }

  return <Level at={levels.globe}>
    <div className="chart-globe" role="slider" tabIndex={0}
      aria-label="Constellation" aria-valuenow={index} aria-valuetext={charts[index]!.name}
      aria-valuemin={0} aria-valuemax={charts.length-1}
      onPointerDown={e=>{
        if (e.button || !e.isPrimary) return
        const box=e.currentTarget.getBoundingClientRect()
        const x=e.clientX-box.left-box.width/2, y=e.clientY-box.top-box.height/2
        if (Math.hypot(x,y)>box.height*.5) return
        e.currentTarget.setPointerCapture(e.pointerId)
        const start=position.current
        grip.current={id:e.pointerId,start,x:e.clientX,span:box.width*.37,time:e.timeStamp,last:start,speed:0}
        setDrag(start)
      }}
      onPointerMove={e=>{
        const g=grip.current
        if(g.id!==e.pointerId) return
        const next=g.start+(g.x-e.clientX)/g.span
        const dt=e.timeStamp-g.time
        if (dt>0) {
          // Filter timestamp noise without averaging in the original press.
          const mix=1-Math.exp(-dt/32)
          g.speed+=(1000*(next-g.last)/dt-g.speed)*mix
          g.time=e.timeStamp
          g.last=next
        }
        setDrag(next)
        select(wrap(Math.round(next)))
      }}
      onPointerUp={e=>release(e.pointerId,e.timeStamp)}
      onPointerCancel={e=>release(e.pointerId,e.timeStamp,true)}
      onLostPointerCapture={e=>release(e.pointerId,e.timeStamp,true)}
      onKeyDown={e=>{
        const keys:Record<string,number> = {Home:0, End:charts.length-1,
          ArrowLeft:index-1, ArrowDown:index-1, ArrowRight:index+1, ArrowUp:index+1}
        const next=keys[e.key]
        if(next===undefined) return
        e.stopPropagation()
        e.preventDefault()
        select(wrap(next))
      }}
    />
  </Level>
}
