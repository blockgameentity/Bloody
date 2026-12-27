import {memo,useLayoutEffect,useMemo,useRef} from "react"
import {useNarrowSim} from "./inkSim"
import type {AirlockSound} from "./AirlockSound"
import {geometry,vacuum,type Frame} from "./Vacuum"

export const Chamber=memo(function Chamber({frames,step,scrub,sound}:{
  frames:Frame[],step:number,scrub:number|null,sound:AirlockSound
}){
  const narrow=useNarrowSim()
  const g=useMemo(()=>geometry(narrow?400:760),[narrow])
  const canvas=useRef<HTMLCanvasElement>(null)
  const scene=useRef<ReturnType<typeof vacuum>|null>(null)
  useLayoutEffect(()=>{
    const view=vacuum(canvas.current!,g,sound)
    scene.current=view
    return ()=>view.stop()
  },[g,sound])
  useLayoutEffect(()=>{
    scene.current!.set(frames,scrub??step)
  },[g,frames,scrub,step])

  const frame=frames[step]!
  const at=(x:number)=>({left:`${100*x/g.width}%`})
  const status=(n:number)=>n===2?"open":frame.blocked?"blocked":n?"ready":"shut"
  return <div className="lock-art" role="img"
    aria-label={`Cabin, airlock, space. Inner door ${status(frame.inner)}. Outer door ${status(frame.outer)}.`}>
    <canvas ref={canvas} style={{aspectRatio:`${g.width}/${g.height}`}} aria-hidden="true"/>
    {(["inner","outer"] as const).map(door=>
      <span className="lock-door" key={door} style={at(g[door])}>
        {door}: <span data-lit={frame[door]||undefined}>{status(frame[door])}</span>
      </span>
    )}
  </div>
})