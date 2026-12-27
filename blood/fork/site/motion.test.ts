import {test,expect} from "bun:test"
import {cpSync,mkdtempSync,rmSync,writeFileSync} from "node:fs"
import {tmpdir} from "node:os"
import {join} from "node:path"
import {advance} from "./Spring"
import type {BloodSpringPool} from "./vendor/landing-base/src/landing/bloodMotion"
import {SITE_MOTION, Ticker} from "./vendor/landing-base/src/landing/rollModel"

test("at 30, 60 and 120 Hz the same spring travels the same distance",()=>{
  const expected=advance(0,0,1,.3)
  expect(expected.x).toBeGreaterThan(.94)
  expect(expected.x).toBeLessThan(.96)
  for(const hz of [30,60,120]){
    let state={x:0,v:0}
    for(let frame=0;frame<hz*.3;frame++){
      state=advance(state.x,state.v,1,1/hz)
    }
    expect(state.x).toBeCloseTo(expected.x,10)
    expect(state.v).toBeCloseTo(expected.v,10)
  }
})

test("a reversal preserves velocity before coming to rest",()=>{
  const a=advance(0,0,1,.08)
  const b=advance(a.x,a.v,0,0)
  expect(b.x).toBe(a.x)
  expect(b.v).toBe(a.v)
  expect(advance(b.x,b.v,0,.005).x).toBeGreaterThan(b.x)
  expect(advance(b.x,b.v,0,1).x).toBeCloseTo(0,4)
})

test("Ticker.moving tracks both the reel on sign changes and digit wheels",()=>{
  const active=new Set<number>(), values=new Map<number,number>(), freed=new Set<number>()
  let next=0
  const bank={
    alloc(x:number){ const id=next++; values.set(id,x); return id },
    free(id:number){ if(id>=0){ active.delete(id); freed.add(id) } },
    set(id:number,to:number){ values.set(id,to); active.add(id) },
    moving(id:number){ return active.has(id) },
    x(id:number){ return values.get(id)??0 },
    target(id:number){ return values.get(id)??0 },
  } as unknown as BloodSpringPool
  const ticker=new Ticker(bank,"right",{n:5},0)
  expect(ticker.moving()).toBe(false)
  ticker.update({n:-5},1,0,SITE_MOTION)
  expect(active.has(ticker.reel)).toBe(true)
  expect(ticker.moving()).toBe(true)
  active.delete(ticker.reel)
  expect(ticker.moving()).toBe(false)
  ticker.update({n:-6},1,0,SITE_MOTION)
  expect(active.has(ticker.reel)).toBe(false)
  expect(ticker.moving()).toBe(true)
  active.clear()
  expect(ticker.moving()).toBe(false)
  ticker.dispose()
  expect(freed.has(ticker.reel)).toBe(true)
})

test("Kawaii Mode cancels a queued lockup frame on synchronous swap before teardown",async()=>{
  const dir=mkdtempSync(join(tmpdir(),"blood-kawaii-"))
  cpSync(join(import.meta.dir,"vendor/landing-base/src/landing/hemoKawaiiMode.ts"),join(dir,"hemoKawaiiMode.ts"))
  writeFileSync(join(dir,"hemoCharacter.ts"),"export const stats={mounts:0};export const mountHemoCharacter=()=>{stats.mounts++;return{dispose(){}}}\n")
  writeFileSync(join(dir,"bloodSfx.ts"),"export const playSfx=()=>{};export const sfxAudible=()=>false;export const sfxContext=()=>null\n")
  writeFileSync(join(dir,"hemoCaptives.ts"),"export const mountHemoCaptives=()=>{};export const disposeHemoCaptives=()=>{}\n")
  writeFileSync(join(dir,"hemoCloudSky.ts"),"export const mountCloudSky=()=>()=>{}\n")

  const byId=new Map<string,ReturnType<typeof makeEl>>()
  function makeEl(){
    const classes=new Set<string>(), listeners=new Map<string,(()=>void)[]>()
    const el={
      id:"", className:"", title:"", tabIndex:0, textContent:"", innerHTML:"", isConnected:true, classes,
      classList:{add:(c:string)=>{classes.add(c)},remove:(c:string)=>{classes.delete(c)}},
      style:{setProperty(){}}, setAttribute(){}, appendChild(){}, getAnimations:()=>[], querySelector:()=>null,
      addEventListener:(ev:string,fn:()=>void)=>{listeners.set(ev,[...(listeners.get(ev)??[]),fn])},
      dispatchEvent:(ev:{type:string})=>{for(const fn of listeners.get(ev.type)??[])fn();return true},
      remove:()=>{el.isConnected=false;if(el.id)byId.delete(el.id)},
    }
    return el
  }
  const body={}, host1=makeEl(), host2=makeEl()
  let primary=host1, nextId=1
  const pending=new Map<number,()=>void>(), cancelled:number[]=[], bodyObservers:(()=>void)[]=[]
  const flush=()=>{const cbs=[...pending.values()];pending.clear();for(const cb of cbs)cb()}
  const keys=["window","document","MutationObserver","requestAnimationFrame","cancelAnimationFrame","matchMedia"] as const
  const prev=keys.map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)] as const)
  Object.assign(globalThis,{
    window:{location:{pathname:"/"},addEventListener(){},removeEventListener(){}},
    document:{
      body, documentElement:{dataset:{} as Record<string,string|undefined>,hasAttribute:()=>false},
      fonts:{add(){},delete(){}}, head:{appendChild:(el:ReturnType<typeof makeEl>)=>{if(el.id)byId.set(el.id,el)}},
      createElement:makeEl, getElementById:(id:string)=>byId.get(id)??null, addEventListener(){},
      querySelector:(sel:string)=>sel===".bs-lockup"?primary:null, querySelectorAll:()=>[],
    },
    MutationObserver:class{
      constructor(private cb:()=>void){}
      observe(target:unknown){if(target===body)bodyObservers.push(this.cb)}
      disconnect(){}
    },
    requestAnimationFrame:(cb:()=>void)=>{const id=nextId++;pending.set(id,cb);return id},
    cancelAnimationFrame:(id:number)=>{cancelled.push(id);pending.delete(id)},
    matchMedia:()=>({matches:true}),
  })
  try{
    await import(join(dir,"hemoCloudSky.ts"))
    const char=await import(join(dir,"hemoCharacter.ts")) as {stats:{mounts:number}}
    const mode=await import(join(dir,"hemoKawaiiMode.ts")) as {activateHemoKawaiiMode():void,deactivateHemoKawaiiMode():void}
    mode.activateHemoKawaiiMode()
    expect(char.stats.mounts).toBe(1)
    expect(host1.classes.has("hemo-lockup-host")).toBe(true)

    // Normal frame flush clears the handle without cancelling an already-firing frame.
    for(const cb of bodyObservers)cb()
    expect(pending.size).toBe(2)
    flush()
    expect(cancelled).toEqual([])
    expect(char.stats.mounts).toBe(1)

    // Queue a frame, then swap the lockup so the observer remounts synchronously before teardown.
    for(const cb of bodyObservers)cb()
    expect(pending.size).toBe(2)
    primary=host2
    for(const cb of bodyObservers)cb()
    expect(char.stats.mounts).toBe(2)
    expect(host1.classes.has("hemo-lockup-host")).toBe(false)
    expect(host2.classes.has("hemo-lockup-host")).toBe(true)
    expect(pending.size).toBe(1)

    mode.deactivateHemoKawaiiMode()
    expect(pending.size).toBe(0)
    flush()
    expect(char.stats.mounts).toBe(2)
    expect(host2.classes.has("hemo-lockup-host")).toBe(false)
  }finally{
    for(const [k,desc] of prev){
      if(desc)Object.defineProperty(globalThis,k,desc)
      else Reflect.deleteProperty(globalThis,k)
    }
    rmSync(dir,{recursive:true,force:true})
  }
})
