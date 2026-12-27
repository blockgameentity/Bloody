// Rebuild both Wasm modules before running these tests.
import {expect,test} from "bun:test"
import {bindDerived} from "./Derived"
const {instance}=await WebAssembly.instantiate(await Bun.file("./wasm-bin/airlock.wasm").arrayBuffer())
const wasm=instance.exports as unknown as {
  memory:WebAssembly.Memory
  blood_alloc:(bytes:number,align:number)=>number
  airlock_check:(ptr:number,count:number,locked:number)=>number
  airlock_scan:(ptr:number,count:number,byte:number)=>number
  airlock_particle_size:()=>number
  airlock_pour:(drops:number,count:number)=>void
  airlock_flow:(drops:number,count:number,x:number,y:number,dx:number,dy:number,pull:number,time:number,dt:number)=>void
  airlock_surface:(drops:number,count:number,field:number,length:number,out:number,bytes:number)=>void
}

test("the model returns a witness and stops the same opening under the interlock",()=>{
  const ptr=wasm.blood_alloc(64,16)
  expect(wasm.airlock_check(ptr,16,0)).toBe(4)
  const trace=Array.from(new Uint32Array(wasm.memory.buffer,ptr,4))
  // Shut=0, cleared=1, open=2, two bits per door. Either door can go first.
  expect(trace[0]!&15).toBeOneOf([1,4])
  expect(trace[1]!&15).toBe(5)
  expect(trace[2]!&15).toBeOneOf([6,9])
  expect(trace[3]!&15).toBe(10)
  expect(trace[3]!>>8).toBe(1)
  expect((trace[3]!>>4)&15).toBe(trace[2]!&15)
  expect(wasm.airlock_check(ptr,16,1)).toBe(8)
})

test("SIMD and scalar search agree across vector boundaries and tails",()=>{
  const ptr=wasm.blood_alloc(160,16)
  for(let n=0;n<=130;n++){
    const bytes=new Uint8Array(wasm.memory.buffer,ptr,n)
    for(let i=0;i<n;i++)bytes[i]=i
    for(let b=0;b<256;b++){
      if(Boolean(wasm.airlock_scan(ptr,n,b))!==bytes.includes(b))throw Error(`n=${n}, b=${b}`)
    }
  }
})

test("the liquid flows, follows a hold, and keeps moving on release",()=>{
  const n=1024, cells=224*104
  const drops=wasm.blood_alloc(n*wasm.airlock_particle_size(),16)
  const field=wasm.blood_alloc(cells*12,16), pixels=wasm.blood_alloc(cells*4,16)
  const data=new Uint8Array(wasm.memory.buffer,pixels,cells*4)
  wasm.airlock_pour(drops,n)
  function surface() {
    wasm.airlock_surface(drops,n,field,cells*3,pixels,data.length)
    let mass=0, x=0
    for(let i=0;i<cells;i++) {
      const m=data[4*i+3]!/255
      mass+=m
      x+=m*(i%224)*4
    }
    expect(mass).toBeGreaterThan(1100)
    expect(mass).toBeLessThan(6000)
    return x/mass
  }
  let frame=0
  function advance(pull:number) {
    for(let i=0;i<60;i++) wasm.airlock_flow(drops,n,695,205,0,0,pull,frame++/60,1)
    return surface()
  }
  const start=surface()
  const idle=advance(0)
  expect(Math.abs(idle-start)).toBeGreaterThan(5)
  const held=advance(1)
  expect(held).toBeGreaterThan(idle+60)
  // Momentum carries the sheet past the hand before the tide turns it.
  advance(0)
  expect(advance(0)).toBeLessThan(held-15)
})

const derived = await WebAssembly.instantiate(await Bun.file("./wasm-bin/derived.wasm").arrayBuffer())
const api = bindDerived(derived.instance)

test("the derive examples run without a host and return independent columns", () => {
  expect(WebAssembly.Module.imports(derived.module)).toHaveLength(0)
  const [x, y] = api.pack([[1,8], [4,3], [0,255]])
  api.pack([[6,7]])
  expect(Array.from(x!)).toEqual([1,4,0])
  expect(Array.from(y!)).toEqual([8,3,255])
})

test("JSON renames the target and leaves an absent crater out", () => {
  expect(api.record("Herschel")).toBe('{"target":"Mimas","crater":"Herschel"}')
  expect(api.record("")).toBe('{"target":"Mimas"}')
  expect(JSON.parse(api.record('Κ "A"'))).toEqual({target:"Mimas", crater:'Κ "A"'})
})

test("the CLI applies defaults and reads each flag independently", () => {
  expect(api.flags(0,false)).toEqual({moons:1, rings:false})
  expect(api.flags(0,true)).toEqual({moons:1, rings:true})
  expect(api.flags(6,false)).toEqual({moons:6, rings:false})
  expect(api.flags(3,true)).toEqual({moons:3, rings:true})
})

test("each constellation is one encoded URL segment", () => {
  for (const name of ["Ursa Major", "Lyra", "Orion", "α β 🌒"]) {
    expect(api.link(name)).toBe("/charts/" + encodeURIComponent(name))
  }
})

test("the month guard accepts exactly 1 through 12", () => {
  for (let n=0; n<256; n++) {
    expect(api.month(n)).toBe(n >= 1 && n <= 12 ? `Q${Math.ceil(n/3)}` : "")
  }
})

test("the incremental graph matches the calls in Incremental.blood and Incremental.tsx", async () => {
  const blood = await Bun.file("Incremental.blood").text()
  const tsx = await Bun.file("Incremental.tsx").text()
  const fnsBlock = tsx.match(/const FNS = \[([\s\S]*?)\] as const/)?.[1]
  expect(fnsBlock).toBeTruthy()
  const fns = Array.from(fnsBlock!.matchAll(/^\s*\[(.+)\],$/gm), m => JSON.parse(`[${m[1]}]`) as string[])
  expect(fns).toHaveLength(6)
  const testsMatch = tsx.match(/const LABELS = \[\.\.\.FNS\.map\(f => f\[0\]\),\s*([^\]]+)\] as const/)?.[1]
  expect(testsMatch).toBeTruthy()
  const testNames = JSON.parse(`[${testsMatch}]`) as string[]
  expect(testNames).toHaveLength(3)
  const labels = [...fns.map(f => f[0]!), ...testNames]
  const edgesBlock = tsx.match(/^const EDGES: readonly Pt\[\] = (\[.+\])$/m)?.[1]
  expect(edgesBlock).toBeTruthy()
  const edges = JSON.parse(edgesBlock!) as [number, number][]
  expect(edges.length).toBeGreaterThan(0)

  const fnNames = fns.map(f => f[0]!)
  const callsIn = (code: string) => fnNames.filter(name => new RegExp(`\\b${name}\\(`).test(code)).sort()

  for (const [name, args, ty, before, body, param, revised] of fns) {
    const def = `fn ${name}(${args}) -> ${ty} {\n    ${before}\n}`
    expect(blood).toContain(def)
    const expected = edges.filter(([, b]) => labels[b] === name).map(([a]) => labels[a]!).sort()
    expect(callsIn(before!)).toEqual(expected)
    expect(callsIn(body!)).toEqual(expected)
    expect(callsIn(revised!)).toEqual(expected)
    expect(body).not.toBe(before)
    expect(param!.length).toBeGreaterThan(0)
  }

  for (const tname of testNames) {
    const block = blood.match(new RegExp(`test "${tname}" \\{([\\s\\S]*?)\\n\\}`))?.[1]
    expect(block).toBeTruthy()
    const expected = edges.filter(([, b]) => labels[b] === tname).map(([a]) => labels[a]!).sort()
    expect(callsIn(block!)).toEqual(expected)
  }
})