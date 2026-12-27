import {test, expect} from "bun:test"
import {kawaiiFace} from "./Halftone"
import {anglePerChart, charts, flight, mimas, poses, stops, nearestTurn, pitch, position, px, py, radius, settleGlobe, stars, turn, wrap} from "./Sky"

test("each chart faces the camera at its own longitude", ()=>{
  charts.forEach((chart,i)=>{
    const a=anglePerChart*i
    for(const path of chart.paths) for(const k of path) {
      const p=turn(stars[i]![k]!,Math.sin(a),Math.cos(a))
      const [x,y] = chart.dots[k]!
      expect(p.x).toBeCloseTo(x,8)
      expect(p.y).toBeCloseTo(y,8)
      expect(p.z).toBeGreaterThan(0)
      expect(Math.hypot(p.x,p.y,p.z)).toBeCloseTo(radius,8)
    }
  })
})

test("turns take the short arc, even on a reversal past longitude zero", ()=>{
  expect(nearestTurn(0,2)).toBe(-1)
  expect(nearestTurn(-.7,0)).toBe(0)
  expect(nearestTurn(2,0)).toBe(3)
  for (const from of [-8.4,-1.3,.6,5.75]) charts.forEach((_,i)=>{
    const target=nearestTurn(from,i)
    expect(wrap(target)).toBe(i)
    expect(Math.abs(target-from)).toBeLessThanOrEqual(charts.length/2)
  })
})

test("star handles stay on the plate, with a pixel-scale step on both axes",()=>{
  expect(position(-3,210)).toEqual([0,137])
  expect(position(327,-2)).toEqual([255,0])
  expect(position(100.3,100.7)).toEqual([100,101])
  expect(px(0)).toBeGreaterThanOrEqual(31)
  expect(px(255)).toBeLessThanOrEqual(369)
  expect(py(0)).toBeLessThanOrEqual(213)
  expect(py(137)).toBeGreaterThanOrEqual(31)
  expect(px(1)-px(0)).toBeCloseTo(pitch,10)
  expect(py(0)-py(1)).toBeCloseTo(pitch,10)
})

test("flicks carry through zero, tiny jitter does not switch and a held drag stays put", ()=>{
  expect(settleGlobe(.14,3,.14).target).toBe(1)
  expect(settleGlobe(0-.14,-3,-.14).target).toBe(-1)
  expect(wrap(settleGlobe(2.17,4,.17).target)).toBe(0)
  expect(settleGlobe(.01,9,.01).target).toBe(0)
  expect(settleGlobe(.24,0,.24).target).toBe(0)
  expect(settleGlobe(.38,0,.38).target).toBe(1)
  expect(settleGlobe(1.21,0,1.21).target).toBe(1)
  expect(settleGlobe(1.47,28,1.47)).toEqual({target:2,velocity:5})
  expect(settleGlobe(1.16,-5,1.16).target).toBe(0)
})

const pins=[mimas,{x:px(84),y:py(73)},{x:271,y:99}]

test("one coordinate frame: every child is always on its parent's mark",()=>{
  for(let j=0;j<=120;j++) {
    const view=poses(stops[3]!*j/120,pins)
    pins.forEach(({x,y},i)=>{
      const parent=view[i+1]!
      expect(view[i]!.x).toBeCloseTo(parent.x+(x-200)*parent.scale,7)
      expect(view[i]!.y).toBeCloseTo(parent.y+(y-122)*parent.scale,7)
    })
  }
  stops.forEach((d,i)=>{
    expect(poses(d,pins)[i]).toEqual({x:200,y:122,scale:1})
  })
})

test("the camera path has no corner at the two stops it flies through",()=>{
  for(const i of [1,2]) {
    const d=stops[i]!, h=1e-6
    const left=poses(d-h,pins)[i]!, middle=poses(d,pins)[i]!, right=poses(d+h,pins)[i]!
    for(const key of ["x","y","scale"] as const) {
      expect((right[key]-middle[key])/h).toBeCloseTo((middle[key]-left[key])/h,2)
    }
  }
})

test("a zoom arrives within 420 ms, overshoots by at most 6% in scale and rests exactly",()=>{
  for(const [i,j] of [[0,1],[1,2],[2,3],[0,2],[1,3],[0,3]] as const) for(const [a,b] of [[i,j],[j,i]] as const) {
    const from=stops[a]!, to=stops[b]!, way=Math.sign(to-from), path=flight(from,0,to)
    let first=0, past=0
    for(let t=0;t<path.duration;t+=.001) {
      const gone=way*(path.sample(t).x-to)
      if(!first && gone>=0) first=t
      past=Math.max(past,gone)
    }
    expect(first).toBeGreaterThan(.2)
    expect(first).toBeLessThan(.42)
    expect(past).toBeLessThan(.06)
    expect(path.duration).toBeLessThan(.9)
    expect(Math.abs(path.sample(path.duration-1e-6).x-to)).toBeLessThan(.0013)
    expect(path.sample(path.duration)).toEqual({x:to,v:0})
  }
})

test("a reversal at any moment starts from the same position and velocity",()=>{
  const far=stops[3]!
  for(const start of [0,far]) {
    const path=flight(start,0,far-start)
    for(const fraction of [.03,.2,.41,.7,.99]) {
      const current=path.sample(fraction*path.duration), back=flight(current.x,current.v,start)
      expect(back.sample(0)).toEqual(current)
      expect(back.sample(1e-7).v).toBeCloseTo(current.v,2)
      expect(back.sample(back.duration)).toEqual({x:start,v:0})
    }
  }
})

test("rapid retargets at cruise keep instantaneous velocity",()=>{
  let state={x:0,v:0}
  for(const goal of [3,1,2,0,3,0]) {
    const path=flight(state.x,state.v,stops[goal]!)
    const h=1e-7
    expect((path.sample(h).x-state.x)/h).toBeCloseTo(state.v,3)
    state=path.sample(path.duration*.41)
  }
})

test("kawaiiFace inserts a moveTo between the two mouth arcs", () => {
  for (const mood of ["happy", "wink", "joy"] as const) {
    const ops: [string, ...unknown[]][] = []
    const ctx = new Proxy({}, {
      get: (_, prop) => (...args: unknown[]) => { ops.push([String(prop), ...args]) },
    }) as unknown as CanvasRenderingContext2D
    kawaiiFace(ctx, 0, 0, 100, mood, "#000", "#f8a")
    const mouth = ops.slice(ops.findLastIndex(([op]) => op === "beginPath"))
    const arcs = mouth.map(([op], i) => op === "arc" ? i : -1).filter(i => i >= 0)
    expect(arcs).toHaveLength(2)
    const between = mouth.slice(arcs[0]! + 1, arcs[1]!)
    expect(between).toHaveLength(1)
    expect(between[0]![0]).toBe("moveTo")
    expect(between[0]![1]).toBeCloseTo(16, 10)
    expect(between[0]![2]).toBeCloseTo(14, 10)
  }
})
