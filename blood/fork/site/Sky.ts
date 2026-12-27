// Longitudes place three charts around a single globe. The familiar silhouettes
// are schematic. Store their front views and lift each point onto the sphere.
type Mark = [x:number,y:number,brightness:number]
type MapPlate = {name:string, dots:Mark[], paths:number[][]}
export const charts: MapPlate[] = [
  {name:"Ursa Major",
    dots:[[-79,-34,.77],[-58,-32,.86],[-41,-14,1],[-17,-4,.66],[-4,36,.85],[56,40,.81],[75,-6,1.12]],
    paths:[[0,1,2,3,4,5,6,3]]},
  {name:"Lyra",
    dots:[[-53,-51,1.35],[-6,-60,.58],[-24,-22,.73],[20,-35,.67],[58,27,.82],[15,47,.92]],
    paths:[[0,1,2,0],[2,3,4,5,2]]},
  {name:"Orion",
    dots:[[-7,-74,.59],[-49,-54,1.1],[42,-45,.93],[-22,5,.78],[-3,0,.83],[16,-7,.76],[-41,67,.92],[46,59,1.25],[-2,22,.58],[1,33,.45]],
    paths:[[0,1,3,4,5,2,0],[3,6,7,5],[4,8,9]]},
]
export const anglePerChart = 2*Math.PI/charts.length
export const wrap = (n:number) => (n%charts.length + charts.length)%charts.length
export function nearestTurn(from: number, index: number) {
  return index + Math.round((from - index)/charts.length)*charts.length
}

export type Point = {x:number,y:number,z:number}
export const radius = 102
export function turn(p:Point, sine:number, cosine:number):Point {
  return {x:p.x*cosine - p.z*sine, y:p.y, z:p.z*cosine + p.x*sine}
}

export const stars = charts.map(({dots},i) => {
  const a = -i*anglePerChart
  return dots.map(([x,y]) => turn({x,y,z:Math.sqrt(radius*radius-x*x-y*y)},Math.sin(a),Math.cos(a)))
})

// Work in the full u8 range along the long axis. One count is about a pixel.
export const pitch = 336 / 255
export const px = (n:number) => 32 + pitch*n
export const py = (n:number) => 212 - pitch*n
export function position(x:number,y:number):[number,number] {
  return [Math.max(0,Math.min(255,Math.round(x))), Math.max(0,Math.min(137,Math.round(y)))]
}

// Distances are measured in turns between neighboring charts, speeds in turns/s.
// A short flick can finish a turn. A long drag can cross an arbitrary number of
// charts. Stop on the next one at most, even if the last input sample was fast.
export function settleGlobe(step:number, speed:number, travel:number) {
  const moving = Math.abs(travel) > .04
  const velocity = moving ? Math.max(-5, Math.min(5, speed)) : 0
  const projected = step + velocity*.16
  const nearest = Math.round(step)
  const dragged = Math.abs(travel) >= .32 && Math.abs(travel)<.5 && Math.abs(velocity)<.35
  const target = dragged ? Math.round(step + Math.sign(travel)*.18) : Math.round(projected)
  return {target: Math.max(nearest-1, Math.min(nearest+1, target)), velocity}
}

export type Pt = {x:number, y:number}
export type Pose = Pt & {scale:number}
export const mimas = {x:63,y:59}
const ratios = [101/13, 32, 32]
export const stops = [0]
for (const ratio of ratios) stops.push(stops.at(-1)! + Math.log(ratio))

// Measure the flight in log magnification. For a single pair, zoom about
// the unique fixed point that maps the centre to the pin. Round the turn
// between two such paths, preserving the exact composition at each stop.
export function poses(distance:number, pins:Pt[]):[Pose,Pose,Pose,Pose] {
  const k = stops.reduce((best,z,i)=>Math.abs(distance-z)<Math.abs(distance-stops[best]!) ? i : best,0)
  const offset = distance-stops[k]!, scale=Math.exp(-offset)
  function fixed(i:number, axis:keyof Pt) {
    i=Math.max(0,Math.min(2,i))
    const centre=axis==="x"?200:122
    return (pins[i]![axis]-centre)*ratios[i]!/(ratios[i]!-1)
  }
  const t = Math.max(0,Math.min(1,.5+offset/1.65))
  function axis(key:keyof Pt) {
    const a=fixed(k-1,key), b=fixed(k,key)
    return (a+(b-a)*t*t*(3-2*t))*(1-scale)
  }
  const result:Pose[]=[]
  result[k]={x:200+axis("x"),y:122+axis("y"),scale}
  for(let i=k-1;i>=0;i--) {
    const p=result[i+1]!, a=pins[i]!
    result[i]={x:p.x+(a.x-200)*p.scale,y:p.y+(a.y-122)*p.scale,scale:p.scale/ratios[i]!}
  }
  for(let i=k;i<3;i++) {
    const p=result[i]!, a=pins[i]!, s=p.scale*ratios[i]!
    result[i+1]={x:p.x-(a.x-200)*s,y:p.y-(a.y-122)*s,scale:s}
  }
  return [result[0]!,result[1]!,result[2]!,result[3]!]
}

// One spring carries every zoom. A new destination only moves its anchor:
// position and velocity carry through. A long trip gets a softer spring.
const damping=.86, ring=Math.sqrt(1-damping*damping)
export function flight(from:number, velocity:number, to:number) {
  const offset=from-to, far=stops[3]!, near=far-stops[2]!
  const rate=19-6*Math.max(0,Math.min(1,(Math.abs(offset)-near)/(far-near)))
  const decay=damping*rate, turn=ring*rate
  const swing=(velocity+decay*offset)/turn
  const duration=Math.log(Math.max(1.01,Math.hypot(offset,swing)/.0012))/decay
  function sample(time:number) {
    if(time>=duration) return {x:to,v:0}
    if(time<=0) return {x:from,v:velocity}
    const a=Math.exp(-decay*time), c=Math.cos(turn*time), s=Math.sin(turn*time)
    return {x:to+a*(offset*c+swing*s),v:a*((swing*turn-decay*offset)*c-(offset*turn+decay*swing)*s)}
  }
  return {sample,duration}
}
