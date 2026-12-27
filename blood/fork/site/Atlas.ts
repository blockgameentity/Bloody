import {seed, tau, unit} from "./Halftone"
import {anglePerChart, charts, radius, stars, turn, type Point, type Pose, type Pt} from "./Sky"
import type {Scene} from "./Planets"

const cos=Math.cos(.23), sin=Math.sin(.23)
export function tilt(x:number,y:number) {
  return {x:x*cos+y*sin,y:y*cos-x*sin}
}
const random=seed(91)
const dust=Array.from({length:3800},(_,i)=>{
  const a=random()*tau
  const y=i<760 ? 2*random()-1 : .38*Math.sin(a+.8)+.4*(random()+random()+random()-1.5)
  const w=Math.sqrt(1-y*y)*radius
  return {x:w*Math.sin(a),y:y*radius,z:w*Math.cos(a),size:random()**6}
})
export const beacons=charts.map(chart=>chart.dots.reduce((best,p,i)=>p[2]>chart.dots[best]![2]?i:best,0))

export function atlas(step:number,index:number) {
  const angle=step*anglePerChart, sine=Math.sin(angle), cosine=Math.cos(angle)
  const view=stars.map(points=>points.map(p=>turn(p,sine,cosine)))
  const beacon=view[index]![beacons[index]!]!, pin=tilt(beacon.x,beacon.y)
  return {angle, sine, cosine, view, beacon, anchor:{x:200+pin.x,y:122+pin.y}}
}

export type AtlasMap=ReturnType<typeof atlas>

export function horizon(a:Point,b:Point) {
  if(a.z>=0) return a
  const t=a.z/(a.z-b.z)
  const x=a.x+(b.x-a.x)*t, y=a.y+(b.y-a.y)*t
  const s=radius/Math.hypot(x,y)
  return {x:x*s,y:y*s}
}

export function globe(scene:Scene, p:Pose, map:AtlasMap, diskScale:number) {
  const {scale:s}=p, r=radius*s
  function project(x:number,y:number) {
    const q=tilt(x,y)
    return {x:p.x+s*q.x,y:p.y+s*q.y}
  }
  function point(q:Pt) { return project(q.x,q.y) }
  scene.add(2,p.x,p.y,r+2,r+2,r)
  const detail=1/(s**.54*(1+(s/10)**4))
  for(let j=0;j<120;j++) {
    const a=j*tau/120, tick=j%10===0?11:j%5===0?8:5
    const at=(n:number)=>({x:p.x+n*Math.sin(a),y:p.y+n*Math.cos(a)})
    scene.line(at(r+3*s),at(r+tick*s),.42,.52)
  }
  for(let i=1;i<8;i++) {
    const a=i*tau/16, y=radius*Math.cos(a), dx=radius*Math.sin(a)
    scene.line(project(-dx,y),project(dx,y),.34,.27*detail)
  }
  for(let i=0;i<16;i++) {
    const a=i*tau/16-map.angle
    if(Math.cos(a)<0) continue
    const w=radius*Math.sin(a)
    let prev=project(0,-radius)
    for(let j=1;j<=72;j++) {
      const t=j*tau/144, next=project(w*Math.sin(t),-radius*Math.cos(t))
      scene.line(prev,next,.34,.27*detail)
      prev=next
    }
  }
  for(const star of dust) {
    const z=star.z*map.cosine+star.x*map.sine
    if(z<=0) continue
    const q=project(star.x*map.cosine-star.z*map.sine,star.y)
    scene.dot(q.x,q.y,1.12+star.size*.71,(.255+star.size*.225)*unit(z/42)*detail)
  }
  // A ring around the catalogue entry is also the boundary of the
  // magnified field. Links terminate on its circumference at every scale.
  const reach=9.8*s
  function rim(a:Pt,b:Pt) {
    const t=Math.min(.49,reach/Math.hypot(b.x-a.x,b.y-a.y))
    return {x:a.x+(b.x-a.x)*t,y:a.y+(b.y-a.y)*t}
  }
  function reticle(pin:Pt,ink:number) {
    const at=(a:number,d:number)=>({x:pin.x+d*Math.cos(a),y:pin.y+d*Math.sin(a)})
    const n=144
    for(let j=0;j<n;j++) {
      const angle=j*tau/n, q=at(angle,reach)
      scene.line(q,at((j+1)*tau/n,reach),.37,ink)
      const tick=j%36===0 ? 1.6 : j%9===0 ? .85 : .32
      scene.line(q,at(angle,reach+tick*s),.3,ink)
    }
  }
  charts.forEach((chart,i)=>{
    const opacity=unit((Math.cos(map.angle-i*anglePerChart)+.28)*1.65)
    if(!opacity) return
    const points=map.view[i]!
    const mark=points[beacons[i]!]!
    if(mark.z>0) reticle(point(mark),.48*opacity*unit(mark.z/32))
    for(const ink of [0,-1]) for(const path of chart.paths) for(let j=1;j<path.length;j++) {
      const a=points[path[j-1]!]!, b=points[path[j]!]!
      if(a.z<=0 && b.z<=0) continue
      const strength=opacity*unit(Math.max(a.z,b.z)/16)
      const u=point(horizon(a,b)),v=point(horizon(b,a))
      if(strength>.01) scene.line(a===mark?rim(u,v):u,b===mark?rim(v,u):v,(ink?1.12:2.5)*strength,ink*strength)
    }
    points.forEach((v,j)=>{
      if(v.z<=0) return
      const q=point(v)
      const light=opacity*unit(v.z/32)
      const size=chart.dots[j]![2]*.7
      if(v===mark) scene.star(q.x,q.y,size*.85,light/(1+(diskScale*12)**4))
      else scene.star(q.x,q.y,size,light)
    })
  })
}
