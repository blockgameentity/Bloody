import type {AirlockSound} from "./AirlockSound"
import {subscribeSfx} from "./bloodSfx"
import {advance} from "./Spring"
import {disc, KAWAII, kawaiiFace, kawaiiHeart, kawaiiNote, kawaiiSparkle, tau, type FaceMood} from "./Halftone"
import {isKawaii, REST_DANCE, sampleDance, subscribeKawaii, type DanceFrame} from "./Dance"

export type Frame = {inner:number,outer:number,blocked:boolean}
type Context = CanvasRenderingContext2D
const paper="#f4f1e9", red="#ff4057", dark="#0d0d0d"
const mid=137, shell=83, room=57, throat=32, collar=15, pitch=1.6
const smooth=(t:number)=>t<=0?0:t>=1?1:t*t*(3-2*t)
const mix=(a:number,b:number,t:number)=>a+(b-a)*t
const clamp=(x:number,lo:number,hi:number)=>x<lo?lo:x>hi?hi:x
const bell=(n:number)=>Math.exp(-n*n)
function random(seed:number) {
  return ()=> (seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296
}

export function geometry(width:number){
  const inner=Math.round(.31*width), outer=Math.round(.66*width)
  const radius=width<500?45:67
  return {width,height:268,inner,outer,radius,cx:width-radius-6,cy:-36}
}
type Ship=ReturnType<typeof geometry>

// A single staggered screen in page space. Even the grain stays put when
// a surface passes underneath it.
function dot(c:Context,x:number,y:number,tone:number){
  if(tone<.015)return
  let h=Math.imul(Math.round(x*2/pitch),73856093)^Math.imul(Math.round(y/pitch),19349663)
  h=Math.imul(h^(h>>>16),0x45d9f3b)
  tone*=1+.16*h/2147483648
  const size=pitch*Math.min(1.12,Math.sqrt(tone))
  c.globalAlpha=Math.min(1,tone*3)
  c.fillRect(x-size/2,y-size/2,size,size)
}

const sun=(x:number,y:number,z:number)=>-x*.8-y*.42+z*.24

function print(width:number,height:number,light:(x:number,y:number)=>number){
  const plate=document.createElement("canvas")
  plate.width=width*3; plate.height=height*3
  const c=plate.getContext("2d")!
  c.scale(3,3)
  c.fillStyle=paper
  for(let row=0;row*pitch<height;row++){
    const y=row*pitch
    for(let x=(row%2)*pitch/2;x<width;x+=pitch){
      dot(c,x,y,light(x,y))
    }
  }
  return plate
}

function moon(radius:number){
  const rand=random(83)
  const bowls=Array.from({length:85},()=>{
    const x=rand()*2-1,y=rand()*2-1,r=.022+.14*rand()**4
    return {x,y,r,z:Math.sqrt(Math.max(0,1-x*x-y*y))}
  })
  return (x:number,y:number)=>{
    x/=radius; y/=radius
    const r=x*x+y*y
    if(r>=1)return 0
    const z=Math.sqrt(1-r)
    const l=sun(x,y,z)
    let relief=0
    for(const b of bowls){
      if(Math.abs(x-b.x)>1.5*b.r) continue
      const d=Math.hypot(x-b.x,y-b.y,z-b.z)/b.r
      if(d>1.5)continue
      const slope=((x-b.x)*.8+(y-b.y)*.42-(z-b.z)*.24)/b.r
      relief+=slope*(bell((d-.75)*4)-bell((d-1.08)*8))*.75-.14*smooth((1-d)*6)
    }
    const ridges=Math.sin(19*x+12*z+Math.sin(y*9)*3)*Math.sin(8*y+4*z)
    return smooth((l+.15)*4)*(.12+.53*l+.12*ridges+relief+.65*bell(z*3))
  }
}

function moonPlate(radius:number){
  const pad=4, s=Math.ceil((radius+pad)*2), planet=moon(radius)
  const plate=print(s,s,(x,y)=>planet(x-s/2,y-s/2))
  return {plate,half:s/2}
}

function kawaiiMoonPlate(radius:number){
  const pad=6, s=Math.ceil((radius+pad)*2), sc=3
  const plate=document.createElement("canvas")
  plate.width=s*sc; plate.height=s*sc
  const c=plate.getContext("2d")!
  c.scale(sc,sc); c.translate(s/2,s/2)
  const g=c.createRadialGradient(-radius*.28,-radius*.3,radius*.08,0,0,radius)
  g.addColorStop(0,"#fffbf0"); g.addColorStop(.58,"#fce6e8"); g.addColorStop(1,"#d2a9d6")
  c.fillStyle=g; disc(c,0,0,radius)
  c.save(); c.beginPath(); c.arc(0,0,radius,0,tau); c.clip()
  for(const [cx,cy,cr] of [[-.38,-.26,.2],[-.24,.46,.11],[.42,.3,.13],[-.52,.16,.08]] as const){
    c.fillStyle="rgba(182,138,188,0.42)"; disc(c,cx*radius,cy*radius,cr*radius)
  }
  c.strokeStyle="rgba(255,255,255,0.72)"; c.lineWidth=4.5; c.lineCap="round"
  c.beginPath(); c.arc(0,0,radius*.84,Math.PI*1.12,Math.PI*1.48); c.stroke()
  c.restore()
  c.strokeStyle=KAWAII.cocoa; c.lineWidth=2.6
  c.beginPath(); c.arc(0,0,radius,0,tau); c.stroke()
  return {plate,half:s/2}
}

// The two bulkheads are cut into the same inner and outer skins. The
// chamfers meet a short straight throat, the exact width of the sliding seal.
function hull({width,height,inner,outer}:Ship){
  return print(width,height,(x,y)=>{
    y-=mid
    if(x>outer+collar)return 0
    const d=Math.min(Math.abs(x-inner),Math.abs(x-outer)), h=Math.abs(y)
    const edge=throat+Math.min(room-throat,Math.max(0,d-collar))
    const fade=smooth(x/48)
    if(h>shell)return 0
    const mount=Math.hypot((x-inner*.24)/7,(y-room)/6)
    if(mount<1)return mount<.38 ? .08:.28+.85*bell((mount-.65)*6)*(.55-(y-room)*.08)
    if(h<edge){
      if(x>outer)return 0
      const lamp=bell((x-inner*.46)/29)+bell((x-(inner+outer)/2)/29)
      const back=.041+.095*bell((room-h)/11)+lamp*.31*Math.exp(-(y+room)/36)
      return fade*back*smooth((edge-h)/12)
    }
    const bevel=h-edge, rim=shell-h, top=y<0
    let l=top ? .36+.51*bell((rim-7)/6):.12+.28*bell((rim-17)/6)
    if(d<collar+room-throat){
      l*=.52+.68*bell((d-7)/5)
      if(d>12&&d<16)l*=.22
      if(d<3)l*=.4
      if(d>17&&bevel<5)l=top ? .26:.82
      const pin=Math.hypot(d-8,h-69)
      if(pin<3)l=pin<1.4?.92:.04
    }else{
      const span=x<inner?inner:outer-inner
      const u=(d-(collar+room-throat))/(span/Math.round(span/52))
      if(Math.abs(u-Math.round(u))<.024)l*=.18
      if(rim>13&&rim<16)l*=.35
      if(bevel<7)l=bevel<3?.76:.09
    }
    if(rim<2)l=top ? .96:.46
    if(bevel<2)l=.95
    return l*fade
  })
}

function kawaiiHull({width,height,inner,outer}:Ship){
  const sc=3, plate=document.createElement("canvas")
  plate.width=width*sc; plate.height=height*sc
  const c=plate.getContext("2d")!
  c.scale(sc,sc); c.translate(0,mid)
  const right=outer+collar

  // Cozy plum-lavender cabin & airlock interior wall
  const edgeAt=(x:number)=>{
    const d=Math.min(Math.abs(x-inner),Math.abs(x-outer))
    return throat+Math.min(room-throat,Math.max(0,d-collar))
  }
  const traceWall=(side:number)=>{
    c.beginPath()
    c.moveTo(0,side*shell)
    c.lineTo(right-6,side*shell)
    c.quadraticCurveTo(right,side*shell,right,side*(shell-6))
    for(let x=right;x>=0;x-=2) c.lineTo(x,side*edgeAt(x))
    c.closePath()
  }

  // Interior backdrop
  c.save()
  c.beginPath()
  for(let x=0;x<=outer;x+=2) { if(x===0) c.moveTo(x,-edgeAt(x)); else c.lineTo(x,-edgeAt(x)) }
  for(let x=outer;x>=0;x-=2) c.lineTo(x,edgeAt(x))
  c.closePath()
  const bg=c.createLinearGradient(0,-room,0,room)
  bg.addColorStop(0,"#3e2b58"); bg.addColorStop(.5,"#2a1c40"); bg.addColorStop(1,"#3a2550")
  c.fillStyle=bg; c.fill()
  // Soft warm peach-pink ceiling glow lamps
  for(const lx of [inner*.46,(inner+outer)/2]){
    const lg=c.createRadialGradient(lx,-room+2,2,lx,-room+8,48)
    lg.addColorStop(0,"rgba(255,230,206,0.45)"); lg.addColorStop(.5,"rgba(255,168,204,0.16)"); lg.addColorStop(1,"rgba(255,168,204,0)")
    c.fillStyle=lg; disc(c,lx,-room+8,48)
    c.fillStyle=KAWAII.butter; c.beginPath(); c.roundRect(lx-12,-room+1,24,4,2); c.fill()
  }
  // Subtle polka-dot wallpaper shimmer inside cabin
  c.fillStyle="rgba(255,212,232,0.08)"
  for(let y=-room+18;y<room-12;y+=16) for(let x=14;x<outer-14;x+=18){
    disc(c,x+((y/16)&1)*9,y,1.4)
  }
  c.restore()

  // Top & bottom plush pastel-lavender bulkhead shells
  for(const side of [-1,1]){
    traceWall(side)
    const wg=c.createLinearGradient(0,side*throat,0,side*shell)
    wg.addColorStop(0,side<0?"#e2d0ff":"#b08dd1")
    wg.addColorStop(.4,side<0?"#bfa0e8":"#8a66ad")
    wg.addColorStop(1,side<0?"#9170be":"#694a8c")
    c.fillStyle=wg; c.fill()
    c.strokeStyle=KAWAII.cocoa; c.lineWidth=2.4; c.lineJoin="round"; c.stroke()

    // Soft glossy inner & outer rim highlights
    c.strokeStyle=side<0?"rgba(255,243,236,0.72)":"rgba(255,214,230,0.42)"
    c.lineWidth=1.8; c.lineCap="round"
    c.beginPath(); c.moveTo(0,side*(shell-3)); c.lineTo(right-7,side*(shell-3)); c.stroke()
    c.beginPath()
    for(let x=0;x<=right-3;x+=3){ const y=side*(edgeAt(x)+3); if(x===0) c.moveTo(x,y); else c.lineTo(x,y) }
    c.stroke()

    // Cute butter-gold & pink rivet studs at bulkhead shoulders
    for(const door of [inner,outer]){
      for(const dx of [-8,8]){
        c.fillStyle=KAWAII.cocoa; disc(c,door+dx,side*69,3.6)
        c.fillStyle=KAWAII.gold; disc(c,door+dx,side*69,2.4)
        c.fillStyle="#fff"; disc(c,door+dx-.7,side*69-.7,.8)
      }
      // Pastel collar trim band
      c.fillStyle="rgba(255,147,174,0.22)"
      c.fillRect(door-collar,side*(throat+4),collar*2,side*(shell-throat-9))
    }
    // Cute little panel seams
    c.strokeStyle="rgba(42,22,38,0.28)"; c.lineWidth=1.2
    for(let x=48;x<right-36;x+=52){
      if(Math.abs(x-inner)<collar+26||Math.abs(x-outer)<collar+26) continue
      c.beginPath(); c.moveTo(x,side*(room+5)); c.lineTo(x,side*(shell-5)); c.stroke()
    }
  }

  // Cute tether anchor heart clasp on cabin floor
  kawaiiHeart(c,inner*.24,room-1,5.5,KAWAII.gold,KAWAII.cocoa)
  kawaiiSparkle(c,inner*.24-11,room-7,3.4,KAWAII.pinkSoft)
  kawaiiSparkle(c,(inner+outer)/2,room-8,3.0,KAWAII.gold)

  // Single-pass fade on the left edge (two destination-in rects would erase each other)
  c.globalCompositeOperation="destination-in"
  const mask=c.createLinearGradient(0,0,54,0)
  mask.addColorStop(0,"rgba(0,0,0,0)"); mask.addColorStop(1,"rgba(0,0,0,1)")
  c.fillStyle=mask; c.fillRect(0,-mid,width,height)
  c.globalCompositeOperation="source-over"
  return plate
}

export function streamline(g:Ship,x:number,inner:number,outer:number){
  const a=Math.abs(x-g.inner)-collar, b=Math.abs(x-g.outer)-collar
  const out=Math.max(0,x-g.outer-collar)
  return (room-5)
    *mix((throat-4)*inner/(room-5),1,smooth(a/47))
    *mix((throat-4)*outer/(room-5),1,smooth(b/54))
    +.23*out*smooth(out/40)
}

const clearance=collar+36
const rest=(g:Ship,a:number,jet=0)=>mix(g.inner*(.48+.14*a),g.outer-clearance-5,jet)

export function column(g:Ship,a:number,b:number){
  const jet=a*b
  const length=mix(mix(g.inner,g.outer,a)-collar-5,g.width,jet)
  const x=rest(g,a,jet)
  return {inner:1-(1-a)**3,outer:1-(1-b)**3,length,x,jet,spread:a}
}
type Column=ReturnType<typeof column>

function gas(g:Ship){
  const rand=random(11)
  const grains=Array.from({length:Math.round(g.width*1.25)},(_,i)=>({
    u:rand(),y:rand()*2-1,speed:.37+rand()*.48,
    size:.84+rand()**3*1.36,phase:rand()*Math.PI*2,hot:rand()<.46,heart:i%29===0,
  }))
  return (c:Context,t:number,flow:number,{inner,outer,length,jet}:Column,kawaii:boolean,dance:Readonly<DanceFrame>)=>{
    c.lineCap="round"
    const dg=dance.active?dance.gain:0
    const step=kawaii?2:1
    for(let idx=0;idx<grains.length;idx+=step){
      const p=grains[idx]!
      const u=(p.u+flow*p.speed)%1
      const x=u*length+(3+dg*3.5)*Math.sin(t*1.4+p.phase)
      const out=x-g.outer-collar
      const v=p.y*.91+(.085+dg*.06)*Math.sin(t*(.6+p.speed)+p.phase+x*.017)
      const y=v*streamline(g,x,inner,outer)
      const shade=smooth((Math.hypot(x-g.cx,y-g.cy)-g.radius-3)/16)
      const alpha=shade*smooth(u*length/36)*smooth((1-u)*length/16)
        *smooth((g.width-x)/(.23*g.width))*(1-.5*smooth(out/180))
      const speed=jet*p.speed
      if(kawaii){
        const col=p.hot?(p.heart?KAWAII.pinkHot:KAWAII.pinkSoft):KAWAII.cream
        c.globalAlpha=alpha*(.42+.6*p.speed)*(p.hot?.28+.72*jet:.85)
        if(p.heart && (jet>.15||dg>.25)){
          kawaiiHeart(c,x,y,2.3+p.size*.8,col)
        } else {
          c.fillStyle=col
          disc(c,x,y,p.size*.85)
        }
        if(speed>.001){
          const tail=x-speed*12
          c.strokeStyle=col; c.lineWidth=p.size*.8
          c.globalAlpha*=.65*speed
          c.beginPath(); c.moveTo(x,y); c.lineTo(tail,v*streamline(g,tail,inner,outer)); c.stroke()
        }
      } else {
        c.fillStyle=p.hot?red:paper
        c.globalAlpha=alpha*(.36+.68*p.speed)*(p.hot ? .17+.83*jet:1)
        const size=p.size*(1+dg*dance.kick*.22)
        c.fillRect(x-size/2,y-size/2,size,size)
        if(speed>.001){
          const tail=x-speed*13
          c.strokeStyle=c.fillStyle
          c.lineWidth=size*.74
          c.globalAlpha*=.72*speed
          c.beginPath()
          c.moveTo(x,y); c.lineTo(tail,v*streamline(g,tail,inner,outer)); c.stroke()
        }
      }
    }
    c.globalAlpha=1
  }
}

type Body={x:number,y:number,vx:number,vy:number,roll:number,spin:number,lag:number,lagRate:number,tuck:number}
type Strike={x:number,y:number,nx:number,ny:number,speed:number,time:number}
type Part=(ax:number,ay:number,bx:number,by:number,z:number,r:number,material?:"cloth"|"rubber"|"pack"|"helmet")=>void

// Four escalating, joyful dance routines with anticipation, snappy holds and follow-through.
interface LimbPose {
  lSwing:number; lBend:number; lKick:number; lShin:number
  rSwing:number; rBend:number; rKick:number; rShin:number
  roll:number; headDx:number; headDy:number; torsoDy:number; hipDx:number
  bodyX:number; bodyY:number; blend:number
}

function altWave(beatPos:number, sharp:number){
  const th=Math.tanh(sharp)
  return Math.tanh(Math.sin(beatPos*Math.PI)*sharp)/th
}

function computeDancePose(d:Readonly<DanceFrame>): LimbPose | null {
  if(!d.active) return null
  const amt=d.amount, inten=d.intensity, g=d.gain
  const pep=d.kawaii?1.12:1
  const sharp=1.7+1.7*inten
  const alt=altWave(d.beatPos, sharp)
  const altLag=altWave(d.beatPos-0.11, sharp*0.92)
  // Smooth anticipation dip peaking shortly before each beat hit.
  const pre=Math.sin((d.beatPos+0.13)*Math.PI)
  const dip=Math.exp(-(pre*pre)/0.075)
  const hop=d.bounce
  const pump=0.5+0.5*Math.tanh(Math.sin(d.beatPos*Math.PI*2-0.28)*2.0)/Math.tanh(2.0)

  const evalRoutine=(s:number)=>{
    // A: zero-G head nod & chill step
    const aSw=0.84+s*alt*0.62+hop*0.22
    const aBd=aSw+0.88+s*altLag*0.44
    const aKk=0.32+Math.max(0,s*alt)*0.48+dip*0.2
    const aSh=aKk-0.38-dip*0.42

    // B: bold Saturday Night Fever disco point (skyward arm + sharp hand on hip)
    const up=Math.max(0,s*alt), dn=Math.max(0,-s*alt)
    const bSw=1.12+up*1.52+dn*0.24+d.kick*0.22*up
    const bBd=0.5+up*2.18-dn*1.38+s*altLag*0.22
    const bKk=0.22+dn*0.78-up*0.08+dip*0.26
    const bSh=bKk-0.28-dn*0.18-dip*0.48+s*altLag*0.24

    // C: double-arm chorus sway (both arms soaring high overhead waving together)
    const cSw=2.42+s*alt*0.58+d.kick*0.28
    const cBd=cSw+s*altLag*0.66-0.08
    const cKk=0.46+Math.abs(alt)*0.52+(s*alt>0?0.34:-0.12)
    const cSh=cKk-0.18-s*altLag*0.48

    // D: giant X star-jump & tight crouch rave
    const dSw=mix(0.54,2.52,pump)+d.kick*0.22*pump+s*alt*0.22
    const dBd=mix(-0.48,2.62,pump)+s*altLag*0.24
    const dKk=mix(0.14,1.26,pump)+Math.max(0,s*alt)*0.3
    const dSh=mix(-0.56,1.16,pump)+s*altLag*0.24

    const wB=smooth((inten-0.32)/0.16)
    const wC=smooth((inten-0.56)/0.16)
    const wD=smooth((inten-0.78)/0.14)
    // In the finale, alternate between star-jumps (D) and wild disco points (B) every 4 beats.
    const finaleMix=smooth(Math.sin(d.beatPos*Math.PI*0.25)*2.6+0.5)
    const finSw=mix(bSw+0.12*up,dSw,finaleMix)
    const finBd=mix(bBd+0.1*up,dBd,finaleMix)
    const finKk=mix(bKk+0.12*dn,dKk,finaleMix)
    const finSh=mix(bSh,dSh,finaleMix)

    const sw=mix(mix(mix(aSw,bSw,wB),cSw,wC),finSw,wD)
    const bd=mix(mix(mix(aBd,bBd,wB),cBd,wC),finBd,wD)
    const kk=mix(mix(mix(aKk,bKk,wB),cKk,wC),finKk,wD)
    const sh=mix(mix(mix(aSh,bSh,wB),cSh,wC),finSh,wD)
    return {sw,bd,kk,sh}
  }

  const L=evalRoutine(-1), R=evalRoutine(1)
  const wB=smooth((inten-0.32)/0.16), wC=smooth((inten-0.56)/0.16), wD=smooth((inten-0.78)/0.14)
  const rollBase=mix(mix(mix(-alt*0.16,-alt*0.28,wB),alt*0.28,wC),alt*0.32+d.snare*d.parity*0.16,wD)
  const headLag=Math.sin((d.beatPos-0.08)*Math.PI)
  const headDy=(d.kick*(3.2+3.8*g)-dip*1.2+Math.abs(headLag)*1.0*g)*pep
  const headDx=alt*(1.6+2.6*g)*pep
  const torsoDy=(dip*(2.8+3.4*g)-hop*(2.2+3.2*g))*pep
  const hipDx=alt*(1.8+3.6*g)*pep
  const bodyY=(dip*(3.2+5.8*g)-hop*(4.8+14.5*g))*pep
  const bodyX=alt*(3.2+12.5*g)*pep
  const blend=smooth(amt*1.35)*(0.78+0.22*g)

  return {
    lSwing:L.sw, lBend:L.bd, lKick:L.kk, lShin:L.sh,
    rSwing:R.sw, rBend:R.bd, rKick:R.kk, rShin:R.sh,
    roll:rollBase*pep, headDx, headDy, torsoDy, hipDx, bodyX, bodyY, blend,
  }
}

function rig({tuck,lag}:Body,t:number,jet:number,part:Part,pose?:LimbPose|null){
  const b=pose?.blend??0
  const td=b?(pose!.torsoDy*b):0
  const hx=b?(pose!.hipDx*b):0
  const hdx=b?(pose!.headDx*b):0
  const hdy=b?(pose!.headDy*b):0
  const effTuck=tuck*(1-b*0.92)
  part(-12+hx*.3,-11+td,-12+hx*.3,5+td,-5,6.4,"pack")
  part(-15+hx*.3,-12+td,-15+hx*.3,4+td,-3,3.3,"pack")
  part(0,-4+td,hx*.6,6+td,0,10)
  part(-6,-8+td,6,-8+td,6,3.1,"pack")
  part(-2,-1+td,5,-1+td,9,4,"pack")
  part(-4+hx*.6,6+td,6+hx*.6,6+td,8,1.8,"rubber")
  part(1+hdx,-19+td+hdy,1+hdx,-19+td+hdy,2,12.4,"helmet")
  for(const s of [-1,1]){
    const wave=Math.sin(t*1.25+s)
    let kick=.29+.14*wave+.37*jet*Math.sin(t*4.4+s)-.24*effTuck+s*.53*lag
    let shin=kick-.24+.24*jet*Math.sin(t*4+s)+s*.85*lag
    let swing=mix(.78+.16*wave+jet*(.23+.46*Math.sin(t*5+s))+s*.72*lag,.58,effTuck)
    let bend=mix(swing+.38*s+.25*Math.sin(t*1.3-s)+jet*.68*Math.cos(t*5+s)+s*.63*lag,-.3,effTuck)
    if(b>0&&pose){
      const dSw=s<0?pose.lSwing:pose.rSwing
      const dBd=s<0?pose.lBend:pose.rBend
      const dKk=s<0?pose.lKick:pose.rKick
      const dSh=s<0?pose.lShin:pose.rShin
      swing=mix(swing,dSw,b)
      bend=mix(bend,dBd,b)
      kick=mix(kick,dKk,b)
      shin=mix(shin,dSh,b)
    }
    const reach=1+0.2*b
    const hipX=s*(5+1.2*b)+hx*.65, hipY=8+td
    const knee=hipX+s*10*reach*Math.sin(kick), ky=hipY+10*reach*Math.cos(kick)
    const foot=knee+8*reach*s*Math.sin(shin), heel=ky+(8*reach-4*effTuck)*Math.cos(shin)
    part(hipX,hipY,knee,ky,0,5.35)
    part(knee,ky,foot,heel,1,4.7)
    part(foot,heel,foot+3.5,heel+1,3,4.5,"rubber")
    const shX=s*(9+1.2*b), shY=-5+td
    const elbow=shX+s*9*reach*Math.sin(swing), ey=shY+9*reach*Math.cos(swing)
    const hand=elbow+s*9*reach*Math.sin(bend), hy=ey+9*reach*Math.cos(bend)
    part(shX,shY,elbow,ey,-s*3,5.2)
    part(elbow,ey,hand,hy,1-s*2,4.5)
    part(hand,hy,hand+3*s*Math.sin(bend),hy+3*Math.cos(bend),4,3.85,"rubber")
  }
}

function contact(g:Ship,b:Body,t:number,jet:number){
  const cos=Math.cos(b.roll),sin=Math.sin(b.roll)
  let depth=0,nx=0,ny=0,x=0,y=0
  rig(b,t,jet,(ax,ay,bx,by,_,radius)=>{
    const n=Math.max(1,Math.ceil(Math.hypot(bx-ax,by-ay)/3)),r=radius+.34
    for(let i=0;i<=n;i++){
      const u=mix(ax,bx,i/n),v=mix(ay,by,i/n)
      const px=b.x+u*cos-v*sin,py=b.y+u*sin+v*cos
      const door=px<(g.inner+g.outer)/2?g.inner:g.outer
      const d=Math.abs(px-door)-collar
      const slope=Math.min(Math.SQRT1_2,Math.max(0,d/r))
      const rise=Math.sqrt(1-slope*slope)
      const lip=throat+Math.max(0,d-r*slope)-r*rise
      const edge=Math.min(room-r,lip)
      const overlap=Math.abs(py)-edge
      if(overlap<=depth)continue
      depth=overlap
      nx=lip<room-r?Math.sign(px-door)*slope:0
      ny=-Math.sign(py)*(lip<room-r?rise:1)
      x=px-r*nx; y=Math.sign(py)*edge-r*ny
    }
  })
  if(depth>1e-6)return {x,y,nx,ny,depth}
}

const dt=1/240
function flight(g:Ship,hit:(s:Strike)=>void){
  const b:Body={x:rest(g,0),y:0,vx:0,vy:0,roll:.28,spin:0,lag:0,lagRate:0,tuck:0}
  let age=0
  function settle({x,spread,jet}:Column){
    Object.assign(b,{x,y:4*spread-8*jet,roll:.28+.99*jet,vx:0,vy:0,spin:0,lag:0,lagRate:0,tuck:0})
    age=0
  }
  function step(t:number,{jet}:Column,spread:number){
    const wind=smooth((b.x-g.inner-15)/42)*jet
    age=wind>.05?age+dt:0
    const gust=Math.exp(-.84*age)
    const drift=5*Math.sin(3.7*age)-16*bell((age-.96)*4)
    const x=rest(g,spread,jet)+mix(3*Math.sin(t*1.8),drift,jet)
    const ax=112*(x-b.x)-19*b.vx
    b.vx+=dt*ax
    b.x+=dt*b.vx
    const limit=g.outer-clearance
    if(b.x>limit){b.x=limit;b.vx=-Math.abs(b.vx)*.35}
    b.tuck=smooth((58-Math.abs(b.x-g.inner))/32)
    const wave=16*Math.sin(4.3*age)+12*Math.sin(6.7*age+.4)
    const y=mix(5*Math.sin(t*1.2)+4*spread,-4+wave,wind)*(1-b.tuck)
    const blast=wind*gust
    const force=blast*(3700*Math.cos(10*age)-1200*Math.sin(5*age))
    const ay=mix(110,39,wind)*(y-b.y)-mix(19,3.4,wind)*b.vy+force
    b.vy+=dt*ay
    b.y+=dt*b.vy
    const aim=mix(.28+.14*Math.sin(t*1.3),1.27+.35*Math.sin(3.1*age),Math.max(b.tuck,wind))
    const turn=aim-b.roll
    const twist=Math.atan2(Math.sin(turn),Math.cos(turn))
    b.spin+=dt*(mix(90,18,wind)*twist-mix(17,4,wind)*b.spin+blast*90)
    b.roll+=dt*b.spin
    const across=ax*Math.cos(b.roll)+ay*Math.sin(b.roll)
    b.lagRate+=dt*(115*(.059*b.spin-b.lag)-14*b.lagRate-.009*across)
    b.lag+=dt*b.lagRate
    for(let i=0;i<4;i++){
      const p=contact(g,b,t,jet)
      if(!p)break
      const {x,y,nx,ny,depth}=p
      const arm=(x-b.x)*ny-(y-b.y)*nx
      const speed=-(nx*b.vx+ny*b.vy+arm*b.spin)
      b.x+=depth*Math.abs(ny)*nx
      b.y+=depth*Math.abs(ny)*ny
      if(speed<=0)continue
      const bounce=speed>48
      const impulse=(bounce?1.62:1)*speed/(1+arm*arm/450)
      b.vx+=impulse*nx
      b.vy+=impulse*ny
      b.spin+=impulse*arm/450
      b.lagRate-=.014*impulse*(nx*Math.cos(b.roll)+ny*Math.sin(b.roll))
      if(bounce)hit({x,y,nx,ny,speed,time:t})
    }
  }
  return {body:b,step,settle}
}

const flash=.16
function spark(c:Context,s:Strike,t:number,kawaii:boolean){
  const age=(t-s.time)/flash
  const angle=Math.atan2(s.ny,s.nx), size=10+14*Math.min(1,s.speed/310)
  const rand=random(Math.round(s.x*53))
  if(kawaii){
    const fade=smooth((1-age)*1.6)
    for(let i=0;i<7;i++){
      const a=angle+(i-3)*.48+(rand()-.5)*.3
      const dist=size*(.35+.75*age)*(.7+.5*rand())
      const sx=s.x+Math.cos(a)*dist, sy=s.y+Math.sin(a)*dist
      c.globalAlpha=fade
      if(i%3===0) kawaiiHeart(c,sx,sy,3.2*fade,KAWAII.pinkHot)
      else kawaiiSparkle(c,sx,sy,4.2*fade,KAWAII.gold)
    }
    c.globalAlpha=1
    return
  }
  for(let ray=-3;ray<=3;ray++){
    const a=angle+.48*ray+.24*(rand()-.5)
    const reach=size*(.68+.46*rand())
    const head=reach*(.66+.62*age)
    for(let d=reach*age**1.5;d<head;d+=pitch*.75){
      const row=Math.round((mid+s.y+d*Math.sin(a))/pitch)
      const x=(Math.round((s.x+d*Math.cos(a))/pitch-(row&1)*.5)+(row&1)*.5)*pitch
      const tone=(1.8-d/head)*smooth((1-age)*1.7)
      c.fillStyle=d<3||ray===0?paper:red
      dot(c,x,row*pitch-mid,tone)
      if(d<head*.76)dot(c,x+pitch,row*pitch-mid,tone*.84)
    }
  }
  c.globalAlpha=1
}

function visualTransform(g:Ship,b:Body,jet:number,pose:LimbPose|null,d:Readonly<DanceFrame>){
  if(!pose||!d.active) return {x:b.x,y:b.y,roll:b.roll}
  const amt=d.amount
  const inDoor=smooth((30-Math.abs(b.x-g.inner))/18)
  const yLimit=mix(25,11,inDoor)
  // Wrap b.roll to [-pi, pi] and upright the suit so dance silhouettes read clearly even mid-tumble.
  const rawRoll=Math.atan2(Math.sin(b.roll),Math.cos(b.roll))
  const upright=mix(rawRoll,0.04*jet,amt*0.96)
  const roll=upright+pose.roll*amt
  const xRaw=b.x+pose.bodyX*amt*(1-inDoor*0.65)
  const x=clamp(xRaw,38,g.outer-collar-24)
  const yBase=mix(b.y,4,amt*0.84)
  const y=clamp(yBase+pose.bodyY*amt,-yLimit,yLimit)
  return {x,y,roll}
}

function drawTether(c:Context,g:Ship,jet:number,x:number,y:number,cos:number,sin:number,d:Readonly<DanceFrame>,kawaii:boolean){
  const anchor=g.inner*.24
  const whip=d.active?Math.sin((d.beatPos-0.18)*Math.PI)*(6+20*d.gain):0
  c.save()
  c.lineCap="round"
  if(kawaii){
    c.strokeStyle=KAWAII.cocoa; c.lineWidth=3.8
    c.beginPath(); c.moveTo(anchor,room-3)
    c.bezierCurveTo(anchor-18+jet*36,8+whip,anchor+24,48-53*jet-whip*.6,x-6*cos-6*sin,y-6*sin+6*cos)
    c.stroke()
    c.strokeStyle=KAWAII.pink; c.lineWidth=2.0
    c.stroke()
  } else {
    c.strokeStyle=red; c.lineWidth=1.65
    c.beginPath(); c.moveTo(anchor,room-3)
    c.bezierCurveTo(anchor-18+jet*36,8+whip,anchor+24,48-53*jet-whip*.6,x-6*cos-6*sin,y-6*sin+6*cos)
    c.stroke()
  }
  c.restore()
}

function drawDanceAccents(c:Context,x:number,y:number,d:Readonly<DanceFrame>,kawaii:boolean){
  if(!d.active||d.intensity<0.28) return
  const g=d.gain
  const a=smooth((d.intensity-0.25)/0.3)*d.amount
  const pulse=Math.pow(1-d.phase,1.6)
  const drift=d.phase*14*(0.5+0.8*g)
  const side=d.parity
  c.save()
  if(kawaii){
    c.globalAlpha=a*(0.45+0.55*pulse)
    kawaiiNote(c,x+side*(30+drift*.45),y-28-drift,5.5*(0.8+0.4*g),KAWAII.pinkSoft,side*0.25)
    if(d.intensity>0.48){
      kawaiiHeart(c,x-side*(28+drift*.3),y-22-drift*.8,4.6*(0.75+0.45*g),KAWAII.pink,KAWAII.cocoa,-side*0.2)
      kawaiiSparkle(c,x+side*34,y+6-drift*.4,5.8*(0.7+0.5*d.kick),KAWAII.gold)
    }
    if(d.intensity>0.74){
      kawaiiSparkle(c,x-side*35,y-6-drift*.6,5.2*(0.7+0.5*d.snare),KAWAII.sky)
      kawaiiHeart(c,x+side*12,y-40-drift*.7,4.2,KAWAII.gold,KAWAII.cocoa,side*0.15)
    }
  } else {
    if(d.intensity>0.38){
      const rr=20+d.phase*(22+20*g)
      c.globalAlpha=a*(1-d.phase)*(0.26+0.34*d.kick)
      c.strokeStyle=red; c.lineWidth=1.4; c.setLineDash([2.5,3.5])
      c.beginPath(); c.arc(x,y-2,rr,0,tau); c.stroke()
      c.setLineDash([])
    }
    // Crisp halftone-style 4-point beat sparks flanking the dancing astronaut.
    const drawSpark=(sx:number,sy:number,sz:number,col:string)=>{
      c.fillStyle=col
      c.fillRect(sx-sz,sy-0.7,sz*2,1.4)
      c.fillRect(sx-0.7,sy-sz,1.4,sz*2)
      c.fillRect(sx-1.2,sy-1.2,2.4,2.4)
    }
    c.globalAlpha=a*(0.3+0.7*pulse)
    drawSpark(x+side*(31+drift*.4),y-26-drift*.7,4+3.5*g,red)
    if(d.intensity>0.5){
      drawSpark(x-side*(30+drift*.3),y-20-drift*.5,3.5+3*g,paper)
    }
    if(d.intensity>0.76){
      drawSpark(x+side*35,y+8-drift*.3,3+2.8*d.kick,paper)
      drawSpark(x-side*14,y-39-drift*.6,3.2+2.5*d.snare,red)
    }
  }
  c.restore()
}

function drawKawaiiAstronaut(c:Context,t:number,jet:number,b:Body,x:number,y:number,roll:number,pose:LimbPose|null,d:Readonly<DanceFrame>){
  const segs:{ax:number,ay:number,bx:number,by:number,z:number,r:number,mat:string}[]=[]
  rig(b,t,jet,(ax,ay,bx,by,z,r,mat="cloth")=>{
    segs.push({ax,ay,bx,by,z,r,mat})
  },pose)
  segs.sort((p,q)=>p.z-q.z)

  c.save()
  c.translate(x,y)
  if(d.active){
    const hg=c.createRadialGradient(0,-4,8,0,-4,44)
    hg.addColorStop(0,"rgba(255,214,232,0.42)"); hg.addColorStop(1,"rgba(255,147,174,0)")
    c.fillStyle=hg; disc(c,0,-4,44)
    const ksX=1+d.kick*0.09*d.gain, ksY=1-d.kick*0.07*d.gain
    c.scale(ksX,ksY)
  }
  c.rotate(roll)
  c.lineCap="round"; c.lineJoin="round"

  // Tiny cute heart antenna poking off the backpack
  const antWob=d.active?Math.sin((d.beatPos-0.14)*Math.PI)*3.5*d.gain:Math.sin(t*2)*0.8
  const td=(pose?.blend??0)*(pose?.torsoDy??0)
  c.strokeStyle=KAWAII.cocoa; c.lineWidth=3.4
  c.beginPath(); c.moveTo(-13,-15+td); c.quadraticCurveTo(-16+antWob,-24+td,-12+antWob*1.4,-29+td); c.stroke()
  c.strokeStyle=KAWAII.lav; c.lineWidth=1.5; c.stroke()
  kawaiiHeart(c,-12+antWob*1.4,-30+td,3.6,KAWAII.pinkHot,KAWAII.cocoa,antWob*0.08)

  const capsule=(ax:number,ay:number,bx:number,by:number,r:number,col:string)=>{
    c.strokeStyle=col; c.lineWidth=r*2
    c.beginPath(); c.moveTo(ax,ay); c.lineTo(bx,by); c.stroke()
  }

  let helmet={x:1,y:-19,r:13.2}
  // Pass 1: crisp cocoa-plum sticker silhouette outline for all body capsules
  for(const s of segs){
    if(s.mat==="helmet"){ helmet={x:s.ax,y:s.ay,r:13.4}; continue }
    capsule(s.ax,s.ay,s.bx,s.by,s.r+2.1,KAWAII.cocoa)
  }
  // Pass 2: plush pastel fill sorted by depth
  for(const s of segs){
    if(s.mat==="helmet") continue
    if(s.mat==="pack"){
      const isCollar=s.ay<-6&&s.by<-6&&s.ax>-10
      const isChest=s.ay>-3&&s.by<2&&s.ax>-5&&s.z>=8
      if(isCollar) capsule(s.ax,s.ay,s.bx,s.by,s.r+0.2,KAWAII.gold)
      else if(isChest){
        c.fillStyle=KAWAII.gold; c.strokeStyle=KAWAII.cocoa; c.lineWidth=1.5
        c.beginPath(); c.roundRect(s.ax-2.5,s.ay-3.4,10.5,7.2,2.6); c.fill(); c.stroke()
        const blink=d.active?d.beat%3:Math.floor(t*2)%3
        const cols=[KAWAII.pinkHot,KAWAII.mint,KAWAII.sky]
        for(let i=0;i<3;i++){
          c.fillStyle=cols[i]!; disc(c,s.ax+i*2.9,s.ay+0.2,i===blink?1.35:0.95)
        }
      } else {
        capsule(s.ax,s.ay,s.bx,s.by,s.r,KAWAII.lav)
        capsule(s.ax-1.2,s.ay-1,s.bx-1.2,s.by-1,s.r*.38,"rgba(255,248,255,0.45)")
      }
    } else if(s.mat==="rubber"){
      const isBelt=s.z>=7&&s.r<2.5
      capsule(s.ax,s.ay,s.bx,s.by,s.r+(isBelt?0.3:0.15),isBelt?KAWAII.pinkHot:KAWAII.pink)
      if(!isBelt){
        c.fillStyle="rgba(255,250,252,0.62)"; disc(c,s.ax-s.r*.25,s.ay-s.r*.32,s.r*.28)
      }
    } else {
      // Soft cream spacesuit with subtle blush shading & cocoa crease outline on front limb
      capsule(s.ax,s.ay,s.bx,s.by,s.r,KAWAII.cream)
      capsule(s.ax-s.r*.18,s.ay-s.r*.18,s.bx-s.r*.18,s.by-s.r*.18,s.r*.42,"rgba(255,255,255,0.58)")
      capsule(s.ax+s.r*.25,s.ay+s.r*.25,s.bx+s.r*.25,s.by+s.r*.25,s.r*.34,"rgba(241,198,220,0.42)")
    }
  }

  // Pass 3: big adorable glossy bubble helmet + starry plum visor + glowing kawaii face!
  const {x:hx,y:hy,r:hr}=helmet
  const hg=c.createRadialGradient(hx-4.5,hy-5,1.5,hx,hy,hr)
  hg.addColorStop(0,"#ffffff"); hg.addColorStop(.62,KAWAII.cream); hg.addColorStop(1,"#f0d0e0")
  c.fillStyle=hg; disc(c,hx,hy,hr)
  c.strokeStyle=KAWAII.cocoa; c.lineWidth=2.3
  c.beginPath(); c.arc(hx,hy,hr,0,tau); c.stroke()

  // Cute round ear-pods on helmet sides
  for(const side of [-1,1]){
    c.fillStyle=KAWAII.pink; c.strokeStyle=KAWAII.cocoa; c.lineWidth=1.7
    c.beginPath(); c.ellipse(hx+side*(hr-0.6),hy+1,2.6,4.2,0,0,tau); c.fill(); c.stroke()
  }

  // Dreamy starry-plum visor
  const vx=hx+1.5, vy=hy+0.6, vrx=9.4, vry=7.4
  const vg=c.createLinearGradient(vx,vy-vry,vx,vy+vry)
  vg.addColorStop(0,"#2a1842"); vg.addColorStop(.55,"#412462"); vg.addColorStop(1,"#68377c")
  c.fillStyle=vg
  c.beginPath(); c.ellipse(vx,vy,vrx,vry,0,0,tau); c.fill()
  c.strokeStyle=KAWAII.pinkSoft; c.lineWidth=1.25; c.stroke()
  c.strokeStyle=KAWAII.cocoa; c.lineWidth=1.5
  c.beginPath(); c.ellipse(vx,vy,vrx+0.9,vry+0.9,0,0,tau); c.stroke()

  // Glossy specular catchlight arcs on upper-left of visor
  c.strokeStyle="rgba(255,250,245,0.78)"; c.lineWidth=2.0
  c.beginPath(); c.ellipse(vx-3.6,vy-3.4,2.8,1.2,-0.45,Math.PI*0.95,Math.PI*1.95); c.stroke()
  c.fillStyle="rgba(255,250,245,0.85)"; disc(c,vx+4.6,vy-3.5,1.0)

  // Expressive glowing cute face right inside the visor!
  let mood:FaceMood="happy"
  if(d.active){
    if(d.intensity>0.65 && (d.kick>0.28 || d.snare>0.4)) mood="joy"
    else if(d.intensity>0.36 && d.parity<0) mood="wink"
    else mood="happy"
  } else if(jet>0.45){
    mood="surprised"
  }
  kawaiiFace(c,vx+0.2,vy+0.9,10.5,mood,KAWAII.butter,KAWAII.pinkHot,0.78,true)
  // Tiny sparkles inside visor eyes when beaming/happy
  if(mood==="happy"||mood==="wink"){
    c.fillStyle="#ffffff"
    disc(c,vx-3.9,vy-0.2,0.55)
    if(mood==="happy") disc(c,vx+3.6,vy-0.2,0.55)
  }

  c.restore()
}

// Project the rig into a small depth buffer. The four samples under each
// halftone dot resolve the moving silhouette, folds and visor reflection.
function astronaut(g:Ship){
  const stride=148, step=pitch/2, half=stride*step/2
  const depth=new Float32Array(stride**2), light=new Float32Array(stride**2)
  return (c:Context,t:number,{jet}:Column,b:Body,kawaii:boolean,d:Readonly<DanceFrame>)=>{
    const pose=computeDancePose(d)
    const {x,y,roll}=visualTransform(g,b,jet,pose,d)
    const cos=Math.cos(roll),sin=Math.sin(roll)
    drawTether(c,g,jet,x,y,cos,sin,d,kawaii)
    drawDanceAccents(c,x,y,d,kawaii)

    if(kawaii){
      drawKawaiiAstronaut(c,t,jet,b,x,y,roll,pose,d)
      return
    }

    const left=Math.round(x/pitch)*pitch-half, top=Math.round((mid+y)/pitch)*pitch-half
    c.save()
    depth.fill(-100)
    function part(ax:number,ay:number,bx:number,by:number,z:number,r:number,material:"cloth"|"rubber"|"pack"|"helmet"="cloth"){
      const x0=x+ax*cos-ay*sin-left, y0=mid+y+ax*sin+ay*cos-top
      const dx=(bx-ax)*cos-(by-ay)*sin,dy=(bx-ax)*sin+(by-ay)*cos
      const len=Math.hypot(dx,dy)||1
      const i0=Math.max(2,Math.floor((x0+Math.min(0,dx)-r)/step))
      const i1=Math.min(stride-3,Math.ceil((x0+Math.max(0,dx)+r)/step))
      const j0=Math.max(2,Math.floor((y0+Math.min(0,dy)-r)/step))
      const j1=Math.min(stride-3,Math.ceil((y0+Math.max(0,dy)+r)/step))
      for(let j=j0;j<=j1;j++)for(let i=i0;i<=i1;i++){
        const u=(i-.5)*step-x0,v=(j-.5)*step-y0
        const along=(u*dx+v*dy)/len
        const k=Math.min(len,Math.max(0,along))/len
        const nx=(u-k*dx)/r,ny=(v-k*dy)/r
        const dd=1-nx*nx-ny*ny
        if(dd<=0)continue
        const nz=Math.sqrt(dd), index=j*stride+i
        const cloth=material==="cloth", seam=along*1.6+.95*(nx-ny)+r
        const height=z+r*nz+(cloth ? .22*Math.sin(seam):0)
        if(height<=depth[index]!)continue
        depth[index]=height
        const l=sun(nx,ny,nz)+(cloth ? .3*Math.cos(seam)*nz:0)
        let value=.042+1.02*Math.max(0,l+.13)+.16*nz+.17*bell((nz-.37)*4)
        if(material==="pack"||material==="rubber")value*=.68
        if(material==="helmet"){
          const a=nx*cos+ny*sin, bb=ny*cos-nx*sin
          const visor=((a-.1)/.75)**2+((bb-.015)/.57)**2
          value+=.46*bell((nz-.53)*3.5)+.17*nz
          if(visor<1){
            const glint=bell((nx+.29)*6)*bell((ny+.21)*9)
            value=.014+.21*bell((bb+.29+a*a*.3)*7)+2.5*glint
          }else if(visor<1.17)value*=.65
        }
        light[index]=value
      }
    }

    rig(b,t,jet,part,pose)
    c.translate(0,-mid)
    for(let j=4;j<stride-2;j+=2){
      const py=top+j*step
      for(let i=6+(Math.round(py/pitch)&1);i<stride-2;i+=2){
        let tone=0, coverage=0
        for(let k=0;k<4;k++){
          const n=(j+(k>>1))*stride+i+(k&1)
          const z=depth[n]!
          if(z===-100)continue
          const shadow=smooth((depth[n-4-2*stride]!-z-1.95)/3)
          tone+=light[n]!*(1-.53*shadow)
          coverage++
        }
        if(!coverage)continue
        const px=left+i*step
        c.fillStyle=dark; c.globalAlpha=coverage*.25
        c.fillRect(px-step-.15,py-step-.15,pitch+.3,pitch+.3)
        c.fillStyle=paper
        dot(c,px,py,tone*.25)
      }
    }
    c.restore()
  }
}

function gate(c:Context,cx:number,open:number,signal:number,stop:number,kawaii:boolean,d:Readonly<DanceFrame>){
  const lampBoost=d.active?d.kick*0.55*d.gain:0
  c.save()
  c.translate(0,-mid)
  const lift=throat*open

  if(kawaii){
    // Glowing pastel signal rod & sparkle bulb above door
    c.fillStyle=KAWAII.pinkHot
    c.globalAlpha=Math.min(1,.38+.62*signal+lampBoost)
    c.beginPath(); c.roundRect(cx-1.6,mid-shell-20-lampBoost*4,3.2,19+lampBoost*4,1.6); c.fill()
    kawaiiSparkle(c,cx,mid-shell-20-lampBoost*4,3.8*(0.7+signal*.5+lampBoost),KAWAII.gold)
    c.globalAlpha=1
    for(const side of [-1,1]){
      if(lift>=throat)break
      const h=throat-lift
      const y0=side<0?mid-throat:mid+lift
      c.save()
      c.beginPath(); c.rect(cx-collar,y0,collar*2,h); c.clip()
      const dg=c.createLinearGradient(cx-collar,0,cx+collar,0)
      dg.addColorStop(0,"#e6c4f0"); dg.addColorStop(.45,"#fff3ec"); dg.addColorStop(1,"#f2b2ca")
      c.fillStyle=dg
      c.beginPath(); c.roundRect(cx-collar+1.5,y0+(side<0?-4:0),collar*2-3,h+4,6); c.fill()
      c.strokeStyle=KAWAII.cocoa; c.lineWidth=1.8; c.stroke()
      // Glowing pastel status lamp strip along door lip
      const lipY=side<0?mid-lift-3.5:mid+lift+3.5
      c.fillStyle=stop>.2?KAWAII.pinkHot:signal>.2?KAWAII.gold:"rgba(197,176,206,0.45)"
      c.beginPath(); c.roundRect(cx-collar+5,lipY-1.6,collar*2-10,3.2,1.6); c.fill()
      if(stop>.25){
        c.globalAlpha=stop
        kawaiiHeart(c,cx,mid+side*(lift+11),4.8,KAWAII.pinkHot,KAWAII.cocoa)
        c.globalAlpha=1
      }
      c.restore()
    }
    c.restore()
    return
  }

  c.fillStyle=red
  c.globalAlpha=Math.min(1,.32+.68*signal+lampBoost)
  c.fillRect(cx-.75,mid-shell-19-lampBoost*4,1.5,18+lampBoost*4)
  for(const side of [-1,1]){
    if(lift>=throat)break
    c.save()
    c.beginPath()
    c.rect(cx-collar,mid+side*lift,collar*2,side*(throat-lift))
    c.clip()
    c.globalAlpha=1
    c.fillStyle=dark
    c.fillRect(cx-collar,mid-throat,2*collar,2*throat)
    for(let j=Math.floor((mid-throat)/pitch);j*pitch<mid+throat+pitch;j++){
      const y=j*pitch,v=(y-mid)*side-lift
      if(v < -1)continue
      for(let i=Math.floor((cx-collar)/pitch);i*pitch<cx+collar+1;i++){
        const x=(i+(j%2)*.5)*pitch,u=x-cx
        const steel=.07+.45*bell((u+5)/4)+.46*bell((Math.abs(u)-11)/2)
        const lamp=bell((v-3)/1.85)*smooth((14-Math.abs(u))/3)
        const lock=stop*smooth((6.4-Math.hypot(u,Math.max(0,v-8)))/1.8)
        const pin=.046+.72*bell((u+2)/2.7)+.4*bell((v-10)/1.6)
        const tone=mix(steel*smooth(v/2)+lamp*.5,pin,lock)
        c.fillStyle=paper
        dot(c,x,y,tone)
        const intensity=Math.max(lock,Math.min(1,signal+lampBoost*.5)*lamp)
        if(intensity>.01){
          c.fillStyle=red
          dot(c,x,y,intensity*(tone+.17))
        }
      }
    }
    c.restore()
  }
  c.restore()
}

function simulation(g:Ship,sound:AirlockSound){
  const springs=Array.from({length:6},()=>({x:0,v:0}))
  let target:number[]=[], t=0, flow=0
  const bursts:Strike[]=[]
  let airlock=column(g,0,0)
  const suit=flight(g,s=>{
    if(bursts.some(p=>s.time-p.time<.09&&Math.hypot(s.x-p.x,s.y-p.y)<16))return
    bursts.push(s)
    sound.bonk(s.x/g.width,s.speed)
  })
  const minLift=()=>smooth(1+(suit.body.x-g.inner+clearance)/9)
  const directions=[0,0]
  function step(){
    t+=dt
    while(bursts.length&&t-bursts[0]!.time>=flash)bursts.shift()
    const clear=minLift()
    for(let i=0;i<springs.length;i++){
      const s=springs[i]!
      const to=i===0?Math.max(clear,target[0]!):target[i]!
      const duration=i>=2 ? .36 : to<s.x ? .34 : .75
      const next=advance(s.x,s.v,to,dt,duration)
      springs[i]=next
      if(i>1)continue
      const dir=Math.sign(next.v)
      const seated=dir>0?next.x>.75:next.x<.014
      if(!seated&&Math.abs(next.v)>.28&&(dir>0||next.x<.69)&&directions[i]!==dir){
        directions[i]=dir
        sound.door(i,dir,false)
      }
      if(seated&&dir&&directions[i]===dir){
        sound.door(i,dir,true)
        directions[i]=0
      }
    }
    const prev=airlock
    airlock=column(g,springs[0]!.x,springs[1]!.x)
    if(airlock.jet>.24&&prev.jet<=.24)sound.rush()
    if(airlock.jet<=.24&&prev.jet>.24)sound.calm()
    flow+=dt*airlock.jet
    suit.step(t,airlock,target[0]!)
    airlock.inner=Math.max(airlock.inner,minLift())
  }
  function settle(){
    target.forEach((x,i)=>springs[i]={x:Math.round(x),v:0})
    airlock=column(g,springs[0]!.x,springs[1]!.x)
    suit.settle(airlock)
    bursts.length=0
    directions.fill(0)
  }
  function pose(f:Frame){
    return [f.inner===2,f.outer===2,f.inner!==0,f.outer!==0,
      f.blocked&&f.inner!==2,f.blocked&&f.outer!==2].map(Number)
  }
  function set(frames:Frame[],position:number){
    const i=Math.floor(position), to=pose(frames[Math.ceil(position)]!)
    target=pose(frames[i]!).map((v,j)=>mix(v,to[j]!,position-i))
  }
  return {step,settle,set,read:()=>({springs,t,flow,airlock,body:suit.body,bursts})}
}

const kStarCols=[KAWAII.gold,KAWAII.pinkSoft,KAWAII.cream,KAWAII.sky,KAWAII.lav] as const

export function vacuum(canvas:HTMLCanvasElement,g:Ship,sound:AirlockSound){
  const c=canvas.getContext("2d")!
  const plate=hull(g), moonDark=moonPlate(g.radius), air=gas(g), suit=astronaut(g)
  let plateK:HTMLCanvasElement|null=null
  let moonK:{plate:HTMLCanvasElement,half:number}|null=null
  let kawaii=isKawaii()
  const rand=random(93)
  const stars=Array.from({length:115},(_,i)=>({
    x:mix(g.outer+collar+6,g.width,rand()), y:rand()*200-100, r:rand()**4+.63,
    col:kStarCols[i%kStarCols.length]!,
  })).filter(s=>Math.hypot(s.x-g.cx,s.y-g.cy)>g.radius+3)
  const still=matchMedia("(prefers-reduced-motion: reduce)")
  const sim=simulation(g,sound)
  let frame=0,last=0,remainder=0,visible=false
  function draw(now = performance.now()){
    const {springs,t,flow,airlock,body,bursts}=sim.read()
    const [,,signalA,signalB,stopA,stopB]=springs.map(s=>s.x)
    const d=still.matches?REST_DANCE:sampleDance(now)
    c.setTransform(canvas.width/g.width,0,0,canvas.height/g.height,0,0)
    c.clearRect(0,0,g.width,g.height)
    c.translate(0,mid)

    const dg=d.active?d.gain:0
    if(kawaii){
      for(const s of stars){
        const tw=.52+.36*Math.sin(s.x+t*s.r)+dg*d.hat*.35
        c.globalAlpha=Math.min(1,tw)*smooth((g.width-s.x)/20)
        if(s.r>1.28) kawaiiSparkle(c,s.x,s.y,(s.r*2.8)*(1+dg*d.kick*.45),s.col)
        else { c.fillStyle=s.col; disc(c,s.x,s.y,s.r*.95) }
      }
    } else {
      c.fillStyle=paper
      for(const s of stars){
        const tw=.54+.34*Math.sin(s.x+t*s.r)+dg*d.hat*.35
        c.globalAlpha=Math.min(1,tw)*smooth((g.width-s.x)/20)
        c.fillRect(s.x,s.y,s.r,s.r)
        if(s.r>1.36){
          c.globalAlpha*=.6
          const arm=7*(1+dg*d.kick*.55)
          c.fillRect(s.x-arm/2+.4,s.y+.4,arm,.65); c.fillRect(s.x+.4,s.y-arm/2+.4,.65,arm)
        }
      }
    }
    c.globalAlpha=1

    // Outer moon (drawn separately so it nods gently with the beat)
    const my=g.cy+(d.active?-d.bounce*(2+7*dg):0)
    const mrot=d.active?d.sway*(0.04+0.12*dg):0
    const ms=1+(d.active?d.kick*(0.02+0.06*dg):0)
    c.save()
    c.translate(g.cx,my); if(mrot) c.rotate(mrot); if(ms!==1) c.scale(ms,ms)
    if(kawaii){
      moonK??=kawaiiMoonPlate(g.radius)
      c.drawImage(moonK.plate,-moonK.half,-moonK.half,moonK.half*2,moonK.half*2)
      const mm:FaceMood=!d.active?"sleepy":d.intensity>0.65&&d.kick>0.3?"joy":d.intensity>0.4?"happy":"sleepy"
      kawaiiFace(c,g.radius*.06,g.radius*.1,g.radius*.44,mm,KAWAII.cocoa,KAWAII.pinkHot,0.52)
    } else {
      c.drawImage(moonDark.plate,-moonDark.half,-moonDark.half,moonDark.half*2,moonDark.half*2)
    }
    c.restore()

    if(kawaii){
      plateK??=kawaiiHull(g)
      c.drawImage(plateK,0,-mid,g.width,g.height)
    } else {
      c.drawImage(plate,0,-mid,g.width,g.height)
    }
    air(c,t,flow,airlock,kawaii,d)
    suit(c,t,airlock,body,kawaii,d)
    for(const burst of bursts)spark(c,burst,t,kawaii)
    gate(c,g.inner,airlock.inner,signalA!,stopA!,kawaii,d)
    gate(c,g.outer,airlock.outer,signalB!,stopB!,kawaii,d)
  }
  function tick(now:number){
    if(last)remainder+=Math.min(.075,(now-last)/1000)
    last=now
    while(remainder+1e-10>=dt){sim.step();remainder-=dt}
    draw(now)
    frame=requestAnimationFrame(tick)
  }
  function resume(){
    cancelAnimationFrame(frame); frame=0
    last=0
    if(!visible||document.hidden||still.matches)sound.hush()
    if(still.matches){sim.settle();draw(performance.now())}
    else if(visible&&!document.hidden)frame=requestAnimationFrame(tick)
  }
  const unsubscribe=subscribeSfx(sound.hush)
  const offKawaii=subscribeKawaii(on=>{
    kawaii=on
    if(visible&&!document.hidden) draw(performance.now())
  })
  const fit=new ResizeObserver(()=>{
    const width=Math.min(3*g.width,Math.round(canvas.clientWidth*devicePixelRatio))
    if(width && width!==canvas.width){
      canvas.width=width;canvas.height=Math.round(width*g.height/g.width)
      draw(performance.now())
    }
  })
  const view=new IntersectionObserver(([entry])=>{visible=!!entry?.isIntersecting;resume()})
  fit.observe(canvas);view.observe(canvas)
  document.addEventListener("visibilitychange",resume)
  still.addEventListener("change",resume)
  return {
    set(frames:Frame[],position:number){
      sim.set(frames,position)
      if(still.matches||!visible){sound.hush();sim.settle();draw(performance.now())}
    },
    stop(){
      sound.hush();unsubscribe();offKawaii()
      cancelAnimationFrame(frame);fit.disconnect();view.disconnect()
      document.removeEventListener("visibilitychange",resume)
      still.removeEventListener("change",resume)
    }
  }
}