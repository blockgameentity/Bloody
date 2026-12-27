import {sfxAudible,sfxContext} from "./bloodSfx"
import {air as playAir,noiseBuffer,panTo,swell,tone} from "./SfxVoice"

export type AirlockSound=ReturnType<typeof airlockSound>

export function airlockSound(){
  const duration=5.4 // The last move of replay starts at 4.9s.
  let until=0, bus:GainNode|undefined
  let wind:GainNode|undefined
  const last=new Map<string,number>()
  function hush(){
    until=0
    wind=undefined
    if(bus)bus.disconnect()
    bus=undefined
  }
  function arm(){
    if(!sfxAudible()||document.hidden)return
    const ac=sfxContext()
    if(!ac)return
    if(ac.state==="suspended")void ac.resume().catch(()=>{})
    if(!bus){
      bus=ac.createGain()
      bus.connect(ac.destination)
    }
    open(ac,bus,duration)
  }
  function open(ac:AudioContext,bus:GainNode,seconds:number){
    until=performance.now()+seconds*1000
    bus.gain.cancelScheduledValues(ac.currentTime)
    bus.gain.setTargetAtTime(1,ac.currentTime,.008)
    bus.gain.setTargetAtTime(0,ac.currentTime+seconds,.018)
  }
  function cue(key:string,interval:number,x:number){
    const now=performance.now()
    if(!bus||now>=until||document.hidden||!sfxAudible()||now-(last.get(key)??-1e6)<interval)return
    const ac=sfxContext()
    if(!ac||ac.state!=="running")return
    last.set(key,now)
    const pan=panTo(ac,x-.5,bus),t=ac.currentTime
    // One dry, swept resonance, excited by either a motor or airflow.
    return (air:boolean,hz:number,end:number,gain:number,attack:number,length:number)=>{
      const level=swell(ac,pan,t,gain,attack,length,true)
      if(air){const buf=noiseBuffer(ac,1);playAir(ac,level,t,hz,end,1,length,Math.random()*.16,buf,0)}
      else tone(ac,level,t,hz,end,length,0)
    }
  }
  return {arm,hush,
    door(i:number,dir:number,seated:boolean){
      const play=cue((seated?"seat":"slide")+i,130,i ? .66 : .31)
      if(!play)return
      const k=(i?1.1:1)*(dir>0?1:.84)
      if(seated){
        play(false,205*k,82*k,.047,.002,.085)
        play(true,1650*k,420,.055,.001,.042)
      }else{
        play(true,620*k,dir>0?2100:290,.068,.058,.33)
        play(false,126*k,dir>0?183:76,.018,.045,.28)
      }
    },
    // The air leaves through both doors. The roar thins as the pressure drops.
    rush(){
      const ac=sfxContext(),length=3.8
      if(!ac||ac.state!=="running"||!bus||wind||performance.now()>=until||document.hidden||!sfxAudible())return
      open(ac,bus,length)
      const out=wind=ac.createGain(),src=ac.createBufferSource(),t=ac.currentTime
      src.buffer=noiseBuffer(ac,1)
      out.connect(bus)
      src.loop=true
      for(const [hz,end,q,gain] of [[640,240,.9,.05],[170,70,.7,.07],[1500,820,14,.014]] as const){
        const band=ac.createBiquadFilter(),level=ac.createGain()
        band.type="bandpass"
        band.Q.value=q
        band.frequency.setValueAtTime(hz*.6,t)
        band.frequency.exponentialRampToValueAtTime(hz,t+.3)
        band.frequency.exponentialRampToValueAtTime(end,t+length)
        level.gain.setValueAtTime(.0001,t)
        level.gain.exponentialRampToValueAtTime(gain,t+.22)
        level.gain.setValueAtTime(gain,t+.9)
        level.gain.exponentialRampToValueAtTime(.001,t+length)
        src.connect(band)
        band.connect(level)
        level.connect(out)
      }
      src.onended=()=>{ if(wind===out)wind=undefined }
      src.start(t)
      src.stop(t+length)
    },
    calm(){
      const ac=sfxContext()
      if(ac&&wind)wind.gain.setTargetAtTime(0,ac.currentTime,.07)
      wind=undefined
    },
    bonk(x:number,speed:number){
      const play=cue("bonk",145,x), k=Math.min(1,speed/330)
      play?.(false,205+95*k,96,.028+.05*k,.002,.105)
      play?.(true,880+550*k,370,.055*k,.0015,.053)
    }
  }
}
