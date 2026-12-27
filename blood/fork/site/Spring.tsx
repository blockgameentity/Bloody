export function advance(x:number,v:number,target:number,dt:number,duration=.4){
  const w=2*Math.PI/duration, offset=x-target, k=v+w*offset, decay=Math.exp(-w*dt)
  return {x:target+(offset+k*dt)*decay,v:(v-w*k*dt)*decay}
}

