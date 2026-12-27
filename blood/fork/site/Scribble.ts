// Pen strokes. Each route is sampled and nudged by seeded jitter that dies
// away at both ends, so a line wobbles but still meets what it points at.
export type Pt = readonly [number, number]
const r1 = (n: number) => +n.toFixed(1)
function jitter(seed: number) {
  const s = Math.sin(seed*127.1 + 311.7)*43758.5453
  return (s - Math.floor(s))*2 - 1
}
function smooth(points: readonly Pt[]) {
  let d = `M ${r1(points[0]![0])} ${r1(points[0]![1])}`
  for (let i = 1; i < points.length-1; i++) {
    const [x,y] = points[i]!, [nx,ny] = points[i+1]!
    d += ` Q ${r1(x)} ${r1(y)} ${r1((x+nx)/2)} ${r1((y+ny)/2)}`
  }
  const end = points[points.length-1]!
  return `${d} L ${r1(end[0])} ${r1(end[1])}`
}

/** A chain of cubics: start, then (control, control, end) per segment. */
export function scribble(route: readonly Pt[], seed: number, wobble = 2.1) {
  const line: Pt[] = [route[0]!]
  for (let k = 0; k+3 < route.length; k += 3) {
    const [a,b,c,e] = route.slice(k,k+4) as [Pt,Pt,Pt,Pt]
    for (let i = 1; i <= 13; i++) {
      const t = i/13, m = 1-t
      line.push([0,1].map(j => m*m*m*a[j]! + 3*m*m*t*b[j]! + 3*m*t*t*c[j]! + t*t*t*e[j]!) as unknown as Pt)
    }
  }
  const n = line.length-1
  const pen: Pt[] = [], ghost: Pt[] = []
  line.forEach(([x,y],i) => {
    const env = Math.sqrt(Math.max(0,Math.sin(Math.PI*i/n)))
    const dx = jitter(seed*19 + i*3.1)*wobble*env, dy = jitter(seed*29 + i*5.7)*wobble*env
    pen.push([x+dx, y+dy])
    ghost.push([x - dx*.8 + jitter(seed+i*7)*1.1*env, y + dy*.65 + jitter(seed+i*11)*1.6*env])
  })
  let len = 0
  for (let i = 1; i <= n; i++) len += Math.hypot(pen[i]![0]-pen[i-1]![0], pen[i]![1]-pen[i-1]![1])
  const [tx,ty] = pen[n]!, [px,py] = pen[n-3]!
  const angle = Math.atan2(ty-py, tx-px)
  const ax = tx-Math.cos(angle-.46)*8, ay = ty-Math.sin(angle-.46)*8
  const bx = tx-Math.cos(angle+.52)*7.4, by = ty-Math.sin(angle+.52)*7.4
  return {
    d: smooth(pen), ghost: smooth(ghost), len, start: route[0]!, end: route[route.length-1]!,
    arrow: `M ${r1(ax)} ${r1(ay)} Q ${r1((ax+tx)/2)} ${r1((ay+ty)/2-.7)} ${r1(tx)} ${r1(ty)} L ${r1(bx)} ${r1(by)}`,
  }
}