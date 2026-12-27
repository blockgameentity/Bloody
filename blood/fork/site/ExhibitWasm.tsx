// One compiled module. Each exhibit owns its memory, so a checker allocation
// cannot detach the ink simulation's Float32Array.
let module:Promise<WebAssembly.Module>|undefined
async function compile(){
  const response=await fetch("./examples.wasm?v="+import.meta.env.INK_REV)
  if(!response.ok)throw Error(`examples: ${response.status}`)
  return WebAssembly.compile(await response.arrayBuffer())
}
export async function instantiate(){
  module??=compile().catch(error=>{module=undefined;throw error})
  return {instance:await WebAssembly.instantiate(await module)}
}