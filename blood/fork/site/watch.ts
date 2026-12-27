import {readFileSync, watch} from "node:fs"

let dirty = false, busy = false
async function rebuild() {
  dirty = true
  if (busy) return
  busy = true
  try {
    while (dirty) {
      dirty = false
      const child = Bun.spawn(["bun","build.ts"],{stdout:"inherit",stderr:"inherit",env:{...process.env,WATCH:"1"}})
      if (await child.exited !== 0) console.error("Build failed; keeping the current page open.")
    }
  } finally { busy = false }
}

let timer: ReturnType<typeof setTimeout>
function schedule() {
  clearTimeout(timer)
  timer = setTimeout(rebuild,100)
}
watch(".",(_,name)=>{
  if (name && /\.(tsx|css|ts|html|js|blood|txt|png)$/.test(name)) schedule()
})
for (const dir of ["airlock","derive","universe"]) watch(dir,(_,name)=>{
  if (name?.endsWith(".blood")) schedule()
})

// On macOS copying the module into the preview can emit a change event for
// the input itself. Rebuild only for new bytes, including atomic replacements.
const wasmDir = "./wasm-bin"
function digest(name: string) {
  try { return Bun.hash(readFileSync(wasmDir+"/"+name)) } catch { return undefined }
}
const modules = new Map(["airlock.wasm","derived.wasm","universe.wasm","beat-ui.wasm"].map(name => [name,digest(name)]))
watch(wasmDir,(_,name) => {
  if (!name || !modules.has(name)) return
  const hash = digest(name)
  if (hash === undefined || hash === modules.get(name)) return
  modules.set(name,hash)
  schedule()
})
await rebuild()