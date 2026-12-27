import {useEffect, useState} from "react"
import {bindDerived, type Derived} from "./Derived"

let ready: Promise<Derived> | undefined
async function open() {
  const response = await fetch("./derived.wasm?v=" + import.meta.env.DERIVE_REV)
  if (!response.ok) throw new Error(`examples: ${response.status}`)
  return bindDerived((await WebAssembly.instantiate(await response.arrayBuffer())).instance)
}

// Compilation is shared between the examples and the month check. Defer the
// download until the reader approaches either one, including fragment links.
export function useDerived(id: string) {
  const [runtime, set] = useState<Derived | null | undefined>()
  useEffect(() => {
    let alive = true
    const io = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return
      io.disconnect()
      ready ??= open()
      ready.then(api => { if (alive) set(api) }, () => {
        ready = undefined
        if (alive) set(null)
      })
    }, {rootMargin: "800px 0px"})
    io.observe(document.getElementById(id)!)
    return () => { alive = false; io.disconnect() }
  }, [id])
  return runtime
}