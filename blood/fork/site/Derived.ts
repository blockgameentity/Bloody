type Codecs = {
  memory: WebAssembly.Memory
  blood_alloc: (size: number, alignment: number) => number
  derived_pack: (ptr: number, len: number) => void
  derived_flags: (moons: number, rings: number) => number
  derived_record: Write
  derived_link: Write
  derived_month: Write
}
type Write = (dst: number, cap: number, ...args: number[]) => number

// All calls are synchronous. Input and output share one scratch allocation.
// A call may grow Wasm memory, so borrow a fresh view before reading the result.
export function bindDerived(instance: WebAssembly.Instance) {
  const api = instance.exports as unknown as Codecs
  const addr = api.blood_alloc(512, 8)
  const encoder = new TextEncoder(), decoder = new TextDecoder()
  const bytes = () => new Uint8Array(api.memory.buffer, addr, 512)
  function read(fn: Write, arg: string | number) {
    let size: number
    if (typeof arg === "string") {
      const data = encoder.encode(arg)
      if (data.length > 128) throw new RangeError("name too long")
      bytes().set(data, 384)
      size = fn(addr, 384, addr + 384, data.length)
    } else {
      size = fn(addr, 384, arg)
    }
    return decoder.decode(bytes().subarray(0, size))
  }
  return {
    pack(pairs: number[][]) {
      const n = pairs.length
      bytes().set(pairs.flat())
      api.derived_pack(addr, 2 * n)
      return [bytes().slice(0, n), bytes().slice(n, 2 * n)]
    },
    record: (crater: string) => read(api.derived_record, crater),
    link: (name: string) => read(api.derived_link, name),
    flags(moons: number, rings: boolean) {
      const bits = api.derived_flags(moons, Number(rings))
      if (!bits) throw new Error("invalid orbit flags")
      return { moons: bits >>> 1, rings: Boolean(bits & 1) }
    },
    month: (n: number) => read(api.derived_month, n),
  }
}
export type Derived = ReturnType<typeof bindDerived>