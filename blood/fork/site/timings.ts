/** Build-time only. Every comparison comes from a pinned receipt and must pass the same gate:
 * matching output and a locked run on Linux x86-64. Every row is kept here; the page shows the wins. A result is a tie unless
 * time and CPU cycles both say otherwise. */
const pin = "a093f1b164ce82a11b5e2d418816631dace3a19e"
const repo = "anomalyco/blood-benchmarks"
export const version = "0.0.17"
const receipts = {
  zlib: "7c61eecdae02d8889376524559e29b2cc3f3d18dc39ee8a3ea74edf635bab02b",
  json: "0ef2801e9cdbddaaa7d44b4fa213508ddd5c042c56cf27bcde1e3cbeefda1f25",
  image: "a75f9a5df02b4f644e41c0be627a647a6abee7f7b0df4dc6c150f7769ed6814f",
  "float-parse": "104c099c9fbbf0505a99448aefd281a5441f64595a45bf10b5d81918c2f14a41",
  "cli-suite": "954f9f6a31d475bff5c98474999e8f5384006b67273a52593990503f848f0321",
  "film-cli6": "307b7b8b888c27869eebe9ce21f16e17a53a089d02c4c8337843d67e339664ab",
}
type Name = keyof typeof receipts

type Verdict = {ratio: number, ci_lo: number, ci_hi: number}
export type Arm = {
  name: string, command?: string, is_baseline: boolean, disqualified: boolean, samples_s?: number[],
  stats: {median_s: number}, hw: {cycles_median: number}, parity: {matches_baseline: boolean},
  speedup: Record<string, Verdict> | null,
}
export type Run = {
  host: {os: string, arch: string}, parity_checked: boolean, parity_ok: boolean,
  config: {runs: number, locked: boolean, hw: boolean, order: string, max_load: number | null}, results: Arm[],
}
export type Row = {label: string, blood: number, rival: number, tie: boolean}

async function read(name: Name, cache: string) {
  const path = `results/v${version}/${name}.json`
  const saved = Bun.file(`${cache}/${name}-${pin}.json`)
  const exists = await saved.exists()
  let bytes: Uint8Array
  if (exists) {
    bytes = await saved.bytes()
  } else {
    const res = await fetch(`https://raw.githubusercontent.com/${repo}/${pin}/${path}`)
    if (!res.ok) throw Error(`Failed to fetch ${path}: HTTP ${res.status}`)
    bytes = new Uint8Array(await res.arrayBuffer())
  }
  if (new Bun.CryptoHasher("sha256").update(bytes).digest("hex") !== receipts[name])
    throw Error(`Unexpected bytes for ${path}`)
  const data = JSON.parse(new TextDecoder().decode(bytes))
  if (data.source.tag !== `v${version}`) throw Error(`Wrong version: ${name}`)
  if (!exists) await Bun.write(saved, bytes)
  return data
}

export const passPatterns = {
  zlib: /^\S+\s+(?:zc|zd)\s+(\d+)\s+\d+\s/,
  json: /\s(\d+)$/,
  image: /^\S+\s+(?:dec|dec_lossy|enc_\w+)\s+(\d+)\s/,
  "float-parse": /\s--iters\s+(\d+)\b/,
} satisfies Partial<Record<Name, RegExp>>

export function passesFrom(command: string | undefined, pattern: RegExp, label: string): number {
  const n = Number(command?.match(pattern)?.[1])
  if (!Number.isInteger(n) || n < 1) throw Error(`Passes: ${label}`)
  return n
}

export function versus(label: string, run: Run, blood: string, rival: string, pattern?: RegExp): Row {
  const arm = (name: string) => run.results.find(r => r.name === name)
  const b = arm(blood), r = arm(rival)
  const {runs, locked, hw, order, max_load} = run.config
  if (!b || !r || b.disqualified || r.disqualified || !run.parity_checked || !run.parity_ok ||
      run.results.some(a => !a.parity.matches_baseline) || !Number.isInteger(runs) || runs < 10 || !locked || !hw ||
      !["ABBA", "random"].includes(order) || typeof max_load !== "number" || !Number.isFinite(max_load) || max_load <= 0 || max_load > 0.5 ||
      run.host.os !== "Linux" || run.host.arch !== "x86_64" || b.is_baseline === r.is_baseline) throw Error(`Gate: ${label}`)
  const [verdict] = Object.entries((b.is_baseline ? r : b).speedup ?? {})
  const faster = b.stats.median_s < r.stats.median_s
  const expected = faster === b.is_baseline ? "Slower" : "Faster"
  if (!verdict || ![expected,"Inconclusive"].includes(verdict[0])) throw Error(`Verdict: ${label}`)
  const tie = verdict[0] === "Inconclusive" || faster !== b.hw.cycles_median < r.hw.cycles_median
  let passes = 1
  if (pattern) {
    const bp = passesFrom(b.command, pattern, label), rp = passesFrom(r.command, pattern, label)
    if (bp !== rp) throw Error(`Passes mismatch: ${label} (${bp} vs ${rp})`)
    passes = bp
  }
  return {label, blood:b.stats.median_s*1000/passes, rival:r.stats.median_s*1000/passes, tie}
}

export async function benchmarks(cache: string) {
  const [zlib, json, image, floats, cli, tools] = await Promise.all((["zlib","json","image","float-parse","cli-suite","film-cli6"] as const).map(n => read(n,cache)))
  const sizes = zlib.parity.sizes as Record<string,number>
  const sizePct = (level: number) => {
    const blood = sizes[`l${level}_blood_bytes`], rival = sizes[`l${level}_libdeflate_bytes`]
    if (typeof blood !== "number" || typeof rival !== "number" || !Number.isFinite(blood) || !Number.isFinite(rival) || blood <= 0 || rival <= 0)
      throw Error(`zlib size: l${level}`)
    return 100*(blood/rival-1)
  }
  const roundTenth = (pct: number) => Math.round(pct * 10) / 10
  const change = (level: number) => {
    const pct = roundTenth(sizePct(level))
    const sign = pct > 0 ? "+" : pct < 0 ? "−" : ""
    return `level ${level}, ${sign}${Math.abs(pct).toFixed(1)}%`
  }
  const sizePhrase = (level: number) => {
    const pct = roundTenth(sizePct(level))
    if (pct === 0) return "the same size"
    return `${Math.abs(pct).toFixed(1)}% ${pct < 0 ? "smaller" : "larger"}`
  }
  if (!image.parity.decode_all_6_maxd0_sse0) throw Error("image parity")
  const pictures = (label: string, id: string, rival: string) => versus(label, image.runs[id], "blood-image", rival, passPatterns.image)
  const tool = (label: string, id: string, blood: string, rival: string) =>
    versus(label, tools.workloads.find((w: {id:string}) => w.id === id).bbench, blood, rival)
  const wasm = await Bun.file("wasm-sizes.json").json() as {blood:string, rows:{build:string, blood_gzip:number, rust_gzip:number}[]}
  return {
    version,
    // The first two rows use one thread on both sides. The rest use each tool's default.
    // ripgrep's --sort drops to one thread, so that run stays out. So does the log count: a second run was inconclusive.
    grep: {rows:[["50 MB log, regex","corpus_log_regex_1t_pipe"],["source code, words","compiler_pub_fn_1t_pipe"],["whole folder, count","corpus_tree_count_mt_nosort"],
      ["code","compiler_pub_fn_mt"],["name","compiler_lineage_mt"],["rare name","compiler_rare_mt"]]
      .map(([label,id]) => versus(label!, cli.runs[id!], "bgrep", "rg"))},
    tools: {rows:[
      tool("filter JSON, jq", "bjq_array_select", "bjq", "jq-1.7"),
      tool("filter JSON, jaq", "bjq_array_select", "bjq", "jaq-3.2.0"),
      tool("sum a column, gawk", "bawk_tsv_sum", "bawk", "gawk"),
      tool("sum a column, mawk", "bawk_tsv_sum", "bawk", "mawk"),
    ]},
    compression: {l6Size: sizePhrase(6), rows:[
      ...[1,6,9].map(n => versus(change(n), zlib.runs[`zlib_compress_l${n}`], "blood-deflate", "libdeflate", passPatterns.zlib)),
      versus("decompress", zlib.runs.zlib_decompress, "blood-deflate", "libdeflate", passPatterns.zlib),
    ]},
    json: {rows:[["gsoc","gsoc"],["canada","canada"],["citm","citm_catalog"],["twitter","twitter"]]
      .map(([id,label]) => versus(label!, json.runs[`stream_${id}`], "blood-pull-rel", "simdjson-od-reuse", passPatterns.json))},
    numbers: {rows:[["map coordinates","canada_it20"],["long decimals","hard_it5"],["3D mesh","mesh_it20"]]
      .map(([label,id]) => versus(label!, floats.runs[`direct_${id}`], "blood-thin", "ff-memchr", passPatterns["float-parse"]))},
    images: {rows:[
      // PNG waits for results against the fastest decoders that check checksums, and an RGB8 encode.
      pictures("JPEG, libjpeg-turbo", "dec_photo_4k_jpg420", "libjpeg-turbo"),
      pictures("lossless WebP, libwebp", "dec_ui_4k_vp8l", "libwebp"),
      pictures("WebP photo", "dec_photo_4k_vp8", "libwebp"),
      pictures("write a JPEG", "enc_photo_4k_jpg420", "libjpeg-turbo"),
    ]},
    size: {version:wasm.blood, rows:wasm.rows.map(r => ({label:r.build, blood:r.blood_gzip, rival:r.rust_gzip, tie:false}))},
  }
}
export type Benchmarks = Awaited<ReturnType<typeof benchmarks>>