# shader

WGSL fragment shaders as data, in pure Blood with no FFI. A shader is one WGSL file. Its
annotated `struct Params` is its control schema. The package reflects the schema into typed
controls and a packed uniform buffer, checks the body against a WGSL subset, and renders it
deterministically on the CPU with a reference interpreter. No GPU is needed for headless images,
golden tests or previews.

wgpu and WebGPU hosts compile `Shader.wgsl()`. They bind `pack_frame` at `@binding(0)` and
`pack_params` at `@binding(1)`, then draw the `shader_vs`/`shader_fs` fullscreen triangle.
Metal hosts can compile `Shader.msl()` directly (see `## Metal (MSL 3.x)` below) using the same
`pack_frame`/`pack_params` buffers. This package contains no GPU code.

```blood
let sh = shader.load("mesh_gradient")?                 // or shader.load_source(id, wgsl)
let vals = shader.default_values(sh.schema())
let rgba: Vec<u8> = []
sh.render_cpu(vals.clone(), 320, 200, 1.5, mut rgba)?  // straight-alpha RGBA8 at t = 1.5 s
let uniforms = shader.pack_params(sh.schema(), vals)   // little-endian, WGSL uniform layout
let texts: Vec<str> = [p.default.clone() for p in sh.schema().params()]
let panel = shader.controls_json(sh, vals, texts)      // params, knobs descriptors, leva schema
```

## Writing a shader

```wgsl
// @shader name("Aurora") tags(animated, gradient)
// @about("Curtains of light drifting over a night sky.")
struct Params {
  // @folder("Sky")
  // @color default(#0b1026) label("Night") token(--color-bg)
  night: vec3f,
  // @range(0, 2) step(0.01) default(0.6)
  speed: f32,
  // @xy default(0.5, 0.3)
  center: vec2f,
  // @enum(soft, hard, ribbon) default(ribbon)
  style: u32,
  // @bool default(true)
  stars: u32,
  waves: f32,            // unannotated: inferred (see below)
}

fn shade(uv: vec2f, px: vec2f) -> vec4f {
  let p = aspect_uv(px);         // centred, aspect-correct, y up, |y| <= 0.5
  return vec4f(params.night, 1.0); // straight alpha, gamma-encoded sRGB, 0..1
}
```

- `shade` is required. `Params` is optional: without it the shader has no controls.
- `uv` is the pixel centre divided by the resolution (0..1, y down). `px` is the pixel centre in
  device pixels.
- Host uniforms are read as `frame.`: `resolution: vec2f`, `time: f32` (seconds), `dpr: f32`,
  `pointer: vec2f` (0..1), and `seed: f32`.
- Colours arrive as gamma-encoded sRGB 0..1 (`vec3f`, or `vec4f` with alpha).
- Limits: source up to 64 KiB, and `Params` up to 1,024 fields and 4,096 bytes including padding.
  Several fields may share a line; a trailing `//` annotation applies to the last of them.
- The GPU module guards every loop with one shared budget of 256 iterations per fragment, and
  reserves the name `shaderIterationBudget` for it. The interpreter shares the same
  256-iteration budget per pixel (breaking out of a loop when it runs out) and stops a pixel
  after 65,536 steps.

### Annotations (`//` lines directly above a field, or trailing on its line)

| annotation | meaning |
|---|---|
| `@range(min, max)` / `step(s)` / `unit("px")` | slider (`knob`) |
| `@color` | colour picker; `vec3f` = RGB, `vec4f` = RGBA |
| `@xy` (also `@point`, `xy-pad`) | 2D pad; `range(a, b)` sets both axes' bounds |
| `@vec` | vec2/vec3/vec4 number cells (`vec4` expands to `key.{x,y,z,w}` knobs) |
| `@enum(a, b, c)` | choice; `u32` or `f32` field, value = index; labels unique |
| `@bool` | toggle; `u32`/`f32` 0 or 1 |
| `@angle` | dial in radians (default range 0..TAU) |
| `@seed` | integer seed |
| `@monitor` | read-only readout written by the host (such as `time`) |
| `@int` | integer slider (step 1) |
| `@hidden` | no control |
| `default(v, ...)` | numbers, `#hex`, `oklch(L C H [/ A])`, an enum label, `true`/`false`, `var(--token)` |
| `label("..")`, `hint("..")` | row label and one-line description |
| `@folder("..")` | starts a folder for this field and the ones after it |
| `token(--x)` | without an explicit `default`, the default is `var(--x)` |

A malformed annotation (`@range(1, 1)`, `@step(0)`, `@enum(a, a)`, a `@color` on an `f32`, a
default that does not parse) refuses the shader with the field's line.

Unannotated fields are inferred from name and type:

- `*color*`, `*colour*`, `*tint*`, `*ink*`, `bg` and `fg` vec3/vec4 fields become colours.
- `*speed*` gets a 0..2 slider.
- vec2 `*center*`, `*origin*`, `*pos*`, `*focus*` and `*light*` become XY pads.
- `time` becomes a monitor.
- `*angle*`, `*rotation*` and `*twist*` become angles, and `*seed*` a seed.
- u32/i32 `*count*`, `*octaves*`, `*steps*` and `*layers*` get an integer slider 1..8.
- `show_*`, `use_*`, `enable*`, `is_*` and `has_*` integers become toggles.
- `*scale*`, `*zoom*` and `*freq*` get a 0.1..10 slider.
- Any other `f32` gets 0..1, and other vectors get number cells.

### Uniform layout

Fields follow WGSL uniform rules: `f32`/`i32`/`u32` take 4 bytes with 4-byte alignment, `vec2`
8/8, `vec3` 12/16 and `vec4` 16/16. The total is rounded up to 16 bytes and is never empty.
An `f32` after a `vec3` packs into the vec3's tail.

## WGSL subset (what the CPU interpreter runs)

- **Types:** `f32 i32 u32 bool` and `vecN{f,i,u}` for N = 2..4, also spelled `vec3<f32>`. No
  matrices, arrays, pointers, textures, or user structs besides `Params`.
- **Module scope:** `const NAME [: T] = expr;`, `fn`, and `struct Params`.
- **Statements:** `let`, `var` and `const`; `=` and the compound assignments `+= -= *= /= %= &=
  |= ^= <<= >>=`; `++` and `--`; `if`/`else if`/`else`; `for (init; cond; update)`, `while`,
  `loop`, `break`, `continue` and `return`. Assign to a `var` or a swizzle of it (`c.rgb = ..`);
  `let`, `const` and parameters are immutable, as in WGSL.
- **Expressions:**
  - literals: `1.0`, `2.`, `1e-3`, `3`, `3u`, `3i`, `0x9e37u`, `true`
  - `+ - * / %` with vector/scalar broadcast, comparisons, `&& || !`, and `& | ^ ~ << >>`
  - swizzles and constructors, such as `vec4f(v.xy, 0.0, 1.0)`
  - conversions such as `f32(i)`, `bitcast<u32>(x)` and `select(f, t, c)`
- **Builtins:** `abs sign floor ceil round trunc fract sqrt inverseSqrt exp exp2 log log2 pow sin
  cos tan asin acos atan atan2 sinh cosh tanh min max clamp saturate mix step smoothstep length
  distance dot cross normalize reflect faceForward fma degrees radians any all countOneBits
  reverseBits firstLeadingBit`.

A body outside the subset fails `load_source` with its line. `load_module` falls back to a
GPU-only `Shader` (`runs()` is `.GpuOnly`). It keeps the schema and the bounded module for a host,
and `render_cpu` refuses it.

For CPU/GPU agreement, hash with integers (the prelude's `pcg3d`), never
`fract(sin(x) * 43758.5)`. GPU and CPU `sin` differ at large arguments.

## Metal (MSL 3.x)

`Shader.msl()` emits a standalone MSL 3.x module for parsed shaders (no `.GpuOnly` fallback; it fails
with `Error` on `.GpuOnly` shaders and on emitter-only rejections such as non-finite constants or
constant bitcasts, abstract integers outside the target 32-bit range, excessive nesting depth, or unsequenced calls sharing
the loop budget).

- **Bindings:** bind `pack_frame` to `[[buffer(0)]]` (`Frame`, 32 bytes) and `pack_params` to
  `[[buffer(1)]]` (`Params`, matching `Schema.size()` and field offsets, verified with `static_assert`).
- **Entry points:** `shader_vs` (fullscreen triangle via `[[vertex_id]]`), `shader_fs`
  (straight-alpha `float4`, clamped to `0..1`), and `shader_fs_pm` (premultiplied-alpha `float4`).
- **Required compile option:** compile emitted MSL with `MTLMathModeSafe` /
  `-fmetal-math-mode=safe` (MSL 3.2+, macOS 15.0 / iOS 18.0; with the `xcrun metal` CLI pair it
  with `-mmacosx-version-min=15.0`). On MSL 3.0–3.1 SDKs (prior to macOS 15.0 / iOS 18.0), fall
  back to `opts.fastMathEnabled = NO` / `-fno-fast-math`. `MTLMathModeSafe` retains the default
  fast math functions while `-fno-fast-math` also switches those functions. Either mode disables
  fast-math assumptions that break the `isnan`/infinity checks in `_s_i32`/`_s_u32` saturation
  and the IEEE-754 parity of `_s_mod`, `fma`, `_s_sign`, and `faceforward` (including signed
  zero).

## Prelude

The prelude provides:

- constants `PI` and `TAU`
- hashing: `pcg3d`, plus `hash11 hash12 hash13 hash22 hash32 hash33` (0..1)
- noise: `vnoise`, `gnoise`, `gnoise3` and `fbm(p, octaves)`
- coordinates: `rot2` and `aspect_uv`
- colour: `srgb_to_linear`, `linear_to_srgb`, `srgb_to_oklab`, `oklab_to_srgb`, `mix_oklab`,
  `palette` and `luma`
- dithering and grain: `ign`, `bayer4`, `bayer8` and `grain(px, amount)`
- shapes: `sd_round_box`

## Library

`library_ids()` lists 12 curated shaders: aurora, chromatic_glass, dithering, god_rays,
grain_gradient, halftone, liquid_metal, mesh_gradient, noise_warp, plasma, starfield and voronoi.
Each has 7–9 controls in folders.

## Design tokens

`bind_values(schema, given, tokens)` resolves each param's text: the `Setting` given for it, else
the schema default (for expanded 4-lane `@vec` params, `key.{x,y,z,w}` overrides the matching
lane). A `var(--name)` or `var(--name, fallback)` resolves through the `tokens`
settings. A colour token feeds a colour param; a number or `px` token feeds a numeric one.
`default_values` skips tokens and uses each control's inferred default for a `var()` default.

## JSON

- `controls_json(sh, vals, texts)` describes every param (type, offset, bounds, default, value,
  lanes, options). It also carries a `knobs` `ControlDescriptor[]` array (4-lane `@vec` params
  expand to `key.x`..`key.w` `"knob"` descriptors, since `knobs` supports `vec2`/`vec3` only)
  and a `leva` `useControls` schema (which keeps `{x, y, z, w}`); `knobs_json` and `leva_json`
  return those two alone.
- `runtime_config(sh, vals, time, play)` is what a WebGPU runtime needs to mount the shader.
- `plays(sh, vals, play)` says whether the shader should animate live.