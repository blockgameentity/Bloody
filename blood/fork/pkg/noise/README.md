# noise

Deterministic seeded procedural noise in pure Blood: no capabilities (`caps: []`), no FFI,
no `unsafe`. All functions are allocation-free (verified with `@budget(max_heap_allocs: 0)`
test wrappers) and return analytic spatial derivatives alongside values, so fields can be
warped and chained without
finite differences.

```blood
let n = noise.Noise { seed: 17 }
let p = n.perlin3(x, y, z)          // p.value, p.gradient (dx, dy, dz)
let c = n.worley2(x, y)             // c.f1, c.f2, c.f2_minus_f1 (each a Sample)
let f = n.fractal2(x, y, noise.Fractal { kind: .Turbulence, octaves: 5 })
let g = noise.LayerFractal { seed: 7 }.sample(px, py)   // AE-style fractal noise
let w = n.wiggle(2.0, 0.5, 3, 0.5, t_seconds)
```

| Entry | Does |
|---|---|
| `Noise.hash` / `.signed` | PCG RXS-M-XS counter hash and its `[-1, 1]` mapping |
| `Noise.value2/3/4` | rectilinear value noise |
| `Noise.perlin2/3/4` | improved Perlin gradient noise |
| `Noise.simplex2/3/4` | simplex noise on a skewed lattice |
| `Noise.worley2/3/4` | Euclidean cellular `f1`, `f2`, `f2_minus_f1` |
| `Noise.fractal2/3/4` | normalized fBm, turbulence and ridged sums |
| `Noise.warp2/3/4` + `Warp.pullback` | domain warp with chain-rule derivative pullback |
| `Noise.curl2/3` | divergence-free 2D and 3D curl |
| `Noise.wiggle` / `.wiggle_sample` | AE-style multi-octave time wiggle, velocity in `gradient.x` |
| `LayerFractal.sample` / `.pixel` | After Effects fractal-noise parameter model (17 recipes, 4 interpolation modes) |
| `periodic_value2` / `periodic_perlin2` / `periodic_fbm2` | tileable 2D value, Perlin, and octave-doubling fBm wrapping strictly modulo `(px, py)` |
| `periodic_worley2` + `WorleyHit` + `cell_hash01` | tileable 2D Euclidean Worley (5x5 stencil) with deterministic per-cell `cell_id` and `[0, 1)` channel hash |
| `periodic_gabor2` | tileable 2D anisotropic sparse-convolution Gabor noise (3x3 C1-truncated stencil) |

## Contract

- **Determinism.** Every field is a pure function of `(seed, coordinates)`; there is no
  permutation table, mutable stream or clock. Non-finite coordinate components sanitize to
  `0`, magnitudes saturate at `+/-2^28`, and extreme fractal/wiggle controls clamp to
  finite ranges.
- **Derivatives.** `Sample.gradient` holds partials in lattice (or layer) units.
  Cusps such as `|v|`, clip and wrap folds use zero or the symmetric derivative.
- **Bounds.** Value/Perlin/Simplex fields stay within `[-1, 1]` (`Fractal` sums too);
  Worley distances satisfy `0 <= f1 <= f2 <= 2` with `f2_minus_f1 >= 0`.
- **Cost.** All functions are allocation-free (checked by `@budget(max_heap_allocs: 0)`
  test wrappers) and keep every file under 750 lines. Tests live in
  `pkg/noise/noise_tests.blood` and `pkg/noise/periodic_tests.blood` (for `periodic.blood`).
