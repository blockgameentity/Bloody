# materials

Pure-Blood, zero-FFI 20-material SI-metre OpenPBR 1.0 catalog and deterministic seamless
procedural surface recipes (`namespace materials`, `caps: []`, no `unsafe`). Depends downward
only on `pkg/noise` and carries zero renderer, filesystem, or GPU imports.

```blood
let all = materials.catalog()
let .Some(spec) = materials.find("terrazzo_waxed") else { return }
let sample = materials.eval_recipe(spec.recipe, x_m, y_m, 42u32)
```

## Catalog (20 materials)

- **Coats & metals** (`metals_coats.blood`): `enamel_rolled_crimson`, `clearcoat_piano_black`,
  `cast_iron_painted`, `brass_brushed`, `steel_brushed`
- **Textiles** (`textiles.blood`): `wool_kilim`, `tweed_herringbone`, `velvet_crimson`,
  `linen_natural`
- **Woods & architectural stone** (`woods_stone.blood`): `oak_quartersawn`, `walnut_dark`,
  `timber_weathered`, `terrazzo_waxed`, `plaster_lime`
- **Ceramic, marble, glass & organic** (`mineral_organic.blood`): `stoneware_urn`,
  `marble_carrara`, `leather_oxblood`, `glass_clear` (`RecipeId.Flat`), `snow_powder`,
  `rubber_matte`

## Modules

| File | Holds |
|---|---|
| `spec.blood` | `Rgb`, `GrainTag`, `RecipeId`, `MatSample`, `MatSpec`, `MatSpec.is_physical`, `eval_recipe`, `catalog`, `find`, `all_slugs` |
| `textiles.blood` | Woven and pile textile specs and recipes |
| `metals_coats.blood` | Coated dielectrics, painted cast iron, and brushed conductor specs and recipes |
| `woods_stone.blood` | Wood grain, waxed terrazzo, and lime plaster specs and recipes |
| `mineral_organic.blood` | Stoneware, marble, leather, clear glass, snow, and matte rubber specs and recipes |
| `materials_tests.blood` | Physicality, uniqueness, `find` round-trip, and seamless-wrap tests |

## Contract

- **Units & colour space.** Every length (`pitch_m`, `tile_x_m`, `tile_y_m`, `height_scale_m`,
  `subsurface_radius_m`, `height_m`, `coat_height_m`) is in SI metres; `sigma_a_inv_m` is in
  inverse metres. Colours are linear Rec.709 RGB: dielectric albedos in `[0.008, 0.88]`,
  conductor F0 in `[0.01, 1.0]`, and transmissive tint in `[0.008, 1.0]`.
- **Seamless tiling.** Every non-`Flat` recipe repeats strictly modulo `(tile_x_m, tile_y_m)`
  using `noise.periodic_*` primitives with exact integer periods (no 4-corner feathering).
- **Cost & purity.** `eval_recipe` and every recipe evaluator allocate no heap memory (verified
  with `@budget(max_heap_allocs: 0)` in `materials_tests.blood`) and are pure functions of
  `(recipe, x_m, y_m, seed)`. `MatSpec` uses closed `RecipeId` tags rather
  than closures so specs remain plain data.
