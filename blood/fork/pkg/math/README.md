# math

Pure-Blood 2D/3D vectors, column-major matrices, Hamilton quaternions, affine transforms, and 3D geometry primitives.
`caps: []`, zero dependencies beyond `std`, zero FFI, zero `unsafe`, and allocation-free
(verified with `@budget(max_heap_allocs: 0)` test wrappers in `math_tests.blood` and `geom_tests.blood`).

## Conventions

- **Coordinate system:** Right-handed (`+X` right, `+Y` up, `-Z` forward). `Vec3.X.cross(Vec3.Y) == Vec3.Z`.
- **Matrices:** Column-major storage (`x_axis`, `y_axis`, `z_axis`, `w_axis`). Matrices act on
  column vectors on the right, so `a.mul(b)` applies `b` first and then `a`.
- **Angles:** Radians everywhere, following the right-hand rule (`+X` rotates `+Y -> +Z`,
  `+Y` rotates `+Z -> +X`, `+Z` rotates `+X -> +Y`).
- **Quaternions:** Hamilton `(x, y, z, w)` with identity `(0, 0, 0, 1)`. `Quat.integrate` uses the
  exponential map with world-space angular velocity (radians/sec); `Quat.canon` picks a single
  double-cover sign without normalizing.
- **Bounding boxes & rays:** `Aabb` stores closed `[min, max]` bounds, defaulting to `Aabb.EMPTY`
  (`+inf` / `-inf`), with `extents()` returning the full side lengths `max - min` (`Vec3.ZERO` when
  empty or non-finite). `Ray` evaluates `origin + dir * t` (`t >= 0`, `dir` need not be unit length),
  and `Ray.intersect_aabb` / `closest_seg_seg` run intermediate math in `f64` (53-bit significand) to
  avoid overflow/underflow and reduce cancellation (not exact arithmetic; `Ray.intersect_aabb` returns
  `t` rounded to the nearest `f32`).
- **Arithmetic:** Method-based (no operator overloading): `scale(s)` for scalar multiply and
  `mul(rhs)` for component-wise vector, matrix, quaternion or transform multiply.
- **Layout:** Every struct is tightly packed `@repr(C)` (`Vec3` is 12 bytes) and `@derive(Eq, Copy)`.
- **Normalization stability:** `try_normalize` and `normalize_or_zero` (plus `Quat.normalize_or_identity`
  and quaternion matrix conversions) use max-component scaling and full-component finiteness
  checks so extreme finite magnitudes (down to subnormals and up to float max) normalize without
  overflow or underflow, while zero and non-finite inputs (including mixed NaN and finite lanes)
  return `.None` / zero / identity cleanly (`Quat.mul_vec3` uses `sqrt`-free `f64` intermediates).
- **Clip-space projections:** Always named explicitly:
  - `perspective_rh_zo`, `orthographic_rh_zo`: depth `[0, 1]` (Metal, Vulkan, WebGPU, DX12).
  - `perspective_rh_no`, `orthographic_rh_no`: depth `[-1, 1]` (OpenGL).
  - `perspective_infinite_reverse_rh`: depth `[1, 0]` (reverse-Z, infinite far plane).

## Files & Types

| File | Types | Precision | Sizes (bytes) |
| --- | --- | --- | --- |
| `vec.blood` | `Vec2`, `Vec3`, `Vec4` | `f32` | 8, 12, 16 |
| `mat.blood` | `Mat3`, `Mat4` | `f32` | 36, 64 |
| `quat.blood` | `EulerRot`, `Quat` | `f32` | —, 16 |
| `transform.blood` | `Transform` | `f32` | 48 |
| `geom.blood` | `Aabb`, `Ray`, `ClosestPoints`, `closest_seg_seg` | `f32` | 24, 24, 32, — |

## Example

```blood
let view = math.Mat4.look_at_rh(math.Vec3.new(0.0, 2.0, 5.0), math.Vec3.ZERO, math.Vec3.Y)
let proj = math.Mat4.perspective_rh_zo(std.f32.PI * 0.25, 16.0 / 9.0, 0.1, 100.0)
let rot = math.Quat.from_rotation_y(std.f32.PI * 0.5)
let model = math.Transform.from_scale_rotation_translation(
    math.Vec3.splat(2.0),
    rot,
    math.Vec3.new(1.0, 0.0, -3.0),
)
let clip = proj.mul(view).mul_vec4(model.transform_point3(math.Vec3.X).extend(1.0))
```
