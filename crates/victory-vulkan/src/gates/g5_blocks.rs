//! Block generators and shaders of G5: solid-colour BC7 (mode 6) and BC1
//! blocks, whose decoded texels are known exactly.

/// One BC7 mode-6 block that decodes to the single RGBA colour
/// `(r7 << 1 | p, g7 << 1 | p, b7 << 1 | p, a7 << 1 | p)` (both endpoints
/// equal, every index 0), as four little-endian words.
pub fn bc7_solid(r7: u32, g7: u32, b7: u32, a7: u32, p: u32) -> [u32; 4] {
    let (r, g, b, a, p) = (r7 as u128, g7 as u128, b7 as u128, a7 as u128, p as u128);
    let v: u128 = 0x40
        | r << 7
        | r << 14
        | g << 21
        | g << 28
        | b << 35
        | b << 42
        | a << 49
        | a << 56
        | p << 63
        | p << 64;
    [
        v as u32,
        (v >> 32) as u32,
        (v >> 64) as u32,
        (v >> 96) as u32,
    ]
}

/// The packed RGBA8 (`r | g << 8 | b << 16 | a << 24`) a mode-6 solid block decodes to.
pub fn bc7_colour(r7: u32, g7: u32, b7: u32, a7: u32, p: u32) -> u32 {
    let c = |x: u32| (x << 1) | p;
    c(r7) | c(g7) << 8 | c(b7) << 16 | c(a7) << 24
}

/// A BC1 block with both endpoints `rgb565` and every index 0 (the three
/// colour mode, index 0 = endpoint 0), as two words.
pub fn bc1_solid(rgb565: u32) -> [u32; 2] {
    [rgb565 | rgb565 << 16, 0]
}

/// The packed RGBA8 a solid BC1 block decodes to (alpha 255).
pub fn bc1_colour(rgb565: u32) -> u32 {
    let (r, g, b) = ((rgb565 >> 11) & 31, (rgb565 >> 5) & 63, rgb565 & 31);
    let (r, g, b) = (
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    );
    r | g << 8 | b << 16 | 0xFF00_0000
}

/// The compute shader that stores blocks from a buffer into a block-texel
/// view of mip `base`, where `fmt` is `rgba32ui` or `rg32ui`.
pub fn writer(fmt: &str) -> String {
    format!(
        "#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0, {fmt}) uniform writeonly uimage2D dst;
layout(binding = 1, std430) readonly buffer B {{ uvec4 blocks[]; }};
layout(push_constant) uniform P {{ uint w; uint h; uint base; uint lod; }} pc;
void main() {{
  uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= pc.w || p.y >= pc.h) return;
  imageStore(dst, ivec2(p), blocks[pc.base + p.y * pc.w + p.x]);
}}
"
    )
}

/// The compute shader that samples a block-compressed view at one texel of
/// every block and stores the packed colour.
pub const READER: &str = "#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D tex;
layout(binding = 1, std430) buffer O { uint outv[]; };
layout(push_constant) uniform P { uint w; uint h; uint base; uint lod; } pc;
void main() {
  uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= pc.w || p.y >= pc.h) return;
  vec4 c = texelFetch(tex, ivec2(p.x * 4u + 1u, p.y * 4u + 2u), int(pc.lod));
  outv[pc.base + p.y * pc.w + p.x] = packUnorm4x8(c);
}
";

#[test]
fn block_generators_are_consistent() {
    // Mode-6 header: bits 0..=5 clear, bit 6 set.
    assert_eq!(bc7_solid(0, 0, 0, 0, 0), [0x40, 0, 0, 0]);
    // The endpoint fields land at bits 7.. and 14..: red 0x7f in both.
    assert_eq!(
        bc7_solid(0x7f, 0, 0, 0, 0)[0],
        0x40 | 0x7f << 7 | 0x7f << 14
    );
    assert_eq!(
        bc7_colour(0x7f, 0, 0, 0x40, 1),
        0xFF | 0x81 << 24 | 1 << 8 | 1 << 16
    );
    assert_eq!(bc1_solid(0xF800), [0xF800_F800, 0]);
    assert_eq!(bc1_colour(0xF800), 0xFF00_00FF);
    assert_eq!(bc1_colour(0x07E0), 0xFF00_FF00);
}
