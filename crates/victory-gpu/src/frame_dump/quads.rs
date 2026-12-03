//! The glyph-cache cells a cached-glyph draw samples.

/// For a stride-20 or -24 draw (`color u v x y ..` per vertex: the cached glyph
/// quads), each quad's texel box in a 2048-wide cache and the box it is placed
/// in, `(u0,v0)-(u1,v1)@(x0,y0)-(x1,y1)`, in order and at most 24 of them:
/// which cells of the cache a string asks for and where, to be compared with
/// the cache's own memory (`VICTORY_TEXTURE_DUMP`).
pub(super) fn cells(vb: u64, ib: u64, first: u32, count: u32, base: i32, stride: u32) -> String {
    if !matches!(stride, 20 | 24) || vb < 0x10000 || ib < 0x10000 || count == 0 {
        return String::new();
    }
    // SAFETY: the title's bound index buffer holds `first + count` indices.
    let all = unsafe { std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, count as usize) };
    let mut out = String::from(" cells:");
    for quad in all.chunks(6).take(24) {
        // u, v, x, y bounds.
        let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN, f32::MIN];
        for &i in quad {
            let at = vb + (i64::from(base) + i64::from(i)).max(0) as u64 * u64::from(stride);
            for k in 0..4 {
                // SAFETY: a probe read of the bound vertex buffer.
                let w = f32::from_bits(unsafe { ((at + 4 + 4 * k as u64) as *const u32).read_unaligned() });
                b[k] = b[k].min(w);
                b[k + 4] = b[k + 4].max(w);
            }
        }
        out.push_str(&format!(
            " ({:.0},{:.0})-({:.0},{:.0})@({:.0},{:.0})-({:.0},{:.0})",
            b[0] * 2048.0, b[1] * 2048.0, b[4] * 2048.0, b[5] * 2048.0, b[2], b[3], b[6], b[7]
        ));
        if stride == 24 {
            // The per-vertex bytes at +20 (`R8G8B8A8_UINT`): the vertex shader indexes its constant array by the first.
            let extra: Vec<String> = quad.iter().take(4).map(|&i| {
                let at = vb + (i64::from(base) + i64::from(i)).max(0) as u64 * 24 + 20;
                // SAFETY: a probe read of the bound vertex buffer.
                format!("{:08x}", unsafe { (at as *const u32).read_unaligned() })
            }).collect();
            out.push_str(&format!("#{}", extra.join(",")));
        }
    }
    out
}
