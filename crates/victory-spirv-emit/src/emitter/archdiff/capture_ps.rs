//! Helpers for reading a captured *draw*'s descriptors: which draw runs a given stage hash, and
//! what a GFX10 image descriptor (T#) the title wrote says (format, size, `DST_SEL` swizzle).

use std::fs::File;

use victory_vulkan::capture::{CmdRec, Opened};

/// `(submission, command)` of the `nth` draw recorded under a graphics pipeline with a stage
/// whose hash starts with `hash`.
pub(super) fn nth_draw_of(open: &Opened<File>, hash: &str, nth: usize) -> Option<(usize, usize)> {
    let holds = |p: u64| open.meta.pipelines.iter().any(|r| r.handle == p && r.stages.iter().any(|s| s.hash.starts_with(hash)));
    let mut seen = 0;
    for (si, sub) in open.submissions.iter().enumerate() {
        let mut bound = false;
        for (ci, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BindPipeline { compute: false, pipeline, .. } => bound = holds(*pipeline),
                CmdRec::Draw { .. }
                | CmdRec::DrawIndexed { .. }
                | CmdRec::DrawIndirect { .. }
                | CmdRec::DrawIndirectCount { .. }
                | CmdRec::MultiDraw { .. }
                | CmdRec::MultiDrawIndexed { .. }
                    if bound =>
                {
                    if seen == nth {
                        println!("draw {nth} of {hash}: submission {si} command {ci} ({})", c.name());
                        return Some((si, ci));
                    }
                    seen += 1;
                }
                _ => {}
            }
        }
    }
    None
}

/// The fields of a GFX10 image resource descriptor: base, format, size, swizzle, mips, type.
/// `DST_SEL` values: 0 = zero, 1 = one, 4..7 = x, y, z, w.
pub(super) fn describe_t(w: &[u32]) -> String {
    if w.len() < 8 {
        return "short descriptor".into();
    }
    let base = (u64::from(w[0]) | u64::from(w[1] & 0xff) << 32) << 8;
    let format = (w[1] >> 20) & 0x1ff;
    let width = ((w[1] >> 30) | (w[2] & 0x3fff) << 2) + 1;
    let height = ((w[2] >> 14) & 0xffff) + 1;
    let sel = |s: u32| ["0", "1", "?", "?", "x", "y", "z", "w"][(s & 7) as usize];
    let swz = format!("{}{}{}{}", sel(w[3]), sel(w[3] >> 3), sel(w[3] >> 6), sel(w[3] >> 9));
    let (base_level, last_level) = ((w[3] >> 12) & 0xf, (w[3] >> 16) & 0xf);
    let sw_mode = (w[3] >> 20) & 0x1f;
    let kind = w[3] >> 28;
    format!(
        "T#: base {base:#x} fmt {format} ({format:#x}) {width}x{height} dst_sel {swz} levels {base_level}..{last_level} sw_mode {sw_mode} type {kind}"
    )
}

#[test]
fn describe_t_reads_dst_sel_and_format() {
    // fmt 56 (8_8_8_8 UNORM), 2560x1440, swizzle xyzw, 2D (type 9).
    let width = 2559u32;
    let height = 1439u32;
    let w1 = 56 << 20 | (width & 3) << 30;
    let w2 = width >> 2 | height << 14;
    let w3 = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 9 << 28;
    let t = describe_t(&[0x100, w1, w2, w3, 0, 0, 0, 0]);
    assert!(t.contains("fmt 56"), "{t}");
    assert!(t.contains("2560x1440"), "{t}");
    assert!(t.contains("dst_sel xyzw"), "{t}");
    assert!(t.contains("type 9"), "{t}");
}
