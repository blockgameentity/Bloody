use super::*;
use crate::resource::texture_layout;

/// Linear title memory with a different byte in every texel's place, and the packed level by level answer.
struct Case {
    desc: ResourceDesc,
    d: Description,
    memory: Vec<u8>,
}

/// `format`: DXGI 61 (R8), 28 (RGBA8) or 71 (BC1).
fn case(format: u32, w: u32, h: u32, mips: u16, layers: u16) -> Case {
    let desc = ResourceDesc::sampled(format, u64::from(w), h)
        .with_mips_and_flags(mips, 0)
        .with_depth_or_array(layers)
        .with_layout(1);
    let d = desc.vulkan_image().unwrap();
    let size = texture_layout(&desc).unwrap().size as usize;
    let memory = (0..size as u32).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8).collect();
    Case { desc, d, memory }
}

/// The one level written.
fn write<'a>(
    desc: &ResourceDesc,
    d: &Description,
    memory: &'a [u8],
    changed: Option<(usize, usize)>,
) -> Option<Write<'a>> {
    let mut all = writes(desc, d, memory, changed)?;
    assert_eq!(all.len(), 1);
    all.pop()
}

impl Case {
    /// Where element `(x, y)` of a level lies, by the layout library.
    fn at(&self, mip: u32, layer: u32, x: u32, y: u32) -> usize {
        texture_layout(&self.desc).unwrap().planes[0].layout.offset(mip, x, y, layer).unwrap() as usize
    }

    fn level(&self, mip: u32, layer: u32) -> Vec<u8> {
        let t = texture_layout(&self.desc).unwrap();
        let (l, m) = (&t.planes[0].layout, &t.planes[0].layout.mips[mip as usize]);
        let mut out = Vec::new();
        for y in 0..m.height {
            for x in 0..m.width {
                let at = self.at(mip, layer, x, y);
                out.extend_from_slice(&self.memory[at..at + l.desc.element_bytes as usize]);
            }
        }
        out
    }
}

#[test]
fn padded_rows_are_written_packed_and_at_their_own_height() {
    for (format, w, h, block) in [(61, 100, 40, 1), (28, 70, 33, 1), (71, 100, 40, 4)] {
        let c = case(format, w, h, 1, 1);
        let last_row = h.div_ceil(block) - 1;
        assert!(c.at(0, 0, 0, 1) * h.div_ceil(block) as usize > c.level(0, 0).len(), "padded");
        let all = write(&c.desc, &c.d, &c.memory, None).unwrap();
        assert_eq!((all.rect, &*all.rows), ((0, 0, w, h), &c.level(0, 0)[..]));
        // One byte in row 5, then one in the last.
        let at = c.at(0, 0, 3, 5);
        let one = write(&c.desc, &c.d, &c.memory, Some((at, at))).unwrap();
        assert_eq!((one.rect, &*one.rows), ((0, 5 * block, w, block), &c.level(0, 0)[..]));
        let at = c.at(0, 0, 0, last_row);
        let end = write(&c.desc, &c.d, &c.memory, Some((at, at))).unwrap();
        assert_eq!(end.rect, (0, last_row * block, w, h - last_row * block));
    }
}

/// 256 wide R8: packed rows, so only the place of mip 0 is in question.
#[test]
fn mip_0_behind_the_smaller_mips_is_found_there() {
    let _serial = crate::test_serial::lock();
    // Both made before the first readability question: that snapshot of the mappings is kept a while.
    for c in [case(61, 256, 64, 4, 1), case(28, 70, 33, 4, 1)] {
        let w = c.d.width;
        let mip0 = c.level(0, 0);
        assert!(c.at(0, 0, 0, 0) > 0, "not at the start");
        let up = crate::target::made::linear_mip0(c.memory.as_ptr(), &c.desc, mip0.len() as u64);
        assert!(up.as_deref() == Some(&mip0[..]), "upload");
        let placed = crate::target::detile::detile_placed_cpu(
            c.memory.as_ptr() as u64, &c.desc, c.d, mip0.len() as u64, 0, 0,
        );
        assert!(placed.mip0.flatten().as_deref() == Some(&mip0[..]), "placed upload");
        let at = c.at(0, 0, 9, 7);
        let one = write(&c.desc, &c.d, &c.memory, Some((at, at))).unwrap();
        assert_eq!((one.rect, &*one.rows), ((0, 7, w, 1), &mip0[..]));
    }
}

#[test]
fn a_change_past_mip_0_writes_the_levels_it_reaches() {
    let c = case(28, 70, 33, 4, 2);
    let seen = |from: usize, to: usize| -> Vec<(u32, u32)> {
        let all = writes(&c.desc, &c.d, &c.memory, Some((from, to))).expect("not given up");
        for w in &all {
            assert!(*w.rows == c.level(w.mip, w.layer)[..], "mip {} layer {}", w.mip, w.layer);
        }
        all.iter().map(|w| (w.mip, w.layer)).collect()
    };
    let mip2 = c.at(2, 0, 1, 1);
    assert_eq!(seen(mip2, mip2), [(2, 0)]);
    // Mip 0 of one layer and the smallest mip of the next.
    assert_eq!(seen(c.at(0, 0, 0, 0), c.at(3, 1, 0, 0)), [(0, 0), (3, 1)]);
    // The padding behind a row's texels, in the last row of mip 0.
    let padding = c.at(0, 0, 69, 32) + 4;
    assert_eq!(seen(padding, padding), []);
    assert_eq!(writes(&c.desc, &c.d, &c.memory, None).unwrap().len(), 8, "all levels");
}
