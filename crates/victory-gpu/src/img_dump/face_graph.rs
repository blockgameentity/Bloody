//! Optional GPU snapshots of the expression graph. Use VICTORY_FACE_GRAPH=1
//! with draw coverage. With `=extract`, observe extraction only so that no
//! diagnostic copy can serialize the earlier scratch producers. Copy just
//! the selected slices in stream order, before later jobs overwrite them.
//! A comma-separated list of eight-digit hashes selects a narrower chain.
use super::{Part, part, stamped, word};
use crate::object::This;
use std::sync::OnceLock;

fn layout(hash: &str) -> Option<(usize, usize)> {
    // Offset of the constants in root table 0 and minimum number of CB words
    // needed to select the slices. The complete constants go in the file too.
    Some(match hash {
        "93965358" => (0xe0, 16),
        "f6ebcfb5" => (0x60, 13),
        "16834d4e" => (0x80, 13),
        "44f78490" | "37c17107" | "814e62c4" | "a5008a46" => (0x60, 8),
        "b43d76cd" => (0x60, 6),
        "5f723d30" => (0x40, 9),
        "0b9a2877" => (0x40, 3),
        _ => return None,
    })
}

fn ranges(hash: &str, cb: &[u8], mut take: impl FnMut(usize, u64, u64)) {
    let w = |i| word(cb, i);
    let mut halves = |slot, index: u64, n: u64| {
        let start = 2 * index;
        take(slot, start & !3, (2 * n.min(65536) + (start & 3)).next_multiple_of(4).min(128 << 10));
    };
    match hash {
        "93965358" => {
            let n = w(1);
            // t75 is a typed half view. t74 maps each mesh vertex to a
            // triple of graph indices or 0xffff (no graph deformation).
            halves(0x40, w(15), 3 * n);
            take(0x60, 0, (4 * n).min(96 << 10));
            take(0xc0, w(12), (28 + 12 * n).min(192 << 10));
            take(0x20, 0, 512 << 10);
            take(0x80, 0, 64 << 10);
        }
        "f6ebcfb5" => take(0x40, w(12), 96 << 10),
        "16834d4e" => take(0x60, w(12), 96 << 10),
        "44f78490" => {
            // Gather's arena offsets count 16-byte blocks.
            take(0x40, 16 * w(0), 64 << 10);
            take(0, 16 * w(1), 128 << 10);
            take(0x20, 16 * w(2), 64 << 10);
        }
        "a5008a46" => {
            // SmallMatMul accumulates its result into an existing MxN
            // array. Each argument is a block offset into a half arena.
            let (m, k, n) = (w(4), w(5), w(6));
            halves(0x40, 8 * w(0), m * n);
            halves(0, 8 * w(1), m * k);
            halves(0x20, 8 * w(2), k * n);
        }
        "b43d76cd" => {
            // Scatter contains one half and one u32 index per input.
            // The sparse output can extend well past the end of this job.
            halves(0x40, 8 * w(0), 8192);
            halves(0, 8 * w(1), 4096);
            halves(0x20, 8 * w(2), 8192);
        }
        "5f723d30" => {
            // SliceCopyAligned reads row w6 from a row stride of w5.
            halves(0, 8 * w(0), 4096);
            let start = (8 * w(1) + w(7)).saturating_add(w(5) * w(6));
            if start <= u64::MAX / 2 {
                halves(0x20, start & !3, 4096);
            }
        }
        "37c17107" | "814e62c4" => {
            let (out, input) = if hash == "37c17107" { (0x40, 0x20) } else { (0x20, 0x40) };
            halves(out, 8 * w(0), w(6));
            halves(input, 8 * w(1), w(5));
            take(0, 16 * w(2), 4096);
        }
        "0b9a2877" => {
            halves(0, w(0), w(2));
            halves(0x20, w(1), w(2));
        }
        _ => {}
    }
}

pub(in crate::img_dump) fn capture(this: This) -> Option<(String, Vec<Part>)> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    let mode = MODE.get_or_init(|| {
        let v = std::env::var("VICTORY_FACE_GRAPH").ok()?;
        match v.as_str() {
            "extract" => Some("93965358".to_owned()),
            "0" | "" => None,
            _ => Some(v),
        }
    }).as_ref()?;
    let (hash, (slot, min_words)) = crate::indirect_audit::with_compute_shader(this as usize, |name, ready| {
        let hash = name.get(..8)?;
        let spec = layout(hash)?;
        (ready && (mode == "1" || mode.split(',').any(|h| hash.eq_ignore_ascii_case(h.trim())))).then(|| (hash.to_owned(), spec))
    })??;
    let (_, table) = crate::list::roots::parameters_in(this, true).into_iter().find(|&(n, _)| n == 0)?;
    let t = part("t0", table, slot as u64 + 32)?;
    let crate::descriptor::View::Constant(cbv, size) = crate::descriptor::view(table.checked_add(slot as u64)?)? else { return None };
    let cb = part("cb", cbv, u64::from(size).min(128))?;
    let mut parts = Vec::new();
    if cb.cpu.len() >= 4 * min_words {
        ranges(&hash, &cb.cpu, |at, skip, cap| parts.extend(stamped::view(&t.cpu, at, skip, cap)));
    }
    parts.extend([t, cb]);
    Some((hash, parts))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slices(shader: &str, words: &[(usize, u32)]) -> Vec<(usize, u64, u64)> {
        let mut cb = [0; 64];
        for &(i, w) in words {
            cb[4*i..4*i+4].copy_from_slice(&w.to_le_bytes());
        }
        let mut got = Vec::new();
        ranges(shader, &cb, |slot, at, len| got.push((slot, at, len)));
        got
    }

    #[test]
    fn head_position_rows_and_half_offsets_are_in_different_units() {
        let got = slices("93965358", &[(1, 6686), (12, 0x13984), (15, 23)]);
        assert_eq!(got[..3], [(0x40, 44, 40120), (0x60, 0, 26744), (0xc0, 0x13984, 0x13984)]);
    }

    #[test]
    fn small_matmul_uses_half_strides_and_saturates_diagnostic_sizes() {
        let cb = [(0, 67), (1, 25), (2, 32), (4, 29), (5, 16), (6, 3)];
        assert_eq!(slices("a5008a46", &cb), [(0x40, 1072, 176), (0, 400, 928), (0x20, 512, 96)]);
        let hostile = (0..9).map(|i| (i, u32::MAX)).collect::<Vec<_>>();
        for shader in ["a5008a46", "b43d76cd", "5f723d30"] {
            assert!(slices(shader, &hostile).iter().all(|&(_, _, len)| len <= 128 << 10));
        }
    }

    #[test]
    fn graph_blocks_and_partial_halves_are_bounded() {
        let rows = [(0, 2), (1, 3), (2, 4), (5, 65), (6, 32)];
        assert_eq!(slices("37c17107", &rows), [(0x40, 32, 64), (0x20, 48, 132), (0, 64, 4096)]);
        assert_eq!(slices("814e62c4", &rows)[0], (0x20, 32, 64));
        assert_eq!(slices("0b9a2877", &rows), [(0, 4, 8), (0x20, 4, 12)]);
        assert!(slices("93965358", &[(1, u32::MAX)]).iter().all(|&(_, _, len)| len <= 512 << 10));
        assert!(layout("ffffffff").is_none());
    }
}
