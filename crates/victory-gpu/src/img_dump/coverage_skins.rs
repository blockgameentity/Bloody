//! The pre-skinned ped draws of a covered frame, one line each: which skinning output it read and a hash of what lay there. A shadow map's
//! caster and the visible mesh of one head must show the same hash; if not, the head throws a shadow of another pose on itself.

use std::fmt::Write as _;

use super::{Seen, skin_line};

/// The section for `draws` in the order they ran; the skinning dispatches among them are the `written` lines.
pub(super) fn table(draws: &[&Seen]) -> String {
    let mut out = String::new();
    for (n, d) in draws.iter().enumerate() {
        let Some((s, bytes, _)) = &d.skin else { continue };
        // The job record behind a dispatch's positions is not part of them.
        let end = (32 + s.writer.count as usize * s.writer.stride as usize).min(bytes.len());
        let hash = xxhash_rust::xxh3::xxh3_64(&bytes[32.min(end)..end]);
        let what = if s.dispatched { "written".to_owned() } else { format!("{} | {}", d.label, d.draw) };
        let _ = writeln!(out, "#{n} positions={hash:016x} {what} |{}", skin_line(s, bytes));
    }
    if out.is_empty() { out } else { format!("== skinning outputs, as each draw read them\n{out}\n") }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::img_dump::coverage::Skin;
    use crate::skin_alloc::Writer;

    fn drawn(x: f32, label: &str, dispatched: bool) -> Seen {
        let writer = Writer { hash: "043bea6cf0fba4c9".into(), job: 1, count: 2, stride: 12, inputs: Default::default(), seq: 0 };
        let mut bytes = vec![0u8; 32];
        (0..6).for_each(|_| bytes.extend(x.to_le_bytes()));
        if dispatched {
            bytes.extend([9; 16]);
        }
        let skin = Skin { writer, start: 0x1000, offset: 0, bytes: bytes.len() as u64, dispatched, inputs: Vec::new() };
        Seen {
            graph: Vec::new(),
            skin: Some((skin, bytes, Vec::new())),
            color: None,
            depth: None,
            first: false,
            draw: "mesh 1x1x1 in 512x512 depth only".into(),
            label: label.into(),
            tables: String::new(),
        }
    }

    #[test]
    fn a_caster_of_another_pose_shows_another_hash_than_the_visible_head() {
        let all = [drawn(1.0, "", true), drawn(1.0, "caster", false), drawn(2.0, "head", false)];
        let text = table(&all.iter().collect::<Vec<_>>());
        let hash = |i: usize| text.lines().nth(i + 1).and_then(|l| l.split_whitespace().nth(1)).map(str::to_owned).expect("a line a draw");
        assert_eq!(hash(0), hash(1), "the job record behind a dispatch is not part of the positions: {text}");
        assert_ne!(hash(1), hash(2), "{text}");
        assert!(text.contains("caster | mesh 1x1x1 in 512x512 depth only"), "{text}");
        assert!(table(&[]).is_empty());
    }
}
