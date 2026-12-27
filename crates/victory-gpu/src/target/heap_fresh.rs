//! A texture only the resource heap names is made again when its memory changed after its image was made.
//!
//! A write into a texture's memory marks its image ([`super::dirty`]) and the next *bind* makes it again. A texture a shader finds by its heap
//! index has no next bind: the title does not rewrite a descriptor that did not change, and the heap scan passes over slots it has stamped.
//! `residency::reclaim_dead_targets` looked at such marks only while VRAM was short, so a texture streamed in late showed its first bytes
//! until something else stamped its slot.
//!
//! The thread `heap-fresh` looks at the marks ten times a second: those of placed textures with a slot in the heap whose memory was quiet for
//! [`QUIET_MS`] (or written for `MAX_DEFER_MS`) are compared with their memory and, when it differs, made again as before a bake
//! ([`super::freshen`]): in place when that is possible (the slots stand), else as a new image, made before the slots are stamped again. An image the GPU wrote or copied
//! into is left alone, and so is one whose memory is not mapped now. At most [`PASS_BYTES`] a pass, last written first.
//!
//! `VICTORY_HEAP_FRESH=0` = the old behaviour. Counters `heap_fresh.*`: `same`, `remade`, `gone`, `kept` (GPU contents), `unmapped`,
//! `waiting` (left for the next pass), `arrays` (remade or gone, with layers).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use rustc_hash::FxHashMap;

use super::freshen::{Fresh, freshen_with};
use super::{dirty, made};

const EVERY: Duration = Duration::from_millis(100);
/// Longer than the quiet time of a bind (`VICTORY_DIRTY_QUIET_MS`): a stamp after this look takes the mark itself.
pub(super) const QUIET_MS: u64 = 100;
const PASS_BYTES: u64 = 16 << 20;
const LOGGED: u64 = 64;

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        mod tally { $(pub(super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("heap_fresh.", stringify!($name)).to_owned(), tally::$name.load(Relaxed)));)*
        }
    };
}
tallies!(same, remade, gone, kept, unmapped, waiting, arrays);

/// Starts the thread, once (`list::heap_roots`, with its own worker).
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("VICTORY_HEAP_FRESH").is_some_and(|v| v == "0") {
            return;
        }
        crate::counters::register_provider(fields);
        let run = || {
            super::content_hash::BESIDE_TITLE.set(true);
            let mut looked = Looked::default();
            loop {
                std::thread::sleep(EVERY);
                if crate::record::shared().is_some() {
                    pass(&mut looked, dirty::now_ms(), PASS_BYTES, again);
                }
            }
        };
        if let Err(why) = std::thread::Builder::new().name("heap-fresh".into()).spawn(run) {
            tracing::warn!(%why, "no heap-fresh thread: a heap texture written late keeps its old image");
        }
    });
}

/// Nothing reads these images for the last time, as before a bake, but they may be on screen.
fn again(key: usize) -> Fresh {
    freshen_with(key, &mut 0, crate::pipeline::vulkan::remake_placed_shown).0
}

/// The marks that need no second look, by the number of the mark: a new write is a new mark.
#[derive(Default)]
struct Looked(FxHashMap<usize, u64>);

/// One look at the marks; how many images were not those of their memory.
fn pass(looked: &mut Looked, now: u64, mut bytes: u64, mut fresh: impl FnMut(usize) -> Fresh) -> usize {
    let mut marks = dirty::settled(now, QUIET_MS);
    marks.sort_unstable_by_key(|m| std::cmp::Reverse(m.last_ms));
    let mut then = std::mem::take(&mut looked.0);
    let mut old = 0;
    for m in marks {
        let key = m.key;
        if then.remove(&key) == Some(m.seq) {
            looked.0.insert(key, m.seq);
            continue;
        }
        let ours = crate::list::heap_owners::has(key as u64) && super::DESCRIPTIONS.get(key).is_some_and(|d| !d.gpu_writable());
        let kept = ours && made::copied::must_stay(key);
        if !ours || kept {
            tally::kept.fetch_add(u64::from(kept), Relaxed);
            looked.0.insert(key, m.seq);
            continue;
        }
        let Some((start, end)) = made::span_of_made(key) else { continue };
        if crate::resource::readable_end(start).is_none_or(|r| r < end) {
            tally::unmapped.fetch_add(1, Relaxed);
            continue;
        }
        // One larger than a whole pass goes alone.
        if end - start > bytes && bytes < PASS_BYTES {
            tally::waiting.fetch_add(1, Relaxed);
            continue;
        }
        bytes = bytes.saturating_sub(end - start);
        let shape = super::TARGETS.with_ref(key, |t| t.image.description());
        let got = fresh(key);
        let n = match got {
            Fresh::Same => &tally::same,
            Fresh::Remade => &tally::remade,
            Fresh::Gone => &tally::gone,
        };
        let n = n.fetch_add(1, Relaxed);
        if got == Fresh::Same {
            continue;
        }
        old += 1;
        let layers = shape.map_or(0, |d| d.layers);
        let array = layers > 1 && tally::arrays.fetch_add(1, Relaxed) < LOGGED;
        if n < LOGGED || array {
            tracing::info!(
                memory = format_args!("{start:#x}..{end:#x}"), format = shape.map_or(0, |d| d.format.as_raw()),
                size = ?shape.map_or((0, 0), |d| (d.width, d.height)), mips = shape.map_or(0, |d| d.mips), layers, ?got,
                first_write_ms_ago = now.saturating_sub(m.first_ms), last_write_ms_ago = now.saturating_sub(m.last_ms),
                frame = crate::frame::current(), "a heap texture was older than its memory"
            );
        }
    }
    old
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceDesc;

    const LATER: u64 = 1 << 40;

    fn image(key: usize, buf: &[u8], slot: Option<u64>) -> u64 {
        let desc = ResourceDesc::sampled(71, 64, 64);
        made::uploaded(key, buf.as_ptr() as u64, buf.len() as u64, &desc);
        crate::target::DESCRIPTIONS.insert(key, desc);
        if let Some(slot) = slot {
            crate::list::heap_owners::note(slot, key as u64);
        }
        buf.as_ptr() as u64
    }

    fn asked(looked: &mut Looked, now: u64, bytes: u64, ours: &[usize]) -> Vec<usize> {
        let mut keys = Vec::new();
        pass(looked, now, bytes, |key| {
            if ours.contains(&key) {
                keys.push(key);
            }
            freshen_as(key)
        });
        keys
    }

    fn freshen_as(key: usize) -> Fresh {
        crate::target::freshen::freshen_with(key, &mut 0, |_, _| true).0
    }

    #[test]
    fn a_heap_texture_written_after_its_image_was_made_is_made_again_without_a_bind() {
        let _serial = crate::test_serial::lock();
        let (heap, table) = (0xF4E6_1000usize, 0xF4E6_2000usize);
        let (mut a, mut b) = (vec![0u8; 0x2000], vec![0u8; 0x2000]);
        let at = [image(heap, &a, Some(0x7100)), image(table, &b, None)];
        a.fill(9);
        b.fill(9);
        for start in at {
            assert_eq!(made::memory_changed(start, start + 0x2000), 1);
        }
        let mut looked = Looked::default();
        assert!(asked(&mut looked, dirty::now_ms(), PASS_BYTES, &[heap, table]).is_empty(), "still being written");
        assert_eq!(asked(&mut looked, LATER, PASS_BYTES, &[heap, table]), [heap], "a texture of a root table has its next bind");
        assert!(!dirty::is_dirty(heap) && dirty::is_dirty(table));
        assert!(asked(&mut looked, LATER, PASS_BYTES, &[heap, table]).is_empty(), "once");
        crate::list::heap_owners::take(heap as u64);
        crate::target::retire(heap);
        crate::target::retire(table);
    }

    #[test]
    fn what_the_gpu_copied_stays_and_the_bytes_of_a_pass_are_bounded() {
        let _serial = crate::test_serial::lock();
        let keys = [0xF4E6_3000usize, 0xF4E6_4000, 0xF4E6_5000];
        let mut bufs = [vec![0u8; 0x2000], vec![0u8; 0x2000], vec![0u8; 0x2000]];
        for (i, (&key, buf)) in keys.iter().zip(&mut bufs).enumerate() {
            let start = image(key, buf, Some(0x7200 + i as u64 * 32));
            if i == 0 {
                made::copied::note_only(key);
            }
            buf.fill(9);
            made::memory_changed(start, start + 0x2000);
        }
        let mut looked = Looked::default();
        let first = asked(&mut looked, LATER, 0x2000, &keys);
        assert_eq!(first.len(), 1, "room for one");
        let second = asked(&mut looked, LATER, 0x2000, &keys);
        assert_eq!(second.len(), 1);
        assert!(first[0] != second[0] && !first.contains(&keys[0]) && !second.contains(&keys[0]), "the copy would be lost");
        for key in keys {
            crate::list::heap_owners::take(key as u64);
            crate::target::retire(key);
        }
    }
}
