use std::path::{Path, PathBuf};

use super::*;

fn get(fields: &[(String, u64)], name: &str) -> Option<u64> {
    fields.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
}

#[test]
fn bytes_are_summed_by_owner_and_place() {
    let mut live = Live::new();
    let mut add = |id, owner, place, bytes| {
        live.insert((1, id), Entry { owner, place, bytes });
    };
    add(1, "image_block", Place::Vram, 256);
    add(2, "image_block", Place::Vram, 64);
    add(3, "crates/victory-vulkan/src/staging/mod.rs", Place::Host, 7);
    add(4, "crates/victory-vulkan/src/mirror.rs", Place::Import, 1000);
    let f = fields_of(&live);
    assert_eq!(get(&f, "vram_alloc.image_block.bytes"), Some(320));
    assert_eq!(get(&f, "vram_alloc.image_block.n"), Some(2));
    assert_eq!(get(&f, "vram_alloc.total.bytes"), Some(320), "neither host memory nor imports");
    assert_eq!(get(&f, "vk_host.staging.bytes"), Some(7));
    assert_eq!(get(&f, "vk_import.total.bytes"), Some(1000));
}

#[test]
fn a_freed_allocation_leaves_the_ledger() {
    let key = (u64::MAX, 77);
    let has = || LIVE.lock().as_ref().is_some_and(|l| l.live.contains_key(&key));
    note(key, Entry { owner: "x", place: Place::Vram, bytes: 1 });
    assert!(has());
    forget(key);
    assert!(!has());
    forget(key);
}

#[test]
fn peak_bytes_and_6gib_headroom_track_transient_spikes() {
    let mut t = Tracker::default();
    t.insert((1, 1), Entry { owner: "image_block", place: Place::Vram, bytes: 4 << 30 });
    t.insert((1, 2), Entry { owner: "dxr_record_storage", place: Place::Vram, bytes: 3 << 30 });
    t.insert((1, 3), Entry { owner: "staging", place: Place::Host, bytes: 128 << 20 });
    // Release the transient spike: live drops, peak stays high.
    t.remove((1, 2));
    assert_eq!(t.live_total[Place::Vram.index()], 4 << 30);
    assert_eq!(t.peak_total[Place::Vram.index()], 7 << 30);
    assert_eq!(t.live_total[Place::Host.index()], 128 << 20);
    let pf = peak_fields_of(&t);
    assert_eq!(get(&pf, "vram_alloc.peak_total.bytes"), Some(7 << 30));
    assert_eq!(get(&pf, "vram_alloc.dxr_record_storage.peak_bytes"), Some(3 << 30));
    assert_eq!(get(&pf, "vram_alloc.image_block.peak_bytes"), Some(4 << 30));
    assert_eq!(get(&pf, "vk_host.peak_total.bytes"), Some(128 << 20));
    assert_eq!(get(&pf, "vram_alloc.over_6gib_bytes"), Some(0));
    // Push live over 6 GiB to verify exact delta reporting.
    t.insert((1, 4), Entry { owner: "image_block", place: Place::Vram, bytes: 3 << 30 });
    let pf = peak_fields_of(&t);
    assert_eq!(get(&pf, "vram_alloc.over_6gib_bytes"), Some(1 << 30));
    assert_eq!(get(&pf, "vram_alloc.image_block.peak_bytes"), Some(7 << 30));
}

#[test]
fn compact_4k_switch_defaults_off_and_accepts_truthy_values() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("junk")] {
        assert!(!parse_compact_4k(off), "{off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
        assert!(parse_compact_4k(on), "{on:?}");
    }
}

#[test]
fn an_owner_is_named_by_its_file() {
    assert_eq!(owner_name("crates/victory-gpu/src/phys/vram_shadow/device.rs"), "phys_vram_shadow_device");
    assert_eq!(owner_name("/home/x/src/repo/crates/victory-vulkan/src/staging/mod.rs"), "staging");
    assert_eq!(owner_name("image_dedicated"), "image_dedicated");
}

#[test]
fn a_type_is_vram_by_its_heap() {
    let mut p = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        ..Default::default()
    };
    p.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    p.memory_type_count = 3;
    p.memory_types[1].heap_index = 1;
    let local = local_types(&p);
    assert_eq!(local, 0b101);
    assert_eq!(place_of(local, 2), Place::Vram);
    assert_eq!(place_of(local, 1), Place::Host);
    assert_eq!(place_of(local, 32), Place::Host, "a type no adapter has");
}

/// The caller's file is what `Heap` and its wrappers are counted under.
#[test]
fn the_wrappers_pass_their_caller_on() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (file, functions) in [
        ("heap.rs", &["pub unsafe fn new(", "pub unsafe fn new_shared(", "pub(crate) unsafe fn new_with_usage("][..]),
        ("device/memory.rs", &["pub unsafe fn heap(", "pub unsafe fn heap_cached_addressed("]),
        ("device_heap.rs", &["pub fn new(", "pub fn new_all_queues(", "fn make("]),
        ("staging/memory.rs", &["pub fn new(", "pub fn with_families("]),
    ] {
        let text = std::fs::read_to_string(src.join(file)).unwrap();
        for f in functions {
            let at = text.find(f).unwrap_or_else(|| panic!("{file}: no {f}"));
            let before = text[..at].trim_end();
            assert!(before.ends_with("#[track_caller]"), "{file}: {f} hides its caller from the ledger");
        }
    }
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "gates") {
                sources(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_allocation_goes_around_the_ledger() {
    let mut files = Vec::new();
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    for dir in ["src", "../victory-gpu/src", "../../apps/victory/src"] {
        sources(&here.join(dir), &mut files);
    }
    assert!(files.len() > 100, "the sources were found");
    let mut around = Vec::new();
    for file in files {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        if name.contains("tests") || name.starts_with("vram_ledger") {
            continue;
        }
        let text = std::fs::read_to_string(&file).unwrap();
        for call in [".allocate_memory(", ".free_memory("] {
            if text.contains(call) {
                around.push(format!("{} {call}", file.display()));
            }
        }
    }
    assert!(around.is_empty(), "use vram_ledger::Ledger: {around:#?}");
}
