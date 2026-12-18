use super::*;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};
use super::super::stamp::stamp_slot;

/// 32-byte slots, 32-aligned, in one buffer.
struct Slots(Vec<[u64; 4]>);

impl Slots {
    fn new(n: usize) -> Self {
        Slots(vec![[0u64; 4]; n + 1])
    }
    fn at(&self, i: usize) -> u64 {
        ((self.0.as_ptr() as u64 + 31) & !31) + i as u64 * 32
    }
}

fn bytes(slot: u64) -> [u8; 32] {
    // SAFETY: a 32-byte slot.
    unsafe { (slot as *const [u8; 32]).read() }
}

fn word(slot: u64, i: u64) -> u32 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 4 * i) as *const u32).read() }
}

fn addr_of(slot: u64) -> u64 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 16) as *const u64).read() }
}

/// Copies slot `from` over slot `to` whole, as the title's table fill does.
fn copy(from: u64, to: u64) {
    // SAFETY: two 32-byte slots, possibly the same one (`copy`, not `copy_nonoverlapping`).
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, 32) };
}

struct On;
impl On {
    fn new(on: bool) -> Self {
        TEST_ON.with(|t| t.set(Some(on)));
        clear();
        On
    }
}
impl Drop for On {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        clear();
    }
}

fn placed_view(addr: u64) -> ([u32; 14], [u32; 16]) {
    let desc = ResourceDesc::sampled(28, 512, 512);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let mut view_words = [0u32; 16];
    (view_words[0], view_words[1]) = (28, 4);
    (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
    (res_words, view_words)
}

#[test]
fn a_remembered_constant_view_follows_its_import() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let base = 0x6300_0000_0000u64;
    hold_import(base, 1 << 20, 3, 0xd300_0000_0000);
    let s = Slots::new(2);
    let (sa, sb) = (s.at(0), s.at(1));
    crate::descriptor::test_record(sa, View::Constant(base + 0x100, 0x40));
    crate::descriptor::test_record(sb, View::Constant(base + 0x100, 0x40));
    assert_eq!(stamp_slot(sa), Stamp::Done);
    assert_eq!(addr_of(sa), 0xd300_0000_0100);
    let before = totals();
    // Same record in another slot: from the memo, same words.
    assert_eq!(stamp_slot(sb), Stamp::Done);
    assert_eq!((addr_of(sb), word(sb, 3)), (0xd300_0000_0100, 0x40));
    assert_eq!(totals()[C::Hit as usize] - before[C::Hit as usize], 1, "a memo hit");
    // A copy of the stamped slot: a hit that writes nothing.
    copy(sa, sb);
    assert_eq!(stamp_slot(sb), Stamp::Done);
    assert_eq!(totals()[C::Unwritten as usize] - before[C::Unwritten as usize], 1);
    // The import moves: the remembered view gets the new address.
    // Mark `sb` as in-heap to verify memo writes inside the heap still enter `stamp_index`.
    retire_imports(base, base + (1 << 20));
    hold_import(base, 1 << 20, 4, 0xd400_0000_0000);
    {
        let _heap = super::super::heap_roots::tests::TestRangeGuard::new(sb, sb + 32);
        assert_eq!(stamp_slot(sb), Stamp::Done);
        assert_eq!(addr_of(sb), 0xd400_0000_0100);
        assert_eq!(super::super::stamp_index::target_of(sb), Some(base + 0x100), "indexed as a full stamp is");
    }
    // No import at all: the title's pointer, as without the memo.
    let prev = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    retire_imports(base, base + (1 << 20));
    stamp_slot(sb);
    assert_eq!(addr_of(sb), crate::resource::device_address_of(base + 0x100));
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(prev));
}

#[test]
fn a_remembered_texture_slot_holds_until_its_key_is_retired_or_the_frame_ends() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let desc = ResourceDesc::sampled(28, 512, 512);
    // Title memory lies below 1 TiB: a placed record names such an address whole (nothing reads it).
    let addr = 0x70_0000_0000u64;
    hold_import(addr, 1 << 16, 5, 0xd500_0000_0000);
    let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 4321;
    crate::pipeline::vulkan::test_seed_placed_slot(addr, &desc, 0, 28, slot_no);
    let (res_words, view_words) = placed_view(addr);
    let s = Slots::new(2);
    let (sa, sb) = (s.at(0), s.at(1));
    crate::descriptor::test_record(sa, View::Placed(false, res_words, view_words));
    crate::descriptor::test_record(sb, View::Placed(false, res_words, view_words));
    assert_eq!(stamp_slot(sa), Stamp::Done);
    let stamped = word(sa, 6);
    assert_eq!(stamped & 0xffff_f, slot_no & 0xffff_f, "the cached slot");
    // The image's slot is forgotten without a retire: the memo still answers
    // (which is what shows it is used), with the same words.
    crate::pipeline::vulkan::forget_texture_slots(addr as usize);
    assert_eq!(stamp_slot(sb), Stamp::Done);
    assert_eq!(word(sb, 6), stamped);
    // A retire of the key: the next stamp goes the whole way and owes the image.
    super::super::table_shared::bump_key(addr as usize);
    assert_eq!(stamp_slot(sb), Stamp::Owed);
    super::super::tex_lazy::retire_range(sb, sb + 32);
    // Seeded again and remembered again; a new frame is a whole stamp too.
    crate::pipeline::vulkan::test_seed_placed_slot(addr, &desc, 0, 28, slot_no);
    assert_eq!(stamp_slot(sa), Stamp::Done);
    crate::pipeline::vulkan::forget_texture_slots(addr as usize);
    assert_eq!(stamp_slot(sb), Stamp::Done, "same frame: remembered");
    crate::frame::test_advance();
    assert_eq!(stamp_slot(sb), Stamp::Owed, "next frame: looked up");
    super::super::tex_lazy::retire_range(sb, sb + 32);
    retire_imports(addr, addr + (1 << 16));
}

/// A small deterministic generator (no extra crates in tests).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Resource objects the workload's kind-0 records name (made once: both runs name the same ones).
struct Objects {
    /// Buffers, with the title address of each one's bytes.
    buffers: [(usize, u64); 2],
    /// Textures, with what their sampled-slot cache is keyed by.
    textures: [(usize, Option<(usize, ResourceDesc)>); 2],
}

impl Objects {
    fn new() -> Self {
        let buffer = || {
            let b = crate::resource::test_buffer(4096);
            (b as usize, crate::resource::buffer_bytes(b).expect("a buffer").0 as u64)
        };
        let texture = || {
            let t = crate::resource::test_committed(ResourceDesc::sampled(28, 64, 64));
            (t as usize, crate::resource::texture_memory(t).map(|(p, d)| (p as usize, d)))
        };
        Objects { buffers: [buffer(), buffer()], textures: [texture(), texture()] }
    }

    fn seed(&self, k: usize, slot: u32) {
        let (key, mem) = self.textures[k];
        crate::pipeline::vulkan::test_seed_sampled_slot_with(key, crate::target::Plane::Default, 0, slot, mem);
    }

    /// A view of one of them (kind 0).
    fn view(&self, rng: &mut Rng) -> View {
        match rng.below(4) as usize {
            k @ 0..=1 => View::Shader(self.buffers[k].0, None),
            k => View::Shader(self.textures[k - 2].0, None),
        }
    }
}

/// One round of a random workload: records written, copied and stamped, imports moved and
/// texture slots seeded and retired between rounds, resources released (their entries freed).
/// Answers every slot's bytes after each step.
fn workload(memo: bool, tex_base: u64, objects: &Objects) -> Vec<[u8; 32]> {
    let _on = On::new(memo);
    let base = 0x6500_0000_0000u64;
    let desc = ResourceDesc::sampled(28, 512, 512);
    hold_import(base, 1 << 20, 6, 0xd600_0000_0000);
    hold_import(tex_base, 8 << 16, 7, 0xd700_0000_0000);
    for k in 0..4u64 {
        let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 100 + k as u32;
        crate::pipeline::vulkan::test_seed_placed_slot(tex_base + (k << 16), &desc, 0, 28, slot_no);
    }
    for k in 0..2 {
        objects.seed(k, 40 + k as u32);
    }
    let s = Slots::new(64);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut out = Vec::new();
    for step in 0..4000 {
        let i = rng.below(64) as usize;
        match rng.below(16) {
            0..=3 => {
                let at = base + rng.below(64) * 256;
                crate::descriptor::test_record(s.at(i), View::Constant(at, 256));
            }
            4..=5 => {
                let (res, view) = placed_view(tex_base + (rng.below(4) << 16));
                crate::descriptor::test_record(s.at(i), View::Placed(false, res, view));
            }
            6..=7 => copy(s.at(rng.below(64) as usize), s.at(i)),
            8 if step % 97 == 0 => {
                // The constant buffer import moves.
                retire_imports(base, base + (1 << 20));
                hold_import(base, 1 << 20, 6, 0xd600_0000_0000 + (step as u64) * 0x10_0000);
            }
            9 if step % 61 == 0 => {
                // A texture image retired and made again in another slot.
                let k = rng.below(4);
                crate::pipeline::vulkan::forget_texture_slots((tex_base + (k << 16)) as usize);
                super::super::table_shared::bump_key((tex_base + (k << 16)) as usize);
                let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 200 + step as u32 % 64;
                crate::pipeline::vulkan::test_seed_placed_slot(tex_base + (k << 16), &desc, 0, 28, slot_no);
            }
            10 if step % 211 == 0 => crate::frame::test_advance(),
            11 => crate::descriptor::test_record(s.at(i), objects.view(&mut rng)),
            12 if step % 89 == 0 => {
                // The title releases a resource: records of its views name nothing now (a view
                // of it written later takes a new entry).
                let k = rng.below(4) as usize;
                crate::descriptor::forget(if k < 2 { objects.buffers[k].0 } else { objects.textures[k - 2].0 });
            }
            13 if step % 67 == 0 => {
                // A resource texture's image retired (its slot forgotten, its key bumped as
                // `made::retire` does) and bound again in another slot.
                let k = rng.below(2) as usize;
                crate::pipeline::vulkan::forget_texture_slots(objects.textures[k].0);
                super::super::table_shared::bump_key(objects.textures[k].0);
                objects.seed(k, 300 + step as u32 % 64);
            }
            _ => {
                stamp_slot(s.at(i));
            }
        }
        if step % 50 == 49 {
            // The stamp words (size, device address, word 6): the record words name a placed
            // view by a shape number the process hands out, which differs between the runs.
            out.extend((0..64).map(|j| {
                let mut b = bytes(s.at(j));
                b[..12].fill(0);
                b[28..].fill(0);
                b
            }));
        }
    }
    retire_imports(base, base + (1 << 20));
    retire_imports(tex_base, tex_base + (8 << 16));
    for k in 0..4u64 {
        crate::pipeline::vulkan::forget_texture_slots((tex_base + (k << 16)) as usize);
    }
    for &(key, _) in &objects.buffers {
        crate::descriptor::forget(key);
    }
    for &(key, _) in &objects.textures {
        crate::pipeline::vulkan::forget_texture_slots(key);
        crate::descriptor::forget(key);
    }
    // Slot addresses differ between the two runs: compare what the slots hold.
    out
}

#[test]
fn a_random_workload_stamps_the_same_bytes_with_and_without_the_memo() {
    let _serial = crate::test_serial::lock();
    // The same texture addresses in both runs (they are in the record words), below 1 TiB as
    // title memory is, so a placed record names its view whole (nothing reads the memory).
    let tex_base = 0x71_0000_0000u64;
    let objects = Objects::new();
    let before = totals();
    let with = workload(true, tex_base, &objects);
    let after = totals();
    let d = |c: C| after[c as usize] - before[c as usize];
    eprintln!(
        "memo: hit {} (kind 0: {}) unwritten {} fill {} miss_frame {} miss_key {} miss_entry {} readdress {}",
        d(C::Hit),
        d(C::Kind0Hit),
        d(C::Unwritten),
        d(C::Fill),
        d(C::MissFrame),
        d(C::MissKey),
        d(C::MissEntry),
        d(C::Readdress)
    );
    assert!(d(C::Hit) > 500 && d(C::Unwritten) > 50 && d(C::MissKey) > 0 && d(C::Readdress) > 0, "the workload reaches every memo path");
    assert!(d(C::Kind0Hit) > 50 && d(C::MissEntry) > 0, "and the kind-0 ones");
    let without = workload(false, tex_base, &objects);
    assert_eq!(with.len(), without.len());
    let differ = with.iter().zip(&without).filter(|(a, b)| a != b).count();
    if let Some((k, (a, b))) = with.iter().zip(&without).enumerate().find(|(_, (a, b))| a != b) {
        eprintln!("first difference: snapshot {} slot {}\n  memo {a:02x?}\n  full {b:02x?}", k / 64, k % 64);
    }
    assert_eq!(differ, 0, "slot snapshots that differ between memo on and off");
}

#[test]
fn a_table_slot_left_out_of_the_index_still_makes_its_table_stale_on_a_retire() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let base = 0x6700_0000_0000u64;
    hold_import(base, 1 << 20, 13, 0xda00_0000_0000);
    let s = Slots::new(4);
    let (heap_like, table) = (s.at(0), s.at(2));
    crate::descriptor::test_record(heap_like, View::Constant(base + 0x200, 0x40));
    assert_eq!(stamp_slot(heap_like), Stamp::Done);
    // The title copies the stamped record into a table: the table's slot is a hit that holds
    // its stamp already, and is not indexed.
    copy(heap_like, table);
    let before = totals();
    assert!(super::super::table_cache::stamp_table_slots(table));
    assert_eq!(totals()[C::Unwritten as usize] - before[C::Unwritten as usize], 1);
    assert_eq!(super::super::stamp_index::target_of(table), None, "left out of the index");
    let mut cache = super::super::table_cache::TableStampCache::default();
    cache.insert(table, super::super::table_cache::generation());
    // A retire far from it (another 64 MiB granule) keeps the table cached...
    super::super::stamp_index::retired(base + (1 << 30), base + (1 << 30) + 4096);
    assert!(cache.contains(table, super::super::table_cache::generation()));
    // ...a retire of its buffer's import does not.
    retire_imports(base, base + (1 << 20));
    super::super::stamp_index::retired(base, base + (1 << 20));
    assert!(!cache.contains(table, super::super::table_cache::generation()), "stale: stamped again at its next bind");
    hold_import(base, 1 << 20, 14, 0xdb00_0000_0000);
    assert!(super::super::table_cache::stamp_table_slots(table));
    assert_eq!(addr_of(table), 0xdb00_0000_0200, "the new import's address");
    retire_imports(base, base + (1 << 20));
}

#[test]
fn table_retries_zero_device_addresses_on_first_bind_and_memo_hits() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let base = 0x6300_dead_0000;
    let s = Slots::new(1);
    let slot = s.at(0);
    crate::descriptor::test_record(slot, View::Constant(base, 256));
    let settled = || super::super::table_cache::stamp_table(slot, 1).settled;
    hold_import(base, 4096, 0, 0);
    assert!(!settled(), "a zero device address is not a usable binding");
    hold_import(base, 4096, 3, 0xd300_0000_0000);
    assert!(settled());
    assert_eq!(addr_of(slot), 0xd300_0000_0000);
    retire_imports(base, base + 4096);
    hold_import(base, 4096, 0, 0);
    assert!(!settled(), "memo readdressing must also report a missing import");
    hold_import(base, 4096, 4, 0xd400_0000_0000);
    assert!(settled());
    assert_eq!(addr_of(slot), 0xd400_0000_0000);
    retire_imports(base, base + 4096);
}

#[test]
fn root_table_full_and_memo_writes_skip_index_and_invalidate_on_retire() {
    let _serial = crate::test_serial::lock();
    let _on = On::new(true);
    let base = 0x6800_0000_0000u64;
    hold_import(base, 8192, 15, 0xdc00_0000_0000);
    let s = Slots::new(4);
    let (table_a, table_b) = (s.at(0), s.at(2));
    crate::descriptor::test_record(table_a, View::Constant(base + 0x40, 0x40));
    crate::descriptor::test_record(table_b, View::Constant(base + 0x40, 0x40));

    // Full stamp on `!in_heap` slot writes the address without entering `stamp_index`.
    assert_eq!(stamp_slot(table_a), Stamp::Done);
    assert_eq!(addr_of(table_a), 0xdc00_0000_0040);
    assert_eq!(super::super::stamp_index::target_of(table_a), None);

    // Memo write (`!holds`) on `!in_heap` slot also skips `stamp_index`.
    let before = totals();
    assert_eq!(stamp_slot(table_b), Stamp::Done);
    assert_eq!(totals()[C::Hit as usize] - before[C::Hit as usize], 1);
    assert_eq!(totals()[C::Unwritten as usize] - before[C::Unwritten as usize], 0);
    assert_eq!(addr_of(table_b), 0xdc00_0000_0040);
    assert_eq!(super::super::stamp_index::target_of(table_b), None);

    let mut cache = super::super::table_cache::TableStampCache::default();
    cache.insert(table_a, super::super::table_cache::generation());
    cache.insert(table_b, super::super::table_cache::generation());
    let mg = super::super::table_cache::meaning_generation();

    // Adjacent 4 KiB page and +1 GiB page do not collide with `base`.
    super::super::stamp_index::retired(base + 4096, base + 8192);
    super::super::stamp_index::retired(base + (1 << 30), base + (1 << 30) + 4096);
    assert!(cache.contains(table_a, super::super::table_cache::generation()));
    assert!(cache.contains(table_b, super::super::table_cache::generation()));
    assert!(super::super::table_cache::meaning_untouched(table_a, 256, mg));

    // Retiring `base..base+4096` clears UNINDEXED and invalidates both caches.
    retire_imports(base, base + 8192);
    assert!(!cache.contains(table_a, super::super::table_cache::generation()));
    assert!(!cache.contains(table_b, super::super::table_cache::generation()));
    assert!(!super::super::table_cache::meaning_untouched(table_a, 256, mg));
}

#[test]
fn take_unindexed_handles_wrap_and_multiword_ranges() {
    let _serial = crate::test_serial::lock();
    clear();
    assert!(!take_unindexed(0x1000_0000, 0x1000_0000));

    // Single-word and multi-word hit / miss checks.
    let page0 = GRANULES << GRANULE; // bucket 0
    note_unindexed(page0 + (70 << GRANULE)); // bucket 70 (word 1, bit 6)
    assert!(!take_unindexed(page0 + (1 << GRANULE), page0 + (70 << GRANULE)));
    assert!(take_unindexed(page0 + (5 << GRANULE), page0 + (130 << GRANULE)));
    assert!(!take_unindexed(page0 + (70 << GRANULE), page0 + (71 << GRANULE)), "cleared once taken");

    // Wrap-around across `GRANULES` boundary: bucket `GRANULES - 1` (last word) and bucket `1` (word 0).
    let wrap_base = (GRANULES - 2) << GRANULE;
    note_unindexed((GRANULES - 1) << GRANULE);
    assert!(!take_unindexed(wrap_base, wrap_base + (1 << GRANULE)));
    assert!(take_unindexed(wrap_base, wrap_base + (4 << GRANULE)));

    // Full-span clear (`>= GRANULES` pages).
    note_unindexed(3 << GRANULE);
    assert!(take_unindexed(0, (GRANULES + 5) << GRANULE));
    assert!(!take_unindexed(3 << GRANULE, 4 << GRANULE));
    clear();
}

