//! The fake memory both sides read and write, and the root-parameter layout
//! that decides where its regions are.
//!
//! Every byte is a pure function of `(seed, address)` until written, so the
//! two sides see the same data without sharing state. The one place the sides
//! differ is a *descriptor table window*: the console keeps native buffer
//! descriptors there (the reference reads them with `s_load_dwordx4`), while
//! the translator's table path reads the host's stamped form (magic at +0,
//! count at +12, address at +16, stride at +24; `ptr_check`/`resolve_table_*`
//! in the emitter). Both views of descriptor `g` (16 bytes apart) name the
//! same data base, `data_base(g + 1)`, whose low dword is the stamp magic, so
//! the overlapping 32-byte stamps of neighbouring descriptors agree.

use std::collections::BTreeMap;

/// The stamp tag `"VIEW"` the emitter checks (`0x45495676`).
pub const MAGIC: u32 = 0x4549_5676;

/// Bytes of one descriptor table window.
pub const WINDOW: u64 = 0x10_0000;

/// Which view of a descriptor table a reader gets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    /// The console's own descriptors, for the native reference.
    Native,
    /// The host-stamped descriptors, for the translated module.
    Stamped,
}

/// A bounded view in descriptor 0 of every table window (`tests_bounds.rs`).
#[derive(Clone, Copy, Debug)]
pub struct View0 {
    /// Element stride (structured) or 4 (raw: the stamp's word, the V# has 0).
    pub stride: u32,
    pub byte_len: u32,
    /// Raw (`OOB_SELECT` 3, `NUM_RECORDS` in bytes) or structured (1, elements).
    pub raw: bool,
}

thread_local! {
    pub static VIEW0: std::cell::Cell<Option<View0>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// A test's data words in place of the seeded ones, repeating by word
    /// address: edge values (`-32768`, a full 10-bit field) that random data
    /// almost never holds. Windows keep their descriptors.
    pub static PATTERN: std::cell::Cell<Option<&'static [u32]>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Data words keyed without the descriptor index (`g`, address bits 32..37 of a
    /// [`Mem::data_base`]), so every descriptor of a table names the same data. For programs
    /// that read a descriptor's raw words as an address (not through the translator's table
    /// path): the native word names `D(g + 1)`, the stamp's word at the same offset `D(g)`, and
    /// what each side then reads would differ (`tests_rt_loops`: the BVH root pointer and kind).
    pub static ALIAS_GRANULES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Data words a test lays over the seeded (or [`PATTERN`]) ones, by word address, keyed as
    /// the data is ([`ALIAS_GRANULES`] drops the granule bits), so both sides read them whatever
    /// descriptor index their base came from: a structure placed in the garbage
    /// (`tests_rt_header`). Windows keep their descriptors. [`OVERLAY_READS`] counts the reads.
    pub static OVERLAY: std::cell::RefCell<BTreeMap<u64, u32>> = const { std::cell::RefCell::new(BTreeMap::new()) };
    pub static OVERLAY_READS: std::cell::RefCell<BTreeMap<u64, u64>> = const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// Memory a test serves in place of the seeded data (`capture_ref.rs`: a captured frame), by
/// side: the console's reference may read a word differently from the translation (a
/// descriptor the host stamped reads as the V# the console would have made). `None` falls back
/// to the seeded data.
pub trait Backing {
    fn word(&mut self, side: Side, word_addr: u64) -> Option<u32>;
    /// Whether `address` is a descriptor word (the reference taints what it loads from one).
    fn in_window(&mut self, _address: u64) -> bool {
        false
    }
}

thread_local! {
    pub static BACKING: std::cell::RefCell<Option<Box<dyn Backing>>> = std::cell::RefCell::new(None);
}

fn backing_word(side: Side, word_addr: u64) -> Option<u32> {
    BACKING.with(|b| b.borrow_mut().as_mut().and_then(|b| b.word(side, word_addr)))
}

thread_local! {
    /// 32-byte image slots `(address, native T#, stamped record)` a test lays over a window
    /// (`tests_tsharp_archdiff`): the reference reads a real T# of the shape, the translation the
    /// stamp naming its Set 1 slot, whose image query answers [`TSHARP_SHAPE`].
    #[allow(clippy::type_complexity)] pub static TSHARP_SLOTS: std::cell::RefCell<Vec<(u64, [u32; 8], [u32; 8])>> = const { std::cell::RefCell::new(Vec::new()) };
    /// `(width, height, depth or layers, levels)` every image query of the translation answers.
    pub static TSHARP_SHAPE: std::cell::Cell<Option<[u32; 4]>> = const { std::cell::Cell::new(None) };
}

/// Whether `word_addr` is one of words 1..=5 of a [`TSHARP_SLOTS`] slot: the fields the
/// translation synthesises, compared (every other window word differs by design).
pub fn tsharp_agreed(word_addr: u64) -> bool {
    TSHARP_SLOTS.with(|s| s.borrow().iter().any(|(at, ..)| (at + 4..at + 24).contains(&word_addr)))
}

fn tsharp_word(side: Side, word_addr: u64) -> Option<u32> {
    TSHARP_SLOTS.with(|s| {
        let s = s.borrow();
        let (at, native, stamped) = s.iter().find(|(at, ..)| (*at..at + 32).contains(&word_addr))?;
        let k = ((word_addr - at) / 4) as usize;
        Some(if side == Side::Native { native[k] } else { stamped[k] })
    })
}

/// A data word address as the data is keyed ([`ALIAS_GRANULES`]).
pub fn data_key(word_addr: u64) -> u64 {
    if ALIAS_GRANULES.with(std::cell::Cell::get) { word_addr & !(0x3f << 32) } else { word_addr }
}

fn overlay_word(word_addr: u64) -> Option<u32> {
    OVERLAY.with(|o| {
        let o = o.borrow();
        if o.is_empty() {
            return None;
        }
        let key = data_key(word_addr);
        let w = o.get(&key).copied()?;
        OVERLAY_READS.with(|r| *r.borrow_mut().entry(key).or_default() += 1);
        Some(w)
    })
}

thread_local! {
    /// Every seeded word is an integer under 64: for programs whose loops count to a loaded word, which a float's bits
    /// (`0x40xx_xxxx` trips) never lets end.
    pub static SMALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// As `ARCHDIFF_FLOATS=1`: every seeded word is a float.
    pub static FLOATS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// SplitMix64: a seeded, address-keyed hash.
pub fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// One memory image.
pub struct Mem {
    pub seed: u64,
    pub side: Side,
    /// Table windows `(start, param index)`.
    pub windows: Vec<(u64, u64, u64)>,
    written: BTreeMap<u64, u8>,
    /// Stores in program order: `(address, bytes, value)`.
    pub log: Vec<(u64, u32, u64, &'static str)>,
    /// The mnemonic of the instruction now storing, for triage.
    pub tag: &'static str,
    /// Mesh programs, and the console census: data is shifted 2 bytes so a stamp-magic base reads whole datums.
    pub shifted: bool,
}

impl Mem {
    pub fn new(seed: u64, side: Side, windows: Vec<(u64, u64, u64)>) -> Mem {
        Mem { seed, side, windows, written: BTreeMap::new(), log: Vec::new(), tag: "", shifted: false }
    }

    /// The data base descriptor `g` of table `p` names.
    pub fn data_base(p: u64, g: u64) -> u64 {
        (u64::from(0x40 + (p as u32) * 0x40 + (g as u32 & 0x3f)) << 32) | u64::from(MAGIC)
    }

    /// A pseudo-random word that is as likely an integer as a float, and
    /// never a NaN, so both interpretations of a datum are well behaved.
    fn datum(&self, word_addr: u64) -> u32 {
        if let Some(p) = PATTERN.with(std::cell::Cell::get) {
            return p[(word_addr / 4) as usize % p.len()];
        }
        let word_addr = if ALIAS_GRANULES.with(std::cell::Cell::get) { word_addr & !(0x3f << 32) } else { word_addr };
        let h = mix(self.seed ^ word_addr.wrapping_mul(0x2545_F491_4F6C_DD1D));
        let lo = (h >> 8) as u32;
        // Mostly small integers, which stay valid as indices, offsets and counts when
        // a program feeds loaded words back into addresses; a minority are floats.
        // `ARCHDIFF_FLOATS=1`: every datum a float (constant buffers of a pixel program are
        // floats; small integers read as floats are denormals the console flushes).
        let floats = FLOATS.get() || std::env::var_os("ARCHDIFF_FLOATS").is_some();
        match h & 7 {
            _ if floats => {
                let sign = (lo >> 31) << 31;
                let exp = 126 + (lo >> 20 & 3);
                sign | (exp << 23) | ((lo & 0x3ff) << 13)
            }
            _ if SMALL.get() => lo & 0x3f,
            0..=4 => lo & 0x3f,
            5 => (lo & 0xff) + 0x100,
            _ => {
                // A float in [-4, 4) with a 10-bit mantissa.
                let sign = (lo >> 31) << 31;
                let exp = 126 + (lo >> 20 & 3);
                sign | (exp << 23) | ((lo & 0x3ff) << 13)
            }
        }
    }

    fn base_word(&self, word_addr: u64) -> u32 {
        for &(start, size, p) in &self.windows {
            if (start..start + size).contains(&word_addr) {
                if let Some(w) = tsharp_word(self.side, word_addr) {
                    return w;
                }
                let rel = word_addr - start;
                let (g, pos) = (rel / 16, (rel / 4) % 4);
                // The native descriptor at granule `g` names `D(g + 1)`; the stamp
                // at `g` reads its address from the next granule, so that
                // granule holds `D(g)`.
                let base = Mem::data_base(p, if self.side == Side::Native { g + 1 } else { g });
                if let Some(v) = VIEW0.with(std::cell::Cell::get) {
                    // Descriptor 0 is a bounded view: the native V# D3D12 builds for
                    // it, and the host's stamp (length at +12, stride at +24).
                    let hi = (base >> 32) as u32;
                    match (self.side, g, pos) {
                        (Side::Native, 0, 1) => return hi | if v.raw { 0 } else { v.stride << 16 },
                        (Side::Native, 0, 2) => return if v.raw { v.byte_len } else { v.byte_len / v.stride.max(1) },
                        (Side::Native, 0, 3) => return victory_isa_ref::buffer::Vsharp::with_oob(0x0002_4fac, if v.raw { 3 } else { 1 }),
                        (Side::Stamped, 0, 3) => return v.byte_len,
                        (Side::Stamped, 1, 2) => return v.stride,
                        _ => {}
                    }
                }
                let half4 = super::knobs::half4_views();
                let (stride, stamp) = if half4 {
                    super::knobs::u16_slot(rel).unwrap_or((8, super::knobs::HALF4_STAMP))
                } else {
                    (4, 0)
                };
                return match (self.side, pos) {
                    (Side::Native, 1) if half4 => (base >> 32) as u32 | stride << 16,
                    (Side::Stamped, 2) if half4 => stamp,
                    (_, 0) => base as u32,
                    (Side::Native, 1) => (base >> 32) as u32 | super::strides::of(word_addr - 4).unwrap_or(4) << 16,
                    (Side::Stamped, 1) => (base >> 32) as u32,
                    (Side::Stamped, 2) => super::knobs::stamped_slot_word(rel)
                        .or_else(|| super::wg_images::stored_dim(word_addr - 24).map(|d| 4 | d.encoded_bits()))
                        .or_else(|| super::strides::of(word_addr - 24))
                        .unwrap_or(4),
                    (Side::Native, 2) => u32::MAX,
                    // `OOB_SELECT` 1 with `NUM_RECORDS` all ones: never out of range, as
                    // the stamp's length of 4 GiB - 1 says. Not 0: a program that reads
                    // `NUM_RECORDS` as a number (`GetDimensions`, `v_cmpx_gt_u32 exec, s2,
                    // v0` before a store: `grass_batch:CS_BatchReadback` 4af2ea470b24d1b9)
                    // gets the stamp's `size / stride` (`counted_views.rs`), and 0 made the
                    // translation skip every store the console made.
                    // `ARCHDIFF_STAMP_LEN0=1`: the old length 0.
                    (Side::Native, _) => 0x1002_4fac,
                    (Side::Stamped, _) if std::env::var_os("ARCHDIFF_STAMP_LEN0").is_some() => 0,
                    (Side::Stamped, _) => super::knobs::stamp_len(),
                };
            }
        }
        self.datum(word_addr)
    }

    pub fn byte(&self, address: u64) -> u8 {
        if let Some(b) = self.written.get(&address) {
            return *b;
        }
        if let Some(b) = super::fake_flat::byte(address) {
            return b;
        }
        if in_fake_dir(address) {
            return 0x55;
        }
        if let Some(b) = super::knobs::byte(address) {
            return b;
        }
        if let Some(w) = backing_word(self.side, address & !3) {
            return (w >> (8 * (address & 3))) as u8;
        }
        if let Some(w) = overlay_word(address & !3).filter(|_| !self.in_window(address)) {
            return (w >> (8 * (address & 3))) as u8;
        }
        if !(self.shifted || super::strides::DECLARED.get()) || self.in_window(address) {
            return (self.base_word(address & !3) >> (8 * (address & 3))) as u8;
        }
        // Data bases carry the stamp magic in their low dword, so they sit 2 bytes off a
        // word boundary: shift the data so a base's dwords are whole datums (small
        // integers stay small when read at `base + 4k`). Windows keep their layout.
        let shifted = address.wrapping_add(2);
        (self.datum(shifted & !3) >> (8 * (shifted & 3))) as u8
    }

    pub fn read(&self, address: u64, bytes: u32) -> u64 {
        let v = (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.byte(address + k)) << (8 * k));
        if std::env::var_os("ARCHDIFF_TRACE").is_some() {
            eprintln!("{:?} read {address:#x} x{bytes} = {v:#x}", self.side);
        }
        v
    }

    pub fn write(&mut self, address: u64, bytes: u32, value: u64) {
        for k in 0..u64::from(bytes) {
            self.written.insert(address + k, (value >> (8 * k)) as u8);
        }
        let tag = self.tag;
        self.log.push((address, bytes, value, tag));
    }

    /// The final value of every byte written, by address.
    #[allow(dead_code)] pub fn final_bytes(&self) -> &BTreeMap<u64, u8> {
        &self.written
    }
}

impl Mem {
    /// Seeds memory the harness lays out itself; not a store of the program.
    pub fn poke(&mut self, address: u64, bytes: u32, value: u64) {
        for k in 0..u64::from(bytes) {
            self.written.insert(address + k, (value >> (8 * k)) as u8);
        }
    }

    /// The host's pointer-check table (`ptr_check.rs`): slot 62 names a header
    /// whose first `u64` is a table; the table's two "hot" ranges (at +4104 and
    /// +4120, `(base, end)`) admit every address from 64 KiB up, so the guard
    /// is on but refuses nothing -- what is compared is the translation, not
    /// the guard. The entry count is 1: a count of 0 is a table that admits nothing
    /// (`ptr_check.rs`), under which every guarded load reads zero on both sides of an A/B.
    pub fn install_guard(&mut self, header: u64) {
        use super::super::ptr_check::{COUNT_AT, HOT0_AT};
        if super::fake_flat::on() {
            // The flat table is served by `fake_flat::byte`.
            return;
        }
        let table = header + 0x1_0000;
        self.poke(header, 8, table);
        self.poke(table + u64::from(COUNT_AT), 4, 1);
        self.poke(table + u64::from(HOT0_AT) + 16, 8, 0);
        self.poke(table + u64::from(HOT0_AT) + 24, 8, 0);
        self.poke(table + u64::from(HOT0_AT), 8, 0x1_0000);
        self.poke(table + u64::from(HOT0_AT) + 8, 8, u64::MAX);
        // `VICTORY_PTR_PAGEDIR`: an admit-all directory (every page FULL, [`FAKE_DIR`]),
        // not complete, so an address past 2^40 takes the admit-all scan.
        self.poke(header + u64::from(victory_shader::emit::PAGEDIR_HEADER_AT), 8, FAKE_DIR | victory_shader::emit::PAGEDIR_PRESENT);
    }
}

/// Where the archdiff memories serve the guard's page directory: every word reads
/// `0x5555_5555` (all sixteen pages FULL), matching the admit-all table. Below 2^40,
/// above every address the fakes and captures hand out.
pub const FAKE_DIR: u64 = 0xF0_0000_0000;

/// Whether `address` is inside [`FAKE_DIR`]'s directory.
pub fn in_fake_dir(address: u64) -> bool {
    (FAKE_DIR..FAKE_DIR + victory_shader::emit::PAGEDIR_WORDS as u64 * 4).contains(&address)
}

impl Mem {
    /// The final value of every byte the *program* stored, by address.
    pub fn stored(&self) -> BTreeMap<u64, u8> {
        let mut m = BTreeMap::new();
        for &(address, bytes, value, _) in &self.log {
            for k in 0..u64::from(bytes) {
                m.insert(address + k, (value >> (8 * k)) as u8);
            }
        }
        m
    }
}

impl Mem {
    /// Whether `address` lies in a descriptor window, whose words differ by
    /// side by design.
    pub fn in_window(&self, address: u64) -> bool {
        self.windows.iter().any(|&(s, size, _)| (s..s + size).contains(&address))
            || BACKING.with(|b| b.borrow_mut().as_mut().is_some_and(|b| b.in_window(address)))
    }
}
