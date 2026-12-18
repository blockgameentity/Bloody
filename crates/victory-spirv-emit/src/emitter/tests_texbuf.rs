//! `VICTORY_UAV_TEX_BUFFER`: a buffer-form store/load through a tagged descriptor slot is an
//! image write/read at texel `(i % w, i / w)`; an untagged slot keeps the guarded memory access.
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};
use victory_spirv::ops::Op;

use super::sim::{self, mem::Hooks};
use super::tests::{compute_module_with, count};
use super::texbuf::{TEXBUF_BIT, TEXBUF_DWORDS_SHIFT};

const TABLE: u64 = 0x7100_0000;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `v0 = index`, `v4..v7 = 1,2,3,4`; descriptor `s[8:11]` from table slot 0; then the access.
fn program(index: u32, access: [u32; 2]) -> Vec<u32> {
    vec![
        0x7E00_0280 | (0x80 + index), // v_mov_b32 v0, index (inline constant)
        0x7E08_02FF, 0x3F80_0000,     // v_mov_b32 v4, 1.0
        0x7E0A_02FF, 0x4000_0000,     // v5 = 2.0
        0x7E0C_02FF, 0x4040_0000,     // v6 = 3.0
        0x7E0E_02FF, 0x4080_0000,     // v7 = 4.0
        0xBE84_0300, 0xBE85_0380,     // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000,     // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,                  // s_waitcnt lgkmcnt(0)
        access[0], access[1],
        0xBF8C_0000,                  // s_waitcnt
        0xBF81_0000,                  // s_endpgm
    ]
}

const STORE_XYZW_IDXEN: [u32; 2] = [0xE01C_2000, 0x8002_0400]; // buffer_store_format_xyzw v[4:7], v0, s[8:11], 0 idxen
const LOAD_XYZW_IDXEN: [u32; 2] = [0xE00C_2000, 0x8002_0400]; // buffer_load_format_xyzw v[4:7], v0, s[8:11], 0 idxen

pub(super) fn with_switch<T>(on: bool, body: impl FnOnce() -> T) -> T {
    let before = super::texbuf::FORCE.with(|f| f.replace(Some(on)));
    let out = super::tests_ptr::with_ptr_check(false, body);
    super::texbuf::FORCE.with(|f| f.set(before));
    out
}

/// The slot the stamp writes for a 5x1 `R32G32B32A32_FLOAT` UAV texture at storage slot 7.
fn tagged_slot(w6: u32, width: u32) -> BTreeMap<u64, u8> {
    let mut m = BTreeMap::new();
    for (off, v) in [(0u64, 0x4549_5676u32), (12, width), (24, w6)] {
        for k in 0..4 {
            m.insert(TABLE + off + k, (v >> (8 * k)) as u8);
        }
    }
    m
}

#[derive(Default)]
struct Texture {
    memory: BTreeMap<u64, u8>,
    written: Vec<([u32; 2], [u32; 4])>,
    stored_to_memory: usize,
    texels: BTreeMap<[u32; 2], [u32; 4]>,
}

impl Hooks for Texture {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.memory.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {
        self.stored_to_memory += 1;
    }
    fn lane(&self) -> u32 {
        0
    }
    fn image_write(&mut self, coord: [u32; 2], texel: [u32; 4]) {
        self.written.push((coord, texel));
        self.texels.insert(coord, texel);
    }
    fn image_read(&mut self, coord: [u32; 2]) -> Option<[u32; 4]> {
        Some(self.texels.get(&coord).copied().unwrap_or([0; 4]))
    }
}

fn w6(slot: u32) -> u32 {
    slot | TEXBUF_BIT | (4 << TEXBUF_DWORDS_SHIFT)
}

#[test]
fn the_switch_off_leaves_no_image_access() {
    let m = with_switch(false, || compute_module_with(&program(2, STORE_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&m, Op::ImageWrite), 0);
    let m = with_switch(false, || compute_module_with(&program(2, LOAD_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&m, Op::ImageRead), 0);
}

#[test]
fn a_tagged_store_validates_and_branches_to_image_writes() {
    let m = with_switch(true, || compute_module_with(&program(2, STORE_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&m, Op::ImageWrite), 2, "a float and a uint image write");
    assert_eq!(count(&m, Op::ImageRead), 0);
}

/// No switch and no test hook: the shipped default branches typed buffer accesses to image accesses.
#[test]
fn the_default_translation_writes_and_reads_the_texture() {
    if std::env::var_os("VICTORY_UAV_TEX_BUFFER").is_some() {
        return; // The caller chose; the default is not what runs.
    }
    assert!(super::texbuf::FORCE.with(std::cell::Cell::get).is_none());
    let store = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(2, STORE_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&store, Op::ImageWrite), 2);
    let load = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(2, LOAD_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&load, Op::ImageRead), 2);
}

#[test]
fn a_tagged_load_validates_and_reads_images() {
    let m = with_switch(true, || compute_module_with(&program(2, LOAD_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&m, Op::ImageRead), 2);
}

#[test]
fn a_tagged_store_lands_in_the_texel_the_composite_reads() {
    // PS_ResetExposure stores element `i` of the 5-element buffer; PS_CompositeNMBNoise reads
    // `image_load ..., (2, 0)` of the 5x1 image: element 2 must be texel (2, 0).
    for (index, want) in [(2u32, [2, 0]), (4, [4, 0]), (7, [2, 1])] {
        let m = with_switch(true, || compute_module_with(&program(index, STORE_XYZW_IDXEN), 8, layout()));
        let mut host = Texture { memory: tagged_slot(w6(7), 5), ..Texture::default() };
        sim::run_hooked(&m, &[], &mut host);
        assert_eq!(host.stored_to_memory, 0, "the tagged store must not touch memory");
        assert_eq!(host.written.len(), 1, "one image write, index {index}");
        let (coord, bits) = host.written[0];
        assert_eq!(coord, want, "index {index}");
        assert_eq!(bits.map(f32::from_bits), [1.0, 2.0, 3.0, 4.0]);
    }
}

#[test]
fn a_tagged_load_returns_what_the_store_wrote() {
    let store = with_switch(true, || compute_module_with(&program(2, STORE_XYZW_IDXEN), 8, layout()));
    let mut host = Texture { memory: tagged_slot(w6(7), 5), ..Texture::default() };
    sim::run_hooked(&store, &[], &mut host);
    let load = with_switch(true, || compute_module_with(&program(2, LOAD_XYZW_IDXEN), 8, layout()));
    let out = sim::run_hooked(&load, &[], &mut host);
    assert_eq!(host.written.len(), 1, "the load wrote nothing");
    let floats: Vec<f32> = out.vars.values().filter_map(|v| if let sim::Val::Int(u) = v { Some(f32::from_bits(*u)) } else { None }).collect();
    for want in [1.0f32, 2.0, 3.0, 4.0] {
        assert!(floats.contains(&want), "register holds {want}: {floats:?}");
    }
}

#[test]
fn an_untagged_slot_keeps_the_memory_path() {
    // Address 0 and an old-style stride in word 6 (no TEXBUF_BIT): the guarded store is dropped,
    // and no image is written.
    let m = with_switch(true, || compute_module_with(&program(2, STORE_XYZW_IDXEN), 8, layout()));
    let mut host = Texture { memory: tagged_slot(16, 0), ..Texture::default() };
    sim::run_hooked(&m, &[], &mut host);
    assert!(host.written.is_empty());
}

#[test]
fn the_texel_size_tag_scales_the_byte_offset() {
    // `program(index, ..)` has no byte offset, so check the index path for every size: the
    // element index is a texel index whatever the texel is (1, 2, 4, 8 or 16 bytes).
    for log2 in 0..=4u32 {
        let m = with_switch(true, || compute_module_with(&program(7, STORE_XYZW_IDXEN), 8, layout()));
        let mut host = Texture { memory: tagged_slot(7 | TEXBUF_BIT | (log2 << TEXBUF_DWORDS_SHIFT), 5), ..Texture::default() };
        sim::run_hooked(&m, &[], &mut host);
        assert_eq!(host.written.len(), 1, "log2 {log2}");
        assert_eq!(host.written[0].0, [2, 1], "log2 {log2}: texel 7 of a 5-wide image");
    }
}

#[test]
fn a_plain_dword_access_through_a_table_keeps_the_memory_path() {
    // `buffer_load_dword` / `buffer_store_dword` idxen through a table slot: no storage image is
    // declared for them, so the switch must not branch them (it used to refuse the program with
    // "buffer_load_dword has no SPIR-V form").
    const LOAD_DWORD_IDXEN: [u32; 2] = [0xE030_2000, 0x8002_0400];
    const STORE_DWORD_IDXEN: [u32; 2] = [0xE034_2000, 0x8002_0400];
    for access in [LOAD_DWORD_IDXEN, STORE_DWORD_IDXEN] {
        let m = with_switch(true, || compute_module_with(&program(2, access), 8, layout()));
        assert_eq!(count(&m, Op::ImageRead), 0);
        assert_eq!(count(&m, Op::ImageWrite), 0);
    }
}
