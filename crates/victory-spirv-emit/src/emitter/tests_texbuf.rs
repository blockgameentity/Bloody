//! `VICTORY_UAV_TEX_BUFFER`: a buffer-form store/load through a tagged descriptor slot is an
//! image write/read at texel `(i % w, i / w)`; an untagged slot keeps the guarded memory access.
use std::collections::BTreeMap;

use victory_shader::native::{HwStage, RootParam, RootType};
use victory_spirv::ops::Op;

use super::sim::{self, mem::Hooks};
use super::tests::{compute_module_with, count};
use super::texbuf::{Mode, TEXBUF_BIT, TEXBUF_DWORDS_SHIFT};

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
    with_mode(if on { Mode::All } else { Mode::Off }, body)
}

pub(super) fn with_mode<T>(mode: Mode, body: impl FnOnce() -> T) -> T {
    let before = super::texbuf::FORCE.with(|f| f.replace(Some(mode)));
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

/// No switch and no test hook: the shipped default (`exposure`) leaves every compute program alone
/// and branches a pixel program's typed *stores* only.
#[test]
fn the_default_translation_touches_only_pixel_stores() {
    if std::env::var_os("VICTORY_UAV_TEX_BUFFER").is_some() {
        return; // The caller chose; the default is not what runs.
    }
    assert!(super::texbuf::FORCE.with(std::cell::Cell::get).is_none());
    assert_eq!(super::texbuf::mode(), Mode::Exposure);
    let store = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(2, STORE_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&store, Op::ImageWrite), 0, "no compute program is branched");
    let load = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(2, LOAD_XYZW_IDXEN), 8, layout()));
    assert_eq!(count(&load, Op::ImageRead), 0);
}

/// The ped skinning kernels read typed buffers (`buffer_load_format_x`) from compute: under the default their
/// SPIR-V is byte-identical to `=0`, whatever the descriptor holds. (A tagged or untagged descriptor cannot
/// change a module that has no branch to take.)
#[test]
fn a_compute_program_is_byte_identical_under_the_default_and_off() {
    for access in [LOAD_XYZW_IDXEN, STORE_XYZW_IDXEN] {
        let off = with_mode(Mode::Off, || compute_module_with(&program(2, access), 8, layout()));
        let default = with_mode(Mode::Exposure, || compute_module_with(&program(2, access), 8, layout()));
        assert_eq!(off, default, "the default adds nothing to a compute program");
        let all = with_mode(Mode::All, || compute_module_with(&program(2, access), 8, layout()));
        assert!(all.len() > off.len(), "`=1` is the wide form that grew compute SPIR-V");
    }
}

fn pixel_module(access: [u32; 2], mode: Mode) -> Vec<u8> {
    with_mode(mode, || super::tests_image_sample::translate_stage(HwStage::Ps, &[access[0], access[1]]).0)
}

#[test]
fn a_pixel_store_branches_under_the_default_and_a_pixel_load_does_not() {
    // The preamble loads a descriptor into s[8:15]; `buffer_*_format_xyzw v[4:7], v0, s[8:11] idxen`.
    let store = pixel_module(STORE_XYZW_IDXEN, Mode::Exposure);
    assert_eq!(count(&store, Op::ImageWrite), 2, "a float and a uint image write");
    let load = pixel_module(LOAD_XYZW_IDXEN, Mode::Exposure);
    assert_eq!(count(&load, Op::ImageRead), 0, "loads keep the memory path under the default");
    assert_eq!(count(&pixel_module(STORE_XYZW_IDXEN, Mode::Off), Op::ImageWrite), 0);
    assert_eq!(count(&pixel_module(LOAD_XYZW_IDXEN, Mode::All), Op::ImageRead), 2, "`=1` branches loads too");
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
    let floats: Vec<f32> = out.vars.values().filter_map(|v| v.bits().map(f32::from_bits)).collect();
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

/// A view of memory the title aliases as a texture, as the stamp wrote it: tag, byte length, device address
/// and word `+24`. Four floats `10, 20, 30, 40` sit at the address.
fn aliased_slot(w6: u32, len: u32) -> BTreeMap<u64, u8> {
    const DATA: u64 = 0x7200_0000;
    let mut m = BTreeMap::new();
    let mut put = |at: u64, v: u32| (0..4).for_each(|k| { let _ = m.insert(at + k, (v >> (8 * k)) as u8); });
    for (off, v) in [(0u64, 0x4549_5676u32), (12, len), (16, DATA as u32), (20, (DATA >> 32) as u32), (24, w6)] {
        put(TABLE + off, v);
    }
    for (k, f) in [10.0f32, 20.0, 30.0, 40.0].into_iter().enumerate() {
        put(DATA + 4 * k as u64, f.to_bits());
    }
    m
}

/// Why the first default-on run broke ped clothing, on the CPU: a *placed* texture UAV view that has a real
/// device address and is read through a typed buffer load (the shape of the skinning kernels' reads of memory
/// the title aliases) took the image path as soon as the stamp tagged it, so the load returned the (empty)
/// image instead of the memory. The stamp now never tags a view with a device address
/// (`victory-gpu` `list/texbuf.rs`, `apply_leaves_placed_dev_addr...`), so such a slot reaches the shader with a
/// plain word `+24` and keeps the memory path in every mode.
#[test]
fn a_tagged_view_of_aliased_memory_reads_the_image_not_the_memory_so_the_stamp_never_tags_it() {
    super::switch::off_in_this_test("VICTORY_SPIRV_MEM2REG");
    let floats = |m: &[u8], slot: BTreeMap<u64, u8>| {
        let mut host = Texture { memory: slot, ..Texture::default() };
        let out = sim::run_hooked(m, &[], &mut host);
        out.vars.values().filter_map(|v| if let sim::Val::Int(u) = v { Some(f32::from_bits(*u)) } else { None }).collect::<Vec<f32>>()
    };
    let load = with_mode(Mode::All, || compute_module_with(&program(0, LOAD_XYZW_IDXEN), 8, layout()));
    let plain = floats(&load, aliased_slot(16, 16));
    for want in [10.0f32, 20.0, 30.0, 40.0] {
        assert!(plain.contains(&want), "an untagged view reads its memory: {plain:?}");
    }
    let tagged = floats(&load, aliased_slot(w6(7), 16));
    assert!(!tagged.contains(&10.0), "a tagged view of the same bytes reads the image instead: {tagged:?}");
    // The default mode builds no branch in a compute program, so the same module reads the memory whatever
    // the slot holds.
    let default = with_mode(Mode::Exposure, || compute_module_with(&program(0, LOAD_XYZW_IDXEN), 8, layout()));
    assert!(floats(&default, aliased_slot(w6(7), 16)).contains(&10.0), "no branch, no image read");
}

/// `PS_ResetExposure`'s two stores as the console encodes them: `buffer_store_format_xyzw v[2:5], v0, s[16:19], 0`
/// (no index, no offset: element 0) and the same with `idxen` (element `v12`, 1 for the grade vector).
/// The simulator runs compute programs, so the access is built in `=1` mode; the pixel default builds the same
/// branch (`a_pixel_store_branches_under_the_default...`).
#[test]
fn the_exposure_stores_land_in_texel_zero_and_one() {
    const STORE_XYZW_PLAIN: [u32; 2] = [0xE01C_0000, 0x8002_0400];
    for (access, index, want) in [(STORE_XYZW_PLAIN, 3, [0, 0]), (STORE_XYZW_IDXEN, 1, [1, 0])] {
        let m = with_switch(true, || compute_module_with(&program(index, access), 8, layout()));
        let mut host = Texture { memory: tagged_slot(w6(7), 5), ..Texture::default() };
        sim::run_hooked(&m, &[], &mut host);
        assert_eq!(host.stored_to_memory, 0);
        assert_eq!(host.written.len(), 1);
        assert_eq!(host.written[0].0, want, "index {index}");
        assert_eq!(host.written[0].1.map(f32::from_bits), [1.0, 2.0, 3.0, 4.0]);
    }
}

/// A MUBUF format access through a view whose element ends inside it (`texbuf.rs`, the narrow-stride path): with the
/// inline view bound a dword past the element takes an empty bound instead of a branch of its own. Dword `k` is read
/// and written exactly when the element reaches it (`4k < stride`) and it lies under the bound, across strides, view
/// lengths, the end of the imported range and indices.
#[test]
fn a_narrow_element_under_the_inline_bound_touches_only_its_own_dwords() {
    use super::tests_view_direct::{DATA, Mem, TABLE, calls, layout};
    /// Bytes of `DATA` inside its imported range (`Mem::new`).
    const REACH: u32 = 32;

    // `buffer_load_format_xyzw v4, v0`, the four registers to the view's start, `buffer_store_format_xyzw v8, v0`.
    let program = |index: u32| -> Vec<u32> {
        let mut p = vec![0x7E00_0280 | (0x80 + index)];
        for k in 0..4u32 {
            p.extend([0x7E10_02FF + k * 0x2_0000, 0xC0DE_0000 + k]);
        }
        p.extend([0xBE84_0300, 0xBE85_0380, 0xF408_0202, 0xFA00_0000, 0xBF8C_C07F]);
        p.extend([0xE00C_2000, 0x8002_0400, 0xBF8C_0000]);
        p.extend([0xE078_0000, 0x8002_0400]);
        p.extend([0xE01C_2000, 0x8002_0800, 0xBF8C_0000, 0xBF81_0000]);
        p
    };
    for index in 0..4 {
        super::view_direct::force(Some(true));
        super::load_bounds::force(Some(false));
        super::typed_format::force(Some(false));
        let module = super::tests_ptr::with_guard(true, false, || compute_module_with(&program(index), 8, layout()));
        super::typed_format::force(None);
        super::load_bounds::force(None);
        super::view_direct::force(None);
        assert_eq!(calls(&module, "guarded_"), 0, "the inline bound, not the guard calls");
        for stride in [4u32, 8, 12, 16, 20] {
            // From 16 bytes up the length admits all three accesses: the element and the range decide.
            for len in [16u32, 24, 28, 32, 40, 64] {
                let mut mem = Mem::new(len, true, true, DATA);
                mem.set(TABLE + 24, 4, u64::from(stride));
                sim::run_hooked(&module, &[], &mut mem);
                let mut want: Vec<u32> = (0..16).map(|k| 0x1111_1111u32.wrapping_mul(k + 1)).collect();
                let (span, off) = (stride.min(16), index * stride);
                // Past that, a load is bounded by the range and a store by the length too: the whole access
                // when the element holds all four dwords, else each dword of the element on its own.
                let loaded: Vec<u32> = (0..4)
                    .map(|k| {
                        let at = off + 4 * k;
                        let end = if span == 16 { off + 16 } else { at + 4 };
                        if 4 * k < span && end <= REACH { want[(at / 4) as usize] } else { 0 }
                    })
                    .collect();
                want[..4].copy_from_slice(&loaded);
                for k in 0..4 {
                    let at = off + 4 * k;
                    let end = if span == 16 { off + 16 } else { at + 4 };
                    if 4 * k < span && end <= REACH.min(len) {
                        want[(at / 4) as usize] = 0xC0DE_0000 + k;
                    }
                }
                let got: Vec<u32> =
                    (0..16).map(|k| sim::mem::Hooks::load(&mut mem, DATA + 4 * k, 4) as u32).collect();
                assert_eq!(got, want, "index {index} stride {stride} len {len}");
            }
        }
    }
}
