//! `victory_shader::code_patch::water_reject`: the rerouted loads, translated and run. Radiance of
//! a texel whose ray ID has bit 29 reads zero, any other texel's is what the title's own load
//! reads, and SCC outlives the detour.
use std::collections::BTreeMap;

use victory_shader::code_patch::water_reject::{LOAD_19_21, LOAD_19_24, LOAD_20_21, LOAD_20_24, reroute};
use victory_shader::native::{RootParam, RootType};

use super::UINT_IMAGE_BIT;
use super::memory_guard::VIEW_TAG;
use super::sim::{self, mem::Hooks};
use super::tests::compute_module_with;
use super::texbuf::{TEXBUF_BIT, TEXBUF_DWORDS_SHIFT};

const TABLE: u64 = 0x7100_0000;
const RADIANCE_SLOT: u32 = 3;
const ID_SLOT: u32 = 5;
const RADIANCE: [u32; 3] = [0x3F81_2345, 0x4000_0777, 0x4051_1111];
/// The byte offset of the load in [`program`].
const LOAD_AT: usize = 4 * 20;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// The registers the title has at a load of the search, the load, then `v[20:23]` to texel 0 of an
/// image: SCC (set to `scc` before the load), and what was loaded.
fn program(load: &[u32], scc: bool) -> Vec<u32> {
    let mut words = vec![
        0xBEC8_0300, 0xBEC9_0380, // s72 = s0, s73 = 0
        0xF40C_0624, 0xFA00_0000, // s_load_dwordx8 s[24:31], s[72:73], 0x0
        0xF408_0224, 0xFA00_0040, // s_load_dwordx4 s[8:11], s[72:73], 0x40
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0x7E26_0282, 0x7E28_0283, 0x7E2A_0284, 0x7E30_0285, // v19 = 2, v20 = 3, v21 = 4, v24 = 5
        0x7E00_0280,              // v0 = 0
        0xBE80_0380 | u32::from(scc), // s0 = scc
        0xBF07_8000,              // s_cmp_lg_u32 s0, 0
    ];
    words.resize(LOAD_AT / 4, 0xBF80_0000);
    words.extend(load);
    words.extend([
        0xBF8C_3F70,              // s_waitcnt vmcnt(0)
        0x8505_8081,              // s_cselect_b32 s5, 1, 0
        0x7E28_0205,              // v20 = s5
        0xE01C_2000, 0x8002_1400, // buffer_store_format_xyzw v[20:23], v0, s[8:11], 0 idxen
        0xBF81_0000,              // s_endpgm
    ]);
    words
}

struct Host {
    memory: BTreeMap<u64, u8>,
    id: u32,
    slot: u32,
    coords: BTreeMap<u32, Vec<u32>>,
    written: Vec<[u32; 4]>,
}

impl Host {
    fn new(id: u32) -> Self {
        let mut memory = BTreeMap::new();
        let uav = 7 | TEXBUF_BIT | (4 << TEXBUF_DWORDS_SHIFT);
        for (at, word) in [
            (0u64, VIEW_TAG),
            (24, RADIANCE_SLOT),
            (0x40, VIEW_TAG),
            (0x40 + 12, 5),
            (0x40 + 24, uav),
            (0xC0, VIEW_TAG),
            (0xC0 + 24, ID_SLOT | UINT_IMAGE_BIT),
        ] {
            memory.extend(word.to_le_bytes().into_iter().zip(TABLE + at..).map(|(b, a)| (a, b)));
        }
        Self { memory, id, slot: 0, coords: BTreeMap::new(), written: vec![] }
    }
}

impl Hooks for Host {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes))
            .fold(0, |v, k| v | u64::from(self.memory.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn image_slot(&mut self, slot: u32) {
        self.slot = slot;
    }
    fn texel_at(&mut self, _: u32, channel: u32, coord: &[u32]) -> Option<f32> {
        self.coords.insert(self.slot, coord[..2].to_vec());
        let bits = match self.slot {
            RADIANCE_SLOT => RADIANCE.get(channel as usize).copied().unwrap_or(0),
            ID_SLOT if channel == 0 => self.id,
            _ => 0,
        };
        Some(f32::from_bits(bits))
    }
    fn image_write(&mut self, _: [u32; 2], texel: [u32; 4]) {
        self.written.push(texel);
    }
}

/// `v[20:23]` after the load, and the texel each image was read at.
fn run(load: &'static [u32], scc: bool, id: u32, patched: bool) -> ([u32; 4], BTreeMap<u32, Vec<u32>>) {
    let mut code: Vec<u8> = program(load, scc).iter().flat_map(|w| w.to_le_bytes()).collect();
    if patched {
        assert!(reroute(&mut code, &[(LOAD_AT, load)]));
    }
    let words: Vec<u32> = code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let module = super::tests_texbuf::with_switch(true, || compute_module_with(&words, 32, layout()));
    let mut host = Host::new(id);
    sim::run_hooked(&module, &[], &mut host);
    assert_eq!(host.written.len(), 1, "one result");
    (host.written[0], host.coords)
}

const LOADS: [(&[u32], [u32; 2]); 4] =
    [(LOAD_19_24, [2, 5]), (LOAD_20_21, [3, 4]), (LOAD_20_24, [3, 5]), (LOAD_19_21, [2, 4])];

#[test]
fn an_invalid_rays_radiance_reads_zero_and_a_valid_ones_is_unchanged() {
    for (load, texel) in LOADS {
        for id in [0, 0x4000_1234, 0xDFFF_FFFF, 0x2000_0000, 0xFFFF_FFFF] {
            for scc in [false, true] {
                let ([s, r, g, b], coords) = run(load, scc, id, true);
                let want = if id >> 29 & 1 == 1 { [0; 3] } else { RADIANCE };
                assert_eq!([r, g, b], want, "{load:x?} id {id:#x}");
                assert_eq!(s, u32::from(scc), "SCC, {load:x?} id {id:#x}");
                assert_eq!(coords[&RADIANCE_SLOT], texel, "{load:x?}");
                assert_eq!(coords[&ID_SLOT], texel, "the ID of the same texel, {load:x?}");
            }
        }
    }
}

/// The title's own load takes the radiance whatever the ray ID says: the fault the rule is for.
#[test]
fn the_titles_load_takes_an_invalid_rays_radiance() {
    for (load, _) in LOADS {
        let ([_, r, g, b], coords) = run(load, true, 0xFFFF_FFFF, false);
        assert_eq!([r, g, b], RADIANCE);
        assert!(!coords.contains_key(&ID_SLOT));
    }
}
