//! `VICTORY_GUARD_TABLE_REGS`: the guard's table snapshot taken once at entry
//! must give the verdict the per-access form gives, for an address in a hot
//! range, one only the binary search finds, one in a gap, and one that
//! straddles a range's end. Run on the interpreter over a fake memory that
//! holds the header, a four-range table and the data.

use std::collections::BTreeMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::ptr_check::{COUNT_AT, HOT0_AT, HOT1_AT};
use super::sim::{self, Val, mem::Hooks};
use super::tests_ptr::with_guard;
use super::tests_register::with_register_address;
use super::tests_valu::{mov, vop2};

const H: u64 = 0x40 << 32;
const HEADER: u64 = 0x7000_0000;
const TABLE: u64 = 0x7100_0000;
/// `(base, span)` sorted by base; the first two are the widest, which the host
/// precomputes as the hot ranges.
const RANGES: [(u64, u64); 4] = [
    (H + 0x1_0000, 0x1_0000),
    (H + 0x4_0000, 0x8000),
    (H + 0x8_0000, 0x4000),
    (H + 0xC_0000, 0x1000),
];
const FILL: u32 = 0xABAB_ABAB;
/// The flat table's place ([`victory_shader::guard_flat`]); words not set read 0.
const FLAT: std::ops::Range<u64> = {
    use victory_shader::guard_flat::{AT, PAGES};
    HEADER + AT as u64..HEADER + (AT + 4 * PAGES) as u64
};

struct Mem {
    bytes: BTreeMap<u64, u8>,
    /// Every address the program loaded: a refused access never reaches memory.
    loads: Vec<u64>,
}

impl Mem {
    fn set(&mut self, a: u64, bytes: u32, v: u64) {
        for k in 0..u64::from(bytes) {
            self.bytes.insert(a + k, (v >> (8 * k)) as u8);
        }
    }
    fn new(ranges: &[(u64, u64)]) -> Mem {
        let mut m = Mem { bytes: BTreeMap::new(), loads: vec![] };
        m.set(HEADER, 8, TABLE);
        for (i, (base, span)) in ranges.iter().enumerate() {
            m.set(TABLE + 16 * i as u64, 8, *base);
            m.set(TABLE + 16 * i as u64 + 8, 8, *span);
        }
        m.set(TABLE + u64::from(COUNT_AT), 4, ranges.len() as u64);
        for (hot, (base, span)) in [HOT0_AT, HOT1_AT].into_iter().zip(ranges) {
            m.set(TABLE + u64::from(hot), 8, *base);
            m.set(TABLE + u64::from(hot) + 8, 8, base + span);
        }
        let mut dir = vec![0; victory_shader::guard_dir::BUCKETS];
        victory_shader::guard_dir::write(ranges.iter().map(|r| r.0), &mut dir);
        let mut cells = vec![0; dir.len() * victory_shader::guard_dir::CELL_WORDS];
        victory_shader::guard_dir::write_cells(ranges.iter().copied(), &mut cells);
        for (k, word) in dir.iter().chain(&cells).enumerate() {
            m.set(TABLE + (victory_shader::guard_dir::DIR_AT + 4 * k) as u64, 4, u64::from(*word));
        }
        let mut flat = vec![];
        victory_shader::guard_flat::update(&[], ranges, |page, word| flat.push((page, word)));
        m.set(HEADER + victory_shader::guard_flat::WINDOW_AT as u64, 8, victory_shader::guard_flat::window_word(ranges));
        for (page, word) in flat {
            m.set(FLAT.start + 4 * page as u64, 4, u64::from(word));
        }
        m
    }
}

impl Hooks for Mem {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        (set == 0 && binding == 0).then(|| {
            let mut words = vec![0u64; 64];
            words[62] = HEADER;
            words
        })
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.loads.push(address);
        let fill = if FLAT.contains(&address) { 0 } else { FILL };
        (0..u64::from(bytes)).fold(0, |v, k| {
            v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(fill.to_le_bytes()[(k % 4) as usize])) << (8 * k)
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.set(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// Whether `global_load_dword v4, v[1:2]` at `H + lane0 * 4` reached memory.
fn load_at(lane0: u32, snapshot: bool) -> bool {
    load_in(H, &RANGES, lane0, snapshot)
}

/// The same at `high + lane0 * 4` (`high` a multiple of 4 GiB) with `ranges` in the table.
fn load_in(high: u64, ranges: &[(u64, u64)], lane0: u32, snapshot: bool) -> bool {
    let parts = vec![
        mov(2, (high >> 32) as u32),
        vec![0x3402_0082],
        {
            let mut w = vop2(0x25, 1, 255, super::tests_valu::V1);
            w.push(0);
            w
        },
        vec![0xDC00_0000 | 2 << 14 | 0xc << 18, 1 | 0x7d << 16 | 4 << 24],
        vec![0xBF81_0000],
    ];
    let words: Vec<u32> = parts.iter().flatten().copied().collect();
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![victory_shader::native::RootParam {
            root: victory_shader::native::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let build = || {
        with_guard(true, false, || {
            with_register_address(true, || crate::driver::translate_with_registers(&program))
        })
        .expect("it translates")
    };
    let (module, _registers) = if snapshot { super::ptr_regs::tests::forced(build) } else { build() };
    if let Some(e) = super::tests::validate(&module) {
        panic!("invalid SPIR-V: {e}");
    }
    let vec3 = |x: u32| Val::Comp(vec![Val::Int(x), Val::Int(0), Val::Int(0)]);
    let mut mem = Mem::new(ranges);
    let _ = sim::run_hooked(
        &module,
        &[(41, Val::Int(lane0)), (29, Val::Int(lane0)), (26, vec3(0)), (27, vec3(lane0))],
        &mut mem,
    );
    mem.loads.contains(&(high + u64::from(lane0) * 4))
}

fn admitted(address: u64) -> bool {
    RANGES.iter().any(|(b, s)| address >= *b && address + 4 <= b + s)
}

#[test]
fn the_snapshot_form_gives_the_per_access_verdicts() {
    // Offsets from H in bytes, all dword aligned (the lane index is the dword).
    let cases: [u64; 16] = [
        0x1_0000,  // R0 first dword (hot)
        0x1_FFFC,  // R0 last dword
        0x2_0000,  // one past R0: a gap
        0x4_0000,  // R1 first (hot)
        0x4_7FFC,  // R1 last
        0x4_8000,  // one past R1
        0x8_0000,  // R2 first (search only)
        0x8_3FFC,  // R2 last
        0x8_4000,  // one past R2
        0xC_0000,  // R3 first (search only)
        0xC_0FFC,  // R3 last
        0xC_1000,  // one past R3
        0x0,       // below every range
        0xFFFC,    // just below R0
        0x6_0000,  // between R1 and R2
        0x10_0000, // above every range
    ];
    let (mut yes, mut no, mut searched) = (0, 0, 0);
    for off in cases {
        let want = admitted(H + off);
        let lane0 = (off / 4) as u32;
        assert_eq!(load_at(lane0, false), want, "per-access verdict at +{off:#x}");
        assert_eq!(load_at(lane0, true), want, "snapshot verdict at +{off:#x}");
        if want {
            yes += 1;
            searched += usize::from(off >= 0x8_0000);
        } else {
            no += 1;
        }
    }
    assert!(yes >= 8 && no >= 6 && searched >= 4, "cases cover hot, searched and refused: {yes}/{no}/{searched}");
}

#[test]
fn the_directory_gives_the_per_access_verdicts() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_GUARD_DIR", "1") };
    // These ranges lie past the directory's span: the last bucket, always searched.
    the_snapshot_form_gives_the_per_access_verdicts();
    low_verdicts(0x1000);
}

#[test]
fn the_flat_table_gives_the_per_access_verdicts() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_GUARD_FLAT", "1") };
    low_verdicts(0);
}

/// Every range edge of a low table, against the ranges; the last range starts `odd` bytes into its page.
fn low_verdicts(odd: u64) {
    // Low ones on 64 KiB pages (two in the first bucket, one over a bucket's edge, one `odd`).
    const LOW: u64 = 2 << 32;
    let ranges = [
        (LOW + 0x1_0000, 0x4_0000),
        (LOW + 0x10_0000, 0x4_0000),
        (LOW + 0x7F_0000, 0x3_0000),
        (LOW + 0x100_0000, 0x1_0000),
        (LOW + 0x200_0000 + odd, 0x1000),
    ];
    let mut yes = 0;
    for (base, span) in ranges {
        for address in [base - 4, base, base + span - 4, base + span, (base | 0x7F_FFFF) + 1] {
            let want = ranges.iter().any(|(b, s)| address >= *b && address + 4 <= b + s);
            assert_eq!(load_in(LOW, &ranges, ((address - LOW) / 4) as u32, true), want, "{address:#x}");
            yes += usize::from(want);
        }
    }
    assert!(yes >= 10, "{yes}");
}

#[test]
fn reach_snapshot_matches_per_access() {
    // Root descriptor `s[0:1]` holds `base` (in R0, R1, R2, R3, gap, or 0); `s_load_dword s4, s[0:1], off`
    // routes through `ptr_check_reach(base)` when `VICTORY_VIEW_DIRECT=1`, storing `s4` into `s[2:3]`?
    // Even simpler: compute root load from `s[0:1]` + global write of `s4` via register address or
    // run `sim::run_hooked` and check `ptr_check_reach` loads vs snapshot verdicts.
    let prog: [u32; 5] = [
        0xF400_0100, 0xFA00_0000, // s_load_dword s4, s[0:1], 0x0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0x7E08_0204,              // v_mov_b32 v4, s4
        0xBF81_0000,              // s_endpgm
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![victory_shader::native::RootParam {
            root: victory_shader::native::RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code: prog.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let build = |snapshot: bool| {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", "1") };
        let run = || with_guard(true, false, || crate::driver::translate_with_registers(&program)).expect("it translates");
        let (module, regs) = if snapshot { super::ptr_regs::tests::forced(run) } else { super::ptr_regs::tests::unforced(run) };
        if let Some(e) = super::tests::validate(&module) {
            panic!("invalid SPIR-V: {e}");
        }
        (module, regs)
    };
    let (per_access, regs_pa) = build(false);
    let (snap, regs_snap) = build(true);
    let reg_v4 = |regs: &[(Reg, u32)]| regs.iter().find(|(r, _)| *r == Reg::V(4)).map(|(_, id)| *id).unwrap();

    struct ReachMem {
        inner: Mem,
        slot0: u64,
        header: u64,
    }
    impl Hooks for ReachMem {
        fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
            (set == 0 && binding == 0).then(|| {
                let mut words = vec![0u64; 64];
                words[0] = self.slot0;
                words[62] = self.header;
                words
            })
        }
        fn load(&mut self, address: u64, bytes: u32) -> u64 {
            self.inner.load(address, bytes)
        }
        fn store(&mut self, address: u64, bytes: u32, value: u64) {
            self.inner.store(address, bytes, value);
        }
        fn lane(&self) -> u32 {
            0
        }
    }
    let sentinel = 0xDEAD_BEEFu32;
    let base_addrs = [
        H + 0x1_0000, // R0 hot
        H + 0x4_0000, // R1 hot
        H + 0x8_0000, // R2 binary search
        H + 0xC_0000, // R3 binary search
        H + 0x6_0000, // gap
        H + 0x1_FFFE, // straddling (< 4 bytes remaining -> reach=2 < 4)
        0x1000,       // below MIN_DEVICE_ADDRESS
        0,            // null
    ];
    for header in [HEADER, 0] {
        for slot0 in base_addrs {
            let mut m_pa = ReachMem { inner: Mem::new(&RANGES), slot0, header };
            m_pa.inner.set(slot0, 4, u64::from(sentinel));
            let mut m_snap = ReachMem { inner: Mem::new(&RANGES), slot0, header };
            m_snap.inner.set(slot0, 4, u64::from(sentinel));
            let out_pa = sim::run_hooked(&per_access, &[], &mut m_pa);
            let out_snap = sim::run_hooked(&snap, &[], &mut m_snap);
            let v_pa = out_pa.vars.get(&reg_v4(&regs_pa)).cloned();
            let v_snap = out_snap.vars.get(&reg_v4(&regs_snap)).cloned();
            assert_eq!(
                v_pa,
                v_snap,
                "ptr_check_reach mismatch for slot0={slot0:#x}, header={header:#x}"
            );
            let expect = if header != 0 && admitted(slot0) { sentinel } else { 0 };
            assert_eq!(v_snap, Some(Val::Int(expect)));
            // On a hot-range hit (`slot0 == H + 0x1_0000`, `header == HEADER`), snapshot reads only
            // the target dword once from memory (zero guard-table loads in ptr_check_reach).
            if header == HEADER && slot0 == H + 0x1_0000 {
                let data_loads = m_snap.inner.loads.iter().filter(|a| **a == slot0).count();
                assert_eq!(m_snap.inner.loads.len() - data_loads, 6, "snapshot should only load header+hot+count in init_guard_regs (6 reads), zero inside ptr_check_reach");
            }
        }
    }
}

