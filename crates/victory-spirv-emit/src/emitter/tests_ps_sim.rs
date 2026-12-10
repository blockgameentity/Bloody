//! Diagnostic, `#[ignore]`d: runs a translated pixel shader (`SIM_SPV=<file>`, from
//! `ps_dump`) in the simulator with distinct non-zero inputs everywhere (every texel
//! channel, every loaded dword) and prints the colour output (`SIM_OUT=<variable id>`,
//! default 59). A channel that stays 0 here has no ALU path to it.
use std::collections::BTreeMap;

use super::ptr_check::{COUNT_AT, HOT0_AT, HOT1_AT};
use super::sim::{self, Val, mem::Hooks};

const HEADER: u64 = 0x7000_0000;
const TABLE: u64 = 0x7100_0000;

struct Fill {
    texel: u32,
    fixed: BTreeMap<u64, u8>,
}

impl Fill {
    fn new() -> Fill {
        let mut f = Fill { texel: 0, fixed: BTreeMap::new() };
        // One admitted range over the whole address space the pattern can name.
        f.set(HEADER, 8, TABLE);
        f.set(TABLE, 8, 0);
        f.set(TABLE + 8, 8, 1 << 47);
        f.set(TABLE + u64::from(COUNT_AT), 4, 1);
        for hot in [HOT0_AT, HOT1_AT] {
            f.set(TABLE + u64::from(hot), 8, 0);
            f.set(TABLE + u64::from(hot) + 8, 8, 1 << 47);
        }
        f
    }
    fn set(&mut self, a: u64, bytes: u32, v: u64) {
        for k in 0..u64::from(bytes) {
            self.fixed.insert(a + k, (v >> (8 * k)) as u8);
        }
    }
}

fn pattern(address: u64) -> f32 {
    let h = (address >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
    0.25 + (h % 1000) as f32 / 1400.0
}

impl Hooks for Fill {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        let mut w: Vec<u64> = (0..0x400u64).map(|k| 0x4000_0000 + k * 0x1_0000).collect();
        w[62] = HEADER;
        Some(w)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        if (HEADER..TABLE + 0x1000).contains(&address) {
            return (0..u64::from(bytes))
                .fold(0, |v, k| v | u64::from(self.fixed.get(&(address + k)).copied().unwrap_or(0)) << (8 * k));
        }
        let w = u64::from(pattern(address).to_bits());
        if bytes >= 8 { w | u64::from(pattern(address + 4).to_bits()) << 32 } else { w }
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn texel(&mut self, _op: u32, channel: u32) -> Option<f32> {
        self.texel += 1;
        let zero: Vec<u32> = std::env::var("SIM_TEXEL_ZERO").unwrap_or_default().split(',').filter_map(|s| s.parse().ok()).collect();
        let only: Option<u32> = std::env::var("SIM_ONLY_INSN").ok().and_then(|s| s.parse().ok());
        let insn = (self.texel - 1) / 4;
        let (lo, hi) = std::env::var("SIM_RANGE").ok().and_then(|s| s.split_once('-').map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(9999)))).unwrap_or((0u32, 9999u32));
        if only.is_some_and(|n| n != insn) || insn < lo || insn > hi {
            return Some(0.3 + 0.1 * (channel + 1) as f32);
        }
        if zero.contains(&channel) {
            return Some(0.0);
        }
        if let Ok(v) = std::env::var("SIM_TEXEL_ALL") {
            return v.parse().ok();
        }
        Some(0.3 + 0.1 * (channel + 1) as f32 + (self.texel % 7) as f32 * 0.01)
    }
}

#[test]
#[ignore]
fn ps_sim_outputs() {
    let Ok(path) = std::env::var("SIM_SPV") else { return };
    let spv = std::fs::read(path).expect("read spv");
    let id: u32 = std::env::var("SIM_OUT").ok().and_then(|s| s.parse().ok()).unwrap_or(59);
    let mut hooks = Fill::new();
    let out = sim::run_hooked(&spv, &[], &mut hooks);
    let v = out.vars.get(&id).cloned();
    eprintln!("output %{id} = {v:?}");
    let Some(Val::Comp(c)) = v else { panic!("no output") };
    let f = |k: usize| if let Val::Float(x) = c[k] { x } else { f32::NAN };
    eprintln!("texel calls {}  rgba = {} {} {} {}", hooks.texel, f(0), f(1), f(2), f(3));
}
