//! `image_bvh_intersect_ray` / `image_bvh64_intersect_ray` on the reference: the node the
//! descriptor and pointer name (`victory_shader::bvh::node_address`), read from the fake memory,
//! tested by `victory_shader::bvh::intersect` -- the arithmetic the emitter's node test
//! (`bvh_node.rs`) is checked against. Operand order as there: node pointer (one dword, two for
//! the 64-bit form), extent, origin xyz, direction xyz, inverse direction xyz.
//!
//! `ARCHDIFF_BVH` says what the nodes hold: `seeded` (default, the fake memory's words: a
//! garbage structure), `zero` (every node word zero: a structure that was never built) or
//! `miss` (the node test answers [`crate::emitter::bvh::miss`], what the default (no BVH built)
//! translates it to).

use victory_shader::bvh::{self, Ray};
use victory_shader::gfx10::{Fields, Operand};

use super::native::Native;

/// What the reference's nodes hold (see the module comment).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Nodes {
    Seeded,
    Zero,
    Miss,
    /// Every node is [`cycle_node`], whatever its address: a structure whose every child is
    /// the node itself and whose every box contains every ray (`ARCHDIFF_BVH=cycle`). The
    /// addresses read are kept in [`CYCLE_READS`] so the translation's loads can answer the
    /// same node there (`tests_rt_loops.rs`).
    Cycle,
}

pub fn nodes() -> Nodes {
    match std::env::var("ARCHDIFF_BVH").as_deref() {
        Ok("zero") => Nodes::Zero,
        Ok("miss") => Nodes::Miss,
        Ok("cycle") => Nodes::Cycle,
        _ => Nodes::Seeded,
    }
}

/// Where [`cycle_node`]'s children point: 64-byte aligned, above the guard's 64 KiB floor.
pub const CYCLE_NODE: u64 = 0x10_0000;

thread_local! {
    /// The node addresses the reference read under [`Nodes::Cycle`].
    pub static CYCLE_READS: std::cell::RefCell<std::collections::BTreeSet<u64>> = Default::default();
}

/// A 32-bit box node (kind 5) whose four children all name [`CYCLE_NODE`] and whose four boxes
/// are +-1e30 on every axis: the worst a garbage or stale structure can be.
pub fn cycle_node() -> [u32; 28] {
    let child = (CYCLE_NODE >> 6 << 3) as u32 | 5;
    let (low, high) = ((-1e30f32).to_bits(), 1e30f32.to_bits());
    let mut words = [0u32; 28];
    words[..4].fill(child);
    for b in 0..4 {
        words[4 + 6 * b..7 + 6 * b].fill(low);
        words[7 + 6 * b..10 + 6 * b].fill(high);
    }
    words
}

impl Native<'_> {
    /// One lane's node test.
    pub(super) fn bvh(&mut self, name: &str, f: &Fields) -> Result<(), String> {
        let Fields::Image { data: Operand::Vector { reg, .. }, addr, rsrc: Operand::Scalar { code, .. }, .. } = f else {
            return Err(format!("ref: {name} operands"));
        };
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(());
        }
        let at = |k: usize| -> Operand {
            match addr.as_slice() {
                [Operand::Vector { reg, .. }] => Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 },
                [one] => *one,
                many => many[k.min(many.len() - 1)],
            }
        };
        let wide = name == "image_bvh64_intersect_ray";
        let low = self.read(&at(0))?;
        let high = if wide { self.read(&at(1))? } else { 0 };
        let pointer = u64::from(low) | u64::from(high) << 32;
        let skip = usize::from(wide);
        let mut r = [0f32; 10];
        for (k, v) in r.iter_mut().enumerate() {
            *v = f32::from_bits(self.read(&at(k + 1 + skip))?);
        }
        let ray = Ray { extent: r[0], origin: [r[1], r[2], r[3]], direction: [r[4], r[5], r[6]], inverse: [r[7], r[8], r[9]] };
        let (word0, word1) = (self.wave.sgpr[*code as usize], self.wave.sgpr[*code as usize + 1]);
        let kind = bvh::kind(pointer);
        let out = match nodes() {
            Nodes::Miss => crate::emitter::bvh::miss(kind),
            mode => {
                let address = bvh::node_address(word0, word1, pointer);
                let mut words = [0u32; 28];
                if mode == Nodes::Cycle && address >= crate::emitter::memory_guard::MIN_DEVICE_ADDRESS {
                    CYCLE_READS.with(|r| r.borrow_mut().insert(address));
                    words = cycle_node();
                }
                // The translation reads a null node as zero (`bvh_node::load_node`).
                if mode == Nodes::Seeded && address >= crate::emitter::memory_guard::MIN_DEVICE_ADDRESS {
                    for (k, w) in words.iter_mut().enumerate() {
                        *w = self.mem.read(address + 4 * k as u64, 4) as u32;
                    }
                }
                bvh::intersect(&words, kind, &ray, word1 & bvh::BOX_SORT != 0)
            }
        };
        if std::env::var_os("ARCHDIFF_PCS").is_some() || std::env::var_os("ARCHDIFF_BVH_LOG").is_some() {
            println!("    bvh lane {} pointer {pointer:#x} kind {kind} ray {r:?} -> {out:08x?}", self.lane);
        }
        for (k, v) in out.iter().enumerate() {
            self.write32(&Operand::Vector { reg: reg + k as u8, dwords: 1 }, *v)?;
        }
        Ok(())
    }
}
