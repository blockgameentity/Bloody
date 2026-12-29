//! Blood AVX2 acceleration for `title_barrier::ledger` and `title_barrier::later::back`.
//!
//! Default ON when the CPU supports AVX2 + BMI1; set
//! `VICTORY_BLOOD_CMD_REPLAY=0|off|false` to force the pure-Rust paths.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use smallvec::SmallVec;
use victory_blood::cmd_replay as blood;

use super::columns::{AS_WRITER, COLS, OTHER, VIRTUAL};
use super::later::{Event, Later};
use super::ledger::{Epoch, reached};
use super::columns::Dep;

/// Whether the Blood `cmd_replay` kernels are enabled
/// (`VICTORY_BLOOD_CMD_REPLAY=0|off|false` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let env_on = !std::env::var("VICTORY_BLOOD_CMD_REPLAY")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && blood::supported();
    if on {
        let _ = blood::anchor();
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether the Blood `barrier_fast_v3` kernels are enabled (default ON when AVX2+BMI1+BMI2
/// are supported; `VICTORY_BLOOD_BARRIER_V3=0|off|false` opts out).
#[inline]
pub(super) fn barrier_v3_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_barrier_v3(&ON),
    }
}

#[cold]
fn init_barrier_v3(slot: &AtomicU8) -> bool {
    let on = victory_blood::barrier_fast_v3::enabled();
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
pub(super) const fn epoch_col(producer: u8) -> u16 {
    if producer >= VIRTUAL {
        0
    } else if producer == AS_WRITER {
        OTHER
    } else {
        1u16 << producer
    }
}

#[inline]
pub(super) const fn epoch_dbit(producer: u8) -> u16 {
    if producer <= AS_WRITER {
        1u16 << producer
    } else {
        0
    }
}

#[inline]
pub(super) const fn epoch_meta(producer: u8) -> u64 {
    blood::pack_meta(epoch_col(producer), epoch_dbit(producer), producer)
}

#[inline]
pub(super) const fn epoch_from_soa(state: u64, meta: u64) -> Epoch {
    Epoch {
        producer: ((meta >> 32) & 0xff) as u8,
        state,
    }
}

/// Precomputed `Ledger` starting SoA table (matches `ledger::START`, 25 entries).
pub(super) const START_LEN: usize = VIRTUAL as usize + COLS;
pub(super) const START_SOA: [u64; blood::SOA_LEN] = {
    let mut out = [0u64; blood::SOA_LEN];
    let mut i = 0;
    while i < START_LEN {
        let p = i as u8;
        if i >= VIRTUAL as usize {
            out[i] = reached((i - VIRTUAL as usize) as u32);
        }
        out[blood::SOA_META_OFF + i] = epoch_meta(p);
        i += 1;
    }
    out
};

/// Compact SoA epoch table (same 1024-byte footprint as `SmallVec<[Epoch; 64]>`).
#[derive(Clone)]
pub(super) struct LedgerSoa {
    pub(super) soa: [u64; blood::SOA_LEN],
    pub(super) len: usize,
}

impl std::fmt::Debug for LedgerSoa {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries((0..self.len).map(|i| epoch_from_soa(self.soa[i], self.soa[blood::SOA_META_OFF + i])))
            .finish()
    }
}

impl LedgerSoa {
    #[inline]
    pub(super) const fn new_start() -> Self {
        Self {
            soa: START_SOA,
            len: START_LEN,
        }
    }

    #[inline]
    pub(super) const fn new_empty() -> Self {
        Self {
            soa: [0u64; blood::SOA_LEN],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, producer: u8, state: u64) -> bool {
        if self.len >= blood::SOA_CAP {
            return false;
        }
        let i = self.len;
        self.soa[i] = state;
        self.soa[blood::SOA_META_OFF + i] = epoch_meta(producer);
        self.len = i + 1;
        true
    }

    #[inline]
    pub(super) fn to_vec(&self) -> SmallVec<[Epoch; 64]> {
        let mut v = SmallVec::new();
        for i in 0..self.len {
            v.push(epoch_from_soa(self.soa[i], self.soa[blood::SOA_META_OFF + i]));
        }
        v
    }

    #[inline]
    pub(super) fn flush_single_dedup(&mut self, d: &Dep) {
        let d_packed = blood::pack_dep(d.src_exec, d.dst_exec, d.writes, d.src);
        self.len = if barrier_v3_enabled() {
            victory_blood::barrier_fast_v3::ledger_flush_single_dedup(&mut self.soa, self.len, d_packed, d.vis)
        } else {
            blood::ledger_flush_single_dedup(&mut self.soa, self.len, d_packed, d.vis)
        };
    }

    #[inline]
    pub(super) fn flush_batch_dedup(&mut self, batch_soa: &[u64], bn: usize) -> bool {
        if !barrier_v3_enabled() {
            return false;
        }
        let Some(new_len) = victory_blood::barrier_fast_v3::ledger_flush_batch_dedup(&mut self.soa, self.len, batch_soa, bn) else {
            return false;
        };
        self.len = new_len;
        true
    }

    #[inline]
    pub(super) fn dedup(&mut self) {
        self.len = if barrier_v3_enabled() {
            victory_blood::barrier_fast_v3::ledger_dedup(&mut self.soa, self.len)
        } else {
            blood::ledger_dedup(&mut self.soa, self.len)
        };
    }

    #[inline]
    pub(super) fn work_in(&self, cols: u16) -> Option<(u16, u16)> {
        blood::ledger_work_in(&self.soa, self.len, cols)
    }

    #[inline]
    pub(super) fn judge_nobatch(
        &self,
        lean: bool,
        d: &Dep,
        wanted: u64,
    ) -> blood::JudgeVerdict {
        let d_packed = blood::pack_dep(d.src_exec, d.dst_exec, d.writes, d.src);
        let d_vis_dst = blood::pack_vis_dst(d.vis, d.dst);
        blood::ledger_judge_nobatch(&self.soa, self.len, lean, d_packed, d_vis_dst, wanted)
    }

    #[inline]
    pub(super) fn judge_batch(
        &self,
        lean: bool,
        batch_soa: &[u64],
        bn: usize,
        d: &Dep,
        wanted: u64,
    ) -> blood::JudgeVerdict {
        let d_packed = blood::pack_dep(d.src_exec, d.dst_exec, d.writes, d.src);
        let d_vis_dst = blood::pack_vis_dst(d.vis, d.dst);
        blood::ledger_judge_batch(
            &self.soa,
            self.len,
            lean,
            batch_soa,
            bn,
            d_packed,
            d_vis_dst,
            wanted,
        )
    }

    #[inline]
    pub(super) fn merge(&mut self, producer: u8) -> u16 {
        let mut of = [0usize; 16];
        let mut of_len = 0usize;
        for i in 0..self.len {
            let p = ((self.soa[blood::SOA_META_OFF + i] >> 32) & 0xff) as u8;
            if p == producer && of_len < of.len() {
                of[of_len] = i;
                of_len += 1;
            }
        }
        let mut best = (u32::MAX, 0usize, 0usize);
        for n in 0..of_len {
            let i = of[n];
            for &j in &of[n + 1..of_len] {
                let (a, b) = (self.soa[i], self.soa[j]);
                if a != 0 && b != 0 {
                    best = best.min(((a ^ b).count_ones(), i, j));
                }
            }
        }
        let (_, i, j) = best;
        if i == j {
            return 0;
        }
        let (a, b) = (self.soa[i], self.soa[j]);
        self.soa[i] = a & b;
        let last = self.len - 1;
        if j != last {
            self.soa[j] = self.soa[last];
            self.soa[blood::SOA_META_OFF + j] = self.soa[blood::SOA_META_OFF + last];
        }
        self.len = last;
        let differ = a ^ b;
        ((differ & super::columns::EXEC_MASK)
            | ((differ & super::columns::AVAIL_MASK) >> super::columns::AVAIL)) as u16
    }

    #[inline]
    pub(super) fn forget(&mut self, mut cols: u16, lean: bool) {
        if lean {
            for i in 0..self.len {
                let p = ((self.soa[blood::SOA_META_OFF + i] >> 32) & 0xff) as u8;
                if p >= VIRTUAL {
                    let c = u32::from(p - VIRTUAL);
                    if cols & (1u16 << c) != 0 {
                        self.soa[i] = reached(c);
                        cols &= !(1u16 << c);
                    }
                }
            }
        }
        if cols == 0 {
            return;
        }
        for c in 0..COLS {
            if cols & (1u16 << c) == 0 {
                continue;
            }
            let (producer, state) = (VIRTUAL + c as u8, reached(c as u32));
            let mut found = false;
            for i in 0..self.len {
                let p = ((self.soa[blood::SOA_META_OFF + i] >> 32) & 0xff) as u8;
                if p == producer {
                    self.soa[i] = state;
                    found = true;
                    break;
                }
            }
            if !found {
                let _ = self.push(producer, state);
            }
        }
    }

    #[inline]
    pub(super) fn verify_narrow(
        &self,
        batch_soa: &[u64],
        bn: usize,
        d: &Dep,
        n: &Dep,
        wanted: u64,
    ) -> bool {
        for i in 0..self.len {
            let e = epoch_from_soa(self.soa[i], self.soa[blood::SOA_META_OFF + i]);
            let add = e.global(d);
            let mut have = e.state;
            if add & !have != 0 {
                for bi in 0..bn {
                    let bp = batch_soa[2 * bi];
                    let bv = batch_soa[2 * bi + 1];
                    let bg = Dep {
                        src_exec: (bp & 0xffff) as u16,
                        dst_exec: ((bp >> 16) & 0xffff) as u16,
                        writes: ((bp >> 32) & 0xffff) as u16,
                        vis: bv,
                        ..Dep::default()
                    };
                    have |= e.global(&bg);
                }
            }
            let miss = (add & !have) & wanted;
            if miss != 0 && (miss & !e.global(n)) != 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(super) fn forget_fits(&self, cols: u16) -> bool {
        let needed = cols.count_ones() as usize;
        if self.len + needed <= blood::SOA_CAP {
            return true;
        }
        let mut present = 0u16;
        for i in 0..self.len {
            let p = ((self.soa[blood::SOA_META_OFF + i] >> 32) & 0xff) as u8;
            if p >= VIRTUAL {
                present |= 1u16 << (p - VIRTUAL);
            }
        }
        self.len + (cols & !present).count_ones() as usize <= blood::SOA_CAP
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn try_judge<R>(
        &self,
        lean: bool,
        batch_deps: impl IntoIterator<Item = Dep>,
        d: &Dep,
        wanted: u64,
        on_narrow: impl FnOnce(u16, u16, &[u64], usize) -> R,
        on_drop: R,
        on_keep: R,
    ) -> Option<R> {
        let mut batch_soa = [0u64; 16];
        let mut bn = 0usize;
        for bd in batch_deps {
            if bn >= 8 {
                return None;
            }
            batch_soa[2 * bn] = blood::pack_dep(bd.src_exec, bd.dst_exec, bd.writes, bd.src);
            batch_soa[2 * bn + 1] = bd.vis;
            bn += 1;
        }
        let bv = if bn == 0 {
            self.judge_nobatch(lean, d, wanted)
        } else {
            self.judge_batch(lean, &batch_soa, bn, d, wanted)
        };
        Some(match bv {
            blood::JudgeVerdict::Drop => on_drop,
            blood::JudgeVerdict::Keep => on_keep,
            blood::JudgeVerdict::Narrow { src, dst } => on_narrow(src, dst, &batch_soa, bn),
        })
    }

    #[inline]
    pub(super) fn work_in_apply(
        &mut self,
        cols: u16,
        lean: bool,
    ) -> Result<(), Option<(u16, u16)>> {
        let Some((push_mask, merge_mask)) = self.work_in(cols) else {
            return Err(None);
        };
        let mut pm = push_mask;
        while pm != 0 {
            let producer = pm.trailing_zeros() as u8;
            pm &= pm - 1;
            if !self.push(producer, 0) {
                return Err(Some((pm | (1u16 << producer), merge_mask)));
            }
            if merge_mask & (1u16 << producer) != 0 {
                let diff = self.merge(producer);
                if diff != 0 {
                    if !self.forget_fits(diff) {
                        return Err(Some((pm, merge_mask)));
                    }
                    self.forget(diff, lean);
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn state(&self) -> Vec<(u8, u64)> {
        (0..self.len)
            .map(|i| {
                let e = epoch_from_soa(self.soa[i], self.soa[blood::SOA_META_OFF + i]);
                (e.producer, e.state)
            })
            .collect()
    }
}

/// Runs `title_barrier::later::back` via Blood when enabled.
/// Returns `None` to fall back to the pure-Rust path.
pub(super) fn later_back(events: &[Event], deps: &[Option<Dep>]) -> Option<Later> {
    if !enabled() || events.is_empty() || deps.is_empty() {
        return None;
    }
    let ev_n = events.len();
    let deps_n = deps.len();
    let mut ev_kind: SmallVec<[u8; 64]> = SmallVec::with_capacity(ev_n);
    let mut ev_arg: SmallVec<[u64; 64]> = SmallVec::with_capacity(ev_n);
    for e in events {
        match *e {
            Event::Work(cols, parts) => {
                ev_kind.push(u8::from(parts));
                ev_arg.push(cols as u64);
            }
            Event::Barrier(cmd, first) => {
                ev_kind.push(2);
                ev_arg.push((cmd as u64) | ((first as u64) << 32));
            }
        }
    }
    let mut deps_packed: SmallVec<[u64; 32]> = SmallVec::with_capacity(deps_n);
    let mut deps_vis: SmallVec<[u64; 32]> = SmallVec::with_capacity(deps_n);
    for d in deps {
        match *d {
            Some(dep) => {
                deps_packed.push(blood::pack_later_dep(
                    dep.src_exec,
                    dep.dst_exec,
                    dep.writes,
                    dep.exact,
                ));
                deps_vis.push(dep.vis);
            }
            None => {
                deps_packed.push(blood::DEP_NONE);
                deps_vis.push(0);
            }
        }
    }
    let mut out_at_cmd: SmallVec<[u32; 16]> = SmallVec::from_elem(0, ev_n);
    let mut out_at_first: SmallVec<[u32; 16]> = SmallVec::from_elem(0, ev_n);
    let mut out_cols: SmallVec<[u16; 32]> = SmallVec::from_elem(0, deps_n);
    let at_cnt = if barrier_v3_enabled() {
        victory_blood::barrier_fast_v3::later_back(
            &ev_kind, &ev_arg, ev_n, &deps_packed, &deps_vis, deps_n,
            &mut out_at_cmd, &mut out_at_first, &mut out_cols,
        )?
    } else {
        blood::later_back(
            &ev_kind, &ev_arg, ev_n, &deps_packed, &deps_vis, deps_n,
            &mut out_at_cmd, &mut out_at_first, &mut out_cols,
        )?
    };
    let mut at: SmallVec<[(u32, u32); 16]> = SmallVec::with_capacity(at_cnt);
    for i in 0..at_cnt {
        at.push((out_at_cmd[i], out_at_first[i]));
    }
    Some(Later::from_parts(at, out_cols))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::title_barrier::columns::*;
    use crate::title_barrier::ledger_judge::judge_rust;
    use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

    #[test]
    fn blood_ledger_and_later_back_match_rust_exactly() {
        if !enabled() {
            return;
        }
        let mut seed: u64 = 0x517c_c1b7_2722_0a95;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let dep_cs = lower(S::COMPUTE_SHADER, S::COMPUTE_SHADER | S::FRAGMENT_SHADER, A::SHADER_WRITE, A::SHADER_READ).unwrap();
        let dep_gfx = lower(S::ALL_GRAPHICS, S::ALL_GRAPHICS | S::COMPUTE_SHADER, A::MEMORY_WRITE, A::MEMORY_READ).unwrap();
        let dep_all = lower(S::ALL_COMMANDS, S::ALL_COMMANDS, A::MEMORY_WRITE, A::MEMORY_READ | A::MEMORY_WRITE).unwrap();
        let deps = [dep_cs, dep_gfx, dep_all];

        let mut soa = LedgerSoa::new_start();
        let mut rust_epochs = crate::title_barrier::ledger_judge::START.to_vec();
        let mut lowering = crate::title_barrier::later::Lowering::default();

        for step in 0..120 {
            let d = deps[(next() as usize) % deps.len()];
            let wanted = if step % 3 == 0 { u64::MAX } else { !bits_of((next() as u16) & ALL_COLS) };
            let b = crate::command::Barrier::MemoryScoped {
                src_stage: S::COMPUTE_SHADER | S::FRAGMENT_SHADER,
                dst_stage: S::COMPUTE_SHADER | S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT,
                src_access: A::SHADER_WRITE | A::COLOR_ATTACHMENT_WRITE,
                dst_access: A::SHADER_READ | A::COLOR_ATTACHMENT_READ,
            };
            let v_blood = soa
                .try_judge(
                    true,
                    std::iter::empty(),
                    &d,
                    wanted,
                    |src, dst, batch_soa, bn| {
                        let narrow = crate::title_barrier::ledger_judge::rebuild(&b, &d, src, dst);
                        if crate::title_barrier::narrow::barrier_eq(&narrow, &b) {
                            return crate::title_barrier::ledger::Verdict::Keep;
                        }
                        let Some(n) = lowering.global(&narrow) else {
                            return crate::title_barrier::ledger::Verdict::Keep;
                        };
                        if soa.verify_narrow(batch_soa, bn, &d, &n, wanted) {
                            crate::title_barrier::ledger::Verdict::Narrow(narrow)
                        } else {
                            crate::title_barrier::ledger::Verdict::Keep
                        }
                    },
                    crate::title_barrier::ledger::Verdict::Drop,
                    crate::title_barrier::ledger::Verdict::Keep,
                )
                .unwrap();
            let v_rust = judge_rust(&rust_epochs, &b, &d, wanted, true, &mut lowering, |e, dep| {
                e.global(dep) & !e.state
            });
            assert_eq!(format!("{v_blood:?}"), format!("{v_rust:?}"), "judge mismatch at step {step}");

            soa.flush_single_dedup(&d);
            let mut changed = false;
            for e in &mut rust_epochs {
                let add = e.global(&d);
                changed |= add & !e.state != 0;
                e.state |= add;
            }
            if changed {
                let mut seen = [[0u64; 4]; AS_WRITER as usize + 1];
                let mut len = [0u8; AS_WRITER as usize + 1];
                rust_epochs.retain(|e| {
                    let p = e.producer as usize;
                    if p >= len.len() {
                        return true;
                    }
                    let n = len[p] as usize;
                    if seen[p][..n].contains(&e.state) {
                        return false;
                    }
                    if n < 4 {
                        seen[p][n] = e.state;
                        len[p] += 1;
                    }
                    true
                });
            }
            assert_eq!(soa.state(), rust_epochs.iter().map(|e| (e.producer, e.state)).collect::<Vec<_>>());
        }
    }
}
