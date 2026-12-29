//! Pure-Rust fallback `judge` and barrier reconstruction helpers for [`super::ledger`].

use ash::vk::{ImageLayout, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use super::columns::*;
use super::later::Lowering;
use super::narrow::{barrier_eq, compatible_access};
use crate::command::Barrier;

#[derive(Clone, Copy, Debug)]
pub(super) struct Epoch {
    pub(super) producer: u8,
    pub(super) state: u64,
}

impl Epoch {
    pub(super) const fn col(self) -> u16 {
        match self.producer {
            VIRTUAL.. => 0,
            AS_WRITER => OTHER,
            p => 1 << p,
        }
    }

    const fn hits(self, d: &Dep) -> (bool, bool) {
        let exec = d.src_exec as u64 & (self.col() as u64 | self.state) != 0;
        let direct = self.producer < VIRTUAL && d.writes & (1 << self.producer) != 0;
        (exec, direct || d.src_exec as u64 & (self.state >> AVAIL) != 0)
    }

    pub(super) const fn global(self, d: &Dep) -> u64 {
        let (exec, avail) = self.hits(d);
        let mut out = 0;
        if exec {
            out |= d.dst_exec as u64;
        }
        if avail {
            out |= (d.dst_exec as u64) << AVAIL | d.vis;
        }
        out
    }
}

/// What becomes of a title barrier.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Verdict {
    /// As the title gave it.
    Keep,
    /// It adds nothing.
    Drop,
    /// Only this much of it adds anything.
    Narrow(Barrier),
}

/// Work that has reached the column `i` and is available there.
pub(super) const fn reached(i: u32) -> u64 {
    1 << i | 1 << (i + AVAIL)
}

/// What a list starts with: work of every producer that nothing orders, and unknown work at every stage.
pub(super) const START: [Epoch; VIRTUAL as usize + COLS] = {
    let mut out = [Epoch { producer: 0, state: 0 }; VIRTUAL as usize + COLS];
    let mut i = 0;
    while i < out.len() {
        out[i].producer = i as u8;
        if i >= VIRTUAL as usize {
            out[i].state = reached(i as u32 - VIRTUAL as u32);
        }
        i += 1;
    }
    out
};

pub(super) fn judge_rust(
    epochs: &[Epoch],
    b: &Barrier,
    d: &Dep,
    wanted: u64,
    lean: bool,
    lowering: &mut Lowering,
    missing: impl Fn(Epoch, &Dep) -> u64,
) -> Verdict {
    let mut open: SmallVec<[(Epoch, u64); 64]> = SmallVec::new();
    let (mut src, mut need) = (0u16, 0u64);
    for &e in epochs {
        let miss = missing(e, d) & wanted;
        if miss == 0 {
            continue;
        }
        need |= miss;
        let direct = if miss & !EXEC_MASK != 0 {
            e.producer <= AS_WRITER && d.writes & (1 << e.producer) != 0
        } else {
            d.src & e.col() != 0
        };
        if direct {
            src |= e.col() & d.src;
        }
        open.push((e, miss));
    }
    if open.is_empty() {
        return Verdict::Drop;
    }
    for &(e, miss) in &open {
        let ok = |n: u16| {
            let part = Dep {
                src_exec: earlier(n),
                writes: d.writes & (n | u16::from(n & OTHER != 0) << AS_WRITER),
                ..*d
            };
            miss & !e.global(&part) == 0
        };
        if ok(src) {
            continue;
        }
        let class = [CS, XFER, PIPE | PRE, OTHER]
            .into_iter()
            .filter(|c| src & c != 0)
            .fold(0, |a, c| a | c);
        let fits = |c: &u16| d.src & c != 0 && ok(src | c);
        let all = (0..COLS as u32).map(|i| 1u16 << i);
        let pick = if lean {
            all.clone()
                .filter(|c| c & class != 0)
                .find(fits)
                .or_else(|| all.filter(|c| c & class == 0).find(fits))
        } else {
            all.filter(fits).min_by_key(|c| c & class == 0)
        };
        match pick {
            Some(c) => src |= c,
            None => return Verdict::Keep,
        }
    }
    let (need_exec, mut dst) = (((need & EXEC_MASK) | (need & AVAIL_MASK) >> AVAIL) as u16, 0u16);
    for (i, &(c, _)) in PAIRS.iter().enumerate() {
        if need & 1 << (i as u32 + VIS) != 0 {
            dst |= c & d.dst;
        }
    }
    dst |= need_exec & d.dst;
    for i in 0..COLS {
        let c = 1u16 << i;
        if need_exec & c != 0 && later(dst) & c == 0 {
            dst |= (0..COLS)
                .map(|k| 1u16 << k)
                .find(|k| d.dst & k != 0 && later(*k) & c != 0)
                .unwrap_or(0);
        }
    }
    if src == d.src && dst == d.dst {
        return Verdict::Keep;
    }
    let narrow = rebuild(b, d, src, dst);
    if barrier_eq(&narrow, b) {
        return Verdict::Keep;
    }
    let Some(n) = lowering.global(&narrow) else { return Verdict::Keep };
    if open.iter().all(|&(e, miss)| miss & !e.global(&n) == 0) {
        Verdict::Narrow(narrow)
    } else {
        Verdict::Keep
    }
}

pub(super) fn is_attachment(layout: ImageLayout) -> bool {
    matches!(
        layout,
        ImageLayout::COLOR_ATTACHMENT_OPTIMAL | ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    )
}

fn cut(from: S, had: u16, keep: u16, has_as_access: bool) -> S {
    if keep == had {
        return from;
    }
    if keep & OTHER != 0 {
        if crate::command::barrier_narrow_v3::enabled()
            && crate::command::barrier_narrow_v3::all_commands_cut_enabled()
            && !has_as_access
            && from.contains(S::ALL_COMMANDS)
        {
            let out = cut_columns(from, keep);
            if !out.is_empty() && !out.contains(S::ALL_COMMANDS) {
                crate::command::barrier_narrow_v3::note_all_commands_cut();
                return out;
            }
        }
        return from;
    }
    cut_columns(from, keep)
}

fn cut_columns(from: S, keep: u16) -> S {
    let meta = from.intersects(S::ALL_COMMANDS | S::ALL_GRAPHICS);
    let mut out = S::empty();
    for (i, &c) in COL_STAGES.iter().enumerate() {
        out |= match 1u16 << i {
            col if keep & col == 0 => S::empty(),
            VS | PRE if meta || from.contains(S::PRE_RASTERIZATION_SHADERS) => {
                S::PRE_RASTERIZATION_SHADERS
            }
            XFER if from.intersects(S::ALL_COMMANDS | S::ALL_TRANSFER) => S::ALL_TRANSFER,
            _ => c,
        };
    }
    out
}

pub(super) fn rebuild(b: &Barrier, d: &Dep, src: u16, dst: u16) -> Barrier {
    let (src_stage, dst_stage, src_access, dst_access) = match *b {
        Barrier::Memory { src_access, dst_access } => {
            (S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access)
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            (src_stage, dst_stage, src_access, dst_access)
        }
        Barrier::Image { .. } => return *b,
    };
    let as_bits = ash::vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
        | ash::vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    let has_as_access = (src_access | dst_access).intersects(as_bits);
    let (src_stage, dst_stage) = (
        cut(src_stage, d.src, src, has_as_access),
        cut(dst_stage, d.dst, dst, has_as_access),
    );
    Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access: compatible_access(src_stage, src_access),
        dst_access: compatible_access(dst_stage, dst_access),
    }
}
