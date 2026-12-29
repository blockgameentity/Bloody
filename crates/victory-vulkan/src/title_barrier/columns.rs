//! Stage and access masks as small bit sets for the [`super::ledger`]: twelve stage columns, the
//! (stage, access) pairs that mean something, and one dependency on them.

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::command::Barrier;
use crate::frame_graph::stages::{expand_access, expand_stages};

// Stage columns. The first eight are the graphics pipeline in order (`stages::ORDER`).
pub(super) const IND: u16 = 1 << 0;
pub(super) const COLOR: u16 = 1 << 7;
pub(super) const CS: u16 = 1 << 8;
pub(super) const PRE: u16 = 1 << 9;
pub(super) const VS: u16 = 1 << 3;
pub(super) const EARLY: u16 = 1 << 4;
pub(super) const FS: u16 = 1 << 5;
pub(super) const LATE: u16 = 1 << 6;
pub(super) const XFER: u16 = 1 << 10;
pub(super) const OTHER: u16 = 1 << 11;
pub(super) const COLS: usize = 12;
pub(super) const ALL_COLS: u16 = (1 << COLS) - 1;
pub(super) const PIPE: u16 = 0xff;
pub(super) const ATTACHMENTS: u16 = COLOR | EARLY | LATE;
/// The producer whose writes are acceleration structures; every other producer is its column.
pub(super) const AS_WRITER: u8 = 12;
/// From here on no producers: `VIRTUAL + c` is work of which only is known that it reached column `c`.
pub(super) const VIRTUAL: u8 = 13;

pub(super) const COL_STAGES: [S; COLS] = [
    S::DRAW_INDIRECT,
    S::INDEX_INPUT,
    S::VERTEX_ATTRIBUTE_INPUT,
    S::VERTEX_SHADER,
    S::EARLY_FRAGMENT_TESTS,
    S::FRAGMENT_SHADER,
    S::LATE_FRAGMENT_TESTS,
    S::COLOR_ATTACHMENT_OUTPUT,
    S::COMPUTE_SHADER,
    S::from_raw(
        S::TESSELLATION_CONTROL_SHADER.as_raw()
            | S::TESSELLATION_EVALUATION_SHADER.as_raw()
            | S::GEOMETRY_SHADER.as_raw()
            | S::TASK_SHADER_EXT.as_raw()
            | S::MESH_SHADER_EXT.as_raw(),
    ),
    S::from_raw(S::COPY.as_raw() | S::RESOLVE.as_raw() | S::BLIT.as_raw() | S::CLEAR.as_raw()),
    S::from_raw(
        S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
            | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()
            | S::RAY_TRACING_SHADER_KHR.as_raw()
            | S::CONDITIONAL_RENDERING_EXT.as_raw()
            | S::TRANSFORM_FEEDBACK_EXT.as_raw()
            | S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw(),
    ),
];

/// Whether `ALL_GRAPHICS` (which expands to include `CONDITIONAL_RENDERING_EXT`,
/// `TRANSFORM_FEEDBACK_EXT`, and `FRAGMENT_SHADING_RATE_ATTACHMENT_KHR`) is treated as exact
/// instead of polluting `OTHER` and blocking `later`/`ledger` (default ON;
/// `VICTORY_BARRIER_EXACT_GFX=0|off|false` opts out).
#[inline]
pub(super) fn exact_gfx_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => super::narrow::init_flag(&ON, "VICTORY_BARRIER_EXACT_GFX"),
    }
}

/// Graphics extension stages included in `ALL_GRAPHICS` that are never active in
/// conditional-free streams (transform feedback and fragment shading rate are unused).
pub(super) const GFX_EXT_BITS: S = S::from_raw(
    S::CONDITIONAL_RENDERING_EXT.as_raw()
        | S::TRANSFORM_FEEDBACK_EXT.as_raw()
        | S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw(),
);

/// Ray-tracing / acceleration-structure stages that remain part of `OTHER`.
const RT_AS_BITS: S = S::from_raw(
    S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
        | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()
        | S::RAY_TRACING_SHADER_KHR.as_raw(),
);

/// The columns `stages` names whole, and the ones it names a part of.
pub(super) fn columns(stages: S) -> Option<(u16, u16)> {
    columns_for_dep(stages, false)
}

/// [`columns`] for dependency lowering: when `exact_gfx` is on and `stages` contains either
/// all or none of [`GFX_EXT_BITS`] (e.g. `ALL_GRAPHICS`), those bits do not mark `OTHER` as
/// partially touched. Bare `CONDITIONAL_RENDERING_EXT` and partial RT/AS masks stay inexact.
fn columns_for_dep(stages: S, exact_gfx: bool) -> Option<(u16, u16)> {
    let e = expand_stages(stages)?;
    let mask_gfx_ext = exact_gfx
        && (!e.intersects(GFX_EXT_BITS) || e.contains(GFX_EXT_BITS))
        && (!e.intersects(RT_AS_BITS) || e.contains(RT_AS_BITS));
    let touched_e = if mask_gfx_ext { e & !GFX_EXT_BITS } else { e };
    let (mut full, mut touched) = (0, 0);
    for (i, &c) in COL_STAGES.iter().enumerate() {
        full |= u16::from(e.contains(c)) << i;
        touched |= u16::from(touched_e.intersects(c)) << i;
    }
    Some((full, touched))
}

/// `stages::logically_earlier` on columns.
pub(super) const fn earlier(c: u16) -> u16 {
    let pipe = c & PIPE;
    let mut out = c;
    if pipe != 0 {
        out |= (1u16 << (16 - pipe.leading_zeros())) - 1;
    }
    if c & CS != 0 {
        out |= IND;
    }
    out
}

/// `stages::logically_later` on columns.
pub(super) const fn later(c: u16) -> u16 {
    let pipe = c & PIPE;
    let mut out = c;
    if pipe != 0 {
        out |= PIPE & !((1u16 << pipe.trailing_zeros()) - 1);
    }
    if c & IND != 0 {
        out |= CS;
    }
    out
}

// A state word: `exec` in bits 0..12, `avail` in 12..24, the legal (stage, access) pairs above.
pub(super) const AVAIL: u32 = COLS as u32;
pub(super) const VIS: u32 = 2 * COLS as u32;
pub(super) const EXEC_MASK: u64 = ALL_COLS as u64;
pub(super) const AVAIL_MASK: u64 = (ALL_COLS as u64) << AVAIL;

/// The (stage, access) pairs that mean something, one bit each (39 of them).
pub(super) const PAIRS: [(u16, A); 39] = [
    (VS, A::UNIFORM_READ),
    (VS, A::SHADER_SAMPLED_READ),
    (VS, A::SHADER_STORAGE_READ),
    (VS, A::SHADER_STORAGE_WRITE),
    (PRE, A::UNIFORM_READ),
    (PRE, A::SHADER_SAMPLED_READ),
    (PRE, A::SHADER_STORAGE_READ),
    (PRE, A::SHADER_STORAGE_WRITE),
    (FS, A::UNIFORM_READ),
    (FS, A::SHADER_SAMPLED_READ),
    (FS, A::SHADER_STORAGE_READ),
    (FS, A::SHADER_STORAGE_WRITE),
    (CS, A::UNIFORM_READ),
    (CS, A::SHADER_SAMPLED_READ),
    (CS, A::SHADER_STORAGE_READ),
    (CS, A::SHADER_STORAGE_WRITE),
    (IND, A::INDIRECT_COMMAND_READ),
    (1 << 1, A::INDEX_READ),
    (1 << 2, A::VERTEX_ATTRIBUTE_READ),
    (EARLY, A::DEPTH_STENCIL_ATTACHMENT_READ),
    (EARLY, A::DEPTH_STENCIL_ATTACHMENT_WRITE),
    (LATE, A::DEPTH_STENCIL_ATTACHMENT_READ),
    (LATE, A::DEPTH_STENCIL_ATTACHMENT_WRITE),
    (COLOR, A::COLOR_ATTACHMENT_READ),
    (COLOR, A::COLOR_ATTACHMENT_WRITE),
    (XFER, A::TRANSFER_READ),
    (XFER, A::TRANSFER_WRITE),
    (FS, A::INPUT_ATTACHMENT_READ),
    (VS, A::ACCELERATION_STRUCTURE_READ_KHR),
    (FS, A::ACCELERATION_STRUCTURE_READ_KHR),
    (CS, A::ACCELERATION_STRUCTURE_READ_KHR),
    (OTHER, A::UNIFORM_READ),
    (OTHER, A::SHADER_SAMPLED_READ),
    (OTHER, A::SHADER_STORAGE_READ),
    (OTHER, A::SHADER_STORAGE_WRITE),
    (OTHER, A::ACCELERATION_STRUCTURE_READ_KHR),
    (OTHER, A::ACCELERATION_STRUCTURE_WRITE_KHR),
    (OTHER, A::CONDITIONAL_RENDERING_READ_EXT),
    (OTHER, A::INDIRECT_COMMAND_READ),
];

/// The pairs of `cols` with `access` (expanded), as state bits.
pub(super) fn pairs(cols: u16, access: A) -> u64 {
    let mut out = 0;
    for (i, &(c, a)) in PAIRS.iter().enumerate() {
        if cols & c != 0 && access.contains(a) {
            out |= 1 << i;
        }
    }
    out << VIS
}

/// One dependency on columns.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Dep {
    pub src: u16,
    pub dst: u16,
    pub src_exec: u16,
    pub dst_exec: u16,
    /// Producers whose own writes it makes available.
    pub writes: u16,
    pub vis: u64,
    /// Every stage named is a whole column (else the ledger knows only a lower bound of it).
    pub exact: bool,
    /// What it might reach beyond the above.
    pub fuzzy: u16,
}

pub(super) fn lower(src: S, dst: S, src_access: A, dst_access: A) -> Option<Dep> {
    lower_with(src, dst, src_access, dst_access, exact_gfx_enabled())
}

pub(super) fn lower_with(src: S, dst: S, src_access: A, dst_access: A, exact_gfx: bool) -> Option<Dep> {
    let ((s, st), (d, dt)) = (columns_for_dep(src, exact_gfx)?, columns_for_dep(dst, exact_gfx)?);
    let (sa, da) = (expand_access(src_access)?, expand_access(dst_access)?);
    let mut writes = 0;
    if sa.contains(A::SHADER_STORAGE_WRITE) {
        writes |= s & (VS | PRE | FS | CS | OTHER);
    }
    if sa.contains(A::COLOR_ATTACHMENT_WRITE) {
        writes |= s & COLOR;
    }
    if sa.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE) {
        writes |= s & (EARLY | LATE);
    }
    if sa.contains(A::TRANSFER_WRITE) {
        writes |= s & XFER;
    }
    if sa.contains(A::ACCELERATION_STRUCTURE_WRITE_KHR) && s & OTHER != 0 {
        writes |= 1 << AS_WRITER;
    }
    let exact = s == st && d == dt;
    Some(Dep {
        src: s,
        dst: d,
        src_exec: earlier(s),
        dst_exec: later(d),
        writes,
        vis: pairs(d, da),
        exact,
        // Part of a source column: work it does not know of reaches the whole destination. Part of a
        // destination column (`ALL_GRAPHICS` names conditional rendering): only that one is unsure.
        fuzzy: later(if s == st { dt & !d } else { dt }),
    })
}

pub(super) fn lower_global(b: &Barrier) -> Option<Dep> {
    lower_global_with(b, exact_gfx_enabled())
}

pub(super) fn lower_global_with(b: &Barrier, exact_gfx: bool) -> Option<Dep> {
    match *b {
        Barrier::Memory { src_access, dst_access } => lower_with(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access, exact_gfx),
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            lower_with(src_stage, dst_stage, src_access, dst_access, exact_gfx)
        }
        Barrier::Image { .. } => None,
    }
}

/// Blood `barrier_v2` branchless batch lowering (`4.22x-5.94x` vs Rust `lower_with`,
/// `2.13x-3.34x` vs matched branchless Rust on pinned core 0).
/// Returns `true` when `out[..barriers.len()]` was filled by Blood.
pub(super) fn lower_global_batch_blood(
    barriers: &[Barrier],
    exact_gfx: bool,
    out: &mut [Option<Dep>],
) -> bool {
    let n = barriers.len();
    if n < 8 || out.len() < n || !super::later::barrier_v2_enabled() {
        return false;
    }
    let mut ss = smallvec::SmallVec::<[u64; 32]>::with_capacity(n);
    let mut ds = smallvec::SmallVec::<[u64; 32]>::with_capacity(n);
    let mut sa = smallvec::SmallVec::<[u64; 32]>::with_capacity(n);
    let mut da = smallvec::SmallVec::<[u64; 32]>::with_capacity(n);
    for b in barriers {
        match *b {
            Barrier::Memory { src_access, dst_access } => {
                ss.push(S::ALL_COMMANDS.as_raw());
                ds.push(S::ALL_COMMANDS.as_raw());
                sa.push(src_access.as_raw());
                da.push(dst_access.as_raw());
            }
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                ss.push(src_stage.as_raw());
                ds.push(dst_stage.as_raw());
                sa.push(src_access.as_raw());
                da.push(dst_access.as_raw());
            }
            Barrier::Image { .. } => {
                // Sentinel unmodelled bit yields `DEP_NONE` (`None`) cleanly.
                ss.push(1u64 << 63);
                ds.push(0);
                sa.push(0);
                da.push(0);
            }
        }
    }
    let mut op = smallvec::SmallVec::<[u64; 32]>::from_elem(0, n);
    let mut ov = smallvec::SmallVec::<[u64; 32]>::from_elem(0, n);
    let mut om = smallvec::SmallVec::<[u64; 32]>::from_elem(0, n);
    if !victory_blood::barrier_v2::lower_batch(&ss, &ds, &sa, &da, exact_gfx, &mut op, &mut ov, &mut om) {
        return false;
    }
    for i in 0..n {
        let p = op[i];
        if p == victory_blood::barrier_v2::DEP_NONE {
            out[i] = None;
        } else {
            let m = om[i];
            out[i] = Some(Dep {
                src: (m & 0xffff) as u16,
                dst: ((m >> 16) & 0xffff) as u16,
                src_exec: (p & 0xffff) as u16,
                dst_exec: ((p >> 16) & 0xffff) as u16,
                writes: ((p >> 32) & 0xffff) as u16,
                vis: ov[i],
                exact: ((p >> 48) & 1) != 0,
                fuzzy: ((m >> 32) & 0xffff) as u16,
            });
        }
    }
    true
}


/// The pairs of each column, as state bits.
pub(super) const PAIRS_OF: [u64; COLS] = {
    let mut out = [0; COLS];
    let mut i = 0;
    while i < PAIRS.len() {
        out[PAIRS[i].0.trailing_zeros() as usize] |= 1 << (i as u32 + VIS);
        i += 1;
    }
    out
};

/// Every state bit that says something about the stages `cols`.
pub(super) fn bits_of(cols: u16) -> u64 {
    let mut out = u64::from(cols) | u64::from(cols) << AVAIL;
    for (c, pairs) in PAIRS_OF.iter().enumerate() {
        if cols & 1 << c != 0 {
            out |= pairs;
        }
    }
    out
}

/// The stages of the columns `cols`.
pub(crate) fn stages_of(cols: u16) -> S {
    COL_STAGES.iter().enumerate().filter(|(c, _)| cols & 1 << c != 0).fold(S::empty(), |s, (_, &c)| s | c)
}
