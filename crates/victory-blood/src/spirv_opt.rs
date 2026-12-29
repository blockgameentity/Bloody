//! Safe wrappers for `blood/kernels/spirv_opt.blood`:
//! - `cfg_dom_intervals`: flat CSR Cooper-Harvey-Kennedy dominator tree + Euler-tour intervals.
//! - `live_gate_init`: zero-allocation backward liveness for `hoist_gate::Gate::new`.
//! - `live_gate_admit`: zero-allocation delta + cap check + commit for `hoist_gate::Gate::admit`.

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_cfg_dom_intervals(
        reach: *const u8,
        reach_len: usize,
        pred_off: *const u32,
        pred_off_len: usize,
        pred_dst: *const u32,
        pred_dst_len: usize,
        succ_off: *mut u32,
        succ_off_len: usize,
        succ_dst: *mut u32,
        succ_dst_len: usize,
        cursor: *mut u32,
        cursor_len: usize,
        order: *mut u32,
        order_len: usize,
        rpo: *mut u32,
        rpo_len: usize,
        stack_u: *mut u32,
        stack_u_len: usize,
        stack_i: *mut u32,
        stack_i_len: usize,
        idom: *mut u32,
        idom_len: usize,
        span_start: *mut u32,
        span_start_len: usize,
        span_end: *mut u32,
        span_end_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_live_gate_init(
        pred_off: *const u32,
        pred_off_len: usize,
        pred_dst: *const u32,
        pred_dst_len: usize,
        val_def: *const u32,
        val_def_len: usize,
        val_w: *const u32,
        val_w_len: usize,
        use_off: *const u32,
        use_off_len: usize,
        use_blk: *const u32,
        use_blk_len: usize,
        seen_top: *mut u32,
        seen_top_len: usize,
        seen_end: *mut u32,
        seen_end_len: usize,
        stack: *mut u32,
        stack_len: usize,
        top: *mut u32,
        top_len: usize,
        end: *mut u32,
        end_len: usize,
        pair_blk: *mut u32,
        pair_blk_len: usize,
        pair_val: *mut u32,
        pair_val_len: usize,
    ) -> u64;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_live_gate_admit(
        pred_off: *const u32,
        pred_off_len: usize,
        pred_dst: *const u32,
        pred_dst_len: usize,
        ops: *const u32,
        ops_len: usize,
        use_blk: *const u32,
        use_blk_len: usize,
        top: *mut u32,
        top_len: usize,
        end: *mut u32,
        end_len: usize,
        peak: *mut u32,
        peak_len: usize,
        delta_top: *mut i64,
        delta_top_len: usize,
        delta_end: *mut i64,
        delta_end_len: usize,
        dgen_top: *mut u32,
        dgen_top_len: usize,
        dgen_end: *mut u32,
        dgen_end_len: usize,
        seen_top: *mut u32,
        seen_top_len: usize,
        seen_end: *mut u32,
        seen_end_len: usize,
        touched_top: *mut u32,
        touched_top_len: usize,
        touched_end: *mut u32,
        touched_end_len: usize,
        stack: *mut u32,
        stack_len: usize,
        state: *mut u32,
        state_len: usize,
        cap: i64,
    ) -> u32;
}

/// Reusable scratch buffers for [`cfg_dom_intervals`].
#[derive(Default)]
pub struct DomScratch {
    succ_off: Vec<u32>,
    succ_dst: Vec<u32>,
    cursor: Vec<u32>,
    order: Vec<u32>,
    rpo: Vec<u32>,
    stack_u: Vec<u32>,
    stack_i: Vec<u32>,
}

impl DomScratch {
    pub fn ensure(&mut self, n: usize, e: usize) {
        if self.succ_off.len() < n + 1 { self.succ_off.resize(n + 1, 0); }
        if self.succ_dst.len() < e { self.succ_dst.resize(e, 0); }
        if self.cursor.len() < n { self.cursor.resize(n, 0); }
        if self.order.len() < n { self.order.resize(n, 0); }
        if self.rpo.len() < n { self.rpo.resize(n, 0); }
        if self.stack_u.len() < n { self.stack_u.resize(n, 0); }
        if self.stack_i.len() < n { self.stack_i.resize(n, 0); }
    }
}

/// Computes `idom` and Euler-tour `[span_start, span_end)` over a flat CSR predecessor graph.
/// Returns `true` on success.
#[inline]
pub fn cfg_dom_intervals(
    reach: &[u8],
    pred_off: &[u32],
    pred_dst: &[u32],
    scratch: &mut DomScratch,
    idom: &mut [u32],
    span_start: &mut [u32],
    span_end: &mut [u32],
) -> bool {
    let n = reach.len();
    scratch.ensure(n, pred_dst.len());
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    unsafe {
        victory_blood_cfg_dom_intervals(
            reach.as_ptr(),
            reach.len(),
            pred_off.as_ptr(),
            pred_off.len(),
            pred_dst.as_ptr(),
            pred_dst.len(),
            scratch.succ_off.as_mut_ptr(),
            scratch.succ_off.len(),
            scratch.succ_dst.as_mut_ptr(),
            scratch.succ_dst.len(),
            scratch.cursor.as_mut_ptr(),
            scratch.cursor.len(),
            scratch.order.as_mut_ptr(),
            scratch.order.len(),
            scratch.rpo.as_mut_ptr(),
            scratch.rpo.len(),
            scratch.stack_u.as_mut_ptr(),
            scratch.stack_u.len(),
            scratch.stack_i.as_mut_ptr(),
            scratch.stack_i.len(),
            idom.as_mut_ptr(),
            idom.len(),
            span_start.as_mut_ptr(),
            span_start.len(),
            span_end.as_mut_ptr(),
            span_end.len(),
        ) == 1
    }
}

/// Reusable epoch-stamped scratch buffers for [`live_gate_init`] and [`live_gate_admit`].
#[derive(Default)]
pub struct GateScratch {
    pub delta_top: Vec<i64>,
    pub delta_end: Vec<i64>,
    pub dgen_top: Vec<u32>,
    pub dgen_end: Vec<u32>,
    pub seen_top: Vec<u32>,
    pub seen_end: Vec<u32>,
    pub touched_top: Vec<u32>,
    pub touched_end: Vec<u32>,
    pub stack: Vec<u32>,
    pub state: [u32; 2],
}

impl GateScratch {
    pub fn ensure(&mut self, n: usize) {
        if self.delta_top.len() < n { self.delta_top.resize(n, 0); }
        if self.delta_end.len() < n { self.delta_end.resize(n, 0); }
        if self.dgen_top.len() < n { self.dgen_top.resize(n, 0); }
        if self.dgen_end.len() < n { self.dgen_end.resize(n, 0); }
        if self.seen_top.len() < n { self.seen_top.resize(n, 0); }
        if self.seen_end.len() < n { self.seen_end.resize(n, 0); }
        if self.touched_top.len() < n { self.touched_top.resize(n, 0); }
        if self.touched_end.len() < n { self.touched_end.resize(n, 0); }
        if self.stack.len() < n { self.stack.resize(n, 0); }
    }
}

/// Computes `top`, `end`, and flat `(blk, val_idx)` `live_end` pairs across all values.
/// Returns `Some(needed_pairs)` on valid inputs (`needed_pairs > pair_blk.len()` means caller
/// must resize `pair_blk`/`pair_val`, zero `top`/`end`, and call again).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn live_gate_init(
    pred_off: &[u32],
    pred_dst: &[u32],
    val_def: &[u32],
    val_w: &[u32],
    use_off: &[u32],
    use_blk: &[u32],
    scratch: &mut GateScratch,
    top: &mut [u32],
    end: &mut [u32],
    pair_blk: &mut [u32],
    pair_val: &mut [u32],
) -> Option<usize> {
    scratch.ensure(top.len());
    scratch.seen_top[..top.len()].fill(0);
    scratch.seen_end[..top.len()].fill(0);
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    let n = unsafe {
        victory_blood_live_gate_init(
            pred_off.as_ptr(),
            pred_off.len(),
            pred_dst.as_ptr(),
            pred_dst.len(),
            val_def.as_ptr(),
            val_def.len(),
            val_w.as_ptr(),
            val_w.len(),
            use_off.as_ptr(),
            use_off.len(),
            use_blk.as_ptr(),
            use_blk.len(),
            scratch.seen_top.as_mut_ptr(),
            scratch.seen_top.len(),
            scratch.seen_end.as_mut_ptr(),
            scratch.seen_end.len(),
            scratch.stack.as_mut_ptr(),
            scratch.stack.len(),
            top.as_mut_ptr(),
            top.len(),
            end.as_mut_ptr(),
            end.len(),
            pair_blk.as_mut_ptr(),
            pair_blk.len(),
            pair_val.as_mut_ptr(),
            pair_val.len(),
        )
    };
    // `live_gate_init` stamps `seen_top`/`seen_end` with its own local epoch counter; clear them
    // (and `dgen_top`/`dgen_end`) so subsequent `live_gate_admit` calls starting from `state = [0, 0]`
    // can never collide with stale deltas from an earlier epoch on a reused `GateScratch`.
    scratch.seen_top[..top.len()].fill(0);
    scratch.seen_end[..top.len()].fill(0);
    scratch.dgen_top[..top.len()].fill(0);
    scratch.dgen_end[..top.len()].fill(0);
    scratch.state = [0, 0];
    (n != u64::MAX).then_some(n as usize)
}

/// Evaluates and conditionally commits a batch of signed liveness deltas.
/// `ops` is stride-4 `[def, use_start, use_end, weight_i32_bits]`.
/// Returns `Some(true)` if admitted, `Some(false)` if refused, `None` on invalid input.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn live_gate_admit(
    pred_off: &[u32],
    pred_dst: &[u32],
    ops: &[u32],
    use_blk: &[u32],
    top: &mut [u32],
    end: &mut [u32],
    peak: &mut [u32],
    scratch: &mut GateScratch,
    cap: i64,
) -> Option<bool> {
    scratch.ensure(top.len());
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    let rc = unsafe {
        victory_blood_live_gate_admit(
            pred_off.as_ptr(),
            pred_off.len(),
            pred_dst.as_ptr(),
            pred_dst.len(),
            ops.as_ptr(),
            ops.len(),
            use_blk.as_ptr(),
            use_blk.len(),
            top.as_mut_ptr(),
            top.len(),
            end.as_mut_ptr(),
            end.len(),
            peak.as_mut_ptr(),
            peak.len(),
            scratch.delta_top.as_mut_ptr(),
            scratch.delta_top.len(),
            scratch.delta_end.as_mut_ptr(),
            scratch.delta_end.len(),
            scratch.dgen_top.as_mut_ptr(),
            scratch.dgen_top.len(),
            scratch.dgen_end.as_mut_ptr(),
            scratch.dgen_end.len(),
            scratch.seen_top.as_mut_ptr(),
            scratch.seen_top.len(),
            scratch.seen_end.as_mut_ptr(),
            scratch.seen_end.len(),
            scratch.touched_top.as_mut_ptr(),
            scratch.touched_top.len(),
            scratch.touched_end.as_mut_ptr(),
            scratch.touched_end.len(),
            scratch.stack.as_mut_ptr(),
            scratch.stack.len(),
            scratch.state.as_mut_ptr(),
            scratch.state.len(),
            cap,
        )
    };
    match rc {
        1 => Some(true),
        0 => Some(false),
        _ => None,
    }
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    super::root_scan::supported()
}
