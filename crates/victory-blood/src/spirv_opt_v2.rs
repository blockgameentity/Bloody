//! Safe wrappers for `blood/kernels/spirv_opt_v2.blood`:
//! - `reg_opt_dom`: flat CSR Cooper-Harvey-Kennedy dominators + RPO + Euler-tour `[tin, tout)`.
//! - `reg_opt_forward`: sparse per-variable, demand-driven must-available store/load forwarding.
//! - `reg_opt_dead_stores`: 256-variable chunked backward CFG liveness dead-store elimination.

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_reg_opt_dom(
        succ_off: *const u32,
        succ_off_len: usize,
        succ_dst: *const u32,
        succ_dst_len: usize,
        pred_off: *const u32,
        pred_off_len: usize,
        pred_dst: *const u32,
        pred_dst_len: usize,
        child_off: *mut u32,
        child_off_len: usize,
        child_dst: *mut u32,
        child_dst_len: usize,
        cursor: *mut u32,
        cursor_len: usize,
        stack_u: *mut u32,
        stack_u_len: usize,
        stack_i: *mut u32,
        stack_i_len: usize,
        rpo: *mut u32,
        rpo_len: usize,
        rpo_pos: *mut u32,
        rpo_pos_len: usize,
        idom: *mut u32,
        idom_len: usize,
        tin: *mut u32,
        tin_len: usize,
        tout: *mut u32,
        tout_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_reg_opt_forward(
        pred_off: *const u32,
        pred_off_len: usize,
        pred_dst: *const u32,
        pred_dst_len: usize,
        succ_off: *const u32,
        succ_off_len: usize,
        succ_dst: *const u32,
        succ_dst_len: usize,
        rpo: *const u32,
        rpo_len: usize,
        rpo_len_in: u32,
        rpo_pos: *const u32,
        rpo_pos_len: usize,
        tin: *const u32,
        tin_len: usize,
        tout: *const u32,
        tout_len: usize,
        def_blk: *const u32,
        def_blk_len: usize,
        var_blk_off: *const u32,
        var_blk_off_len: usize,
        evt_blk: *const u32,
        evt_blk_len: usize,
        evt_kill: *const u8,
        evt_kill_len: usize,
        evt_gen: *const u32,
        evt_gen_len: usize,
        var_q_off: *const u32,
        var_q_off_len: usize,
        q_blk: *const u32,
        q_blk_len: usize,
        q_out: *mut u32,
        q_out_len: usize,
        blk_tag: *mut u32,
        blk_tag_len: usize,
        blk_gen_val: *mut u32,
        blk_gen_val_len: usize,
        state_out: *mut u32,
        state_out_len: usize,
        out_tag: *mut u32,
        out_tag_len: usize,
        vis_tag: *mut u32,
        vis_tag_len: usize,
        in_q: *mut u32,
        in_q_len: usize,
        work: *mut u32,
        work_len: usize,
        queue: *mut u32,
        queue_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_reg_opt_dead_stores(
        succ_off: *const u32,
        succ_off_len: usize,
        succ_dst: *const u32,
        succ_dst_len: usize,
        blk_evt_off: *const u32,
        blk_evt_off_len: usize,
        evt_kind_var: *const u32,
        evt_kind_var_len: usize,
        evt_inst: *const u32,
        evt_inst_len: usize,
        nv: u32,
        gen_b: *mut u64,
        gen_b_len: usize,
        kill_b: *mut u64,
        kill_b_len: usize,
        live_b: *mut u64,
        live_b_len: usize,
        live_tmp: *mut u64,
        live_tmp_len: usize,
        out_dead: *mut u32,
        out_dead_len: usize,
    ) -> u32;
}

/// Reusable scratch buffers for [`reg_opt_dom`], [`reg_opt_forward`], and [`reg_opt_dead_stores`].
#[derive(Default)]
pub struct RegOptScratch {
    pub child_off: Vec<u32>,
    pub child_dst: Vec<u32>,
    pub cursor: Vec<u32>,
    pub stack_u: Vec<u32>,
    pub stack_i: Vec<u32>,
    pub blk_tag: Vec<u32>,
    pub blk_gen_val: Vec<u32>,
    pub state_out: Vec<u32>,
    pub out_tag: Vec<u32>,
    pub vis_tag: Vec<u32>,
    pub in_q: Vec<u32>,
    pub work: Vec<u32>,
    pub queue: Vec<u32>,
    pub gen_b: Vec<u64>,
    pub kill_b: Vec<u64>,
    pub live_b: Vec<u64>,
}

impl RegOptScratch {
    pub fn ensure_dom(&mut self, n: usize) {
        if self.child_off.len() < n + 1 { self.child_off.resize(n + 1, 0); }
        if self.child_dst.len() < n { self.child_dst.resize(n, 0); }
        if self.cursor.len() < n { self.cursor.resize(n, 0); }
        if self.stack_u.len() < n { self.stack_u.resize(n, 0); }
        if self.stack_i.len() < n { self.stack_i.resize(n, 0); }
    }

    pub fn ensure_forward(&mut self, n: usize) {
        if self.blk_tag.len() < n { self.blk_tag.resize(n, 0); }
        if self.blk_gen_val.len() < n { self.blk_gen_val.resize(n, 0); }
        if self.state_out.len() < n { self.state_out.resize(n, 0); }
        if self.out_tag.len() < n { self.out_tag.resize(n, 0); }
        if self.vis_tag.len() < n { self.vis_tag.resize(n, 0); }
        if self.in_q.len() < n { self.in_q.resize(n, 0); }
        if self.work.len() < n { self.work.resize(n, 0); }
        if self.queue.len() < n { self.queue.resize(n, 0); }
    }

    pub fn ensure_dead_stores(&mut self, n: usize, wlen: usize) {
        let need = n * wlen;
        if self.gen_b.len() < need { self.gen_b.resize(need, 0); }
        if self.kill_b.len() < need { self.kill_b.resize(need, 0); }
        if self.live_b.len() < need { self.live_b.resize(need, 0); }
        if self.in_q.len() < wlen * 2 { self.in_q.resize(wlen * 2, 0); }
    }
}

/// Computes `rpo[0..ord_len]`, `rpo_pos`, `idom`, `tin`, `tout` over flat CSR `succ`/`pred`.
/// Returns `Some(ord_len)` on success.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn reg_opt_dom(
    succ_off: &[u32],
    succ_dst: &[u32],
    pred_off: &[u32],
    pred_dst: &[u32],
    scratch: &mut RegOptScratch,
    rpo: &mut [u32],
    rpo_pos: &mut [u32],
    idom: &mut [u32],
    tin: &mut [u32],
    tout: &mut [u32],
) -> Option<usize> {
    let n = rpo_pos.len();
    scratch.ensure_dom(n);
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    let rc = unsafe {
        victory_blood_reg_opt_dom(
            succ_off.as_ptr(), succ_off.len(),
            succ_dst.as_ptr(), succ_dst.len(),
            pred_off.as_ptr(), pred_off.len(),
            pred_dst.as_ptr(), pred_dst.len(),
            scratch.child_off.as_mut_ptr(), scratch.child_off.len(),
            scratch.child_dst.as_mut_ptr(), scratch.child_dst.len(),
            scratch.cursor.as_mut_ptr(), scratch.cursor.len(),
            scratch.stack_u.as_mut_ptr(), scratch.stack_u.len(),
            scratch.stack_i.as_mut_ptr(), scratch.stack_i.len(),
            rpo.as_mut_ptr(), rpo.len(),
            rpo_pos.as_mut_ptr(), rpo_pos.len(),
            idom.as_mut_ptr(), idom.len(),
            tin.as_mut_ptr(), tin.len(),
            tout.as_mut_ptr(), tout.len(),
        )
    };
    (rc > 0).then_some(rc as usize)
}

/// Sparse per-variable, demand-driven must-available forwarding.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn reg_opt_forward(
    pred_off: &[u32],
    pred_dst: &[u32],
    succ_off: &[u32],
    succ_dst: &[u32],
    rpo: &[u32],
    rpo_len: usize,
    rpo_pos: &[u32],
    tin: &[u32],
    tout: &[u32],
    def_blk: &[u32],
    var_blk_off: &[u32],
    evt_blk: &[u32],
    evt_kill: &[u8],
    evt_gen: &[u32],
    var_q_off: &[u32],
    q_blk: &[u32],
    q_out: &mut [u32],
    scratch: &mut RegOptScratch,
) -> bool {
    scratch.ensure_forward(rpo_pos.len());
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    unsafe {
        victory_blood_reg_opt_forward(
            pred_off.as_ptr(), pred_off.len(),
            pred_dst.as_ptr(), pred_dst.len(),
            succ_off.as_ptr(), succ_off.len(),
            succ_dst.as_ptr(), succ_dst.len(),
            rpo.as_ptr(), rpo.len(),
            rpo_len as u32,
            rpo_pos.as_ptr(), rpo_pos.len(),
            tin.as_ptr(), tin.len(),
            tout.as_ptr(), tout.len(),
            def_blk.as_ptr(), def_blk.len(),
            var_blk_off.as_ptr(), var_blk_off.len(),
            evt_blk.as_ptr(), evt_blk.len(),
            evt_kill.as_ptr(), evt_kill.len(),
            evt_gen.as_ptr(), evt_gen.len(),
            var_q_off.as_ptr(), var_q_off.len(),
            q_blk.as_ptr(), q_blk.len(),
            q_out.as_mut_ptr(), q_out.len(),
            scratch.blk_tag.as_mut_ptr(), scratch.blk_tag.len(),
            scratch.blk_gen_val.as_mut_ptr(), scratch.blk_gen_val.len(),
            scratch.state_out.as_mut_ptr(), scratch.state_out.len(),
            scratch.out_tag.as_mut_ptr(), scratch.out_tag.len(),
            scratch.vis_tag.as_mut_ptr(), scratch.vis_tag.len(),
            scratch.in_q.as_mut_ptr(), scratch.in_q.len(),
            scratch.work.as_mut_ptr(), scratch.work.len(),
            scratch.queue.as_mut_ptr(), scratch.queue.len(),
        ) == 1
    }
}

/// Single-pass backward CFG liveness dead-store elimination.
/// Returns `Some(dead_count)` written into `out_dead`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn reg_opt_dead_stores(
    succ_off: &[u32],
    succ_dst: &[u32],
    blk_evt_off: &[u32],
    evt_kind_var: &[u32],
    evt_inst: &[u32],
    nv: u32,
    scratch: &mut RegOptScratch,
    out_dead: &mut [u32],
) -> Option<usize> {
    let n = blk_evt_off.len().saturating_sub(1);
    let wlen = (nv as usize).div_ceil(64);
    scratch.ensure_dead_stores(n, wlen);
    // Reuse `scratch.queue`? Keep dedicated `live_tmp` as `&mut [u64]` backed by `gen_b` slice tail.
    let need = n * wlen;
    if scratch.gen_b.len() < need + wlen {
        scratch.gen_b.resize(need + wlen, 0);
    }
    let (gen_b, live_tmp) = scratch.gen_b.split_at_mut(need);
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    let rc = unsafe {
        victory_blood_reg_opt_dead_stores(
            succ_off.as_ptr(), succ_off.len(),
            succ_dst.as_ptr(), succ_dst.len(),
            blk_evt_off.as_ptr(), blk_evt_off.len(),
            evt_kind_var.as_ptr(), evt_kind_var.len(),
            evt_inst.as_ptr(), evt_inst.len(),
            nv,
            gen_b.as_mut_ptr(), gen_b.len(),
            scratch.kill_b.as_mut_ptr(), scratch.kill_b.len(),
            scratch.live_b.as_mut_ptr(), scratch.live_b.len(),
            live_tmp.as_mut_ptr(), live_tmp.len(),
            out_dead.as_mut_ptr(), out_dead.len(),
        )
    };
    (rc != u32::MAX).then_some(rc as usize)
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    super::root_scan::supported()
}
