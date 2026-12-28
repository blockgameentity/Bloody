//! Safe wrappers for `blood/kernels/spirv_opt_v3.blood`:
//! - `licm_live_out`: hybrid sparse + 256-var batched backward CFG liveness producing
//!   `live_out_cost[b]` and only touched `(b, v)` live-out pairs.
//! - `licm_scatter_pairs`: CSR scatter of touched `(b, v)` pairs by block.
//! - `licm_peak_scan`: epoch-stamped reverse block scan producing exact `peak[b]`.

const BIG_Q: usize = 128;
const BIG_OUT: usize = 256;

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_licm_live_out(
        succ_off: *const u32,
        succ_off_len: usize,
        succ_dst: *const u32,
        succ_dst_len: usize,
        pred_off: *const u32,
        pred_off_len: usize,
        pred_dst: *const u32,
        pred_dst_len: usize,
        var_blk_off: *const u32,
        var_blk_off_len: usize,
        evt_blk: *const u32,
        evt_blk_len: usize,
        evt_flags: *const u8,
        evt_flags_len: usize,
        var_cost: *const u32,
        var_cost_len: usize,
        kill_tag: *mut u32,
        kill_tag_len: usize,
        in_tag: *mut u32,
        in_tag_len: usize,
        out_tag: *mut u32,
        out_tag_len: usize,
        queue: *mut u32,
        queue_len: usize,
        out_q: *mut u32,
        out_q_len: usize,
        big_vars: *mut u32,
        big_vars_len: usize,
        batch_gen: *mut u64,
        batch_gen_len: usize,
        batch_kill: *mut u64,
        batch_kill_len: usize,
        batch_phi: *mut u64,
        batch_phi_len: usize,
        batch_live: *mut u64,
        batch_live_len: usize,
        live_out_cost: *mut u32,
        live_out_cost_len: usize,
        pair_blk: *mut u32,
        pair_blk_len: usize,
        pair_val: *mut u32,
        pair_val_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_licm_scatter_pairs(
        pair_blk: *const u32,
        pair_blk_len: usize,
        pair_val: *const u32,
        pair_val_len: usize,
        pair_n: u32,
        pair_off: *mut u32,
        pair_off_len: usize,
        cursor: *mut u32,
        cursor_len: usize,
        pair_val_csr: *mut u32,
        pair_val_csr_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_licm_peak_scan(
        blk_first: *const u32,
        blk_first_len: usize,
        blk_end: *const u32,
        blk_end_len: usize,
        def_val: *const u32,
        def_val_len: usize,
        use_off: *const u32,
        use_off_len: usize,
        use_val: *const u32,
        use_val_len: usize,
        is_phi: *const u8,
        is_phi_len: usize,
        var_cost: *const u32,
        var_cost_len: usize,
        live_out_cost: *const u32,
        live_out_cost_len: usize,
        pair_off: *const u32,
        pair_off_len: usize,
        pair_val: *const u32,
        pair_val_len: usize,
        in_set: *mut u32,
        in_set_len: usize,
        peak_out: *mut u32,
        peak_out_len: usize,
    ) -> u32;
}

/// Reusable scratch buffers for [`licm_block_peaks`].
#[derive(Default)]
pub struct LicmPeaksScratch {
    pub kill_tag: Vec<u32>,
    pub in_tag: Vec<u32>,
    pub out_tag: Vec<u32>,
    pub queue: Vec<u32>,
    pub out_q: Vec<u32>,
    pub big_vars: Vec<u32>,
    pub batch_gen: Vec<u64>,
    pub batch_kill: Vec<u64>,
    pub batch_phi: Vec<u64>,
    pub batch_live: Vec<u64>,
    pub live_out_cost: Vec<u32>,
    pub pair_blk: Vec<u32>,
    pub pair_val: Vec<u32>,
    pub pair_off: Vec<u32>,
    pub pair_val_csr: Vec<u32>,
    pub in_set: Vec<u32>,
}

impl LicmPeaksScratch {
    pub fn ensure(&mut self, nb: usize, nv: usize, max_pairs: usize) {
        let nb4 = nb * 4;
        if self.kill_tag.len() < nb { self.kill_tag.resize(nb, 0); }
        if self.in_tag.len() < nb { self.in_tag.resize(nb, 0); }
        if self.out_tag.len() < nb { self.out_tag.resize(nb, 0); }
        if self.queue.len() < BIG_Q { self.queue.resize(BIG_Q, 0); }
        if self.out_q.len() < BIG_OUT { self.out_q.resize(BIG_OUT, 0); }
        if self.big_vars.len() < nv { self.big_vars.resize(nv, 0); }
        if self.batch_gen.len() < nb4 { self.batch_gen.resize(nb4, 0); }
        if self.batch_kill.len() < nb4 { self.batch_kill.resize(nb4, 0); }
        if self.batch_phi.len() < nb4 { self.batch_phi.resize(nb4, 0); }
        if self.batch_live.len() < nb4 { self.batch_live.resize(nb4, 0); }
        if self.live_out_cost.len() < nb { self.live_out_cost.resize(nb, 0); }
        if self.pair_blk.len() < max_pairs { self.pair_blk.resize(max_pairs, 0); }
        if self.pair_val.len() < max_pairs { self.pair_val.resize(max_pairs, 0); }
        if self.pair_off.len() < nb + 1 { self.pair_off.resize(nb + 1, 0); }
        if self.pair_val_csr.len() < max_pairs { self.pair_val_csr.resize(max_pairs, 0); }
        if self.in_set.len() < nv { self.in_set.resize(nv, 0); }
    }
}

/// Runs hybrid sparse + 256-var batched backward liveness, scatters touched live-out pairs
/// by block, and computes exact per-block register pressure peaks into `peak_out[0..nb]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn licm_block_peaks(
    succ_off: &[u32],
    succ_dst: &[u32],
    pred_off: &[u32],
    pred_dst: &[u32],
    var_blk_off: &[u32],
    evt_blk: &[u32],
    evt_flags: &[u8],
    var_cost: &[u32],
    blk_first: &[u32],
    blk_end: &[u32],
    def_val: &[u32],
    use_off: &[u32],
    use_val: &[u32],
    is_phi: &[u8],
    scratch: &mut LicmPeaksScratch,
    peak_out: &mut [u32],
) -> bool {
    let nb = peak_out.len();
    let nv = var_cost.len();
    let max_pairs = evt_blk.len();
    scratch.ensure(nb, nv, max_pairs);
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    let pair_n = unsafe {
        victory_blood_licm_live_out(
            succ_off.as_ptr(), succ_off.len(),
            succ_dst.as_ptr(), succ_dst.len(),
            pred_off.as_ptr(), pred_off.len(),
            pred_dst.as_ptr(), pred_dst.len(),
            var_blk_off.as_ptr(), var_blk_off.len(),
            evt_blk.as_ptr(), evt_blk.len(),
            evt_flags.as_ptr(), evt_flags.len(),
            var_cost.as_ptr(), var_cost.len(),
            scratch.kill_tag.as_mut_ptr(), scratch.kill_tag.len(),
            scratch.in_tag.as_mut_ptr(), scratch.in_tag.len(),
            scratch.out_tag.as_mut_ptr(), scratch.out_tag.len(),
            scratch.queue.as_mut_ptr(), scratch.queue.len(),
            scratch.out_q.as_mut_ptr(), scratch.out_q.len(),
            scratch.big_vars.as_mut_ptr(), scratch.big_vars.len(),
            scratch.batch_gen.as_mut_ptr(), scratch.batch_gen.len(),
            scratch.batch_kill.as_mut_ptr(), scratch.batch_kill.len(),
            scratch.batch_phi.as_mut_ptr(), scratch.batch_phi.len(),
            scratch.batch_live.as_mut_ptr(), scratch.batch_live.len(),
            scratch.live_out_cost.as_mut_ptr(), nb,
            scratch.pair_blk.as_mut_ptr(), max_pairs,
            scratch.pair_val.as_mut_ptr(), max_pairs,
        )
    };
    if pair_n == u32::MAX {
        return false;
    }
    let pn = pair_n as usize;
    // SAFETY: `pair_n <= max_pairs`, slices are disjoint (`kill_tag` reused as cursor).
    let ok_s = unsafe {
        victory_blood_licm_scatter_pairs(
            scratch.pair_blk.as_ptr(), pn,
            scratch.pair_val.as_ptr(), pn,
            pair_n,
            scratch.pair_off.as_mut_ptr(), nb + 1,
            scratch.kill_tag.as_mut_ptr(), nb,
            scratch.pair_val_csr.as_mut_ptr(), pn,
        )
    };
    if ok_s != 1 {
        return false;
    }
    // SAFETY: all slices are live with exact lengths; outputs and scratch are disjoint.
    let ok_p = unsafe {
        victory_blood_licm_peak_scan(
            blk_first.as_ptr(), blk_first.len(),
            blk_end.as_ptr(), blk_end.len(),
            def_val.as_ptr(), def_val.len(),
            use_off.as_ptr(), use_off.len(),
            use_val.as_ptr(), use_val.len(),
            is_phi.as_ptr(), is_phi.len(),
            var_cost.as_ptr(), var_cost.len(),
            scratch.live_out_cost.as_ptr(), nb,
            scratch.pair_off.as_ptr(), nb + 1,
            scratch.pair_val_csr.as_ptr(), pn,
            scratch.in_set.as_mut_ptr(), nv,
            peak_out.as_mut_ptr(), nb,
        )
    };
    ok_p == 1
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    super::root_scan::supported()
}
