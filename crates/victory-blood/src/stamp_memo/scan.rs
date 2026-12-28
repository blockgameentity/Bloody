//! Batch validation for both ordinary and recording table scans.
use super::*;

impl BloodStampMemo {
    /// Scans up to `n_slots` 32-byte descriptor slots in a single Blood AVX2 pass.
    ///
    /// Returns `Some(ScanStats)` on success, filling `out_slow[..stats.slow_count]` with
    /// slot indices requiring Rust slow-path work.
    ///
    /// # Safety
    /// - `frees_ptr` must point to at least [`FREES_LEN`] live `u32` elements.
    /// - `key_epochs_ptr` must point to at least [`EPOCH_LEN`] live `u32` elements.
    /// - `dirty_bits_ptr` must point to at least [`DIRTY_WORDS`] live `u64` elements.
    /// - `unindexed_bits_ptr` must point to at least [`UNINDEXED_WORDS`] live `u64` elements.
    /// - `table_words_ptr` must be readable for `n_slots * 8` `u32` elements.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow: &mut [u32],
    ) -> Option<ScanStats> {
        unsafe {
            self.scan_batch_raw(
                frees_ptr,
                key_epochs_ptr,
                dirty_bits_ptr,
                unindexed_bits_ptr,
                std::ptr::null(),
                0,
                table_words_ptr,
                n_slots,
                params,
                out_slow.as_mut_ptr(),
                out_slow.len(),
            )
        }
    }

    /// Scans up to `n_slots` 32-byte descriptor slots with heap-transient bitmap checking.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch`], plus `trans_bits_ptr` must be readable for `trans_bits_len`
    /// `u64` words (when `params.heap_start != params.heap_end` and `CFG_TRANS_ON` is set).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_with_trans(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow: &mut [u32],
    ) -> Option<ScanStats> {
        unsafe {
            self.scan_batch_raw(
                frees_ptr,
                key_epochs_ptr,
                dirty_bits_ptr,
                unindexed_bits_ptr,
                trans_bits_ptr,
                trans_bits_len,
                table_words_ptr,
                n_slots,
                params,
                out_slow.as_mut_ptr(),
                out_slow.len(),
            )
        }
    }

    /// Scans up to `n_slots` 32-byte descriptor slots into a caller-provided raw output buffer
    /// (which may be uninitialized; only `out_slow_ptr[..stats.slow_count]` is written).
    ///
    /// # Safety
    /// Same as [`Self::scan_batch`], plus `out_slow_ptr` must be valid for writes of at least
    /// `out_slow_cap` `u32` elements, and `trans_bits_ptr` must be readable for `trans_bits_len`
    /// `u64` words when `params.heap_start != params.heap_end && (params.cfg_flags & CFG_TRANS_ON) != 0`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_raw(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
    ) -> Option<ScanStats> {
        debug_assert!(out_slow_cap >= n_slots);
        let mut stats = std::mem::MaybeUninit::<[u64; 6]>::uninit();
        let (tb_ptr, tb_len) = if trans_bits_ptr.is_null() {
            (std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const(), 0)
        } else {
            (trans_bits_ptr, trans_bits_len)
        };
        // SAFETY: caller upholds all raw pointer readability guarantees and `out_slow_cap` capacity;
        // `victory_blood_stamp_scan_batch` initializes all 6 `stats` elements before returning 1.
        let ok = unsafe {
            victory_blood_stamp_scan_batch(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.hot.as_ptr(),
                self.hot.len(),
                self.cold.as_ptr(),
                self.cold.len(),
                self.mask,
                frees_ptr,
                FREES_LEN,
                key_epochs_ptr,
                EPOCH_LEN,
                dirty_bits_ptr,
                DIRTY_WORDS,
                unindexed_bits_ptr,
                UNINDEXED_WORDS,
                tb_ptr,
                tb_len,
                table_words_ptr,
                n_slots * 8,
                params as *const ScanParams,
                out_slow_ptr,
                out_slow_cap,
                stats.as_mut_ptr().cast::<u64>(),
                6,
            )
        };
        if ok == 1 {
            // SAFETY: kernel initialized all 6 entries on returning 1.
            let stats = unsafe { stats.assume_init() };
            Some(ScanStats {
                scanned_len: stats[0] as usize,
                slow_count: stats[1] as usize,
                hits: stats[2],
                kind0_hits: stats[3],
                zeros: stats[4],
                stopped_foreign: stats[5] != 0,
                tex_count: 0,
                renew_count: 0,
                tile_revalidated: 0,
                retire_scoped: 0,
                frame_refreshed: 0,
                frame_shared: 0,
            })
        } else {
            None
        }
    }

    /// Single-pass SIMD batch scanner matching `victory_blood_stamp_scan_batch` semantics while
    /// also validating texture hits when `CFG_RECORDING` is set and emitting their
    /// `(key, epoch, volatile)` dependencies into `out_tex_ptr[..stats.tex_count]`.
    ///
    /// Eliminates the `CFG_RECORDING` bailout that otherwise routes every texture slot through
    /// Rust `stamp_slot_with` -> `lookup_with` -> `victory_blood_stamp_memo_find` per slot.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_raw`], plus `out_tex_ptr` must be valid for writes of at least
    /// `out_tex_cap` [`RecordedTex`] elements (when `out_tex_cap != 0`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_raw(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
    ) -> Option<ScanStats> {
        unsafe {
            self.scan_batch_record_inner::<false, false, false, false, false, _, _, _>(
                frees_ptr,
                key_epochs_ptr,
                dirty_bits_ptr,
                unindexed_bits_ptr,
                trans_bits_ptr,
                trans_bits_len,
                table_words_ptr,
                n_slots,
                params,
                out_slow_ptr,
                out_slow_cap,
                out_tex_ptr,
                out_tex_cap,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                0,
                |_, _, _| false,
                |_, _, _| FrameRenewal::None,
                |_, _| false,
            )
        }
    }

    /// Scans up to `n_slots` 32-byte descriptor slots via the Blood v0.0.22 AVX2
    /// `victory_blood_stamp_scan_record_batch` kernel, validating same-frame texture hits under
    /// `CFG_RECORDING` and emitting their `(key, epoch, volatile)` dependencies into
    /// `out_tex_ptr[..stats.tex_count]`.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_record_raw`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_blood_raw(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
    ) -> Option<ScanStats> {
        debug_assert!(out_slow_cap >= n_slots);
        let mut stats = std::mem::MaybeUninit::<[u64; 7]>::uninit();
        let (tb_ptr, tb_len) = if trans_bits_ptr.is_null() {
            (std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const(), 0)
        } else {
            (trans_bits_ptr, trans_bits_len)
        };
        let (tex_ptr, tex_cap) = if out_tex_ptr.is_null() {
            (std::ptr::NonNull::<RecordedTex>::dangling().as_ptr(), 0)
        } else {
            (out_tex_ptr, out_tex_cap)
        };
        // SAFETY: caller upholds all raw pointer readability guarantees and output capacities;
        // `victory_blood_stamp_scan_record_batch` initializes all 7 `stats` elements before returning 1.
        let ok = unsafe {
            victory_blood_stamp_scan_record_batch(
                self.ctrl.as_ptr(),
                self.ctrl.len(),
                self.hot.as_ptr(),
                self.hot.len(),
                self.cold.as_ptr(),
                self.cold.len(),
                self.mask,
                frees_ptr,
                FREES_LEN,
                key_epochs_ptr,
                EPOCH_LEN,
                dirty_bits_ptr,
                DIRTY_WORDS,
                unindexed_bits_ptr,
                UNINDEXED_WORDS,
                tb_ptr,
                tb_len,
                table_words_ptr,
                n_slots * 8,
                params as *const ScanParams,
                out_slow_ptr,
                out_slow_cap,
                tex_ptr,
                tex_cap,
                stats.as_mut_ptr().cast::<u64>(),
                7,
            )
        };
        if ok == 1 {
            // SAFETY: kernel initialized all 7 entries on returning 1.
            let stats = unsafe { stats.assume_init() };
            Some(ScanStats {
                scanned_len: stats[0] as usize,
                slow_count: stats[1] as usize,
                hits: stats[2],
                kind0_hits: stats[3],
                zeros: stats[4],
                stopped_foreign: stats[5] != 0,
                tex_count: stats[6] as usize,
                renew_count: 0,
                tile_revalidated: 0,
                retire_scoped: 0,
                frame_refreshed: 0,
                frame_shared: 0,
            })
        } else {
            None
        }
    }

    /// Invokes the compact 1-pointer (`%rdi`, zero stack spills) Blood v0.0.22 AVX2
    /// `victory_blood_stamp_scan_record_compact` kernel using a pre-populated [`RecordScanArgs`].
    ///
    /// # Safety
    /// Every non-zero pointer in `args` must be valid for the duration of the call with
    /// capacities matching `args.mask`, `args.n_slots`, `args.out_tex_cap`, and `args.trans_bits_len`,
    /// and the fixed-size global table lengths (`FREES_LEN`, `EPOCH_LEN`, `DIRTY_WORDS`, `UNINDEXED_WORDS`).
    #[inline]
    pub unsafe fn call_record_compact(args: &mut RecordScanArgs) -> Option<ScanStats> {
        let ok = unsafe { victory_blood_stamp_scan_record_compact(args as *mut RecordScanArgs) };
        if ok == 1 {
            Some(ScanStats {
                scanned_len: args.out_scanned_len as usize,
                slow_count: args.out_slow_count as usize,
                hits: args.out_hits,
                kind0_hits: args.out_kind0_hits,
                zeros: args.out_zeros,
                stopped_foreign: args.out_stopped_foreign != 0,
                tex_count: args.out_tex_count as usize,
                renew_count: 0,
                tile_revalidated: 0,
                retire_scoped: 0,
                frame_refreshed: 0,
                frame_shared: 0,
            })
        } else {
            None
        }
    }

    /// Populates a [`RecordScanArgs`] pointing at `self`'s current buffers and calls
    /// [`Self::call_record_compact`].
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_record_raw`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_compact_raw(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
    ) -> Option<ScanStats> {
        debug_assert!(out_slow_cap >= n_slots);
        let mut args = RecordScanArgs {
            ctrl_ptr: self.ctrl.as_ptr() as u64,
            hot_ptr: self.hot.as_ptr() as u64,
            cold_ptr: self.cold.as_ptr() as u64,
            frees_ptr: frees_ptr as u64,
            key_epochs_ptr: key_epochs_ptr as u64,
            dirty_bits_ptr: dirty_bits_ptr as u64,
            unindexed_bits_ptr: unindexed_bits_ptr as u64,
            trans_bits_ptr: trans_bits_ptr as u64,
            table_words_ptr: table_words_ptr as u64,
            out_slow_ptr: out_slow_ptr as u64,
            out_tex_ptr: out_tex_ptr as u64,
            mask: self.mask,
            n_slots: n_slots as u64,
            out_tex_cap: out_tex_cap as u64,
            cur_gens: params.cur_gens,
            cur_frame: params.cur_frame,
            win_base: params.win_base,
            win_size: params.win_size,
            table_addr: params.table_addr,
            heap_start: params.heap_start,
            heap_end: params.heap_end,
            heap_stride: params.heap_stride,
            tile_gen: params.tile_gen,
            tile_mirrors: params.tile_mirrors,
            trans_bits_len: trans_bits_len as u64,
            cfg_flags: params.cfg_flags,
            pad: 0,
            out_scanned_len: 0,
            out_slow_count: 0,
            out_hits: 0,
            out_kind0_hits: 0,
            out_zeros: 0,
            out_stopped_foreign: 0,
            out_tex_count: 0,
        };
        unsafe { Self::call_record_compact(&mut args) }
    }

    /// Updates `cold[slot].tile_gen` for a slot index returned in `out_renew_ptr` by
    /// [`Self::scan_batch_record_reval_raw`] or [`Self::scan_batch_record_fast_raw`],
    /// strictly after the caller verified no race occurred.
    #[inline]
    pub fn set_cold_tile_gen(&mut self, slot: usize, tile_gen: u64) {
        if let Some(c) = self.cold.get_mut(slot) {
            c.tile_gen = tile_gen;
        }
    }

    /// Updates `hot[slot].frame` for a slot index returned in `out_renew_ptr` by
    /// [`Self::scan_batch_record_fast_raw`], strictly after the caller verified no race occurred.
    #[inline]
    pub fn set_hot_frame(&mut self, slot: usize, frame: u64) {
        if let Some(h) = self.hot.get_mut(slot) {
            h.frame = frame;
        }
    }

    /// Updates `hot[slot].gens` for a slot index returned with [`RENEW_GENS`] in `out_renew_ptr`
    /// by [`Self::scan_batch_record_fast_skip_v2_raw`], strictly after verifying no race occurred.
    #[inline]
    pub fn set_hot_gens(&mut self, slot: usize, gens: u64) {
        if let Some(h) = self.hot.get_mut(slot) {
            h.gens = gens;
        }
    }

    /// Borrows `(hot, cold)` for `slot` directly (no key hash lookup).
    #[inline]
    pub fn get_hot_cold(&self, slot: usize) -> Option<(&StampHot, &StampCold)> {
        Some((self.hot.get(slot)?, self.cold.get(slot)?))
    }

    /// [`Self::scan_batch_record_raw`] with optional inline revalidation of expired tile proofs.
    ///
    /// Keeps untagged slot indices in `out_renew_ptr[..stats.tile_revalidated]` for compatibility.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_record_raw`], plus `out_renew_ptr` (if non-null) must be valid
    /// for writes of at least `out_renew_cap` `u32` elements.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_reval_raw(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
        out_renew_ptr: *mut u32,
        out_renew_cap: usize,
        reval_tile: Option<&mut dyn FnMut(u64, u64, u64) -> bool>,
    ) -> Option<ScanStats> {
        match reval_tile {
            Some(f) => unsafe {
                self.scan_batch_record_inner::<true, false, false, false, false, _, _, _>(
                    frees_ptr,
                    key_epochs_ptr,
                    dirty_bits_ptr,
                    unindexed_bits_ptr,
                    trans_bits_ptr,
                    trans_bits_len,
                    table_words_ptr,
                    n_slots,
                    params,
                    out_slow_ptr,
                    out_slow_cap,
                    out_tex_ptr,
                    out_tex_cap,
                    out_renew_ptr,
                    out_renew_cap,
                    std::ptr::null(),
                    0,
                    |t, s, d| f(t, s, d),
                    |_, _, _| FrameRenewal::None,
                    |_, _| false,
                )
            },
            None => unsafe {
                self.scan_batch_record_raw(
                    frees_ptr,
                    key_epochs_ptr,
                    dirty_bits_ptr,
                    unindexed_bits_ptr,
                    trans_bits_ptr,
                    trans_bits_len,
                    table_words_ptr,
                    n_slots,
                    params,
                    out_slow_ptr,
                    out_slow_cap,
                    out_tex_ptr,
                    out_tex_cap,
                )
            },
        }
    }

    /// Monomorphized single-pass batch scanner with zero-vtable optional inline tile proof
    /// revalidation (`reval_on`) and inline frame renewal (`frame_on`).
    ///
    /// Writes tagged `(slot | RENEW_*)` actions into `out_renew_ptr[..stats.renew_count]`.
    /// Callers must commit those actions only after confirming no publish/retire raced the scan.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_record_raw`], plus `out_renew_ptr` (if non-null) must be valid
    /// for writes of at least `out_renew_cap` `u32` elements.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_fast_raw<F, G>(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
        out_renew_ptr: *mut u32,
        out_renew_cap: usize,
        reval_on: bool,
        reval_tile: F,
        frame_on: bool,
        renew_frame: G,
    ) -> Option<ScanStats>
    where
        F: FnMut(u64, u64, u64) -> bool,
        G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    {
        unsafe {
            self.scan_batch_record_fast_skip_raw(
                frees_ptr,
                key_epochs_ptr,
                dirty_bits_ptr,
                unindexed_bits_ptr,
                trans_bits_ptr,
                trans_bits_len,
                table_words_ptr,
                n_slots,
                params,
                out_slow_ptr,
                out_slow_cap,
                out_tex_ptr,
                out_tex_cap,
                out_renew_ptr,
                out_renew_cap,
                None,
                reval_on,
                reval_tile,
                frame_on,
                renew_frame,
            )
        }
    }

    /// [`Self::scan_batch_record_fast_raw`], skipping slots whose bit is set in `skip_done`
    /// (`Some((bits, base))`, indexed by `base + i < 256`).
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_record_fast_raw`], plus `base + n_slots <= 256` when `skip_done`
    /// is `Some`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_fast_skip_raw<F, G>(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
        out_renew_ptr: *mut u32,
        out_renew_cap: usize,
        skip_done: Option<(&[u64; 4], usize)>,
        reval_on: bool,
        reval_tile: F,
        frame_on: bool,
        renew_frame: G,
    ) -> Option<ScanStats>
    where
        F: FnMut(u64, u64, u64) -> bool,
        G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    {
        let (skip_ptr, skip_base) = match skip_done {
            Some((bits, base)) => (bits.as_ptr(), base),
            None => (std::ptr::null(), 0),
        };
        match (skip_done.is_some(), reval_on, frame_on) {
            (false, false, false) => unsafe {
                self.scan_batch_record_inner::<false, false, true, false, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (false, true, false) => unsafe {
                self.scan_batch_record_inner::<true, false, true, false, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (false, false, true) => unsafe {
                self.scan_batch_record_inner::<false, true, true, false, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (false, true, true) => unsafe {
                self.scan_batch_record_inner::<true, true, true, false, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (true, false, false) => unsafe {
                self.scan_batch_record_inner::<false, false, true, true, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (true, true, false) => unsafe {
                self.scan_batch_record_inner::<true, false, true, true, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (true, false, true) => unsafe {
                self.scan_batch_record_inner::<false, true, true, true, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
            (true, true, true) => unsafe {
                self.scan_batch_record_inner::<true, true, true, true, false, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, |_, _| false,
                )
            },
        }
    }

    /// [`Self::scan_batch_record_fast_skip_raw`] with inline scoped-retire renewal (`RENEW_GENS`),
    /// avoiding `stamp_slot_with` slow-path fallback when an unrelated import bumped `RETIRED_GEN`.
    ///
    /// # Safety
    /// Same as [`Self::scan_batch_record_fast_skip_raw`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_record_fast_skip_v2_raw<F, G, H>(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
        out_renew_ptr: *mut u32,
        out_renew_cap: usize,
        skip_done: Option<(&[u64; 4], usize)>,
        reval_on: bool,
        reval_tile: F,
        frame_on: bool,
        renew_frame: G,
        reval_gens: H,
    ) -> Option<ScanStats>
    where
        F: FnMut(u64, u64, u64) -> bool,
        G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
        H: FnMut(&StampHot, &StampCold) -> bool,
    {
        let (skip_ptr, skip_base) = match skip_done {
            Some((bits, base)) => (bits.as_ptr(), base),
            None => (std::ptr::null(), 0),
        };
        match (skip_done.is_some(), reval_on, frame_on) {
            (false, false, false) => unsafe {
                self.scan_batch_record_inner::<false, false, true, false, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (false, true, false) => unsafe {
                self.scan_batch_record_inner::<true, false, true, false, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (false, false, true) => unsafe {
                self.scan_batch_record_inner::<false, true, true, false, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (false, true, true) => unsafe {
                self.scan_batch_record_inner::<true, true, true, false, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (true, false, false) => unsafe {
                self.scan_batch_record_inner::<false, false, true, true, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (true, true, false) => unsafe {
                self.scan_batch_record_inner::<true, false, true, true, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (true, false, true) => unsafe {
                self.scan_batch_record_inner::<false, true, true, true, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
            (true, true, true) => unsafe {
                self.scan_batch_record_inner::<true, true, true, true, true, _, _, _>(
                    frees_ptr, key_epochs_ptr, dirty_bits_ptr, unindexed_bits_ptr,
                    trans_bits_ptr, trans_bits_len, table_words_ptr, n_slots, params,
                    out_slow_ptr, out_slow_cap, out_tex_ptr, out_tex_cap,
                    out_renew_ptr, out_renew_cap, skip_ptr, skip_base, reval_tile, renew_frame, reval_gens,
                )
            },
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_batch_record_inner<
        const REVAL: bool,
        const FRAME: bool,
        const TAG_RENEW: bool,
        const HAS_SKIP: bool,
        const RETIRE_SCOPED: bool,
        F,
        G,
        H,
    >(
        &self,
        frees_ptr: *const u32,
        key_epochs_ptr: *const u32,
        dirty_bits_ptr: *const u64,
        unindexed_bits_ptr: *const u64,
        trans_bits_ptr: *const u64,
        trans_bits_len: usize,
        table_words_ptr: *const u32,
        n_slots: usize,
        params: &ScanParams,
        out_slow_ptr: *mut u32,
        out_slow_cap: usize,
        out_tex_ptr: *mut RecordedTex,
        out_tex_cap: usize,
        out_renew_ptr: *mut u32,
        out_renew_cap: usize,
        skip_ptr: *const u64,
        skip_base: usize,
        mut reval_tile: F,
        mut renew_frame: G,
        mut reval_gens: H,
    ) -> Option<ScanStats>
    where
        F: FnMut(u64, u64, u64) -> bool,
        G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
        H: FnMut(&StampHot, &StampCold) -> bool,
    {
        const FX_K: u64 = 0xf135_7aea_2e62_a9c5;
        const SLOT_MARK: u32 = 0x4d54_5376;
        const FREES_MASK: u32 = 0x3_ffff;
        const EPOCH_MASK: u64 = 0xffff;
        const DIRTY_MASK: u64 = 0x0f_ffff;
        const UNINDEXED_GRANULES: u64 = 65521;

        #[inline(always)]
        fn seal_of(i: u32, generation: u32) -> u32 {
            SLOT_MARK
                ^ i.wrapping_mul(0x9e37_79b1)
                ^ generation.rotate_left(13).wrapping_mul(0x85eb_ca6b)
        }
        #[inline(always)]
        fn epoch_bucket(key: u64) -> usize {
            ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & EPOCH_MASK as usize
        }
        #[inline(always)]
        fn dirty_bucket(key: u64) -> usize {
            let mut x = key >> 4;
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            ((x >> 32) & DIRTY_MASK) as usize
        }

        let mask = self.mask;
        let cap = (mask + 1) as usize;
        if mask > 0x0fff_ffff
            || self.ctrl.len() < cap + 16
            || self.hot.len() < cap
            || self.cold.len() < cap
            || out_slow_cap < n_slots
            || frees_ptr.is_null()
            || key_epochs_ptr.is_null()
            || dirty_bits_ptr.is_null()
            || unindexed_bits_ptr.is_null()
            || table_words_ptr.is_null()
        {
            return None;
        }

        let ctrl_ptr = self.ctrl.as_ptr();
        let hot_ptr = self.hot.as_ptr();
        let cold_ptr = self.cold.as_ptr();
        let cfg = params.cfg_flags;
        let dirty_any = (cfg & CFG_DIRTY_ANY) != 0;
        let dirty_filter = (cfg & CFG_DIRTY_FILTER) != 0;
        let kind0_on = (cfg & CFG_KIND0_ON) != 0;
        let live_vulkan = (cfg & CFG_LIVE_VULKAN) != 0;
        let recording = (cfg & CFG_RECORDING) != 0;
        let aligned = (cfg & CFG_TABLE_ALIGNED) != 0;
        let track_unindexed = (cfg & CFG_TRACK_UNINDEXED) != 0;
        let trans_on = (cfg & CFG_TRANS_ON) != 0;
        let title_fast = (cfg & CFG_TITLE_FAST) != 0;
        let cur_gens = params.cur_gens;
        let cur_frame = params.cur_frame;
        let win_base = params.win_base;
        let win_size = params.win_size;
        let table_addr = params.table_addr;
        let heap_start = params.heap_start;
        let heap_end = params.heap_end;
        let heap_stride = params.heap_stride;
        let trans_active = trans_on && !trans_bits_ptr.is_null() && trans_bits_len != 0;
        let heap_active = if heap_start != heap_end {
            if n_slots != 0
                && trans_active
                && heap_stride == 32
                && table_addr >= heap_start
                && ((table_addr - heap_start) & 31) == 0
                && table_addr
                    .checked_add((n_slots as u64) << 5)
                    .is_some_and(|end_addr| end_addr <= heap_end)
            {
                let first = ((table_addr - heap_start) >> 5) as usize;
                let last = first.checked_add(n_slots);
                let mut all_trans = last.is_some_and(|l| l <= trans_bits_len.saturating_mul(64));
                if all_trans {
                    let end_idx = last.unwrap();
                    let mut idx = first;
                    while idx < end_idx {
                        let (w, b) = (idx >> 6, idx & 63);
                        let take = (64 - b).min(end_idx - idx);
                        let mask = if take == 64 { !0u64 } else { ((1u64 << take) - 1) << b };
                        // SAFETY: `end_idx <= trans_bits_len * 64`, so `w < trans_bits_len`.
                        if (unsafe { *trans_bits_ptr.add(w) } & mask) != mask {
                            all_trans = false;
                            break;
                        }
                        idx += take;
                    }
                }
                !all_trans
            } else {
                true
            }
        } else {
            false
        };

        let mut scanned_len = n_slots;
        let mut slow_count = 0usize;
        let mut hits = 0u64;
        let mut kind0_hits = 0u64;
        let mut zeros = 0u64;
        let mut stopped_foreign = false;
        let mut tex_count = 0usize;
        let mut renew_count = 0usize;
        let mut tile_revalidated = 0u64;
        let mut retire_scoped = 0u64;
        let mut frame_refreshed = 0u64;
        let mut frame_shared = 0u64;

        let mut i = 0usize;
        while i < n_slots {
            if HAS_SKIP {
                let abs = skip_base + i;
                // SAFETY: caller guarantees `skip_ptr` has 4 `u64` words and `skip_base + n_slots <= 256`.
                if (unsafe { *skip_ptr.add(abs >> 6) } >> (abs & 63)) & 1 != 0 {
                    i += 1;
                    continue;
                }
            }
            let off = i * 8;
            // SAFETY: caller guarantees `table_words_ptr` is readable for `n_slots * 8` u32s.
            let w0 = unsafe { *table_words_ptr.add(off) };
            if w0 != VIEW_TAG {
                if w0 == 0
                    && unsafe { *table_words_ptr.add(off + 1) } == 0
                    && unsafe { *table_words_ptr.add(off + 2) } == 0
                {
                    if i + 4 <= n_slots {
                        let z = unsafe {
                            *table_words_ptr.add(off + 8)
                                | *table_words_ptr.add(off + 9)
                                | *table_words_ptr.add(off + 10)
                                | *table_words_ptr.add(off + 16)
                                | *table_words_ptr.add(off + 17)
                                | *table_words_ptr.add(off + 18)
                                | *table_words_ptr.add(off + 24)
                                | *table_words_ptr.add(off + 25)
                                | *table_words_ptr.add(off + 26)
                        };
                        if z == 0 {
                            zeros += 4;
                            i += 4;
                            continue;
                        }
                    }
                    zeros += 1;
                    i += 1;
                    continue;
                }
                scanned_len = i + 1;
                stopped_foreign = true;
                break;
            }
            let w1 = unsafe { *table_words_ptr.add(off + 1) };
            let w2 = unsafe { *table_words_ptr.add(off + 2) };
            let kind = w2 >> 30;
            let is_kind0 = kind == 0;
            if !aligned
                || (kind != 1 && kind != 2 && !(is_kind0 && kind0_on))
                || (title_fast && (unsafe { *table_words_ptr.add(off + 5) } & 0x8000_0000) != 0)
            {
                unsafe { *out_slow_ptr.add(slow_count) = i as u32 };
                slow_count += 1;
                i += 1;
                continue;
            }
            if heap_active {
                let slot_addr = table_addr.wrapping_add((i as u64) << 5);
                if slot_addr >= heap_start && slot_addr < heap_end {
                    let mut is_trans = false;
                    if trans_active {
                        let delta = slot_addr - heap_start;
                        let idx_opt = if heap_stride == 32 {
                            ((delta & 31) == 0).then_some(delta >> 5)
                        } else if heap_stride != 0 && (delta % heap_stride) == 0 {
                            Some(delta / heap_stride)
                        } else {
                            None
                        };
                        if let Some(idx) = idx_opt {
                            let w_idx = (idx >> 6) as usize;
                            if w_idx < trans_bits_len
                                && (unsafe { *trans_bits_ptr.add(w_idx) } >> (idx & 63)) & 1 != 0
                            {
                                is_trans = true;
                            }
                        }
                    }
                    if !is_trans {
                        unsafe { *out_slow_ptr.add(slow_count) = i as u32 };
                        slow_count += 1;
                        i += 1;
                        continue;
                    }
                }
            }

            let k = record_key(w1, w2);
            let h = k.wrapping_mul(FX_K);
            let tag = (h >> 57) as u8;
            let mut pos = ((h >> 26) & mask) as usize;
            let mut step = 0usize;
            let mut found = false;
            let mut ok = false;

            #[cfg(target_arch = "x86_64")]
            let tag_splat = unsafe { std::arch::x86_64::_mm_set1_epi8(tag as i8) };

            loop {
                #[cfg(target_arch = "x86_64")]
                let (mut mm, em) = unsafe {
                    use std::arch::x86_64::*;
                    // Tags have seven bits. The empty sentinel alone has its sign bit set.
                    let g = _mm_loadu_si128(ctrl_ptr.add(pos).cast());
                    (
                        _mm_movemask_epi8(_mm_cmpeq_epi8(g, tag_splat)) as u32,
                        _mm_movemask_epi8(g) as u32,
                    )
                };
                #[cfg(not(target_arch = "x86_64"))]
                let (mut mm, em) = {
                    let mut m = 0u32;
                    let mut e = 0u32;
                    for b in 0..16usize {
                        let cb = unsafe { *ctrl_ptr.add(pos + b) };
                        if cb == tag {
                            m |= 1u32 << b;
                        }
                        if cb == CTRL_EMPTY {
                            e |= 1u32 << b;
                        }
                    }
                    (m, e)
                };

                while mm != 0 {
                    let tz = mm.trailing_zeros() as usize;
                    let slot = (pos + tz) & (mask as usize);
                    let e = unsafe { &*hot_ptr.add(slot) };
                    if e.key == k {
                        found = true;
                        let fl = e.flags;
                        let mut valid = true;
                        let mut needs_tile_reval = false;
                        let mut needs_gens_reval = false;
                        let mut needs_frame_reval = false;

                        if is_kind0 && unsafe { *frees_ptr.add((w1 & FREES_MASK) as usize) } != e.frees {
                            valid = false;
                        }

                        let target = e.target;
                        let mut exp_dev = 0u64;
                        if valid && target >= 0x10000 {
                            if fl & FLAG_HAS_TILE != 0 {
                                // Only an intact full-view proof replaces the import generation.
                                let c = unsafe { &*cold_ptr.add(slot) };
                                if params.tile_gen & 1 != 0
                                    || c.tile_mirrors != params.tile_mirrors
                                    || (c.full != 0 && c.full != e.size)
                                {
                                    valid = false;
                                } else if c.tile_gen != params.tile_gen {
                                    if REVAL
                                        && e.dev != 0
                                        && !out_renew_ptr.is_null()
                                        && renew_count < out_renew_cap
                                    {
                                        needs_tile_reval = true;
                                    } else {
                                        valid = false;
                                    }
                                }
                            } else if e.gens != u64::MAX && e.gens == cur_gens {
                                valid = true;
                            } else if RETIRE_SCOPED
                                && e.gens != u64::MAX
                                && e.dev != 0
                                && e.dev != target
                                && !out_renew_ptr.is_null()
                                && renew_count < out_renew_cap
                            {
                                needs_gens_reval = true;
                            } else {
                                valid = false;
                            }
                            exp_dev = e.dev;
                        }

                        if valid
                            && e.size != 0
                            && (fl & FLAG_TEX_NZ) == 0
                            && target >= 0x10000
                            && (exp_dev == 0 || (exp_dev == target && live_vulkan))
                        {
                            valid = false;
                        }

                        if valid {
                            let s_size = unsafe { *table_words_ptr.add(off + 3) };
                            // Compare the entire stamped tail in one unaligned vector-sized load.
                            // SAFETY: words 4..8 belong to this readable 32-byte slot.
                            let tail = unsafe { table_words_ptr.add(off + 4).cast::<[u32; 4]>().read_unaligned() };
                            let expected = [exp_dev as u32, (exp_dev >> 32) as u32, e.word6, seal_of(w1, w2)];
                            valid = (s_size == e.size) & (tail == expected);
                        }

                        let mut emit_k0 = 0u64;
                        let mut emit_k1 = 0u64;
                        let mut emit_cnt = 0usize;
                        if valid && (fl & FLAG_HAS_KEYS) != 0 {
                            let has_k1 = (fl & FLAG_HAS_KEY1) != 0;
                            let need_tex = if recording { 1 + usize::from(has_k1) } else { 0 };
                            let frame_stale = e.frame != cur_frame;
                            if (dirty_any && !dirty_filter)
                                || (recording && (out_tex_ptr.is_null() || tex_count + need_tex > out_tex_cap))
                                || (frame_stale
                                    && (!FRAME
                                        || out_renew_ptr.is_null()
                                        || renew_count
                                            + usize::from(needs_tile_reval)
                                            + usize::from(needs_gens_reval)
                                            >= out_renew_cap))
                            {
                                valid = false;
                            } else {
                                let c = unsafe { &*cold_ptr.add(slot) };
                                let k0 = c.key0;
                                let b0 = epoch_bucket(k0);
                                if unsafe { *key_epochs_ptr.add(b0) } != e.epoch0 {
                                    valid = false;
                                } else if dirty_any {
                                    let d0 = dirty_bucket(k0);
                                    if (unsafe { *dirty_bits_ptr.add(d0 >> 6) } & (1u64 << (d0 & 63))) != 0 {
                                        valid = false;
                                    }
                                }
                                if valid && has_k1 {
                                    let k1 = c.key1;
                                    let b1 = epoch_bucket(k1);
                                    if unsafe { *key_epochs_ptr.add(b1) } != e.epoch1 {
                                        valid = false;
                                    } else if dirty_any {
                                        let d1 = dirty_bucket(k1);
                                        if (unsafe { *dirty_bits_ptr.add(d1 >> 6) } & (1u64 << (d1 & 63))) != 0 {
                                            valid = false;
                                        }
                                    }
                                    emit_k1 = k1;
                                }
                                if valid {
                                    needs_frame_reval = FRAME && frame_stale;
                                    if recording {
                                        emit_k0 = k0;
                                        emit_cnt = need_tex;
                                    }
                                }
                            }
                        }

                        if valid && track_unindexed && target >= 0x10000 {
                            // A proved tile needs the start mark alone up to the tile edge.
                            // Preserve the conservative fallback for an unproved window address.
                            let needs_marks = if fl & FLAG_HAS_TILE != 0 {
                                u64::from(e.size) > 0x10000 - (target & 0xffff)
                            } else {
                                win_size != 0 && exp_dev >= win_base && exp_dev - win_base < win_size && e.size > 1
                            };
                            if needs_marks {
                                valid = false;
                            } else {
                                let gr = (target >> 12) % UNINDEXED_GRANULES;
                                let uw = unsafe { *unindexed_bits_ptr.add((gr >> 6) as usize) };
                                if (uw & (1u64 << (gr & 63))) == 0 {
                                    valid = false;
                                }
                            }
                        }

                        let mut tile_ok = false;
                        if REVAL && valid && needs_tile_reval {
                            if reval_tile(target, u64::from(e.size), exp_dev) {
                                tile_ok = true;
                            } else {
                                valid = false;
                            }
                        }

                        let mut frame_action = FrameRenewal::None;
                        if FRAME && valid && needs_frame_reval {
                            let c = unsafe { &*cold_ptr.add(slot) };
                            frame_action = renew_frame(e, c, cur_frame);
                            if frame_action == FrameRenewal::None {
                                valid = false;
                            }
                        }

                        if RETIRE_SCOPED && valid && needs_gens_reval {
                            let c = unsafe { &*cold_ptr.add(slot) };
                            if !reval_gens(e, c) {
                                valid = false;
                            }
                        }

                        if valid {
                            if REVAL && tile_ok {
                                let tag = if TAG_RENEW { RENEW_TILE } else { 0 };
                                // SAFETY: `out_renew_ptr` non-null and capacity verified above.
                                unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | tag };
                                renew_count += 1;
                                tile_revalidated += 1;
                            }
                            if RETIRE_SCOPED && needs_gens_reval {
                                // SAFETY: `out_renew_ptr` non-null and capacity verified above.
                                unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | RENEW_GENS };
                                renew_count += 1;
                                retire_scoped += 1;
                            }
                            if FRAME && frame_action != FrameRenewal::None {
                                let tag = match frame_action {
                                    FrameRenewal::Refresh => {
                                        frame_refreshed += 1;
                                        RENEW_FRAME_REFRESH
                                    }
                                    FrameRenewal::Shared => {
                                        frame_shared += 1;
                                        RENEW_FRAME_SHARED
                                    }
                                    FrameRenewal::None => unreachable!(),
                                };
                                // SAFETY: `out_renew_ptr` non-null and capacity verified above.
                                unsafe { *out_renew_ptr.add(renew_count) = (slot as u32) | tag };
                                renew_count += 1;
                            }
                            if emit_cnt != 0 {
                                let volatile = u32::from((fl & FLAG_VOLATILE) != 0);
                                unsafe {
                                    *out_tex_ptr.add(tex_count) = RecordedTex {
                                        key: emit_k0,
                                        epoch: e.epoch0,
                                        volatile,
                                    };
                                    tex_count += 1;
                                    if emit_cnt == 2 {
                                        *out_tex_ptr.add(tex_count) = RecordedTex {
                                            key: emit_k1,
                                            epoch: e.epoch1,
                                            volatile,
                                        };
                                        tex_count += 1;
                                    }
                                }
                            }
                            ok = true;
                        }
                        break;
                    }
                    mm &= mm - 1;
                }
                if found || em != 0 {
                    break;
                }
                step += 16;
                pos = (pos + step) & (mask as usize);
            }

            if ok {
                hits += 1;
                if is_kind0 {
                    kind0_hits += 1;
                }
            } else {
                unsafe { *out_slow_ptr.add(slow_count) = i as u32 };
                slow_count += 1;
            }
            i += 1;
        }

        Some(ScanStats {
            scanned_len,
            slow_count,
            hits,
            kind0_hits,
            zeros,
            stopped_foreign,
            tex_count,
            renew_count,
            tile_revalidated,
            retire_scoped,
            frame_refreshed,
            frame_shared,
        })
    }
}
