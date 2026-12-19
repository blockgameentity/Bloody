//! The register file: a function variable per register dword, and the loads
//! and stores that read and write it.
//!
//! A register is a place whose content changes, which is exactly what a
//! SPIR-V function variable is, so the emitter never has to reproduce the
//! IR's SSA form (phis, block order, dominance) in SPIR-V's, which is where a
//! translator of this kind goes wrong. A load after a store sees the stored
//! value because the variable is one location.

use victory_shader::ir::{Reg, Value};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// Fixed slot count covering every `Reg`: 256 SGPRs + 256 VGPRs + SCC.
const SSA_SLOTS: usize = 513;

#[derive(Clone, Copy)]
struct SsaEntry {
    id: Id,
    dirty: bool,
}

/// Intra-block SSA register cache for store-to-load forwarding and dead
/// intra-block store elimination.
///
/// Indexed directly by register (`0..256` = SGPRs, `256..512` = VGPRs,
/// `512` = SCC) for zero-hash O(1) lookup and O(touched) deterministic flush.
/// Every cached `Id` is defined in a SPIR-V block dominating the current
/// insertion point, and has type `i32` for `Reg::S`/`Reg::V` or `bool` for
/// `Reg::Scc`.
pub(crate) struct SsaCache {
    slots: [Option<SsaEntry>; SSA_SLOTS],
    touched: Vec<u16>,
}

/// Only the populated slots, for a structured branch with a known write set.
pub(super) struct SavedRegisters(Vec<(u16, SsaEntry)>);

impl SsaCache {
    pub(super) fn save(&self) -> SavedRegisters {
        SavedRegisters(self.touched.iter().map(|&idx| {
            (idx, self.slots[usize::from(idx)].expect("touched register"))
        }).collect())
    }

    pub(super) fn restore(&mut self, saved: &SavedRegisters) {
        self.clear();
        for &(idx, entry) in &saved.0 {
            self.slots[usize::from(idx)] = Some(entry);
            self.touched.push(idx);
        }
    }

    pub(crate) fn new() -> Self {
        Self {
            slots: [None; SSA_SLOTS],
            touched: Vec::with_capacity(32),
        }
    }

    #[inline]
    fn index_of(reg: Reg) -> usize {
        match reg {
            Reg::S(n) => usize::from(n),
            Reg::V(n) => 256 + usize::from(n),
            Reg::Scc => 512,
        }
    }

    #[inline]
    fn reg_of(idx: u16) -> Reg {
        match idx {
            0..=255 => Reg::S(idx as u8),
            256..=511 => Reg::V((idx - 256) as u8),
            _ => Reg::Scc,
        }
    }

    #[inline]
    fn get(&self, reg: Reg) -> Option<Id> {
        self.slots[Self::index_of(reg)].map(|e| e.id)
    }

    #[inline]
    fn set_clean(&mut self, reg: Reg, id: Id) {
        let idx = Self::index_of(reg);
        if self.slots[idx].is_none() {
            self.touched.push(idx as u16);
        }
        self.slots[idx] = Some(SsaEntry { id, dirty: false });
    }

    #[inline]
    fn set_dirty(&mut self, reg: Reg, id: Id) {
        let idx = Self::index_of(reg);
        if let Some(existing) = self.slots[idx] {
            if existing.id == id {
                return;
            }
        } else {
            self.touched.push(idx as u16);
        }
        self.slots[idx] = Some(SsaEntry { id, dirty: true });
    }

    pub(crate) fn clear(&mut self) {
        for idx in self.touched.drain(..) {
            self.slots[usize::from(idx)] = None;
        }
    }
}

impl<'a> Emitter<'a> {
    /// Flushes all dirty deferred register stores to their function variables
    /// and clears the intra-block SSA cache.
    pub(crate) fn flush_and_clear_ssa(&mut self, b: &mut Builder) {
        let len = self.ssa_cache.touched.len();
        for k in 0..len {
            let idx = self.ssa_cache.touched[k];
            if let Some(entry) = self.ssa_cache.slots[usize::from(idx)].take()
                && entry.dirty
            {
                let reg = SsaCache::reg_of(idx);
                let var = self.var_of(b, reg);
                b.store(var, entry.id);
            }
        }
        self.ssa_cache.touched.clear();
    }

    /// Discards the intra-block SSA cache without flushing dirty stores (only
    /// sound when the current path terminates the invocation, e.g. `s_endpgm`).
    pub(crate) fn clear_ssa(&mut self) {
        self.ssa_cache.clear();
    }

    pub(crate) fn var_of(&mut self, b: &mut Builder, reg: Reg) -> Id {
        if let Some(&id) = self.vars.get(&reg) {
            return id;
        }
        let ty = match reg {
            Reg::Scc => self.types.bool_,
            _ => self.types.i32_,
        };
        let zero = (self.lane_free_dsts.contains(&reg)).then(|| b.constant_i32(0));
        let id = self.new_variable_init(b, ty, zero);
        self.vars.insert(reg, id);
        id
    }

    /// The register a value lives in.
    pub(crate) fn reg_of(&self, value: Value) -> Option<Reg> {
        self.regs.get(&value).copied()
    }

    /// Reads SCC as a `bool`, serving from the intra-block SSA cache when hit.
    pub(crate) fn load_reg_scc(&mut self, b: &mut Builder) -> Id {
        if let Some(id) = self.ssa_cache.get(Reg::Scc) {
            return id;
        }
        let var = self.var_of(b, Reg::Scc);
        let id = b.load(self.types.bool_, var);
        self.ssa_cache.set_clean(Reg::Scc, id);
        id
    }

    /// Reads a physical register as an `i32`, serving from the intra-block SSA
    /// cache when hit.
    pub(crate) fn load_reg_i32(&mut self, b: &mut Builder, reg: Reg) -> Id {
        if reg == Reg::Scc {
            let bit = self.load_reg_scc(b);
            let one = b.constant_i32(1);
            let zero = b.constant_i32(0);
            return b.select(self.types.i32_, bit, one, zero);
        }
        if let Some(id) = self.ssa_cache.get(reg) {
            return id;
        }
        let var = self.var_of(b, reg);
        let id = b.load(self.types.i32_, var);
        self.ssa_cache.set_clean(reg, id);
        id
    }

    /// The `i32` a value holds.
    pub(crate) fn load_i32(&mut self, b: &mut Builder, value: Value) -> Option<Id> {
        if let Some(var) = self.shadow_of(value) {
            return Some(b.load(self.types.i32_, var));
        }
        let reg = self.reg_of(value)?;
        Some(self.load_reg_i32(b, reg))
    }

    /// The `f32` a value holds, from its dword's bit pattern.
    pub(crate) fn load_f32(&mut self, b: &mut Builder, value: Value) -> Option<Id> {
        let bits = self.load_i32(b, value)?;
        Some(b.bitcast(self.types.f32_, bits))
    }

    /// The `bool` a value holds (SCC, or a dword's nonzero-ness).
    pub(crate) fn load_bit(&mut self, b: &mut Builder, value: Value) -> Option<Id> {
        let reg = self.reg_of(value)?;
        if reg == Reg::Scc {
            return Some(self.load_reg_scc(b));
        }
        let bits = self.load_reg_i32(b, reg);
        let zero = b.constant_i32(0);
        Some(b.inotequal(self.types.bool_, bits, zero))
    }

    /// Writes a dword into a register.
    ///
    /// A register variable holds `i32` (or `bool` for SCC), so a value of
    /// any other type is bitcast before the store: Vulkan requires the
    /// stored object's type to match the pointer's, and a float result
    /// reaching a dword variable is what `spirv-val` reports as "pointer's
    /// type does not match object's type". Bitcasting here rather than at
    /// each arm means no future arm can forget it, and a store to a bool
    /// variable still goes through [`Self::store_bit`].
    pub(crate) fn store_i32(&mut self, b: &mut Builder, reg: Reg, value: Id) {
        if reg == Reg::Scc {
            let zero = b.constant_i32(0);
            let bit = b.inotequal(self.types.bool_, value, zero);
            self.ssa_cache.set_dirty(Reg::Scc, bit);
            return;
        }
        // The variable is `i32`; an arm that produced `u32` (or any other
        // 32-bit type) is the same dword with a different name, so it is
        // bitcast rather than left for `spirv-val` to reject. Done here
        // because a register holds bits: no arm has to remember.
        let value = self.to_dword(b, value);
        self.ssa_cache.set_dirty(reg, value);
        self.clear_mask_words(b, reg);
    }

    /// `value` as an `i32` dword: bitcast when its result type is another
    /// 32-bit type, unchanged when it already is (or is unknown).
    pub(crate) fn to_dword(&mut self, b: &mut Builder, value: Id) -> Id {
        match b.type_of(value) {
            Some(ty) if ty != self.types.i32_ => b.bitcast(self.types.i32_, value),
            _ => value,
        }
    }

    /// The high dword of the unsigned 64-bit product of two dwords, as an
    /// `i32` (`s_mul_hi_u32`, `v_mul_hi_u32`).
    ///
    /// `OpUMulExtended` wants both operands and both members of its result
    /// struct to be the *same unsigned* type, and registers hold `i32`, so
    /// the operands are bitcast to `u32` and the high half back.
    pub(crate) fn mul_hi_u32(&mut self, b: &mut Builder, a: Id, c: Id) -> Id {
        let a = b.bitcast(self.types.u32_, a);
        let c = b.bitcast(self.types.u32_, c);
        let wide = b.umul_extended(self.types.u32_pair, a, c);
        let high = b.composite_extract(self.types.u32_, wide, 1);
        b.bitcast(self.types.i32_, high)
    }

    /// Writes a `bool` into a register.
    pub(crate) fn store_bit(&mut self, b: &mut Builder, reg: Reg, value: Id) {
        if reg == Reg::Scc {
            // An SCC variable is `bool`; a caller holding a dword reaches
            // `store_i32`, which compares it. Here the value must already be
            // a bool, and a comparison of an unknown one is not a bool.
            let value = match b.type_of(value) {
                Some(ty) if ty != self.types.bool_ => {
                    let zero = b.constant_i32(0);
                    b.inotequal(self.types.bool_, value, zero)
                }
                _ => value,
            };
            self.ssa_cache.set_dirty(Reg::Scc, value);
            return;
        }
        let one = b.constant_i32(1);
        let zero = b.constant_i32(0);
        let bits = b.select(self.types.i32_, value, one, zero);
        self.ssa_cache.set_dirty(reg, bits);
    }

    /// Collects every SSA `Value` referenced as a dynamic offset or register-
    /// address dword in `res`. Because physical registers are mutable function
    /// variables, an in-place clobber such as
    /// `s_load_dwordx4 s[0:3], s[heap], s0` overwrites `s0` before a later
    /// `buffer_load_dword` re-resolves the table offset; snapshotting each
    /// tracked `Value` into its own variable preserves the un-clobbered value.
    pub(crate) fn collect_addr_terms(
        res: &victory_shader::resource::Resources,
    ) -> victory_spirv::det::HashSet<Value> {
        use victory_shader::resource::{Address, Source};
        let mut out = victory_spirv::det::HashSet::default();
        let mut add = |addr: &Address| {
            if let Some(d) = addr.dynamic {
                out.insert(d);
            }
            if let Some(reg) = addr.register {
                out.insert(reg.lo);
                if let Some(hi) = reg.hi {
                    out.insert(hi);
                }
            }
        };
        for (_, addr) in &res.scalar {
            add(addr);
        }
        for desc in &res.descriptors {
            for leaf in desc.source.leaves() {
                if let Source::Built { address, .. } = leaf {
                    add(address);
                }
            }
        }
        out
    }

    /// Allocates and zero-initialises a dedicated function variable for each
    /// tracked address term in deterministic order (called in the entry block).
    pub(crate) fn init_addr_vars(&mut self, b: &mut Builder) {
        if self.addr_terms.is_empty() {
            return;
        }
        let mut terms: Vec<Value> = self.addr_terms.iter().copied().collect();
        terms.sort_by_key(|v| v.0);
        let zero = b.constant_i32(0);
        for value in terms {
            let var = self.new_variable(b, self.types.i32_);
            b.store(var, zero);
            self.addr_vars.insert(value, var);
        }
    }

    /// Snapshots any newly written tracked address term from its physical
    /// register into its dedicated SSA snapshot variable.
    pub(crate) fn capture_addr_terms(&mut self, b: &mut Builder, writes: &[(Reg, Value)]) {
        for &(_, value) in writes {
            let Some(&var) = self.addr_vars.get(&value) else {
                continue;
            };
            if let Some(bits) = self.load_i32(b, value) {
                b.store(var, bits);
            }
        }
    }

    /// Loads a tracked address term from its un-clobbered snapshot variable
    /// (falling back to the physical register for any untracked value).
    pub(crate) fn load_addr_term(&mut self, b: &mut Builder, value: Value) -> Option<Id> {
        if let Some(&var) = self.addr_vars.get(&value) {
            return Some(b.load(self.types.i32_, var));
        }
        self.load_i32(b, value)
    }
}
