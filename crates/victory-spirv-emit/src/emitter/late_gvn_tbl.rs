//! Zero-allocation-per-instruction scoped expression hash table for [`super`], `mesh_opt_v2`, and `read_load_cse`.

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
pub(in crate::emitter) fn expr_hash(op: u32, ty: u32, dec: u8, args: &[u32]) -> u64 {
    let mut h = (op as u64).wrapping_mul(FX_K);
    h = (h.rotate_left(5) ^ (ty as u64)).wrapping_mul(FX_K);
    h = (h.rotate_left(5) ^ (dec as u64)).wrapping_mul(FX_K);
    for &a in args {
        h = (h.rotate_left(5) ^ (a as u64)).wrapping_mul(FX_K);
    }
    h
}

pub(in crate::emitter) struct ExprEntry {
    hash: u64,
    op: u32,
    ty: u32,
    dec: u8,
    args_off: u32,
    args_len: u16,
    val: u32,
    bucket: u32,
    next: u32,
}

/// Zero-allocation-per-instruction scoped hash table with O(1) LIFO undo.
pub(in crate::emitter) struct ExprTable {
    buckets: Vec<u32>,
    entries: Vec<ExprEntry>,
    pub(in crate::emitter) args_pool: Vec<u32>,
}

impl ExprTable {
    pub(in crate::emitter) fn with_capacity(cap_entries: usize) -> Self {
        let nb = (cap_entries.max(32).saturating_mul(2)).next_power_of_two();
        Self {
            buckets: vec![u32::MAX; nb],
            entries: Vec::with_capacity(cap_entries.max(32)),
            args_pool: Vec::with_capacity(cap_entries.max(32).saturating_mul(3)),
        }
    }

    #[inline]
    pub(in crate::emitter) fn mark(&self) -> (usize, usize) {
        (self.entries.len(), self.args_pool.len())
    }

    #[inline]
    pub(in crate::emitter) fn pop_to(&mut self, mark: (usize, usize)) {
        while self.entries.len() > mark.0 {
            let e = self.entries.pop().unwrap();
            self.buckets[e.bucket as usize] = e.next;
        }
        self.args_pool.truncate(mark.1);
    }

    #[inline]
    pub(in crate::emitter) fn find_pooled(&self, hash: u64, op: u32, ty: u32, dec: u8, off: usize, len: usize) -> Option<u32> {
        let b = (hash as usize) & (self.buckets.len() - 1);
        let mut idx = self.buckets[b];
        let want = &self.args_pool[off..off + len];
        while idx != u32::MAX {
            let e = &self.entries[idx as usize];
            if e.hash == hash && e.op == op && e.ty == ty && e.dec == dec && e.args_len as usize == len {
                let eo = e.args_off as usize;
                if &self.args_pool[eo..eo + len] == want {
                    return Some(e.val);
                }
            }
            idx = e.next;
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::emitter) fn insert_pooled(&mut self, hash: u64, op: u32, ty: u32, dec: u8, off: usize, len: usize, val: u32) {
        if (self.entries.len() + 1) * 2 > self.buckets.len() {
            self.grow();
        }
        let b = (hash as usize) & (self.buckets.len() - 1);
        let idx = self.entries.len() as u32;
        self.entries.push(ExprEntry {
            hash,
            op,
            ty,
            dec,
            args_off: off as u32,
            args_len: len as u16,
            val,
            bucket: b as u32,
            next: self.buckets[b],
        });
        self.buckets[b] = idx;
    }

    fn grow(&mut self) {
        let new_len = (self.buckets.len() * 2).max(64);
        self.buckets.clear();
        self.buckets.resize(new_len, u32::MAX);
        let mask = new_len - 1;
        // Ascending order keeps higher entry indices at bucket heads for LIFO pop_to.
        for (i, e) in self.entries.iter_mut().enumerate() {
            let b = (e.hash as usize) & mask;
            e.bucket = b as u32;
            e.next = self.buckets[b];
            self.buckets[b] = i as u32;
        }
    }
}
