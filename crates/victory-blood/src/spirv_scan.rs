//! Safe wrapper of `blood/kernels/spirv_scan.blood`: the instruction list of a SPIR-V module in one walk.

use std::mem::MaybeUninit;

unsafe extern "C" {
    fn victory_blood_spirv_index(module: *const u32, module_len: usize, out: *mut u64, out_len: usize) -> u64;
    fn victory_blood_spirv_insts(
        module: *const u32,
        module_len: usize,
        out: *mut Inst,
        out_len: usize,
        base: u64,
    ) -> u64;
}

/// One instruction; `at` is the address of its first operand, `len` the operands' bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub at: u64,
    pub len: u64,
    pub op: u32,
    pub head: u32,
}

/// Writes `word offset << 32 | first word` an instruction and returns the part of `out` written. `None` if
/// `module` is no SPIR-V module, or has more instructions than `out` has room for.
#[inline]
pub fn index<'a>(module: &[u32], out: &'a mut [MaybeUninit<u64>]) -> Option<&'a [u64]> {
    // SAFETY: live slices with their lengths; the kernel only writes `out`.
    let n = unsafe { victory_blood_spirv_index(module.as_ptr(), module.len(), out.as_mut_ptr().cast(), out.len()) };
    // SAFETY: the kernel wrote the first `n` entries.
    (n != u64::MAX).then(|| unsafe { std::slice::from_raw_parts(out.as_ptr().cast(), n as usize) })
}

/// [`index`] with whole records.
#[inline]
pub fn insts<'a>(module: &[u32], out: &'a mut [MaybeUninit<Inst>]) -> Option<&'a [Inst]> {
    let base = module.as_ptr().expose_provenance() as u64;
    // SAFETY: as in `index`.
    let n =
        unsafe { victory_blood_spirv_insts(module.as_ptr(), module.len(), out.as_mut_ptr().cast(), out.len(), base) };
    // SAFETY: as in `index`.
    (n != u64::MAX).then(|| unsafe { std::slice::from_raw_parts(out.as_ptr().cast(), n as usize) })
}
