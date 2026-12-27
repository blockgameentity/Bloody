//! Safe wrapper of `blood/kernels/spirv_dce.blood`: which pure instructions of a SPIR-V module nothing uses.

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_spirv_dce_mark(
        words: *const u32,
        words_len: usize,
        classes: *const u32,
        classes_len: usize,
        state: *mut u64,
        state_len: usize,
        queue: *mut u32,
        queue_len: usize,
    ) -> u64;
}

/// Entries of a class table: an opcode's own, the last for every opcode past it.
pub const CLASSES: usize = 8192;

/// The word offsets of the dead instructions of `words`, in no order, in `queue[..n]`. `state` must be zeroed and as
/// long as the module has ids, `queue` no shorter. `None` = the kernel does not take this module.
///
/// # Panics
/// If `queue` is shorter than `state`.
#[inline]
pub fn mark(words: &[u32], classes: &[u32; CLASSES], state: &mut [u64], queue: &mut [u32]) -> Option<usize> {
    assert!(queue.len() >= state.len());
    // SAFETY: live slices with their lengths, the two outputs exclusive and apart from the inputs.
    let n = unsafe {
        victory_blood_spirv_dce_mark(
            words.as_ptr(),
            words.len(),
            classes.as_ptr(),
            classes.len(),
            state.as_mut_ptr(),
            state.len(),
            queue.as_mut_ptr(),
            queue.len(),
        )
    };
    (n != u64::MAX).then_some(n as usize)
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// `bytes` as words, if they are whole and lie on a word boundary (the allocator's always do).
pub fn words(bytes: &[u8]) -> Option<&[u32]> {
    // SAFETY: every bit pattern is a `u32`.
    let (head, words, tail) = unsafe { bytes.align_to::<u32>() };
    (head.is_empty() && tail.is_empty()).then_some(words)
}
