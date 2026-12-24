//! `DenormFlushToZero 32` in the test interpreter: while a module that declares it runs, `f32`
//! denormal operands and results of float arithmetic read and write as zero.

thread_local! {
    /// The running module declares `DenormFlushToZero 32` (`prep::Prep::ftz32`).
    static FTZ32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Holds this thread's flush-to-zero setting for one run, restoring the old one when dropped.
pub(crate) struct FtzScope(bool);

impl FtzScope {
    pub(crate) fn enter(on: bool) -> FtzScope {
        FtzScope(FTZ32.replace(on))
    }
}

impl Drop for FtzScope {
    fn drop(&mut self) {
        FTZ32.set(self.0);
    }
}

/// `ARCHDIFF_HOST_FTZ=1`: a host that flushes `f32` denormals whatever the module declares, as the RTX 4090 does
/// in `fma` (`legacy_facts`, "Denormals"). For A/B runs over random data, which is full of denormals.
pub(crate) fn host_flushes() -> bool {
    std::env::var_os("ARCHDIFF_HOST_FTZ").is_some()
}

/// `x`, or the zero of its sign when it is an `f32` denormal and the module flushes them. Applied
/// to the operands and results of float arithmetic, `GLSL.std.450` float ops and compares, as a
/// hardware denormal mode does (AMD `MODE.FP_DENORM`); not to moves, selects, bitcasts, negation
/// or constants, which Vulkan forbids flushing.
pub(crate) fn ftz(x: f32) -> f32 {
    if FTZ32.get() && x != 0.0 && x.abs() < f32::MIN_POSITIVE { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x }
}
