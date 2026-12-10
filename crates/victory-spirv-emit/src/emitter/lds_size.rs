//! The declared size of the `Workgroup` LDS array (`VICTORY_LDS_EXACT`).

use super::memory::LDS_DWORDS;

/// `VICTORY_LDS_EXACT` (ON by default since ab5, 2026-12-10; `=0` = the old 64 KiB): declare the `Workgroup` array at the
/// size the program's own header asks for (compute `rsrc2` LDS_SIZE, mesh
/// `lds_bytes`) instead of the console's 64 KiB maximum, and behave as the
/// console does past it: a read returns 0, a write is dropped (`lds_access`
/// redirects it to one spare dword that no read ever sees). A 64 KiB
/// `Workgroup` variable leaves an SM room for one workgroup (Ada: 100 KiB of
/// shared memory per SM), so a 64-thread compute group runs with 2 resident
/// warps and nothing hides memory latency.
/// Measured live (ab5, `--ab-live`, 150 s): GPU 527.6 -> 354.0 ms/frame (-33%), TAA2 16.3 -> 2.43
/// ms/bind, TemporalResolve1/2 16.4/15.9 -> 1.78/2.25, ReconstructRaymarch 26.1 -> 7.6; earlier
/// replay of wcap-10: 0 px changed. Pascal needs it (a 64 KiB array is over its 48 KiB).
pub(crate) fn lds_exact() -> bool {
    std::env::var_os("VICTORY_LDS_EXACT").is_none_or(|v| v != "0")
}

/// The allocated LDS in dwords when the switch is on and the header names a
/// size; `None` keeps the 64 KiB array and no bounds check.
pub(crate) fn lds_bound(program: &victory_shader::native::NativeProgram) -> Option<u32> {
    use victory_shader::native::StageIo;
    if !lds_exact() {
        return None;
    }
    let bytes = match &program.io {
        StageIo::Cs(cs) => cs.lds_bytes(),
        StageIo::Ms(ms) => ms.lds_bytes,
        _ => 0,
    };
    (bytes != 0).then(|| (bytes / 4).min(LDS_DWORDS))
}

/// The declared array length in dwords: the allocation plus the spare dword
/// out-of-range writes land on, or the 64 KiB maximum.
pub(crate) fn lds_dwords_for(program: &victory_shader::native::NativeProgram) -> u32 {
    lds_bound(program).map_or(LDS_DWORDS, |n| n + 1)
}
