//! Patches that shorten the title's boot (game_scarlett_master.exe 1.0.2.1),
//! applied at load like [`crate::frame_rate`]'s: each site's bytes are
//! compared first by their length and XXH3-128 hash (no bytes of the title
//! are kept here), and a site whose bytes differ is left alone and said so.
//!
//! The first two hand work the title does slowly to a host function, through
//! a jump written over its code; what the title does with the result is
//! unchanged.
//!
//! - [`pairs`]: +0x2473e20's O(N² M²) page-overlap pass (0.85 s of one guest
//!   thread before the loading screen), answered from an index.
//! - [`frame_sync`]: title-main's 100 ms wait each frame for a consumer that
//!   is parked while the loading screen is up (1.1 s from the last loading
//!   texture to the prompt, 8 frames of 133 ms).
//! - `loading-sleep`: the loading state's loop (+0x21b7070) sleeps 33 ms
//!   between ticks (`Sleep(0x21)` at +0x21b709b); 1 ms here. What it waits
//!   for is other threads' work, polled once a tick, and the loading
//!   screen is drawn by the render side, not by this loop: 17 ticks, 0.56 s
//!   of sleeping, before the prompt. (The loop after loading, +0x21b7140,
//!   is bounded by time on `QueryPerformanceCounter` and keeps its 33 ms.)
//!
//! `VICTORY_BOOT_PATCHES=0` leaves the title as it is; `=pairs` or
//! `=frame-sync,loading-sleep` applies only those. `VICTORY_BOOT_PATCH_CHECK=1` also
//! runs the title's own pairwise test beside the index and logs any
//! difference ([`pairs::CHECK`]).

pub mod frame_sync;
pub mod pairs;

/// A site: where, how many bytes are replaced, their hash, and what goes there.
pub struct Site {
    pub name: &'static str,
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
    pub code: fn(usize) -> Vec<u8>,
}

/// +0x5ab1460, the whole of the 40-byte function: `mov rax, wait ; jmp rax`,
/// so the host function returns to the title's caller.
fn frame_sync_code(_at: usize) -> Vec<u8> {
    jump_to(frame_sync::wait as *const () as usize)
}

/// `mov rax, target ; jmp rax`.
fn jump_to(target: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0xb8];
    code.extend_from_slice(&(target as u64).to_le_bytes());
    code.extend_from_slice(&[0xff, 0xe0]);
    code
}

/// +0x24741f2..+0x24742b5, the loop over `j > i`. `rax` is `i`, `edx` the
/// count listed so far, `r15` the entries, `rbp` the frame; `rsi` and
/// `[rbp+8]` are set as the title sets them before the loop, the host
/// function is called with the stack as the title's own call at +0x24742bf
/// has it (16-byte aligned, 32 bytes of shadow space), and the title's call
/// at +0x24742b5 follows with `edx` the new count.
fn pairs_code(_at: usize) -> Vec<u8> {
    const BACK: usize = 0x24742b5 - 0x24741f2;
    let mut code = vec![
        0x48, 0x8d, 0x0c, 0x40, // lea rcx, [rax+rax*2]
        0x48, 0x8d, 0x70, 0x01, // lea rsi, [rax+1]
        0x49, 0x8d, 0x0c, 0xcf, // lea rcx, [r15+rcx*8]
        0x48, 0x89, 0x4d, 0x08, // mov [rbp+8], rcx
        0x41, 0x89, 0xd0, // mov r8d, edx       (count)
        0x48, 0x89, 0xc2, // mov rdx, rax       (i)
        0x48, 0x89, 0xe9, // mov rcx, rbp       (frame)
        0x4d, 0x89, 0xf9, // mov r9, r15        (entries)
        0x48, 0x83, 0xec, 0x20, // sub rsp, 0x20
        0x48, 0xb8, // mov rax, imm64
    ];
    code.extend_from_slice(&(pairs::after as *const () as u64).to_le_bytes());
    code.extend_from_slice(&[
        0xff, 0xd0, // call rax
        0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
        0x89, 0xc2, // mov edx, eax
        0xe9, // jmp rel32 -> +0x24742b5
    ]);
    // The jump is relative to the end of its own 4-byte operand, and lands
    // BACK bytes after the site's start.
    let rel = BACK as i64 - (code.len() + 4) as i64;
    code.extend_from_slice(&(rel as i32).to_le_bytes());
    code
}

/// +0x21b709b: `mov ecx, 1` in place of `mov ecx, 0x21`, then the title's own
/// call of its `Sleep` thunk (+0x92eca0), re-made: both RVAs are the image's,
/// so the call's displacement is the same wherever the image is.
fn loading_sleep_code(_at: usize) -> Vec<u8> {
    const CALL_END: i64 = 0x21b70a5;
    const SLEEP: i64 = 0x92eca0;
    let mut code = vec![0xb9, 0x01, 0x00, 0x00, 0x00, 0xe8];
    code.extend_from_slice(&((SLEEP - CALL_END) as i32).to_le_bytes());
    code
}

/// The sites.
pub const SITES: [Site; 3] = [
    Site {
        name: "pairs",
        at: 0x24741f2,
        len: 0xc3,
        hash: "84fd079033582903aa0a4973f2f64cf7",
        code: pairs_code,
    },
    Site {
        name: "frame-sync",
        at: 0x5ab1460,
        len: 0x28,
        hash: "842babc9ce2d0c0aa9f7ea8def691061",
        code: frame_sync_code,
    },
    Site {
        name: "loading-sleep",
        at: 0x21b709b,
        len: 10,
        hash: "029ec25c21ee90ef6b357c93a874bda9",
        code: loading_sleep_code,
    },
];

/// What became of a site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Not asked for (`VICTORY_BOOT_PATCHES`).
    Off,
    /// Its bytes are not the ones expected: left alone. What they hash to.
    Differs(String),
    Failed(&'static str),
}

/// Whether `VICTORY_BOOT_PATCHES` (`spec`) asks for the site `name`.
pub fn wanted(spec: Option<&str>, name: &str) -> bool {
    match spec.map(str::trim) {
        None | Some("") | Some("1") | Some("on") | Some("all") => true,
        Some("0") | Some("off") | Some("none") => false,
        Some(list) => list.split(',').any(|one| one.trim() == name),
    }
}

/// Writes `site`'s code over the title's, if the bytes there are the ones expected. Every byte of
/// the site is written: what the code leaves is int3, so nothing of the title's is left to fall into.
///
/// # Safety
/// The image of `size` bytes stays mapped at `base` and no thread runs its code yet.
#[cfg(any(windows, target_os = "linux"))]
pub(crate) unsafe fn patch(base: usize, size: usize, site: &Site) -> Patched {
    let code = (site.code)(base + site.at);
    let mut all = code.clone();
    all.resize(site.len.max(code.len()), 0xcc);
    // SAFETY: the caller's image, mapped for `size` bytes.
    match unsafe { crate::code::matches(base, size, site.at, site.len, site.hash) } {
        Err(crate::code::Mismatch::Outside) => Patched::Failed("outside the image"),
        Err(crate::code::Mismatch::Differs(found)) => Patched::Differs(found),
        Ok(()) if code.len() > site.len => Patched::Failed("the code is longer than the site"),
        // SAFETY: inside the image (checked above); nothing runs it yet.
        Ok(()) => match unsafe { crate::code::write(base + site.at, &all) } {
            Ok(()) => Patched::Done,
            Err(why) => Patched::Failed(why),
        },
    }
}

/// Applies each of `sites` the environment asks for to the image of `size`
/// bytes at `base`. What became of each, said in the log too.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(any(windows, target_os = "linux"))]
pub unsafe fn apply(base: usize, size: usize, sites: &[Site]) -> Vec<Patched> {
    let spec = std::env::var("VICTORY_BOOT_PATCHES").ok();
    frame_sync::BASE.store(base, std::sync::atomic::Ordering::Release);
    if std::env::var("VICTORY_BOOT_PATCH_CHECK").as_deref() == Ok("1") {
        pairs::CHECK.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    sites
        .iter()
        .map(|site| {
            let done = if wanted(spec.as_deref(), site.name) {
                // SAFETY: the caller's image, which nothing runs yet.
                unsafe { patch(base, size, site) }
            } else {
                Patched::Off
            };
            let at = format_args!("{:#x}", site.at);
            match &done {
                Patched::Done => tracing::info!(site = %at, name = site.name, "boot patch applied"),
                Patched::Off => tracing::info!(site = %at, name = site.name, "boot patch not asked for (VICTORY_BOOT_PATCHES)"),
                Patched::Differs(found) => tracing::warn!(site = %at, name = site.name, found = %found, "boot patch not applied: the title's bytes there are not the ones expected (another build?)"),
                Patched::Failed(why) => tracing::warn!(site = %at, name = site.name, why, "boot patch not applied"),
            }
            done
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_codes_fit_their_sites_and_jump_where_they_should() {
        for site in &SITES {
            let code = (site.code)(0x1_4000_0000 + site.at);
            assert!(
                code.len() <= site.len,
                "{}: {} bytes in {}",
                site.name,
                code.len(),
                site.len
            );
        }
        // The pairs code ends in a jump to +0x24742b5.
        let at = 0x1_4000_0000 + 0x24741f2;
        let code = pairs_code(at);
        let rel = i32::from_le_bytes(code[code.len() - 4..].try_into().unwrap()) as i64;
        assert_eq!((at + code.len()) as i64 + rel, 0x1_4000_0000 + 0x24742b5);
        assert_eq!(code[code.len() - 5], 0xe9);
        // The loading sleep still calls the title's Sleep thunk, for 1 ms.
        let code = loading_sleep_code(0);
        let rel = i32::from_le_bytes(code[6..10].try_into().unwrap()) as i64;
        assert_eq!(0x21b709b + 10 + rel, 0x92eca0);
        assert_eq!(code[..5], [0xb9, 1, 0, 0, 0]);
    }

    #[test]
    fn the_switch() {
        assert!(wanted(None, "pairs"));
        assert!(wanted(Some("1"), "frame-sync"));
        assert!(!wanted(Some("0"), "pairs"));
        assert!(wanted(Some("pairs"), "pairs"));
        assert!(!wanted(Some("pairs"), "frame-sync"));
        assert!(wanted(Some("frame-sync, pairs"), "frame-sync"));
    }
}
