//! Diagnostics of the wait objects: which title routine is waiting, and who
//! signals a handle (`VICTORY_WATCH_HANDLE`).

use parking_lot::Mutex;

/// The innermost *title* frame on this thread's stack: which of the title's
/// routines is waiting.
///
/// Neither unwinder can answer it. The guest walker reads the title's
/// `.pdata` and stops at the first frame in our code; the host walker carries
/// DWARF and stops at the title's. So the stack between here and the title's
/// frame is scanned for a word that names the title's image -- the same shape
/// as the `_exit` capture stub's scan, narrowed to words `locate` can name.
#[inline(never)]
/// `VICTORY_WATCH_HANDLE=<hex>[,<hex>...]`: a signal on one of these handles
/// is logged with the thread and the title frame that sent it (who is meant
/// to wake a thread that waits forever).
pub(super) fn watched(handle: usize, what: &str) {
    static LIST: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    // `VICTORY_WATCH_HANDLE=all`: the first few signals on *every* handle
    // (who signals what, without knowing the handle first).
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_WATCH_HANDLE")
            .map(|v| {
                v.split(',')
                    .filter_map(|p| usize::from_str_radix(p.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            })
            .unwrap_or_default()
    });
    let all = *ALL.get_or_init(|| std::env::var("VICTORY_WATCH_HANDLE").is_ok_and(|v| v.trim() == "all"));
    let wanted = if all {
        let mut seen = SEEN.lock();
        match seen.iter_mut().find(|(h, _)| *h == handle) {
            Some((_, n)) if *n >= 3 => false,
            Some((_, n)) => {
                *n += 1;
                true
            }
            None => {
                seen.push((handle, 1));
                true
            }
        }
    } else {
        list.contains(&handle)
    };
    if wanted {
        let thread = std::thread::current();
        tracing::info!(
            "{what}({handle:#x}) by {} in {}",
            thread.name().unwrap_or("unnamed"),
            title_frame()
        );
    }
}

pub(super) fn title_frame() -> String {
    let mut here = 0usize;
    // SAFETY: reads this thread's own stack pointer; nothing is written.
    unsafe { std::arch::asm!("mov {}, rsp", out(reg) here, options(nostack, preserves_flags)) };
    // SAFETY: the words above `here` are this thread's own stack, and the
    // scan does not dereference what it finds -- `locate` only maps it.
    let words = unsafe { std::slice::from_raw_parts(here as *const usize, 512) };
    for word in words {
        let found = victory_loader::linux::seh::locate(*word);
        // A `.pdata` function, and not merely an address inside the image:
        // the first version accepted any word the image owned and answered
        // `+0x71bfd00` and `+0x9c3be30`, which `victory inspect` then said
        // were `.data`, unbacked in the file -- pointers in a stack structure,
        // not return addresses. `locate` prints the function only when the
        // exception directory bounds the address, so that phrase is the test.
        if found.starts_with("game_scarlett") && found.contains("(function ") {
            return found;
        }
    }
    "a title frame this scan could not name".to_owned()
}
