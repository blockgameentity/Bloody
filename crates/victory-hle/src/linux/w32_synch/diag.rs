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
                    .filter_map(|p| {
                        usize::from_str_radix(p.trim().trim_start_matches("0x"), 16).ok()
                    })
                    .collect()
            })
            .unwrap_or_default()
    });
    let all =
        *ALL.get_or_init(|| std::env::var("VICTORY_WATCH_HANDLE").is_ok_and(|v| v.trim() == "all"));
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
    // SAFETY: the words above `here` are this thread's own stack; the scan
    // reads the 8 bytes before a word only when `locate` says an image owns it.
    let count = (stack_top().saturating_sub(here) / 8).min(2048);
    let words = unsafe { std::slice::from_raw_parts(here as *const usize, count) };
    let mut frames: Vec<String> = Vec::new();
    for word in words {
        let found = victory_loader::linux::seh::locate(*word);
        // A `.pdata` function, and not merely an address inside the image:
        // the first version accepted any word the image owned and answered
        // `+0x71bfd00` and `+0x9c3be30`, which `victory inspect` then said
        // were `.data`, unbacked in the file -- pointers in a stack structure,
        // not return addresses. `locate` prints the function only when the
        // exception directory bounds the address, so that phrase is the test.
        // Still not enough (a data word inside a `.pdata` range passes, and
        // `+0x9c3bf48` was reported as a caller), so the bytes before it must
        // also end in a call instruction.
        if found.starts_with("game_scarlett") && found.contains("(function ") && after_call(*word) {
            frames.push(found);
            if frames.len() == 4 {
                break;
            }
        }
    }
    let mut raw_tail = String::new();
    // `VICTORY_WAIT_TRACE=raw`: every word of the scan that the image owns, call or not.
    if std::env::var("VICTORY_WAIT_TRACE").is_ok_and(|v| v == "raw") {
        let raw: Vec<String> = words
            .iter()
            .filter(|w| victory_loader::linux::seh::locate(**w).starts_with("game_scarlett"))
            .take(24)
            .map(|w| format!("{:#x}", (*w).wrapping_sub(0x1_4000_0000)))
            .collect();
        raw_tail = format!(" raw[{}]", raw.join(" "));
    }
    let named = match frames.split_first() {
        // The innermost frame in full, then up to three callers as bare offsets.
        Some((first, [])) => first.clone(),
        Some((first, rest)) => {
            let rest: Vec<&str> = rest
                .iter()
                .map(|f| f.split(' ').next().unwrap_or(""))
                .collect();
            format!("{first}, called from {}", rest.join(" < "))
        }
        None => "a title frame this scan could not name".to_owned(),
    };
    named + &raw_tail
}

/// One past the highest address of this thread's own (host) stack, or 0.
fn stack_top() -> usize {
    // SAFETY: queries the calling thread's attributes into locals.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return 0;
        }
        let (mut low, mut size) = (std::ptr::null_mut(), 0);
        libc::pthread_attr_getstack(&attr, &mut low, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        low as usize + size
    }
}

/// Whether the bytes before `ret` are a call: `E8 rel32`, or `FF /2` with a
/// register or a memory operand of up to 6 more bytes.
fn after_call(ret: usize) -> bool {
    // SAFETY: `ret` is inside a loaded image (the caller checked), so the 8
    // bytes before it are mapped.
    let before = unsafe { std::ptr::read_unaligned((ret - 8) as *const u64) };
    let byte = |back: u32| (before >> (8 * (8 - back))) as u8;
    byte(5) == 0xE8
        || [2, 3, 4, 6, 7]
            .iter()
            .any(|&k| byte(k) == 0xFF && byte(k - 1) >> 3 & 7 == 2)
}
