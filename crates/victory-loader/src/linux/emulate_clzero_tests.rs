use super::*;
use std::sync::atomic::Ordering::Relaxed;

const JB: [u8; 12] = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4];
const JBE: [u8; 12] = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x76, 0xf4];

#[test]
fn clzero_loop_matches_jb_and_jbe() {
    let jb = clzero_loop(&JB).expect("jb loop");
    assert_eq!((jb.limit, jb.inclusive, jb.len), (10, false, 12));
    // clzero; add rax, 0x40; cmp rax, rdx; jbe top
    let jbe = clzero_loop(&[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x76, 0xf4]).expect("jbe loop");
    assert_eq!((jbe.limit, jbe.inclusive, jbe.len), (2, true, 12));
    // wrong jump target
    let mut wrong = JB;
    wrong[11] = 0xf0;
    assert!(clzero_loop(&wrong).is_none());
}

/// The loop as the CPU runs it (a test oracle for [`passes`]): the pass count and the final `rax`.
fn run_loop(mut rax: u64, limit: u64, inclusive: bool) -> u64 {
    let mut n = 0;
    loop {
        n += 1;
        rax = rax.wrapping_add(64);
        let again = if inclusive { rax <= limit } else { rax < limit };
        if !again {
            return n;
        }
    }
}

#[test]
fn passes_are_what_the_loop_runs() {
    let starts = [0u64, 64, 5, 63, 128, 4096, 1 << 20];
    let limits = [0u64, 1, 63, 64, 65, 127, 128, 129, 192, 200, 4096, 4097, 1 << 20, (1 << 20) + 70];
    for &rax in &starts {
        for &limit in &limits {
            for inclusive in [false, true] {
                assert_eq!(
                    passes(rax, limit, inclusive),
                    run_loop(rax, limit, inclusive),
                    "rax {rax} limit {limit} inclusive {inclusive}"
                );
            }
        }
    }
}

#[repr(align(64))]
struct Buf([u8; 512]);

/// A fresh page of code holding `bytes` at `offset`, then a `ret`, read + execute as title code is.
fn code_page(bytes: &[u8], offset: usize) -> usize {
    // SAFETY: a fresh anonymous mapping we fill and then protect.
    unsafe {
        let page = libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert_ne!(page, libc::MAP_FAILED);
        let at = (page as *mut u8).add(offset);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
        *at.add(bytes.len()) = 0xc3;
        assert_eq!(libc::mprotect(page, 4096, libc::PROT_READ | libc::PROT_EXEC), 0);
        super::super::emulate_patch::note_code(page as usize, page as usize + 4096);
        page as usize + offset
    }
}

/// Runs the code at `at` with `rax` and `r10` as given: the final `rax` and whether CF was set.
fn call(at: usize, rax: usize, r10: usize) -> (usize, bool) {
    let out: usize;
    let cf: usize;
    // SAFETY: `at` is a loop that zeroes inside the caller's buffer and returns.
    unsafe {
        std::arch::asm!(
            "call {f}",
            "setb r11b",
            "movzx r11d, r11b",
            f = in(reg) at,
            lateout("r11") cf,
            inout("rax") rax => out,
            in("r10") r10,
            in("rdx") r10,
            clobber_abi("C"),
        );
    }
    (out, cf != 0)
}

#[test]
fn a_loop_is_emulated_once_then_runs_as_plain_stores() {
    super::super::signals::install();
    let at = code_page(&JB, 0x20);
    let mut buf = Buf([0xaa; 512]);
    let start = buf.0.as_mut_ptr() as usize;
    let before = (EMULATED.load(Relaxed), PATCHED.load(Relaxed));

    // First pass: a `#UD`, the loop zeroed whole, the loop replaced.
    assert_eq!(call(at, start + 64, start + 256), (start + 256, false));
    assert!(buf.0[..64].iter().all(|&b| b == 0xaa));
    assert!(buf.0[64..256].iter().all(|&b| b == 0));
    assert!(buf.0[256..].iter().all(|&b| b == 0xaa));
    assert_eq!(EMULATED.load(Relaxed), before.0 + 1);
    assert_eq!(PATCHED.load(Relaxed), before.1 + 1);
    assert_eq!(unsafe { *(at as *const u8) }, 0xe9, "the loop starts with a jump now");
    assert!(super::super::emulate_patch::is_patched(at));

    // Again: no `#UD`, the same result, flags as the `cmp` leaves them.
    buf.0.fill(0xaa);
    assert_eq!(call(at, start + 128, start + 320), (start + 320, false));
    assert!(buf.0[..128].iter().all(|&b| b == 0xaa));
    assert!(buf.0[128..320].iter().all(|&b| b == 0));
    assert!(buf.0[320..].iter().all(|&b| b == 0xaa));
    // A limit at or below `rax`: one pass, CF clear.
    buf.0.fill(0xaa);
    assert_eq!(call(at, start + 64, start + 64), (start + 128, false));
    assert!(buf.0[64..128].iter().all(|&b| b == 0));
    assert!(buf.0[..64].iter().all(|&b| b == 0xaa) && buf.0[128..].iter().all(|&b| b == 0xaa));
    // A limit not a multiple of 64 away: the last line is zeroed too.
    buf.0.fill(0xaa);
    assert_eq!(call(at, start, start + 70), (start + 128, false));
    assert!(buf.0[..128].iter().all(|&b| b == 0) && buf.0[128..].iter().all(|&b| b == 0xaa));
    assert_eq!(EMULATED.load(Relaxed), before.0 + 1, "no more `#UD` after the replacement");

    // A `rax` that is not at a line start goes to the loop kept in the stub: emulated, same as before.
    buf.0.fill(0xaa);
    assert_eq!(call(at, start + 69, start + 200), (start + 69 + 192, false));
    assert!(buf.0[..64].iter().all(|&b| b == 0xaa));
    assert!(buf.0[64..64 + 192].iter().all(|&b| b == 0) && buf.0[256..].iter().all(|&b| b == 0xaa));
    assert_eq!(EMULATED.load(Relaxed), before.0 + 2);
}

#[test]
fn a_jbe_loop_is_replaced_with_its_own_jump() {
    super::super::signals::install();
    let at = code_page(&JBE, 0x30);
    let mut buf = Buf([0xaa; 512]);
    let start = buf.0.as_mut_ptr() as usize;
    // rax == limit: the inclusive loop runs once more after it.
    assert_eq!(call(at, start + 64, start + 128), (start + 192, false));
    assert!(buf.0[64..192].iter().all(|&b| b == 0));
    buf.0.fill(0xaa);
    assert_eq!(call(at, start + 64, start + 128), (start + 192, false));
    assert!(buf.0[..64].iter().all(|&b| b == 0xaa));
    assert!(buf.0[64..192].iter().all(|&b| b == 0));
    assert!(buf.0[192..].iter().all(|&b| b == 0xaa));
}

#[test]
fn a_loop_that_cannot_be_replaced_stays_emulated() {
    super::super::signals::install();
    // The five bytes of the jump would cross 16 aligned bytes.
    let at = code_page(&JB, 0x0c);
    let mut buf = Buf([0xaa; 512]);
    let start = buf.0.as_mut_ptr() as usize;
    let refused = REFUSED.load(Relaxed);
    assert_eq!(call(at, start, start + 128), (start + 128, false));
    assert_eq!(call(at, start, start + 128), (start + 128, false));
    assert_eq!(unsafe { *(at as *const u8) }, 0x0f);
    assert_eq!(REFUSED.load(Relaxed), refused + 1, "tried once");
}

#[test]
fn a_ud_at_a_replaced_loop_runs_it_again() {
    super::super::signals::install();
    let at = code_page(&JB, 0x40);
    let mut buf = Buf([0xaa; 512]);
    let start = buf.0.as_mut_ptr() as usize;
    assert_eq!(call(at, start, start + 64), (start + 64, false));
    assert!(super::super::emulate_patch::is_patched(at));
    // A thread that fetched the old bytes: its `#UD` finds the jump and changes nothing.
    // SAFETY: a zeroed `ucontext_t` with `rip` at readable code.
    let (took, rip) = unsafe {
        let mut uc: libc::ucontext_t = std::mem::zeroed();
        uc.uc_mcontext.gregs[libc::REG_RIP as usize] = at as i64;
        let took = super::super::emulate::emulate_amd_only(&mut uc);
        (took, uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize)
    };
    assert!(took);
    assert_eq!(rip, at);
    assert!(STALE.load(Relaxed) >= 1);
}
