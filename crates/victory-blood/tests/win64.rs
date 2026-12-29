//! Blood functions called the way the title calls: its convention, its threads, its callbacks.
use std::arch::asm;
use victory_blood::win64::*;

const TEXTS: [&str; 9] = [
    "01234567-89ab-cdef-0123-456789ABCDEF",
    "{01234567-89ab-cdef-0123-456789ABCDEF}",
    "0123456789abcdef0123456789abcdef",
    "01234567-89ab-cdef-0123-456789ABCDEF}x",
    "01234567-89ab-cdef-0123-456789ABCDEFx",
    "01234567-89ab-cdef-0123-456789ABCDE",
    "0{1234567-89ab-cdef-0123-456789ABCDEF",
    "g",
    "",
];

fn both(text: &str) -> ((i32, Guid), (i32, Guid), (i32, Guid)) {
    let a: Vec<u8> = text.bytes().chain([0]).collect();
    let w: Vec<u16> = text.encode_utf16().chain([0]).collect();
    let mut out = [Guid::default(); 3];
    // SAFETY: terminated strings and live GUIDs.
    unsafe {
        let r = rust::UuidFromStringA(a.as_ptr(), &mut out[0]);
        let ba = victory_blood64_UuidFromStringA(a.as_ptr(), &mut out[1]);
        let bw = victory_blood64_UuidFromStringW(w.as_ptr(), &mut out[2]);
        ((r, out[0]), (ba, out[1]), (bw, out[2]))
    }
}

#[test]
fn guids_match_rust() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut good = 0;
    for i in 0..200_000 {
        let mut text = TEXTS[i % TEXTS.len()].to_owned();
        if i >= TEXTS.len() && !text.is_empty() {
            for _ in 0..next(3) {
                let at = next(text.len() as u64) as usize;
                let c = b"0123456789abcdefABCDEF-{}gG "[next(28) as usize] as char;
                text.replace_range(at..=at, c.encode_utf8(&mut [0; 4]));
            }
        }
        let (r, a, w) = both(&text);
        assert_eq!((r, r), (a, w), "{text:?}");
        good += usize::from(r.0 == 0);
    }
    assert!((20_000..180_000).contains(&good), "{good} of 200000 are GUIDs");
    // SAFETY: null is what is asked about.
    unsafe {
        assert_eq!(victory_blood64_UuidFromStringA(std::ptr::null(), &mut Guid::default()), 1705);
        assert_eq!(victory_blood64_UuidFromStringA(c"0".as_ptr().cast(), std::ptr::null_mut()), 1705);
    }
}

#[test]
fn nine_mixed_arguments_arrive() {
    // SAFETY: plain numbers.
    let got = unsafe { victory_blood64_nine(1, 0.5, -3, 0.25, 1 << 33, -2.0, 65535, 1.5, -(1 << 40)) };
    let want = 1.0 + 1.0 - 9.0 + 1.25 + 7.0 * 2f64.powi(33) - 22.0 + 13.0 * 65535.0 + 25.5 - 19.0 * 2f64.powi(40);
    assert_eq!(got, want);
}

/// Writes over what the title may lose in a call, and calls Blood again.
unsafe extern "win64" fn visit(context: u64, index: u32, half: f64) -> u64 {
    assert_eq!(half, f64::from(index) / 2.0);
    let mut out = 0;
    let items = [context, 7].map(|x| x as u32);
    // SAFETY: a live array; index 2 and up trap inside this nested call.
    let ok = unsafe { victory_blood64_item(items.as_ptr(), 2, index, &mut out) };
    assert_eq!(ok, if index < 2 { 0 } else { E_UNEXPECTED });
    context + u64::from(index) + u64::from(out)
}

#[test]
fn blood_calls_the_title_which_calls_blood() {
    // SAFETY: `visit` takes any context.
    let got = unsafe { victory_blood64_each(visit, 100, 10) };
    assert_eq!(got, 1000 + 45 + 107);
}

#[test]
fn a_trap_is_an_error_and_the_next_call_works() {
    let items = [1u32, 2, 3];
    let mut out = 0;
    // SAFETY: a live array and its length.
    unsafe {
        for _ in 0..1000 {
            assert_eq!(victory_blood64_item(items.as_ptr(), 3, 3, &mut out), E_UNEXPECTED);
            assert_eq!(victory_blood64_item(items.as_ptr(), 3, 2, &mut out), 0);
            assert_eq!(std::mem::take(&mut out), 3);
        }
    }
}

/// The title's compiler keeps values in rbx, rbp, rdi, rsi, r12 to r15 and xmm6 to xmm15 across a
/// call. Both directions and a trap are inside this one.
#[test]
fn the_registers_the_title_keeps_survive() {
    let floats: [[u64; 2]; 10] = std::array::from_fn(|i| [0x1111 * (i as u64 + 1), !(i as u64)]);
    let mut after = [[0u64; 2]; 10];
    let ints: [u64; 6] = [11, 22, 33, 44, 55, 66];
    let mut kept = [0u64; 6];
    // SAFETY: a call with 32 bytes of shadow space on an aligned stack; every register it writes is declared.
    unsafe {
        asm!(
            "push rbx", "push rbp", "mov rbp, rsp", "sub rsp, 256", "and rsp, -16",
            "mov [rsp + 64], r8", "mov [rsp + 72], r9", "mov [rsp + 80], rcx",
            "movups xmm6, [rax]", "movups xmm7, [rax + 16]", "movups xmm8, [rax + 32]", "movups xmm9, [rax + 48]",
            "movups xmm10, [rax + 64]", "movups xmm11, [rax + 80]", "movups xmm12, [rax + 96]",
            "movups xmm13, [rax + 112]", "movups xmm14, [rax + 128]", "movups xmm15, [rax + 144]",
            "mov rbx, 11", "mov rdi, 22", "mov rsi, 33", "mov r12, 44", "mov r13, 55", "mov r14, 66",
            "mov rcx, r10", "mov rdx, 100", "mov r8d, 10", "call r11",
            "mov r8, [rsp + 64]", "mov r9, [rsp + 72]",
            "movups [r8], xmm6", "movups [r8 + 16], xmm7", "movups [r8 + 32], xmm8", "movups [r8 + 48], xmm9",
            "movups [r8 + 64], xmm10", "movups [r8 + 80], xmm11", "movups [r8 + 96], xmm12",
            "movups [r8 + 112], xmm13", "movups [r8 + 128], xmm14", "movups [r8 + 144], xmm15",
            "mov [r9], rbx", "mov [r9 + 8], rdi", "mov [r9 + 16], rsi", "mov [r9 + 24], r12", "mov [r9 + 32], r13",
            "mov [r9 + 40], r14",
            "mov rsp, rbp", "pop rbp", "pop rbx",
            inout("rax") floats.as_ptr() => _, inout("r8") after.as_mut_ptr() => _,
            inout("r9") kept.as_mut_ptr() => _, inout("r10") visit as Visit => _,
            inout("r11") victory_blood64_each as *const () => _,
            out("rcx") _, out("rdx") _, out("rdi") _, out("rsi") _, out("r12") _, out("r13") _, out("r14") _,
            out("xmm6") _, out("xmm7") _, out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _,
            out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _,
            clobber_abi("sysv64"),
        );
    }
    assert_eq!(after, floats);
    assert_eq!(kept, ints);
}

/// The title's threads are not Blood's: a small stack, and a GS base that is the thread block.
#[cfg(target_os = "linux")]
#[test]
fn the_titles_threads_can_call() {
    std::thread::scope(|s| {
        for t in 0..16u64 {
            std::thread::Builder::new()
                .stack_size(64 << 10)
                .spawn_scoped(s, move || {
                    let block = [t; 512];
                    let set = |base: u64| {
                        // SAFETY: nothing of ours reads GS on Linux x86-64.
                        assert_eq!(unsafe { libc::syscall(libc::SYS_arch_prctl, 0x1001, base) }, 0);
                    };
                    set(block.as_ptr() as u64);
                    for i in 0..20_000 {
                        let (r, a, w) = both(TEXTS[i % TEXTS.len()]);
                        assert_eq!((r, r), (a, w));
                        // SAFETY: as above.
                        assert_eq!(unsafe { victory_blood64_each(visit, t, 5) }, 5 * t + 10 + (t & 0xffff_ffff) + 7);
                    }
                    let base: u64;
                    // SAFETY: GS points at `block`.
                    unsafe { asm!("mov {}, gs:[8]", out(reg) base) };
                    assert_eq!(base, t);
                    set(0);
                })
                .unwrap();
        }
    });
}
