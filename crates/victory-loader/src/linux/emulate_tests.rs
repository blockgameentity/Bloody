use super::*;

#[test]
fn clwb_loops_and_lengths() {
    let a = clwb_loop(&[
        0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3,
    ])
    .expect("rcx loop");
    assert_eq!((a.base, a.limit, a.len), (1, 0, 13));
    let pad = |b: &[u8]| {
        let mut c = [0u8; 15];
        c[..b.len()].copy_from_slice(b);
        c
    };
    assert_eq!(clwb_len(pad(&[0x66, 0x41, 0x0f, 0xae, 0x31])), Some(5));
    assert_eq!(clwb_len(pad(&[0x66, 0x0f, 0xae, 0x38])), None);
}

#[test]
fn amd_only_instructions_execute_on_any_cpu() {
    super::super::signals::install();
    #[repr(align(64))]
    struct Lines([u8; 256]);
    let mut buf = Lines([0xff; 256]);
    let at = buf.0.as_mut_ptr().wrapping_add(5);
    // Single clzero on unaligned pointer inside line 0.
    // SAFETY: zeroes only the 64-byte line containing `at`, inside `buf`.
    unsafe { std::arch::asm!(".byte 0x0f, 0x01, 0xfc", in("rax") at) };
    assert!(buf.0[..64].iter().all(|&b| b == 0));
    assert!(buf.0[64..].iter().all(|&b| b == 0xff));

    // Clzero loop over lines 1..3 (128 bytes), leaving line 3 untouched.
    let start = buf.0.as_mut_ptr().wrapping_add(64);
    let end = buf.0.as_mut_ptr().wrapping_add(192);
    let final_rax: usize;
    // SAFETY: zeroes `[start, end)` inside `buf`.
    unsafe {
        std::arch::asm!(
            "2:",
            ".byte 0x0f, 0x01, 0xfc",
            "add rax, 0x40",
            "cmp rax, r10",
            "jb 2b",
            inout("rax") start => final_rax,
            in("r10") end,
        );
    }
    assert_eq!(final_rax, end as usize);
    assert!(buf.0[..192].iter().all(|&b| b == 0));
    assert!(buf.0[192..].iter().all(|&b| b == 0xff));

    // SSE4a insertq + extrq.
    let out: u64;
    // SAFETY: touches only the named registers.
    unsafe {
        std::arch::asm!(
            "movq xmm0, {a}",
            "movq xmm1, {b}",
            ".byte 0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10",
            "movq {a}, xmm0",
            ".byte 0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14",
            "movq {b}, xmm0",
            a = inout(reg) 0x1111_2222_3333_4444u64 => _,
            b = inout(reg) 0xabcdu64 => out,
            out("xmm0") _,
            out("xmm1") _,
        );
    }
    assert_eq!(out, 0xbc);

    // monitorx / mwaitx.
    // SAFETY: wait hints that write no memory.
    unsafe {
        std::arch::asm!(
            ".byte 0x0f, 0x01, 0xfa",
            ".byte 0x0f, 0x01, 0xfb",
            in("rax") at,
            in("ecx") 0,
            in("edx") 0,
        );
    }
}

#[repr(C, align(64))]
struct FakeXstate {
    fxsave: [u8; 512],
    xstate_bv: u64,
    xcomp_bv: u64,
    reserved: [u8; 48],
}

impl FakeXstate {
    fn new(xmm: &[M128A; 16], xstate_bv: u64) -> Self {
        let mut f = FakeXstate {
            fxsave: [0; 512],
            xstate_bv,
            xcomp_bv: 0,
            reserved: [0; 48],
        };
        // FP_XSTATE_MAGIC1 at FXSAVE offset 464.
        f.fxsave[464..468].copy_from_slice(&0x4650_5853u32.to_le_bytes());
        // SAFETY: XMM0..15 live at FXSAVE offset 160 (256 bytes, 16-byte aligned).
        unsafe {
            std::ptr::copy_nonoverlapping(
                xmm.as_ptr() as *const u8,
                f.fxsave.as_mut_ptr().add(160),
                256,
            );
        }
        f
    }

    fn xmms(&self) -> [M128A; 16] {
        let mut out = [M128A::default(); 16];
        // SAFETY: reads the 16 XMM registers at FXSAVE offset 160.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.fxsave.as_ptr().add(160),
                out.as_mut_ptr() as *mut u8,
                256,
            );
        }
        out
    }
}

fn reg(low: u64, high: u64) -> M128A {
    M128A { low, high }
}

/// Runs `emulate_amd_only` directly against a synthetic `ucontext_t`
/// without executing `code`, so AMD CPUs and CI exercise every emulation
/// branch.
fn emulate(
    code: &[u8],
    setup_gprs: impl FnOnce(&mut libc::ucontext_t),
    xmm: &mut [M128A; 16],
    xstate_bv: &mut u64,
) -> Option<(u64, libc::ucontext_t)> {
    // Fill trailing bytes with `int3` so an over-eager decoder never sees
    // accidental matches.
    let mut bytes = [0xcc_u8; 32];
    bytes[..code.len()].copy_from_slice(code);
    let start = bytes.as_ptr() as u64;
    let mut xstate = FakeXstate::new(xmm, *xstate_bv);
    // SAFETY: zeroed `ucontext_t` is valid; `fpregs` points at our aligned
    // `FakeXstate` for the duration of the call.
    unsafe {
        let mut uc: libc::ucontext_t = std::mem::zeroed();
        uc.uc_mcontext.gregs[libc::REG_RIP as usize] = start as i64;
        uc.uc_mcontext.fpregs = (&raw mut xstate).cast();
        setup_gprs(&mut uc);
        let emulated = emulate_amd_only(&mut uc);
        *xmm = xstate.xmms();
        *xstate_bv = xstate.xstate_bv;
        let advanced =
            (uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64).wrapping_sub(start);
        emulated.then_some((advanced, uc))
    }
}

#[test]
fn emulated_clzero_zeroes_its_line() {
    #[repr(align(64))]
    struct Line([u8; 128]);
    let mut line = Line([0xff; 128]);
    let at = line.0.as_mut_ptr().wrapping_add(5) as u64;
    let mut xmm = [M128A::default(); 16];
    let mut bv = 2;
    let (len, _) = emulate(
        &[0x0f, 0x01, 0xfc],
        |uc| uc.uc_mcontext.gregs[libc::REG_RAX as usize] = at as i64,
        &mut xmm,
        &mut bv,
    )
    .expect("clzero emulated");
    assert_eq!(len, 3);
    assert!(line.0[..64].iter().all(|&b| b == 0));
    assert!(line.0[64..].iter().all(|&b| b == 0xff));
}

#[test]
fn emulated_clzero_loops_jb_and_jbe() {
    #[repr(align(64))]
    struct Buf([u8; 256]);
    let mut buf = Buf([0xaa; 256]);
    let start = buf.0.as_mut_ptr() as u64;
    let mut xmm = [M128A::default(); 16];
    let mut bv = 2;

    // jb: zeroes [0..128), leaves [128..256) untouched, final rax == start + 128.
    let jb_code = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4,
    ];
    let (len, uc) = emulate(
        &jb_code,
        |uc| {
            uc.uc_mcontext.gregs[libc::REG_RAX as usize] = start as i64;
            uc.uc_mcontext.gregs[libc::REG_R10 as usize] = (start + 128) as i64;
        },
        &mut xmm,
        &mut bv,
    )
    .expect("clzero jb loop emulated");
    assert_eq!(len, 12);
    assert_eq!(
        uc.uc_mcontext.gregs[libc::REG_RAX as usize] as u64,
        start + 128
    );
    assert_eq!(
        uc.uc_mcontext.gregs[libc::REG_EFL as usize] as u32 & 0x41,
        0x40
    ); // ZF=1, CF=0
    assert!(buf.0[..128].iter().all(|&b| b == 0));
    assert!(buf.0[128..].iter().all(|&b| b == 0xaa));

    // jbe: zeroes [128..192) (limit == 128 -> one inclusive pass), leaves [192..256) untouched.
    let jbe_code = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x76, 0xf4,
    ];
    let (len, uc) = emulate(
        &jbe_code,
        |uc| {
            uc.uc_mcontext.gregs[libc::REG_RAX as usize] = (start + 128) as i64;
            uc.uc_mcontext.gregs[libc::REG_RDX as usize] = (start + 128) as i64;
        },
        &mut xmm,
        &mut bv,
    )
    .expect("clzero jbe loop emulated");
    assert_eq!(len, 12);
    assert_eq!(
        uc.uc_mcontext.gregs[libc::REG_RAX as usize] as u64,
        start + 192
    );
    assert_eq!(
        uc.uc_mcontext.gregs[libc::REG_EFL as usize] as u32 & 0x41,
        0
    ); // ZF=0, CF=0
    assert!(buf.0[..192].iter().all(|&b| b == 0));
    assert!(buf.0[192..].iter().all(|&b| b == 0xaa));
}

#[test]
fn emulated_monitorx_mwaitx_and_clwb() {
    let mut xmm = [reg(1, 2); 16];
    let mut bv = 2;
    assert_eq!(
        emulate(&[0x0f, 0x01, 0xfa], |_| {}, &mut xmm, &mut bv).map(|r| r.0),
        Some(3)
    );
    assert_eq!(
        emulate(&[0x0f, 0x01, 0xfb], |_| {}, &mut xmm, &mut bv).map(|r| r.0),
        Some(3)
    );
    assert!(xmm.iter().all(|r| r.low == 1 && r.high == 2));

    // Single clwb [r9] (5 bytes).
    assert_eq!(
        emulate(&[0x66, 0x41, 0x0f, 0xae, 0x31], |_| {}, &mut xmm, &mut bv).map(|r| r.0),
        Some(5)
    );
    // clwb [rcx]; add rcx, 0x40; cmp rcx, rax; jbe top (13 bytes).
    let clwb_loop_code = [
        0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3,
    ];
    let (len, uc) = emulate(
        &clwb_loop_code,
        |uc| {
            uc.uc_mcontext.gregs[libc::REG_RCX as usize] = 0x1000;
            uc.uc_mcontext.gregs[libc::REG_RAX as usize] = 0x1080;
        },
        &mut xmm,
        &mut bv,
    )
    .expect("clwb loop emulated");
    assert_eq!(len, 13);
    assert_eq!(uc.uc_mcontext.gregs[libc::REG_RCX as usize] as u64, 0x10c0);
    assert_eq!(
        uc.uc_mcontext.gregs[libc::REG_EFL as usize] as u32 & 0x41,
        0
    );
}

#[test]
fn emulated_sse4a_variants_and_xstate_init() {
    let mut xmm = [M128A::default(); 16];
    let mut bv = 2;

    // Immediate insertq + extrq.
    xmm[0] = reg(0x1111_2222_3333_4444, 0x5555);
    xmm[1] = reg(0xabcd, 0x6666);
    assert_eq!(
        emulate(
            &[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10],
            |_| {},
            &mut xmm,
            &mut bv
        )
        .map(|r| r.0),
        Some(6)
    );
    assert_eq!(xmm[0].low, 0x1111_2222_abcd_4444);
    assert_eq!(
        emulate(
            &[0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14],
            |_| {},
            &mut xmm,
            &mut bv
        )
        .map(|r| r.0),
        Some(6)
    );
    assert_eq!(xmm[0].low, 0xbc);

    // Register-form insertq + extrq.
    xmm[0] = reg(0x1111_2222_3333_4444, 0);
    xmm[1] = reg(0xabcd, 0x10_10);
    assert_eq!(
        emulate(&[0xf2, 0x0f, 0x79, 0xc1], |_| {}, &mut xmm, &mut bv).map(|r| r.0),
        Some(4)
    );
    assert_eq!(xmm[0].low, 0x1111_2222_abcd_4444);
    xmm[1] = reg(0x14_08, 0);
    assert_eq!(
        emulate(&[0x66, 0x0f, 0x79, 0xc1], |_| {}, &mut xmm, &mut bv).map(|r| r.0),
        Some(4)
    );
    assert_eq!(xmm[0].low, 0xbc);

    // High registers xmm8/xmm9 (REX.R / REX.B) + length 0 == 64 bits.
    xmm[8] = reg(0x1111_2222_3333_4444, 0);
    xmm[9] = reg(0xabcd, 0);
    assert_eq!(
        emulate(
            &[0xf2, 0x45, 0x0f, 0x78, 0xc1, 0x10, 0x10],
            |_| {},
            &mut xmm,
            &mut bv
        )
        .map(|r| r.0),
        Some(7)
    );
    assert_eq!(xmm[8].low, 0x1111_2222_abcd_4444);
    assert_eq!(
        emulate(
            &[0x66, 0x41, 0x0f, 0x78, 0xc1, 0x00, 0x00],
            |_| {},
            &mut xmm,
            &mut bv
        )
        .map(|r| r.0),
        Some(7)
    );
    assert_eq!(xmm[9].low, 0xabcd);

    // XSAVE SSE init-state (xstate_bv bit 1 == 0): stale FXSAVE bytes are
    // cleared and bit 1 is set so rt_sigreturn reloads the result.
    let mut dirty = [reg(0xdead_beef, 0xcafe_babe); 16];
    let mut init_bv = 0u64;
    assert_eq!(
        emulate(
            &[0x66, 0x0f, 0x78, 0xc0, 0x08, 0x00],
            |_| {},
            &mut dirty,
            &mut init_bv
        )
        .map(|r| r.0),
        Some(6)
    );
    assert_eq!(init_bv & 2, 2);
    assert!(dirty.iter().all(|r| r.low == 0 && r.high == 0));
}

#[test]
fn other_instructions_are_not_emulated() {
    let mut xmm = [M128A::default(); 16];
    let mut bv = 0u64;
    assert!(emulate(&[0x0f, 0x0b], |_| {}, &mut xmm, &mut bv).is_none()); // ud2
    assert!(emulate(&[0x66, 0x0f, 0x79, 0x00], |_| {}, &mut xmm, &mut bv).is_none()); // mem extrq
    assert!(
        emulate(
            &[0x66, 0x0f, 0x78, 0xc8, 0x08, 0x14],
            |_| {},
            &mut xmm,
            &mut bv
        )
        .is_none()
    );
    // Failed emulation must not touch xstate_bv.
    assert_eq!(bv, 0);
}
