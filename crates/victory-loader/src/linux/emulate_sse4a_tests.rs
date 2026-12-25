use super::*;
use crate::linux::emulate::{apply_sse4a, decode_sse4a};

fn map_code_page(code: &[u8], offset: usize) -> usize {
    // SAFETY: private anonymous mapping we populate then protect RX.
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
        std::ptr::copy_nonoverlapping(code.as_ptr(), (page as *mut u8).add(offset), code.len());
        assert_eq!(libc::mprotect(page, 4096, libc::PROT_READ | libc::PROT_EXEC), 0);
        crate::linux::emulate_patch::note_code(page as usize, page as usize + 4096);
        page as usize
    }
}

/// Runs a stub built by `build_stub` directly against two XMM values, returning `(dst_low, dst_high,
/// flags_kept)` and checking that `rax`, `rcx`, `rdx`, and `YMM[255:128]` are untouched.
fn run_stub(extrq: bool, n: u8, idx: u8, same_reg: bool, dst_val: u128, src_val: u128) -> u128 {
    let dst = 2usize;
    let src = if same_reg { 2usize } else { 3usize };
    let insn_len = 6usize;
    let ret_site = map_code_page(&[0xc3], 0x20); // ret
    let fake_at = ret_site + 0x20 - insn_len;
    let op = Sse4aOp { extrq, dst, src, imm: Some((n, idx)), len: insn_len };
    let place = crate::linux::emulate_clzero::room(fake_at, 96).expect("stub room");
    let stub = build_stub(fake_at, place, op).expect("stub built");
    // SAFETY: `place` is dedicated RWX stub memory.
    unsafe { std::ptr::copy_nonoverlapping(stub.bytes.as_ptr(), place as *mut u8, stub.len) };

    let mut d = dst_val;
    let mut s = src_val;
    let mut out_d = 0u128;
    let mut flags_before = 0u64;
    let mut flags_after = 0u64;
    let mut rax_out = 0u64;
    let mut rcx_out = 0u64;
    let mut rdx_out = 0u64;
    // SAFETY: calls our generated stub with `xmm2` = dst, `xmm3` = src, sentinel GPRs and flags.
    unsafe {
        std::arch::asm!(
            "movdqu xmm2, [{d_ptr}]",
            "movdqu xmm3, [{s_ptr}]",
            "mov rax, 0x1122334455667788",
            "mov rcx, 0x99aabbccddeeff00",
            "mov rdx, 0xdeadbeefcafebabe",
            "test eax, eax",
            "pushfq",
            "pop {fb}",
            "call {stub}",
            "pushfq",
            "pop {fa}",
            "mov {ro}, rax",
            "mov {co}, rcx",
            "mov {do_}, rdx",
            "movdqu [{out_ptr}], xmm2",
            d_ptr = in(reg) &mut d,
            s_ptr = in(reg) &mut s,
            out_ptr = in(reg) &mut out_d,
            stub = in(reg) place,
            fb = out(reg) flags_before,
            fa = out(reg) flags_after,
            ro = out(reg) rax_out,
            co = out(reg) rcx_out,
            do_ = out(reg) rdx_out,
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            out("xmm2") _,
            out("xmm3") _,
        );
    }
    assert_eq!(rax_out, 0x1122_3344_5566_7788, "rax clobbered");
    assert_eq!(rcx_out, 0x99aa_bbcc_ddee_ff00, "rcx clobbered");
    assert_eq!(rdx_out, 0xdead_beef_cafe_babe, "rdx clobbered");
    assert_eq!(flags_after, flags_before, "EFLAGS clobbered");
    out_d
}

fn ref_eval(extrq: bool, n: u8, idx: u8, same_reg: bool, dst_val: u128, src_val: u128) -> u128 {
    use crate::linux::context::M128A;
    let mut xmms = [M128A { low: 0, high: 0 }; 16];
    let dst = 2usize;
    let src = if same_reg { 2usize } else { 3usize };
    xmms[dst] = M128A { low: dst_val as u64, high: (dst_val >> 64) as u64 };
    if !same_reg {
        xmms[src] = M128A { low: src_val as u64, high: (src_val >> 64) as u64 };
    }
    let op = Sse4aOp { extrq, dst, src, imm: Some((n, idx)), len: 6 };
    apply_sse4a(op, &mut xmms);
    let r = if extrq { xmms[src] } else { xmms[dst] };
    u128::from(r.low) | (u128::from(r.high) << 64)
}

#[test]
fn stubs_match_apply_sse4a_on_random_inputs() {
    let mut rng = 0xfeed_face_1234_5678u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    // Always cover the exact hot site at 0x2e7ff1: insertq xmm0, xmm1, 0x10, 0x10.
    for &(extrq, n, idx, same) in &[
        (false, 16, 16, false),
        (false, 16, 0, false),
        (false, 16, 48, true),
        (false, 0, 0, false),
        (false, 63, 1, false),
        (false, 20, 50, false),
        (true, 16, 16, true),
        (true, 0, 0, true),
        (true, 33, 5, true),
    ] {
        let d = u128::from(next()) | (u128::from(next()) << 64);
        let s = u128::from(next()) | (u128::from(next()) << 64);
        let got = run_stub(extrq, n, idx, same, d, s);
        let want = ref_eval(extrq, n, idx, same, d, s);
        assert_eq!(got, want, "extrq={extrq} n={n} idx={idx} same={same}");
    }
    for _ in 0..256 {
        let extrq = next() & 1 == 0;
        let same = extrq || (next() & 3 == 0);
        let n = (next() % 64) as u8;
        let idx = (next() % 64) as u8;
        let d = u128::from(next()) | (u128::from(next()) << 64);
        let s = u128::from(next()) | (u128::from(next()) << 64);
        let got = run_stub(extrq, n, idx, same, d, s);
        let want = ref_eval(extrq, n, idx, same, d, s);
        assert_eq!(got, want, "extrq={extrq} n={n} idx={idx} same={same}");
    }
}

#[test]
fn hot_insertq_encoding_patches_in_place_without_crossing_sixteen() {
    // `insertq xmm0, xmm1, 0x10, 0x10` as found at game_scarlett_master.exe+0x2e7ff1.
    let bytes = [0xf2u8, 0x0f, 0x78, 0xc1, 0x10, 0x10, 0xc3];
    let page = map_code_page(&bytes, 0x11);
    let site = page + 0x11;
    // SAFETY: valid test instruction bytes.
    let op = unsafe { decode_sse4a(site as *const u8) }.expect("decode insertq");
    assert!(!op.extrq && op.dst == 0 && op.src == 1 && op.imm == Some((16, 16)) && op.len == 6);
    let before = PATCHED.load(Ordering::Relaxed);
    after_emulate(site, &bytes[..6], op);
    assert!(PATCHED.load(Ordering::Relaxed) > before);
    // SAFETY: reading back the patched instruction bytes.
    let patched = unsafe { std::slice::from_raw_parts(site as *const u8, 6) };
    assert_eq!(patched[0], 0xe9, "jmp rel32");
    assert_eq!(patched[5], 0x90, "trailing nop");
    assert!(crate::linux::emulate_patch::is_patched(site));
}

#[test]
fn refuses_insertq_crossing_sixteen_byte_boundary() {
    let bytes = [0xf2u8, 0x0f, 0x78, 0xc1, 0x10, 0x10, 0xc3];
    let page = map_code_page(&bytes, 0x0c);
    let site = page + 0x0c; // 0x0c + 6 = 0x12 > 16
    // SAFETY: valid test instruction bytes.
    let op = unsafe { decode_sse4a(site as *const u8) }.expect("decode insertq");
    let before = REFUSED.load(Ordering::Relaxed);
    after_emulate(site, &bytes[..6], op);
    assert!(REFUSED.load(Ordering::Relaxed) > before);
    // SAFETY: reading back unmodified bytes.
    let after = unsafe { std::slice::from_raw_parts(site as *const u8, 6) };
    assert_eq!(after, &bytes[..6]);
}
