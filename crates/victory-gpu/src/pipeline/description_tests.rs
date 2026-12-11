use super::*;

fn put_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn make_state_block(hdr: u32, tail_end: u16, len: usize) -> (Vec<u8>, Vec<Block>) {
    let mut mem = vec![0u8; len];
    put_u32(&mut mem, 0, hdr);
    mem[40..42].copy_from_slice(&tail_end.to_le_bytes());
    let mut head = [0u8; 32];
    head.copy_from_slice(&mem[..32]);
    let blocks = vec![Block {
        at: 0,
        len,
        head,
        kind: Kind::Key,
    }];
    (mem, blocks)
}

fn reader(mem: &[u8]) -> impl Fn(usize, &mut [u8]) -> bool + '_ {
    move |at, out| {
        let Some(slice) = mem.get(at..at + out.len()) else {
            return false;
        };
        out.copy_from_slice(slice);
        true
    }
}

#[test]
fn vertex_pso_state_block_at_0x11c() {
    let _serial = crate::test_serial::lock();
    let (mut mem, blocks) = make_state_block(0x4005_d808, 0x011c, 388);
    // DB_DEPTH_CONTROL / DB_STENCIL_CONTROL / DB_STENCILREFMASK at 184..196.
    put_u32(&mut mem, 184, 0x0020_02f1);
    put_u32(&mut mem, 188, 0x0008_0080);
    put_u32(&mut mem, 192, 0x01ff_ff00);
    // CB_BLEND0..7_CONTROL at 208..240.
    put_u32(&mut mem, 208, 0xe501_0504);
    for i in 0..7 {
        put_u32(&mut mem, 212 + i * 4, 0x8000_0000);
    }
    let read = reader(&mem);
    assert_eq!(
        depth_stencil(&blocks, &read),
        Some([0x0020_02f1, 0x0008_0080, 0x01ff_ff00])
    );
    assert_eq!(blend(&blocks, &read), Some(0xe501_0504));
    assert_eq!(blend_rest(&blocks, &read).as_ref(), &[0x8000_0000; 7]);
}

#[test]
fn mesh_pso_state_block_shifted_to_0x170() {
    let _serial = crate::test_serial::lock();
    let (mut mem, blocks) = make_state_block(0x4005_d800, 0x0170, 480);
    // Populate the old hardcoded offsets 184 / 208 with the exact misread words
    // observed on mesh-shader PSOs (0x0000_0001 at 184, 0x00cc_0010 at 208).
    put_u32(&mut mem, 184, 0x0000_0001);
    put_u32(&mut mem, 208, 0x00cc_0010);
    put_u32(&mut mem, 212, 0x0000_0003);
    // Real state at 0x170 - 100 = 268 and 0x170 - 76 = 292.
    put_u32(&mut mem, 268, 0x0070_07e7); // reverse-Z GEQUAL + depth write + stencil ALWAYS
    put_u32(&mut mem, 272, 0x0003_0030);
    put_u32(&mut mem, 276, 0x0100_ff00);
    put_u32(&mut mem, 292, 0xe161_0504);
    for i in 0..7 {
        put_u32(&mut mem, 296 + i * 4, 0x8000_0000);
    }
    let read = reader(&mem);
    assert_eq!(
        depth_stencil(&blocks, &read),
        Some([0x0070_07e7, 0x0003_0030, 0x0100_ff00])
    );
    assert_eq!(blend(&blocks, &read), Some(0xe161_0504));
    assert_eq!(blend_rest(&blocks, &read).as_ref(), &[0x8000_0000; 7]);
}

#[test]
fn rejects_bogus_stencil_never_and_invalid_tail_end() {
    let _serial = crate::test_serial::lock();
    // Bogus 0x0000_0001 (stencil_test=true, depth_test=false, front_cmp=NEVER)
    // must be rejected even if it appears at tail_end - 100.
    let (mut mem, blocks) = make_state_block(0x4005_d800, 0x011c, 388);
    put_u32(&mut mem, 184, 0x0000_0001);
    let read = reader(&mem);
    assert_eq!(depth_stencil(&blocks, &read), None);

    // Invalid tail_end (out of bounds, unaligned, or < 120) yields None / empty.
    for bad_end in [0u16, 116, 0x011d, 500] {
        let (mut mem, blocks) = make_state_block(0x4005_d808, bad_end, 388);
        put_u32(&mut mem, 184, 0x0070_07f0);
        put_u32(&mut mem, 208, 0x8000_0000);
        let read = reader(&mem);
        assert_eq!(depth_stencil(&blocks, &read), None);
        assert_eq!(blend(&blocks, &read), None);
        assert!(blend_rest(&blocks, &read).is_empty());
    }

    // blend_rest rejects non-DISABLE_ROP3 words instead of returning garbage.
    let (mut mem, blocks) = make_state_block(0x4005_d800, 0x011c, 388);
    put_u32(&mut mem, 212, 0x0000_0003);
    let read = reader(&mem);
    assert!(blend_rest(&blocks, &read).is_empty());
}
