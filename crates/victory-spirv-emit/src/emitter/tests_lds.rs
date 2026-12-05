//! What the LDS instructions do to memory: addresses are bytes, the
//! read-modify-writes combine as the ISA says, and each returns the old value.

use super::tests_valu::*;

/// A DS instruction: opcode, `vdst`, `vaddr`, two data registers and the
/// 16-bit offset.
fn ds(op: u32, vdst: u32, vaddr: u32, data0: u32, data1: u32, offset: u32) -> Vec<u32> {
    vec![
        0xD800_0000 | op << 18 | (offset >> 8) << 8 | (offset & 0xFF),
        vaddr | data0 << 8 | data1 << 16 | vdst << 24,
    ]
}

const WRITE_B32: u32 = 0x0D;
const READ_B32: u32 = 0x36;

/// `v0` is the byte address 8; `v1` the initial dword, written there.
fn with_memory(initial: u32, more: Vec<Vec<u32>>) -> Regs {
    let mut program = vec![mov(0, 8), mov(1, initial), ds(WRITE_B32, 0, 0, 1, 0, 0)];
    program.extend(more);
    program.push(ds(READ_B32, 9, 0, 0, 0, 0));
    run(&program)
}

#[test]
fn addresses_are_bytes_and_dwords_land_where_the_address_says() {
    let r = run(&[
        mov(0, 8),
        mov(1, 0xAABB_CCDD),
        mov(2, 0x1122_3344),
        ds(WRITE_B32, 0, 0, 1, 0, 0),
        // A second dword 4 bytes on, through the immediate offset.
        ds(WRITE_B32, 0, 0, 2, 0, 4),
        mov(3, 12),
        // Reading at byte 12 sees the second.
        ds(READ_B32, 4, 3, 0, 0, 0),
        // Reading at byte 8 plus an offset of 4 sees it too.
        ds(READ_B32, 5, 0, 0, 0, 4),
        ds(READ_B32, 6, 0, 0, 0, 0),
    ]);
    assert_eq!(
        (r.v(4), r.v(5), r.v(6)),
        (0x1122_3344, 0x1122_3344, 0xAABB_CCDD)
    );
}

#[test]
fn bytes_and_halves_read_and_write_their_part_of_the_dword() {
    let r = run(&[
        mov(0, 8),
        mov(1, 0xAABB_CCDD),
        ds(WRITE_B32, 0, 0, 1, 0, 0),
        mov(2, 0x1234_5678),
        // ds_write_b8 at byte 9, ds_write_b16 at byte 10: 0xAA..: byte 1 = 0x78,
        // half at 2 = 0x5678.
        ds(0x1E, 0, 0, 2, 0, 1),
        ds(READ_B32, 3, 0, 0, 0, 0),
        ds(0x1F, 0, 0, 2, 0, 2),
        ds(READ_B32, 4, 0, 0, 0, 0),
        // The sub-dword reads: unsigned byte 3 (0x56 after the writes),
        // signed byte 1 (0x78), unsigned half at 2, and sign extension.
        ds(0x3A, 5, 0, 0, 0, 3),
        ds(0x39, 6, 0, 0, 0, 1),
        ds(0x3C, 7, 0, 0, 0, 2),
        mov(8, 0x0080_FF80),
        ds(WRITE_B32, 0, 0, 8, 0, 0),
        ds(0x39, 9, 0, 0, 0, 0),  // ds_read_i8 of 0x80
        ds(0x3B, 10, 0, 0, 0, 2), // ds_read_i16 of 0x0080
        ds(0x3B, 11, 0, 0, 0, 0), // ds_read_i16 of 0xFF80
    ]);
    assert_eq!(r.v(3), 0xAABB_78DD);
    assert_eq!(r.v(4), 0x5678_78DD);
    assert_eq!((r.v(5), r.v(6), r.v(7)), (0x56, 0x78, 0x5678));
    assert_eq!((r.v(9), r.v(10), r.v(11)), (0xFFFF_FF80, 0x80, 0xFFFF_FF80));
}

/// `(opcode with _rtn, initial, data0, data1, new value)`: the old value is
/// always what comes back in `v3`.
#[test]
fn the_read_modify_writes_combine_as_the_isa_says() {
    let f = |x: f32| x.to_bits();
    let cases: [(&str, u32, u32, u32, u32, u32); 24] = [
        ("add", 0x20, 10, 3, 0, 13),
        ("sub", 0x21, 10, 3, 0, 7),
        ("rsub", 0x22, 10, 3, 0, 3u32.wrapping_sub(10)),
        ("inc wraps", 0x23, 10, 3, 0, 0),
        ("inc counts", 0x23, 2, 3, 0, 3),
        ("dec resets", 0x24, 10, 3, 0, 3),
        ("dec counts", 0x24, 2, 3, 0, 1),
        ("dec zero", 0x24, 0, 3, 0, 3),
        ("min_i", 0x25, 10, (-3i32) as u32, 0, (-3i32) as u32),
        ("max_i", 0x26, 10, (-3i32) as u32, 0, 10),
        ("min_u", 0x27, 10, (-3i32) as u32, 0, 10),
        ("max_u", 0x28, 10, (-3i32) as u32, 0, (-3i32) as u32),
        ("and", 0x29, 0b1100, 0b1010, 0, 0b1000),
        ("or", 0x2A, 0b1100, 0b1010, 0, 0b1110),
        ("xor", 0x2B, 0b1100, 0b1010, 0, 0b0110),
        ("mskor", 0x2C, 0xA, 0xF0, 0x05, 0x0F),
        ("wrxchg", 0x2D, 10, 3, 0, 3),
        ("min_f", 0x32, f(2.5), f(-1.0), 0, f(-1.0)),
        ("max_f", 0x33, f(2.5), f(-1.0), 0, f(2.5)),
        ("add_f", 0x55, f(2.5), f(-1.0), 0, f(1.5)),
        ("min_f nan", 0x32, f(2.5), f32::NAN.to_bits(), 0, f(2.5)),
        ("add wraps", 0x20, u32::MAX, 2, 0, 1),
        ("sub wraps", 0x21, 1, 2, 0, u32::MAX),
        ("inc at max", 0x23, u32::MAX, u32::MAX, 0, 0),
    ];
    for (name, op, initial, data0, data1, new) in cases {
        let r = with_memory(
            initial,
            vec![mov(2, data0), mov(4, data1), ds(op, 3, 0, 2, 4, 0)],
        );
        assert_eq!(r.v(3), initial, "{name}: the old value comes back");
        assert_eq!(r.v(9), new, "{name}: the new value");
    }
}

/// A returning form and its plain twin leave the same memory behind.
#[test]
fn the_forms_that_do_not_return_still_write() {
    let r = with_memory(10, vec![mov(2, 5), ds(0x00, 0, 0, 2, 0, 0)]);
    assert_eq!(r.v(9), 15);
    // ds_inc_u32, the compare-and-swap form.
    let r = with_memory(10, vec![mov(2, 99), ds(0x03, 0, 0, 2, 0, 0)]);
    assert_eq!(r.v(9), 11);
}

#[test]
fn read2_and_write2_scale_their_offsets_by_the_element() {
    // write2 at offsets 1 and 3 dwords from byte 8: bytes 12 and 20.
    let r = run(&[
        mov(0, 8),
        mov(1, 0x11),
        mov(2, 0x22),
        ds(0x0E, 0, 0, 1, 2, 1 | 3 << 8),
        mov(3, 12),
        mov(4, 20),
        ds(READ_B32, 5, 3, 0, 0, 0),
        ds(READ_B32, 6, 4, 0, 0, 0),
        ds(0x37, 7, 0, 0, 0, 1 | 3 << 8), // ds_read2_b32 into v7, v8
    ]);
    assert_eq!((r.v(5), r.v(6)), (0x11, 0x22));
    assert_eq!((r.v(7), r.v(8)), (0x11, 0x22));
}

/// The `_d16` forms move a byte or half to or from half of a register and
/// keep the rest of it.
#[test]
fn the_d16_forms_keep_the_other_half_of_the_register() {
    let r = run(&[
        mov(0, 8),
        mov(1, 0x8081_8283),
        ds(WRITE_B32, 0, 0, 1, 0, 0),
        mov(2, 0xAAAA_BBBB),
        mov(3, 0xAAAA_BBBB),
        mov(4, 0xAAAA_BBBB),
        ds(0xA2, 2, 0, 0, 0, 0), // ds_read_u8_d16: 0x83 into the low half
        ds(0xA5, 3, 0, 0, 0, 1), // ds_read_i8_d16_hi of 0x82, sign extended
        ds(0xA7, 4, 0, 0, 0, 2), // ds_read_u16_d16_hi: 0x8081
        mov(5, 0x1234_5678),
        ds(0xA1, 0, 0, 5, 0, 2), // ds_write_b16_d16_hi: 0x1234 at byte 10
        ds(READ_B32, 6, 0, 0, 0, 0),
    ]);
    assert_eq!(r.v(2), 0xAAAA_0083);
    assert_eq!(r.v(3), 0xFF82_BBBB);
    assert_eq!(r.v(4), 0x8081_BBBB);
    assert_eq!(r.v(6), 0x1234_8283);
}
