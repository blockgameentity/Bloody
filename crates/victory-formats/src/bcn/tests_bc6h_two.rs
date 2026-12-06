//! Hand-worked fixtures for BC6H two-subset modes 2 through 9.

use super::super::{BcFormat, decode_block};
use super::tests_bc6h::{Bits, expected, put_two_indices};
use super::unquantize;

#[test]
fn modes_2_through_5_decode_two_subsets() {
    // Mode 2 (0x02): 11 + 5,4,4 (UF16), exercises rw/gw/bw[10]
    {
        let w = [1024u32, 1536, 2047];
        let x = [15u32, 7, 0xF];
        let mut b = Bits::new();
        b.put(0x02, 5);
        b.put_slice(w[0], 0, 10); b.put_slice(w[1], 0, 10); b.put_slice(w[2], 0, 10);
        b.put(x[0], 5); b.put_bit(w[0], 10); b.put(0, 4);
        b.put(x[1], 4); b.put_bit(w[1], 10); b.put(0, 5);
        b.put(x[2], 4); b.put_bit(w[2], 10); b.put(0, 5);
        b.put(0, 5); b.put(0, 1); b.put(0, 5); b.put(0, 1);
        b.put(0, 5);
        let mut ids = [0u32; 16];
        ids[1] = 7;
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][2], 65504.0);
        assert_eq!(got[1][0], expected(0, unquantize(1039, 11, false), 64, false));
        assert_eq!(got[1][2], expected(0, unquantize(2046, 11, false), 64, false));
    }

    // Mode 3 (0x06): 11 + 4,5,4 (SF16)
    {
        let w = [(-200i32 as u32) & 0x7FF, 300, 1023];
        let x = [7u32, 0x10, 0x8];
        let mut b = Bits::new();
        b.put(0x06, 5);
        b.put_slice(w[0], 0, 10); b.put_slice(w[1], 0, 10); b.put_slice(w[2], 0, 10);
        b.put(x[0], 4); b.put_bit(w[0], 10); b.put(0, 5);
        b.put(x[1], 5); b.put_bit(w[1], 10); b.put(0, 4);
        b.put(x[2], 4); b.put_bit(w[2], 10); b.put(0, 5);
        b.put(0, 12);
        b.put(0, 5);
        let mut ids = [0u32; 16];
        ids[1] = 7;
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][0], expected(unquantize(-200, 11, true), 0, 0, true));
        assert_eq!(got[1][0], expected(0, unquantize(-193, 11, true), 64, true));
        assert_eq!(got[1][1], expected(0, unquantize(284, 11, true), 64, true));
        assert_eq!(got[1][2], expected(0, unquantize(1015, 11, true), 64, true));
    }

    // Mode 4 (0x0A): 11 + 4,4,5 (UF16), reversed bz[4:3] at bits 75..76
    {
        let w = [100u32, 200, 1024];
        let z = [0u32, 0, 0b10000];
        let mut b = Bits::new();
        b.put(0x0A, 5);
        b.put_slice(w[0], 0, 10); b.put_slice(w[1], 0, 10); b.put_slice(w[2], 0, 10);
        b.put(0, 4); b.put_bit(w[0], 10); b.put(0, 5);
        b.put(0, 4); b.put_bit(w[1], 10); b.put_bit(z[2], 0); b.put(0, 4);
        b.put(0, 5); b.put_bit(w[2], 10); b.put(0, 4);
        b.put(0, 4); b.put_slice(z[2], 1, 2); b.put(0, 4); b.put_rev(z[2], 3, 2);
        b.put(0, 5);
        let mut ids = [0u32; 16];
        ids[3] = 7;
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[3][2], expected(0, unquantize(1008, 11, false), 64, false));
    }

    // Mode 5 (0x0E): 9 + 5,5,5 (SF16)
    {
        let w = [(-100i32 as u32) & 0x1FF, 255, 0];
        let y = [0u32, 0x1F, 0x10];
        let mut b = Bits::new();
        b.put(0x0E, 5);
        b.put(w[0], 9); b.put_bit(y[2], 4);
        b.put(w[1], 9); b.put_bit(y[1], 4);
        b.put(w[2], 9); b.put(0, 1);
        b.put(0, 6); b.put_slice(y[1], 0, 4);
        b.put(0, 10);
        b.put(0, 6); b.put_slice(y[2], 0, 4);
        b.put(0, 12);
        b.put(0, 5);
        let ids = [0u32; 16];
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][0], expected(unquantize(-100, 9, true), 0, 0, true));
        assert_eq!(got[2][1], expected(unquantize(254, 9, true), 0, 0, true));
        assert_eq!(got[2][2], expected(unquantize(-16, 9, true), 0, 0, true));
    }
}

#[test]
fn modes_6_through_9_decode_two_subsets() {
    // Mode 6 (0x12): 8 + 6,5,5 (UF16)
    {
        let w = [128u32, 64, 32];
        let x = [0x20u32, 0, 0];
        let z = [0u32, 0x10, 0x1C];
        let mut b = Bits::new();
        b.put(0x12, 5);
        b.put(w[0], 8); b.put_bit(z[1], 4); b.put(0, 1);
        b.put(w[1], 8); b.put_bit(z[2], 2); b.put(0, 1);
        b.put(w[2], 8); b.put_slice(z[2], 3, 2);
        b.put(x[0], 6); b.put(0, 4);
        b.put(0, 5); b.put_bit(z[2], 0); b.put_slice(z[1], 0, 4);
        b.put(0, 5); b.put_bit(z[2], 1); b.put(0, 4);
        b.put(0, 12);
        b.put(0, 5);
        let mut ids = [0u32; 16];
        ids[1] = 7;
        ids[3] = 7;
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[1][0], expected(0, unquantize(96, 8, false), 64, false));
        assert_eq!(got[3][1], expected(0, unquantize(48, 8, false), 64, false));
        assert_eq!(got[3][2], expected(0, unquantize(28, 8, false), 64, false));
    }

    // Mode 7 (0x16): 8 + 5,6,5 (SF16)
    {
        let w = [10u32, 20, 30];
        let y = [0u32, 0x20, 0];
        let mut b = Bits::new();
        b.put(0x16, 5);
        b.put(w[0], 8); b.put(0, 2);
        b.put(w[1], 8); b.put_bit(y[1], 5); b.put_bit(y[1], 4);
        b.put(w[2], 8); b.put(0, 2);
        b.put(0, 6); b.put_slice(y[1], 0, 4);
        b.put(0, 32);
        b.put(0, 5);
        let ids = [0u32; 16];
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[2][1], expected(unquantize(-12, 8, true), 0, 0, true));
    }

    // Mode 8 (0x1A): 8 + 5,5,6 (UF16), reversed bz[5:4]
    {
        let w = [50u32, 60, 100];
        let z = [0u32, 0, 0b10_0000];
        let mut b = Bits::new();
        b.put(0x1A, 5);
        b.put(w[0], 8); b.put_bit(z[2], 1); b.put(0, 1);
        b.put(w[1], 8); b.put(0, 2);
        b.put(w[2], 8); b.put_rev(z[2], 4, 2);
        b.put(0, 15); b.put_bit(z[2], 0); b.put(0, 14);
        b.put(0, 5); b.put_bit(z[2], 2); b.put(0, 5); b.put_bit(z[2], 3);
        b.put(0, 5);
        let mut ids = [0u32; 16];
        ids[3] = 7;
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hUf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[3][2], expected(0, unquantize(68, 8, false), 64, false));
    }

    // Mode 9 (0x1E): 6,6,6,6 untransformed (SF16), reversed bz[5:4]
    {
        let w = [(-31i32 as u32) & 0x3F, 31, 0];
        let x = [0u32, 10, 20];
        let y = [5u32, 0x3E, 0x21];
        let z = [1u32, 0x20, 0x22];
        let mut b = Bits::new();
        b.put(0x1E, 5);
        b.put(w[0], 6); b.put_bit(z[1], 4); b.put_slice(z[2], 0, 2); b.put_bit(y[2], 4);
        b.put(w[1], 6); b.put_bit(y[1], 5); b.put_bit(y[2], 5); b.put_bit(z[2], 2); b.put_bit(y[1], 4);
        b.put(w[2], 6); b.put_bit(z[1], 5); b.put_bit(z[2], 3); b.put_rev(z[2], 4, 2);
        b.put(x[0], 6); b.put_slice(y[1], 0, 4);
        b.put(x[1], 6); b.put_slice(z[1], 0, 4);
        b.put(x[2], 6); b.put_slice(y[2], 0, 4);
        b.put(y[0], 6); b.put(z[0], 6);
        b.put(0, 5);
        let mut ids = [0u32; 16];
        ids[3] = 7;
        put_two_indices(&mut b, 0, &ids);
        let got = decode_block(BcFormat::Bc6hSf16 as u32, &b.finish()).unwrap();
        assert_eq!(got[0][0], -65504.0);
        assert_eq!(got[0][1], 65504.0);
        assert_eq!(got[2][1], expected(unquantize(-2, 6, true), 0, 0, true));
        assert_eq!(got[3][2], expected(0, unquantize(-30, 6, true), 64, true));
    }
}
