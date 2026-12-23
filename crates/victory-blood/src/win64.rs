//! Blood functions in the title's calling convention (`blood/kernels/win64.*`), and the Rust
//! ones they are compared with.
#![allow(non_snake_case)]

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const E_UNEXPECTED: i32 = 0x8000_FFFFu32 as i32;

/// A function of the title: context, index, half the index.
pub type Visit = unsafe extern "win64" fn(u64, u32, f64) -> u64;

unsafe extern "win64" {
    pub fn victory_blood64_UuidFromStringA(text: *const u8, uuid: *mut Guid) -> i32;
    pub fn victory_blood64_UuidFromStringW(text: *const u16, uuid: *mut Guid) -> i32;
    pub fn victory_blood64_nine(a: u32, b: f64, c: i8, d: f32, e: u64, f: f64, g: u16, h: f32, i: i64) -> f64;
    pub fn victory_blood64_add(a: u64, b: u64) -> u64;
    pub fn victory_blood64_each(visit: Visit, context: u64, count: u32) -> u64;
    /// 0, or [`E_UNEXPECTED`] where the index is past the end (a trap in Blood).
    pub fn victory_blood64_item(items: *const u32, count: u32, index: u32, out: *mut u32) -> i32;
}

/// The same functions in Rust. The GUID parser is `victory-hle/src/modules/rpcrt4.rs`'s.
pub mod rust {
    use super::{Guid, Visit};

    /// # Safety
    /// `text` is null or NUL-terminated, `uuid` null or writable.
    pub unsafe extern "win64" fn UuidFromStringA(text: *const u8, uuid: *mut Guid) -> i32 {
        if text.is_null() || uuid.is_null() {
            return 1705;
        }
        // SAFETY: the caller's string and GUID.
        unsafe {
            match parse(std::ffi::CStr::from_ptr(text.cast()).to_bytes().iter().copied()) {
                Some(g) => {
                    uuid.write(g);
                    0
                }
                None => 1705,
            }
        }
    }

    pub extern "win64" fn add(a: u64, b: u64) -> u64 {
        a.wrapping_add(b)
    }

    /// # Safety
    /// `visit` takes `context`.
    pub unsafe extern "win64" fn each(visit: Visit, context: u64, count: u32) -> u64 {
        // SAFETY: the caller's function.
        (0..count).fold(0, |sum: u64, i| sum.wrapping_add(unsafe { visit(context, i, f64::from(i) / 2.0) }))
    }

    pub fn parse(chars: impl Iterator<Item = impl Into<u32>>) -> Option<Guid> {
        let mut digits = [0u8; 32];
        let mut n = 0;
        for c in chars {
            let c = c.into();
            if n == 32 {
                return (c == u32::from(b'}')).then(|| assemble(&digits));
            }
            if c == u32::from(b'-') || (n == 0 && c == u32::from(b'{')) {
                continue;
            }
            let digit = match c {
                0x30..=0x39 => c - 0x30,
                0x61..=0x66 => c - 0x61 + 10,
                0x41..=0x46 => c - 0x41 + 10,
                _ => return None,
            };
            digits[n] = digit as u8;
            n += 1;
        }
        (n == 32).then(|| assemble(&digits))
    }

    fn assemble(digits: &[u8; 32]) -> Guid {
        let byte = |i: usize| (digits[2 * i] << 4) | digits[2 * i + 1];
        Guid {
            data1: u32::from_be_bytes([byte(0), byte(1), byte(2), byte(3)]),
            data2: u16::from_be_bytes([byte(4), byte(5)]),
            data3: u16::from_be_bytes([byte(6), byte(7)]),
            data4: std::array::from_fn(|i| byte(8 + i)),
        }
    }
}
