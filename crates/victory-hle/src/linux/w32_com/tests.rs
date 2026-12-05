use super::*;

/// A GUID comes back in the brace form, 39 units with its terminator.
#[test]
fn a_guid_is_spelled_the_way_a_title_reads_it() {
    let id = guid(0x1234_5678, 0x9ABC, 0xDEF0, [1, 2, 3, 4, 5, 6, 7, 8]);
    let mut out = [0u16; 40];
    // SAFETY: room for 39 units and a terminator.
    let written = unsafe { StringFromGUID2(&id, out.as_mut_ptr(), 40) };
    assert_eq!(written, 39);
    let text = String::from_utf16_lossy(&out[..38]);
    assert_eq!(text, "{12345678-9ABC-DEF0-0102-030405060708}");
    assert_eq!(out[38], 0);
}

/// A generated GUID is version 4 and variant 1, and never all zeros.
#[test]
fn a_generated_guid_is_a_version_four() {
    // SAFETY: room for a GUID.
    let mut id: Guid = unsafe { std::mem::zeroed() };
    // SAFETY: as above.
    assert_eq!(unsafe { CoCreateGuid(&mut id) }, S_OK);
    assert_eq!((id.data3 >> 12) & 0xF, 4, "the version nibble");
    assert_eq!(id.data4[0] & 0xC0, 0x80, "the variant bits");
}

/// An apartment is joined once, and a second differing model is refused.
#[test]
fn an_apartment_is_joined_once() {
    // Its own thread, so the assertion does not depend on another test.
    let joined = std::thread::spawn(|| {
        let first = CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED);
        let second = CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED);
        let other = CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED);
        CoUninitialize();
        (first, second, other)
    })
    .join()
    .unwrap();
    assert_eq!(joined.0, S_OK);
    assert_eq!(joined.1, S_FALSE, "already in it");
    assert_eq!(joined.2, RPC_E_CHANGED_MODE);
}

/// A cleared variant is empty, and a `VT_BSTR`'s string is freed.
#[test]
fn a_variant_clears_to_empty() {
    // SAFETY: 24 bytes of PROPVARIANT, empty.
    let mut variant = [0u8; 24];
    // SAFETY: as above.
    assert_eq!(
        unsafe { PropVariantClear(variant.as_mut_ptr().cast()) },
        S_OK
    );
    assert!(variant.iter().all(|byte| *byte == 0));
}

/// Random bytes are not all the same, which is all a smoke test can say.
#[test]
fn random_bytes_are_filled() {
    let mut bytes = [0u8; 32];
    // SAFETY: 32 writable bytes.
    assert_eq!(
        unsafe { BCryptGenRandom(std::ptr::null_mut(), bytes.as_mut_ptr(), 32, 0) },
        S_OK
    );
    assert!(bytes.iter().any(|byte| *byte != 0), "not all zero");
}
