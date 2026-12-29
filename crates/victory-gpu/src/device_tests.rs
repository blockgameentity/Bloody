use super::*;

fn fake_dxbc_compute() -> Vec<u8> {
    // Minimal DXBC container with a DXIL part declaring program version cs_6_0 (kind=5).
    let dxil_off = 0x24u32;
    let dxil_size = 8u32;
    let mut buf = vec![0u8; (dxil_off + 8 + dxil_size) as usize];
    buf[0..4].copy_from_slice(b"DXBC");
    buf[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
    buf[0x20..0x24].copy_from_slice(&dxil_off.to_le_bytes());
    let o = dxil_off as usize;
    buf[o..o + 4].copy_from_slice(b"DXIL");
    buf[o + 4..o + 8].copy_from_slice(&dxil_size.to_le_bytes());
    // kind = 5 (compute) << 16 | major = 6 << 4 | minor = 0
    buf[o + 8..o + 12].copy_from_slice(&(5u32 << 16 | 6u32 << 4).to_le_bytes());
    buf
}

const PIPELINE_IID: Iid = guid(
    0x765a30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);

#[test]
fn described_pipeline_handles_dxbc_and_null_desc() {
    let _serial = crate::test_serial::lock();
    let iid = &PIPELINE_IID;
    let dev = device();

    // Null description fails cleanly with out cleared to null.
    let mut out: This = dev;
    let hr = described_pipeline::<0x218>(dev, std::ptr::null(), iid, &mut out);
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());

    // Valid DXBC block succeeds via create_described and hands out a pipeline object.
    let dxbc = fake_dxbc_compute();
    let mut desc = [0u64; 16];
    desc[1] = dxbc.as_ptr() as u64;
    desc[2] = dxbc.len() as u64;
    let mut out: This = std::ptr::null();
    let hr = described_pipeline::<0x218>(dev, desc.as_ptr().cast(), iid, &mut out);
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    // Release the handed-out pipeline object.
    object::slot::<extern "win64" fn(This) -> u32>(out, 0x10)(out);
}

#[test]
fn described_pipeline_slot_0x1c8_returns_notimpl_for_unknown_blocks() {
    let _serial = crate::test_serial::lock();
    let iid = &PIPELINE_IID;
    let dev = device();
    let unknown = [0x11u8; 64];
    let mut desc = [0u64; 16];
    desc[1] = unknown.as_ptr() as u64;
    desc[2] = unknown.len() as u64;
    let mut out: This = dev;
    let hr = described_pipeline::<0x1c8>(dev, desc.as_ptr().cast(), iid, &mut out);
    assert_eq!(hr, E_NOTIMPL);
    assert!(out.is_null());
}
