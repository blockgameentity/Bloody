use super::*;

fn made(key: usize, buf: &[u8]) -> u64 {
    let start = buf.as_ptr() as u64;
    let desc = ResourceDesc::sampled(71, 64, 64);
    made::uploaded(key, start, buf.len() as u64, &desc);
    crate::target::DESCRIPTIONS.insert(key, desc);
    start
}

#[test]
fn a_source_written_just_now_is_made_again_before_a_bake_reads_it() {
    let _serial = crate::test_serial::lock();
    let key = 0xF4E5_1000usize;
    let mut buf = vec![0u8; 0x2000];
    let start = made(key, &buf);
    buf.fill(9);
    assert_eq!(made::memory_changed(start, start + 0x2000), 1);
    assert!(!made::stale(key), "a bind goes on with the old image while the write is young");
    let mut asked = 0;
    let got = freshen_with(key, &mut 0, |at, _| {
        asked += 1;
        at == start
    });
    assert_eq!((got, asked), ((Fresh::Remade, false), 1));
    assert!(!crate::target::is_dirty(key), "the mark is taken");
    crate::target::retire(key);
}

#[test]
fn a_write_of_the_same_bytes_costs_no_remake() {
    let _serial = crate::test_serial::lock();
    let key = 0xF4E5_2000usize;
    let buf = vec![3u8; 0x2000];
    let start = made(key, &buf);
    assert_eq!(made::memory_changed(start, start + 0x2000), 1);
    assert_eq!(freshen_with(key, &mut 0, |_, _| panic!("the bytes are the same")), (Fresh::Same, false));
    crate::target::retire(key);
}

#[test]
fn a_write_nobody_reported_is_found_within_the_bytes_allowed() {
    let _serial = crate::test_serial::lock();
    let key = 0xF4E5_3000usize;
    let mut buf = vec![0u8; 0x2000];
    made(key, &buf);
    buf[0x1234] = 1;
    let mut allowed = 0x1fff;
    assert_eq!(freshen_with(key, &mut allowed, |_, _| panic!("too big")), (Fresh::Same, false));
    allowed = 0x2001;
    assert_eq!(freshen_with(key, &mut allowed, |_, _| false), (Fresh::Gone, true));
    assert_eq!(allowed, 1);
    crate::target::retire(key);
}

#[test]
fn an_image_the_gpu_copied_into_is_left_alone() {
    let _serial = crate::test_serial::lock();
    let key = 0xF4E5_4000usize;
    let mut buf = vec![0u8; 0x2000];
    let start = made(key, &buf);
    made::copied::note_only(key);
    buf.fill(9);
    made::memory_changed(start, start + 0x2000);
    assert_eq!(freshen_with(key, &mut u64::MAX.clone(), |_, _| panic!("the copy would be lost")), (Fresh::Same, false));
    crate::target::retire(key);
}
