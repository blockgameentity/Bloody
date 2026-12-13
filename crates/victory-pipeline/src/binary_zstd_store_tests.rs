//! The store writing and reading compressed entries (`VICTORY_STORE_COMPRESS`).

use super::*;

fn driver() -> Driver {
    Driver::identify(&[0x22; 16], &[0x7c; 16], b"global key one")
}

fn store() -> (tempfile::TempDir, BinaryStore) {
    let tmp = tempfile::tempdir().expect("a temp dir");
    let store = BinaryStore::open(tmp.path().join("binaries")).expect("a store");
    (tmp, store)
}

fn entry(key: &[u8], data: Vec<u8>) -> Entry {
    Entry { pipeline_key: key.to_vec(), binaries: vec![Binary { key: b"binary-key-0".to_vec(), data }] }
}

/// Driver-binary-like data: a shared pseudo-random body behind a header that differs per entry.
fn binary_like(seed: u8) -> Vec<u8> {
    let mut out = vec![seed; 17 + usize::from(seed)];
    let mut x = 0x2545_f491_u32;
    for _ in 0..150_000 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push((x >> 24) as u8);
    }
    out.extend((0..5_000u32).map(|i| (i as u8) ^ seed));
    out
}

fn file_len(store: &BinaryStore, driver: &Driver, key: &[u8]) -> u64 {
    fs::metadata(store.path_for(driver, key).unwrap()).unwrap().len()
}

#[test]
fn compressed_entries_are_smaller_and_read_back_equal_by_a_fresh_store() {
    let (_tmp, store) = store();
    let store = store.with_mode(Mode::Write);
    let driver = driver();
    let (a, b) = (entry(&[1; 20], binary_like(1)), entry(&[2; 20], binary_like(9)));
    assert!(store.publish(&driver, &a).unwrap() && store.publish(&driver, &b).unwrap());
    // The first entry's data is the dictionary; the second shares its body.
    assert!(file_len(&store, &driver, &[2; 20]) * 3 < b.data_bytes(), "the second entry is far smaller than its data");
    let again = BinaryStore::open(store.root()).unwrap();
    assert_eq!(again.read(&driver, &[1; 20]), Lookup::Hit(a));
    assert_eq!(again.read(&driver, &[2; 20]), Lookup::Hit(b));
}

#[test]
fn compression_off_writes_the_plain_format_and_reads_both() {
    let (_tmp, store) = store();
    let driver = driver();
    let plain = entry(&[3; 20], binary_like(3));
    store.publish(&driver, &plain).unwrap();
    let on = store.clone().with_mode(Mode::Write);
    on.publish(&driver, &entry(&[4; 20], binary_like(4))).unwrap();
    let head = |key: &[u8]| fs::read(store.path_for(&driver, key).unwrap()).unwrap()[..8].to_vec();
    assert_eq!(head(&[3; 20]), crate::binary_entry::MAGIC);
    assert_eq!(head(&[4; 20]), binary_zstd::MAGIC_Z);
    assert_eq!(store.read(&driver, &[3; 20]), Lookup::Hit(plain), "a plain file reads in a store that writes plain");
    assert!(matches!(store.read(&driver, &[4; 20]), Lookup::Hit(_)), "and a compressed one too");
}

#[test]
fn migrate_rewrites_a_plain_entry_compressed_on_its_first_read() {
    let (_tmp, store) = store();
    let driver = driver();
    let (a, b) = (entry(&[5; 20], binary_like(5)), entry(&[6; 20], binary_like(6)));
    let on = store.clone().with_mode(Mode::Write);
    on.publish(&driver, &a).unwrap(); // makes the dictionary
    store.publish(&driver, &b).unwrap(); // a plain file
    let plain_len = file_len(&store, &driver, &[6; 20]);
    let migrating = store.clone().with_mode(Mode::Migrate);
    assert_eq!(migrating.read(&driver, &[6; 20]), Lookup::Hit(b.clone()));
    assert!(file_len(&store, &driver, &[6; 20]) * 3 < plain_len, "rewritten compressed");
    assert_eq!(store.read(&driver, &[6; 20]), Lookup::Hit(b), "and still the same entry");
}

#[test]
fn a_compressed_entry_without_its_dictionary_is_dropped_not_misread() {
    let (_tmp, store) = store();
    let store = store.with_mode(Mode::Write);
    let driver = driver();
    store.publish(&driver, &entry(&[7; 20], binary_like(7))).unwrap();
    let dir = store.root().join(driver.to_hex());
    for f in fs::read_dir(&dir).unwrap().flatten() {
        if f.file_name().to_string_lossy().ends_with(".zdict") {
            fs::remove_file(f.path()).unwrap();
        }
    }
    let fresh = BinaryStore::open(store.root()).unwrap();
    assert_eq!(fresh.read(&driver, &[7; 20]), Lookup::Corrupt(Corrupt::Shape("dictionary missing")));
    assert!(!fresh.contains(&driver, &[7; 20]), "dropped, so it is compiled and stored again");
}
