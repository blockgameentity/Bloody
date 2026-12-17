use super::*;

const NV_UUID: [u8; 16] = [0x22; 16];
const CACHE_UUID: [u8; 16] = [0x7c; 16];

fn nvidia() -> Driver {
    Driver::identify(&NV_UUID, &CACHE_UUID, b"global key one")
}

fn amd() -> Driver {
    Driver::identify(&[0x11; 16], &CACHE_UUID, b"global key one")
}

fn entry(key: &[u8], data: &[u8]) -> Entry {
    Entry {
        pipeline_key: key.to_vec(),
        binaries: vec![Binary { key: b"binary-key-0".to_vec(), data: data.to_vec() }],
    }
}

fn store() -> (tempfile::TempDir, BinaryStore) {
    let tmp = tempfile::tempdir().expect("a temp dir");
    let store = BinaryStore::open(tmp.path().join("binaries")).expect("a store");
    (tmp, store)
}

const KEY: &[u8] = &[0xab; 20];

#[test]
fn an_entry_round_trips_with_every_binary_and_key() {
    let (_tmp, store) = store();
    let driver = nvidia();
    assert_eq!(store.read(&driver, KEY), Lookup::Miss);
    let two = Entry {
        pipeline_key: KEY.to_vec(),
        binaries: vec![
            Binary { key: vec![1; 32], data: b"vertex code".to_vec() },
            Binary { key: vec![2; 7], data: b"pixel code".to_vec() },
        ],
    };
    assert!(store.publish(&driver, &two).unwrap());
    assert!(store.contains(&driver, KEY));
    assert_eq!(store.read(&driver, KEY), Lookup::Hit(two.clone()));
    assert_eq!(two.data_bytes(), 21);
    // Another key is another file.
    assert_eq!(store.read(&driver, &[0xac; 20]), Lookup::Miss);
}

#[test]
fn keys_name_files_by_content_and_bad_keys_are_misses() {
    let (_tmp, store) = store();
    let driver = nvidia();
    let path = store.path_for(&driver, &[0x01, 0xff]).unwrap();
    assert!(path.ends_with(format!("{}/01/01ff.bin", driver.to_hex())), "{path:?}");
    assert!(store.path_for(&driver, &[]).is_none());
    assert!(store.path_for(&driver, &[0; 33]).is_none());
    assert_eq!(store.read(&driver, &[]), Lookup::Miss);
    assert!(store.publish(&driver, &entry(&[], b"x")).is_err());
    assert!(store.publish(&driver, &entry(KEY, b"")).is_err(), "empty data is not a binary");
    assert!(store.publish(&driver, &Entry { pipeline_key: KEY.to_vec(), binaries: vec![] }).is_err());
}

#[test]
fn the_driver_identity_changes_with_uuid_cache_uuid_and_global_key() {
    let base = nvidia();
    assert_eq!(base, Driver::identify(&NV_UUID, &CACHE_UUID, b"global key one"));
    assert_ne!(base, amd());
    assert_ne!(base, Driver::identify(&NV_UUID, &[0x7d; 16], b"global key one"));
    assert_ne!(base, Driver::identify(&NV_UUID, &CACHE_UUID, b"global key two"));
}

#[test]
fn feature_switches_reuse_their_own_binaries_until_driver_upgrade() {
    let (_tmp, store) = store();
    let family = nvidia();
    let host = Driver::from_bytes([1; 16]);
    let sparse = Driver::from_bytes([2; 16]);
    for (variant, data) in [(host, b"host"), (sparse, b"vram")] {
        assert_eq!(store.activate_variant(&variant, &family).unwrap(), 0);
        assert_eq!(store.read(&variant, KEY), Lookup::Miss);
        store.publish(&variant, &entry(KEY, data)).unwrap();
    }
    for (variant, data) in [(host, b"host"), (sparse, b"vram")] {
        assert_eq!(store.activate_variant(&variant, &family).unwrap(), 0);
        assert_eq!(fs::read_to_string(store.root().join(ID_FILE)).unwrap().trim(), variant.to_hex());
        assert_eq!(store.read(&variant, KEY), Lookup::Hit(entry(KEY, data)));
    }
    let next = Driver::from_bytes([3; 16]);
    assert_eq!(store.activate_variant(&next, &next).unwrap(), 2);
}

#[test]
fn a_driver_change_invalidates_and_sweeps_the_old_binaries() {
    let (_tmp, store) = store();
    let old = nvidia();
    assert_eq!(store.activate(&old).unwrap(), 0);
    store.publish(&old, &entry(KEY, b"old driver code")).unwrap();
    let id = fs::read_to_string(store.root().join(ID_FILE)).unwrap();
    assert_eq!(id.trim(), old.to_hex());
    // A driver update: same UUID, new global key.
    let new = Driver::identify(&NV_UUID, &CACHE_UUID, b"global key two");
    assert_eq!(store.read(&new, KEY), Lookup::Miss, "never read for another driver");
    // Something that is not ours under the root is left alone.
    fs::create_dir_all(store.root().join("not-a-driver")).unwrap();
    assert_eq!(store.activate(&new).unwrap(), 1, "the old driver's directory");
    assert_ne!(fs::read_to_string(store.root().join(ID_FILE)).unwrap(), id, "store.id moved");
    assert!(!store.contains(&old, KEY));
    assert!(store.root().join("not-a-driver").is_dir());
    assert_eq!(store.activate(&new).unwrap(), 0, "nothing left to drop");
}

#[test]
fn publishing_twice_keeps_the_first_and_leaves_no_staging_file() {
    let (_tmp, store) = store();
    let driver = nvidia();
    assert!(store.publish(&driver, &entry(KEY, b"first")).unwrap());
    assert!(!store.publish(&driver, &entry(KEY, b"second")).unwrap());
    let Lookup::Hit(got) = store.read(&driver, KEY) else { panic!("a hit") };
    assert_eq!(got.binaries[0].data, b"first");
    let path = store.path_for(&driver, KEY).unwrap();
    let files = fs::read_dir(path.parent().unwrap()).unwrap().count();
    assert_eq!(files, 1, "one entry, no staging file beside it");
}

#[test]
fn a_corrupt_entry_is_a_miss_and_is_deleted() {
    let (_tmp, store) = store();
    let driver = nvidia();
    let path = store.path_for(&driver, KEY).unwrap();
    let good = entry(KEY, b"some driver code").encode();
    let cases: Vec<(&str, Vec<u8>, Corrupt)> = vec![
        ("torn", good[..good.len() - 5].to_vec(), Corrupt::Checksum),
        ("bit flip", { let mut b = good.clone(); b[30] ^= 0x40; b }, Corrupt::Checksum),
        ("old format", b"raw driver bytes of the v1 store".to_vec(), Corrupt::Magic),
        ("empty", Vec::new(), Corrupt::Magic),
        ("header only", crate::binary_entry::MAGIC.to_vec(), Corrupt::Truncated),
        ("another key", entry(&[0xcd; 20], b"x").encode(), Corrupt::OtherKey),
    ];
    for (what, bytes, why) in cases {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, &bytes).unwrap();
        assert_eq!(store.read(&driver, KEY), Lookup::Corrupt(why), "{what}");
        assert!(!path.exists(), "{what}: deleted");
        assert_eq!(store.read(&driver, KEY), Lookup::Miss, "{what}: then a plain miss");
    }
    // And a good one written after is read.
    store.publish(&driver, &entry(KEY, b"fresh")).unwrap();
    assert!(matches!(store.read(&driver, KEY), Lookup::Hit(_)));
}

#[test]
fn a_checksummed_entry_with_a_bad_shape_is_still_refused() {
    // Lengths that lie, under a correct checksum: only the shape check catches them.
    let mut body = crate::binary_entry::MAGIC.to_vec();
    body.extend_from_slice(&(KEY.len() as u32).to_le_bytes());
    body.extend_from_slice(KEY);
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&4u32.to_le_bytes());
    body.extend_from_slice(b"key!");
    body.extend_from_slice(&1000u64.to_le_bytes());
    body.extend_from_slice(b"short");
    let sum = victory_core::hash::hash(&body);
    body.extend_from_slice(sum.as_bytes());
    assert_eq!(Entry::decode(&body, KEY), Err(Corrupt::Truncated));
}

#[test]
fn prune_drops_only_entries_unused_since_the_cut() {
    let (_tmp, store) = store();
    let driver = nvidia();
    let (old_key, new_key) = ([1u8; 16], [2u8; 16]);
    store.publish(&driver, &entry(&old_key, b"old build")).unwrap();
    store.publish(&driver, &entry(&new_key, b"this build")).unwrap();
    let past = SystemTime::now() - Duration::from_secs(30 * 86_400);
    let old_path = store.path_for(&driver, &old_key).unwrap();
    fs::File::options().write(true).open(&old_path).unwrap().set_modified(past).unwrap();
    let new_path = store.path_for(&driver, &new_key).unwrap();
    fs::File::options().write(true).open(&new_path).unwrap().set_modified(past).unwrap();
    // A read refreshes the entry a run used.
    assert!(matches!(store.read(&driver, &new_key), Lookup::Hit(_)));
    let (files, bytes) = store.prune_unused(&driver, SystemTime::now() - Duration::from_secs(86_400));
    assert_eq!(files, 1);
    assert!(bytes > 0);
    assert!(!store.contains(&driver, &old_key));
    assert!(store.contains(&driver, &new_key));
    assert_eq!(store.size(&driver).0, 1);
}

#[test]
fn stale_staging_files_are_swept_on_activate() {
    let (_tmp, store) = store();
    let driver = nvidia();
    store.publish(&driver, &entry(KEY, b"x")).unwrap();
    let dir = store.path_for(&driver, KEY).unwrap().parent().unwrap().to_path_buf();
    let stale = dir.join(".tmp-999999-0");
    let fresh = dir.join(".tmp-999999-1");
    fs::write(&stale, b"half").unwrap();
    fs::write(&fresh, b"being written").unwrap();
    fs::File::options()
        .write(true)
        .open(&stale)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(3600))
        .unwrap();
    store.activate(&driver).unwrap();
    assert!(!stale.exists());
    assert!(fresh.exists(), "a writer may still own it");
}

#[test]
fn a_store_inside_the_repo_is_refused() {
    let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("binaries");
    assert!(BinaryStore::open(inside).is_err());
}

#[test]
fn decoding_an_owned_buffer_gives_the_same_entry_as_copying() {
    for sizes in [vec![10usize], vec![3, 40, 7], vec![40, 3], vec![5, 5]] {
        let e = Entry {
            pipeline_key: KEY.to_vec(),
            binaries: sizes
                .iter()
                .enumerate()
                .map(|(i, n)| Binary { key: vec![i as u8 + 1; 9], data: (0..*n).map(|b| (b * 7 + i) as u8).collect() })
                .collect(),
        };
        let bytes = e.encode();
        let copied = Entry::decode(&bytes, KEY).unwrap();
        assert_eq!(copied, e);
        assert_eq!(Entry::decode_owned(bytes.clone(), KEY).unwrap(), e, "{sizes:?}");
        assert_eq!(Entry::decode_owned(bytes, &[0xcd; 20]), Err(Corrupt::OtherKey));
    }
}
