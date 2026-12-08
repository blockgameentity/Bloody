use super::*;

/// One pipeline-book entry: key, shader count, (stage, 32-byte hash) each, empty state.
fn entry(shaders: &[(u8, [u8; 8])]) -> Vec<u8> {
    let mut e = vec![0xAB; 16];
    e.push(shaders.len() as u8);
    for (stage, id) in shaders {
        let mut h32 = [0u8; 32];
        h32[..8].copy_from_slice(id);
        e.push(*stage);
        e.extend_from_slice(&h32);
    }
    e.push(0);
    let mut framed = (e.len() as u32).to_le_bytes().to_vec();
    framed.extend(e);
    framed
}

const VS: [u8; 8] = [0x60, 0x6b, 0xee, 0x9b, 0xec, 0x81, 0x4e, 0x22];
const PS: [u8; 8] = [0x70, 0xb2, 0xac, 0xaf, 0xa6, 0x82, 0x08, 0x47];
const CS: [u8; 8] = [0x8a, 0x80, 0x7b, 0xf7, 0xcf, 0x21, 0x6f, 0x60];

#[test]
fn every_shader_a_pipeline_references_is_named_by_its_first_eight_bytes() {
    let mut book = entry(&[(0, VS), (1, PS)]);
    book.extend(entry(&[(5, CS)]));
    book.extend(entry(&[(0, VS), (1, PS)])); // a pipeline sharing both shaders
    let got = pipeline_book_hashes(&book);
    let want: Vec<&str> = vec!["606bee9bec814e22", "70b2acafa6820847", "8a807bf7cf216f60"];
    assert_eq!(got.iter().map(String::as_str).collect::<Vec<_>>(), want);
}

#[test]
fn a_torn_end_and_a_short_entry_are_skipped_not_fatal() {
    let mut book = entry(&[(1, PS)]);
    let mut torn = entry(&[(5, CS)]);
    torn.truncate(torn.len() - 10);
    book.extend(torn);
    let got = pipeline_book_hashes(&book);
    assert_eq!(got.len(), 1);
    assert!(got.contains("70b2acafa6820847"));
    // A count that promises more shaders than the entry holds keeps none of them.
    let mut lying = entry(&[(0, VS)]);
    lying[4 + 16] = 9;
    assert!(pipeline_book_hashes(&lying).is_empty());
    assert!(pipeline_book_hashes(&[]).is_empty());
    assert!(pipeline_book_hashes(&[1, 2]).is_empty());
}

#[test]
fn hot_shader_text_and_book_merge_into_one_sorted_file() {
    let hot = hashes_in_text("606BEE9BEC814E22\nnot-a-hash\n0123456789abcdef0\ndeadbeefdeadbeef\n");
    assert_eq!(hot.len(), 2, "{hot:?}"); // 17 digits is not a 16-hex id; case is folded
    let mut merged = hot;
    merged.extend(pipeline_book_hashes(&entry(&[(0, VS), (1, PS)])));
    assert_eq!(merged.len(), 3);
    assert_eq!(
        render(&merged),
        "606bee9bec814e22\n70b2acafa6820847\ndeadbeefdeadbeef\n"
    );
}

#[test]
fn book_dirs_prefer_the_env_override_and_never_invent_a_cache() {
    let cache = Path::new("/cache");
    assert_eq!(
        book_dirs(Some(PathBuf::from("/book")), Some(cache)),
        vec![PathBuf::from("/book")]
    );
    assert_eq!(
        book_dirs(Some(PathBuf::new()), Some(cache)),
        vec![PathBuf::from("/cache/pipeline-book"), PathBuf::from("/cache/pipelines")]
    );
    assert!(book_dirs(None, None).is_empty());
}

#[test]
fn critical_named_hashes_selects_world_lighting_gbuffer_and_sky_only() {
    let table = "\
VNAM 1 411695600 1795554153
000d0757f026318b TL_PS_NoDir_PBR_MATERIAL_STANDARD_42ad1e50_Wrapped
1111222233334444 TL_PS_PBR_MATERIAL_CLEARCOAT_Wrapped
aaaa0000bbbb1111 MS_VS_TransformD_Wrapped
cccc0000dddd1111 PS_AlphaPrepass_Fire_Wrapped
eeee0000ffff1111 ps_sky_paraboloid_reflection
notahash TL_PS_PBR_MATERIAL_STANDARD
";
    let got: Vec<String> = critical_named_hashes(table).into_iter().collect();
    assert_eq!(
        got,
        vec![
            "000d0757f026318b",
            "1111222233334444",
            "aaaa0000bbbb1111",
            "eeee0000ffff1111",
        ]
    );
}

#[test]
fn cache_hot_shaders_path_prefers_env_override() {
    let cache = Path::new("/cache");
    assert_eq!(
        cache_hot_shaders_path(Some(PathBuf::from("/custom/hot.txt")), Some(cache)),
        Some(PathBuf::from("/custom/hot.txt"))
    );
    assert_eq!(
        cache_hot_shaders_path(Some(PathBuf::new()), Some(cache)),
        Some(PathBuf::from("/cache/hot-shaders.txt"))
    );
    assert_eq!(cache_hot_shaders_path(None, None), None);
}
