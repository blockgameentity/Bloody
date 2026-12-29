use super::*;

#[test]
fn warm_status_formats_thousands_eta_and_hides_when_complete() {
    let _serial = crate::test_serial::lock();
    let mid = WarmStatus {
        active: true,
        done: 1240,
        total: 3180,
        refused: 2,
        eta_secs: Some(180),
    };
    assert_eq!(
        mid.format_line(),
        "Preparing shaders · 1,240 of 3,180 · about 3 min"
    );
    assert_eq!(compute_eta_secs(10, 100, Duration::from_secs(5)), None);
    assert_eq!(
        compute_eta_secs(20, 40, Duration::from_secs(10)),
        Some(10)
    );

    let done = WarmStatus {
        active: true,
        done: 3180,
        total: 3180,
        refused: 0,
        eta_secs: None,
    };
    assert_eq!(done.format_line(), "");
}

#[test]
fn book_writer_appends_unique_pipelines_and_reads_back_in_order() {
    let _serial = crate::test_serial::lock();
    let dir = std::env::temp_dir().join(format!(
        "victory-warm-book-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut bw = BookWriter::open(dir.clone()).expect("open writer");
    let s1 = Arc::new(Shader {
        unordered: Default::default(),
        stage: "vertex",
        hash: OnceLock::new(),
        container: std::borrow::Cow::Owned(b"shader-one".to_vec()),
        inputs: OnceLock::new(),
        twin: None,
        module: None,
    });
    let s2 = Arc::new(Shader {
        unordered: Default::default(),
        stage: "pixel",
        hash: OnceLock::new(),
        container: std::borrow::Cow::Owned(b"shader-two".to_vec()),
        inputs: OnceLock::new(),
        twin: None,
        module: None,
    });
    bw.note([1u8; 16], &[Arc::clone(&s1), Arc::clone(&s2)]);
    // Duplicate key ignored; new key appended in first-use order.
    bw.note([1u8; 16], &[Arc::clone(&s1)]);
    bw.note([2u8; 16], &[Arc::clone(&s2)]);
    bw.flush();

    let mut book = Book::open(&dir);
    assert_eq!(book.shaders(), 2);
    assert_eq!(
        book.keys(),
        vec![
            "01010101010101010101010101010101",
            "02020202020202020202020202020202",
        ]
    );
    let mut order = Vec::new();
    book.for_each(|_, r| {
        order.push(r.key.clone());
        true
    });
    assert_eq!(order.len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hash16_hex_and_skip_rt_toggle() {
    let mut h = [0u8; 32];
    h[..8].copy_from_slice(&[0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
    assert_eq!(hash16_hex(&h), "0123456789abcdef");

    assert!(skip_rt_enabled_from(None));
    assert!(skip_rt_enabled_from(Some("")));
    assert!(skip_rt_enabled_from(Some("1")));
    assert!(!skip_rt_enabled_from(Some("0")));
    assert!(!skip_rt_enabled_from(Some("off")));
    assert!(!skip_rt_enabled_from(Some("FALSE")));

    // Non-compute stages, RT-enabled, and skip-RT-disabled never skip.
    assert!(!should_skip_rt_shader(0, "0123456789abcdef", false, true));
    assert!(!should_skip_rt_shader(5, "0123456789abcdef", true, true));
    assert!(!should_skip_rt_shader(5, "0123456789abcdef", false, false));
}

#[test]
fn in_world_and_max_container_toggles() {
    assert!(!in_world_enabled_from(None));
    assert!(!in_world_enabled_from(Some("")));
    assert!(!in_world_enabled_from(Some("0")));
    assert!(!in_world_enabled_from(Some("false")));
    assert!(in_world_enabled_from(Some("1")));
    assert!(in_world_enabled_from(Some(" on ")));
    assert!(in_world_enabled_from(Some("TRUE")));

    assert_eq!(max_container_bytes_from(None), 256 * 1024);
    assert_eq!(max_container_bytes_from(Some("")), 256 * 1024);
    assert_eq!(max_container_bytes_from(Some("bogus")), 256 * 1024);
    assert_eq!(max_container_bytes_from(Some("0")), 0);
    assert_eq!(max_container_bytes_from(Some(" 512 ")), 512 * 1024);

    assert!(!should_skip_large(1024 * 1024, 0), "0 disables cap");
    assert!(!should_skip_large(256 * 1024, 256 * 1024), "exact limit allowed");
    assert!(should_skip_large(256 * 1024 + 1, 256 * 1024), "over limit skipped");
}
