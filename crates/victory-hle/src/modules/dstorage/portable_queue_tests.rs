use std::io::Write;

use super::*;

/// The queue's slots, in the order this title calls them.
#[test]
fn the_queue_slots_are_the_titles() {
    let slots = queue_vtable();
    assert_eq!(slots[0], query_instance::<QueueState> as usize, "0x00");
    assert_eq!(slots[3], enqueue_request as usize, "0x18 EnqueueRequest");
    assert_eq!(slots[4], enqueue_status as usize, "0x20 EnqueueStatus");
    assert_eq!(slots[6], submit as usize, "0x30 Submit");
    assert_eq!(slots[8], queue_close as usize, "0x40 Close");
}

/// A pointer that cannot be an object is not one, and is not dereferenced.
#[test]
fn an_impossible_object_is_recognised() {
    assert!(!plausible_object(std::ptr::null()));
    assert!(!plausible_object(1 as *const c_void), "odd address");
    assert!(plausible_object(0x1000 as *const c_void));
}

/// `file_vtable` binds `DStorageFile`'s own COM methods (`Release` drops
/// `DStorageFile`, not `QueueState`, and `Close` is `file_close`).
#[test]
fn file_vtable_drops_dstorage_file_cleanly() {
    let slots = file_vtable();
    assert_eq!(slots[0], query_instance::<DStorageFile> as usize, "0x00");
    assert_eq!(slots[1], add_ref_instance::<DStorageFile> as usize, "0x08");
    assert_eq!(slots[2], release_instance::<DStorageFile> as usize, "0x10");
    assert_eq!(slots[3], file_close as usize, "0x18 Close");
    assert_eq!(slots[4], file_stub as usize, "0x20");

    let file = std::fs::File::open("/dev/null").expect("/dev/null");
    let obj = Instance::create(
        slots,
        DStorageFile {
            file,
            path: "test-file-path-longer-than-sso".to_owned(),
        },
    );
    let obj_addr = obj as usize;
    unsafe {
        com::<extern "win64" fn(usize)>(obj_addr, 0x18)(obj_addr);
        assert_eq!(
            com::<extern "win64" fn(usize) -> u32>(obj_addr, 0x08)(obj_addr),
            2
        );
        assert_eq!(
            com::<extern "win64" fn(usize) -> u32>(obj_addr, 0x10)(obj_addr),
            1
        );
        assert_eq!(
            com::<extern "win64" fn(usize) -> u32>(obj_addr, 0x10)(obj_addr),
            0
        );
    }
}

fn dummy_file_req(dst: usize, dst_len: u32, options: u64) -> Request {
    Request {
        options,
        destination: dst as *mut c_void,
        page_offset: 0,
        destination_size: dst_len,
        source: 0x1000 as *const c_void,
        offset: 0,
        source_size: dst_len,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

#[test]
fn can_fuse_across_status_requires_disjoint_plain_file_reads() {
    let disjoint = vec![
        Command::Read(dummy_file_req(0x10000, 4096, 0)),
        Command::Status { array: 1, index: 0 },
        Command::Read(dummy_file_req(0x11000, 4096, 0)),
        Command::Status { array: 1, index: 1 },
    ];
    assert!(can_fuse_across_status(&disjoint));

    let overlapping = vec![
        Command::Read(dummy_file_req(0x10000, 4096, 0)),
        Command::Status { array: 1, index: 0 },
        Command::Read(dummy_file_req(0x10800, 4096, 0)),
        Command::Status { array: 1, index: 1 },
    ];
    assert!(!can_fuse_across_status(&overlapping));

    let mem_src = vec![
        Command::Read(dummy_file_req(0x10000, 4096, MEMORY_SOURCE)),
        Command::Status { array: 1, index: 0 },
        Command::Read(dummy_file_req(0x11000, 4096, 0)),
    ];
    assert!(!can_fuse_across_status(&mem_src));

    let page_dst = vec![
        Command::Read(dummy_file_req(0x10000, 4096, PAGE_DESTINATION)),
        Command::Status { array: 1, index: 0 },
        Command::Read(dummy_file_req(0x11000, 4096, 0)),
    ];
    assert!(!can_fuse_across_status(&page_dst));
}

#[test]
fn fused_multi_status_submit_preserves_per_span_errors_and_data() {
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    let data: Vec<u8> = (0..8192u32).map(|i| (i * 13) as u8).collect();
    tmp.write_all(&data).expect("write");
    tmp.flush().expect("flush");

    let file_obj = Instance::create(
        file_vtable(),
        DStorageFile {
            file: tmp.reopen().expect("reopen"),
            path: "fused-test.bin".to_owned(),
        },
    );
    let status_obj = Instance::create(
        status_vtable(),
        StatusArray {
            entries: vec![AtomicI32::new(S_OK), AtomicI32::new(S_OK), AtomicI32::new(S_OK)]
                .into_boxed_slice(),
        },
    ) as StatusRef;
    let queue_obj = Instance::create(
        queue_vtable(),
        QueueState::new(0, 64, 0, std::ptr::null()),
    ) as QueueRef;

    let mut out0 = vec![0u8; 2048];
    let mut out1 = vec![0u8; 2048];
    let mut out2 = vec![0u8; 2048];

    let r0 = Request {
        options: 0,
        destination: out0.as_mut_ptr().cast(),
        page_offset: 0,
        destination_size: 2048,
        source: file_obj,
        offset: 0,
        source_size: 2048,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    // Span 1 reads past EOF -> fails alone while span 0 and span 2 succeed.
    let r1 = Request {
        options: 0,
        destination: out1.as_mut_ptr().cast(),
        page_offset: 0,
        destination_size: 2048,
        source: file_obj,
        offset: 16384,
        source_size: 2048,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    let r2 = Request {
        options: 0,
        destination: out2.as_mut_ptr().cast(),
        page_offset: 0,
        destination_size: 2048,
        source: file_obj,
        offset: 2048,
        source_size: 2048,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };

    enqueue_request(queue_obj, &r0);
    enqueue_status(queue_obj, status_obj, 0);
    enqueue_request(queue_obj, &r1);
    enqueue_status(queue_obj, status_obj, 1);
    enqueue_request(queue_obj, &r2);
    enqueue_status(queue_obj, status_obj, 2);
    submit(queue_obj);
    // `Submit` may return before the work is done: `Close` waits for it.
    queue_close(queue_obj);

    assert_eq!(status_result(status_obj, 0), S_OK);
    assert_ne!(status_result(status_obj, 1), S_OK);
    assert_eq!(status_result(status_obj, 2), S_OK);
    assert_eq!(out0, &data[0..2048]);
    assert_eq!(out2, &data[2048..4096]);

    release_instance(queue_obj);
    release_instance(status_obj);
    release_instance(file_obj.cast::<Instance<DStorageFile>>());
}
